"""Zero-escape two-tier `SymbolTable` (`U8` / `U12`) and conflict-aware pair-merge trainer.

Mirrors `src/codecs/symbol/`:
- Every distinct byte present in the block is always included as a 1-byte symbol -> zero escapes.
- `SymbolWidth.U8` packs up to 256 symbols at 1 byte/token (L1d-friendly in Rust).
- `SymbolWidth.U12` packs up to 4096 symbols continuously at 1.5 bytes/token (2 tokens -> 3 bytes,
  zero per-row alignment padding).
- `train_symbol_table` runs 4 rounds of conflict-aware pair-merge so max phrase length grows
  `1 -> 2 -> 4 -> 8 -> 16` bytes (1 single `u8x16` SIMD register in Rust).
"""

from __future__ import annotations

import heapq
from collections import Counter
from dataclasses import dataclass, field

from common import SymbolWidth, ceil_div


@dataclass
class SymbolTable:
    """Zero-escape phrase dictionary (`SymbolWidth.U8` <=256 syms or `SymbolWidth.U12` <=4096 syms)."""

    width: SymbolWidth
    phrases: list[bytes]
    phrase_to_code: dict[bytes, int] = field(init=False, repr=False)
    max_len: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.phrase_to_code = {phrase: code for code, phrase in enumerate(self.phrases)}
        self.max_len = max((len(phrase) for phrase in self.phrases), default=0)

    @property
    def symbol_count(self) -> int:
        return len(self.phrases)

    def covers(self, data: bytes) -> bool:
        return all(bytes([byte]) in self.phrase_to_code for byte in data)

    def tokenize(self, data: bytes) -> list[int]:
        """Greedy longest-match tokenization (zero escapes because every present byte is in table)."""
        tokens: list[int] = []
        data_len = len(data)
        pos = 0
        lookup = self.phrase_to_code
        max_len = self.max_len
        while pos < data_len:
            # Try the longest possible phrase first, falling back down to 1-byte literal symbol
            for phrase_len in range(min(max_len, data_len - pos), 0, -1):
                code = lookup.get(data[pos : pos + phrase_len])
                if code is not None:
                    tokens.append(code)
                    pos += phrase_len
                    break
            else:
                raise KeyError(f"byte {data[pos]:#x} missing from SymbolTable")
        return tokens

    def pack_tokens(self, tokens: list[int]) -> bytes:
        """Pack tokens as U8 (1B/token) or continuous U12 (2 tokens -> 3B, zero per-row padding).

        U12 layout for pair (first_token, second_token):
            byte 0 = first_token[7:0]
            byte 1 = second_token[3:0] << 4 | first_token[11:8]
            byte 2 = second_token[11:4]
        """
        if self.width == SymbolWidth.U8:
            return bytes(tokens)
        packed = bytearray()
        token_idx = 0
        token_count = len(tokens)
        while token_idx + 1 < token_count:
            first_token, second_token = tokens[token_idx], tokens[token_idx + 1]
            packed.append(first_token & 0xFF)
            packed.append(((first_token >> 8) & 0x0F) | ((second_token & 0x0F) << 4))
            packed.append((second_token >> 4) & 0xFF)
            token_idx += 2
        if token_idx < token_count:  # Odd final token still needs 2 bytes to hold all 12 bits
            first_token = tokens[token_idx]
            packed.append(first_token & 0xFF)
            packed.append((first_token >> 8) & 0x0F)
        return bytes(packed)

    def decode_token_range(self, payload: bytes, start_token: int, end_token: int) -> bytes:
        """O(row_tokens) random-access decode directly from packed U8 or continuous U12 stream."""
        phrases = self.phrases
        if self.width == SymbolWidth.U8:
            return b"".join(phrases[payload[token_idx]] for token_idx in range(start_token, end_token))
        parts: list[bytes] = []
        for token_idx in range(start_token, end_token):
            # Token `token_idx` starts at byte `(token_idx * 3) // 2` (even at bit 0, odd at bit 4)
            byte_idx = (token_idx * 3) >> 1
            if (token_idx & 1) == 0:
                code = payload[byte_idx] | ((payload[byte_idx + 1] & 0x0F) << 8)
            else:
                code = (payload[byte_idx] >> 4) | (payload[byte_idx + 1] << 4)
            parts.append(phrases[code])
        return b"".join(parts)

    def wire_bytes(self) -> int:
        # 4B header + (1B length + phrase bytes) per symbol
        return 4 + sum(1 + len(phrase) for phrase in self.phrases)


def train_symbol_table(
    rows: list[bytes],
    extra: list[bytes] | None = None,
    target_raw_bytes: int = 0,
    max_symbols: int = 4096,
    train_rounds: int = 4,
    max_phrase_len: int = 16,
) -> SymbolTable | None:
    """4-round conflict-aware pair-merge trainer (`src/codecs/symbol/train.rs`).

    `target_raw_bytes` lets sample-based MDL selection scale dictionary capacity and U8/U12 wire
    amortization to the estimated full-block size when `rows` is a subsample of a larger block.
    """
    all_inputs = rows + (extra or [])
    present_bytes = sorted({byte for row in all_inputs for byte in row})
    if not present_bytes:
        return None

    scanned_raw = sum(len(row) for row in all_inputs)
    total_raw = max(target_raw_bytes, scanned_raw)

    # Strided sample up to ~24 KB so training cost stays bounded on huge columns
    samples: list[bytes] = []
    sample_bytes = 0
    stride = max(1, len(all_inputs) // 256)
    for row in all_inputs[::stride]:
        if row:
            chunk = row[:512]
            samples.append(chunk)
            sample_bytes += len(chunk)
            if sample_bytes >= 24_000:
                break
    if not samples:
        samples = [row[:512] for row in all_inputs if row][:64]
        sample_bytes = sum(len(sample) for sample in samples)
    # Multiplier to extrapolate sample token counts back to full-block wire bytes
    scale = total_raw / max(sample_bytes, 1)

    # Generation 0: mandatory single-byte fallback symbols (guarantees zero escapes!)
    phrases: list[bytes] = [bytes([byte]) for byte in present_bytes]
    # Scale dictionary size with block size so small blocks don't overpay dictionary overhead
    block_cap = max(256, min(max_symbols, total_raw // 40))
    allow_u12 = max_symbols > 256

    for round_idx in range(train_rounds):
        # Step 1: Tokenize samples under current generation and count solo + adjacent-pair usage
        current_table = SymbolTable(width=SymbolWidth.U12, phrases=phrases)
        symbol_counts: Counter[int] = Counter()
        pair_counts: Counter[tuple[int, int]] = Counter()
        for sample in samples:
            tokens = current_table.tokenize(sample)
            for token_idx, first in enumerate(tokens):
                symbol_counts[first] += 1
                if token_idx + 1 < len(tokens):
                    second = tokens[token_idx + 1]
                    if len(phrases[first]) + len(phrases[second]) <= max_phrase_len:
                        pair_counts[(first, second)] += 1

        is_final_round = round_idx + 1 == train_rounds
        # Grow candidate pool gradually across rounds so early merges don't crowd out later ones
        round_cap = min(
            block_cap,
            len(present_bytes) + (1280 if round_idx == 0 else 2560 if round_idx == 1 else block_cap),
        )
        min_keep_count = 2 if (is_final_round and total_raw <= 128 * 1024) else 1

        # Step 2: Score every existing multi-byte symbol and every adjacent pair by bytes saved:
        #   gain = count * (phrase_len - 1)   (each occurrence replaces `len` bytes with ~1 token)
        heap: list[tuple[int, str, int, int]] = []
        for symbol_id, count in symbol_counts.items():
            phrase_len = len(phrases[symbol_id])
            if phrase_len >= 2 and count >= min_keep_count:
                heapq.heappush(heap, (-(count * (phrase_len - 1)), "Single", symbol_id, 0))
        for (first, second), count in pair_counts.items():
            if count >= 2:
                merged_len = len(phrases[first]) + len(phrases[second])
                heapq.heappush(heap, (-(count * (merged_len - 1)), "Pair", first, second))

        # Step 3: Build next generation — always keep all mandatory single bytes first
        next_phrases: list[bytes] = [bytes([byte]) for byte in present_bytes]
        seen_phrases: set[bytes] = set(next_phrases)
        new_merges = 0

        while heap and len(next_phrases) < round_cap:
            neg_gain, candidate_kind, first, second = heapq.heappop(heap)
            popped_gain = -neg_gain
            if candidate_kind == "Single":
                live_count = symbol_counts[first]
                if live_count < min_keep_count:
                    continue
                phrase_len = len(phrases[first])
                live_gain = live_count * (phrase_len - 1)
                if live_gain < popped_gain:
                    # Lazy heap revalidation: an earlier pair merge absorbed occurrences of `first`,
                    # so re-insert with its reduced gain instead of updating the heap in place.
                    heapq.heappush(heap, (-live_gain, "Single", first, 0))
                    continue
                if is_final_round and live_count * scale * (phrase_len - 1.2) <= (1 + phrase_len) * 1.2:
                    continue
                phrase = phrases[first]
                if phrase not in seen_phrases:
                    seen_phrases.add(phrase)
                    next_phrases.append(phrase)
            else:
                count = pair_counts[(first, second)]
                merged_phrase = phrases[first] + phrases[second]
                merged_len = len(merged_phrase)
                if is_final_round and max(0, count - 1) * scale * 1.5 <= (1 + merged_len):
                    continue
                if merged_phrase not in seen_phrases:
                    seen_phrases.add(merged_phrase)
                    next_phrases.append(merged_phrase)
                    # Conflict-aware accounting: merging (first, second) consumes `count` uses of both
                    symbol_counts[first] = max(0, symbol_counts[first] - count)
                    symbol_counts[second] = max(0, symbol_counts[second] - count)
                    new_merges += 1

        phrases = next_phrases
        if new_merges == 0:
            break

    # Step 4: Final usage pass and MDL choice between U8 (1B/token, <=256 syms) and U12 (1.5B/token)
    wide_table = SymbolTable(width=SymbolWidth.U12, phrases=phrases)
    usage: Counter[int] = Counter()
    wide_tokens = 0
    for sample in samples:
        tokens = wide_table.tokenize(sample)
        wide_tokens += len(tokens)
        usage.update(tokens)

    # Prune multi-byte phrases that didn't earn back their dictionary wire bytes
    active_wide = [
        phrase
        for symbol_id, phrase in enumerate(phrases)
        if len(phrase) == 1
        or (usage[symbol_id] >= 1 and usage[symbol_id] * scale * (len(phrase) - 1) > (1 + len(phrase)))
    ]

    singles = [phrase for phrase in phrases if len(phrase) == 1]
    ranked_multis = sorted(
        [
            (usage[symbol_id] * (len(phrase) - 1), phrase)
            for symbol_id, phrase in enumerate(phrases)
            if len(phrase) > 1 and usage[symbol_id] > 0
        ],
        reverse=True,
    )
    u8_phrases = singles + [phrase for _, phrase in ranked_multis[: max(0, 256 - len(singles))]]

    if len(active_wide) <= 256 or not allow_u12:
        return SymbolTable(width=SymbolWidth.U8, phrases=u8_phrases)

    # Compare estimated total wire cost: U12 (1.5B/token) vs pruned top-256 U8 (1B/token)
    u12_table = SymbolTable(width=SymbolWidth.U12, phrases=active_wide)
    u12_estimated_wire = u12_table.wire_bytes() + ceil_div(int(wide_tokens * scale) * 3, 2)

    u8_table = SymbolTable(width=SymbolWidth.U8, phrases=u8_phrases)
    u8_tokens = sum(len(u8_table.tokenize(sample)) for sample in samples)
    u8_estimated_wire = u8_table.wire_bytes() + int(u8_tokens * scale)

    # Favor U8 within 3% because 256-entry tables fit in L1d cache and decode faster
    return u8_table if u8_estimated_wire <= u12_estimated_wire * 1.03 else u12_table
