"""Phase 2 uniform residual stream (`ResidualData`) and rate-ordered MDL encoder.

Mirrors `ResidualData` in `src/block/mod.rs` and the residual encoding waterfall in
`src/block/encode/mod.rs`:
    1. `Empty`            (0 bits/char)
    2. `SkeletonNibble16` (< 4 bits/char, optional PFOR exceptions)
    3. `Nibble16`         (4 bits/char, optional PFOR exceptions)
    4. Race `Raw` vs `Radix64` (6 bits/char) vs `Symbol` (U8 / U12) by honest wire bytes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .common import ResidualMode, ceil_div, compact_width
from .radix import (
    SkeletonTemplate,
    discover_alphabet,
    discover_skeleton,
    encode_with_pfor_exceptions,
    pack_nibbles,
    pack_radix64,
    unpack_nibbles,
    unpack_radix64,
)
from .symbol import SymbolTable, train_symbol_table


@dataclass
class ResidualData:
    """Uniform Phase-2 residual encoding for an entire block (`src/block/mod.rs:ResidualData`)."""

    mode: ResidualMode
    row_count: int
    payload: bytes = b""
    # Per-row byte offsets (Nibble16/Radix64/Raw/dirty Skeleton) or token offsets (Symbol)
    offsets: list[int] = field(default_factory=list)
    # Per-row uncompressed residual lengths (needed so Nibble16/Radix64 know odd-char tails)
    residual_lens: list[int] = field(default_factory=list)
    alphabet: bytes = b""
    skeleton: SkeletonTemplate | None = None
    exceptions: dict[int, bytes] = field(default_factory=dict)
    symbol_table: SymbolTable | None = None

    def decode_row(self, row_id: int) -> bytes:
        """O(row_len) random-access decode of a single row's residual."""
        if self.mode == ResidualMode.EMPTY:
            return b""
        if row_id in self.exceptions:
            return self.exceptions[row_id]  # PFOR exception bypass

        if self.mode == ResidualMode.RAW:
            return self.payload[self.offsets[row_id] : self.offsets[row_id + 1]]

        if self.mode == ResidualMode.SKELETON_NIBBLE16:
            assert self.skeleton is not None
            skeleton = self.skeleton
            if self.offsets:
                compressed = self.payload[self.offsets[row_id] : self.offsets[row_id + 1]]
            else:
                # Clean Skeleton blocks have fixed byte stride per row -> zero offsets array!
                packed_stride = ceil_div(len(skeleton.var_positions), 2)
                compressed = self.payload[row_id * packed_stride : (row_id + 1) * packed_stride]
            nibbles = unpack_nibbles(compressed, len(skeleton.var_positions))
            # Start from constant template and scatter decoded variable bytes into their slots
            output = bytearray(skeleton.template_bytes)
            for pos, nibble in zip(skeleton.var_positions, nibbles):
                output[pos] = self.alphabet[nibble]
            return bytes(output)

        if self.mode == ResidualMode.NIBBLE16:
            compressed = self.payload[self.offsets[row_id] : self.offsets[row_id + 1]]
            nibbles = unpack_nibbles(compressed, self.residual_lens[row_id])
            return bytes(self.alphabet[nibble] for nibble in nibbles)

        if self.mode == ResidualMode.RADIX64:
            compressed = self.payload[self.offsets[row_id] : self.offsets[row_id + 1]]
            digits = unpack_radix64(compressed, self.residual_lens[row_id])
            return bytes(self.alphabet[digit] for digit in digits)

        if self.mode == ResidualMode.SYMBOL:
            assert self.symbol_table is not None
            return self.symbol_table.decode_token_range(
                self.payload, self.offsets[row_id], self.offsets[row_id + 1]
            )

        raise ValueError(f"unknown residual mode: {self.mode}")

    def wire_bytes(self) -> int:
        """Exact wire-size estimate for this encoded residual stream."""
        return self.estimated_scaled_wire_bytes(full_row_count=self.row_count, scale=1.0)

    def estimated_scaled_wire_bytes(self, full_row_count: int, scale: float) -> int:
        """Extrapolate wire size when this `ResidualData` was encoded on a sample of a larger block.

        Fixed metadata (alphabets, skeleton template, symbol dictionary) is paid ONCE (`1x`),
        while per-row payload bytes, exception payloads, and token lengths scale by `scale`.
        """
        if self.mode == ResidualMode.EMPTY:
            return 0
        exception_wire = (
            (4 + len(self.exceptions) * 6 + sum(len(value) for value in self.exceptions.values()))
            if self.exceptions
            else 0
        )
        scaled_payload = round((len(self.payload) + exception_wire) * scale)
        if self.mode == ResidualMode.SKELETON_NIBBLE16:
            assert self.skeleton is not None
            meta_bytes = 16 + 9 + self.skeleton.const_mask.bit_count()
            return meta_bytes + 4 + scaled_payload
        if self.mode == ResidualMode.NIBBLE16:
            return 16 + 4 + scaled_payload
        if self.mode == ResidualMode.RADIX64:
            return 64 + 4 + scaled_payload
        if self.mode == ResidualMode.SYMBOL:
            assert self.symbol_table is not None
            max_tokens = max(
                (self.offsets[row_id + 1] - self.offsets[row_id] for row_id in range(self.row_count)),
                default=0,
            )
            token_lens_wire = 1 + full_row_count * compact_width(max_tokens)
            return self.symbol_table.wire_bytes() + token_lens_wire + 4 + round(len(self.payload) * scale)
        return 4 + round(len(self.payload) * scale)  # Raw


def encode_residuals(
    residuals: list[bytes],
    extra_anchors: list[bytes] | None = None,
    force_mode: ResidualMode | str | None = None,
    target_raw_bytes: int = 0,
    train_rounds: int = 4,
    full_row_count: int | None = None,
    scale: float = 1.0,
) -> ResidualData:
    """Phase 2: select and encode the lowest-cost uniform residual codec (`src/block/encode/mod.rs`).

    When called on a sample during MDL selection (`scale > 1.0`), candidates are ranked by
    `estimated_scaled_wire_bytes(full_row_count, scale)` so dictionary overhead amortizes fairly.
    """
    row_count = len(residuals)
    eval_row_count = full_row_count if full_row_count is not None else row_count
    total_raw_bytes = sum(len(row) for row in residuals)
    forced = ResidualMode(force_mode) if force_mode is not None else None

    if total_raw_bytes == 0 and forced in (None, ResidualMode.EMPTY):
        return ResidualData(mode=ResidualMode.EMPTY, row_count=row_count)

    def make_raw() -> ResidualData:
        offsets = [0]
        buffer = bytearray()
        for row in residuals:
            buffer.extend(row)
            offsets.append(len(buffer))
        return ResidualData(mode=ResidualMode.RAW, row_count=row_count, payload=bytes(buffer), offsets=offsets)

    def try_skeleton() -> ResidualData | None:
        discovered = discover_skeleton(residuals)
        if not discovered:
            return None
        alphabet, skeleton = discovered
        inverse = {byte: digit for digit, byte in enumerate(alphabet)}
        meta_bytes = 16 + 9 + skeleton.const_mask.bit_count()
        ceiling_bytes = total_raw_bytes + 4 if forced is None else (1 << 60)
        encoded = encode_with_pfor_exceptions(
            residuals,
            total_raw_bytes,
            meta_bytes,
            ceiling_bytes,
            matches=lambda row: skeleton.matches_row(row, inverse),
            encode_row=lambda row: pack_nibbles([inverse[row[var_pos]] for var_pos in skeleton.var_positions]),
        )
        if encoded is None:
            return None
        offsets, payload, exceptions = encoded
        # Clean blocks omit `offsets` completely since every row has identical packed stride
        return ResidualData(
            mode=ResidualMode.SKELETON_NIBBLE16,
            row_count=row_count,
            payload=payload,
            offsets=offsets if exceptions else [],
            alphabet=alphabet,
            skeleton=skeleton,
            exceptions=exceptions,
        )

    def try_nibble16() -> ResidualData | None:
        alphabet = discover_alphabet(residuals, alphabet_size=16, max_dirty_bytes=48)
        if alphabet is None:
            return None
        inverse = {byte: digit for digit, byte in enumerate(alphabet)}
        ceiling_bytes = total_raw_bytes + 4 if forced is None else (1 << 60)
        encoded = encode_with_pfor_exceptions(
            residuals,
            total_raw_bytes,
            16,
            ceiling_bytes,
            matches=lambda row: all(byte in inverse for byte in row),
            encode_row=lambda row: pack_nibbles([inverse[byte] for byte in row]),
        )
        if encoded is None:
            return None
        offsets, payload, exceptions = encoded
        return ResidualData(
            mode=ResidualMode.NIBBLE16,
            row_count=row_count,
            payload=payload,
            offsets=offsets,
            residual_lens=[len(row) for row in residuals],
            alphabet=alphabet,
            exceptions=exceptions,
        )

    def try_radix64() -> ResidualData | None:
        alphabet = discover_alphabet(residuals, alphabet_size=64, max_dirty_bytes=96)
        if alphabet is None:
            return None
        inverse = {byte: digit for digit, byte in enumerate(alphabet)}
        ceiling_bytes = total_raw_bytes + 4 if forced is None else (1 << 60)
        encoded = encode_with_pfor_exceptions(
            residuals,
            total_raw_bytes,
            64,
            ceiling_bytes,
            matches=lambda row: all(byte in inverse for byte in row),
            encode_row=lambda row: pack_radix64([inverse[byte] for byte in row]),
        )
        if encoded is None:
            return None
        offsets, payload, exceptions = encoded
        return ResidualData(
            mode=ResidualMode.RADIX64,
            row_count=row_count,
            payload=payload,
            offsets=offsets,
            residual_lens=[len(row) for row in residuals],
            alphabet=alphabet,
            exceptions=exceptions,
        )

    def try_symbol() -> ResidualData | None:
        symbol_table = train_symbol_table(
            residuals,
            extra=extra_anchors,
            target_raw_bytes=target_raw_bytes,
            train_rounds=train_rounds,
        )
        if symbol_table is None:
            return None
        # Track token offsets (not byte offsets!) so U12 packs continuously across row boundaries
        token_offsets = [0]
        all_tokens: list[int] = []
        for row in residuals:
            all_tokens.extend(symbol_table.tokenize(row))
            token_offsets.append(len(all_tokens))
        payload = symbol_table.pack_tokens(all_tokens)
        return ResidualData(
            mode=ResidualMode.SYMBOL,
            row_count=row_count,
            payload=payload,
            offsets=token_offsets,
            symbol_table=symbol_table,
        )

    if forced is not None:
        builders = {
            ResidualMode.SKELETON_NIBBLE16: try_skeleton,
            ResidualMode.NIBBLE16: try_nibble16,
            ResidualMode.RADIX64: try_radix64,
            ResidualMode.SYMBOL: try_symbol,
            ResidualMode.RAW: make_raw,
        }
        residual = builders[forced]()
        if residual is None:
            raise ValueError(f"ResidualMode {forced!r} cannot represent this input")
        return residual

    # Automatic rate-ordered + MDL selection:
    # 1. Try 4-bit algebraic codecs first (<4 or 4 bits/char beats Symbol on structured IDs)
    for try_codec in (try_skeleton, try_nibble16):
        candidate = try_codec()
        if candidate is not None:
            return candidate

    # 2. Otherwise race Raw vs Radix64 vs Symbol by honest scaled wire size (MDL)
    candidates: list[ResidualData] = [make_raw()]
    radix64_candidate = try_radix64()
    if radix64_candidate is not None:
        candidates.append(radix64_candidate)
    symbol_candidate = try_symbol()
    if symbol_candidate is not None:
        candidates.append(symbol_candidate)
    return min(candidates, key=lambda cand: cand.estimated_scaled_wire_bytes(eval_row_count, scale))
