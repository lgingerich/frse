"""Bounded-alphabet radix codecs (`SkeletonNibble16`, `Nibble16`, `Radix64`) + PFOR exceptions.

Mirrors `src/codecs/radix/`:
- `SkeletonTemplate`: fixed-length strings (12..=64B) with constant delimiters + 4-bit variable slots
  (e.g. UUIDs, ISO timestamps, structured IDs -> < 4 bits/char).
- `Nibble16`: variable-length strings over <= 16 distinct bytes (4 bits/char = 2.0x).
- `Radix64`: variable-length strings over <= 64 distinct bytes (6 bits/char = 1.33x).
- `encode_with_pfor_exceptions`: lets dirty columns (up to 6.25% outlier rows like "N/A") still use
  4-bit or 6-bit packing by sidelining outlier rows into a sparse exception map.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from common import ceil_div


@dataclass
class SkeletonTemplate:
    """Fixed-length delimiter template + variable byte positions (`src/codecs/radix/mod.rs`)."""

    total_len: int
    template_bytes: bytes  # Length `total_len`; constant bytes filled in, variable positions 0
    const_mask: int  # Bit `pos` is 1 iff `pos` is constant
    var_positions: list[int]

    def matches_row(self, row: bytes, alphabet_inverse: dict[int, int]) -> bool:
        if len(row) != self.total_len:
            return False
        for pos in range(self.total_len):
            if (self.const_mask >> pos) & 1:
                if row[pos] != self.template_bytes[pos]:
                    return False
            elif row[pos] not in alphabet_inverse:
                return False
        return True

    def pattern_str(self) -> str:
        """Human-readable visualization, e.g. '........-....-4...-a...-............'."""
        chars = []
        for pos in range(self.total_len):
            if (self.const_mask >> pos) & 1:
                byte = self.template_bytes[pos]
                chars.append(chr(byte) if 32 <= byte < 127 else "?")
            else:
                chars.append(".")
        return "".join(chars)


def pack_nibbles(digits: list[int]) -> bytes:
    """Pack 4-bit digits 2 per byte (even digit in low nibble, odd digit in high nibble)."""
    packed = bytearray()
    for pos in range(0, len(digits), 2):
        low = digits[pos]
        high = digits[pos + 1] if pos + 1 < len(digits) else 0
        packed.append(low | (high << 4))
    return bytes(packed)


def unpack_nibbles(compressed: bytes, decoded_len: int) -> list[int]:
    digits = []
    for char_idx in range(decoded_len):
        byte = compressed[char_idx >> 1]
        digits.append((byte >> 4) if (char_idx & 1) else (byte & 0x0F))
    return digits


def pack_radix64(digits: list[int]) -> bytes:
    """Pack 6-bit digits 4 -> 3 bytes (LSB-first bitstream; 4 * 6 = 24 bits)."""
    packed = bytearray()
    bit_buffer = 0
    buffered_bits = 0
    for digit in digits:
        bit_buffer |= digit << buffered_bits
        buffered_bits += 6
        while buffered_bits >= 8:
            packed.append(bit_buffer & 0xFF)
            bit_buffer >>= 8
            buffered_bits -= 8
    if buffered_bits > 0:
        packed.append(bit_buffer & 0xFF)
    return bytes(packed)


def unpack_radix64(compressed: bytes, decoded_len: int) -> list[int]:
    digits = []
    for char_idx in range(decoded_len):
        # Each 6-bit digit spans at most 2 adjacent bytes starting at `(char_idx * 6) // 8`
        bit_offset = char_idx * 6
        byte_idx = bit_offset >> 3
        bit_shift = bit_offset & 7
        low = compressed[byte_idx]
        high = compressed[byte_idx + 1] if byte_idx + 1 < len(compressed) else 0
        digits.append(((low | (high << 8)) >> bit_shift) & 0x3F)
    return digits


def encode_with_pfor_exceptions(
    rows: list[bytes],
    total_raw_bytes: int,
    meta_bytes: int,
    ceiling_bytes: int,
    matches: Callable[[bytes], bool],
    encode_row: Callable[[bytes], bytes],
) -> tuple[list[int], bytes, dict[int, bytes]] | None:
    """Shared PFOR sparse exception collector (`src/codecs/radix/encode.rs`).

    Rows matching the alphabet/skeleton pack into `payload`. Up to 6.25% of rows (<=10% raw bytes)
    may be stored verbatim in `exceptions[row_id]` with zero-length slices in `payload`
    (`offsets[row_id] == offsets[row_id + 1]`).
    """
    max_exception_rows = len(rows) // 16  # 6.25% row exception budget
    max_exception_bytes = total_raw_bytes // 10  # 10% byte exception budget

    offsets: list[int] = [0]
    payload = bytearray()
    exceptions: dict[int, bytes] = {}
    exception_bytes = 0

    for row_id, row in enumerate(rows):
        if matches(row):
            payload.extend(encode_row(row))
        else:
            if len(exceptions) >= max_exception_rows or exception_bytes + len(row) > max_exception_bytes:
                return None  # Too dirty for this radix codec -> abort cleanly
            exceptions[row_id] = row
            exception_bytes += len(row)
        offsets.append(len(payload))

    exception_wire = (4 + len(exceptions) * 6 + exception_bytes) if exceptions else 0
    if meta_bytes + len(payload) + exception_wire >= ceiling_bytes:
        return None
    return offsets, bytes(payload), exceptions


def discover_skeleton(rows: list[bytes]) -> tuple[bytes, SkeletonTemplate] | None:
    """Discover a fixed-length constant-delimiter skeleton + <=16-byte variable alphabet."""
    if not rows:
        return None
    # Skeleton uses a 64-bit `const_mask`, so target lengths are 12..=64 bytes
    len_counts = Counter(len(row) for row in rows if 12 <= len(row) <= 64)
    if not len_counts:
        return None
    best_len, best_count = len_counts.most_common(1)[0]
    if best_count * 100 < len(rows) * 92:  # Dominant length must cover >= 92% of rows
        return None

    matching_len_rows = [row for row in rows if len(row) == best_len]
    min_const_match = ceil_div(len(matching_len_rows) * 98, 100)  # Constant if >= 98% agree

    const_mask = 0
    template_bytes = bytearray(best_len)
    var_positions: list[int] = []
    for pos in range(best_len):
        byte_val, freq = Counter(row[pos] for row in matching_len_rows).most_common(1)[0]
        if freq >= min_const_match:
            const_mask |= 1 << pos
            template_bytes[pos] = byte_val
        else:
            var_positions.append(pos)

    # Require enough delimiters (>=3) to justify template overhead, and enough variable positions (>=5)
    const_count = best_len - len(var_positions)
    if const_count < 3 or const_count >= best_len - 4:
        return None

    skeleton = SkeletonTemplate(best_len, bytes(template_bytes), const_mask, var_positions)

    # Count bytes at variable positions only for rows that actually match the delimiters
    var_byte_counts: Counter[int] = Counter()
    delim_matches = 0
    for row in matching_len_rows:
        if all(row[pos] == template_bytes[pos] for pos in range(best_len) if (const_mask >> pos) & 1):
            delim_matches += 1
            for var_pos in var_positions:
                var_byte_counts[row[var_pos]] += 1

    if delim_matches * 100 < len(rows) * 92 or not var_byte_counts:
        return None

    if len(var_byte_counts) <= 16:
        alphabet = bytes(sorted(var_byte_counts))  # Clean 4-bit variable alphabet
    elif len(var_byte_counts) <= 48 and len(rows) >= 16:
        # Dirty column: pick top-16 variable bytes and rely on PFOR for the <=5% outlier rows
        top16 = sorted(byte for byte, _ in var_byte_counts.most_common(16))
        alphabet = bytes(top16)
        alphabet_inverse = {byte: digit for digit, byte in enumerate(alphabet)}
        if sum(1 for row in rows if skeleton.matches_row(row, alphabet_inverse)) * 100 < len(rows) * 95:
            return None
    else:
        return None

    return alphabet, skeleton


def discover_alphabet(rows: list[bytes], alphabet_size: int, max_dirty_bytes: int) -> bytes | None:
    """Discover an exact <=`alphabet_size`-byte alphabet, or a PFOR top-k covering >=95% of rows."""
    byte_counts: Counter[int] = Counter(byte for row in rows for byte in row)
    if not byte_counts or len(byte_counts) > max_dirty_bytes:
        return None
    if len(byte_counts) <= alphabet_size:
        return bytes(sorted(byte_counts))
    if len(rows) < 16:
        return None
    alphabet = bytes(sorted(byte for byte, _ in byte_counts.most_common(alphabet_size)))
    allowed = set(alphabet)
    if sum(1 for row in rows if all(byte in allowed for byte in row)) * 100 >= len(rows) * 95:
        return alphabet
    return None
