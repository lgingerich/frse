"""64-row O(1) `MiniBlockIds` array for `WholeDictionary` blocks (`src/codecs/mini_block.rs`).

Dictionary IDs are grouped into fixed 64-row mini-blocks:
- If all rows in a group share one ID, store a single `("Constant", id)` entry (RLE).
- Otherwise bit-pack the 64 IDs LSB-first at `bit_width = ceil(log2(distinct))` bits per ID.

Because every group covers exactly 64 rows, random access is O(1):
`group_idx = row_id >> 6`, `lane = row_id & 63`.
"""

from __future__ import annotations

from dataclasses import dataclass

from .common import ceil_div


@dataclass
class MiniBlockIds:
    """Stores dictionary IDs in 64-row groups: either Constant(id) RLE or minimal bit-packed."""

    row_count: int
    bit_width: int
    # Each 64-row group is either ("Constant", dict_id) for RLE or ("Packed", packed_bytes)
    groups: list[tuple[str, int | bytes]]

    @classmethod
    def encode(cls, ids: list[int], distinct: int) -> MiniBlockIds:
        # Minimum bits needed to address IDs 0..distinct-1 (0 bits if at most 1 unique value)
        bit_width = 0 if distinct <= 1 else (distinct - 1).bit_length()
        groups: list[tuple[str, int | bytes]] = []

        for group_start in range(0, len(ids), 64):
            chunk = ids[group_start : group_start + 64]
            first_id = chunk[0]
            if bit_width == 0 or all(dict_id == first_id for dict_id in chunk):
                # Entire 64-row group is identical -> store one constant ID (RLE)
                groups.append(("Constant", first_id))
            else:
                # Pack `chunk` LSB-first at exactly `bit_width` bits per ID
                packed = bytearray()
                bit_buffer = 0  # Pending bit accumulator
                buffered_bits = 0  # Valid bits currently in `bit_buffer`
                for dict_id in chunk:
                    bit_buffer |= dict_id << buffered_bits
                    buffered_bits += bit_width
                    while buffered_bits >= 8:
                        packed.append(bit_buffer & 0xFF)
                        bit_buffer >>= 8
                        buffered_bits -= 8
                if buffered_bits > 0:
                    packed.append(bit_buffer & 0xFF)  # Flush remaining partial byte
                groups.append(("Packed", bytes(packed)))

        return cls(row_count=len(ids), bit_width=bit_width, groups=groups)

    def get(self, row_id: int) -> int:
        """O(1) random access to `row_id`'s dictionary ID."""
        group_kind, payload = self.groups[row_id >> 6]
        if group_kind == "Constant":
            assert isinstance(payload, int)
            return payload
        assert isinstance(payload, bytes)

        # Jump directly to the starting byte & bit offset inside the packed 64-row chunk
        bit_offset = (row_id & 63) * self.bit_width
        byte_idx = bit_offset >> 3
        bit_shift = bit_offset & 7
        # Reading 5 bytes covers any <=32-bit ID regardless of bit alignment (0..7)
        window = int.from_bytes(payload[byte_idx : byte_idx + 5], "little")
        return (window >> bit_shift) & ((1 << self.bit_width) - 1)

    def wire_bytes(self) -> int:
        """Honest wire-size estimate matching `MiniBlockIds::write_wire`."""
        group_count = len(self.groups)
        id_bytes = max(1, ceil_div(self.bit_width, 8))
        const_group_count = sum(1 for kind, _ in self.groups if kind == "Constant")
        packed_bytes = sum(
            len(payload) for kind, payload in self.groups if kind == "Packed" and isinstance(payload, bytes)
        )
        # 5B header + 1-bit/group kind bitmap + constant IDs + 4B packed_len + packed payload
        return 5 + ceil_div(group_count, 8) + const_group_count * id_bytes + 4 + packed_bytes
