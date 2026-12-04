"""64-row O(1) `MiniBlockIds` array for `WholeDictionary` blocks (`src/codecs/mini_block.rs`).

Dictionary IDs are grouped into fixed 64-row mini-blocks:
- If all rows in a group share one ID, store a single `("Constant", id)` entry (RLE).
- If a dominant ID leaves `k` exceptions such that `id_bytes + 8 + ceil(k * bit_width / 8)`
  strictly beats dense bit-packing (and block-level savings exceed the 2-bit kind-table delta),
  store `("Sparse", (base_id, exc_mask, packed_exceptions))` with O(1) `popcnt` lookup.
- Otherwise bit-pack the 64 IDs LSB-first at `bit_width = ceil(log2(distinct))` bits per ID.

Because every group covers exactly 64 rows, random access is O(1):
`group_idx = row_id >> 6`, `lane = row_id & 63`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from common import ceil_div


def _pack_ids(values: list[int], bit_width: int) -> bytes:
    """Pack `values` LSB-first at exactly `bit_width` bits per ID."""
    packed = bytearray()
    bit_buffer = 0
    buffered_bits = 0
    for dict_id in values:
        bit_buffer |= dict_id << buffered_bits
        buffered_bits += bit_width
        while buffered_bits >= 8:
            packed.append(bit_buffer & 0xFF)
            bit_buffer >>= 8
            buffered_bits -= 8
    if buffered_bits > 0:
        packed.append(bit_buffer & 0xFF)
    return bytes(packed)


def _read_packed(payload: bytes, packed_lane: int, bit_width: int) -> int:
    bit_offset = packed_lane * bit_width
    byte_idx = bit_offset >> 3
    bit_shift = bit_offset & 7
    window = int.from_bytes(payload[byte_idx : byte_idx + 5], "little")
    return (window >> bit_shift) & ((1 << bit_width) - 1)


@dataclass
class MiniBlockIds:
    """Stores dictionary IDs in 64-row groups: Constant(id), Sparse(base, mask, exc), or Packed."""

    row_count: int
    bit_width: int
    has_sparse: bool
    # Each 64-row group is ("Constant", id), ("Packed", bytes), or ("Sparse", (base_id, exc_mask, bytes))
    groups: list[tuple[str, int | bytes | tuple[int, int, bytes]]]

    @classmethod
    def encode(cls, ids: list[int], distinct: int) -> MiniBlockIds:
        # Minimum bits needed to address IDs 0..distinct-1 (0 bits if at most 1 unique value)
        bit_width = 0 if distinct <= 1 else (distinct - 1).bit_length()
        id_bytes = max(1, ceil_div(bit_width, 8))
        group_count = ceil_div(len(ids), 64)

        plans: list[tuple[str, int | tuple[int, int] | None]] = []
        sparse_savings = 0
        sparse_count = 0

        for group_start in range(0, len(ids), 64):
            chunk = ids[group_start : group_start + 64]
            first_id = chunk[0]
            if bit_width == 0 or all(dict_id == first_id for dict_id in chunk):
                plans.append(("Constant", first_id))
                continue
            dense_bytes = ceil_div(len(chunk) * bit_width, 8)
            base_id, freq = Counter(chunk).most_common(1)[0]
            exc_count = len(chunk) - freq
            sparse_bytes = id_bytes + 8 + ceil_div(exc_count * bit_width, 8)
            if 0 < exc_count < len(chunk) and sparse_bytes < dense_bytes:
                exc_mask = 0
                for lane, dict_id in enumerate(chunk):
                    if dict_id != base_id:
                        exc_mask |= 1 << lane
                plans.append(("Sparse", (base_id, exc_mask)))
                sparse_savings += dense_bytes - sparse_bytes
                sparse_count += 1
            else:
                plans.append(("Packed", None))

        extra_kind_bytes = ceil_div(group_count, 4) - ceil_div(group_count, 8)
        use_sparse = sparse_count > 0 and sparse_savings > extra_kind_bytes

        groups: list[tuple[str, int | bytes | tuple[int, int, bytes]]] = []
        for group_idx, (kind, meta) in enumerate(plans):
            chunk = ids[group_idx * 64 : group_idx * 64 + 64]
            if kind == "Constant":
                assert isinstance(meta, int)
                groups.append(("Constant", meta))
            elif kind == "Sparse" and use_sparse:
                assert isinstance(meta, tuple)
                base_id, exc_mask = meta
                excs = [dict_id for lane, dict_id in enumerate(chunk) if (exc_mask >> lane) & 1]
                groups.append(("Sparse", (base_id, exc_mask, _pack_ids(excs, bit_width))))
            else:
                groups.append(("Packed", _pack_ids(chunk, bit_width)))

        return cls(row_count=len(ids), bit_width=bit_width, has_sparse=use_sparse, groups=groups)

    def get(self, row_id: int) -> int:
        """O(1) random access to `row_id`'s dictionary ID."""
        group_kind, payload = self.groups[row_id >> 6]
        if group_kind == "Constant":
            assert isinstance(payload, int)
            return payload
        lane = row_id & 63
        if group_kind == "Sparse":
            assert isinstance(payload, tuple)
            base_id, exc_mask, exc_bytes = payload
            lane_bit = 1 << lane
            if (exc_mask & lane_bit) == 0:
                return base_id
            packed_lane = (exc_mask & (lane_bit - 1)).bit_count()
            return _read_packed(exc_bytes, packed_lane, self.bit_width)
        assert isinstance(payload, bytes)
        return _read_packed(payload, lane, self.bit_width)

    def wire_bytes(self) -> int:
        """Exact wire-size matching `MiniBlockIds::write_wire`."""
        group_count = len(self.groups)
        id_bytes = max(1, ceil_div(self.bit_width, 8))
        const_group_count = sum(1 for kind, _ in self.groups if kind == "Constant")
        sparse_group_count = sum(1 for kind, _ in self.groups if kind == "Sparse")
        packed_bytes = 0
        for kind, payload in self.groups:
            if kind == "Packed" and isinstance(payload, bytes):
                packed_bytes += len(payload)
            elif kind == "Sparse" and isinstance(payload, tuple):
                packed_bytes += len(payload[2])
        kind_bytes = ceil_div(group_count, 4) if self.has_sparse else ceil_div(group_count, 8)
        sparse_meta_bytes = sparse_group_count * (id_bytes + 8)
        return 5 + kind_bytes + const_group_count * id_bytes + sparse_meta_bytes + 4 + packed_bytes
