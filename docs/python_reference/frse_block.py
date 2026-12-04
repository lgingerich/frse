"""Top-level `AnchorFrame x UniformResidualCodec` block orchestration (`src/block/`).

Composes Phase 1 (`AnchorMode` chosen via sample-based MDL in `selection.py`) with Phase 2
(`ResidualMode` chosen in `residual.py`) and exposes strict O(1) 1-hop random access via
`MiniFrseBlock.decode_row`.

Note on data layout simplification:
    For clarity, this educational implementation stores strings as `list[bytes]` rather than
    contiguous flat `Vec<u8>` + prefix-sum `offsets: Vec<u32>` buffers used in production `src/`.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field

from common import AnchorMode, ResidualMode, compact_width, lcp_len
from mini_block import MiniBlockIds
from residual import ResidualData, encode_residuals
from selection import select_anchor_mode
from symbol import SymbolTable, train_symbol_table


@dataclass
class AnchorTable:
    """Stores anchors (optionally SymbolTable-compressed on the wire, materialized once at load)."""

    anchors: list[bytes]
    symbol_table: SymbolTable | None = None
    wire_compressed: bytes | None = None
    owns_symbol_table: bool = False  # True if the residual stream did not already pay for it

    @classmethod
    def build(cls, anchors: list[bytes], shared_symbol_table: SymbolTable | None = None) -> AnchorTable:
        flat_bytes = b"".join(anchors)
        raw_len = len(flat_bytes)
        if raw_len == 0:
            return cls(anchors=anchors)

        # Reuse the residual stream's SymbolTable for free if present; otherwise train a dedicated
        # SymbolTable for WholeDictionary or large anchor tables (>= 128B).
        symbol_table = shared_symbol_table
        owns_symbol_table = False
        if symbol_table is None and raw_len >= 128:
            symbol_table = train_symbol_table(anchors)
            owns_symbol_table = True

        if symbol_table is not None and symbol_table.covers(flat_bytes):
            compressed = symbol_table.pack_tokens(symbol_table.tokenize(flat_bytes))
            extra_table_cost = symbol_table.wire_bytes() if owns_symbol_table else 0
            if extra_table_cost + len(compressed) < raw_len:
                return cls(
                    anchors=anchors,
                    symbol_table=symbol_table,
                    wire_compressed=compressed,
                    owns_symbol_table=owns_symbol_table,
                )
        return cls(anchors=anchors)

    def wire_bytes(self) -> int:
        max_len = max((len(anchor) for anchor in self.anchors), default=0)
        lens_wire = len(self.anchors) * compact_width(max_len)
        if self.wire_compressed is not None and self.symbol_table is not None:
            table_wire = self.symbol_table.wire_bytes() if self.owns_symbol_table else 0
            return 8 + lens_wire + table_wire + len(self.wire_compressed)
        return 8 + lens_wire + sum(len(anchor) for anchor in self.anchors)


@dataclass
class MiniFrseBlock:
    """A self-describing `AnchorFrame x UniformResidualCodec` block with O(1) random access."""

    anchor_mode: AnchorMode
    row_count: int
    total_raw_bytes: int
    residual: ResidualData
    anchor_table: AnchorTable | None = None
    mini_ids: MiniBlockIds | None = None  # WholeDictionary
    prefix_lens: list[int] = field(default_factory=list)  # Stride8Prefix
    row_anchors: list[int] = field(default_factory=list)  # PrefixDictionary (1B/row; 0 => b"")
    max_row_len: int = 0
    sampled_rows_for_selection: int = 0  # How many rows sample-based MDL inspected

    @property
    def residual_mode(self) -> ResidualMode:
        return self.residual.mode

    @property
    def symbol_count(self) -> int:
        return self.residual.symbol_table.symbol_count if self.residual.symbol_table else 0

    def decode_row(self, row_id: int) -> bytes:
        """Strict O(1) 1-hop random access: at most 1 anchor lookup + 1 residual decode."""
        if not (0 <= row_id < self.row_count):
            raise IndexError(row_id)
        if self.anchor_mode == AnchorMode.WHOLE_DICTIONARY:
            assert self.anchor_table is not None and self.mini_ids is not None
            return self.anchor_table.anchors[self.mini_ids.get(row_id)]
        if self.anchor_mode == AnchorMode.DIRECT:
            return self.residual.decode_row(row_id)
        if self.anchor_mode == AnchorMode.STRIDE8_PREFIX:
            assert self.anchor_table is not None
            # Row `row_id` always shares its prefix with anchor `row_id // 8` (no anchor-ID array!)
            anchor = self.anchor_table.anchors[row_id >> 3]
            return anchor[: self.prefix_lens[row_id]] + self.residual.decode_row(row_id)
        if self.anchor_mode == AnchorMode.PREFIX_DICTIONARY:
            assert self.anchor_table is not None
            # Anchor 0 is always b"", and rows always match the full anchor (zero prefix_lens!)
            anchor = self.anchor_table.anchors[self.row_anchors[row_id]]
            return anchor + self.residual.decode_row(row_id)
        raise ValueError(f"unknown anchor mode: {self.anchor_mode}")

    def decode_all(self) -> list[bytes]:
        return [self.decode_row(row_id) for row_id in range(self.row_count)]

    def compressed_bytes(self) -> int:
        """Honest total compressed byte size (header + frame metadata + anchors + residuals)."""
        header_bytes = 16
        if self.anchor_mode == AnchorMode.WHOLE_DICTIONARY:
            assert self.anchor_table is not None and self.mini_ids is not None
            return header_bytes + self.anchor_table.wire_bytes() + self.mini_ids.wire_bytes()

        row_lens_wire = 1 + self.row_count * compact_width(self.max_row_len)
        residual_wire = self.residual.wire_bytes()
        if self.anchor_mode == AnchorMode.DIRECT:
            return header_bytes + row_lens_wire + residual_wire
        if self.anchor_mode == AnchorMode.STRIDE8_PREFIX:
            assert self.anchor_table is not None
            max_prefix_len = max(self.prefix_lens, default=0)
            prefix_lens_wire = 1 + self.row_count * compact_width(max_prefix_len)
            return header_bytes + row_lens_wire + prefix_lens_wire + self.anchor_table.wire_bytes() + residual_wire
        if self.anchor_mode == AnchorMode.PREFIX_DICTIONARY:
            assert self.anchor_table is not None
            return header_bytes + row_lens_wire + self.row_count + self.anchor_table.wire_bytes() + residual_wire
        raise ValueError(self.anchor_mode)

    def summary(self) -> str:
        residual_desc = str(self.residual.mode)
        if self.residual.mode == ResidualMode.SYMBOL and self.residual.symbol_table:
            residual_desc += (
                f"(U{int(self.residual.symbol_table.width)}, {self.residual.symbol_table.symbol_count} syms)"
            )
        if self.residual.exceptions:
            residual_desc += f"+PFOR({len(self.residual.exceptions)} ex)"
        anchor_note = ""
        if self.anchor_table and self.anchor_table.wire_compressed is not None:
            anchor_note = " [anchors:Symbol]"
        ratio = self.total_raw_bytes / max(self.compressed_bytes(), 1)
        return (
            f"{self.anchor_mode} x {residual_desc}{anchor_note} | "
            f"{self.total_raw_bytes:,}B -> {self.compressed_bytes():,}B ({ratio:.2f}x)"
        )


# Limits that make `WholeDictionary` give up mid-encode (`src/config.rs`). Sampling can miss a
# high-cardinality column, so the full pass checks again and returns `None` to trigger re-selection.
WHOLE_DICTIONARY_FALLBACK_MIN_ROWS = 256  # Smaller blocks never abort
WHOLE_DICTIONARY_MAX_DISTINCT_PCT = 65  # Abort once distinct values exceed 65% of rows
WHOLE_DICTIONARY_MAX_ANCHOR_BYTES = 16 * 1024 * 1024  # Abort once distinct values exceed 16 MiB


def _encode_whole_dictionary(rows: list[bytes], sampled_rows: int) -> MiniFrseBlock | None:
    """Encode a whole-value dictionary, or return `None` if the block has too many distinct values."""
    can_abort = len(rows) >= WHOLE_DICTIONARY_FALLBACK_MIN_ROWS
    max_distinct = len(rows) * WHOLE_DICTIONARY_MAX_DISTINCT_PCT // 100
    unique_to_id: dict[bytes, int] = {}
    anchors: list[bytes] = []
    anchor_bytes = 0
    ids: list[int] = []
    for row in rows:
        anchor_id = unique_to_id.get(row)
        if anchor_id is None:
            anchor_bytes += len(row)
            if can_abort and (len(anchors) + 1 > max_distinct or anchor_bytes > WHOLE_DICTIONARY_MAX_ANCHOR_BYTES):
                return None
            anchor_id = len(anchors)
            unique_to_id[row] = anchor_id
            anchors.append(row)
        ids.append(anchor_id)
    if len(anchors) > 1:
        order = sorted(range(len(anchors)), key=anchors.__getitem__)
        remap = [0] * len(anchors)
        for new_id, old_id in enumerate(order):
            remap[old_id] = new_id
        anchors = [anchors[old_id] for old_id in order]
        ids = [remap[anchor_id] for anchor_id in ids]
    return MiniFrseBlock(
        anchor_mode=AnchorMode.WHOLE_DICTIONARY,
        row_count=len(rows),
        total_raw_bytes=sum(len(row) for row in rows),
        residual=ResidualData(mode=ResidualMode.EMPTY, row_count=len(rows)),
        anchor_table=AnchorTable.build(anchors),
        mini_ids=MiniBlockIds.encode(ids, len(anchors)),
        max_row_len=max((len(row) for row in rows), default=0),
        sampled_rows_for_selection=sampled_rows,
    )


def _encode_prefix_frame_payload(anchors: list[bytes], residuals: list[bytes]) -> tuple[ResidualData, AnchorTable]:
    """Shared back half of both prefix modes (`encode_prefix_frame_payload` in `src/block/encode/mod.rs`).

    Encodes the residuals, then builds the anchor table, compressing the anchors with the residuals'
    `SymbolTable` when that helps. The table is trained on the anchors too so it covers both.
    """
    residual = encode_residuals(residuals, extra_anchors=anchors)
    return residual, AnchorTable.build(anchors, shared_symbol_table=residual.symbol_table)


def _encode_stride8_prefix(rows: list[bytes], sampled_rows: int) -> MiniFrseBlock:
    anchors: list[bytes] = []
    prefix_lens: list[int] = []
    residuals: list[bytes] = []
    for group_start in range(0, len(rows), 8):
        group = rows[group_start : group_start + 8]
        anchor = group[0]  # First row of each 8-row group becomes the anchor (its residual is b"")
        anchors.append(anchor)
        for row in group:
            prefix_len = min(lcp_len(anchor, row), 0xFFFF)
            prefix_lens.append(prefix_len)
            residuals.append(row[prefix_len:])
    residual, anchor_table = _encode_prefix_frame_payload(anchors, residuals)
    return MiniFrseBlock(
        anchor_mode=AnchorMode.STRIDE8_PREFIX,
        row_count=len(rows),
        total_raw_bytes=sum(len(row) for row in rows),
        residual=residual,
        anchor_table=anchor_table,
        prefix_lens=prefix_lens,
        max_row_len=max((len(row) for row in rows), default=0),
        sampled_rows_for_selection=sampled_rows,
    )


def _encode_prefix_dictionary(
    rows: list[bytes],
    prefixes: list[bytes],
    sampled_rows: int,
) -> MiniFrseBlock:
    anchors = [b"", *prefixes]  # Slot 0 is always b"" so unmatched rows need no special sentinel
    row_anchors: list[int] = []
    residuals: list[bytes] = []
    for row in rows:
        pos = bisect_right(prefixes, row)
        if pos > 0 and row.startswith(prefixes[pos - 1]):
            row_anchors.append(pos)  # +1 offset because anchors[0] == b""
            residuals.append(row[len(prefixes[pos - 1]) :])
        else:
            row_anchors.append(0)
            residuals.append(row)
    residual, anchor_table = _encode_prefix_frame_payload(anchors, residuals)
    return MiniFrseBlock(
        anchor_mode=AnchorMode.PREFIX_DICTIONARY,
        row_count=len(rows),
        total_raw_bytes=sum(len(row) for row in rows),
        residual=residual,
        anchor_table=anchor_table,
        row_anchors=row_anchors,
        max_row_len=max((len(row) for row in rows), default=0),
        sampled_rows_for_selection=sampled_rows,
    )


def _encode_direct(rows: list[bytes], sampled_rows: int) -> MiniFrseBlock:
    residual = encode_residuals(rows)
    return MiniFrseBlock(
        anchor_mode=AnchorMode.DIRECT,
        row_count=len(rows),
        total_raw_bytes=sum(len(row) for row in rows),
        residual=residual,
        max_row_len=max((len(row) for row in rows), default=0),
        sampled_rows_for_selection=sampled_rows,
    )


def encode_block(rows: list[bytes]) -> MiniFrseBlock:
    """Encode a block: choose Phase-1 mode via sample-based MDL, then encode the full block once."""
    if not rows:
        return MiniFrseBlock(AnchorMode.DIRECT, 0, 0, ResidualData(ResidualMode.EMPTY, 0))

    # Phase 1 selection happens on <= 512 sampled rows, so the full block is only encoded once!
    choice = select_anchor_mode(rows)
    if choice.mode == AnchorMode.WHOLE_DICTIONARY:
        block = _encode_whole_dictionary(rows, choice.sampled_rows)
        if block is not None:
            return block
        # The sample looked low-cardinality but the full block isn't: choose again without it.
        choice = select_anchor_mode(rows, allow_whole_dictionary=False)
    if choice.mode == AnchorMode.STRIDE8_PREFIX:
        return _encode_stride8_prefix(rows, choice.sampled_rows)
    if choice.mode == AnchorMode.PREFIX_DICTIONARY:
        return _encode_prefix_dictionary(rows, choice.prefixes, choice.sampled_rows)
    return _encode_direct(rows, choice.sampled_rows)
