"""Top-level `AnchorMode x ResidualMode` block orchestration (`src/page/`).

Composes Stage 1 (`AnchorMode` + optional page-wide `const_prefix` chosen in `selection.py`) with
Stage 2 (`ResidualMode` chosen in `residual.py`) and exposes `O(1)` / bounded-16-row random access
via `MiniFrseBlock.decode_row`.

Note on data layout simplification:
    For clarity, this educational implementation stores strings as `list[bytes]` rather than
    contiguous flat `Vec<u8>` + prefix-sum `offsets: Vec<u32>` buffers used in production `src/`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from common import AnchorMode, ResidualMode, lcp_len, packed_u32_wire_bytes
from mini_block import MiniBlockIds
from residual import ResidualData, encode_residuals
from selection import DELTA16_GROUP_SIZE, select_anchor_mode
from symbol import SymbolTable, train_symbol_table


@dataclass
class AnchorTable:
    """Stores sorted unique dictionary entries (optionally SymbolTable-compressed on the wire)."""

    anchors: list[bytes]
    symbol_table: SymbolTable | None = None
    wire_compressed: bytes | None = None
    owns_symbol_table: bool = False

    @classmethod
    def build(cls, anchors: list[bytes], shared_symbol_table: SymbolTable | None = None) -> AnchorTable:
        flat_bytes = b"".join(anchors)
        raw_len = len(flat_bytes)
        if raw_len == 0:
            return cls(anchors=anchors)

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
        lens_wire = packed_u32_wire_bytes([len(anchor) for anchor in self.anchors])
        if self.wire_compressed is not None and self.symbol_table is not None:
            table_wire = self.symbol_table.wire_bytes() if self.owns_symbol_table else 0
            return 8 + lens_wire + table_wire + len(self.wire_compressed)
        return 8 + lens_wire + sum(len(anchor) for anchor in self.anchors)


@dataclass
class MiniFrseBlock:
    """A self-describing `AnchorMode x ResidualMode` block with `O(1)` / bounded-16-row random access."""

    anchor_mode: AnchorMode
    row_count: int
    total_raw_bytes: int
    residual: ResidualData
    const_prefix: bytes = b""  # Optional page-wide shared prefix (`Direct` or `Delta16`)
    anchor_table: AnchorTable | None = None  # WholeDictionary sorted unique entries
    mini_ids: MiniBlockIds | None = None  # WholeDictionary 64-row MiniBlockIds
    prefix_lens: list[int] = field(default_factory=list)  # Delta16 per-row adjacent LCP lengths
    row_lens: list[int] = field(default_factory=list)
    sampled_rows_for_selection: int = 0  # How many rows Stage-1 planning inspected

    @property
    def residual_mode(self) -> ResidualMode:
        return self.residual.mode

    @property
    def symbol_count(self) -> int:
        return self.residual.symbol_table.symbol_count if self.residual.symbol_table else 0

    def decode_row(self, row_id: int) -> bytes:
        """`O(1)` (`Direct`, `WholeDictionary`) or bounded-16-row (`Delta16`) random access."""
        if not (0 <= row_id < self.row_count):
            raise IndexError(row_id)
        if self.anchor_mode == AnchorMode.WHOLE_DICTIONARY:
            assert self.anchor_table is not None and self.mini_ids is not None
            return self.anchor_table.anchors[self.mini_ids.get(row_id)]
        if self.anchor_mode == AnchorMode.DIRECT:
            if self.row_lens[row_id] == 0:
                return b""
            return self.const_prefix + self.residual.decode_row(row_id)
        if self.anchor_mode == AnchorMode.DELTA16:
            if self.row_lens[row_id] == 0:
                return b""
            # Reconstruct within this row's 16-row restart group by walking from the group leader.
            group_start = (row_id // DELTA16_GROUP_SIZE) * DELTA16_GROUP_SIZE
            cur = b""
            for idx in range(group_start, row_id + 1):
                if self.row_lens[idx] == 0:
                    continue
                plen = self.prefix_lens[idx]
                cur = cur[:plen] + self.residual.decode_row(idx)
            return self.const_prefix + cur
        raise ValueError(f"unknown anchor mode: {self.anchor_mode}")

    def decode_all(self) -> list[bytes]:
        return [self.decode_row(row_id) for row_id in range(self.row_count)]

    def compressed_bytes(self) -> int:
        """Honest total compressed byte size (header + frame metadata + dict/aux + residuals)."""
        header_bytes = 16
        if self.anchor_mode == AnchorMode.WHOLE_DICTIONARY:
            assert self.anchor_table is not None and self.mini_ids is not None
            return header_bytes + self.anchor_table.wire_bytes() + self.mini_ids.wire_bytes()

        row_lens_wire = packed_u32_wire_bytes(self.row_lens)
        cp_wire = (4 + len(self.const_prefix)) if self.const_prefix else 0
        residual_wire = self.residual.wire_bytes()
        if self.anchor_mode == AnchorMode.DIRECT:
            return header_bytes + cp_wire + row_lens_wire + residual_wire
        if self.anchor_mode == AnchorMode.DELTA16:
            prefix_lens_wire = packed_u32_wire_bytes(self.prefix_lens)
            return header_bytes + cp_wire + row_lens_wire + prefix_lens_wire + residual_wire
        raise ValueError(self.anchor_mode)

    def summary(self) -> str:
        stage1 = str(self.anchor_mode)
        if self.const_prefix:
            stage1 += f"+const_prefix({len(self.const_prefix)}B)"
        residual_desc = str(self.residual.mode)
        if self.residual.mode == ResidualMode.SYMBOL and self.residual.symbol_table:
            residual_desc += (
                f"(U{int(self.residual.symbol_table.width)}, {self.residual.symbol_table.symbol_count} syms)"
            )
        if self.residual.exceptions:
            residual_desc += f"+PFOR({len(self.residual.exceptions)} ex)"
        anchor_note = ""
        if self.anchor_table and self.anchor_table.wire_compressed is not None:
            anchor_note = " [dict:Symbol]"
        ratio = self.total_raw_bytes / max(self.compressed_bytes(), 1)
        return (
            f"{stage1} x {residual_desc}{anchor_note} | "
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
        row_lens=[len(row) for row in rows],
        sampled_rows_for_selection=sampled_rows,
    )


def _exact_const_prefix(rows: list[bytes], candidate: bytes) -> bytes:
    """Verify the exact longest prefix shared by all non-empty rows, bounded by `candidate`."""
    if not candidate:
        return b""
    cp_len = len(candidate)
    for row in rows:
        if not row:
            continue
        cp_len = lcp_len(candidate[:cp_len], row)
        if cp_len == 0:
            return b""
    return candidate[:cp_len]


def _encode_delta16(rows: list[bytes], candidate_cp: bytes, sampled_rows: int) -> MiniFrseBlock:
    """Encode 16-row restart-group adjacent prefix sharing (+ optional page-wide `const_prefix`)."""
    const_prefix = _exact_const_prefix(rows, candidate_cp)
    cp_len = len(const_prefix)
    prefix_lens: list[int] = []
    residuals: list[bytes] = []
    for group_start in range(0, len(rows), DELTA16_GROUP_SIZE):
        group = rows[group_start : group_start + DELTA16_GROUP_SIZE]
        prev_body: bytes | None = None
        for row in group:
            if not row:
                prefix_lens.append(0)
                residuals.append(b"")
                continue
            body = row[cp_len:]
            if prev_body is None:
                plen = 0
            else:
                plen = lcp_len(prev_body, body)
            prefix_lens.append(plen)
            residuals.append(body[plen:])
            prev_body = body
    residual = encode_residuals(residuals)
    return MiniFrseBlock(
        anchor_mode=AnchorMode.DELTA16,
        row_count=len(rows),
        total_raw_bytes=sum(len(row) for row in rows),
        residual=residual,
        const_prefix=const_prefix,
        prefix_lens=prefix_lens,
        row_lens=[len(row) for row in rows],
        sampled_rows_for_selection=sampled_rows,
    )


def _encode_direct(rows: list[bytes], candidate_cp: bytes, sampled_rows: int) -> MiniFrseBlock:
    const_prefix = _exact_const_prefix(rows, candidate_cp)
    cp_len = len(const_prefix)
    residuals = [row[cp_len:] if row else b"" for row in rows] if cp_len > 0 else rows
    residual = encode_residuals(residuals)
    return MiniFrseBlock(
        anchor_mode=AnchorMode.DIRECT,
        row_count=len(rows),
        total_raw_bytes=sum(len(row) for row in rows),
        residual=residual,
        const_prefix=const_prefix,
        row_lens=[len(row) for row in rows],
        sampled_rows_for_selection=sampled_rows,
    )


def encode_block(rows: list[bytes]) -> MiniFrseBlock:
    """Encode a block: choose Stage-1 mode via sample-based planning, then encode once."""
    if not rows:
        return MiniFrseBlock(AnchorMode.DIRECT, 0, 0, ResidualData(ResidualMode.EMPTY, 0))

    choice = select_anchor_mode(rows)
    if choice.mode == AnchorMode.WHOLE_DICTIONARY:
        block = _encode_whole_dictionary(rows, choice.sampled_rows)
        if block is not None:
            return block
        # The sample looked low-cardinality but the full block isn't: choose again without it.
        choice = select_anchor_mode(rows, allow_whole_dictionary=False)
    if choice.mode == AnchorMode.DELTA16:
        return _encode_delta16(rows, choice.const_prefix, choice.sampled_rows)
    return _encode_direct(rows, choice.const_prefix, choice.sampled_rows)
