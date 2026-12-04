"""Sample-based MDL anchor selection, Chao2 cardinality extrapolation, and LCP prefix mining.

Mirrors `src/block/encode/select.rs`:
Instead of encoding the entire block 4 times to pick the best Phase-1 `AnchorMode`, FRSE takes a
single contiguous-chunk sample (`<= 512` rows = up to 16 chunks of 32 rows, aligned to 8-row
`Stride8` groups) and estimates each candidate's full-block wire size:

1. **Why 32-row chunks instead of random rows?**
   Randomly picking individual rows destroys both local sorted-prefix correlation (`Stride8Prefix`)
   and constant runs (`WholeDictionary`'s 64-row RLE groups). Sampling contiguous 32-row chunks
   aligned to multiples of 8 preserves both faithfully.
2. **Chao2 / Shen-Chao-Lin cardinality extrapolation:**
   Tracks how many *distinct chunks* each value appears in (`q1` = seen in 1 chunk, `q2` = seen in
   2 chunks) to extrapolate full-block distinct count for `WholeDictionary` without being fooled by
   local sorted runs.
3. **Holdout split-sample prefix mining:**
   Mines frequent prefixes on even chunks (`mine_rows`) and evaluates them on odd chunks
   (`eval_rows`) so `PrefixDictionary` only wins when its mined prefixes actually generalize.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

from common import AnchorMode, ceil_div, lcp_len, packed_u32_uniform_wire_bytes, packed_u32_wire_bytes
from residual import encode_residuals
from symbol import SymbolTable, train_symbol_table

CHUNK_ROWS = 32
MAX_SAMPLE_CHUNKS = 16


@dataclass
class AnchorSample:
    """Single-pass contiguous-chunk sample (`<= 512` rows) feeding all Phase-1 estimators."""

    chunks: list[list[bytes]]
    sampled_rows: int
    sampled_bytes: int
    max_row_len: int
    constant_chunks: int
    unique_rows: list[bytes]
    unique_bytes: int
    max_unique_len: int
    # Cross-chunk incidence counts for Chao2 species accumulation
    q1_count: int  # Distinct values seen in exactly 1 chunk
    q2_count: int  # Distinct values seen in exactly 2 chunks
    q1_bytes: int  # Total bytes of q1 values (used to estimate bytes of unseen values)
    # Exact 8-row Stride8Prefix telemetry over the sampled chunks
    stride8_groups: int
    stride8_lcp_saved: int
    stride8_max_prefix_len: int


@dataclass
class AnchorChoice:
    """Winning Phase-1 anchor frame selected by sample-based MDL."""

    mode: AnchorMode
    prefixes: list[bytes]  # Populated only when `mode == AnchorMode.PREFIX_DICTIONARY`
    sampled_rows: int  # For diagnostics / learning output


def collect_anchor_sample(rows: list[bytes]) -> AnchorSample:
    """Collect up to 16 contiguous 32-row chunks aligned to 8-row `Stride8` boundaries."""
    row_count = len(rows)
    chunks: list[list[bytes]] = []

    if row_count <= CHUNK_ROWS * MAX_SAMPLE_CHUNKS:
        for start in range(0, row_count, CHUNK_ROWS):
            chunks.append(rows[start : start + CHUNK_ROWS])
    else:
        # Spread 16 chunks evenly across the block, snapped to 8-row Stride8 group boundaries
        max_start_8group = (row_count // 8) - (CHUNK_ROWS // 8)
        for chunk_idx in range(MAX_SAMPLE_CHUNKS):
            start = ((chunk_idx * max_start_8group) // (MAX_SAMPLE_CHUNKS - 1)) * 8
            chunks.append(rows[start : start + CHUNK_ROWS])

    sampled_rows = 0
    sampled_bytes = 0
    max_row_len = 0
    constant_chunks = 0

    # Map distinct row -> [last_chunk_idx, chunk_incidence_count]
    incidence: dict[bytes, list[int]] = {}
    unique_rows: list[bytes] = []
    unique_bytes = 0
    max_unique_len = 0

    stride8_groups = 0
    stride8_lcp_saved = 0
    stride8_max_prefix_len = 0

    for chunk_idx, chunk in enumerate(chunks):
        first_row = chunk[0]
        if all(row == first_row for row in chunk):
            constant_chunks += 1

        for row in chunk:
            sampled_rows += 1
            sampled_bytes += len(row)
            max_row_len = max(max_row_len, len(row))
            entry = incidence.get(row)
            if entry is None:
                incidence[row] = [chunk_idx, 1]
                unique_rows.append(row)
                unique_bytes += len(row)
                max_unique_len = max(max_unique_len, len(row))
            elif entry[0] != chunk_idx:
                entry[0] = chunk_idx
                entry[1] += 1

        # Exact Stride8Prefix LCP telemetry across the 4 aligned 8-row groups in this chunk
        for group_start in range(0, len(chunk), 8):
            group = chunk[group_start : group_start + 8]
            stride8_groups += 1
            anchor = group[0]
            stride8_max_prefix_len = max(stride8_max_prefix_len, min(len(anchor), 0xFFFF))
            for row in group[1:]:
                prefix_len = min(lcp_len(anchor, row), 0xFFFF)
                stride8_lcp_saved += prefix_len
                stride8_max_prefix_len = max(stride8_max_prefix_len, prefix_len)

    q1_count = sum(1 for _, count in incidence.values() if count == 1)
    q2_count = sum(1 for _, count in incidence.values() if count == 2)
    q1_bytes = sum(len(row) for row, (_, count) in incidence.items() if count == 1)

    return AnchorSample(
        chunks=chunks,
        sampled_rows=sampled_rows,
        sampled_bytes=sampled_bytes,
        max_row_len=max_row_len,
        constant_chunks=constant_chunks,
        unique_rows=unique_rows,
        unique_bytes=unique_bytes,
        max_unique_len=max_unique_len,
        q1_count=q1_count,
        q2_count=q2_count,
        q1_bytes=q1_bytes,
        stride8_groups=stride8_groups,
        stride8_lcp_saved=stride8_lcp_saved,
        stride8_max_prefix_len=stride8_max_prefix_len,
    )


def extrapolate_whole_dict_cardinality(sample: AnchorSample, row_count: int) -> tuple[int, int]:
    """Chao2 / Shen-Chao-Lin (2004) species accumulation estimating `(distinct, unique_bytes)`.

    Exact whenever the whole block was sampled (`sampled_rows >= row_count`) or no singletons exist.
    Uses cross-chunk incidence (`q1`, `q2`) so sorted runs inside a chunk don't distort cardinality.
    """
    seen_distinct = len(sample.unique_rows)
    if sample.sampled_rows >= row_count or sample.q1_count == 0:
        return seen_distinct, sample.unique_bytes

    sampled_chunks = float(len(sample.chunks))
    extra_chunks = max(0.0, (row_count / float(CHUNK_ROWS)) - sampled_chunks)
    q1 = float(sample.q1_count)
    q2 = float(sample.q2_count)

    if sample.q2_count == 0:
        # Zero cross-chunk repeats (e.g. all-unique or strictly sorted) -> linear growth per chunk
        est_unseen = (q1 / sampled_chunks) * extra_chunks
    else:
        # Chao2 upper bound on unseen distinct values, then Shen-Chao-Lin accumulation curve
        unseen_cap = min(
            ((sampled_chunks - 1.0) / sampled_chunks) * (q1 * (q1 - 1.0)) / (2.0 * (q2 + 1.0)),
            float(row_count - seen_distinct),
        )
        if unseen_cap <= 0.0:
            est_unseen = 0.0
        else:
            discovery_prob = min(1.0, max(0.0, q1 / (sampled_chunks * unseen_cap)))
            est_unseen = unseen_cap * (1.0 - (1.0 - discovery_prob) ** extra_chunks)

    est_distinct = max(seen_distinct, min(row_count, round(seen_distinct + est_unseen)))
    avg_q1_len = sample.q1_bytes / max(q1, 1.0)
    est_unique_bytes = sample.unique_bytes + round(est_unseen * avg_q1_len)
    return est_distinct, est_unique_bytes


def mine_frequent_prefixes(sample_rows: list[bytes], full_row_count: int, min_len: int = 12) -> list[bytes]:
    """Mine up to 255 prefix-free frequent prefixes via monotone-stack LCP intervals.

    Why prefix-free?
        If `prefixes` is sorted and prefix-free (no entry is a prefix of another), then for any
        row `row`, if a matching prefix `prefix` exists (`prefix <= row`), NO other entry `other`
        can sit between `prefix` and `row` (any `prefix < other <= row` would itself start with
        `prefix`, violating prefix-freeness!). Therefore a single `bisect_right(prefixes, row) - 1`
        finds the unique matching prefix!
    """
    sample_len = len(sample_rows)
    if sample_len < 16:
        return []
    min_support = max(4, sample_len // 64)
    sorted_rows = sorted(sample_rows)

    # Monotone stack invariant: entries `(interval_start, depth)` have strictly increasing depth.
    # Whenever `next_lcp` drops below `stack[-1][1]`, every popped entry closes a maximal interval
    # `[interval_start..=row_idx]` whose rows share `sorted_rows[interval_start][:depth]`, and
    # `start = interval_start` carries the left boundary forward for any shallower interval next.
    stack: list[tuple[int, int]] = []
    candidates: list[tuple[bytes, int]] = []
    for row_idx in range(sample_len):
        next_lcp = min(lcp_len(sorted_rows[row_idx], sorted_rows[row_idx + 1]), 256) if row_idx + 1 < sample_len else 0
        start = row_idx
        while stack and stack[-1][1] > next_lcp:
            interval_start, depth = stack.pop()
            count = row_idx - interval_start + 1
            if depth >= min_len and count >= min_support:
                candidates.append((sorted_rows[interval_start][:depth], count * (depth - 4)))
            start = interval_start
        if next_lcp >= min_len and (not stack or stack[-1][1] < next_lcp):
            stack.append((start, next_lcp))

    if not candidates:
        return []

    # Greedily select up to 255 highest-scoring prefix-free prefixes (slot 0 is reserved for b"")
    candidates.sort(key=lambda item: (-item[1], item[0]))
    selected: list[bytes] = []
    for prefix, _ in candidates:
        if len(selected) >= 255:
            break
        if any(existing.startswith(prefix) or prefix.startswith(existing) for existing in selected):
            continue
        selected.append(prefix)
    selected.sort()

    # Profit check scaled to `full_row_count`: matched bytes must beat dict + 1B/row anchor IDs
    matched_bytes = 0
    for row in sample_rows:
        pos = bisect_right(selected, row)
        if pos > 0 and row.startswith(selected[pos - 1]):
            matched_bytes += len(selected[pos - 1])
    dictionary_bytes = sum(len(prefix) for prefix in selected)
    est_matched_full = round(matched_bytes * (full_row_count / sample_len))
    return selected if est_matched_full > dictionary_bytes + len(selected) * 4 + full_row_count else []


def _estimate_anchor_payload_wire(
    anchor_samples: list[bytes],
    anchor_scale: float,
    shared_symbol_table: SymbolTable | None,
) -> int:
    """Estimate compressed wire bytes of an anchor table (reusing `shared_symbol_table` if free)."""
    flat_bytes = b"".join(anchor_samples)
    raw_full = round(len(flat_bytes) * anchor_scale)
    if not flat_bytes:
        return 0

    symbol_table = shared_symbol_table
    owns_table = False
    if symbol_table is None:
        if raw_full < 128:
            return raw_full
        symbol_table = train_symbol_table(anchor_samples, target_raw_bytes=raw_full, train_rounds=3)
        owns_table = True

    if symbol_table is not None and symbol_table.covers(flat_bytes):
        compressed = symbol_table.pack_tokens(symbol_table.tokenize(flat_bytes))
        extra_dict_wire = symbol_table.wire_bytes() if owns_table else 0
        return min(raw_full, extra_dict_wire + round(len(compressed) * anchor_scale))
    return raw_full


def select_anchor_mode(rows: list[bytes], allow_whole_dictionary: bool = True) -> AnchorChoice:
    """Sample-based MDL selector choosing `WholeDictionary`, `Stride8Prefix`, `PrefixDictionary`, or `Direct`."""
    row_count = len(rows)
    if row_count < 16:
        return AnchorChoice(mode=AnchorMode.DIRECT, prefixes=[], sampled_rows=row_count)

    sample = collect_anchor_sample(rows)
    scale_all = row_count / max(sample.sampled_rows, 1)
    est_total_raw = round(sample.sampled_bytes * scale_all)
    if est_total_raw == 0:
        return AnchorChoice(mode=AnchorMode.DIRECT, prefixes=[], sampled_rows=sample.sampled_rows)

    # --- Pre-filter 1: WholeDictionary cardinality & MiniBlockIds estimate ---
    est_distinct, est_unique_bytes = extrapolate_whole_dict_cardinality(sample, row_count)
    group_count = ceil_div(row_count, 64)
    const_frac = sample.constant_chunks / max(len(sample.chunks), 1)
    bit_width = 0 if est_distinct <= 1 else (est_distinct - 1).bit_length()
    packed_group_bytes = 2 + ceil_div(64 * bit_width, 8)
    mini_ids_wire = round(group_count * (const_frac * 4.0 + (1.0 - const_frac) * packed_group_bytes))
    whole_dict_ram = est_unique_bytes + mini_ids_wire

    # Fast-accept obvious low-cardinality columns (>= 4x smaller before even compressing anchors)
    if allow_whole_dictionary and len(sample.unique_rows) < sample.sampled_rows and whole_dict_ram * 4 <= est_total_raw:
        return AnchorChoice(mode=AnchorMode.WHOLE_DICTIONARY, prefixes=[], sampled_rows=sample.sampled_rows)

    whole_dict_viable = (
        allow_whole_dictionary
        and len(sample.unique_rows) < sample.sampled_rows
        and est_distinct < row_count
        and (whole_dict_ram * 100 <= est_total_raw * 65 or est_distinct * 2 <= row_count)
    )

    # --- Pre-filter 2: Stride8Prefix local LCP vs prefix_lens metadata ---
    stride8_sample_meta = (
        packed_u32_uniform_wire_bytes(sample.sampled_rows, 0, sample.stride8_max_prefix_len)
        + sample.stride8_groups * 4
    )
    stride8_viable = sample.stride8_lcp_saved > stride8_sample_meta

    # --- Holdout split: mine prefixes on even chunks, evaluate all candidates on odd chunks ---
    use_holdout = len(sample.chunks) >= 4 and sample.sampled_rows >= 128
    if use_holdout:
        mine_rows = [row for idx, chunk in enumerate(sample.chunks) if idx % 2 == 0 for row in chunk]
        eval_rows = [row for idx, chunk in enumerate(sample.chunks) if idx % 2 == 1 for row in chunk]
    else:
        mine_rows = [row for chunk in sample.chunks for row in chunk]
        eval_rows = mine_rows

    # --- Pre-filter 3: PrefixDictionary LCP-interval mining ---
    mined_prefixes = mine_frequent_prefixes(mine_rows, row_count)
    if not whole_dict_viable and not stride8_viable and not mined_prefixes:
        return AnchorChoice(mode=AnchorMode.DIRECT, prefixes=[], sampled_rows=sample.sampled_rows)

    eval_scale = row_count / max(len(eval_rows), 1)
    eval_row_lens = [len(row) for row in eval_rows]
    eval_packed_body = packed_u32_wire_bytes(eval_row_lens) - (4 if len(eval_row_lens) > 64 else 0)
    row_lens_wire = (4 if row_count > 64 else 0) + round(eval_packed_body * eval_scale)
    probe_rounds = 3 if use_holdout else 4

    # --- Candidate 0: Direct (baseline) ---
    direct_res = encode_residuals(
        eval_rows,
        target_raw_bytes=round(sum(len(row) for row in eval_rows) * eval_scale),
        train_rounds=probe_rounds,
        full_row_count=row_count,
        scale=eval_scale,
    )
    direct_wire = row_lens_wire + direct_res.estimated_scaled_wire_bytes(row_count, eval_scale)

    best_mode = AnchorMode.DIRECT
    best_prefixes: list[bytes] = []
    best_wire = direct_wire
    # Prefix frames add a second decode hop (anchor + residual), so require >= 5% win over Direct
    prefix_ceiling = (direct_wire * 95) // 100

    # --- Candidate 1: WholeDictionary ---
    if whole_dict_viable:
        unique_probe = sample.unique_rows[:128]
        probe_bytes = sum(len(row) for row in unique_probe)
        unique_scale = (est_unique_bytes / probe_bytes) if probe_bytes > 0 else 1.0
        anchor_pay_wire = _estimate_anchor_payload_wire(unique_probe, unique_scale, None)
        whole_dict_wire = (
            8 + packed_u32_uniform_wire_bytes(est_distinct, 0, sample.max_unique_len) + anchor_pay_wire + mini_ids_wire
        )
        if whole_dict_wire < best_wire:
            best_wire = whole_dict_wire
            best_mode = AnchorMode.WHOLE_DICTIONARY
            best_prefixes = []

    # --- Candidate 2: Stride8Prefix ---
    if stride8_viable:
        s8_anchors: list[bytes] = []
        s8_residuals: list[bytes] = []
        for group_start in range(0, len(eval_rows), 8):
            group = eval_rows[group_start : group_start + 8]
            anchor = group[0]
            s8_anchors.append(anchor)
            for row in group:
                prefix_len = min(lcp_len(anchor, row), 0xFFFF)
                s8_residuals.append(row[prefix_len:])
        s8_res = encode_residuals(
            s8_residuals,
            extra_anchors=s8_anchors,
            target_raw_bytes=round(sum(len(row) for row in s8_residuals) * eval_scale),
            train_rounds=probe_rounds,
            full_row_count=row_count,
            scale=eval_scale,
        )
        anchor_pay_wire = _estimate_anchor_payload_wire(s8_anchors, eval_scale, s8_res.symbol_table)
        anchor_count_full = ceil_div(row_count, 8)
        max_anchor_len = max((len(anchor) for anchor in s8_anchors), default=0)
        anchor_table_wire = (
            8 + packed_u32_uniform_wire_bytes(anchor_count_full, 0, max_anchor_len) + anchor_pay_wire
        )
        prefix_lens_wire = packed_u32_uniform_wire_bytes(row_count, 0, sample.stride8_max_prefix_len)
        stride8_wire = (
            row_lens_wire
            + prefix_lens_wire
            + anchor_table_wire
            + s8_res.estimated_scaled_wire_bytes(row_count, eval_scale)
        )
        if stride8_wire <= prefix_ceiling and stride8_wire < best_wire:
            best_wire = stride8_wire
            best_mode = AnchorMode.STRIDE8_PREFIX
            best_prefixes = []

    # --- Candidate 3: PrefixDictionary ---
    if mined_prefixes:
        pd_residuals: list[bytes] = []
        for row in eval_rows:
            pos = bisect_right(mined_prefixes, row)
            if pos > 0 and row.startswith(mined_prefixes[pos - 1]):
                pd_residuals.append(row[len(mined_prefixes[pos - 1]) :])
            else:
                pd_residuals.append(row)
        pd_res = encode_residuals(
            pd_residuals,
            extra_anchors=mined_prefixes,
            target_raw_bytes=round(sum(len(row) for row in pd_residuals) * eval_scale),
            train_rounds=probe_rounds,
            full_row_count=row_count,
            scale=eval_scale,
        )
        # Prefix dictionary table is fixed size (<= 255 prefixes), so its scale is 1.0
        anchor_pay_wire = _estimate_anchor_payload_wire(mined_prefixes, 1.0, pd_res.symbol_table)
        anchor_table_wire = (
            8 + packed_u32_wire_bytes([0, *(len(prefix) for prefix in mined_prefixes)]) + anchor_pay_wire
        )
        prefix_dict_wire = (
            row_lens_wire + row_count + anchor_table_wire + pd_res.estimated_scaled_wire_bytes(row_count, eval_scale)
        )
        if prefix_dict_wire <= prefix_ceiling and prefix_dict_wire < best_wire:
            best_mode = AnchorMode.PREFIX_DICTIONARY
            best_prefixes = mined_prefixes

    return AnchorChoice(mode=best_mode, prefixes=best_prefixes, sampled_rows=sample.sampled_rows)
