"""Sample-based Stage-1 anchor selection, Chao2 cardinality extrapolation, and `Delta16` telemetry.

Mirrors `src/page/encode/inspect.rs` and `src/page/encode/plan.rs`:
Instead of encoding the entire block multiple times to pick the best Stage-1 `AnchorMode`, FRSE
takes a single contiguous-chunk sample (`<= 512` rows = up to 8 chunks of 64 rows, aligned to
64-row `MiniBlockIds` / 16-row `Delta16` groups) and estimates each candidate's full-block wire size:

1. **Why 64-row chunks instead of random rows?**
   Randomly picking individual rows destroys both local sorted-prefix correlation (`Delta16`)
   and constant runs (`WholeDictionary`'s 64-row RLE groups). Sampling contiguous 64-row chunks
   preserves both faithfully.
2. **Chao2 / Shen-Chao-Lin cardinality extrapolation:**
   Tracks how many *distinct chunks* each value appears in (`q1` = seen in 1 chunk, `q2` = seen in
   2 chunks) to extrapolate full-block distinct count for `WholeDictionary` without being fooled by
   local sorted runs.
3. **Page-wide `const_prefix` + `Delta16` comparison:**
   Computes the candidate page-wide `const_prefix` on the sample, then compares post-`const_prefix`
   `Delta16` against `Direct` before emitting the full block once.
"""

from __future__ import annotations

from dataclasses import dataclass

from common import AnchorMode, ceil_div, lcp_len, packed_u32_uniform_wire_bytes, packed_u32_wire_bytes
from residual import encode_residuals
from symbol import SymbolTable, train_symbol_table

CHUNK_ROWS = 64
MAX_SAMPLE_CHUNKS = 8
DELTA16_GROUP_SIZE = 16


@dataclass
class AnchorSample:
    """Single-pass contiguous-chunk sample (`<= 512` rows) feeding all Stage-1 estimators."""

    chunks: list[list[bytes]]
    sampled_rows: int
    sampled_bytes: int
    row_len_max: int
    constant_chunks: int
    unique_rows: list[bytes]
    unique_bytes: int
    max_unique_len: int
    # Cross-chunk incidence counts for Chao2 species accumulation
    q1_count: int  # Distinct values seen in exactly 1 chunk
    q2_count: int  # Distinct values seen in exactly 2 chunks
    q1_bytes: int  # Total bytes of q1 values (used to estimate bytes of unseen values)
    # Candidate page-wide constant prefix across sampled non-empty rows
    const_prefix: bytes
    # Exact post-`const_prefix` 16-row Delta16 telemetry over the sampled chunks
    delta16_lcp_saved: int
    delta16_max_prefix_len: int


@dataclass
class AnchorChoice:
    """Winning Stage-1 anchor frame selected by sample-based planning."""

    mode: AnchorMode
    const_prefix: bytes
    sampled_rows: int  # For diagnostics / learning output


def collect_anchor_sample(rows: list[bytes]) -> AnchorSample:
    """Collect up to 8 contiguous 64-row chunks aligned to 16-row `Delta16` boundaries."""
    row_count = len(rows)
    chunks: list[list[bytes]] = []

    if row_count <= CHUNK_ROWS * MAX_SAMPLE_CHUNKS:
        for start in range(0, row_count, CHUNK_ROWS):
            chunks.append(rows[start : start + CHUNK_ROWS])
    else:
        max_start_group = (row_count // DELTA16_GROUP_SIZE) - (CHUNK_ROWS // DELTA16_GROUP_SIZE)
        for chunk_idx in range(MAX_SAMPLE_CHUNKS):
            start = ((chunk_idx * max_start_group) // (MAX_SAMPLE_CHUNKS - 1)) * DELTA16_GROUP_SIZE
            chunks.append(rows[start : start + CHUNK_ROWS])

    sampled_rows = 0
    sampled_bytes = 0
    row_len_max = 0
    constant_chunks = 0

    incidence: dict[bytes, list[int]] = {}
    unique_rows: list[bytes] = []
    unique_bytes = 0
    max_unique_len = 0

    const_prefix: bytes | None = None

    for chunk_idx, chunk in enumerate(chunks):
        first_row = chunk[0]
        if all(row == first_row for row in chunk):
            constant_chunks += 1

        for row in chunk:
            sampled_rows += 1
            sampled_bytes += len(row)
            row_len_max = max(row_len_max, len(row))
            if row:
                if const_prefix is None:
                    const_prefix = row
                elif const_prefix:
                    const_prefix = const_prefix[: lcp_len(const_prefix, row)]
            entry = incidence.get(row)
            if entry is None:
                incidence[row] = [chunk_idx, 1]
                unique_rows.append(row)
                unique_bytes += len(row)
                max_unique_len = max(max_unique_len, len(row))
            elif entry[0] != chunk_idx:
                entry[0] = chunk_idx
                entry[1] += 1

    cp = const_prefix if const_prefix is not None and len(const_prefix) >= 2 else b""
    cp_len = len(cp)

    delta16_lcp_saved = 0
    delta16_max_prefix_len = 0
    for chunk in chunks:
        for group_start in range(0, len(chunk), DELTA16_GROUP_SIZE):
            group = chunk[group_start : group_start + DELTA16_GROUP_SIZE]
            prev_body: bytes | None = None
            for row in group:
                if not row:
                    continue
                body = row[cp_len:]
                if prev_body is not None:
                    plen = lcp_len(prev_body, body)
                    delta16_lcp_saved += plen
                    delta16_max_prefix_len = max(delta16_max_prefix_len, plen)
                prev_body = body

    q1_count = sum(1 for _, count in incidence.values() if count == 1)
    q2_count = sum(1 for _, count in incidence.values() if count == 2)
    q1_bytes = sum(len(row) for row, (_, count) in incidence.items() if count == 1)

    return AnchorSample(
        chunks=chunks,
        sampled_rows=sampled_rows,
        sampled_bytes=sampled_bytes,
        row_len_max=row_len_max,
        constant_chunks=constant_chunks,
        unique_rows=unique_rows,
        unique_bytes=unique_bytes,
        max_unique_len=max_unique_len,
        q1_count=q1_count,
        q2_count=q2_count,
        q1_bytes=q1_bytes,
        const_prefix=cp,
        delta16_lcp_saved=delta16_lcp_saved,
        delta16_max_prefix_len=delta16_max_prefix_len,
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
        est_unseen = (q1 / sampled_chunks) * extra_chunks
    else:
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


def _estimate_anchor_payload_wire(
    anchor_samples: list[bytes],
    anchor_scale: float,
    shared_symbol_table: SymbolTable | None,
) -> int:
    """Estimate compressed wire bytes of a `WholeDictionary` entry table."""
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
    """Sample-based Stage-1 selector choosing `WholeDictionary`, `Delta16`, or `Direct` (+ `const_prefix`)."""
    row_count = len(rows)
    if row_count < 16:
        return AnchorChoice(mode=AnchorMode.DIRECT, const_prefix=b"", sampled_rows=row_count)

    sample = collect_anchor_sample(rows)
    scale_all = row_count / max(sample.sampled_rows, 1)
    est_total_raw = round(sample.sampled_bytes * scale_all)
    if est_total_raw == 0:
        return AnchorChoice(mode=AnchorMode.DIRECT, const_prefix=b"", sampled_rows=sample.sampled_rows)

    cp = sample.const_prefix
    cp_len = len(cp)

    # --- Tier 0: WholeDictionary cardinality & MiniBlockIds estimate ---
    est_distinct, est_unique_bytes = extrapolate_whole_dict_cardinality(sample, row_count)
    group_count = ceil_div(row_count, 64)
    const_frac = sample.constant_chunks / max(len(sample.chunks), 1)
    bit_width = 0 if est_distinct <= 1 else (est_distinct - 1).bit_length()
    packed_group_bytes = 2 + ceil_div(64 * bit_width, 8)
    mini_ids_wire = round(group_count * (const_frac * 4.0 + (1.0 - const_frac) * packed_group_bytes))
    whole_dict_ram = est_unique_bytes + mini_ids_wire

    if allow_whole_dictionary and len(sample.unique_rows) < sample.sampled_rows and whole_dict_ram * 4 <= est_total_raw:
        return AnchorChoice(mode=AnchorMode.WHOLE_DICTIONARY, const_prefix=b"", sampled_rows=sample.sampled_rows)

    whole_dict_viable = (
        allow_whole_dictionary
        and len(sample.unique_rows) < sample.sampled_rows
        and est_distinct < row_count
        and (whole_dict_ram * 100 <= est_total_raw * 65 or est_distinct * 2 <= row_count)
    )

    # --- Delta16 viability: post-`const_prefix` adjacent LCP savings vs `prefix_lens` metadata ---
    delta16_sample_meta = packed_u32_uniform_wire_bytes(sample.sampled_rows, 0, sample.delta16_max_prefix_len)
    delta16_viable = sample.delta16_lcp_saved > delta16_sample_meta

    if not whole_dict_viable and not delta16_viable:
        return AnchorChoice(mode=AnchorMode.DIRECT, const_prefix=cp, sampled_rows=sample.sampled_rows)

    eval_rows = [row for chunk in sample.chunks for row in chunk]
    eval_scale = row_count / max(len(eval_rows), 1)
    eval_row_lens = [len(row) for row in eval_rows]
    eval_packed_body = packed_u32_wire_bytes(eval_row_lens) - (4 if len(eval_row_lens) > 64 else 0)
    row_lens_wire = (4 if row_count > 64 else 0) + round(eval_packed_body * eval_scale)
    cp_wire = (4 + cp_len) if cp_len > 0 else 0

    # --- Candidate 0: Direct (+ optional const_prefix) ---
    direct_bodies = [row[cp_len:] if row else b"" for row in eval_rows] if cp_len > 0 else eval_rows
    direct_res = encode_residuals(
        direct_bodies,
        target_raw_bytes=round(sum(len(row) for row in direct_bodies) * eval_scale),
        train_rounds=3,
        full_row_count=row_count,
        scale=eval_scale,
    )
    direct_wire = cp_wire + row_lens_wire + direct_res.estimated_scaled_wire_bytes(row_count, eval_scale)

    best_mode = AnchorMode.DIRECT
    best_cp = cp
    best_wire = direct_wire
    # Delta16 adds bounded 16-row reconstruction work, so require >= 5% wire savings over Direct.
    delta16_ceiling = (direct_wire * 95) // 100

    # --- Candidate 1: WholeDictionary ---
    if whole_dict_viable:
        unique_probe = sample.unique_rows[:128]
        probe_bytes = sum(len(row) for row in unique_probe)
        unique_scale = (est_unique_bytes / probe_bytes) if probe_bytes > 0 else 1.0
        anchor_pay_wire = _estimate_anchor_payload_wire(unique_probe, unique_scale, None)
        whole_dict_wire = (
            8 + packed_u32_uniform_wire_bytes(est_distinct, 0, sample.max_unique_len) + anchor_pay_wire + mini_ids_wire
        )
        if whole_dict_wire * 100 < best_wire * 96:
            best_wire = whole_dict_wire
            best_mode = AnchorMode.WHOLE_DICTIONARY
            best_cp = b""

    # --- Candidate 2: Delta16 (+ optional const_prefix) ---
    if delta16_viable:
        d16_residuals: list[bytes] = []
        for group_start in range(0, len(eval_rows), DELTA16_GROUP_SIZE):
            group = eval_rows[group_start : group_start + DELTA16_GROUP_SIZE]
            prev_body: bytes | None = None
            for row in group:
                if not row:
                    d16_residuals.append(b"")
                    continue
                body = row[cp_len:]
                plen = 0 if prev_body is None else lcp_len(prev_body, body)
                d16_residuals.append(body[plen:])
                prev_body = body
        d16_res = encode_residuals(
            d16_residuals,
            target_raw_bytes=round(sum(len(row) for row in d16_residuals) * eval_scale),
            train_rounds=3,
            full_row_count=row_count,
            scale=eval_scale,
        )
        prefix_lens_wire = packed_u32_uniform_wire_bytes(row_count, 0, sample.delta16_max_prefix_len)
        delta16_wire = (
            cp_wire + row_lens_wire + prefix_lens_wire + d16_res.estimated_scaled_wire_bytes(row_count, eval_scale)
        )
        if delta16_wire <= delta16_ceiling and delta16_wire < best_wire:
            best_mode = AnchorMode.DELTA16
            best_cp = cp

    return AnchorChoice(mode=best_mode, const_prefix=best_cp, sampled_rows=sample.sampled_rows)
