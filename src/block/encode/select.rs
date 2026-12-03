//! Contiguous 32-row chunk sampling, Chao2 cardinality extrapolation, LCP-interval prefix mining,
//! and holdout sample-based MDL anchor selection.

use std::collections::HashMap;
use std::sync::Arc;

use super::{SymChoice, select_sym_dict_scaled, try_encode_radix4, try_encode_radix64};
use crate::block::ResidualData;
use crate::codecs::radix::{RadixExceptions, RadixSample, discover_radix64_sample};
use crate::codecs::sym::{SeedDictionary, SymDict, SymEncoder, SymScratchSlot};
use crate::config::CodecConfig;
use crate::util::bytes::{lcp_len, mask_popcount};
use crate::util::input::RowSource;
use crate::util::wire::{compact_u32_lens_wire_bytes_for, compact_width};

/// Owned `(SymDict, SymEncoder)` trained during full-block MDL probing that can be reused
/// directly by the final block encoder without re-training.
pub(super) type TrainedSym = (Arc<SymDict>, Box<SymEncoder>);

/// Selected anchor framing mode for a block.
pub(super) enum AnchorChoice<'a> {
    WholeDict,
    Stride8Prefix(Option<TrainedSym>),
    PrefixDict {
        prefixes: Vec<&'a [u8]>,
        trained_sym: Option<TrainedSym>,
    },
    Direct(Option<TrainedSym>),
}

/// Fused contiguous-block sample (`<= 512` rows, aligned to 8-row `Stride8` groups) feeding both
/// anchor-frame MDL selection and `Direct` radix discovery in a single pass.
pub(super) struct AnchorSample<'a> {
    pub(super) radix: RadixSample<'a>,
    /// Number of sampled rows (including NULL slots) so chunk scaling matches `num_rows`.
    sampled_slots: usize,
    sampled_bytes: usize,
    max_row_len: usize,
    n_chunks: usize,
    constant_chunks: usize,
    /// Distinct non-null sample rows in deterministic first-seen order (never iterated from `HashMap`).
    uniq_rows: Vec<&'a [u8]>,
    unique_bytes: usize,
    max_unique_len: usize,
    /// Incidence counts across sampled chunks (Chao2 / Shen-Chao-Lin species accumulation).
    q1_count: usize,
    q2_count: usize,
    q1_bytes: usize,
    /// Exact `Stride8Prefix` telemetry over all aligned 8-row groups in the sample.
    stride8_groups: usize,
    stride8_non_anchor_lcp: usize,
    stride8_max_plen: usize,
}

type SampledChunks<'a> = (Vec<(bool, &'a [u8])>, Vec<&'a [u8]>, Vec<(usize, usize)>);

/// Collect up to `MAX_CHUNKS` contiguous `CHUNK_ROWS`-row chunks aligned to 8-row groups.
fn collect_aligned_chunks<'a, R: RowSource<'a>>(rows: &R) -> SampledChunks<'a> {
    const CHUNK_ROWS: usize = 32;
    const MAX_CHUNKS: usize = 16;

    let num_rows = rows.len();
    let cap = num_rows.min(CHUNK_ROWS * MAX_CHUNKS);
    let mut sample_slots: Vec<(bool, &'a [u8])> = Vec::with_capacity(cap);
    let mut radix_rows: Vec<&'a [u8]> = Vec::with_capacity(cap);
    let mut chunk_bounds: Vec<(usize, usize)> = Vec::with_capacity(MAX_CHUNKS);

    if num_rows <= CHUNK_ROWS * MAX_CHUNKS {
        for i in 0..num_rows {
            let valid = rows.is_valid(i);
            let r = if valid { rows.row(i) } else { &[] };
            sample_slots.push((valid, r));
            if valid {
                radix_rows.push(r);
            }
        }
        let mut s = 0usize;
        while s < num_rows {
            let e = (s + CHUNK_ROWS).min(num_rows);
            chunk_bounds.push((s, e));
            s = e;
        }
    } else {
        let max_start_8g = (num_rows / 8) - 4; // 4 eight-row groups = 32 rows per chunk.
        for c in 0..MAX_CHUNKS {
            let start = ((c * max_start_8g) / (MAX_CHUNKS - 1)) * 8;
            let dst_start = sample_slots.len();
            for i in start..start + CHUNK_ROWS {
                let valid = rows.is_valid(i);
                let r = if valid { rows.row(i) } else { &[] };
                sample_slots.push((valid, r));
                if valid {
                    radix_rows.push(r);
                }
            }
            chunk_bounds.push((dst_start, dst_start + CHUNK_ROWS));
        }
    }
    (sample_slots, radix_rows, chunk_bounds)
}

/// Accumulate exact 8-row `Stride8Prefix` LCP telemetry for one aligned sample chunk.
fn accumulate_stride8_chunk_stats(
    chunk: &[(bool, &[u8])],
    stride8_groups: &mut usize,
    stride8_non_anchor_lcp: &mut usize,
    stride8_max_plen: &mut usize,
) {
    for grp in chunk.chunks(8) {
        *stride8_groups += 1;
        let Some((_, anchor)) = grp.iter().copied().find(|&(v, _)| v) else {
            continue;
        };
        *stride8_max_plen = (*stride8_max_plen).max(anchor.len().min(usize::from(u16::MAX)));
        let mut seen_anchor = false;
        for &(valid, r) in grp {
            if !valid {
                continue;
            }
            if !seen_anchor {
                seen_anchor = true;
                continue;
            }
            let p = lcp_len(anchor, r).min(usize::from(u16::MAX));
            *stride8_non_anchor_lcp += p;
            *stride8_max_plen = (*stride8_max_plen).max(p);
        }
    }
}

/// Collect up to `512` rows as `<= 16` contiguous 32-row chunks (each containing 4 exact aligned
/// 8-row `Stride8` groups), inspired by BtrBlocks/Vortex/DuckDB block-level sampling so both
/// local prefix correlation and constant mini-blocks are observed faithfully.
///
/// `NULL` rows are excluded from `radix` (so sparse-NULL structured columns still discover
/// `SkeletonNibble16`/`Nibble16`/`Radix64` cleanly) while preserving chunk alignment for
/// `Stride8Prefix` and `WholeDict` cardinality estimation.
pub(super) fn collect_anchor_sample<'a, R: RowSource<'a>>(rows: &R) -> AnchorSample<'a> {
    let (sample_slots, radix_rows, chunk_bounds) = collect_aligned_chunks(rows);

    let mut byte_mask = [0u64; 4];
    let mut len_hist = [0u16; 65];
    let mut sampled_bytes = 0usize;
    let mut max_row_len = 0usize;

    // Map distinct row -> (last_chunk_id, chunk_incidence_count).
    let mut uniq_map: HashMap<&'a [u8], (u16, u16)> = HashMap::with_capacity(radix_rows.len());
    let mut uniq_rows: Vec<&'a [u8]> = Vec::with_capacity(radix_rows.len());
    let mut unique_bytes = 0usize;
    let mut max_unique_len = 0usize;
    let mut constant_chunks = 0usize;

    let mut stride8_groups = 0usize;
    let mut stride8_non_anchor_lcp = 0usize;
    let mut stride8_max_plen = 0usize;

    for (cid, &(cs, ce)) in chunk_bounds.iter().enumerate() {
        let chunk = &sample_slots[cs..ce];
        let first_bytes = chunk[0].1;
        let mut all_same = true;
        let cid_u16 = cid as u16;

        for &(valid, r) in chunk {
            if r != first_bytes {
                all_same = false;
            }
            if !valid {
                continue;
            }
            sampled_bytes += r.len();
            max_row_len = max_row_len.max(r.len());
            if r.len() <= 64 {
                len_hist[r.len()] += 1;
            }
            for &b in r {
                byte_mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
            }
            match uniq_map.get_mut(r) {
                Some(entry) => {
                    if entry.0 != cid_u16 {
                        entry.0 = cid_u16;
                        entry.1 = entry.1.saturating_add(1);
                    }
                }
                None => {
                    uniq_map.insert(r, (cid_u16, 1));
                    uniq_rows.push(r);
                    unique_bytes += r.len();
                    max_unique_len = max_unique_len.max(r.len());
                }
            }
        }
        if all_same {
            constant_chunks += 1;
        }
        accumulate_stride8_chunk_stats(
            chunk,
            &mut stride8_groups,
            &mut stride8_non_anchor_lcp,
            &mut stride8_max_plen,
        );
    }

    // On very sparse-valid blocks (>90% NULLs), backfill `radix` from `RadixSample::from_source`
    // so structured radix columns (e.g. sparse UUIDs) are still discovered cleanly.
    let valid_count = rows.len() - rows.null_count();
    let radix = if rows.has_nulls() && valid_count > 0 && radix_rows.len() < valid_count.min(64) {
        RadixSample::from_source(rows)
    } else {
        RadixSample {
            rows: radix_rows,
            byte_mask,
            distinct_bytes: mask_popcount(byte_mask),
            len_hist,
        }
    };

    let mut q1_count = 0usize;
    let mut q2_count = 0usize;
    let mut q1_bytes = 0usize;
    for &r in &uniq_rows {
        let inc = uniq_map[r].1;
        if inc == 1 {
            q1_count += 1;
            q1_bytes += r.len();
        } else if inc == 2 {
            q2_count += 1;
        }
    }

    AnchorSample {
        radix,
        sampled_slots: sample_slots.len(),
        sampled_bytes,
        max_row_len,
        n_chunks: chunk_bounds.len().max(1),
        constant_chunks,
        uniq_rows,
        unique_bytes,
        max_unique_len,
        q1_count,
        q2_count,
        q1_bytes,
        stride8_groups,
        stride8_non_anchor_lcp,
        stride8_max_plen,
    }
}

/// Extrapolate full-block distinct value count and unique byte volume from chunk incidence counts
/// using Chao2 + Shen-Chao-Lin (2004) species accumulation.
///
/// Exact (`u`, `unique_bytes`) whenever the whole block was sampled (`m == num_rows`), immune to
/// local sorted-run clustering (tracks cross-chunk incidence rather than raw row multiplicity),
/// and naturally scales linearly when zero cross-chunk repeats exist (`q2 == 0`).
fn extrapolate_whole_dict_cardinality(
    sample: &AnchorSample<'_>,
    num_rows: usize,
) -> (usize, usize) {
    let m = sample.sampled_slots;
    let u = sample.uniq_rows.len();
    if m >= num_rows || sample.q1_count == 0 {
        return (u, sample.unique_bytes);
    }

    let t = sample.n_chunks as f64;
    let total_chunks = (num_rows as f64) / 32.0;
    let extra_t = (total_chunks - t).max(0.0);
    let q1 = sample.q1_count as f64;
    let q2 = sample.q2_count as f64;

    let est_new = if sample.q2_count == 0 {
        // Zero cross-chunk repeats (e.g. sorted or all-unique column): linear growth per chunk.
        (q1 / t) * extra_t
    } else {
        let d_unseen_max =
            (((t - 1.0) / t) * (q1 * (q1 - 1.0)) / (2.0 * (q2 + 1.0))).min((num_rows - u) as f64);
        if d_unseen_max <= 0.0 {
            0.0
        } else {
            let p = (q1 / (t * d_unseen_max)).clamp(0.0, 1.0);
            d_unseen_max * (1.0 - (1.0 - p).powf(extra_t))
        }
    };

    let est_distinct = ((u as f64) + est_new)
        .round()
        .clamp(u as f64, num_rows as f64) as usize;
    let avg_q1_len = (sample.q1_bytes as f64) / q1.max(1.0);
    let est_unique_bytes = sample.unique_bytes + (est_new * avg_q1_len).round() as usize;
    (est_distinct, est_unique_bytes)
}

/// Residual sample MDL estimate returned by [`estimate_framed_residuals_wire`].
struct ResidualEstimate<'s> {
    wire_bytes: usize,
    /// `true` iff the winning residual representation already pays for `sym_dict` on the wire.
    pays_sym_dict: bool,
    sym: Option<SymChoice<'s>>,
}

/// Estimate full-block residual wire bytes from a sample (`<= 512` rows) across `Radix4`,
/// `Radix64`, `Sym`, and `Raw`, matching [`FrseBlock::write_wire`](crate::FrseBlock::to_bytes)
/// byte-for-byte.
#[allow(clippy::too_many_arguments)]
fn estimate_framed_residuals_wire<'s>(
    res_rows: &[&[u8]],
    extra_anchors: &[&[u8]],
    res_sample_pre: Option<&RadixSample<'_>>,
    num_rows: usize,
    scale: f64,
    probe_cfg: &CodecConfig,
    seed: Option<&'s SeedDictionary>,
    mut scratch: Option<&mut SymScratchSlot>,
) -> ResidualEstimate<'s> {
    let total_sample_res: usize = res_rows.iter().map(|r| r.len()).sum();
    if total_sample_res == 0 {
        return ResidualEstimate {
            wire_bytes: 0,
            pays_sym_dict: false,
            sym: None,
        };
    }

    let owned_sample;
    let rsample = match res_sample_pre {
        Some(s) => s,
        None => {
            owned_sample = RadixSample::from_source(&res_rows);
            &owned_sample
        }
    };

    // 1. Raw baseline (4B len prefix + raw residual payload).
    let mut best_wire = 4 + ((total_sample_res as f64) * scale).round() as usize;
    let mut best_pays_sym = false;

    // 2. Radix4 (`SkeletonNibble16` / `Nibble16` + optional PFOR exceptions).
    // Mirrors `encode_direct` / `finish_prefix_frame`: when Radix4 succeeds, skip Radix64 and
    // Sym training completely.
    if let Some(r4) = try_encode_radix4(&res_rows, rsample, total_sample_res) {
        let est = match &r4 {
            ResidualData::SkeletonNibble16 {
                skeleton,
                offsets,
                exceptions,
                ..
            } => {
                let meta = 16 + 9 + skeleton.const_mask.count_ones() as usize;
                let pay = match offsets {
                    Some(o) => o[res_rows.len()] as usize,
                    None => res_rows.len() * usize::from(skeleton.var_len).div_ceil(2),
                };
                let ex = exceptions.as_deref().map_or(0, RadixExceptions::wire_bytes);
                meta + 4 + (((pay + ex) as f64) * scale).round() as usize
            }
            ResidualData::Nibble16 {
                offsets,
                exceptions,
                ..
            } => {
                let pay = offsets[res_rows.len()] as usize;
                let ex = exceptions.as_deref().map_or(0, RadixExceptions::wire_bytes);
                16 + 4 + (((pay + ex) as f64) * scale).round() as usize
            }
            _ => usize::MAX,
        };
        if est < best_wire {
            return ResidualEstimate {
                wire_bytes: est,
                pays_sym_dict: false,
                sym: None,
            };
        }
    }

    // 3. Radix64 (`Alpha64` + optional PFOR exceptions).
    // High-entropy Radix64 (Base64/ULID/JWT) short-circuits Sym training just like `encode_direct`.
    if let Some(cand) = discover_radix64_sample(rsample) {
        let high_entropy = cand.high_entropy;
        if let Some(ResidualData::Radix64 {
            offsets,
            exceptions,
            ..
        }) = try_encode_radix64(&res_rows, total_sample_res, cand)
        {
            let pay = offsets[res_rows.len()] as usize;
            let ex = exceptions.as_deref().map_or(0, RadixExceptions::wire_bytes);
            let est = 64 + 4 + (((pay + ex) as f64) * scale).round() as usize;
            if est < best_wire {
                if high_entropy {
                    return ResidualEstimate {
                        wire_bytes: est,
                        pays_sym_dict: false,
                        sym: None,
                    };
                }
                best_wire = est;
                best_pays_sym = false;
            }
        }
    }

    // 4. Sym (`U8` / `U12` zero-escape dictionary + compact token offsets + payload), scaled to
    //    the estimated full-block residual volume so U8/U12 dictionary overhead amortizes fairly.
    let target_res_bytes = ((total_sample_res as f64) * scale).round() as usize;
    let choice = select_sym_dict_scaled(
        &res_rows,
        extra_anchors,
        target_res_bytes,
        probe_cfg,
        seed,
        scratch.as_deref_mut(),
    );
    if !choice.encoder().is_empty() {
        let mut offsets = Vec::with_capacity(res_rows.len() + 1);
        let mut payload = Vec::with_capacity(total_sample_res / 2 + 64);
        choice
            .encoder()
            .encode_rows_uniform(&res_rows, &mut offsets, &mut payload, scratch);
        let sample_pay = choice
            .dict()
            .payload_byte_len(offsets[res_rows.len()] as usize);
        let max_toks = offsets.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
        let dict_wire = choice.wire_overhead();
        let offsets_wire = compact_u32_lens_wire_bytes_for(num_rows, max_toks);
        let est_sym = dict_wire + offsets_wire + 4 + ((sample_pay as f64) * scale).round() as usize;
        if est_sym < best_wire {
            best_wire = est_sym;
            best_pays_sym = true;
        }
    }

    ResidualEstimate {
        wire_bytes: best_wire,
        pays_sym_dict: best_pays_sym,
        sym: Some(choice),
    }
}

/// Estimate compressed wire bytes of an anchor payload (scaled by `anchor_scale`, `1.0` for
/// fixed dictionaries like `PrefixDict` or `scale` for `Stride8Prefix`), accounting for any
/// `SymDict` overhead not already paid by the residual stream.
fn estimate_anchor_payload_wire(
    anchor_slices: &[&[u8]],
    raw_sample_bytes: usize,
    anchor_scale: f64,
    res_est: &ResidualEstimate<'_>,
    probe_cfg: &CodecConfig,
    seed: Option<&SeedDictionary>,
    scratch: Option<&mut SymScratchSlot>,
) -> usize {
    let raw_full = ((raw_sample_bytes as f64) * anchor_scale).round() as usize;
    if raw_sample_bytes == 0 {
        return 0;
    }

    let mut flat = Vec::with_capacity(raw_sample_bytes);
    for &a in anchor_slices {
        flat.extend_from_slice(a);
    }

    let owned_choice;
    let (choice, dict_extra) = if let Some(ref existing) = res_est.sym {
        let extra = if res_est.pays_sym_dict {
            0
        } else {
            existing.wire_overhead()
        };
        (existing, extra)
    } else if seed.is_none() && raw_full < 128 {
        return raw_full;
    } else {
        owned_choice =
            select_sym_dict_scaled(&anchor_slices, &[], raw_full, probe_cfg, seed, scratch);
        let extra = owned_choice.wire_overhead();
        (&owned_choice, extra)
    };

    if choice.dict().n_syms > 0 && choice.encoder().covers_all_bytes(&flat) {
        let mut comp = Vec::with_capacity(flat.len());
        choice.encoder().encode(&flat, &mut comp);
        let comp_full = dict_extra + ((comp.len() as f64) * anchor_scale).round() as usize;
        comp_full.min(raw_full)
    } else {
        raw_full
    }
}

/// Shared MDL probe context passed to per-mode candidate estimators.
struct MdlProbeCtx<'a> {
    sample: &'a AnchorSample<'a>,
    eval_slice: &'a [&'a [u8]],
    num_rows: usize,
    eval_scale: f64,
    row_lens_wire: usize,
    full_block_eval: bool,
    probe_cfg: &'a CodecConfig,
    seed: Option<&'a SeedDictionary>,
}

fn split_holdout_chunks<'a>(rows: &[&'a [u8]]) -> (Vec<&'a [u8]>, Vec<&'a [u8]>) {
    let mut mine_rows = Vec::with_capacity(rows.len() / 2);
    let mut eval_rows = Vec::with_capacity(96);
    let mut eval_bytes = 0usize;
    for (cid, chunk) in rows.chunks(32).enumerate() {
        if cid % 2 == 0 {
            mine_rows.extend_from_slice(chunk);
        } else {
            let take = if eval_bytes >= 6 * 1024 {
                8.min(chunk.len())
            } else {
                16.min(chunk.len())
            };
            for &r in &chunk[..take] {
                eval_bytes += r.len();
                eval_rows.push(r);
            }
        }
    }
    (mine_rows, eval_rows)
}

fn estimate_whole_dict_wire(
    ctx: &MdlProbeCtx<'_>,
    est_distinct: usize,
    est_unique_bytes: usize,
    mini_ids_wire: usize,
    scratch: Option<&mut SymScratchSlot>,
) -> usize {
    let mut wd_probe: Vec<&[u8]> = Vec::new();
    let mut wd_probe_bytes = 0usize;
    let wd_slice: &[&[u8]] =
        if ctx.sample.uniq_rows.len() <= 128 && ctx.sample.unique_bytes <= 8 * 1024 {
            wd_probe_bytes = ctx.sample.unique_bytes;
            &ctx.sample.uniq_rows
        } else {
            let stride = (ctx.sample.uniq_rows.len() / 128).max(1);
            wd_probe.reserve(128);
            for &r in ctx.sample.uniq_rows.iter().step_by(stride) {
                wd_probe.push(r);
                wd_probe_bytes += r.len();
                if wd_probe.len() >= 128 || wd_probe_bytes >= 8 * 1024 {
                    break;
                }
            }
            &wd_probe
        };
    let uniq_scale = if wd_probe_bytes > 0 {
        (est_unique_bytes as f64) / (wd_probe_bytes as f64)
    } else {
        1.0
    };
    let empty_res = ResidualEstimate {
        wire_bytes: 0,
        pays_sym_dict: false,
        sym: None,
    };
    let anchor_payload_wire = estimate_anchor_payload_wire(
        wd_slice,
        wd_probe_bytes,
        uniq_scale,
        &empty_res,
        ctx.probe_cfg,
        ctx.seed,
        scratch,
    );
    let anchor_table_wire =
        8 + est_distinct * compact_width(ctx.sample.max_unique_len as u32) + anchor_payload_wire;
    anchor_table_wire + mini_ids_wire
}

fn estimate_stride8_wire(
    ctx: &MdlProbeCtx<'_>,
    mut scratch: Option<&mut SymScratchSlot>,
) -> (usize, Option<TrainedSym>) {
    let eval_m = ctx.eval_slice.len();
    let mut s8_anchors: Vec<&[u8]> = Vec::with_capacity(eval_m.div_ceil(8));
    let mut s8_residuals: Vec<&[u8]> = Vec::with_capacity(eval_m);
    let mut s8_anchor_bytes = 0usize;
    let mut s8_max_anc_len = 0usize;

    for grp in ctx.eval_slice.chunks(8) {
        let anchor = grp[0];
        s8_anchors.push(anchor);
        s8_anchor_bytes += anchor.len();
        s8_max_anc_len = s8_max_anc_len.max(anchor.len());
        let alen = anchor.len().min(usize::from(u16::MAX));
        s8_residuals.push(&anchor[alen..]);
        for &r in &grp[1..] {
            let p = lcp_len(anchor, r).min(usize::from(u16::MAX));
            s8_residuals.push(&r[p..]);
        }
    }

    let res_est = estimate_framed_residuals_wire(
        &s8_residuals,
        &s8_anchors,
        None,
        ctx.num_rows,
        ctx.eval_scale,
        ctx.probe_cfg,
        ctx.seed,
        scratch.as_deref_mut(),
    );
    let anchor_pay_wire = estimate_anchor_payload_wire(
        &s8_anchors,
        s8_anchor_bytes,
        ctx.eval_scale,
        &res_est,
        ctx.probe_cfg,
        ctx.seed,
        scratch,
    );
    let n_anchors_full = ctx.num_rows.div_ceil(8);
    let anchor_table_wire =
        8 + n_anchors_full * compact_width(s8_max_anc_len as u32) + anchor_pay_wire;
    let prefix_lens_wire = 1 + ctx.num_rows * compact_width(ctx.sample.stride8_max_plen as u32);
    let wire = ctx.row_lens_wire + prefix_lens_wire + anchor_table_wire + res_est.wire_bytes;
    let trained = if ctx.full_block_eval {
        res_est.sym.and_then(SymChoice::into_trained)
    } else {
        None
    };
    (wire, trained)
}

fn estimate_prefix_dict_wire(
    ctx: &MdlProbeCtx<'_>,
    prefixes: &[&[u8]],
    mut scratch: Option<&mut SymScratchSlot>,
) -> (usize, Option<TrainedSym>) {
    let mut pd_residuals: Vec<&[u8]> = Vec::with_capacity(ctx.eval_slice.len());
    for &r in ctx.eval_slice {
        let idx = prefixes.partition_point(|&p| p <= r);
        if idx > 0 && r.starts_with(prefixes[idx - 1]) {
            pd_residuals.push(&r[prefixes[idx - 1].len()..]);
        } else {
            pd_residuals.push(r);
        }
    }
    let dict_raw_bytes: usize = prefixes.iter().map(|p| p.len()).sum();
    let max_anc_len = prefixes.iter().map(|p| p.len()).max().unwrap_or(0);

    let res_est = estimate_framed_residuals_wire(
        &pd_residuals,
        prefixes,
        None,
        ctx.num_rows,
        ctx.eval_scale,
        ctx.probe_cfg,
        ctx.seed,
        scratch.as_deref_mut(),
    );
    let anchor_pay_wire = estimate_anchor_payload_wire(
        prefixes,
        dict_raw_bytes,
        1.0,
        &res_est,
        ctx.probe_cfg,
        ctx.seed,
        scratch,
    );
    let anchor_table_wire =
        8 + (prefixes.len() + 1) * compact_width(max_anc_len as u32) + anchor_pay_wire;
    let wire = ctx.row_lens_wire + ctx.num_rows + anchor_table_wire + res_est.wire_bytes;
    let trained = if ctx.full_block_eval {
        res_est.sym.and_then(SymChoice::into_trained)
    } else {
        None
    };
    (wire, trained)
}

fn estimate_whole_dict_prefilter(
    sample: &AnchorSample<'_>,
    num_rows: usize,
    has_nulls: bool,
) -> (usize, usize, usize, usize) {
    let (est_distinct_raw, est_unique_bytes) = extrapolate_whole_dict_cardinality(sample, num_rows);
    let est_distinct = est_distinct_raw + usize::from(has_nulls);
    let n_groups = num_rows.div_ceil(64);
    let const_frac = (sample.constant_chunks as f64) / (sample.n_chunks as f64);
    let bits = if est_distinct <= 1 {
        0usize
    } else {
        (est_distinct - 1).ilog2() as usize + 1
    };
    let packed_grp_bytes = 2 + (64 * bits).div_ceil(8);
    let mini_ids_wire = ((n_groups as f64)
        * (const_frac * 4.0 + (1.0 - const_frac) * (packed_grp_bytes as f64)))
        .round() as usize;
    let whole_dict_ram = est_unique_bytes + mini_ids_wire;
    (
        est_distinct,
        est_unique_bytes,
        mini_ids_wire,
        whole_dict_ram,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn select_anchor_mode<'a>(
    sample: &AnchorSample<'a>,
    num_rows: usize,
    has_nulls: bool,
    config: &CodecConfig,
    seed: Option<&SeedDictionary>,
    mut scratch: Option<&mut SymScratchSlot>,
    allow_whole_dict: bool,
) -> AnchorChoice<'a> {
    let m = sample.radix.rows.len();
    if num_rows < 16 || m == 0 {
        return AnchorChoice::Direct(None);
    }

    let scale_all = (num_rows as f64) / (sample.sampled_slots.max(1) as f64);
    let est_total_raw = ((sample.sampled_bytes as f64) * scale_all).round() as usize;
    if est_total_raw == 0 {
        return AnchorChoice::Direct(None);
    }

    // --- Exact zero-false-negative pre-filters ---
    let (est_distinct, est_unique_bytes, mini_ids_wire, whole_dict_ram) =
        estimate_whole_dict_prefilter(sample, num_rows, has_nulls);

    if allow_whole_dict
        && sample.uniq_rows.len() < sample.sampled_slots
        && whole_dict_ram * 4 <= est_total_raw
    {
        return AnchorChoice::WholeDict;
    }

    let whole_dict_viable = allow_whole_dict
        && sample.uniq_rows.len() < sample.sampled_slots
        && est_distinct < num_rows
        && (whole_dict_ram * 100 <= est_total_raw * 65 || est_distinct * 2 <= num_rows);
    let s8_sample_meta = sample.sampled_slots * compact_width(sample.stride8_max_plen as u32)
        + sample.stride8_groups * 4;
    let stride8_viable = sample.stride8_non_anchor_lcp > s8_sample_meta;

    let use_holdout = sample.n_chunks >= 4 && m >= 128;
    let (mine_rows, eval_rows) = if use_holdout {
        split_holdout_chunks(&sample.radix.rows)
    } else {
        (Vec::new(), Vec::new())
    };
    let mine_slice: &[&'a [u8]] = if use_holdout {
        &mine_rows
    } else {
        &sample.radix.rows
    };
    let eval_slice: &[&'a [u8]] = if use_holdout {
        &eval_rows
    } else {
        &sample.radix.rows
    };

    let prefix_dict_cands = mine_frequent_prefixes(mine_slice, num_rows);
    if !whole_dict_viable && !stride8_viable && prefix_dict_cands.is_none() {
        return AnchorChoice::Direct(None);
    }

    let valid_frac = (m as f64) / (sample.sampled_slots.max(1) as f64);
    let eval_scale = ((num_rows as f64) * valid_frac).max(1.0) / (eval_slice.len().max(1) as f64);
    let full_block_eval = !use_holdout && !has_nulls && m == num_rows;
    let probe_cfg = if full_block_eval {
        *config
    } else {
        CodecConfig {
            max_symbols: config.max_symbols.min(1024),
            train_rounds: config.train_rounds.min(3),
            ..*config
        }
    };
    let row_lens_wire = 1 + num_rows * compact_width(sample.max_row_len as u32);
    let ctx = MdlProbeCtx {
        sample,
        eval_slice,
        num_rows,
        eval_scale,
        row_lens_wire,
        full_block_eval,
        probe_cfg: &probe_cfg,
        seed,
    };

    // --- Candidate 0: Direct ---
    let direct_res = estimate_framed_residuals_wire(
        eval_slice,
        &[],
        (!use_holdout).then_some(&sample.radix),
        num_rows,
        eval_scale,
        &probe_cfg,
        seed,
        scratch.as_deref_mut(),
    );
    let direct_wire = row_lens_wire + direct_res.wire_bytes;
    let direct_trained = if full_block_eval {
        direct_res.sym.and_then(SymChoice::into_trained)
    } else {
        None
    };

    let mut best_choice = AnchorChoice::Direct(direct_trained);
    let mut best_wire = direct_wire;
    let prefix_ceiling = (direct_wire * 95) / 100;

    // --- Candidate 1: WholeDict ---
    if whole_dict_viable {
        let wd_wire = estimate_whole_dict_wire(
            &ctx,
            est_distinct,
            est_unique_bytes,
            mini_ids_wire,
            scratch.as_deref_mut(),
        );
        if wd_wire < best_wire {
            best_wire = wd_wire;
            best_choice = AnchorChoice::WholeDict;
        }
    }

    // --- Candidate 2: Stride8Prefix ---
    if stride8_viable {
        let (s8_wire, trained) = estimate_stride8_wire(&ctx, scratch.as_deref_mut());
        if s8_wire <= prefix_ceiling && s8_wire < best_wire {
            best_wire = s8_wire;
            best_choice = AnchorChoice::Stride8Prefix(trained);
        }
    }

    // --- Candidate 3: PrefixDict ---
    if let Some(prefixes) = prefix_dict_cands {
        let (pd_wire, trained) = estimate_prefix_dict_wire(&ctx, &prefixes, scratch);
        if pd_wire <= prefix_ceiling && pd_wire < best_wire {
            best_choice = AnchorChoice::PrefixDict {
                prefixes,
                trained_sym: trained,
            };
        }
    }

    best_choice
}

/// Mine up to 255 prefix-free frequent prefixes (`len >= 12`) from the sample using exact
/// LCP-interval mining on the sorted sample. Includes an exact 4-byte prefix bucket pre-filter
/// (zero false negatives) so non-prefixed prose/JSON/random columns skip sorting in ~1 us.
fn mine_frequent_prefixes<'a>(sample: &[&'a [u8]], num_rows: usize) -> Option<Vec<&'a [u8]>> {
    let m = sample.len();
    if m < 16 {
        return None;
    }
    let min_sup = (m / 64).max(4);
    let min_len = 12usize;

    let mut head_buckets = [0u16; 256];
    let mut any_frequent_head = false;
    for &r in sample {
        if r.len() >= min_len {
            let key = u32::from_le_bytes([r[0], r[1], r[2], r[3]]);
            let slot = (key.wrapping_mul(0x9E37_79B1) >> 24) as usize;
            let next = head_buckets[slot].saturating_add(1);
            head_buckets[slot] = next;
            if usize::from(next) >= min_sup {
                any_frequent_head = true;
            }
        }
    }
    if !any_frequent_head {
        return None;
    }

    let mut sorted = sample.to_vec();
    sorted.sort_unstable();

    let mut candidates: Vec<(&'a [u8], usize)> = Vec::new();
    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(64);
    for i in 0..m {
        let next_lcp = if i + 1 < m {
            lcp_len(sorted[i], sorted[i + 1]).min(256)
        } else {
            0
        };
        let mut start = i;
        while let Some(&(s, d)) = stack.last() {
            if d <= next_lcp {
                break;
            }
            stack.pop();
            let count = i - s + 1;
            if d >= min_len && count >= min_sup {
                candidates.push((&sorted[s][..d], count * (d - 4)));
            }
            start = s;
        }
        if next_lcp >= min_len && stack.last().is_none_or(|&(_, d)| d < next_lcp) {
            stack.push((start, next_lcp));
        }
    }
    if candidates.is_empty() {
        return None;
    }

    candidates.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    let mut selected: Vec<&'a [u8]> = Vec::new();
    for (p, _) in candidates {
        if selected.len() >= 255 {
            break;
        }
        if selected
            .iter()
            .any(|&s| s.starts_with(p) || p.starts_with(s))
        {
            continue;
        }
        selected.push(p);
    }
    if selected.is_empty() {
        return None;
    }
    selected.sort_unstable();

    let mut matched_bytes = 0usize;
    for &r in sample {
        let idx = selected.partition_point(|&p| p <= r);
        if idx > 0 && r.starts_with(selected[idx - 1]) {
            matched_bytes += selected[idx - 1].len();
        }
    }
    let dict_bytes: usize = selected.iter().map(|p| p.len()).sum();
    let est_matched_full = ((matched_bytes as f64) * (num_rows as f64) / (m as f64)) as usize;
    if est_matched_full > dict_bytes + selected.len() * 4 + num_rows {
        Some(selected)
    } else {
        None
    }
}
