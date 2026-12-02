//! Block encoding: contiguous structural sampling, sample-based MDL 1-hop anchor frame selection
//! (`WholeDict` / `Stride8Prefix` / `PrefixDict` / `Direct`), and MDL-gated uniform residual
//! coding (`SkeletonNibble16` / `Nibble16` / `Radix64` / `Sym` / `Raw` / `Empty`, with PFOR sparse
//! exception patching on radix modes).

use std::collections::HashMap;
use std::sync::Arc;

use super::{AnchorTable, BlockData, FrseBlock, PrefixFrame, PrefixIndex, ResidualData};
use crate::bytes::{fnv1a_64, lcp_len};
use crate::config::CodecConfig;
use crate::mini_block::{GroupKind, MiniBlockIds};
use crate::radix::{
    Radix4Candidate, Radix64Candidate, RadixExceptions, RadixSample, discover_radix64_sample,
    mask_popcount, refine_radix64_alpha,
};
use crate::sym::{SeedDictionary, SymDict, SymEncoder};

/// Compact byte width matching `crate::wire::write_compact_u32_slice` / `u16`.
#[inline]
const fn compact_width(max_val: usize) -> usize {
    if max_val == 0 {
        0
    } else if max_val <= 255 {
        1
    } else if max_val <= 65_535 {
        2
    } else {
        4
    }
}

/// Selected anchor framing mode for a block.
enum AnchorChoice<'a> {
    WholeDict,
    Stride8Prefix,
    PrefixDict(Vec<&'a [u8]>),
    Direct,
}

/// Fused contiguous-block sample (`<= 512` rows, aligned to 8-row `Stride8` groups) feeding both
/// anchor-frame MDL selection and `Direct` radix discovery in a single pass.
struct AnchorSample<'a> {
    radix: RadixSample<'a>,
    sampled_bytes: usize,
    max_row_len: usize,
    n_chunks: usize,
    constant_chunks: usize,
    /// Distinct sample rows in deterministic first-seen order (never iterated from `HashMap`).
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

/// Collect up to `512` rows as `<= 16` contiguous 32-row chunks (each containing 4 exact aligned
/// 8-row `Stride8` groups), inspired by BtrBlocks/Vortex/DuckDB block-level sampling so both
/// local prefix correlation and constant mini-blocks are observed faithfully.
fn collect_anchor_sample<'a>(rows: &[&'a [u8]]) -> AnchorSample<'a> {
    const CHUNK_ROWS: usize = 32;
    const MAX_CHUNKS: usize = 16;

    let num_rows = rows.len();
    let full_sample = num_rows <= CHUNK_ROWS * MAX_CHUNKS;
    let cap = num_rows.min(CHUNK_ROWS * MAX_CHUNKS);

    let mut sample_rows: Vec<&'a [u8]> = Vec::with_capacity(cap);
    let mut chunk_bounds: Vec<(usize, usize)> = Vec::with_capacity(MAX_CHUNKS);

    if full_sample {
        sample_rows.extend_from_slice(rows);
        let mut s = 0usize;
        while s < num_rows {
            let e = (s + CHUNK_ROWS).min(num_rows);
            chunk_bounds.push((s, e));
            s = e;
        }
    } else {
        let total_8g = num_rows / 8;
        let max_start_8g = total_8g - 4; // 4 eight-row groups = 32 rows per chunk.
        for c in 0..MAX_CHUNKS {
            let start = ((c * max_start_8g) / (MAX_CHUNKS - 1)) * 8;
            let dst_start = sample_rows.len();
            sample_rows.extend_from_slice(&rows[start..start + CHUNK_ROWS]);
            chunk_bounds.push((dst_start, dst_start + CHUNK_ROWS));
        }
    }

    let mut byte_mask = [0u64; 4];
    let mut len_hist = [0u16; 65];
    let mut sampled_bytes = 0usize;
    let mut max_row_len = 0usize;

    // Map distinct row -> (last_chunk_id, chunk_incidence_count).
    let mut uniq_map: HashMap<&'a [u8], (u16, u16)> = HashMap::with_capacity(sample_rows.len());
    let mut uniq_rows: Vec<&'a [u8]> = Vec::with_capacity(sample_rows.len());
    let mut unique_bytes = 0usize;
    let mut max_unique_len = 0usize;
    let mut constant_chunks = 0usize;

    let mut stride8_groups = 0usize;
    let mut stride8_non_anchor_lcp = 0usize;
    let mut stride8_max_plen = 0usize;

    for (cid, &(cs, ce)) in chunk_bounds.iter().enumerate() {
        let chunk = &sample_rows[cs..ce];
        let first = chunk[0];
        let mut all_same = true;
        let cid_u16 = cid as u16;

        for &r in chunk {
            if r != first {
                all_same = false;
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

        // Exact 8-row Stride8Prefix group stats within this aligned chunk.
        for grp in chunk.chunks(8) {
            stride8_groups += 1;
            let anchor = grp[0];
            stride8_max_plen = stride8_max_plen.max(anchor.len().min(usize::from(u16::MAX)));
            for &r in &grp[1..] {
                let p = lcp_len(anchor, r).min(usize::from(u16::MAX));
                stride8_non_anchor_lcp += p;
                stride8_max_plen = stride8_max_plen.max(p);
            }
        }
    }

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
        radix: RadixSample {
            rows: sample_rows,
            byte_mask,
            distinct_bytes: mask_popcount(byte_mask),
            len_hist,
        },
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
    let m = sample.radix.rows.len();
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
struct ResidualEstimate {
    wire_bytes: usize,
    /// `true` iff the winning residual representation already pays for `sym_dict` on the wire.
    pays_sym_dict: bool,
    sym: Option<(Arc<SymDict>, Arc<SymEncoder>, bool)>,
}

/// Estimate full-block residual wire bytes from a sample (`<= 512` rows) across `Radix4`,
/// `Radix64`, `Sym`, and `Raw`, matching [`FrseBlock::write_wire`] byte-for-byte.
fn estimate_framed_residuals_wire(
    res_rows: &[&[u8]],
    extra_anchors: &[&[u8]],
    res_sample_pre: Option<&RadixSample<'_>>,
    num_rows: usize,
    scale: f64,
    probe_cfg: &CodecConfig,
    seed: Option<&SeedDictionary>,
) -> ResidualEstimate {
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
            owned_sample = RadixSample::from_rows(res_rows);
            &owned_sample
        }
    };

    // 1. Raw baseline (4B len prefix + raw residual payload).
    let mut best_wire = 4 + ((total_sample_res as f64) * scale).round() as usize;
    let mut best_pays_sym = false;

    // 2. Radix4 (`SkeletonNibble16` / `Nibble16` + optional PFOR exceptions).
    if let Some(r4) = try_encode_radix4(res_rows, rsample, total_sample_res) {
        let est = match &r4 {
            ResidualData::SkeletonNibble16 {
                skeleton,
                offsets,
                exceptions,
                ..
            } => {
                let meta = 16 + 9 + skeleton.const_mask.count_ones() as usize;
                let pay = offsets[res_rows.len()] as usize;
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
            best_wire = est;
            best_pays_sym = false;
        }
    }

    // 3. Radix64 (`Alpha64` + optional PFOR exceptions).
    if let Some(cand) = discover_radix64_sample(rsample)
        && let Some(ResidualData::Radix64 {
            offsets,
            exceptions,
            ..
        }) = try_encode_radix64(res_rows, total_sample_res, cand)
    {
        let pay = offsets[res_rows.len()] as usize;
        let ex = exceptions.as_deref().map_or(0, RadixExceptions::wire_bytes);
        let est = 64 + 4 + (((pay + ex) as f64) * scale).round() as usize;
        if est < best_wire {
            best_wire = est;
            best_pays_sym = false;
        }
    }

    // 4. Sym (`U8` / `U12` zero-escape dictionary + compact token offsets + payload), scaled to
    //    the estimated full-block residual volume so U8/U12 dictionary overhead amortizes fairly.
    let target_res_bytes = ((total_sample_res as f64) * scale).round() as usize;
    let (dict, enc, seed_fp) =
        select_sym_dict_scaled(res_rows, extra_anchors, target_res_bytes, probe_cfg, seed);
    let used_seed = seed_fp.is_some();
    if !enc.is_empty() {
        let mut offsets = Vec::with_capacity(res_rows.len() + 1);
        let mut payload = Vec::with_capacity(total_sample_res / 2 + 64);
        enc.encode_rows_uniform(res_rows, &mut offsets, &mut payload);
        let sample_pay = dict.payload_byte_len(offsets[res_rows.len()] as usize);
        let max_toks = offsets
            .windows(2)
            .map(|w| (w[1] - w[0]) as usize)
            .max()
            .unwrap_or(0);
        let dict_wire = if used_seed { 8 } else { dict.wire_bytes() };
        let offsets_wire = 1 + num_rows * compact_width(max_toks);
        let est_sym = dict_wire + offsets_wire + 4 + ((sample_pay as f64) * scale).round() as usize;
        if est_sym < best_wire {
            best_wire = est_sym;
            best_pays_sym = true;
        }
    }

    ResidualEstimate {
        wire_bytes: best_wire,
        pays_sym_dict: best_pays_sym,
        sym: Some((dict, enc, used_seed)),
    }
}

/// Estimate compressed wire bytes of an anchor payload (scaled by `anchor_scale`, `1.0` for
/// fixed dictionaries like `PrefixDict` or `scale` for `Stride8Prefix`), accounting for any
/// `SymDict` overhead not already paid by the residual stream.
fn estimate_anchor_payload_wire(
    anchor_slices: &[&[u8]],
    raw_sample_bytes: usize,
    anchor_scale: f64,
    res_est: &ResidualEstimate,
    probe_cfg: &CodecConfig,
    seed: Option<&SeedDictionary>,
) -> usize {
    let raw_full = ((raw_sample_bytes as f64) * anchor_scale).round() as usize;
    if raw_sample_bytes == 0 {
        return 0;
    }

    let mut flat = Vec::with_capacity(raw_sample_bytes);
    for &a in anchor_slices {
        flat.extend_from_slice(a);
    }

    let (dict, enc, dict_extra) = if let Some((ref d, ref e, used_seed)) = res_est.sym {
        let extra = if res_est.pays_sym_dict {
            0
        } else if used_seed {
            8
        } else {
            d.wire_bytes()
        };
        (Arc::clone(d), Arc::clone(e), extra)
    } else {
        let (d, e, seed_fp) = select_sym_dict_scaled(anchor_slices, &[], raw_full, probe_cfg, seed);
        let extra = if seed_fp.is_some() { 8 } else { d.wire_bytes() };
        (d, e, extra)
    };

    if dict.n_syms > 0 && enc.covers_all_bytes(&flat) {
        let mut comp = Vec::with_capacity(flat.len());
        enc.encode(&flat, &mut comp);
        let comp_full = dict_extra + ((comp.len() as f64) * anchor_scale).round() as usize;
        comp_full.min(raw_full)
    } else {
        raw_full
    }
}

// NOTE(anchor-mdl): Initial sample-based MDL anchor selector inspired by BtrBlocks (contiguous
// block sampling), Vortex (compressor-cascade size estimation), and DuckDB (wire-byte MDL).
// Uses holdout split-sample evaluation (mine PrefixDict on even chunks, score all candidates on
// held-out odd chunks) to eliminate in-sample overfitting, and enforces WholeDict's in-memory
// deduplication invariant so high-cardinality blocks cannot abuse WholeDict as a solid stream.
// Revisit, pressure-test on skewed/adversarial real-world distributions, and refine with newer
// cardinality/compression-estimation research once the baseline is proven out.
fn select_anchor_mode<'a>(
    sample: &AnchorSample<'a>,
    num_rows: usize,
    config: &CodecConfig,
    seed: Option<&SeedDictionary>,
) -> AnchorChoice<'a> {
    let m = sample.radix.rows.len();
    if num_rows < 16 || m == 0 {
        return AnchorChoice::Direct;
    }

    let scale_all = (num_rows as f64) / (m as f64);
    let est_total_raw = ((sample.sampled_bytes as f64) * scale_all).round() as usize;
    if est_total_raw == 0 {
        return AnchorChoice::Direct;
    }

    // --- Exact zero-false-negative pre-filters ---
    // 1. WholeDict: must genuinely deduplicate the column in RAM (anchors are held uncompressed
    //    in memory for O(1) random access), not merely smuggle solid-block Sym compression on a
    //    near-unique column.
    let (est_distinct, est_unique_bytes) = extrapolate_whole_dict_cardinality(sample, num_rows);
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

    // Fast path: when raw dictionary deduplication alone shrinks the column by >= 4x (e.g. low-
    // cardinality enums or long constant runs), WholeDict dominates without running Sym probes.
    if sample.uniq_rows.len() < m && whole_dict_ram * 4 <= est_total_raw {
        return AnchorChoice::WholeDict;
    }

    // Genuine deduplication in RAM: either raw byte volume shrinks >= 35% OR >= 50% of rows are
    // duplicates (e.g. skewed columns with 95% short `[]` + 5% long JSON blobs).
    let whole_dict_viable = sample.uniq_rows.len() < m
        && est_distinct < num_rows
        && (whole_dict_ram * 100 <= est_total_raw * 65 || est_distinct * 2 <= num_rows);

    // 2. Stride8Prefix: impossible to beat Direct if stripped non-anchor prefix bytes don't even
    //    exceed prefix metadata (`prefix_lens` + `anchor_offsets`).
    let s8_sample_meta = m * compact_width(sample.stride8_max_plen) + sample.stride8_groups * 4;
    let stride8_viable = sample.stride8_non_anchor_lcp > s8_sample_meta;

    // 3. PrefixDict: mine on even chunks (`n_chunks >= 4`) and evaluate on held-out odd chunks
    //    so PrefixDict cannot overfit spurious prefixes in-sample.
    let use_holdout = sample.n_chunks >= 4 && m >= 128;
    let mut mine_rows: Vec<&'a [u8]> = Vec::new();
    let mut eval_rows: Vec<&'a [u8]> = Vec::new();
    if use_holdout {
        mine_rows.reserve(m / 2);
        eval_rows.reserve(96);
        let mut eval_bytes = 0usize;
        for (cid, chunk) in sample.radix.rows.chunks(32).enumerate() {
            if cid % 2 == 0 {
                mine_rows.extend_from_slice(chunk);
            } else {
                // Take 1 or 2 aligned 8-row groups per odd chunk (capped around ~8 KB / ~96 rows)
                // so MDL probing stays fast while preserving exact 8-row Stride8 alignment.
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
    }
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
    let eval_m = eval_slice.len().max(1);
    let eval_scale = (num_rows as f64) / (eval_m as f64);

    let prefix_dict_cands = mine_frequent_prefixes(mine_slice, num_rows);

    // Zero extra work on prose / JSON / UUIDs / random columns where no anchor mode is viable.
    if !whole_dict_viable && !stride8_viable && prefix_dict_cands.is_none() {
        return AnchorChoice::Direct;
    }

    // Compact 3-round / <= 1024-symbol probe keeps MDL selection fast while still building 8-16B
    // phrases and scaling `U8` vs `U12` wire amortization to full block size.
    let probe_cfg = CodecConfig {
        max_symbols: config.max_symbols.min(1024),
        train_rounds: config.train_rounds.min(3),
    };
    let row_lens_wire = 1 + num_rows * compact_width(sample.max_row_len);

    // --- Candidate 0: Direct ---
    let direct_res = estimate_framed_residuals_wire(
        eval_slice,
        &[],
        if use_holdout {
            None
        } else {
            Some(&sample.radix)
        },
        num_rows,
        eval_scale,
        &probe_cfg,
        seed,
    );
    let direct_wire = row_lens_wire + direct_res.wire_bytes;

    let mut best_choice = AnchorChoice::Direct;
    let mut best_wire = direct_wire;

    // --- Candidate 1: WholeDict ---
    if whole_dict_viable {
        let mut wd_probe: Vec<&'a [u8]> = Vec::new();
        let mut wd_probe_bytes = 0usize;
        let wd_slice: &[&'a [u8]] =
            if sample.uniq_rows.len() <= 128 && sample.unique_bytes <= 8 * 1024 {
                wd_probe_bytes = sample.unique_bytes;
                &sample.uniq_rows
            } else {
                let stride = (sample.uniq_rows.len() / 128).max(1);
                wd_probe.reserve(128);
                for &r in sample.uniq_rows.iter().step_by(stride) {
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
            &probe_cfg,
            None,
        );
        let anchor_table_wire =
            8 + est_distinct * compact_width(sample.max_unique_len) + anchor_payload_wire;
        let whole_dict_wire = anchor_table_wire + mini_ids_wire;

        if whole_dict_wire < best_wire {
            best_wire = whole_dict_wire;
            best_choice = AnchorChoice::WholeDict;
        }
    }

    // --- Candidate 2: Stride8Prefix ---
    // Require a small 5% wire-byte margin over Direct so marginal prefix gains stay on the
    // faster single-pass Direct decoder; compare Stride8Prefix vs PrefixDict purely on bytes.
    let prefix_ceiling = (direct_wire * 95) / 100;

    if stride8_viable {
        let eval_8groups = eval_m.div_ceil(8);
        let mut s8_anchors: Vec<&'a [u8]> = Vec::with_capacity(eval_8groups);
        let mut s8_residuals: Vec<&'a [u8]> = Vec::with_capacity(eval_m);
        let mut s8_anchor_bytes = 0usize;
        let mut s8_max_anc_len = 0usize;

        for grp in eval_slice.chunks(8) {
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
            num_rows,
            eval_scale,
            &probe_cfg,
            seed,
        );
        let anchor_pay_wire = estimate_anchor_payload_wire(
            &s8_anchors,
            s8_anchor_bytes,
            eval_scale,
            &res_est,
            &probe_cfg,
            seed,
        );
        let n_anchors_full = num_rows.div_ceil(8);
        let anchor_table_wire =
            8 + n_anchors_full * compact_width(s8_max_anc_len) + anchor_pay_wire;
        let prefix_lens_wire = 1 + num_rows * compact_width(sample.stride8_max_plen);
        let s8_wire = row_lens_wire + prefix_lens_wire + anchor_table_wire + res_est.wire_bytes;

        if s8_wire <= prefix_ceiling && s8_wire < best_wire {
            best_wire = s8_wire;
            best_choice = AnchorChoice::Stride8Prefix;
        }
    }

    // --- Candidate 3: PrefixDict ---
    if let Some(prefixes) = prefix_dict_cands {
        let mut pd_residuals: Vec<&'a [u8]> = Vec::with_capacity(eval_m);
        for &r in eval_slice {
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
            &prefixes,
            None,
            num_rows,
            eval_scale,
            &probe_cfg,
            seed,
        );
        // PrefixDict anchors are a fixed dictionary (`anchor_scale = 1.0`), amortized across `num_rows`.
        let anchor_pay_wire = estimate_anchor_payload_wire(
            &prefixes,
            dict_raw_bytes,
            1.0,
            &res_est,
            &probe_cfg,
            seed,
        );
        let anchor_table_wire =
            8 + (prefixes.len() + 1) * compact_width(max_anc_len) + anchor_pay_wire;
        let row_anchors_wire = num_rows; // 1 byte/row anchor ID.
        let pd_wire = row_lens_wire + row_anchors_wire + anchor_table_wire + res_est.wire_bytes;

        if pd_wire <= prefix_ceiling && pd_wire < best_wire {
            best_choice = AnchorChoice::PrefixDict(prefixes);
        }
    }

    best_choice
}

impl FrseBlock {
    pub(super) fn encode_internal(
        rows: &[&[u8]],
        config: &CodecConfig,
        seed: Option<&SeedDictionary>,
    ) -> Self {
        let num_rows = rows.len();
        if num_rows == 0 {
            return Self::empty_block();
        }

        let sample = collect_anchor_sample(rows);
        match select_anchor_mode(&sample, num_rows, config, seed) {
            AnchorChoice::WholeDict => Self::encode_whole_dict(rows, config),
            AnchorChoice::Stride8Prefix => {
                let (row_lens, row_out_offsets, total_raw_bytes) = collect_row_offsets(rows);
                Self::encode_stride8_prefix(
                    rows,
                    row_lens,
                    row_out_offsets,
                    total_raw_bytes,
                    config,
                    seed,
                )
            }
            AnchorChoice::PrefixDict(prefixes) => {
                let (row_lens, row_out_offsets, total_raw_bytes) = collect_row_offsets(rows);
                Self::encode_prefix_dict(
                    rows,
                    &prefixes,
                    row_lens,
                    row_out_offsets,
                    total_raw_bytes,
                    config,
                    seed,
                )
            }
            AnchorChoice::Direct => {
                let (row_lens, row_out_offsets, total_raw_bytes) = collect_row_offsets(rows);
                Self::encode_direct(
                    rows,
                    &sample.radix,
                    row_lens,
                    row_out_offsets,
                    total_raw_bytes,
                    config,
                    seed,
                )
            }
        }
    }

    fn empty_block() -> Self {
        let mut blk = Self {
            num_rows: 0,
            total_raw_bytes: 0,
            sym_dict: None,
            external_seed_fingerprint: None,
            data: BlockData::Framed {
                prefix: None,
                row_lens: Vec::new(),
                row_out_offsets: vec![0],
                residuals: ResidualData::Empty,
            },
            wire_bytes: 0,
        };
        blk.wire_bytes = blk.compute_wire_bytes();
        blk
    }

    fn encode_whole_dict(rows: &[&[u8]], config: &CodecConfig) -> Self {
        let num_rows = rows.len();
        let mut anchor_data = Vec::new();
        let mut anchor_offsets = Vec::with_capacity(512);
        anchor_offsets.push(0u32);
        let mut map: HashMap<&[u8], u32> = HashMap::with_capacity(512);
        let mut ids = Vec::with_capacity(num_rows);
        let mut total_raw = 0u32;
        let mut max_anc_len = 0usize;

        for &row in rows {
            let Ok(rlen) = u32::try_from(row.len()) else {
                panic!("row byte length exceeds u32::MAX");
            };
            let Some(next) = total_raw.checked_add(rlen) else {
                panic!("block uncompressed size exceeds u32::MAX");
            };
            total_raw = next;
            let id = if let Some(&ex) = map.get(row) {
                ex
            } else {
                let nid = (anchor_offsets.len() - 1) as u32;
                anchor_data.extend_from_slice(row);
                anchor_offsets.push(anchor_data.len() as u32);
                max_anc_len = max_anc_len.max(row.len());
                map.insert(row, nid);
                nid
            };
            ids.push(id);
        }

        let distinct = anchor_offsets.len() - 1;
        let mini = MiniBlockIds::encode(&ids, distinct);

        // Compute group_out_offsets (`n_groups + 1`) so decode_all runs in 4-quarter ILP without
        // storing per-row `row_lens` or `row_out_offsets`.
        let n_groups = mini.group_count();
        let mut group_out_offsets = Vec::with_capacity(n_groups + 1);
        group_out_offsets.push(0u32);
        let mut g_acc = 0u32;
        for g in 0..n_groups {
            let base = g * 64;
            let count = (num_rows - base).min(64);
            match mini.group_kind(g) {
                GroupKind::Constant(c) => {
                    let l = anchor_offsets[c as usize + 1] - anchor_offsets[c as usize];
                    g_acc += l * (count as u32);
                }
                GroupKind::Packed => {
                    for &id in &ids[base..base + count] {
                        g_acc += anchor_offsets[id as usize + 1] - anchor_offsets[id as usize];
                    }
                }
            }
            group_out_offsets.push(g_acc);
        }

        let mut anchor_hashes = Vec::with_capacity(distinct);
        let mut anchor_slices = Vec::with_capacity(distinct);
        for i in 0..distinct {
            let s = &anchor_data[anchor_offsets[i] as usize..anchor_offsets[i + 1] as usize];
            anchor_hashes.push(fnv1a_64(s));
            anchor_slices.push(s);
        }

        // Compress the anchor table on the wire as one contiguous slice when worthwhile.
        let (sym_dict, sym_enc) = SymDict::train(&anchor_slices, config);
        let mut comp_anchors = Vec::with_capacity(anchor_data.len());
        if sym_dict.n_syms > 0 && !anchor_data.is_empty() {
            sym_enc.encode(&anchor_data, &mut comp_anchors);
        }
        let (wire_compressed, wire_payload, final_dict) = if sym_dict.n_syms > 0
            && sym_dict.wire_bytes() + comp_anchors.len() < anchor_data.len()
        {
            (true, comp_anchors, Some(Arc::new(sym_dict)))
        } else {
            (false, anchor_data.clone(), None)
        };

        anchor_data.resize(anchor_data.len() + 64, 0);

        let anchors = AnchorTable {
            data: anchor_data,
            offsets: anchor_offsets,
            hashes: anchor_hashes,
            wire_payload,
            wire_compressed,
            max_len: max_anc_len,
        };

        let mut blk = Self {
            num_rows,
            total_raw_bytes: total_raw as usize,
            sym_dict: final_dict,
            external_seed_fingerprint: None,
            data: BlockData::WholeDict {
                anchors,
                ids: mini,
                group_out_offsets,
            },
            wire_bytes: 0,
        };
        blk.wire_bytes = blk.compute_wire_bytes();
        blk
    }

    fn encode_stride8_prefix(
        rows: &[&[u8]],
        row_lens: Vec<u32>,
        row_out_offsets: Vec<u32>,
        total_raw_bytes: usize,
        config: &CodecConfig,
        seed: Option<&SeedDictionary>,
    ) -> Self {
        let num_rows = rows.len();
        let n_anchors = num_rows.div_ceil(8);
        let mut anchor_data = Vec::new();
        let mut anchor_offsets = Vec::with_capacity(n_anchors + 1);
        anchor_offsets.push(0u32);
        let mut prefix_lens = Vec::with_capacity(num_rows);
        let mut residuals: Vec<&[u8]> = Vec::with_capacity(num_rows);
        let mut max_anc_len = 0usize;

        for g in 0..n_anchors {
            let base = g * 8;
            let anchor = rows[base];
            anchor_data.extend_from_slice(anchor);
            anchor_offsets.push(anchor_data.len() as u32);
            max_anc_len = max_anc_len.max(anchor.len());
            let alen = anchor.len().min(usize::from(u16::MAX));
            prefix_lens.push(alen as u16);
            residuals.push(&anchor[alen..]);

            let end = (base + 8).min(num_rows);
            for &r in &rows[base + 1..end] {
                let p = lcp_len(anchor, r).min(usize::from(u16::MAX));
                prefix_lens.push(p as u16);
                residuals.push(&r[p..]);
            }
        }

        Self::finish_prefix_frame(
            anchor_data,
            anchor_offsets,
            max_anc_len,
            PrefixIndex::Stride8 { prefix_lens },
            &residuals,
            row_lens,
            row_out_offsets,
            total_raw_bytes,
            config,
            seed,
        )
    }

    fn encode_prefix_dict(
        rows: &[&[u8]],
        sorted_prefixes: &[&[u8]],
        row_lens: Vec<u32>,
        row_out_offsets: Vec<u32>,
        total_raw_bytes: usize,
        config: &CodecConfig,
        seed: Option<&SeedDictionary>,
    ) -> Self {
        let num_rows = rows.len();
        let mut anchor_data = Vec::new();
        let mut anchor_offsets = Vec::with_capacity(sorted_prefixes.len() + 2);
        // Anchor 0 is always the empty prefix "" (eliminates any sentinel value).
        anchor_offsets.push(0u32);
        anchor_offsets.push(0u32);
        let mut max_anc_len = 0usize;
        for &p in sorted_prefixes {
            anchor_data.extend_from_slice(p);
            anchor_offsets.push(anchor_data.len() as u32);
            max_anc_len = max_anc_len.max(p.len());
        }

        let mut row_anchors = Vec::with_capacity(num_rows);
        let mut residuals: Vec<&[u8]> = Vec::with_capacity(num_rows);
        for &r in rows {
            let idx = sorted_prefixes.partition_point(|&p| p <= r);
            if idx > 0 && r.starts_with(sorted_prefixes[idx - 1]) {
                row_anchors.push(idx as u8);
                residuals.push(&r[sorted_prefixes[idx - 1].len()..]);
            } else {
                row_anchors.push(0u8);
                residuals.push(r);
            }
        }

        Self::finish_prefix_frame(
            anchor_data,
            anchor_offsets,
            max_anc_len,
            PrefixIndex::Dict { row_anchors },
            &residuals,
            row_lens,
            row_out_offsets,
            total_raw_bytes,
            config,
            seed,
        )
    }

    /// Shared anchor-compression + uniform residual coding pipeline for both `Stride8Prefix` and
    /// `PrefixDict`.
    #[allow(clippy::too_many_arguments)]
    fn finish_prefix_frame(
        mut anchor_data: Vec<u8>,
        anchor_offsets: Vec<u32>,
        max_anc_len: usize,
        index: PrefixIndex,
        residuals: &[&[u8]],
        row_lens: Vec<u32>,
        row_out_offsets: Vec<u32>,
        total_raw_bytes: usize,
        config: &CodecConfig,
        seed: Option<&SeedDictionary>,
    ) -> Self {
        let num_rows = row_lens.len();
        let n_anchors = anchor_offsets.len() - 1;
        let anchor_slices: Vec<&[u8]> = (0..n_anchors)
            .map(|i| &anchor_data[anchor_offsets[i] as usize..anchor_offsets[i + 1] as usize])
            .collect();

        let (sym_dict, sym_enc, seed_fp) = select_sym_dict(residuals, &anchor_slices, config, seed);

        // Compress anchors on wire as one contiguous slice using the same `sym_dict`.
        let mut comp_anchors = Vec::with_capacity(anchor_data.len());
        let anchors_ok = sym_dict.n_syms > 0
            && !anchor_data.is_empty()
            && sym_enc.covers_all_bytes(&anchor_data);
        if anchors_ok {
            sym_enc.encode(&anchor_data, &mut comp_anchors);
        }
        let (wire_compressed, wire_payload) =
            if anchors_ok && comp_anchors.len() < anchor_data.len() {
                (true, comp_anchors)
            } else {
                (false, anchor_data.clone())
            };

        let total_res_bytes: usize = residuals.iter().map(|r| r.len()).sum();
        let res_sample = if total_res_bytes > 0 {
            Some(RadixSample::from_rows(residuals))
        } else {
            None
        };
        let residual_data = if total_res_bytes == 0 {
            ResidualData::Empty
        } else if let Some(ref sample) = res_sample
            && let Some(r4) = try_encode_radix4(residuals, sample, total_res_bytes)
        {
            r4
        } else {
            let r64_cand = res_sample.as_ref().and_then(discover_radix64_sample);
            encode_sym_or_radix64_or_raw(
                residuals,
                total_res_bytes,
                Some((Arc::clone(&sym_dict), Arc::clone(&sym_enc))),
                r64_cand,
                wire_compressed || seed_fp.is_some(),
            )
        };

        let uses_sym = wire_compressed || matches!(residual_data, ResidualData::Sym { .. });
        let final_dict = if uses_sym { Some(sym_dict) } else { None };
        let final_seed_fp = if uses_sym { seed_fp } else { None };
        anchor_data.resize(anchor_data.len() + 64, 0);

        let prefix = PrefixFrame {
            anchors: AnchorTable {
                data: anchor_data,
                offsets: anchor_offsets,
                hashes: Vec::new(),
                wire_payload,
                wire_compressed,
                max_len: max_anc_len,
            },
            index,
        };

        let mut blk = Self {
            num_rows,
            total_raw_bytes,
            sym_dict: final_dict,
            external_seed_fingerprint: final_seed_fp,
            data: BlockData::Framed {
                prefix: Some(prefix),
                row_lens,
                row_out_offsets,
                residuals: residual_data,
            },
            wire_bytes: 0,
        };
        blk.wire_bytes = blk.compute_wire_bytes();
        blk
    }

    fn encode_direct(
        rows: &[&[u8]],
        sample: &RadixSample<'_>,
        row_lens: Vec<u32>,
        row_out_offsets: Vec<u32>,
        total_raw_bytes: usize,
        config: &CodecConfig,
        seed: Option<&SeedDictionary>,
    ) -> Self {
        if total_raw_bytes == 0 {
            return Self::finish_direct(
                rows.len(),
                0,
                row_lens,
                row_out_offsets,
                ResidualData::Empty,
                None,
                None,
            );
        }

        // Fast algebraic radix check using already-collected fused sample telemetry (zero
        // redundant sampling and zero full-block scans for prose/JSON/UTF-8):
        // 1. 4-bit (`SkeletonNibble16` / `Nibble16`, with PFOR sparse exceptions): UUIDs, hex, DNA.
        // 2. High-entropy 6-bit (`Radix64`): Base64, Base62, ULID, JWT tokens (skips `Sym`).
        let mut deferred_r64: Option<Radix64Candidate> = None;
        {
            if let Some(radix_res) = try_encode_radix4(rows, sample, total_raw_bytes) {
                return Self::finish_direct(
                    rows.len(),
                    total_raw_bytes,
                    row_lens,
                    row_out_offsets,
                    radix_res,
                    None,
                    None,
                );
            }
            if let Some(cand) = discover_radix64_sample(sample) {
                if cand.high_entropy {
                    if let Some(r64_res) = try_encode_radix64(rows, total_raw_bytes, cand) {
                        return Self::finish_direct(
                            rows.len(),
                            total_raw_bytes,
                            row_lens,
                            row_out_offsets,
                            r64_res,
                            None,
                            None,
                        );
                    }
                } else {
                    // Defer full-block Radix64 check until after `Sym` (only runs if `Sym` fails
                    // to beat 1.33x).
                    deferred_r64 = Some(cand);
                }
            }
        }

        let (sym_dict, sym_enc, seed_fp) = select_sym_dict(rows, &[], config, seed);
        let residual_data = encode_sym_or_radix64_or_raw(
            rows,
            total_raw_bytes,
            Some((Arc::clone(&sym_dict), Arc::clone(&sym_enc))),
            deferred_r64,
            seed_fp.is_some(),
        );
        let uses_sym = matches!(residual_data, ResidualData::Sym { .. });

        Self::finish_direct(
            rows.len(),
            total_raw_bytes,
            row_lens,
            row_out_offsets,
            residual_data,
            if uses_sym { Some(sym_dict) } else { None },
            if uses_sym { seed_fp } else { None },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_direct(
        num_rows: usize,
        total_raw_bytes: usize,
        row_lens: Vec<u32>,
        row_out_offsets: Vec<u32>,
        residuals: ResidualData,
        sym_dict: Option<Arc<SymDict>>,
        external_seed_fingerprint: Option<u64>,
    ) -> Self {
        let mut blk = Self {
            num_rows,
            total_raw_bytes,
            sym_dict,
            external_seed_fingerprint,
            data: BlockData::Framed {
                prefix: None,
                row_lens,
                row_out_offsets,
                residuals,
            },
            wire_bytes: 0,
        };
        blk.wire_bytes = blk.compute_wire_bytes();
        blk
    }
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

    // Exact zero-false-negative pre-filter: any `len >= min_len` prefix occurring `>= min_sup`
    // times must hash its 4-byte head into a bucket of count `>= min_sup`.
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

    // Monotone stack over the adjacent LCP array yields every maximal shared prefix interval.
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

    // Greedily pick up to 255 prefix-free prefixes maximizing estimated byte savings.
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
    // Exact full-block necessary condition: total stripped bytes must exceed dictionary storage
    // plus 1B/row anchor IDs before handing the candidate to sample-based MDL scoring.
    let dict_bytes: usize = selected.iter().map(|p| p.len()).sum();
    let est_matched_full = ((matched_bytes as f64) * (num_rows as f64) / (m as f64)) as usize;
    if est_matched_full > dict_bytes + selected.len() * 4 + num_rows {
        Some(selected)
    } else {
        None
    }
}

fn collect_row_offsets(rows: &[&[u8]]) -> (Vec<u32>, Vec<u32>, usize) {
    let mut row_lens = Vec::with_capacity(rows.len());
    let mut row_out_offsets = Vec::with_capacity(rows.len() + 1);
    row_out_offsets.push(0u32);
    let mut acc = 0u32;
    for &r in rows {
        let Ok(l) = u32::try_from(r.len()) else {
            panic!("row byte length exceeds u32::MAX");
        };
        row_lens.push(l);
        let Some(next_acc) = acc.checked_add(l) else {
            panic!("block uncompressed size exceeds u32::MAX");
        };
        acc = next_acc;
        row_out_offsets.push(acc);
    }
    (row_lens, row_out_offsets, acc as usize)
}

fn select_sym_dict(
    residuals: &[&[u8]],
    extra: &[&[u8]],
    config: &CodecConfig,
    seed: Option<&SeedDictionary>,
) -> (Arc<SymDict>, Arc<SymEncoder>, Option<u64>) {
    select_sym_dict_scaled(residuals, extra, 0, config, seed)
}

fn select_sym_dict_scaled(
    residuals: &[&[u8]],
    extra: &[&[u8]],
    target_raw_bytes: usize,
    config: &CodecConfig,
    seed: Option<&SeedDictionary>,
) -> (Arc<SymDict>, Arc<SymEncoder>, Option<u64>) {
    if let Some(s) = seed {
        let all_ok = residuals.iter().all(|r| s.encoder.covers_all_bytes(r))
            && extra.iter().all(|r| s.encoder.covers_all_bytes(r));
        if all_ok {
            return (
                Arc::clone(&s.dict),
                Arc::clone(&s.encoder),
                Some(s.fingerprint()),
            );
        }
    }
    let (d, e) = if extra.is_empty() {
        SymDict::train_scaled(residuals, target_raw_bytes, config)
    } else {
        let mut combined = Vec::with_capacity(residuals.len() + extra.len());
        combined.extend_from_slice(residuals);
        combined.extend_from_slice(extra);
        SymDict::train_scaled(&combined, target_raw_bytes, config)
    };
    (Arc::new(d), Arc::new(e), None)
}

/// Try uniform `SkeletonNibble16` or `Nibble16` encoding with optional PFOR sparse exceptions.
/// Returns `Some(ResidualData)` only when exceptions stay within budget (`<= 6.25%` rows and
/// `<= 10%` raw bytes) and total wire bytes strictly beat `Raw`.
fn try_encode_radix4(
    rows: &[&[u8]],
    sample: &RadixSample<'_>,
    total_raw_bytes: usize,
) -> Option<ResidualData> {
    let cand = Radix4Candidate::discover(sample, rows)?;
    let max_ex_rows = rows.len() / 16;
    let max_ex_bytes = total_raw_bytes / 10;

    match cand {
        Radix4Candidate::SkeletonNibble16 { alpha, skeleton } => {
            let per_row = usize::from(skeleton.var_len).div_ceil(2);
            let meta_bytes = 16 + 9 + skeleton.const_mask.count_ones() as usize;
            let mut offsets = Vec::with_capacity(rows.len() + 1);
            let mut payload = Vec::with_capacity(rows.len() * per_row + 32);
            let mut ex_ids = Vec::new();
            let mut ex_offs = Vec::new();
            let mut ex_data = Vec::new();

            for (r_idx, &r) in rows.iter().enumerate() {
                offsets.push(payload.len() as u32);
                if skeleton.matches_row(r, &alpha) {
                    skeleton.encode(r, &alpha, &mut payload);
                } else {
                    if ex_ids.len() >= max_ex_rows || ex_data.len() + r.len() > max_ex_bytes {
                        return None;
                    }
                    if ex_offs.is_empty() {
                        ex_offs.push(0u32);
                    }
                    ex_ids.push(r_idx as u32);
                    ex_data.extend_from_slice(r);
                    ex_offs.push(ex_data.len() as u32);
                }
            }
            offsets.push(payload.len() as u32);

            let exceptions = if ex_ids.is_empty() {
                None
            } else {
                Some(Box::new(RadixExceptions {
                    row_ids: ex_ids,
                    offsets: ex_offs,
                    data: ex_data,
                }))
            };
            let ex_wire = exceptions.as_deref().map_or(0, RadixExceptions::wire_bytes);
            if payload.len() + meta_bytes + ex_wire >= total_raw_bytes {
                return None;
            }
            payload.resize(payload.len() + 32, 0);
            Some(ResidualData::SkeletonNibble16 {
                alpha,
                skeleton,
                offsets,
                payload,
                exceptions,
            })
        }
        Radix4Candidate::Nibble16 { alpha } => {
            let nonempty = rows.iter().filter(|r| !r.is_empty()).count();
            if nonempty == 0 || total_raw_bytes < nonempty * 6 {
                return None;
            }
            let mut offsets = Vec::with_capacity(rows.len() + 1);
            let mut payload = Vec::with_capacity(total_raw_bytes / 2 + 32);
            let mut ex_ids = Vec::new();
            let mut ex_offs = Vec::new();
            let mut ex_data = Vec::new();

            for (r_idx, &r) in rows.iter().enumerate() {
                offsets.push(payload.len() as u32);
                if alpha.covers(r) {
                    alpha.encode(r, &mut payload);
                } else {
                    if ex_ids.len() >= max_ex_rows || ex_data.len() + r.len() > max_ex_bytes {
                        return None;
                    }
                    if ex_offs.is_empty() {
                        ex_offs.push(0u32);
                    }
                    ex_ids.push(r_idx as u32);
                    ex_data.extend_from_slice(r);
                    ex_offs.push(ex_data.len() as u32);
                }
            }
            offsets.push(payload.len() as u32);

            let exceptions = if ex_ids.is_empty() {
                None
            } else {
                Some(Box::new(RadixExceptions {
                    row_ids: ex_ids,
                    offsets: ex_offs,
                    data: ex_data,
                }))
            };
            let ex_wire = exceptions.as_deref().map_or(0, RadixExceptions::wire_bytes);
            if payload.len() + 16 + ex_wire >= total_raw_bytes {
                return None;
            }
            payload.resize(payload.len() + 32, 0);
            Some(ResidualData::Nibble16 {
                alpha,
                offsets,
                payload,
                exceptions,
            })
        }
    }
}

/// Encode `rows` as uniform `Radix64` (with optional PFOR sparse exceptions) when total wire
/// bytes (`payload + 64B alpha + exceptions`) strictly beat `ceiling_bytes`.
fn try_encode_radix64(
    rows: &[&[u8]],
    ceiling_bytes: usize,
    cand: Radix64Candidate,
) -> Option<ResidualData> {
    // Fast lower-bound wire check before touching any bytes of `rows`.
    let est_payload: usize = rows.iter().map(|r| (r.len() * 6).div_ceil(8)).sum();
    if est_payload + 64 >= ceiling_bytes {
        return None;
    }

    let alpha = refine_radix64_alpha(cand, rows);
    let total_raw_bytes: usize = rows.iter().map(|r| r.len()).sum();
    let max_ex_rows = rows.len() / 16;
    let max_ex_bytes = total_raw_bytes / 10;

    let mut offsets = Vec::with_capacity(rows.len() + 1);
    let mut payload = Vec::with_capacity(est_payload + 32);
    let mut ex_ids = Vec::new();
    let mut ex_offs = Vec::new();
    let mut ex_data = Vec::new();

    for (r_idx, &r) in rows.iter().enumerate() {
        offsets.push(payload.len() as u32);
        if alpha.covers(r) {
            alpha.encode(r, &mut payload);
        } else {
            if ex_ids.len() >= max_ex_rows || ex_data.len() + r.len() > max_ex_bytes {
                return None;
            }
            if ex_offs.is_empty() {
                ex_offs.push(0u32);
            }
            ex_ids.push(r_idx as u32);
            ex_data.extend_from_slice(r);
            ex_offs.push(ex_data.len() as u32);
        }
    }
    offsets.push(payload.len() as u32);

    let exceptions = if ex_ids.is_empty() {
        None
    } else {
        Some(Box::new(RadixExceptions {
            row_ids: ex_ids,
            offsets: ex_offs,
            data: ex_data,
        }))
    };
    let ex_wire = exceptions.as_deref().map_or(0, RadixExceptions::wire_bytes);
    if payload.len() + 64 + ex_wire >= ceiling_bytes {
        return None;
    }
    payload.resize(payload.len() + 32, 0);
    Some(ResidualData::Radix64 {
        alpha,
        offsets,
        payload,
        exceptions,
    })
}

/// MDL residual selector across `Sym`, deferred `Radix64`, and `Raw`.
fn encode_sym_or_radix64_or_raw(
    residuals: &[&[u8]],
    total_res_bytes: usize,
    sym: Option<(Arc<SymDict>, Arc<SymEncoder>)>,
    r64_cand: Option<Radix64Candidate>,
    dict_already_paid: bool,
) -> ResidualData {
    let mut best_sym: Option<(usize, ResidualData)> = None;
    if let Some((dict, enc)) = sym
        && !enc.is_empty()
    {
        let mut offsets = Vec::with_capacity(residuals.len() + 1);
        let mut payload = Vec::with_capacity(total_res_bytes / 2 + 64);
        enc.encode_rows_uniform(residuals, &mut offsets, &mut payload);
        let dict_overhead = if dict_already_paid {
            0
        } else {
            dict.wire_bytes()
        };
        let sym_wire = payload.len() + dict_overhead;
        if sym_wire < total_res_bytes {
            payload.resize(payload.len() + 32, 0);
            best_sym = Some((
                sym_wire,
                ResidualData::Sym {
                    dict,
                    offsets,
                    payload,
                },
            ));
        }
    }

    let ceiling = best_sym
        .as_ref()
        .map_or(total_res_bytes, |(sym_wire, _)| *sym_wire);
    if let Some(cand) = r64_cand
        && let Some(r64_res) = try_encode_radix64(residuals, ceiling, cand)
    {
        return r64_res;
    }

    if let Some((_, sym_res)) = best_sym {
        return sym_res;
    }

    let mut offsets = Vec::with_capacity(residuals.len() + 1);
    let mut payload = Vec::with_capacity(total_res_bytes + 32);
    for &res in residuals {
        offsets.push(payload.len() as u32);
        payload.extend_from_slice(res);
    }
    offsets.push(payload.len() as u32);
    payload.resize(payload.len() + 32, 0);
    ResidualData::Raw { offsets, payload }
}
