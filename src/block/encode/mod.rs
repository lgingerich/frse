//! Block encoding pipeline: per-mode 1-hop anchor encoders (`WholeDict`, `Stride8Prefix`,
//! `PrefixDict`, `Direct`) and MDL-gated uniform residual coding (`SkeletonNibble16`, `Nibble16`,
//! `Radix64`, `Sym`, `Raw`, `Empty`).
//!
//! Submodules:
//! - [`select`]: Contiguous 32-row chunk sampling, Chao2 cardinality extrapolation, prefix mining,
//!   and holdout sample-based MDL anchor selection.

mod select;

use std::collections::HashMap;
use std::sync::Arc;

use select::{AnchorChoice, collect_anchor_sample, select_anchor_mode};

use super::{AnchorTable, BlockData, FrseBlock, PrefixFrame, PrefixIndex, ResidualData};
use crate::codecs::mini_block::{GroupKind, MiniBlockIds};
use crate::codecs::radix::{
    Radix4Candidate, Radix64Candidate, RadixEncoded, RadixSample, discover_radix64_sample,
    encode_with_pfor_exceptions, refine_radix64_alpha,
};
use crate::codecs::sym::{SeedDictionary, SymDict, SymEncoder};
use crate::config::CodecConfig;
use crate::util::bytes::{fnv1a_64, lcp_len};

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
    match cand {
        Radix4Candidate::SkeletonNibble16 { alpha, skeleton } => {
            let per_row = usize::from(skeleton.var_len).div_ceil(2);
            let meta_bytes = 16 + 9 + skeleton.const_mask.count_ones() as usize;
            let RadixEncoded {
                offsets,
                payload,
                exceptions,
            } = encode_with_pfor_exceptions(
                rows,
                total_raw_bytes,
                rows.len() * per_row,
                meta_bytes,
                total_raw_bytes,
                |r| skeleton.matches_row(r, &alpha),
                |r, out| skeleton.encode(r, &alpha, out),
            )?;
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
            let RadixEncoded {
                offsets,
                payload,
                exceptions,
            } = encode_with_pfor_exceptions(
                rows,
                total_raw_bytes,
                total_raw_bytes / 2,
                16,
                total_raw_bytes,
                |r| alpha.covers(r),
                |r, out| alpha.encode(r, out),
            )?;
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
    let RadixEncoded {
        offsets,
        payload,
        exceptions,
    } = encode_with_pfor_exceptions(
        rows,
        total_raw_bytes,
        est_payload,
        64,
        ceiling_bytes,
        |r| alpha.covers(r),
        |r, out| alpha.encode(r, out),
    )?;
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
