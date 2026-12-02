//! Block encoding: fused structural sampling, 1-hop anchor frame selection (`WholeDict` /
//! `Stride8Prefix` / `PrefixDict` / `Direct`), and MDL-gated uniform residual coding
//! (`SkeletonNibble16` / `Nibble16` / `Radix64` / `Sym` / `Raw` / `Empty`, with PFOR sparse
//! exception patching on radix modes).

use std::collections::HashMap;
use std::sync::Arc;

use super::{AnchorTable, BlockData, FrseBlock, PrefixFrame, PrefixIndex, ResidualData};
use crate::bytes::{coprime_stride, fnv1a_64, lcp_len};
use crate::config::{AblationFlags, CodecConfig};
use crate::mini_block::{GroupKind, MiniBlockIds};
use crate::radix::{
    Radix4Candidate, Radix64Candidate, RadixExceptions, RadixSample, discover_radix64_sample,
    mask_popcount, refine_radix64_alpha,
};
use crate::sym::{SeedDictionary, SymDict, SymEncoder};

impl FrseBlock {
    pub(super) fn encode_internal(
        rows: &[&[u8]],
        config: &CodecConfig,
        seed: Option<&SeedDictionary>,
    ) -> Self {
        let num_rows = rows.len();
        if num_rows == 0 {
            return Self::empty_block(config.ablations);
        }

        // Single fused coprime sample (`<= 512` rows) feeding anchor selection AND direct radix
        // discovery without redundant passes over `rows`.
        let sample_n = num_rows.min(512);
        let step = coprime_stride((num_rows / sample_n).max(1));
        let expected_sampled = num_rows.div_ceil(step);
        let max_whole_dict_uniq = expected_sampled * 45;
        let mut sample_rows: Vec<&[u8]> = Vec::with_capacity(expected_sampled);
        let mut byte_mask = [0u64; 4];
        let mut len_hist = [0u16; 65];
        let mut sampled_bytes = 0usize;

        let check_anchors = config.ablations.enable_anchors && num_rows >= 16;
        let mut uniq: HashMap<&[u8], usize> = if check_anchors {
            HashMap::with_capacity(sample_n)
        } else {
            HashMap::new()
        };
        let mut track_uniq = check_anchors;
        let mut unique_bytes = 0usize;
        let mut adj_lcp = 0usize;
        let mut adj_cnt = 0usize;

        for idx in (0..num_rows).step_by(step) {
            let r = rows[idx];
            sample_rows.push(r);
            sampled_bytes += r.len();
            if r.len() <= 64 {
                len_hist[r.len()] += 1;
            }
            for &b in r {
                byte_mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
            }
            if track_uniq {
                let entry = uniq.entry(r).or_insert(0);
                if *entry == 0 {
                    unique_bytes += r.len();
                }
                *entry += 1;
                // Exact zero-false-negative early-reject: `uniq.len()` is monotonic, so once
                // `uniq.len() / expected_sampled >= 0.45`, WholeDict is mathematically impossible.
                if uniq.len() * 100 >= max_whole_dict_uniq {
                    track_uniq = false;
                }
            }
            if check_anchors && idx + 1 < num_rows {
                adj_lcp += lcp_len(r, rows[idx + 1]);
                adj_cnt += 1;
            }
        }

        if check_anchors {
            let sampled = sample_rows.len().max(1);
            let avg_lcp = if adj_cnt > 0 {
                adj_lcp as f64 / adj_cnt as f64
            } else {
                0.0
            };
            let avg_len = sampled_bytes as f64 / sampled as f64;

            // 1. WholeDict: low cardinality (byte-weighted to avoid trapping empty+long columns).
            if track_uniq {
                let distinct_ratio = uniq.len() as f64 / sampled as f64;
                if distinct_ratio < 0.25
                    || (distinct_ratio < 0.45 && unique_bytes * 100 <= sampled_bytes.max(1) * 70)
                {
                    return Self::encode_whole_dict(rows, config);
                }
            }
            // 2. Stride8Prefix: local/sorted prefix correlation.
            if avg_lcp >= 10.0 && avg_lcp >= avg_len * 0.25 {
                let (row_lens, row_out_offsets, total_raw_bytes) = collect_row_offsets(rows);
                return Self::encode_stride8_prefix(
                    rows,
                    row_lens,
                    row_out_offsets,
                    total_raw_bytes,
                    config,
                    seed,
                );
            }
            // 3. PrefixDict: unsorted global frequent long prefixes (URLs, ARNs, paths).
            if avg_len >= 24.0
                && let Some(prefixes) = mine_frequent_prefixes(&sample_rows, sampled_bytes)
            {
                let (row_lens, row_out_offsets, total_raw_bytes) = collect_row_offsets(rows);
                return Self::encode_prefix_dict(
                    rows,
                    &prefixes,
                    row_lens,
                    row_out_offsets,
                    total_raw_bytes,
                    config,
                    seed,
                );
            }
        }

        let radix_sample = RadixSample {
            rows: sample_rows,
            byte_mask,
            distinct_bytes: mask_popcount(byte_mask),
            len_hist,
        };
        let (row_lens, row_out_offsets, total_raw_bytes) = collect_row_offsets(rows);
        Self::encode_direct(
            rows,
            &radix_sample,
            row_lens,
            row_out_offsets,
            total_raw_bytes,
            config,
            seed,
        )
    }

    fn empty_block(ablations: AblationFlags) -> Self {
        let mut blk = Self {
            ablations,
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
            ablations: config.ablations,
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
        let res_sample = if config.ablations.enable_radix && total_res_bytes > 0 {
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
            ablations: config.ablations,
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
                config.ablations,
            );
        }

        // Fast algebraic radix check using already-collected fused sample telemetry (zero
        // redundant sampling and zero full-block scans for prose/JSON/UTF-8):
        // 1. 4-bit (`SkeletonNibble16` / `Nibble16`, with PFOR sparse exceptions): UUIDs, hex, DNA.
        // 2. High-entropy 6-bit (`Radix64`): Base64, Base62, ULID, JWT tokens (skips `Sym`).
        let mut deferred_r64: Option<Radix64Candidate> = None;
        if config.ablations.enable_radix {
            if let Some(radix_res) = try_encode_radix4(rows, sample, total_raw_bytes) {
                return Self::finish_direct(
                    rows.len(),
                    total_raw_bytes,
                    row_lens,
                    row_out_offsets,
                    radix_res,
                    None,
                    None,
                    config.ablations,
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
                            config.ablations,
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
            config.ablations,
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
        ablations: AblationFlags,
    ) -> Self {
        let mut blk = Self {
            ablations,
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

/// Mine up to 255 prefix-free frequent long prefixes (`len >= 20`) from a coprime sample using
/// exact LCP-interval mining on the sorted sample. Includes an exact 4-byte prefix bucket
/// pre-filter (zero false negatives) so non-prefixed prose/JSON/random columns skip sorting.
fn mine_frequent_prefixes<'a>(sample: &[&'a [u8]], sampled_bytes: usize) -> Option<Vec<&'a [u8]>> {
    let m = sample.len();
    if m < 16 {
        return None;
    }
    let min_sup = (m / 64).max(4);
    let min_len = 20usize;

    // Necessary condition: any `len >= 20` prefix occurring `>= min_sup` times must have its
    // 4-byte head hash into a bucket of count `>= min_sup`. Zero heap allocation, zero false
    // negatives.
    let mut head_buckets = [0u16; 256];
    let mut long_rows = 0usize;
    let mut any_frequent_head = false;
    for &r in sample {
        if r.len() >= min_len {
            long_rows += 1;
            let key = u32::from_le_bytes([r[0], r[1], r[2], r[3]]);
            let slot = (key.wrapping_mul(0x9E37_79B1) >> 24) as usize;
            let next = head_buckets[slot].saturating_add(1);
            head_buckets[slot] = next;
            if usize::from(next) >= min_sup {
                any_frequent_head = true;
            }
        }
    }
    if long_rows * 100 < m * 40 || !any_frequent_head {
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

    let mut matched_rows = 0usize;
    let mut matched_bytes = 0usize;
    for &r in sample {
        let idx = selected.partition_point(|&p| p <= r);
        if idx > 0 && r.starts_with(selected[idx - 1]) {
            matched_rows += 1;
            matched_bytes += selected[idx - 1].len();
        }
    }
    let dict_bytes: usize = selected.iter().map(|p| p.len()).sum();
    if matched_rows * 100 >= m * 40
        && matched_bytes * 100 >= sampled_bytes.max(1) * 25
        && matched_bytes > dict_bytes * 4 + m * 4
    {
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
        SymDict::train(residuals, config)
    } else {
        let mut combined = Vec::with_capacity(residuals.len() + extra.len());
        combined.extend_from_slice(residuals);
        combined.extend_from_slice(extra);
        SymDict::train(&combined, config)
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
