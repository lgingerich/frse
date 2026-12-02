//! Block encoding: structural sampling, anchor frame selection, dictionary/radix training,
//! and residual encoding.

use std::cmp::Reverse;
use std::collections::HashMap;

use super::{AnchorMode, ResidualMode, VectraBlock, fnv1a_64, lcp_len};
use crate::config::CodecConfig;
use crate::mini_block::MiniBlockIds;
use crate::radix::{RadixModel, pack_nibble16, pack_radix64};
use crate::sym::{SeedDictionary, SymDict, SymEncoder, coprime_stride};

impl VectraBlock {
    /// Encode a block with default zero-config settings (`VectraCodec::default()`).
    #[must_use]
    pub fn encode_default(rows: &[&[u8]]) -> Self {
        Self::encode_internal(rows, &CodecConfig::default(), None)
    }

    pub(super) fn encode_internal(
        rows: &[&[u8]],
        config: &CodecConfig,
        seed: Option<&SeedDictionary>,
    ) -> Self {
        let num_rows = rows.len();
        if num_rows == 0 {
            return Self::empty_block(*config);
        }

        let mut row_lens = Vec::with_capacity(num_rows);
        let mut row_out_offsets = Vec::with_capacity(num_rows + 1);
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
        let total_raw_bytes = acc as usize;

        // Fast structural telemetry on up to 512 sampled rows (< 0.08 ms).
        if config.ablations.enable_anchors && num_rows >= 16 {
            let sample_n = num_rows.min(512);
            let step = coprime_stride((num_rows / sample_n).max(1));
            let mut uniq: HashMap<&[u8], usize> = HashMap::with_capacity(sample_n);
            let mut adj_lcp = 0usize;
            let mut adj_cnt = 0usize;
            let mut sampled = 0usize;
            let mut sampled_bytes = 0usize;
            let mut unique_bytes = 0usize;
            for idx in (0..num_rows).step_by(step) {
                let r = rows[idx];
                sampled += 1;
                sampled_bytes += r.len();
                let entry = uniq.entry(r).or_insert(0);
                if *entry == 0 {
                    unique_bytes += r.len();
                }
                *entry += 1;
                if idx + 1 < num_rows {
                    adj_lcp += lcp_len(r, rows[idx + 1]);
                    adj_cnt += 1;
                }
            }
            let distinct_ratio = uniq.len() as f64 / sampled.max(1) as f64;
            let avg_lcp = if adj_cnt > 0 {
                adj_lcp as f64 / adj_cnt as f64
            } else {
                0.0
            };
            let avg_len = total_raw_bytes as f64 / num_rows as f64;

            // Byte-weighted deduplication check prevents trapping columns with many empty/short
            // repeats plus long unique strings inside WholeDict.
            if distinct_ratio < 0.25
                || (distinct_ratio < 0.45 && unique_bytes * 100 <= sampled_bytes.max(1) * 70)
            {
                return Self::encode_whole_dict(
                    rows,
                    row_lens,
                    row_out_offsets,
                    total_raw_bytes,
                    config,
                );
            }
            if avg_lcp >= 10.0 && avg_lcp >= avg_len * 0.25 {
                return Self::encode_stride8_prefix(
                    rows,
                    row_lens,
                    row_out_offsets,
                    total_raw_bytes,
                    config,
                    seed,
                );
            }
            let mined = mine_frequent_prefixes(rows, 128);
            if !mined.is_empty() {
                return Self::encode_mined_prefix(
                    rows,
                    mined,
                    row_lens,
                    row_out_offsets,
                    total_raw_bytes,
                    config,
                    seed,
                );
            }
        }

        Self::encode_direct(
            rows,
            row_lens,
            row_out_offsets,
            total_raw_bytes,
            config,
            seed,
        )
    }

    fn empty_block(config: CodecConfig) -> Self {
        let mut blk = Self {
            config,
            anchor_mode: AnchorMode::Direct,
            num_rows: 0,
            total_raw_bytes: 0,
            whole_ids: None,
            anchor_data: vec![0u8; 64],
            anchor_offsets: vec![0],
            anchor_hashes: Vec::new(),
            anchor_wire_payload: Vec::new(),
            anchor_wire_compressed: false,
            row_anchor_id: Vec::new(),
            row_prefix_len: Vec::new(),
            row_lens: Vec::new(),
            row_out_offsets: vec![0],
            uniform_mode: Some(ResidualMode::Empty),
            row_modes: Vec::new(),
            row_payload_offsets: vec![0],
            payload: vec![0u8; 32],
            sym_dict: SymDict::empty(),
            uses_external_seed: false,
            radix: RadixModel::disabled(),
            wire_bytes: 0,
        };
        blk.wire_bytes = blk.compute_wire_bytes();
        blk
    }

    fn encode_whole_dict(
        rows: &[&[u8]],
        row_lens: Vec<u32>,
        row_out_offsets: Vec<u32>,
        total_raw_bytes: usize,
        config: &CodecConfig,
    ) -> Self {
        let mut anchor_data = Vec::new();
        let mut anchor_offsets = Vec::with_capacity(512);
        anchor_offsets.push(0u32);
        let mut map: HashMap<&[u8], u32> = HashMap::with_capacity(512);
        let mut ids = Vec::with_capacity(rows.len());

        for &row in rows {
            let id = if let Some(&ex) = map.get(row) {
                ex
            } else {
                let nid = (anchor_offsets.len() - 1) as u32;
                anchor_data.extend_from_slice(row);
                anchor_offsets.push(anchor_data.len() as u32);
                map.insert(row, nid);
                nid
            };
            ids.push(id);
        }

        let distinct = anchor_offsets.len() - 1;
        let mini = MiniBlockIds::encode(&ids, distinct);

        let mut anchor_hashes = Vec::with_capacity(distinct);
        let mut anchor_slices = Vec::with_capacity(distinct);
        for i in 0..distinct {
            let s = &anchor_data[anchor_offsets[i] as usize..anchor_offsets[i + 1] as usize];
            anchor_hashes.push(fnv1a_64(s));
            anchor_slices.push(s);
        }

        // Compress the anchor table on the wire as one contiguous slice.
        let (sym_dict, sym_enc) = SymDict::train(&anchor_slices, config);
        let mut comp_anchors = Vec::with_capacity(anchor_data.len());
        if sym_dict.n_syms > 0 && !anchor_data.is_empty() {
            sym_enc.encode(&anchor_data, config.encode_effort, &mut comp_anchors);
        }
        let (anchor_wire_compressed, anchor_wire_payload, final_dict) =
            if sym_dict.wire_bytes() + comp_anchors.len() < anchor_data.len() {
                (true, comp_anchors, sym_dict)
            } else {
                (false, anchor_data.clone(), SymDict::empty())
            };

        anchor_data.resize(anchor_data.len() + 64, 0);

        let mut blk = Self {
            config: *config,
            anchor_mode: AnchorMode::WholeDict,
            num_rows: rows.len(),
            total_raw_bytes,
            whole_ids: Some(mini),
            anchor_data,
            anchor_offsets,
            anchor_hashes,
            anchor_wire_payload,
            anchor_wire_compressed,
            row_anchor_id: Vec::new(),
            row_prefix_len: Vec::new(),
            row_lens,
            row_out_offsets,
            uniform_mode: Some(ResidualMode::Empty),
            row_modes: Vec::new(),
            row_payload_offsets: vec![0],
            payload: vec![0u8; 32],
            sym_dict: final_dict,
            uses_external_seed: false,
            radix: RadixModel::disabled(),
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
        let mut row_prefix_len = Vec::with_capacity(num_rows);
        let mut residuals: Vec<&[u8]> = Vec::with_capacity(num_rows);

        for g in 0..n_anchors {
            let base = g * 8;
            let anchor = rows[base];
            anchor_data.extend_from_slice(anchor);
            anchor_offsets.push(anchor_data.len() as u32);
            let alen = anchor.len().min(usize::from(u16::MAX));
            row_prefix_len.push(alen as u16);
            residuals.push(&anchor[alen..]);

            let end = (base + 8).min(num_rows);
            for &r in &rows[base + 1..end] {
                let p = lcp_len(anchor, r).min(usize::from(u16::MAX));
                row_prefix_len.push(p as u16);
                residuals.push(&r[p..]);
            }
        }

        let anchor_slices: Vec<&[u8]> = (0..n_anchors)
            .map(|i| &anchor_data[anchor_offsets[i] as usize..anchor_offsets[i + 1] as usize])
            .collect();

        let (sym_dict, sym_enc, uses_external_seed) =
            select_sym_dict(&residuals, &anchor_slices, config, seed);
        let mut radix = if config.ablations.enable_radix {
            RadixModel::discover(&residuals)
        } else {
            RadixModel::disabled()
        };

        // Compress anchors on wire as one contiguous slice using the same `sym_dict`.
        let mut comp_anchors = Vec::with_capacity(anchor_data.len());
        let anchors_ok = sym_dict.n_syms > 0
            && !anchor_data.is_empty()
            && sym_enc.covers_all_bytes(&anchor_data);
        if anchors_ok {
            sym_enc.encode(&anchor_data, config.encode_effort, &mut comp_anchors);
        }
        let (anchor_wire_compressed, anchor_wire_payload) =
            if anchors_ok && comp_anchors.len() < anchor_data.len() {
                (true, comp_anchors)
            } else {
                (false, anchor_data.clone())
            };

        let (uniform_mode, row_modes, row_payload_offsets, mut payload) =
            encode_residual_rows(&residuals, &sym_enc, &mut radix, config.encode_effort);
        let uses_sym = anchor_wire_compressed || uses_sym_mode(uniform_mode, &row_modes);
        let sym_dict = if uses_sym { sym_dict } else { SymDict::empty() };
        payload.resize(payload.len() + 32, 0);
        anchor_data.resize(anchor_data.len() + 64, 0);

        let mut blk = Self {
            config: *config,
            anchor_mode: AnchorMode::Stride8Prefix,
            num_rows,
            total_raw_bytes,
            whole_ids: None,
            anchor_data,
            anchor_offsets,
            anchor_hashes: Vec::new(),
            anchor_wire_payload,
            anchor_wire_compressed,
            row_anchor_id: Vec::new(),
            row_prefix_len,
            row_lens,
            row_out_offsets,
            uniform_mode,
            row_modes,
            row_payload_offsets,
            payload,
            sym_dict,
            uses_external_seed: uses_external_seed && uses_sym,
            radix,
            wire_bytes: 0,
        };
        blk.wire_bytes = blk.compute_wire_bytes();
        blk
    }

    fn encode_mined_prefix(
        rows: &[&[u8]],
        prefixes: Vec<Vec<u8>>,
        row_lens: Vec<u32>,
        row_out_offsets: Vec<u32>,
        total_raw_bytes: usize,
        config: &CodecConfig,
        seed: Option<&SeedDictionary>,
    ) -> Self {
        let num_rows = rows.len();
        let mut anchor_data = Vec::new();
        let mut anchor_offsets = Vec::with_capacity(prefixes.len() + 1);
        anchor_offsets.push(0u32);
        let mut by_first4: HashMap<[u8; 4], Vec<(usize, u8)>> =
            HashMap::with_capacity(prefixes.len());
        for (idx, p) in prefixes.iter().enumerate() {
            anchor_data.extend_from_slice(p);
            anchor_offsets.push(anchor_data.len() as u32);
            if p.len() >= 4 {
                by_first4
                    .entry([p[0], p[1], p[2], p[3]])
                    .or_default()
                    .push((p.len(), idx as u8));
            }
        }
        for list in by_first4.values_mut() {
            list.sort_unstable_by_key(|a| Reverse(a.0));
        }

        let mut row_anchor_id = Vec::with_capacity(num_rows);
        let mut row_prefix_len = Vec::with_capacity(num_rows);
        let mut residuals: Vec<&[u8]> = Vec::with_capacity(num_rows);

        for &row in rows {
            let mut matched = None;
            if row.len() >= 4
                && let Some(cands) = by_first4.get(&[row[0], row[1], row[2], row[3]])
            {
                for &(plen, aid) in cands {
                    if row.len() >= plen && row[..plen] == prefixes[usize::from(aid)][..] {
                        matched = Some((aid, plen));
                        break;
                    }
                }
            }
            if let Some((aid, plen)) = matched {
                row_anchor_id.push(aid);
                row_prefix_len.push(plen as u16);
                residuals.push(&row[plen..]);
            } else {
                row_anchor_id.push(u8::MAX);
                row_prefix_len.push(0);
                residuals.push(row);
            }
        }

        let (sym_dict, sym_enc, uses_external_seed) =
            select_sym_dict(&residuals, &[], config, seed);
        let mut radix = if config.ablations.enable_radix {
            RadixModel::discover(&residuals)
        } else {
            RadixModel::disabled()
        };
        let (uniform_mode, row_modes, row_payload_offsets, mut payload) =
            encode_residual_rows(&residuals, &sym_enc, &mut radix, config.encode_effort);
        let uses_sym = uses_sym_mode(uniform_mode, &row_modes);
        let sym_dict = if uses_sym { sym_dict } else { SymDict::empty() };
        payload.resize(payload.len() + 32, 0);
        let anchor_wire_payload = anchor_data.clone();
        anchor_data.resize(anchor_data.len() + 64, 0);

        let mut blk = Self {
            config: *config,
            anchor_mode: AnchorMode::MinedPrefix,
            num_rows,
            total_raw_bytes,
            whole_ids: None,
            anchor_data,
            anchor_offsets,
            anchor_hashes: Vec::new(),
            anchor_wire_payload,
            anchor_wire_compressed: false,
            row_anchor_id,
            row_prefix_len,
            row_lens,
            row_out_offsets,
            uniform_mode,
            row_modes,
            row_payload_offsets,
            payload,
            sym_dict,
            uses_external_seed: uses_external_seed && uses_sym,
            radix,
            wire_bytes: 0,
        };
        blk.wire_bytes = blk.compute_wire_bytes();
        blk
    }

    fn encode_direct(
        rows: &[&[u8]],
        row_lens: Vec<u32>,
        row_out_offsets: Vec<u32>,
        total_raw_bytes: usize,
        config: &CodecConfig,
        seed: Option<&SeedDictionary>,
    ) -> Self {
        let mut radix = if config.ablations.enable_radix {
            RadixModel::discover(rows)
        } else {
            RadixModel::disabled()
        };

        // Fast check: if >= 40% of rows are Nibble16/SkeletonNibble16 AND >= 85% are pure Radix
        // (e.g., UUIDs/hashes), skip SymDict training completely.
        let (sym_dict, sym_enc, uses_external_seed) =
            if config.ablations.enable_radix && is_pure_radix_dominant(rows, &radix) {
                (SymDict::empty(), SymEncoder::empty(), false)
            } else {
                select_sym_dict(rows, &[], config, seed)
            };

        let (uniform_mode, row_modes, row_payload_offsets, mut payload) =
            encode_residual_rows(rows, &sym_enc, &mut radix, config.encode_effort);

        let uses_sym = uses_sym_mode(uniform_mode, &row_modes);
        let final_dict = if uses_sym { sym_dict } else { SymDict::empty() };
        payload.resize(payload.len() + 32, 0);

        let mut blk = Self {
            config: *config,
            anchor_mode: AnchorMode::Direct,
            num_rows: rows.len(),
            total_raw_bytes,
            whole_ids: None,
            anchor_data: vec![0u8; 64],
            anchor_offsets: vec![0],
            anchor_hashes: Vec::new(),
            anchor_wire_payload: Vec::new(),
            anchor_wire_compressed: false,
            row_anchor_id: Vec::new(),
            row_prefix_len: Vec::new(),
            row_lens,
            row_out_offsets,
            uniform_mode,
            row_modes,
            row_payload_offsets,
            payload,
            sym_dict: final_dict,
            uses_external_seed: uses_external_seed && uses_sym,
            radix,
            wire_bytes: 0,
        };
        blk.wire_bytes = blk.compute_wire_bytes();
        blk
    }
}

#[inline]
fn uses_sym_mode(uniform_mode: Option<ResidualMode>, row_modes: &[u8]) -> bool {
    match uniform_mode {
        Some(ResidualMode::Sym) => true,
        Some(_) => false,
        None => row_modes.contains(&(ResidualMode::Sym as u8)),
    }
}

fn is_pure_radix_dominant(rows: &[&[u8]], radix: &RadixModel) -> bool {
    if !(radix.has_alpha16 || radix.skeleton.active) {
        return false;
    }
    let step = coprime_stride((rows.len() / 256).max(1));
    let mut nib_or_skel_covered = 0usize;
    let mut radix_covered = 0usize;
    let mut sampled = 0usize;
    for idx in (0..rows.len()).step_by(step) {
        let r = rows[idx];
        sampled += 1;
        let is_nib = (radix.skeleton.active && radix.skeleton.matches(r, &radix.inv16))
            || (radix.has_alpha16
                && r.len() >= 6
                && r.iter().all(|&b| radix.inv16[usize::from(b)] != 255));
        let is_r64 = radix.has_alpha64
            && r.len() >= 12
            && r.iter().all(|&b| radix.inv64[usize::from(b)] != 255);
        if is_nib {
            nib_or_skel_covered += 1;
            radix_covered += 1;
        } else if r.is_empty() || is_r64 {
            radix_covered += 1;
        }
    }
    sampled > 0 && nib_or_skel_covered * 100 >= sampled * 40 && radix_covered * 100 >= sampled * 85
}

fn select_sym_dict(
    residuals: &[&[u8]],
    extra: &[&[u8]],
    config: &CodecConfig,
    seed: Option<&SeedDictionary>,
) -> (SymDict, SymEncoder, bool) {
    if let Some(s) = seed {
        // Verify seed covers all bytes in this page to guarantee zero escapes.
        let all_ok = residuals.iter().all(|r| s.encoder.covers_all_bytes(r))
            && extra.iter().all(|r| s.encoder.covers_all_bytes(r));
        if all_ok {
            return (s.dict.clone(), s.encoder.clone(), true);
        }
    }
    if extra.is_empty() {
        let (d, e) = SymDict::train(residuals, config);
        (d, e, false)
    } else {
        let mut combined = Vec::with_capacity(residuals.len() + extra.len());
        combined.extend_from_slice(residuals);
        combined.extend_from_slice(extra);
        let (d, e) = SymDict::train(&combined, config);
        (d, e, false)
    }
}

fn encode_residual_rows(
    residuals: &[&[u8]],
    sym_enc: &SymEncoder,
    radix: &mut RadixModel,
    effort: u8,
) -> (Option<ResidualMode>, Vec<u8>, Vec<u32>, Vec<u8>) {
    let n = residuals.len();
    let has_sym = !sym_enc.is_empty();
    let total_res_bytes: usize = residuals.iter().map(|r| r.len()).sum();
    let mut row_payload_offsets = Vec::with_capacity(n + 1);
    let mut payload = Vec::with_capacity(total_res_bytes / 2 + 64);

    // ROI-gated Radix check: when `has_sym` is active, verify on 64 strided rows that Radix
    // beats Sym on >= 10% of sampled bytes and saves more than the 0.5B/row `row_modes` + header
    // overhead; otherwise keep the block uniform `Some(Sym)`.
    if has_sym && radix.is_any_active() && n >= 16 {
        let step = coprime_stride((n / 64).max(1));
        let mut radix_win_b = 0usize;
        let mut radix_saved_b = 0usize;
        let mut sampled_b = 0usize;
        let mut sampled_n = 0usize;
        let mut probe_tmp = Vec::with_capacity(256);
        for idx in (0..n).step_by(step) {
            let res = residuals[idx];
            sampled_n += 1;
            sampled_b += res.len();
            if res.is_empty() {
                continue;
            }
            let len_rad = if radix.skeleton.active && radix.skeleton.matches(res, &radix.inv16) {
                usize::from(radix.skeleton.var_len).div_ceil(2)
            } else if radix.has_alpha16
                && res.len() >= 6
                && res.iter().all(|&b| radix.inv16[usize::from(b)] != 255)
            {
                res.len().div_ceil(2)
            } else if radix.has_alpha64
                && res.len() >= 12
                && res.iter().all(|&b| radix.inv64[usize::from(b)] != 255)
            {
                (res.len() * 6).div_ceil(8)
            } else {
                usize::MAX
            };
            if len_rad != usize::MAX {
                sym_enc.encode(res, 0, &mut probe_tmp);
                if len_rad < probe_tmp.len() {
                    radix_win_b += res.len();
                    radix_saved_b += probe_tmp.len() - len_rad;
                }
            }
        }
        let est_saved = (radix_saved_b * n) / sampled_n.max(1);
        if radix_win_b * 100 < sampled_b.max(1) * 10 || est_saved <= (n / 2) + 64 {
            radix.has_alpha16 = false;
            radix.has_alpha64 = false;
            radix.skeleton.active = false;
        }
    }

    // Fast uniform Sym path: direct-to-payload encoding, zero `sym_tmp`, zero `row_modes`.
    if !radix.is_any_active() && has_sym {
        sym_enc.encode_rows_uniform(residuals, effort, &mut row_payload_offsets, &mut payload);
        if payload.len() >= total_res_bytes && total_res_bytes > 0 {
            payload.clear();
            row_payload_offsets.clear();
            for &res in residuals {
                row_payload_offsets.push(payload.len() as u32);
                payload.extend_from_slice(res);
            }
            row_payload_offsets.push(payload.len() as u32);
            return (
                Some(ResidualMode::Raw),
                Vec::new(),
                row_payload_offsets,
                payload,
            );
        }
        return (
            Some(ResidualMode::Sym),
            Vec::new(),
            row_payload_offsets,
            payload,
        );
    }

    let mut row_modes = Vec::with_capacity(n);
    let mut sym_tmp = Vec::with_capacity(512);
    for &res in residuals {
        row_payload_offsets.push(payload.len() as u32);
        if res.is_empty() {
            row_modes.push(if has_sym && total_res_bytes > 0 {
                ResidualMode::Sym as u8
            } else {
                ResidualMode::Empty as u8
            });
            continue;
        }

        let len_skel = if radix.skeleton.active && radix.skeleton.matches(res, &radix.inv16) {
            usize::from(radix.skeleton.var_len).div_ceil(2)
        } else {
            usize::MAX
        };

        let len_nib16 = if len_skel == usize::MAX
            && radix.has_alpha16
            && res.len() >= 6
            && res.iter().all(|&b| radix.inv16[usize::from(b)] != 255)
        {
            res.len().div_ceil(2)
        } else {
            usize::MAX
        };

        let len_r64 = if len_skel == usize::MAX
            && len_nib16 == usize::MAX
            && radix.has_alpha64
            && res.len() >= 12
            && res.iter().all(|&b| radix.inv64[usize::from(b)] != 255)
        {
            (res.len() * 6).div_ceil(8)
        } else {
            usize::MAX
        };

        let len_sym = if has_sym && len_skel == usize::MAX && len_nib16 == usize::MAX {
            sym_enc.encode(res, effort, &mut sym_tmp);
            sym_tmp.len()
        } else {
            usize::MAX
        };

        let best = len_skel
            .min(len_nib16)
            .min(len_r64)
            .min(len_sym)
            .min(res.len());
        if best == len_skel {
            row_modes.push(ResidualMode::SkeletonNibble16 as u8);
            radix.skeleton.encode(res, &radix.inv16, &mut payload);
        } else if best == len_nib16 {
            row_modes.push(ResidualMode::Nibble16 as u8);
            pack_nibble16(res, &radix.inv16, &mut payload);
        } else if best == len_sym && len_sym <= res.len() {
            row_modes.push(ResidualMode::Sym as u8);
            payload.extend_from_slice(&sym_tmp);
        } else if best == len_r64 && len_r64 < res.len() {
            row_modes.push(ResidualMode::Radix64 as u8);
            pack_radix64(res, &radix.inv64, &mut payload);
        } else {
            row_modes.push(ResidualMode::Raw as u8);
            payload.extend_from_slice(res);
        }
    }
    row_payload_offsets.push(payload.len() as u32);

    let uniform = if let Some(&first) = row_modes.first() {
        if row_modes.iter().all(|&m| m == first) {
            ResidualMode::try_from(first).ok()
        } else {
            None
        }
    } else {
        Some(ResidualMode::Empty)
    };

    // Prune unused radix metadata so the wire header stays minimal.
    let mut used_nib = false;
    let mut used_skel = false;
    let mut used_r64 = false;
    for &m in &row_modes {
        if m == ResidualMode::Nibble16 as u8 {
            used_nib = true;
        } else if m == ResidualMode::SkeletonNibble16 as u8 {
            used_skel = true;
        } else if m == ResidualMode::Radix64 as u8 {
            used_r64 = true;
        }
    }
    if !used_nib && !used_skel {
        radix.has_alpha16 = false;
    }
    if !used_skel {
        radix.skeleton.active = false;
    }
    if !used_r64 {
        radix.has_alpha64 = false;
    }
    if uniform.is_some() {
        row_modes.clear();
    }
    (uniform, row_modes, row_payload_offsets, payload)
}

fn mine_frequent_prefixes(rows: &[&[u8]], max_prefixes: usize) -> Vec<Vec<u8>> {
    let n = rows.len();
    if n < 32 {
        return Vec::new();
    }
    let step = coprime_stride((n / 1024).max(1));
    let mut counts: HashMap<&[u8], usize> = HashMap::with_capacity(4096);
    let mut sample_total_bytes = 0usize;
    for idx in (0..n).step_by(step) {
        let r = rows[idx];
        sample_total_bytes += r.len();
        for &plen in &[24usize, 32, 44, 56] {
            if r.len() >= plen {
                *counts.entry(&r[..plen]).or_insert(0) += 1;
            }
        }
    }
    let mut cands: Vec<(usize, &[u8])> = counts
        .into_iter()
        .filter_map(|(p, c)| {
            if c >= 4 && c * (p.len() - 1) > p.len() * 3 {
                Some((c * (p.len() - 1), p))
            } else {
                None
            }
        })
        .collect();
    cands.sort_unstable_by_key(|a| Reverse(a.0));

    let mut chosen: Vec<Vec<u8>> = Vec::new();
    let mut covered_bytes = 0usize;
    for (score, p) in cands {
        if chosen.len() >= max_prefixes {
            break;
        }
        if chosen
            .iter()
            .any(|c| c.starts_with(p) || p.starts_with(c.as_slice()))
        {
            continue;
        }
        chosen.push(p.to_vec());
        covered_bytes += score;
    }
    // Only activate MinedPrefix when >= 24B prefixes eliminate >= 20% of total bytes.
    if covered_bytes * 100 >= sample_total_bytes * 20 {
        chosen
    } else {
        Vec::new()
    }
}
