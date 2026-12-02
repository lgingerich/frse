//! Block encoding pipeline: per-mode 1-hop anchor encoders (`WholeDict`, `Stride8Prefix`,
//! `PrefixDict`, `Direct`) and MDL-gated uniform residual coding (`SkeletonNibble16`, `Nibble16`,
//! `Radix64`, `Sym`, `Raw`, `Empty`).
//!
//! Submodules:
//! - [`select`]: Contiguous 32-row chunk sampling, Chao2 cardinality extrapolation, prefix mining,
//!   and holdout sample-based MDL anchor selection.

mod select;

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use select::{AnchorChoice, TrainedSym, collect_anchor_sample, select_anchor_mode};

use super::{AnchorTable, BlockData, FrseBlock, PrefixFrame, PrefixIndex, ResidualData};
use crate::codecs::mini_block::{GroupKind, MiniBlockIds};
use crate::codecs::radix::{
    Radix4Candidate, Radix64Candidate, RadixEncoded, RadixSample, discover_radix64_sample,
    encode_with_pfor_exceptions, refine_radix64_alpha,
};
use crate::codecs::sym::{SeedDictionary, SymDict, SymEncoder, SymScratchSlot};
use crate::config::CodecConfig;
use crate::util::bytes::lcp_len;
use crate::util::wire::compact_u32_lens_wire_bytes;

/// Selected symbol dictionary & encoder (either a borrowed external [`SeedDictionary`] or a
/// freshly trained per-block dictionary).
pub(super) enum SymChoice<'s> {
    Seed(&'s SeedDictionary),
    Trained(Arc<SymDict>, Box<SymEncoder>),
}

impl<'s> SymChoice<'s> {
    #[inline]
    pub(super) fn dict(&self) -> &SymDict {
        match self {
            Self::Seed(s) => &s.dict,
            Self::Trained(d, _) => d,
        }
    }

    #[inline]
    pub(super) fn dict_arc(&self) -> Arc<SymDict> {
        match self {
            Self::Seed(s) => Arc::clone(&s.dict),
            Self::Trained(d, _) => Arc::clone(d),
        }
    }

    #[inline]
    pub(super) fn encoder(&self) -> &SymEncoder {
        match self {
            Self::Seed(s) => s.encoder(),
            Self::Trained(_, e) => e,
        }
    }

    #[inline]
    pub(super) fn seed_fingerprint(&self) -> Option<u64> {
        match self {
            Self::Seed(s) => Some(s.fingerprint()),
            Self::Trained(_, _) => None,
        }
    }

    #[inline]
    pub(super) fn wire_overhead(&self) -> usize {
        match self {
            Self::Seed(_) => 8,
            Self::Trained(d, _) => d.wire_bytes(),
        }
    }

    #[inline]
    pub(super) fn into_trained(self) -> Option<TrainedSym> {
        match self {
            Self::Seed(_) => None,
            Self::Trained(d, e) => Some((d, e)),
        }
    }
}

impl FrseBlock {
    pub(super) fn encode_internal(
        rows: &[&[u8]],
        config: &CodecConfig,
        seed: Option<&SeedDictionary>,
        mut scratch: Option<&mut SymScratchSlot>,
    ) -> Self {
        let num_rows = rows.len();
        assert!(
            u32::try_from(num_rows).is_ok(),
            "block row count exceeds u32::MAX"
        );
        if num_rows == 0 {
            return Self::empty_block();
        }

        let sample = collect_anchor_sample(rows);
        match select_anchor_mode(&sample, num_rows, config, seed, scratch.as_deref_mut()) {
            AnchorChoice::WholeDict => Self::encode_whole_dict(rows, config, seed, scratch),
            AnchorChoice::Stride8Prefix(trained_sym) => {
                let (row_out_offsets, total_raw_bytes) = collect_row_offsets(rows);
                Self::encode_stride8_prefix(
                    rows,
                    row_out_offsets,
                    total_raw_bytes,
                    config,
                    seed,
                    trained_sym,
                    scratch,
                )
            }
            AnchorChoice::PrefixDict {
                prefixes,
                trained_sym,
            } => {
                let (row_out_offsets, total_raw_bytes) = collect_row_offsets(rows);
                Self::encode_prefix_dict(
                    rows,
                    &prefixes,
                    row_out_offsets,
                    total_raw_bytes,
                    config,
                    seed,
                    trained_sym,
                    scratch,
                )
            }
            AnchorChoice::Direct(trained_sym) => {
                let (row_out_offsets, total_raw_bytes) = collect_row_offsets(rows);
                Self::encode_direct(
                    rows,
                    &sample.radix,
                    row_out_offsets,
                    total_raw_bytes,
                    config,
                    seed,
                    trained_sym,
                    scratch,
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
                row_out_offsets: vec![0],
                residuals: ResidualData::Empty,
            },
            wire_bytes: 0,
        };
        blk.wire_bytes = blk.compute_wire_bytes();
        blk
    }

    fn encode_whole_dict(
        rows: &[&[u8]],
        config: &CodecConfig,
        seed: Option<&SeedDictionary>,
        scratch: Option<&mut SymScratchSlot>,
    ) -> Self {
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
        // storing per-row `row_out_offsets`.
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

        let anchor_slices: Vec<&[u8]> = (0..distinct)
            .map(|i| &anchor_data[anchor_offsets[i] as usize..anchor_offsets[i + 1] as usize])
            .collect();

        // Compress the anchor table on the wire as one contiguous slice (reusing external seed
        // when provided and worthwhile, otherwise training a per-block dictionary).
        let (wire_compressed, final_dict, final_seed_fp) =
            compress_anchors_standalone(&anchor_data, &anchor_slices, config, seed, scratch);

        anchor_data.resize(anchor_data.len() + 64, 0);

        let anchors = AnchorTable {
            data: anchor_data,
            offsets: anchor_offsets,
            hashes: OnceLock::new(),
            wire_compressed,
            max_len: max_anc_len,
        };

        let mut blk = Self {
            num_rows,
            total_raw_bytes: total_raw as usize,
            sym_dict: final_dict,
            external_seed_fingerprint: final_seed_fp,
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

    #[allow(clippy::too_many_arguments)]
    fn encode_stride8_prefix(
        rows: &[&[u8]],
        row_out_offsets: Vec<u32>,
        total_raw_bytes: usize,
        config: &CodecConfig,
        seed: Option<&SeedDictionary>,
        trained_sym: Option<TrainedSym>,
        scratch: Option<&mut SymScratchSlot>,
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
            row_out_offsets,
            total_raw_bytes,
            config,
            seed,
            trained_sym,
            scratch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_prefix_dict(
        rows: &[&[u8]],
        sorted_prefixes: &[&[u8]],
        row_out_offsets: Vec<u32>,
        total_raw_bytes: usize,
        config: &CodecConfig,
        seed: Option<&SeedDictionary>,
        trained_sym: Option<TrainedSym>,
        scratch: Option<&mut SymScratchSlot>,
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

        // O(1) first-byte bucket table indexing `sorted_prefixes` (`len <= 255`, all non-empty).
        let mut buckets = [(0u8, 0u8); 256];
        let mut idx = 0usize;
        while idx < sorted_prefixes.len() {
            let b0 = sorted_prefixes[idx][0];
            let start = idx as u8;
            while idx < sorted_prefixes.len() && sorted_prefixes[idx][0] == b0 {
                idx += 1;
            }
            buckets[usize::from(b0)] = (start, idx as u8);
        }

        let mut row_anchors = Vec::with_capacity(num_rows);
        let mut residuals: Vec<&[u8]> = Vec::with_capacity(num_rows);
        for &r in rows {
            let mut matched: Option<(usize, &[u8])> = None;
            if let Some(&b0) = r.first() {
                let (s, e) = buckets[usize::from(b0)];
                let (s, e) = (usize::from(s), usize::from(e));
                if s < e {
                    if e - s == 1 {
                        let p = sorted_prefixes[s];
                        if r.starts_with(p) {
                            matched = Some((s, p));
                        }
                    } else {
                        let sub = &sorted_prefixes[s..e];
                        let pos = sub.partition_point(|&p| p <= r);
                        if pos > 0 && r.starts_with(sub[pos - 1]) {
                            matched = Some((s + pos - 1, sub[pos - 1]));
                        }
                    }
                }
            }
            if let Some((p_idx, p)) = matched {
                row_anchors.push((p_idx + 1) as u8);
                residuals.push(&r[p.len()..]);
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
            row_out_offsets,
            total_raw_bytes,
            config,
            seed,
            trained_sym,
            scratch,
        )
    }

    /// Shared uniform residual coding + MDL-gated anchor-compression pipeline for both
    /// `Stride8Prefix` and `PrefixDict`.
    ///
    /// Evaluates `Empty`, `Radix4`, and high-entropy `Radix64` residuals *before* training a
    /// `SymDict`, and gates anchor compression on exact total wire savings
    /// (`dict_cost + comp_anchors.len() < anchor_data.len()`) after residual selection.
    #[allow(clippy::too_many_arguments)]
    fn finish_prefix_frame(
        mut anchor_data: Vec<u8>,
        anchor_offsets: Vec<u32>,
        max_anc_len: usize,
        index: PrefixIndex,
        residuals: &[&[u8]],
        row_out_offsets: Vec<u32>,
        total_raw_bytes: usize,
        config: &CodecConfig,
        seed: Option<&SeedDictionary>,
        trained_sym: Option<TrainedSym>,
        mut scratch: Option<&mut SymScratchSlot>,
    ) -> Self {
        let num_rows = row_out_offsets.len() - 1;
        let n_anchors = anchor_offsets.len() - 1;
        let anchor_slices: Vec<&[u8]> = (0..n_anchors)
            .map(|i| &anchor_data[anchor_offsets[i] as usize..anchor_offsets[i + 1] as usize])
            .collect();

        let total_res_bytes: usize = residuals.iter().map(|r| r.len()).sum();
        let res_sample = if total_res_bytes > 0 {
            Some(RadixSample::from_rows(residuals))
        } else {
            None
        };

        let mut fast_residual: Option<ResidualData> = None;
        let mut deferred_r64: Option<Radix64Candidate> = None;
        if total_res_bytes == 0 {
            fast_residual = Some(ResidualData::Empty);
        } else if let Some(ref sample) = res_sample {
            if let Some(r4) = try_encode_radix4(residuals, sample, total_res_bytes) {
                fast_residual = Some(r4);
            } else if let Some(cand) = discover_radix64_sample(sample) {
                if cand.high_entropy {
                    if let Some(r64) = try_encode_radix64(residuals, total_res_bytes, cand) {
                        fast_residual = Some(r64);
                    }
                } else {
                    deferred_r64 = Some(cand);
                }
            }
        }

        let (residual_data, wire_compressed, final_dict, final_seed_fp) = if let Some(res_data) =
            fast_residual
        {
            // Non-Sym residual already won: only compress anchors when they amortize their
            // own dictionary (or external seed fingerprint) cost.
            let (wire_comp, dict, seed_fp) =
                compress_anchors_standalone(&anchor_data, &anchor_slices, config, seed, scratch);
            (res_data, wire_comp, dict, seed_fp)
        } else {
            let choice = match trained_sym {
                Some((d, e)) => SymChoice::Trained(d, e),
                None => select_sym_dict(
                    residuals,
                    &anchor_slices,
                    config,
                    seed,
                    scratch.as_deref_mut(),
                ),
            };

            let residual_data = encode_sym_or_radix64_or_raw(
                residuals,
                total_res_bytes,
                Some(&choice),
                deferred_r64,
                choice.wire_overhead(),
                false,
                scratch,
            );

            // Gate anchor compression on exact marginal wire cost: 0 if residuals already pay
            // for the dictionary/seed, otherwise the full dictionary/seed overhead.
            let res_uses_sym = matches!(residual_data, ResidualData::Sym { .. });
            let anchor_dict_cost = if res_uses_sym {
                0
            } else {
                choice.wire_overhead()
            };
            let wire_compressed = if choice.dict().n_syms > 0
                && !anchor_data.is_empty()
                && choice.encoder().covers_all_bytes(&anchor_data)
            {
                let mut comp = Vec::with_capacity(anchor_data.len());
                choice.encoder().encode(&anchor_data, &mut comp);
                (anchor_dict_cost + comp.len() < anchor_data.len()).then_some(comp)
            } else {
                None
            };

            let uses_sym = wire_compressed.is_some() || res_uses_sym;
            let final_dict = uses_sym.then(|| choice.dict_arc());
            let final_seed_fp = if uses_sym {
                choice.seed_fingerprint()
            } else {
                None
            };
            (residual_data, wire_compressed, final_dict, final_seed_fp)
        };

        anchor_data.resize(anchor_data.len() + 64, 0);

        let prefix = PrefixFrame {
            anchors: AnchorTable {
                data: anchor_data,
                offsets: anchor_offsets,
                hashes: OnceLock::new(),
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
                row_out_offsets,
                residuals: residual_data,
            },
            wire_bytes: 0,
        };
        blk.wire_bytes = blk.compute_wire_bytes();
        blk
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_direct(
        rows: &[&[u8]],
        sample: &RadixSample<'_>,
        row_out_offsets: Vec<u32>,
        total_raw_bytes: usize,
        config: &CodecConfig,
        seed: Option<&SeedDictionary>,
        trained_sym: Option<TrainedSym>,
        mut scratch: Option<&mut SymScratchSlot>,
    ) -> Self {
        if total_raw_bytes == 0 {
            return Self::finish_direct(
                rows.len(),
                0,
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

        let choice = match trained_sym {
            Some((d, e)) => SymChoice::Trained(d, e),
            None => select_sym_dict(rows, &[], config, seed, scratch.as_deref_mut()),
        };
        let residual_data = encode_sym_or_radix64_or_raw(
            rows,
            total_raw_bytes,
            Some(&choice),
            deferred_r64,
            choice.wire_overhead(),
            true,
            scratch,
        );
        let uses_sym = matches!(residual_data, ResidualData::Sym { .. });

        Self::finish_direct(
            rows.len(),
            total_raw_bytes,
            row_out_offsets,
            residual_data,
            uses_sym.then(|| choice.dict_arc()),
            if uses_sym {
                choice.seed_fingerprint()
            } else {
                None
            },
        )
    }

    fn finish_direct(
        num_rows: usize,
        total_raw_bytes: usize,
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
                row_out_offsets,
                residuals,
            },
            wire_bytes: 0,
        };
        blk.wire_bytes = blk.compute_wire_bytes();
        blk
    }
}

/// Compress standalone `anchor_data` (used by `WholeDict` and by `PrefixFrame` blocks whose
/// residuals did not use `Sym`), reusing `seed` if it covers `anchor_data` or training a
/// per-block dictionary only when `anchor_data` is large enough to amortize it.
fn compress_anchors_standalone(
    anchor_data: &[u8],
    anchor_slices: &[&[u8]],
    config: &CodecConfig,
    seed: Option<&SeedDictionary>,
    scratch: Option<&mut SymScratchSlot>,
) -> (Option<Vec<u8>>, Option<Arc<SymDict>>, Option<u64>) {
    if anchor_data.is_empty() {
        return (None, None, None);
    }
    if let Some(s) = seed {
        let enc = s.encoder();
        if s.dict.n_syms > 0 && enc.covers_all_bytes(anchor_data) {
            let mut comp = Vec::with_capacity(anchor_data.len());
            enc.encode(anchor_data, &mut comp);
            return if 8 + comp.len() < anchor_data.len() {
                (Some(comp), Some(Arc::clone(&s.dict)), Some(s.fingerprint()))
            } else {
                (None, None, None)
            };
        }
    }
    // Avoid paying dictionary training CPU on tiny anchor tables that cannot amortize an inline
    // `SymDict` on the wire.
    if anchor_data.len() < 128 {
        return (None, None, None);
    }
    let (dict, enc) = SymDict::train_scaled(anchor_slices, 0, config, scratch);
    if dict.n_syms > 0 {
        let mut comp = Vec::with_capacity(anchor_data.len());
        enc.encode(anchor_data, &mut comp);
        if dict.wire_bytes() + comp.len() < anchor_data.len() {
            return (Some(comp), Some(dict), None);
        }
    }
    (None, None, None)
}

fn collect_row_offsets(rows: &[&[u8]]) -> (Vec<u32>, usize) {
    let mut row_out_offsets = Vec::with_capacity(rows.len() + 1);
    row_out_offsets.push(0u32);
    let mut acc = 0u32;
    for &r in rows {
        let Ok(l) = u32::try_from(r.len()) else {
            panic!("row byte length exceeds u32::MAX");
        };
        let Some(next_acc) = acc.checked_add(l) else {
            panic!("block uncompressed size exceeds u32::MAX");
        };
        acc = next_acc;
        row_out_offsets.push(acc);
    }
    (row_out_offsets, acc as usize)
}

fn select_sym_dict<'s>(
    residuals: &[&[u8]],
    extra: &[&[u8]],
    config: &CodecConfig,
    seed: Option<&'s SeedDictionary>,
    scratch: Option<&mut SymScratchSlot>,
) -> SymChoice<'s> {
    select_sym_dict_scaled(residuals, extra, 0, config, seed, scratch)
}

pub(super) fn select_sym_dict_scaled<'s>(
    residuals: &[&[u8]],
    extra: &[&[u8]],
    target_raw_bytes: usize,
    config: &CodecConfig,
    seed: Option<&'s SeedDictionary>,
    scratch: Option<&mut SymScratchSlot>,
) -> SymChoice<'s> {
    if let Some(s) = seed {
        let enc = s.encoder();
        let all_ok = residuals.iter().all(|r| enc.covers_all_bytes(r))
            && extra.iter().all(|r| enc.covers_all_bytes(r));
        if all_ok {
            return SymChoice::Seed(s);
        }
    }
    let (d, e) = if extra.is_empty() {
        SymDict::train_scaled(residuals, target_raw_bytes, config, scratch)
    } else {
        let mut combined = Vec::with_capacity(residuals.len() + extra.len());
        combined.extend_from_slice(residuals);
        combined.extend_from_slice(extra);
        SymDict::train_scaled(&combined, target_raw_bytes, config, scratch)
    };
    SymChoice::Trained(d, Box::new(e))
}

/// Try uniform `SkeletonNibble16` or `Nibble16` encoding with optional PFOR sparse exceptions.
/// Returns `Some(ResidualData)` only when exceptions stay within budget (`<= 6.25%` rows and
/// `<= 10%` raw bytes) and total wire bytes strictly beat `Raw`.
pub(super) fn try_encode_radix4(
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
            let offsets_opt = exceptions.is_some().then_some(offsets);
            Some(ResidualData::SkeletonNibble16 {
                alpha,
                skeleton,
                offsets: offsets_opt,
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
pub(super) fn try_encode_radix64(
    rows: &[&[u8]],
    ceiling_bytes: usize,
    cand: Radix64Candidate,
) -> Option<ResidualData> {
    // Fast lower-bound wire check before touching any bytes of `rows`.
    let est_payload: u64 = rows
        .iter()
        .map(|r| ((r.len() as u64) * 6).div_ceil(8))
        .sum();
    if est_payload.saturating_add(64) >= ceiling_bytes as u64 {
        return None;
    }
    let est_payload = est_payload as usize;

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
    sym: Option<&SymChoice<'_>>,
    r64_cand: Option<Radix64Candidate>,
    dict_wire_overhead: usize,
    is_direct: bool,
    scratch: Option<&mut SymScratchSlot>,
) -> ResidualData {
    let mut best_sym: Option<(usize, ResidualData)> = None;
    if let Some(choice) = sym
        && !choice.encoder().is_empty()
    {
        let mut offsets = Vec::with_capacity(residuals.len() + 1);
        let mut payload = Vec::with_capacity(total_res_bytes / 2 + 64);
        choice
            .encoder()
            .encode_rows_uniform(residuals, &mut offsets, &mut payload, scratch);
        let offsets_wire = compact_u32_lens_wire_bytes(&offsets);
        let sym_wire = payload.len() + offsets_wire + dict_wire_overhead;
        if sym_wire < total_res_bytes {
            payload.resize(payload.len() + 32, 0);
            best_sym = Some((
                sym_wire,
                ResidualData::Sym {
                    dict: choice.dict_arc(),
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

    let mut payload = Vec::with_capacity(total_res_bytes + 32);
    let offsets = if is_direct {
        for &res in residuals {
            payload.extend_from_slice(res);
        }
        None
    } else {
        let mut offs = Vec::with_capacity(residuals.len() + 1);
        for &res in residuals {
            offs.push(payload.len() as u32);
            payload.extend_from_slice(res);
        }
        offs.push(payload.len() as u32);
        Some(offs)
    };
    payload.resize(payload.len() + 32, 0);
    ResidualData::Raw { offsets, payload }
}
