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
    Alpha64, Radix4Candidate, Radix64Candidate, RadixEncoded, RadixSample, discover_radix64_sample,
    encode_with_pfor_exceptions, radix64_beats_ceiling, refine_radix64_alpha,
};
use crate::codecs::sym::{SeedDictionary, SymDict, SymEncoder, SymScratchSlot};
use crate::config::{
    CodecConfig, WHOLE_DICT_FALLBACK_MIN_ROWS, WHOLE_DICT_MAX_ANCHOR_BYTES,
    WHOLE_DICT_MAX_DISTINCT_PCT,
};
use crate::util::bytes::lcp_len;
use crate::util::input::RowSource;
use crate::util::shrink_if_oversized;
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
    pub(super) fn seed_fingerprint(&self) -> Option<u128> {
        match self {
            Self::Seed(s) => Some(s.fingerprint()),
            Self::Trained(_, _) => None,
        }
    }

    #[inline]
    pub(super) fn wire_overhead(&self) -> usize {
        match self {
            Self::Seed(_) => 16,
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

/// Zero-allocation `RowSource` view of `Stride8Prefix` residuals (`&rows.row(i)[prefix_lens[i]..]`).
struct Stride8Residuals<'b, R> {
    rows: &'b R,
    prefix_lens: &'b [u16],
}

impl<'a, 'b, R: RowSource<'a>> RowSource<'b> for Stride8Residuals<'b, R>
where
    'a: 'b,
{
    #[inline(always)]
    fn len(&self) -> usize {
        self.rows.len()
    }
    #[inline(always)]
    fn is_valid(&self, idx: usize) -> bool {
        self.rows.is_valid(idx)
    }
    #[inline(always)]
    fn has_nulls(&self) -> bool {
        self.rows.has_nulls()
    }
    #[inline(always)]
    fn null_count(&self) -> usize {
        self.rows.null_count()
    }
    #[inline(always)]
    fn row(&self, idx: usize) -> &'b [u8] {
        if !self.rows.is_valid(idx) {
            return &[];
        }
        let r = self.rows.row(idx);
        &r[usize::from(self.prefix_lens[idx])..]
    }
}

/// Zero-allocation `RowSource` view of `PrefixDict` residuals.
struct PrefixDictResiduals<'b, R> {
    rows: &'b R,
    row_anchors: &'b [u8],
    anchor_offsets: &'b [u32],
}

impl<'a, 'b, R: RowSource<'a>> RowSource<'b> for PrefixDictResiduals<'b, R>
where
    'a: 'b,
{
    #[inline(always)]
    fn len(&self) -> usize {
        self.rows.len()
    }
    #[inline(always)]
    fn is_valid(&self, idx: usize) -> bool {
        self.rows.is_valid(idx)
    }
    #[inline(always)]
    fn has_nulls(&self) -> bool {
        self.rows.has_nulls()
    }
    #[inline(always)]
    fn null_count(&self) -> usize {
        self.rows.null_count()
    }
    #[inline(always)]
    fn row(&self, idx: usize) -> &'b [u8] {
        if !self.rows.is_valid(idx) {
            return &[];
        }
        let id = usize::from(self.row_anchors[idx]);
        let plen = (self.anchor_offsets[id + 1] - self.anchor_offsets[id]) as usize;
        &self.rows.row(idx)[plen..]
    }
}

/// Ownership helper to extract canonical validity bytes out of a validated `RowSource`.
pub(super) trait OwnedRowSource<'a>: RowSource<'a> + Sized {
    fn into_validity(self) -> (Option<Vec<u8>>, usize);
}

impl<'a> OwnedRowSource<'a> for crate::util::input::SliceRows<'a> {
    #[inline]
    fn into_validity(self) -> (Option<Vec<u8>>, usize) {
        self.take_validity()
    }
}

impl<'a, O: crate::util::input::ColumnOffset> OwnedRowSource<'a>
    for crate::util::input::FlatRows<'a, O>
{
    #[inline]
    fn into_validity(self) -> (Option<Vec<u8>>, usize) {
        self.take_validity()
    }
}

type PrefixFramePayload = (
    ResidualData,
    Option<Vec<u8>>,
    Option<Arc<SymDict>>,
    Option<u128>,
);

struct WholeDictDedup {
    anchor_data: Vec<u8>,
    anchor_offsets: Vec<u32>,
    ids: Vec<u32>,
    total_raw: u32,
    max_anc_len: usize,
}

impl FrseBlock {
    pub(super) fn encode_source<'a, R: OwnedRowSource<'a>>(
        rows: R,
        config: &CodecConfig,
        seed: Option<&SeedDictionary>,
        mut scratch: Option<&mut SymScratchSlot>,
    ) -> Self {
        let num_rows = rows.len();
        if num_rows == 0 {
            return Self::empty_block(config.checksum);
        }

        // All-NULL block: store compactly as `WholeDict` (1 constant `""` anchor -> 4B per 64 rows)
        // for `>= 16` rows, or `Direct + Empty` for tiny blocks.
        if rows.null_count() == num_rows {
            let rows = if num_rows >= 16 {
                match Self::encode_whole_dict(rows, config, seed, scratch) {
                    Ok(blk) => return blk,
                    Err(rows) => rows,
                }
            } else {
                rows
            };
            let (row_out_offsets, total_raw_bytes) = collect_row_offsets(&rows);
            let (validity, null_count) = rows.into_validity();
            return Self::finish_direct(
                num_rows,
                total_raw_bytes,
                validity,
                null_count,
                config.checksum,
                row_out_offsets,
                ResidualData::Empty,
                None,
                None,
            );
        }

        let sample = collect_anchor_sample(&rows);
        let choice = select_anchor_mode(
            &sample,
            num_rows,
            rows.has_nulls(),
            config,
            seed,
            scratch.as_deref_mut(),
            true,
        );
        let (rows, choice) = match choice {
            AnchorChoice::WholeDict => {
                match Self::encode_whole_dict(rows, config, seed, scratch.as_deref_mut()) {
                    Ok(blk) => return blk,
                    Err(rows) => {
                        // WholeDict aborted mid-encode (cardinality or byte budget exceeded);
                        // re-select among framed modes (`Stride8Prefix` / `PrefixDict` / `Direct`).
                        let fallback = select_anchor_mode(
                            &sample,
                            num_rows,
                            rows.has_nulls(),
                            config,
                            seed,
                            scratch.as_deref_mut(),
                            false,
                        );
                        (rows, fallback)
                    }
                }
            }
            other => (rows, other),
        };

        let (row_out_offsets, total_raw_bytes) = collect_row_offsets(&rows);
        match choice {
            AnchorChoice::Stride8Prefix(trained_sym) => Self::encode_stride8_prefix(
                rows,
                row_out_offsets,
                total_raw_bytes,
                config,
                seed,
                trained_sym,
                scratch,
            ),
            AnchorChoice::PrefixDict {
                prefixes,
                trained_sym,
            } => Self::encode_prefix_dict(
                rows,
                &prefixes,
                row_out_offsets,
                total_raw_bytes,
                config,
                seed,
                trained_sym,
                scratch,
            ),
            AnchorChoice::Direct(trained_sym) => Self::encode_direct(
                rows,
                &sample.radix,
                row_out_offsets,
                total_raw_bytes,
                config,
                seed,
                trained_sym,
                scratch,
            ),
            AnchorChoice::WholeDict => unreachable!("WholeDict disabled on fallback selection"),
        }
    }

    fn empty_block(has_checksum: bool) -> Self {
        let mut blk = Self {
            num_rows: 0,
            total_raw_bytes: 0,
            validity: None,
            null_count: 0,
            has_checksum,
            zone_map: OnceLock::new(),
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

    fn deduplicate_whole_dict_rows<'a, R: RowSource<'a>>(rows: &R) -> Option<WholeDictDedup> {
        let num_rows = rows.len();
        let max_distinct = if num_rows >= WHOLE_DICT_FALLBACK_MIN_ROWS {
            (num_rows * WHOLE_DICT_MAX_DISTINCT_PCT) / 100
        } else {
            usize::MAX
        };
        let mut anchor_data = Vec::new();
        let mut anchor_offsets = Vec::with_capacity(512);
        anchor_offsets.push(0u32);
        let mut map: HashMap<&[u8], u32> = HashMap::with_capacity(512);
        let mut ids = Vec::with_capacity(num_rows);
        let mut total_raw = 0u32;
        let mut max_anc_len = 0usize;
        let mut empty_id: Option<u32> = None;

        for i in 0..num_rows {
            if !rows.is_valid(i) {
                let id = match empty_id {
                    Some(eid) => eid,
                    None => {
                        let eid = if let Some(&ex) = map.get(&b""[..]) {
                            ex
                        } else {
                            let next_distinct = anchor_offsets.len();
                            if next_distinct > max_distinct {
                                return None;
                            }
                            let nid = (next_distinct - 1) as u32;
                            anchor_offsets.push(anchor_data.len() as u32);
                            map.insert(&b""[..], nid);
                            nid
                        };
                        empty_id = Some(eid);
                        eid
                    }
                };
                ids.push(id);
                continue;
            }
            let row = rows.row(i);
            total_raw += row.len() as u32;
            let id = if let Some(&ex) = map.get(row) {
                ex
            } else {
                let next_distinct = anchor_offsets.len();
                if next_distinct > max_distinct
                    || (next_distinct >= WHOLE_DICT_FALLBACK_MIN_ROWS
                        && anchor_data.len().saturating_add(row.len())
                            > WHOLE_DICT_MAX_ANCHOR_BYTES)
                {
                    return None;
                }
                let nid = (next_distinct - 1) as u32;
                anchor_data.extend_from_slice(row);
                anchor_offsets.push(anchor_data.len() as u32);
                max_anc_len = max_anc_len.max(row.len());
                map.insert(row, nid);
                if row.is_empty() {
                    empty_id = Some(nid);
                }
                nid
            };
            ids.push(id);
        }
        // `map` drops on return, freeing deduplication memory before MiniBlockIds / SymDict.
        Some(WholeDictDedup {
            anchor_data,
            anchor_offsets,
            ids,
            total_raw,
            max_anc_len,
        })
    }

    fn encode_whole_dict<'a, R: OwnedRowSource<'a>>(
        rows: R,
        config: &CodecConfig,
        seed: Option<&SeedDictionary>,
        scratch: Option<&mut SymScratchSlot>,
    ) -> Result<Self, R> {
        let num_rows = rows.len();
        let Some(WholeDictDedup {
            mut anchor_data,
            mut anchor_offsets,
            ids,
            total_raw,
            max_anc_len,
        }) = Self::deduplicate_whole_dict_rows(&rows)
        else {
            return Err(rows);
        };

        let distinct = anchor_offsets.len() - 1;
        let Some(mini) = MiniBlockIds::encode(&ids, distinct) else {
            return Err(rows);
        };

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
        drop(ids);

        let anchor_slices: Vec<&[u8]> = (0..distinct)
            .map(|i| &anchor_data[anchor_offsets[i] as usize..anchor_offsets[i + 1] as usize])
            .collect();

        let (mut wire_compressed, final_dict, final_seed_fp) =
            compress_anchors_standalone(&anchor_data, &anchor_slices, config, seed, scratch);
        drop(anchor_slices);

        anchor_data.resize(anchor_data.len() + 64, 0);
        shrink_if_oversized(&mut anchor_data);
        shrink_if_oversized(&mut anchor_offsets);
        if let Some(ref mut wc) = wire_compressed {
            shrink_if_oversized(wc);
        }

        let anchors = AnchorTable {
            data: anchor_data,
            offsets: anchor_offsets,
            hashes: OnceLock::new(),
            wire_compressed,
            max_len: max_anc_len,
        };

        let (validity, null_count) = rows.into_validity();
        let mut blk = Self {
            num_rows,
            total_raw_bytes: total_raw as usize,
            validity,
            null_count,
            has_checksum: config.checksum,
            zone_map: OnceLock::new(),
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
        Ok(blk)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_stride8_prefix<'a, R: OwnedRowSource<'a>>(
        rows: R,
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
        let mut max_anc_len = 0usize;
        let mut total_res_bytes = 0usize;

        for g in 0..n_anchors {
            let base = g * 8;
            let end = (base + 8).min(num_rows);
            let mut anchor: &[u8] = &[];
            for i in base..end {
                if rows.is_valid(i) {
                    anchor = rows.row(i);
                    break;
                }
            }
            anchor_data.extend_from_slice(anchor);
            anchor_offsets.push(anchor_data.len() as u32);
            max_anc_len = max_anc_len.max(anchor.len());

            for i in base..end {
                if !rows.is_valid(i) {
                    prefix_lens.push(0u16);
                    continue;
                }
                let r = rows.row(i);
                let p = lcp_len(anchor, r).min(usize::from(u16::MAX));
                prefix_lens.push(p as u16);
                total_res_bytes += r.len() - p;
            }
        }

        let res_view = Stride8Residuals {
            rows: &rows,
            prefix_lens: &prefix_lens,
        };
        let (residual_data, mut wire_compressed, final_dict, final_seed_fp) =
            encode_prefix_frame_payload(
                &anchor_data,
                &anchor_offsets,
                &res_view,
                total_res_bytes,
                config,
                seed,
                trained_sym,
                scratch,
            );

        anchor_data.resize(anchor_data.len() + 64, 0);
        shrink_if_oversized(&mut anchor_data);
        if let Some(ref mut wc) = wire_compressed {
            shrink_if_oversized(wc);
        }
        let prefix = PrefixFrame {
            anchors: AnchorTable {
                data: anchor_data,
                offsets: anchor_offsets,
                hashes: OnceLock::new(),
                wire_compressed,
                max_len: max_anc_len,
            },
            index: PrefixIndex::Stride8 { prefix_lens },
        };
        let (validity, null_count) = rows.into_validity();
        let mut blk = Self {
            num_rows,
            total_raw_bytes,
            validity,
            null_count,
            has_checksum: config.checksum,
            zone_map: OnceLock::new(),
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
    fn encode_prefix_dict<'a, R: OwnedRowSource<'a>>(
        rows: R,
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
        let mut total_res_bytes = 0usize;
        for i in 0..num_rows {
            if !rows.is_valid(i) {
                row_anchors.push(0u8);
                continue;
            }
            let r = rows.row(i);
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
                total_res_bytes += r.len() - p.len();
            } else {
                row_anchors.push(0u8);
                total_res_bytes += r.len();
            }
        }

        let res_view = PrefixDictResiduals {
            rows: &rows,
            row_anchors: &row_anchors,
            anchor_offsets: &anchor_offsets,
        };
        let (residual_data, mut wire_compressed, final_dict, final_seed_fp) =
            encode_prefix_frame_payload(
                &anchor_data,
                &anchor_offsets,
                &res_view,
                total_res_bytes,
                config,
                seed,
                trained_sym,
                scratch,
            );

        anchor_data.resize(anchor_data.len() + 64, 0);
        shrink_if_oversized(&mut anchor_data);
        if let Some(ref mut wc) = wire_compressed {
            shrink_if_oversized(wc);
        }
        let prefix = PrefixFrame {
            anchors: AnchorTable {
                data: anchor_data,
                offsets: anchor_offsets,
                hashes: OnceLock::new(),
                wire_compressed,
                max_len: max_anc_len,
            },
            index: PrefixIndex::Dict { row_anchors },
        };
        let (validity, null_count) = rows.into_validity();
        let mut blk = Self {
            num_rows,
            total_raw_bytes,
            validity,
            null_count,
            has_checksum: config.checksum,
            zone_map: OnceLock::new(),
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
    fn encode_direct<'a, R: OwnedRowSource<'a>>(
        rows: R,
        sample: &RadixSample<'_>,
        row_out_offsets: Vec<u32>,
        total_raw_bytes: usize,
        config: &CodecConfig,
        seed: Option<&SeedDictionary>,
        trained_sym: Option<TrainedSym>,
        mut scratch: Option<&mut SymScratchSlot>,
    ) -> Self {
        let num_rows = rows.len();
        if total_raw_bytes == 0 {
            let (validity, null_count) = rows.into_validity();
            return Self::finish_direct(
                num_rows,
                0,
                validity,
                null_count,
                config.checksum,
                row_out_offsets,
                ResidualData::Empty,
                None,
                None,
            );
        }

        let mut deferred_r64: Option<Radix64Candidate> = None;
        if let Some(radix_res) = try_encode_radix4(&rows, sample, total_raw_bytes) {
            let (validity, null_count) = rows.into_validity();
            return Self::finish_direct(
                num_rows,
                total_raw_bytes,
                validity,
                null_count,
                config.checksum,
                row_out_offsets,
                radix_res,
                None,
                None,
            );
        }
        if let Some(cand) = discover_radix64_sample(sample) {
            if cand.high_entropy {
                if let Some(r64_res) = try_encode_radix64(&rows, total_raw_bytes, cand) {
                    let (validity, null_count) = rows.into_validity();
                    return Self::finish_direct(
                        num_rows,
                        total_raw_bytes,
                        validity,
                        null_count,
                        config.checksum,
                        row_out_offsets,
                        r64_res,
                        None,
                        None,
                    );
                }
            } else {
                deferred_r64 = Some(cand);
            }
        }

        let choice = match trained_sym {
            Some((d, e)) => SymChoice::Trained(d, e),
            None => select_sym_dict(&rows, &[], config, seed, scratch.as_deref_mut()),
        };
        let residual_data = encode_sym_or_radix64_or_raw(
            &rows,
            total_raw_bytes,
            Some(&choice),
            deferred_r64,
            choice.wire_overhead(),
            true,
            scratch,
        );
        let uses_sym = matches!(residual_data, ResidualData::Sym { .. });
        let sym_dict = uses_sym.then(|| choice.dict_arc());
        let seed_fp = if uses_sym {
            choice.seed_fingerprint()
        } else {
            None
        };
        let (validity, null_count) = rows.into_validity();

        Self::finish_direct(
            num_rows,
            total_raw_bytes,
            validity,
            null_count,
            config.checksum,
            row_out_offsets,
            residual_data,
            sym_dict,
            seed_fp,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_direct(
        num_rows: usize,
        total_raw_bytes: usize,
        validity: Option<Vec<u8>>,
        null_count: usize,
        has_checksum: bool,
        row_out_offsets: Vec<u32>,
        residuals: ResidualData,
        sym_dict: Option<Arc<SymDict>>,
        external_seed_fingerprint: Option<u128>,
    ) -> Self {
        let mut blk = Self {
            num_rows,
            total_raw_bytes,
            validity,
            null_count,
            has_checksum,
            zone_map: OnceLock::new(),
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

/// Shared uniform residual coding + MDL-gated anchor-compression pipeline for both
/// `Stride8Prefix` and `PrefixDict`.
#[allow(clippy::too_many_arguments)]
fn encode_prefix_frame_payload<'a, R: RowSource<'a>>(
    anchor_data: &'a [u8],
    anchor_offsets: &[u32],
    residuals: &R,
    total_res_bytes: usize,
    config: &CodecConfig,
    seed: Option<&SeedDictionary>,
    trained_sym: Option<TrainedSym>,
    mut scratch: Option<&mut SymScratchSlot>,
) -> PrefixFramePayload {
    let n_anchors = anchor_offsets.len() - 1;
    let anchor_slices: Vec<&[u8]> = (0..n_anchors)
        .map(|i| &anchor_data[anchor_offsets[i] as usize..anchor_offsets[i + 1] as usize])
        .collect();

    let res_sample = if total_res_bytes > 0 {
        Some(RadixSample::from_source(residuals))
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

    if let Some(res_data) = fast_residual {
        let (wire_comp, dict, seed_fp) =
            compress_anchors_standalone(anchor_data, &anchor_slices, config, seed, scratch);
        return (res_data, wire_comp, dict, seed_fp);
    }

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

    let res_uses_sym = matches!(residual_data, ResidualData::Sym { .. });
    let anchor_dict_cost = if res_uses_sym {
        0
    } else {
        choice.wire_overhead()
    };
    let wire_compressed = if choice.dict().n_syms > 0
        && !anchor_data.is_empty()
        && choice.encoder().covers_all_bytes(anchor_data)
    {
        let mut comp = Vec::with_capacity(anchor_data.len());
        choice.encoder().encode(anchor_data, &mut comp);
        if anchor_dict_cost + comp.len() < anchor_data.len() {
            shrink_if_oversized(&mut comp);
            Some(comp)
        } else {
            None
        }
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
) -> (Option<Vec<u8>>, Option<Arc<SymDict>>, Option<u128>) {
    if anchor_data.is_empty() {
        return (None, None, None);
    }
    if let Some(s) = seed {
        let enc = s.encoder();
        if s.dict.n_syms > 0 && enc.covers_all_bytes(anchor_data) {
            let mut comp = Vec::with_capacity(anchor_data.len());
            enc.encode(anchor_data, &mut comp);
            return if 16 + comp.len() < anchor_data.len() {
                shrink_if_oversized(&mut comp);
                (Some(comp), Some(Arc::clone(&s.dict)), Some(s.fingerprint()))
            } else {
                (None, None, None)
            };
        }
    }
    if anchor_data.len() < 128 {
        return (None, None, None);
    }
    let (dict, enc) = SymDict::train_scaled(&anchor_slices, 0, config, scratch);
    if dict.n_syms > 0 {
        let mut comp = Vec::with_capacity(anchor_data.len());
        enc.encode(anchor_data, &mut comp);
        if dict.wire_bytes() + comp.len() < anchor_data.len() {
            shrink_if_oversized(&mut comp);
            return (Some(comp), Some(dict), None);
        }
    }
    (None, None, None)
}

fn collect_row_offsets<'a, R: RowSource<'a>>(rows: &R) -> (Vec<u32>, usize) {
    let mut row_out_offsets = Vec::with_capacity(rows.len() + 1);
    row_out_offsets.push(0u32);
    let mut acc = 0u32;
    for i in 0..rows.len() {
        if rows.is_valid(i) {
            acc += rows.row(i).len() as u32;
        }
        row_out_offsets.push(acc);
    }
    (row_out_offsets, acc as usize)
}

fn select_sym_dict<'a, 's, R: RowSource<'a>>(
    residuals: &R,
    extra: &[&'a [u8]],
    config: &CodecConfig,
    seed: Option<&'s SeedDictionary>,
    scratch: Option<&mut SymScratchSlot>,
) -> SymChoice<'s> {
    select_sym_dict_scaled(residuals, extra, 0, config, seed, scratch)
}

pub(super) fn select_sym_dict_scaled<'a, 's, R: RowSource<'a>>(
    residuals: &R,
    extra: &[&'a [u8]],
    target_raw_bytes: usize,
    config: &CodecConfig,
    seed: Option<&'s SeedDictionary>,
    scratch: Option<&mut SymScratchSlot>,
) -> SymChoice<'s> {
    if let Some(s) = seed {
        let enc = s.encoder();
        let all_ok =
            enc.covers_all_source(residuals) && extra.iter().all(|r| enc.covers_all_bytes(r));
        if all_ok {
            return SymChoice::Seed(s);
        }
    }
    let (d, e) = if extra.is_empty() {
        SymDict::train_scaled(residuals, target_raw_bytes, config, scratch)
    } else {
        SymDict::train_scaled_with_extra(residuals, extra, target_raw_bytes, config, scratch)
    };
    SymChoice::Trained(d, Box::new(e))
}

/// Try uniform `SkeletonNibble16` or `Nibble16` encoding with optional PFOR sparse exceptions.
/// Returns `Some(ResidualData)` only when exceptions stay within budget (`<= 6.25%` valid rows
/// and `<= 10%` raw bytes) and total wire bytes strictly beat `Raw`.
pub(super) fn try_encode_radix4<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &RadixSample<'_>,
    total_raw_bytes: usize,
) -> Option<ResidualData> {
    let cand = Radix4Candidate::discover(sample, rows)?;
    match cand {
        Radix4Candidate::SkeletonNibble16 { alpha, skeleton } => {
            let valid_count = rows.len() - rows.null_count();
            let per_row = usize::from(skeleton.var_len).div_ceil(2);
            let meta_bytes = 16 + 9 + skeleton.const_mask.count_ones() as usize;
            let RadixEncoded {
                offsets,
                payload,
                exceptions,
            } = encode_with_pfor_exceptions(
                rows,
                total_raw_bytes,
                valid_count * per_row,
                meta_bytes,
                total_raw_bytes,
                |r| skeleton.matches_row(r, &alpha),
                |r, out| skeleton.encode(r, &alpha, out),
            )?;
            let offsets_opt = (exceptions.is_some() || rows.has_nulls()).then_some(offsets);
            Some(ResidualData::SkeletonNibble16 {
                alpha,
                skeleton,
                offsets: offsets_opt,
                payload,
                exceptions,
            })
        }
        Radix4Candidate::Nibble16 { alpha } => {
            let mut nonempty = 0usize;
            for i in 0..rows.len() {
                if rows.is_valid(i) && !rows.row(i).is_empty() {
                    nonempty += 1;
                }
            }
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

/// Encode `rows` as uniform `Radix64` with a pre-refined [`Alpha64`] alphabet.
fn encode_radix64_with_alpha<'a, R: RowSource<'a>>(
    rows: &R,
    total_raw_bytes: usize,
    est_payload: usize,
    ceiling_bytes: usize,
    alpha: Box<Alpha64>,
) -> Option<ResidualData> {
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

/// Encode `rows` as uniform `Radix64` (with optional PFOR sparse exceptions) when total wire
/// bytes (`payload + 64B alpha + exceptions`) strictly beat `ceiling_bytes`.
pub(super) fn try_encode_radix64<'a, R: RowSource<'a>>(
    rows: &R,
    ceiling_bytes: usize,
    cand: Radix64Candidate,
) -> Option<ResidualData> {
    let mut est_payload = 0u64;
    let mut total_raw_bytes = 0usize;
    for i in 0..rows.len() {
        if rows.is_valid(i) {
            let l = rows.row(i).len();
            total_raw_bytes += l;
            est_payload += ((l as u64) * 6).div_ceil(8);
        }
    }
    if est_payload.saturating_add(64) >= ceiling_bytes as u64 {
        return None;
    }
    let alpha = refine_radix64_alpha(cand, rows);
    encode_radix64_with_alpha(
        rows,
        total_raw_bytes,
        est_payload as usize,
        ceiling_bytes,
        alpha,
    )
}

/// MDL residual selector across `Sym`, deferred `Radix64`, and `Raw`.
fn encode_sym_or_radix64_or_raw<'a, R: RowSource<'a>>(
    residuals: &R,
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
            shrink_if_oversized(&mut payload);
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
    if let Some(cand) = r64_cand {
        // Check exact Radix64 wire cost with zero allocations so we can drop `best_sym` BEFORE
        // allocating the winning Radix64 buffers (avoiding holding both payloads simultaneously).
        let alpha = refine_radix64_alpha(cand, residuals);
        if radix64_beats_ceiling(residuals, total_res_bytes, ceiling, &alpha) {
            drop(best_sym);
            let est_payload = ((total_res_bytes as u64) * 6).div_ceil(8) as usize;
            if let Some(r64_res) =
                encode_radix64_with_alpha(residuals, total_res_bytes, est_payload, ceiling, alpha)
            {
                return r64_res;
            }
            // Unreachable since `radix64_beats_ceiling` matches `encode_with_pfor_exceptions`,
            // but fall through cleanly to `Raw` if ever hit.
            best_sym = None;
        }
    }

    if let Some((_, sym_res)) = best_sym {
        return sym_res;
    }

    let mut payload = Vec::with_capacity(total_res_bytes + 32);
    let offsets = if is_direct {
        for i in 0..residuals.len() {
            if residuals.is_valid(i) {
                payload.extend_from_slice(residuals.row(i));
            }
        }
        None
    } else {
        let mut offs = Vec::with_capacity(residuals.len() + 1);
        for i in 0..residuals.len() {
            offs.push(payload.len() as u32);
            if residuals.is_valid(i) {
                payload.extend_from_slice(residuals.row(i));
            }
        }
        offs.push(payload.len() as u32);
        Some(offs)
    };
    payload.resize(payload.len() + 32, 0);
    ResidualData::Raw { offsets, payload }
}
