//! Block-wide wire-size estimation powering [`FrseEncoder::estimate`](crate::FrseEncoder::estimate).
//!
//! Runs the identical `< 50 µs` zero-BPE planner ([`plan_block`]), then sizes the winning plan by
//! reusing the real encoder on the bounded sample and scaling variable sections from the encoded
//! `FRSE` directory:
//! - Small blocks (`sampled_slots == row_count && sampled_bytes == total_raw`): encode verbatim
//!   for byte-exact parity.
//! - `WholeDictionary`: extrapolate cardinality/IDs and encode sorted unique sample rows to price
//!   flat vs compacted `dict_page`.
//! - Tier-1 `RadixFast`: return exact `CountingPforSink` sizing immediately (zero BPE).
//! - Tier-2 `Direct` / `Delta16`: encode the NULL-aligned 64-row sample chunks (capping individual
//!   giant blobs to 16 KiB) and scale row-proportional vs byte-proportional sections from the
//!   emitted `FRSE` wire layout.

use super::inspect::AnchorSample;
use super::plan::{BlockPlan, FramedPlan, WholeDictionaryCandidate, plan_block};
use super::scratch::PageEncodeScratch;
use super::wire_cost::{
    self, COMPACT_ANCHOR_MIN_BYTES, FramedPrefixSpec, FramedSectionSpec,
    INDEXED_PACKED_CONSTANT_BYTES, effective_block_config, scale_bytes,
};
use crate::config::CodecConfig;
use crate::errors::FrseError;
use crate::page::layout::{
    AnchorMode, FramedLayout, ResidualLayout, ResidualMode, ValidatedLayout,
};
use crate::util::input::{RowSource, SliceRows};
use crate::util::sample::visit_strided_rows;
use crate::util::wire::PACKED_GROUP_SIZE;
use crate::util::{narrow, u64_to_usize};

/// Maximum per-row byte slice encoded during framed sample estimation (`16 KiB` preserves
/// intra-row LZ77/BPE context while keeping multi-megabyte blob estimation bounded).
const SAMPLE_ROW_CAP: usize = 16 * 1024;
/// Byte cap when backfilling a rare non-empty blob missed by the 64-row stratified sample.
const RARE_BLOB_BACKFILL_BUDGET: usize = 64 * 1024;
/// Approximate wire cost of an inactive all-NULL 64-row FoR group (`8 B` dir entry + `2 B` group).
const INACTIVE_FOR_GROUP_BYTES: usize = 10;

/// Estimated wire size and winning stage modes returned by [`FrseEncoder::estimate`](crate::FrseEncoder::estimate).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SizeEstimate {
    estimated_bytes: u64,
    anchor_mode: AnchorMode,
    residual_mode: ResidualMode,
}

impl SizeEstimate {
    /// Estimated total serialized wire size in bytes (including header, directory, optional
    /// validity bitmap, and optional trailing checksum).
    #[inline]
    #[must_use]
    pub const fn estimated_bytes(&self) -> u64 {
        self.estimated_bytes
    }

    /// Winning Stage 1 anchor framing mode selected by the planner.
    #[inline]
    #[must_use]
    pub const fn anchor_mode(&self) -> AnchorMode {
        self.anchor_mode
    }

    /// Winning Stage 2 residual coding mode selected by the planner.
    #[inline]
    #[must_use]
    pub const fn residual_mode(&self) -> ResidualMode {
        self.residual_mode
    }
}

/// Target dimensions for scaling an encoded sample `Framed` page to full-block size.
#[derive(Clone, Copy)]
struct ScaleTarget {
    full_rows: usize,
    active_slots: usize,
    inactive_groups: usize,
    full_raw: usize,
    full_nonempty: usize,
    row_lens_wire: usize,
}

#[derive(Clone, Copy)]
struct SampleDims {
    rows: usize,
    raw: usize,
    nonempty: usize,
}

#[derive(Clone, Copy)]
struct FramingCost {
    has_validity: bool,
    validity_len: usize,
    checksum_len: usize,
}

impl FramingCost {
    const NONE: Self = Self {
        has_validity: false,
        validity_len: 0,
        checksum_len: 0,
    };

    fn for_source<'a>(rows: &dyn RowSource<'a>, config: &CodecConfig) -> Self {
        let row_count = rows.len();
        let null_count = rows.null_count();
        let validity_len = if config.store_validity() && null_count > 0 && null_count < row_count {
            match rows.validity_bitmap() {
                Some(bitmap) => crate::util::bitmap::encoded_validity_wire_len(bitmap, row_count),
                None => wire_cost::validity_wire_len(row_count, null_count, true),
            }
        } else {
            0
        };
        Self {
            has_validity: validity_len > 0,
            validity_len,
            checksum_len: wire_cost::checksum_wire_len(config.checksum()),
        }
    }

    fn total_for_sections(self, section_count: usize) -> u64 {
        (wire_cost::header_and_dir_wire_len(section_count) + self.validity_len + self.checksum_len)
            as u64
    }
}

fn empty_estimate(row_count: usize, framing: FramingCost) -> SizeEstimate {
    let section_count = usize::from(row_count > 0) + usize::from(framing.has_validity);
    let row_lens_bytes = if row_count > 0 {
        INDEXED_PACKED_CONSTANT_BYTES as u64
    } else {
        0
    };
    SizeEstimate {
        estimated_bytes: framing.total_for_sections(section_count) + row_lens_bytes,
        anchor_mode: AnchorMode::Direct,
        residual_mode: ResidualMode::Empty,
    }
}

fn direct_raw_estimate(
    row_count: usize,
    row_lens_wire: usize,
    full_raw: usize,
    framing: FramingCost,
) -> SizeEstimate {
    let slots = wire_cost::framed_section_count(FramedSectionSpec {
        anchor_mode: AnchorMode::Direct,
        residual_mode: ResidualMode::Raw,
        row_count: narrow(row_count),
        prefix: FramedPrefixSpec::None,
        has_validity_section: framing.has_validity,
        has_exceptions: false,
        has_raw_payload: true,
    });
    SizeEstimate {
        estimated_bytes: framing.total_for_sections(slots) + (row_lens_wire + full_raw) as u64,
        anchor_mode: AnchorMode::Direct,
        residual_mode: ResidualMode::Raw,
    }
}

fn estimate_radix_fast(
    sample: &AnchorSample<'_>,
    radix: super::plan::Tier1RadixEstimate,
    framing: FramingCost,
) -> SizeEstimate {
    let section_count = wire_cost::framed_section_count(FramedSectionSpec {
        anchor_mode: radix.anchor_mode,
        residual_mode: radix.residual_mode,
        row_count: narrow(sample.row_count()),
        prefix: FramedPrefixSpec::from_bool(radix.has_const_prefix),
        has_validity_section: framing.has_validity,
        has_exceptions: radix.has_exceptions,
        has_raw_payload: false,
    });
    SizeEstimate {
        estimated_bytes: framing.total_for_sections(section_count)
            + sample.estimated_row_lens_wire() as u64
            + radix.payload_and_aux_wire_bytes,
        anchor_mode: radix.anchor_mode,
        residual_mode: radix.residual_mode,
    }
}

/// Estimate the compressed wire size and winning modes for `rows` using `encode_sample`.
#[inline(never)]
pub(super) fn estimate_source<'a>(
    rows: &dyn RowSource<'a>,
    config: &CodecConfig,
    scratch: &mut PageEncodeScratch,
    mut encode_sample: impl FnMut(
        &dyn RowSource<'_>,
        &CodecConfig,
        &mut PageEncodeScratch,
        &mut Vec<u8>,
    ) -> Result<(), FrseError>,
) -> SizeEstimate {
    let row_count = rows.len();
    let framing = FramingCost::for_source(rows, config);
    if rows.null_count() == row_count {
        return empty_estimate(
            row_count,
            FramingCost {
                has_validity: false,
                validity_len: 0,
                ..framing
            },
        );
    }
    let sample = AnchorSample::collect(rows);
    let exact_total_raw = sample.estimated_total_raw_bytes();
    if sample.valid_count() == 0 || exact_total_raw == 0 {
        return empty_estimate(row_count, framing);
    }

    // Exact full-block fast path for small blocks (`<= 512` rows and `<= 128 KiB`).
    if sample.sampled_slots as usize == row_count
        && sample.sampled_bytes as usize == exact_total_raw
    {
        let mut wire = Vec::new();
        if encode_sample(rows, config, scratch, &mut wire).is_ok()
            && let Ok(layout) = ValidatedLayout::parse(&wire)
        {
            return SizeEstimate {
                estimated_bytes: wire.len() as u64,
                anchor_mode: layout.header().anchor_mode,
                residual_mode: layout.header().residual_mode,
            };
        }
    }

    let effective_config = effective_block_config(config, exact_total_raw);
    match plan_block(
        &sample,
        &effective_config,
        WholeDictionaryCandidate::Included,
    ) {
        BlockPlan::WholeDictionary => estimate_whole_dictionary(
            &sample,
            &effective_config,
            framing,
            scratch,
            &mut encode_sample,
        ),
        BlockPlan::Framed(FramedPlan::RadixFast(radix)) => {
            estimate_radix_fast(&sample, radix, framing)
        }
        BlockPlan::Framed(FramedPlan::Direct { .. } | FramedPlan::Delta16 { .. }) => {
            estimate_framed_sample(
                rows,
                &sample,
                &effective_config,
                framing,
                scratch,
                &mut encode_sample,
            )
        }
    }
}

fn estimate_whole_dictionary(
    sample: &AnchorSample<'_>,
    config: &CodecConfig,
    framing: FramingCost,
    scratch: &mut PageEncodeScratch,
    encode_sample: &mut impl FnMut(
        &dyn RowSource<'_>,
        &CodecConfig,
        &mut PageEncodeScratch,
        &mut Vec<u8>,
    ) -> Result<(), FrseError>,
) -> SizeEstimate {
    let (est_distinct_valid, est_unique_bytes) = sample.extrapolate_whole_dictionary_cardinality();
    let est_distinct = est_distinct_valid + usize::from(sample.has_nulls());
    let mini_ids_wire = sample.estimate_whole_dict_ids_wire(est_distinct);
    let dict_row_lens_wire = sample.estimate_unique_row_lens_wire(est_distinct);
    let flat_dict_page_wire = wire_cost::flat_dict_page_wire_len(
        narrow(est_distinct),
        dict_row_lens_wire,
        est_unique_bytes,
    );

    let dict_page_wire =
        if est_unique_bytes < COMPACT_ANCHOR_MIN_BYTES || sample.unique_rows.is_empty() {
            flat_dict_page_wire
        } else {
            let mut sorted_unique = sample.unique_rows.clone();
            sorted_unique.sort_unstable();
            let dict_rows = SliceRows::new_at(&sorted_unique, None, 0)
                .expect("deduplicated sample rows are valid");
            let dict_config = effective_block_config(
                &config
                    .with_whole_dictionary(false)
                    .with_store_validity(false)
                    .with_checksum(false),
                est_unique_bytes,
            );
            let mut wire = Vec::new();
            let compact = if encode_sample(&dict_rows, &dict_config, scratch, &mut wire).is_ok()
                && let Ok(ValidatedLayout::Framed(fl)) = ValidatedLayout::parse(&wire)
            {
                let dims = SampleDims {
                    rows: sorted_unique.len(),
                    raw: sample.unique_bytes as usize,
                    nonempty: sorted_unique.iter().filter(|r| !r.is_empty()).count(),
                };
                let target = ScaleTarget {
                    full_rows: est_distinct,
                    active_slots: est_distinct,
                    inactive_groups: 0,
                    full_raw: est_unique_bytes,
                    full_nonempty: est_distinct_valid,
                    row_lens_wire: dict_row_lens_wire,
                };
                u64_to_usize(scale_framed_page(
                    &wire,
                    fl,
                    dims,
                    target,
                    FramingCost::NONE,
                ))
            } else {
                flat_dict_page_wire
            };
            let flat_whole_page_wire = flat_dict_page_wire.saturating_add(mini_ids_wire);
            if wire_cost::whole_dict_compaction_beats_flat(
                compact,
                flat_dict_page_wire,
                flat_whole_page_wire,
            ) {
                compact
            } else {
                flat_dict_page_wire
            }
        };
    let section_count = wire_cost::whole_dict_section_count(framing.has_validity);
    SizeEstimate {
        estimated_bytes: framing.total_for_sections(section_count)
            + (dict_page_wire + mini_ids_wire) as u64,
        anchor_mode: AnchorMode::WholeDictionary,
        residual_mode: ResidualMode::Empty,
    }
}

fn collect_framed_sample_slices<'a>(
    rows: &dyn RowSource<'a>,
    sample: &AnchorSample<'a>,
) -> (Vec<&'a [u8]>, Option<Vec<u8>>, SampleDims) {
    let mut sub_slices: Vec<&'a [u8]> = Vec::with_capacity(sample.sample_slots.len());
    let mut sub_validity = vec![0u8; sample.sample_slots.len().div_ceil(8)];
    let mut has_sample_nulls = false;
    let mut raw = 0usize;
    let mut nonempty = 0usize;

    for (idx, &(is_valid, bytes)) in sample.sample_slots.iter().enumerate() {
        if is_valid {
            sub_validity[idx >> 3] |= 1u8 << (idx & 7);
            let slice = &bytes[..bytes.len().min(SAMPLE_ROW_CAP)];
            if !slice.is_empty() {
                raw += slice.len();
                nonempty += 1;
            }
            sub_slices.push(slice);
        } else {
            has_sample_nulls = true;
            sub_slices.push(&[]);
        }
    }

    if raw == 0 {
        sub_slices.clear();
        has_sample_nulls = false;
        let mut empty_visits = 0usize;
        let _ = visit_strided_rows(rows, sample.valid_count(), 16, true, |_, _, row| {
            if row.is_empty() {
                empty_visits += 1;
                return empty_visits >= 65_536;
            }
            let slice = &row[..row.len().min(SAMPLE_ROW_CAP)];
            raw += slice.len();
            nonempty += 1;
            sub_slices.push(slice);
            raw >= RARE_BLOB_BACKFILL_BUDGET
        });
    }
    let dims = SampleDims {
        rows: sub_slices.len(),
        raw,
        nonempty,
    };
    (sub_slices, has_sample_nulls.then_some(sub_validity), dims)
}

fn estimate_framed_sample<'a>(
    rows: &dyn RowSource<'a>,
    sample: &AnchorSample<'a>,
    config: &CodecConfig,
    framing: FramingCost,
    scratch: &mut PageEncodeScratch,
    encode_sample: &mut impl FnMut(
        &dyn RowSource<'_>,
        &CodecConfig,
        &mut PageEncodeScratch,
        &mut Vec<u8>,
    ) -> Result<(), FrseError>,
) -> SizeEstimate {
    let row_count = sample.row_count();
    let full_raw = sample.estimated_total_raw_bytes();
    let row_lens_wire = sample.estimated_row_lens_wire();
    let (sub_slices, sub_validity, dims) = collect_framed_sample_slices(rows, sample);
    if dims.raw == 0 {
        return direct_raw_estimate(row_count, row_lens_wire, full_raw, framing);
    }

    let sub_src = SliceRows::new_at(&sub_slices, sub_validity.as_deref(), 0)
        .expect("sample slices are valid");
    let sample_cfg = config
        .with_whole_dictionary(false)
        .with_store_validity(false)
        .with_checksum(false);
    let mut wire = Vec::new();
    let layout = encode_sample(&sub_src, &sample_cfg, scratch, &mut wire)
        .ok()
        .and_then(|()| ValidatedLayout::parse(&wire).ok());
    let Some(ValidatedLayout::Framed(fl)) = layout else {
        return direct_raw_estimate(row_count, row_lens_wire, full_raw, framing);
    };

    let active_slots = sample.active_slot_count();
    let inactive_groups = row_count
        .div_ceil(PACKED_GROUP_SIZE)
        .saturating_sub(sample.active_group_count());
    let full_nonempty = if sample.sampled_slots > 0 && sample.sampled_bytes > 0 {
        scale_bytes(
            sample.sampled_nonempty_count as usize,
            (active_slots as f64) / (sample.sampled_slots as f64),
        )
        .min(sample.valid_count())
    } else {
        dims.nonempty.min(sample.valid_count())
    };
    let target = ScaleTarget {
        full_rows: row_count,
        active_slots,
        inactive_groups,
        full_raw,
        full_nonempty,
        row_lens_wire,
    };
    SizeEstimate {
        estimated_bytes: scale_framed_page(&wire, fl, dims, target, framing),
        anchor_mode: fl.header.anchor_mode,
        residual_mode: fl.header.residual_mode,
    }
}

fn scale_residual_section(
    wire: &[u8],
    residuals: ResidualLayout,
    byte_scale: f64,
    scale_for_section: impl Fn(usize) -> usize,
) -> (usize, bool, bool) {
    match residuals {
        ResidualLayout::Empty => (0, false, false),
        ResidualLayout::Raw { payload } => (
            scale_bytes(payload.len as usize, byte_scale),
            false,
            payload.len > 0,
        ),
        ResidualLayout::Radix {
            meta,
            exceptions,
            payload,
            ..
        } => {
            let exc_len = exceptions.map_or(0, |s| s.len as usize);
            let bytes = meta.len as usize + scale_bytes(payload.len as usize + exc_len, byte_scale);
            (bytes, exceptions.is_some(), false)
        }
        ResidualLayout::Symbol {
            symbol_table,
            payload,
        } => {
            let sec = payload.slice(wire);
            let stream_len = sec
                .first_chunk::<4>()
                .map_or(0, |b| u32::from_le_bytes(*b) as usize);
            let tok_idx_len = sec.len().saturating_sub(4 + stream_len);
            let bytes = symbol_table.len as usize
                + 4
                + scale_bytes(stream_len, byte_scale)
                + scale_for_section(tok_idx_len);
            (bytes, false, false)
        }
        ResidualLayout::RowLz { payload } => {
            let sec = payload.slice(wire);
            let dict_len = sec
                .first_chunk::<2>()
                .map_or(0, |b| usize::from(u16::from_le_bytes(*b)));
            let hdr = 2 + dict_len;
            let stream_len = sec
                .get(hdr..)
                .and_then(|s| s.first_chunk::<4>())
                .map_or(0, |b| u32::from_le_bytes(*b) as usize);
            let comp_lens_len = sec.len().saturating_sub(hdr + 4 + stream_len);
            let bytes =
                hdr + 4 + scale_bytes(stream_len, byte_scale) + scale_for_section(comp_lens_len);
            (bytes, false, false)
        }
    }
}

/// Scale an encoded sample `Framed` page's wire sections to `target` dimensions.
fn scale_framed_page(
    wire: &[u8],
    fl: FramedLayout,
    dims: SampleDims,
    target: ScaleTarget,
    framing: FramingCost,
) -> u64 {
    let row_scale = if dims.rows > 0 {
        (target.active_slots as f64) / (dims.rows as f64)
    } else {
        1.0
    };
    let cp_len = fl.const_prefix.map_or(0, |s| s.len as usize);
    let sample_res = dims
        .raw
        .saturating_sub(dims.nonempty.saturating_mul(cp_len));
    let full_res = target
        .full_raw
        .saturating_sub(target.full_nonempty.saturating_mul(cp_len));
    let byte_scale = if sample_res > 0 {
        (full_res as f64) / (sample_res as f64)
    } else if dims.raw > 0 {
        (target.full_raw as f64) / (dims.raw as f64)
    } else {
        1.0
    };
    let inactive_overhead = target.inactive_groups * INACTIVE_FOR_GROUP_BYTES;
    let scale_for_section = |len: usize| -> usize {
        if len <= INDEXED_PACKED_CONSTANT_BYTES && target.inactive_groups == 0 {
            len
        } else {
            scale_bytes(len, row_scale) + inactive_overhead
        }
    };

    let d16_bytes = fl
        .delta16_prefix_lens
        .map_or(0, |s| scale_for_section(s.len as usize));
    let (res_bytes, has_exceptions, has_raw_payload) =
        scale_residual_section(wire, fl.residuals, byte_scale, scale_for_section);
    let body = target.row_lens_wire + cp_len + d16_bytes + res_bytes;
    let section_count = wire_cost::framed_section_count(FramedSectionSpec {
        anchor_mode: fl.header.anchor_mode,
        residual_mode: fl.header.residual_mode,
        row_count: narrow(target.full_rows),
        prefix: FramedPrefixSpec::from_bool(fl.const_prefix.is_some()),
        has_validity_section: framing.has_validity,
        has_exceptions,
        has_raw_payload,
    });
    framing.total_for_sections(section_count) + body as u64
}

#[cfg(test)]
mod tests {
    use super::super::inspect::GOLDEN_RATIO_64;
    use super::*;
    use crate::util::input::SliceRows;

    fn make_pseudo_random_bytes(len: usize, mut seed: u64) -> Vec<u8> {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (seed >> 56) as u8
            })
            .collect()
    }

    #[test]
    fn sparse_null_strided_visit_finds_rare_blob_and_reports_exact_visited_all() {
        use crate::{EncodeInput, FrseEncoder, ResidualMode};

        let row_count = 100_000usize;
        let valid_count = 40_000usize;
        let blob = make_pseudo_random_bytes(1024 * 1024, 0xA11C_E551_DEAD_BEEFu64);
        let mut refs: Vec<&[u8]> = vec![b""; row_count];
        refs[1] = &blob;
        let mut validity = vec![0u8; row_count.div_ceil(8)];
        for i in 0..valid_count {
            validity[i / 8] |= 1u8 << (i % 8);
        }

        let input = EncodeInput::slices(&refs).with_validity(&validity);
        let mut enc = FrseEncoder::with_config(CodecConfig::default());
        let est = enc.estimate(input).expect("estimate");
        let buf = enc.encode(input).expect("encode");
        assert_ne!(
            (est.anchor_mode(), est.residual_mode()),
            (AnchorMode::Direct, ResidualMode::Empty)
        );
        assert!(
            est.estimated_bytes() >= 512 * 1024,
            "sparse-NULL 1 MiB blob estimate must not collapse to Empty, got {} B (actual {} B)",
            est.estimated_bytes(),
            buf.compressed_bytes()
        );

        let mut direct_enc =
            FrseEncoder::with_config(CodecConfig::default().with_whole_dictionary(false));
        let direct_est = direct_enc.estimate(input).expect("direct estimate");
        assert_ne!(direct_est.residual_mode(), ResidualMode::Empty);
        assert!(
            direct_est.estimated_bytes() >= 512 * 1024,
            "Direct sparse-NULL 1 MiB blob estimate must not collapse to Empty, got {} B",
            direct_est.estimated_bytes()
        );

        let src = SliceRows::new(&refs[..1000], Some(&validity[..125])).expect("rows");
        let mut visited = 0usize;
        let all = visit_strided_rows(&src, 1000, 16, false, |_, _, _| {
            visited += 1;
            false
        });
        assert!(all && visited == 1000);
        let mut sparse_val = vec![0u8; 125];
        for i in 0..100 {
            sparse_val[i / 8] |= 1u8 << (i % 8);
        }
        let sparse_src = SliceRows::new(&refs[..1000], Some(&sparse_val)).expect("rows");
        let mut seen_all = [false; 100];
        let visited_all = visit_strided_rows(&sparse_src, 100, 4, false, |_, idx, _| {
            seen_all[idx] = true;
            false
        });
        assert!(visited_all && seen_all.iter().all(|&v| v));
        let mut stopped = 0usize;
        let early = visit_strided_rows(&sparse_src, 100, 4, false, |_, _, _| {
            stopped += 1;
            stopped >= 3
        });
        assert!(!early && stopped == 3);
    }

    #[test]
    fn mostly_empty_rows_with_single_blob_keep_strided_estimate_bounded() {
        use crate::{EncodeInput, FrseEncoder, ResidualMode};

        let row_count = 500_000usize;
        let blob = make_pseudo_random_bytes(1024 * 1024, 0x1234_5678_9ABC_DEF0u64);
        let mut refs: Vec<&[u8]> = vec![b""; row_count];
        refs[123_456] = &blob;

        let mut enc = FrseEncoder::new();
        let est = enc.estimate(EncodeInput::slices(&refs)).expect("estimate");
        assert_ne!(est.residual_mode(), ResidualMode::Empty);
        assert!(
            est.estimated_bytes() >= 512 * 1024,
            "mostly-empty block with 1 MiB blob must not estimate Empty, got {} B",
            est.estimated_bytes()
        );
    }

    #[test]
    fn sparse_clustered_nulls_and_single_null_fixed_len_wire_estimates_stay_accurate() {
        use crate::{AnchorMode, EncodeInput, FrseEncoder};

        let row_count = 100_000usize;
        let active_rows = 1_024usize;
        let mut validity = vec![0u8; row_count.div_ceil(8)];
        for i in 0..active_rows {
            validity[i / 8] |= 1u8 << (i % 8);
        }

        let dict_vals: Vec<Vec<u8>> = (0..16)
            .map(|k| format!("category-value-{k:02}-payload").into_bytes())
            .collect();
        let dict_refs: Vec<&[u8]> = (0..row_count)
            .map(|i| {
                if i < active_rows {
                    dict_vals[i % dict_vals.len()].as_slice()
                } else {
                    b""
                }
            })
            .collect();
        let mut enc = FrseEncoder::new();
        let dict_input = EncodeInput::slices(&dict_refs).with_validity(&validity);
        let dict_est = enc.estimate(dict_input).expect("estimate");
        let dict_buf = enc.encode(dict_input).expect("encode");
        assert_eq!(
            dict_buf.as_page().anchor_mode(),
            AnchorMode::WholeDictionary
        );
        let actual_dict = dict_buf.compressed_bytes() as u64;
        assert!(
            dict_est.estimated_bytes().abs_diff(actual_dict) * 5 <= actual_dict,
            "99% clustered-NULL WholeDictionary estimate {} B drifted >20% from actual {} B",
            dict_est.estimated_bytes(),
            actual_dict
        );

        let var_owned: Vec<Vec<u8>> = (0..active_rows)
            .map(|i| {
                let len = 16 + (i * 37) % 120;
                make_pseudo_random_bytes(len, (i as u64 + 1).wrapping_mul(GOLDEN_RATIO_64))
            })
            .collect();
        let var_refs: Vec<&[u8]> = (0..row_count)
            .map(|i| {
                if i < active_rows {
                    var_owned[i].as_slice()
                } else {
                    b""
                }
            })
            .collect();
        let var_input = EncodeInput::slices(&var_refs).with_validity(&validity);
        let var_est = enc.estimate(var_input).expect("estimate");
        let var_buf = enc.encode(var_input).expect("encode");
        let actual_var = var_buf.compressed_bytes() as u64;
        assert!(
            var_est.estimated_bytes().abs_diff(actual_var) * 5 <= actual_var,
            "99% clustered-NULL Direct estimate {} B drifted >20% from actual {} B",
            var_est.estimated_bytes(),
            actual_var
        );

        let fixed_sample = vec![36u32; 1024];
        let row_lens_est = wire_cost::estimate_indexed_packed_u32_slice_scaled_with_nulls(
            &fixed_sample,
            65_536,
            true,
            1024,
        );
        assert!(
            row_lens_est >= 8_000,
            "nullable fixed-length ROW_LENS estimate must not collapse to 5 B, got {row_lens_est}"
        );
    }

    #[test]
    fn whole_dictionary_estimate_matches_recursive_dict_page_and_rejects_oversized_dict() {
        use crate::{AnchorMode, EncodeInput, FrseEncoder};

        let docs: Vec<Vec<u8>> = (0..8usize)
            .map(|id| {
                let mut doc = format!("{{\"doc_id\":{id},\"items\":[");
                while doc.len() < 4_000 {
                    doc.push_str("{\"field\":\"repeated-json-value\",\"count\":42},");
                }
                doc.push_str("{\"done\":true}]}");
                doc.into_bytes()
            })
            .collect();
        let doc_refs: Vec<&[u8]> = (0..1_000usize)
            .map(|i| docs[i % docs.len()].as_slice())
            .collect();
        let mut enc = FrseEncoder::new();
        let doc_est = enc
            .estimate(EncodeInput::slices(&doc_refs))
            .expect("estimate");
        let doc_buf = enc.encode(EncodeInput::slices(&doc_refs)).expect("encode");
        assert_eq!(doc_buf.as_page().anchor_mode(), AnchorMode::WholeDictionary);
        let doc_actual = doc_buf.compressed_bytes() as u64;
        assert!(
            doc_est.estimated_bytes().abs_diff(doc_actual) * 4 <= doc_actual.max(256),
            "8-doc compressed WholeDictionary estimate {} B drifted >25% from actual {} B",
            doc_est.estimated_bytes(),
            doc_actual
        );

        let unique_10k: Vec<Vec<u8>> = (0..10_000usize)
            .map(|i| {
                let mut s = format!("KEY-{i:06}-").into_bytes();
                s.resize(2_048, b'a' + narrow::<u8, _>(i % 26));
                s
            })
            .collect();
        let big_dict_refs: Vec<&[u8]> = (0..20_000usize)
            .map(|i| unique_10k[i % 10_000].as_slice())
            .collect();
        let big_src = SliceRows::new(&big_dict_refs, None).expect("rows");
        let big_sample = AnchorSample::collect(&big_src);
        let plan = plan_block(
            &big_sample,
            &CodecConfig::default(),
            WholeDictionaryCandidate::Included,
        );
        assert_ne!(
            plan,
            BlockPlan::WholeDictionary,
            ">16 MiB unique WholeDictionary must be rejected by Tier-0 cap"
        );
    }

    #[test]
    fn sampled_bytes_zero_with_rare_tail_blob_skips_whole_dictionary_and_estimates_blob() {
        use crate::{EncodeInput, FrseEncoder, ResidualMode};

        let blob = make_pseudo_random_bytes(200 * 1024, 0xFACE_B00C_1122_3344u64);
        let mut refs: Vec<&[u8]> = vec![b""; 257];
        refs[256] = &blob;
        let src = SliceRows::new(&refs, None).expect("rows");
        let sample = AnchorSample::collect(&src);
        assert_eq!(sample.sampled_bytes, 0);
        let plan = plan_block(
            &sample,
            &CodecConfig::default(),
            WholeDictionaryCandidate::Included,
        );
        assert_eq!(
            plan,
            BlockPlan::Framed(FramedPlan::Direct { skip_symbol: false })
        );

        let mut enc = FrseEncoder::new();
        let est = enc.estimate(EncodeInput::slices(&refs)).expect("estimate");
        let buf = enc.encode(EncodeInput::slices(&refs)).expect("encode");
        assert_ne!(est.residual_mode(), ResidualMode::Empty);
        let actual = buf.compressed_bytes() as u64;
        assert!(
            est.estimated_bytes().abs_diff(actual) * 5 <= actual,
            "rare tail blob estimate {} B drifted >20% from actual {} B",
            est.estimated_bytes(),
            actual
        );
    }

    #[test]
    fn delta16_sorted_hex_with_constant_prefix_discovers_nibble16_not_bogus_skeleton() {
        use crate::{AnchorMode, EncodeInput, FrseEncoder, ResidualMode};

        let hex = b"0123456789abcdef";
        let mut h = 0x517C_C1B7_2722_0A95u64;
        let mut rows_owned: Vec<Vec<u8>> = (0..8_192usize)
            .map(|_| {
                let mut row = Vec::with_capacity(16);
                row.extend_from_slice(b"0000");
                for _ in 0..12 {
                    h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    row.push(hex[((h >> 56) & 15) as usize]);
                }
                row
            })
            .collect();
        rows_owned.sort_unstable();
        let refs: Vec<&[u8]> = rows_owned.iter().map(Vec::as_slice).collect();

        let mut enc = FrseEncoder::new();
        let full_est = enc.estimate(EncodeInput::slices(&refs)).expect("estimate");
        let full_buf = enc.encode(EncodeInput::slices(&refs)).expect("encode");
        assert_eq!(full_est.anchor_mode(), AnchorMode::Delta16);
        assert_eq!(
            full_est.residual_mode(),
            ResidualMode::Nibble16,
            "Delta16 estimate on stripped hex residuals must discover Nibble16, got {:?}",
            full_est.residual_mode()
        );
        let actual = full_buf.compressed_bytes() as u64;
        assert!(
            full_est.estimated_bytes().abs_diff(actual) * 5 <= actual,
            "sorted hex estimate {} B drifted >20% from actual {} B",
            full_est.estimated_bytes(),
            actual
        );
    }

    #[test]
    fn nullable_direct_symbol_estimate_accounts_for_nulls_in_residual_token_offsets() {
        use crate::{AnchorMode, EncodeInput, FrseEncoder, ResidualMode};

        let row_count = 32_768usize;
        let alpha = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/!@#$%^&*()_";
        let mut validity = vec![0u8; row_count.div_ceil(8)];
        let owned: Vec<Vec<u8>> = (0..row_count)
            .map(|i| {
                if i % 2 == 0 {
                    validity[i / 8] |= 1u8 << (i % 8);
                    let a = alpha[i % alpha.len()] as char;
                    let b = alpha[(i / alpha.len()) % alpha.len()] as char;
                    let c = alpha[(i / (alpha.len() * alpha.len())) % alpha.len()] as char;
                    format!(
                        "[{a}{b}{c}] the quick brown fox jumps over the lazy dog; event payload tag!"
                    )
                    .into_bytes()
                } else {
                    Vec::new()
                }
            })
            .collect();
        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let input = EncodeInput::slices(&refs).with_validity(&validity);
        let mut enc = FrseEncoder::new();
        let est = enc.estimate(input).expect("estimate");
        let buf = enc.encode(input).expect("encode");
        assert_eq!(buf.as_page().anchor_mode(), AnchorMode::Direct);
        assert_eq!(buf.as_page().residual_mode(), ResidualMode::Symbol);
        let actual = buf.compressed_bytes() as u64;
        assert!(
            est.estimated_bytes().abs_diff(actual) * 10 <= actual,
            "50%-NULL Direct+Symbol estimate {} B drifted >10% from actual {} B",
            est.estimated_bytes(),
            actual
        );
    }

    #[test]
    fn delta16_giant_rows_stay_bounded_in_strided_estimation() {
        use crate::{EncodeInput, FrseEncoder};

        let prefix = vec![b'P'; 256];
        let owned: Vec<Vec<u8>> = (0..32usize)
            .map(|i| {
                let mut row = Vec::with_capacity(1024 * 1024);
                row.extend_from_slice(&prefix);
                let tail = make_pseudo_random_bytes(
                    1024 * 1024 - 256,
                    (i as u64 + 1).wrapping_mul(GOLDEN_RATIO_64),
                );
                row.extend_from_slice(&tail);
                row
            })
            .collect();
        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let mut enc = FrseEncoder::new();
        let est = enc.estimate(EncodeInput::slices(&refs)).expect("estimate");
        assert!(
            est.estimated_bytes() >= 25 * 1024 * 1024,
            "32 MiB random giant rows estimate must stay realistic, got {} B",
            est.estimated_bytes()
        );
    }

    #[test]
    fn bimodal_short_and_long_rows_preserve_byte_proportional_estimate_and_training() {
        use crate::{EncodeInput, FrseEncoder};

        let row_count = 10_000usize;
        let blob_count = 100usize;
        let short_owned: Vec<Vec<u8>> = (0..row_count)
            .map(|i| format!("k_{i:06}").into_bytes())
            .collect();
        fn mix<'a>(short: &'a [Vec<u8>], blobs: &'a [Vec<u8>]) -> Vec<&'a [u8]> {
            short
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    if i % 100 == 0 {
                        blobs[i / 100].as_slice()
                    } else {
                        s.as_slice()
                    }
                })
                .collect()
        }

        let rand_blobs: Vec<Vec<u8>> = (0..blob_count)
            .map(|i| {
                make_pseudo_random_bytes(128 * 1024, (i as u64 + 11).wrapping_mul(GOLDEN_RATIO_64))
            })
            .collect();
        let rand_refs = mix(&short_owned, &rand_blobs);
        let mut enc = FrseEncoder::new();
        let rand_est = enc.estimate(EncodeInput::slices(&rand_refs)).expect("est");
        let rand_actual = enc
            .encode(EncodeInput::slices(&rand_refs))
            .expect("enc")
            .compressed_bytes() as u64;
        assert!(
            rand_est.estimated_bytes().abs_diff(rand_actual) * 10 <= rand_actual,
            "bimodal random estimate {} B drifted >10% from actual {} B",
            rand_est.estimated_bytes(),
            rand_actual
        );

        let json_blobs: Vec<Vec<u8>> = (0..blob_count)
            .map(|i| {
                let mut doc = format!("{{\"record_id\":{i:04},\"events\":[");
                for j in 0.. {
                    if doc.len() >= 64 * 1024 {
                        break;
                    }
                    doc.push_str(&format!(
                        "{{\"service\":\"checkout-api\",\"region\":\"us-east-1\",\"seq\":{}}},",
                        i * 1000 + j
                    ));
                }
                doc.push_str("{\"end\":true}]}");
                doc.into_bytes()
            })
            .collect();
        let json_refs = mix(&short_owned, &json_blobs);
        let json_raw: usize = json_refs.iter().map(|r| r.len()).sum();
        let json_est = enc.estimate(EncodeInput::slices(&json_refs)).expect("est");
        let json_actual = enc
            .encode(EncodeInput::slices(&json_refs))
            .expect("enc")
            .compressed_bytes() as u64;
        assert!(
            json_actual * 3 < json_raw as u64,
            "got {json_actual} / {json_raw}"
        );
        assert!(
            json_est.estimated_bytes().abs_diff(json_actual) * 5 <= json_actual,
            "bimodal JSON estimate {} B drifted >20% from actual {} B",
            json_est.estimated_bytes(),
            json_actual
        );
    }

    fn assert_estimate_accuracy(
        enc: &mut crate::FrseEncoder,
        rows: &[Vec<u8>],
        want_anchor: crate::AnchorMode,
        want_residual: Option<crate::ResidualMode>,
        max_pct: u64,
        label: &str,
    ) {
        let refs: Vec<&[u8]> = rows.iter().map(Vec::as_slice).collect();
        let est = enc
            .estimate(crate::EncodeInput::slices(&refs))
            .expect("estimate");
        let buf = enc
            .encode(crate::EncodeInput::slices(&refs))
            .expect("encode");
        assert_eq!(est.anchor_mode(), want_anchor, "{label} est anchor");
        assert_eq!(
            buf.as_page().anchor_mode(),
            want_anchor,
            "{label} actual anchor"
        );
        if let Some(res) = want_residual {
            assert_eq!(est.residual_mode(), res, "{label} est residual");
            assert_eq!(
                buf.as_page().residual_mode(),
                res,
                "{label} actual residual"
            );
        }
        let actual = buf.compressed_bytes() as u64;
        assert!(
            est.estimated_bytes().abs_diff(actual) * 100 <= actual * max_pct,
            "{label}: estimate {} drifted >{max_pct}% from actual {actual}",
            est.estimated_bytes()
        );
    }

    #[test]
    fn estimate_tracks_const_prefix() {
        use crate::{AnchorMode, FrseEncoder, ResidualMode};

        let mut enc = FrseEncoder::with_config(CodecConfig::default().with_whole_dictionary(false));
        let mut rng = 0x1357_2468_9ACE_BDF0u64;
        let mut next_hex = |len: usize| -> Vec<u8> {
            (0..len)
                .map(|_| {
                    rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    b"0123456789abcdef"[(rng >> 60) as usize]
                })
                .collect()
        };

        let cp_hex: Vec<Vec<u8>> = (0..4_096usize)
            .map(|_| [b"0x".as_slice(), &next_hex(64)].concat())
            .collect();
        assert_estimate_accuracy(
            &mut enc,
            &cp_hex,
            AnchorMode::Direct,
            Some(ResidualMode::Nibble16),
            5,
            "const_prefix+Nibble16",
        );
    }

    #[test]
    fn estimate_tracks_long_prefix_and_delta16() {
        use crate::{AnchorMode, FrseEncoder, ResidualMode};

        let mut enc = FrseEncoder::with_config(CodecConfig::default().with_whole_dictionary(false));
        let lp_prefixes = [
            "https://alpha-cluster.internal.org/v1/",
            "https://bravo-cluster.internal.org/v2/",
            "https://delta-cluster.internal.org/v3/",
            "https://omega-cluster.internal.org/v4/",
        ];
        let lp_rows: Vec<Vec<u8>> = (0..4_096usize)
            .map(|i| {
                format!(
                    "{}order_{:06}_region_{}_status_{}_ref_{:04}",
                    lp_prefixes[i % lp_prefixes.len()],
                    i * 17,
                    ["us-east", "eu-west", "ap-south"][i % 3],
                    ["ok", "retry", "pending", "failed"][i % 4],
                    (i * 31) % 997
                )
                .into_bytes()
            })
            .collect();
        assert_estimate_accuracy(
            &mut enc,
            &lp_rows,
            AnchorMode::Direct,
            Some(ResidualMode::Symbol),
            15,
            "Direct+LongPrefix+Symbol",
        );

        let kinds = ["events", "orders", "clickstream", "metrics", "audit-log"];
        let mut d16_rows: Vec<Vec<u8>> = (0..4_096usize)
            .map(|i| {
                format!(
                    "/var/warehouse/prod/tenant-{:03}/bucket-{:02}/{}-event-{i}-payload-ok",
                    i / 32,
                    (i / 8) % 16,
                    kinds[i % kinds.len()]
                )
                .into_bytes()
            })
            .collect();
        d16_rows.sort();
        assert_estimate_accuracy(
            &mut enc,
            &d16_rows,
            AnchorMode::Delta16,
            None,
            15,
            "Delta16+const_prefix",
        );
    }

    #[test]
    fn estimate_exact_const_prefix_raw_page_matches_encoded_bytes_exactly() {
        use crate::{EncodeInput, FrseEncoder};

        let mut enc = FrseEncoder::with_config(
            CodecConfig::default()
                .with_whole_dictionary(false)
                .with_checksum(false),
        );
        let rows: Vec<&[u8]> = vec![b"exact_shared_prefix_value"; 64];
        let est = enc.estimate(EncodeInput::slices(&rows)).expect("estimate");
        let buf = enc.encode(EncodeInput::slices(&rows)).expect("encode");
        assert_eq!(est.anchor_mode(), AnchorMode::Direct);
        assert_eq!(est.residual_mode(), ResidualMode::Raw);
        assert_eq!(buf.as_page().anchor_mode(), AnchorMode::Direct);
        assert_eq!(buf.as_page().residual_mode(), ResidualMode::Raw);
        assert_eq!(
            est.estimated_bytes(),
            buf.compressed_bytes() as u64,
            "exact const_prefix Raw page omits SLOT_RESIDUALS and must match estimate byte-for-byte"
        );

        let mut validity = [0xFFu8; 8];
        validity[0] = 0b1010_1010;
        let est_nulls = enc
            .estimate(EncodeInput::slices(&rows).with_validity(&validity))
            .expect("estimate with nulls");
        let buf_nulls = enc
            .encode(EncodeInput::slices(&rows).with_validity(&validity))
            .expect("encode with nulls");
        assert_eq!(est_nulls.anchor_mode(), AnchorMode::Direct);
        assert_eq!(est_nulls.residual_mode(), ResidualMode::Raw);
        assert_eq!(
            est_nulls.estimated_bytes(),
            buf_nulls.compressed_bytes() as u64,
            "exact const_prefix Raw page with NULLs must match estimate byte-for-byte"
        );
    }
}
