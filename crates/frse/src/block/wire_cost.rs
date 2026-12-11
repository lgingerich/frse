//! Single-source-of-truth v2 wire-length and scaled-estimate functions shared by all mode
//! selectors, residual encoders, and emitters.
//!
//! Every formula here mirrors the exact `FRSE` (`version = 1`) directory-indexed wire layout in
//! [`crate::block::layout`], [`crate::block::anchor_view`], [`crate::codecs::mini_block`], and
//! [`crate::util::indexed_packed`], and is locked by a byte-exact golden parity test against
//! [`crate::FrseBuf::compressed_bytes`].

use std::ops::RangeInclusive;

use super::AnchorMode;
use super::anchor_view::FRONT_CODE_GROUP_SIZE;
#[cfg(test)]
use super::layout::{CHECKSUM_BYTES, HEADER_AND_DIR_BYTES};
use crate::codecs::mini_block::{
    INDEXED_HEADER_BYTES as MINI_BLOCK_HEADER_BYTES, MINI_BLOCK_ROWS, packed_group_bytes,
    sparse_group_wire_len,
};
use crate::util::wire::{
    CountingSink, PACKED_GROUP_SIZE, WireSink, packed_group_wire_len, write_packed_group,
};
use crate::util::{f64_to_usize, u64_to_usize};

/// `IndexedPackedU32` mode tag byte + 4-byte constant value (`mode = 0`).
const INDEXED_PACKED_CONSTANT_BYTES: usize = 1 + size_of::<u32>();
/// `IndexedPackedU32` per-group directory entry: `(wire_offset: u32, cumulative_sum: u32)`.
const INDEXED_PACKED_DIR_ENTRY_BYTES: usize = 8;

/// Exact wire bytes of the fixed 80-byte header + 8-slot section directory.
#[cfg(test)]
#[inline]
#[must_use]
pub(crate) const fn header_and_dir_wire_len() -> usize {
    HEADER_AND_DIR_BYTES
}

/// Exact wire bytes of the optional trailing CRC32C checksum (`4` when enabled, `0` otherwise).
#[cfg(test)]
#[inline]
#[must_use]
pub(crate) const fn checksum_wire_len(has_checksum: bool) -> usize {
    if has_checksum { CHECKSUM_BYTES } else { 0 }
}

/// Exact wire bytes of `[0] VALIDITY` for a block with `row_count` rows and `null_count` NULLs.
///
/// Empty when `!store_validity`, when there are no NULLs, or when every row is NULL
/// (`FLAG_ALL_NULL` omits the bitmap).
#[cfg(test)]
#[inline]
#[must_use]
pub(crate) const fn validity_wire_len(
    row_count: usize,
    null_count: usize,
    store_validity: bool,
) -> usize {
    if store_validity && null_count > 0 && null_count < row_count {
        row_count.div_ceil(8)
    } else {
        0
    }
}

// ================================================================================================
// IndexedPackedU32 (v2 zero-copy directory-indexed 64-element FoR)
// ================================================================================================

/// Exact v2 [`IndexedPackedU32`](crate::util::indexed_packed::IndexedPackedU32) wire length for
/// `values` (zero heap allocations).
#[must_use]
pub(crate) fn indexed_packed_u32_wire_len(values: &[u32]) -> usize {
    let count = values.len();
    if count == 0 {
        return 0;
    }
    let first = values[0];
    if values.iter().all(|&v| v == first) {
        return INDEXED_PACKED_CONSTANT_BYTES;
    }
    let mut sink = CountingSink::default();
    if count <= PACKED_GROUP_SIZE {
        write_packed_group(values, &mut sink);
        return 1 + u64_to_usize(sink.written_bytes());
    }
    let group_count = count.div_ceil(PACKED_GROUP_SIZE);
    for chunk in values.chunks(PACKED_GROUP_SIZE) {
        write_packed_group(chunk, &mut sink);
    }
    1 + group_count * INDEXED_PACKED_DIR_ENTRY_BYTES + u64_to_usize(sink.written_bytes())
}

/// Exact v2 [`IndexedPackedU32`](crate::util::indexed_packed::IndexedPackedU32) wire length for
/// element lengths derived from monotonic prefix-sum `offsets` (`offsets.len() == count + 1`,
/// zero heap allocations).
#[must_use]
pub(crate) fn indexed_packed_u32_lens_wire_len(offsets: &[u32]) -> usize {
    assert!(
        !offsets.is_empty(),
        "prefix-sum offsets must contain at least offsets[0]"
    );
    let count = offsets.len() - 1;
    if count == 0 {
        return 0;
    }
    let first_len = offsets[1]
        .checked_sub(offsets[0])
        .expect("prefix-sum offsets must be monotonic");
    let mut all_equal = true;
    for pair in offsets[1..].windows(2) {
        let len = pair[1]
            .checked_sub(pair[0])
            .expect("prefix-sum offsets must be monotonic");
        if len != first_len {
            all_equal = false;
            break;
        }
    }
    if all_equal {
        return INDEXED_PACKED_CONSTANT_BYTES;
    }
    let mut group_buf = [0u32; PACKED_GROUP_SIZE];
    let mut sink = CountingSink::default();
    if count <= PACKED_GROUP_SIZE {
        for (dst, pair) in group_buf[..count].iter_mut().zip(offsets.windows(2)) {
            *dst = pair[1] - pair[0];
        }
        write_packed_group(&group_buf[..count], &mut sink);
        return 1 + u64_to_usize(sink.written_bytes());
    }
    let group_count = count.div_ceil(PACKED_GROUP_SIZE);
    for group_index in 0..group_count {
        let start = group_index * PACKED_GROUP_SIZE;
        let end = (start + PACKED_GROUP_SIZE).min(count);
        let group_len = end - start;
        for (dst, pair) in group_buf[..group_len]
            .iter_mut()
            .zip(offsets[start..=end].windows(2))
        {
            *dst = pair[1]
                .checked_sub(pair[0])
                .expect("prefix-sum offsets must be monotonic");
        }
        write_packed_group(&group_buf[..group_len], &mut sink);
    }
    1 + group_count * INDEXED_PACKED_DIR_ENTRY_BYTES + u64_to_usize(sink.written_bytes())
}

/// Scaled v2 `IndexedPackedU32` wire-length estimate for `full_count` values extrapolating from
/// `sample_values`. Returns the exact byte length when `sample_values.len() == full_count`.
#[must_use]
pub(crate) fn estimate_indexed_packed_u32_slice_scaled(
    sample_values: &[u32],
    full_count: usize,
) -> usize {
    if full_count == 0 {
        return 0;
    }
    if sample_values.is_empty() {
        return INDEXED_PACKED_CONSTANT_BYTES;
    }
    if sample_values.len() == full_count {
        return indexed_packed_u32_wire_len(sample_values);
    }
    let first = sample_values[0];
    if sample_values.iter().all(|&v| v == first) {
        return INDEXED_PACKED_CONSTANT_BYTES;
    }
    let mut sink = CountingSink::default();
    for chunk in sample_values.chunks(PACKED_GROUP_SIZE) {
        write_packed_group(chunk, &mut sink);
    }
    let scaled_groups = f64_to_usize(
        ((sink.written_bytes() as f64) * (full_count as f64) / (sample_values.len() as f64)).ceil(),
    );
    if full_count <= PACKED_GROUP_SIZE {
        1 + scaled_groups
    } else {
        let full_groups = full_count.div_ceil(PACKED_GROUP_SIZE);
        1 + full_groups * INDEXED_PACKED_DIR_ENTRY_BYTES + scaled_groups
    }
}

/// Scaled v2 `IndexedPackedU32` wire-length estimate for `full_count` lengths extrapolating from
/// sample prefix-sum `sample_offsets`. Returns the exact byte length when
/// `sample_offsets.len() == full_count + 1`.
#[must_use]
pub(crate) fn estimate_indexed_packed_u32_lens_scaled(
    sample_offsets: &[u32],
    full_count: usize,
) -> usize {
    if full_count == 0 {
        return 0;
    }
    let sample_count = sample_offsets.len().saturating_sub(1);
    if sample_count == 0 {
        return INDEXED_PACKED_CONSTANT_BYTES;
    }
    if sample_count == full_count {
        return indexed_packed_u32_lens_wire_len(sample_offsets);
    }
    let first_len = sample_offsets[1]
        .checked_sub(sample_offsets[0])
        .expect("prefix-sum offsets must be monotonic");
    if sample_offsets[1..]
        .windows(2)
        .all(|pair| pair[1] - pair[0] == first_len)
    {
        return INDEXED_PACKED_CONSTANT_BYTES;
    }
    let mut group_buf = [0u32; PACKED_GROUP_SIZE];
    let mut sink = CountingSink::default();
    let sample_groups = sample_count.div_ceil(PACKED_GROUP_SIZE);
    for group_index in 0..sample_groups {
        let start = group_index * PACKED_GROUP_SIZE;
        let end = (start + PACKED_GROUP_SIZE).min(sample_count);
        let group_len = end - start;
        for (dst, pair) in group_buf[..group_len]
            .iter_mut()
            .zip(sample_offsets[start..=end].windows(2))
        {
            *dst = pair[1] - pair[0];
        }
        write_packed_group(&group_buf[..group_len], &mut sink);
    }
    let scaled_groups = f64_to_usize(
        ((sink.written_bytes() as f64) * (full_count as f64) / (sample_count as f64)).ceil(),
    );
    if full_count <= PACKED_GROUP_SIZE {
        1 + scaled_groups
    } else {
        let full_groups = full_count.div_ceil(PACKED_GROUP_SIZE);
        1 + full_groups * INDEXED_PACKED_DIR_ENTRY_BYTES + scaled_groups
    }
}

/// Upper-bound v2 `IndexedPackedU32` wire length for `count` values bounded by `values`.
#[must_use]
pub(crate) const fn estimate_indexed_packed_u32_range(
    count: usize,
    values: RangeInclusive<u32>,
) -> usize {
    if count == 0 {
        return 0;
    }
    if *values.start() == *values.end() {
        return INDEXED_PACKED_CONSTANT_BYTES;
    }
    let full_groups = count / PACKED_GROUP_SIZE;
    let tail_len = count % PACKED_GROUP_SIZE;
    let full_bytes = if full_groups > 0 {
        full_groups * packed_group_wire_len(PACKED_GROUP_SIZE, *values.start()..=*values.end())
    } else {
        0
    };
    let tail_bytes = if tail_len > 0 {
        packed_group_wire_len(tail_len, values)
    } else {
        0
    };
    let group_bytes = full_bytes + tail_bytes;
    if count <= PACKED_GROUP_SIZE {
        1 + group_bytes
    } else {
        let total_groups = count.div_ceil(PACKED_GROUP_SIZE);
        1 + total_groups * INDEXED_PACKED_DIR_ENTRY_BYTES + group_bytes
    }
}

// ================================================================================================
// MiniBlockIds (v2 inline-sparse indexed layout)
// ================================================================================================

/// Exact v2 `MiniBlockIds` wire length (`4 + 8 * G + packed_bytes`, where each Sparse group
/// stores its 8-byte `u64` exception mask inline inside `packed_bytes`).
#[cfg(test)]
#[inline]
#[must_use]
pub(crate) const fn mini_block_ids_wire_len(row_count: usize, packed_data_len: usize) -> usize {
    let group_count = row_count.div_ceil(MINI_BLOCK_ROWS);
    MINI_BLOCK_HEADER_BYTES + group_count * (2 * size_of::<u32>()) + packed_data_len
}

/// Scaled v2 `MiniBlockIds` wire estimate for `WholeDictionary` pre-filtering.
#[must_use]
pub(crate) fn estimate_mini_block_ids_wire(
    row_count: usize,
    bit_width: usize,
    constant_fraction: f64,
    chunk_exception_rates: &[f32],
) -> usize {
    let group_count = row_count.div_ceil(MINI_BLOCK_ROWS);
    let fixed_dir = MINI_BLOCK_HEADER_BYTES + group_count * (2 * size_of::<u32>());
    if bit_width == 0 || group_count == 0 {
        return fixed_dir;
    }
    let dense_group_bytes = packed_group_bytes(MINI_BLOCK_ROWS, bit_width);
    let nonconstant_bytes_average = if chunk_exception_rates.is_empty() {
        dense_group_bytes as f64
    } else {
        let mut sum_bytes = 0.0f64;
        for &exception_rate in chunk_exception_rates {
            let exception_count = f64_to_usize(
                ((MINI_BLOCK_ROWS as f64) * f64::from(exception_rate))
                    .round()
                    .clamp(1.0, (MINI_BLOCK_ROWS - 1) as f64),
            );
            let sparse_bytes = sparse_group_wire_len(exception_count, bit_width);
            sum_bytes += dense_group_bytes.min(sparse_bytes) as f64;
        }
        sum_bytes / (chunk_exception_rates.len() as f64)
    };
    let packed_estimate = f64_to_usize(
        ((group_count as f64) * (1.0 - constant_fraction) * nonconstant_bytes_average).round(),
    );
    fixed_dir + packed_estimate
}

// ================================================================================================
// AnchorTable layouts (all 4 AnchorEncoding variants)
// ================================================================================================

/// Exact v2 `Flat` (`00`) anchor section wire length:
/// `n_anchors (4) + offsets ((n_anchors + 1) * 4) + data_bytes`.
#[inline]
#[must_use]
pub(crate) const fn flat_anchors_wire_len(n_anchors: usize, data_bytes: usize) -> usize {
    size_of::<u32>() + (n_anchors + 1) * size_of::<u32>() + data_bytes
}

/// Exact v2 `FrontCoded16` (`01`) anchor section wire length:
/// `n_anchors (4) + group_offsets ((ceil(n_anchors / 16) + 1) * 4) + fc_payload_bytes`.
#[inline]
#[must_use]
pub(crate) const fn front_coded16_anchors_wire_len(
    n_anchors: usize,
    fc_payload_bytes: usize,
) -> usize {
    let n_groups = n_anchors.div_ceil(FRONT_CODE_GROUP_SIZE);
    size_of::<u32>() + (n_groups + 1) * size_of::<u32>() + fc_payload_bytes
}

/// Exact v2 `SymbolFlat` (`10`) anchor section wire length:
/// `n_anchors (4) + tok_counts_wire_len (4) + tok_counts_wire + symbol_stream_bytes`.
#[inline]
#[must_use]
pub(crate) const fn symbol_flat_anchors_wire_len(
    tok_counts_wire_len: usize,
    symbol_stream_bytes: usize,
) -> usize {
    size_of::<u32>() + size_of::<u32>() + tok_counts_wire_len + symbol_stream_bytes
}

/// Exact v2 `FrontCodedSymbol16` (`11`) anchor section wire length:
/// `n_anchors (4) + total_materialized_bytes (4) + quarter_fc_bytes (16)
/// + group_token_offsets ((ceil(n_anchors / 16) + 1) * 4) + symbol_stream_bytes`.
#[inline]
#[must_use]
pub(crate) const fn front_coded_symbol16_anchors_wire_len(
    n_anchors: usize,
    symbol_stream_bytes: usize,
) -> usize {
    let n_groups = n_anchors.div_ceil(FRONT_CODE_GROUP_SIZE);
    size_of::<u32>()
        + size_of::<u32>()
        + 4 * size_of::<u32>()
        + (n_groups + 1) * size_of::<u32>()
        + symbol_stream_bytes
}

// ================================================================================================
// Stage 2 Residuals (Radix, Raw, Symbol)
// ================================================================================================

/// Exact wire bytes of the per-group `u32` offset directory (`4 * ceil(row_count / 64)`)
/// stored at the start of `[7] RESIDUALS` for `Radix` modes and `PrefixDictionary + Raw`.
#[inline]
#[must_use]
pub(crate) const fn group_offsets_wire_len(row_count: usize) -> usize {
    row_count.div_ceil(PACKED_GROUP_SIZE) * size_of::<u32>()
}

/// Exact wire bytes of a `Radix` residual across `[2] RADIX_META`, `[6] EXCEPTIONS`, and
/// `[7] RESIDUALS`: `meta_bytes + 4 * G + packed_payload_bytes + exception_wire_bytes`.
#[inline]
#[must_use]
pub(crate) const fn radix_residual_wire_len(
    row_count: usize,
    meta_bytes: usize,
    packed_payload_bytes: usize,
    exception_wire_bytes: usize,
) -> usize {
    meta_bytes + group_offsets_wire_len(row_count) + packed_payload_bytes + exception_wire_bytes
}

/// Exact wire bytes of `[7] RESIDUALS` for `ResidualMode::Raw`:
/// `4 * G + total_residual_bytes` under `PrefixDictionary`, else `total_residual_bytes`.
#[inline]
#[must_use]
pub(crate) const fn raw_residual_wire_len(
    anchor_mode: AnchorMode,
    row_count: usize,
    total_residual_bytes: usize,
) -> usize {
    if matches!(anchor_mode, AnchorMode::PrefixDictionary) {
        group_offsets_wire_len(row_count) + total_residual_bytes
    } else {
        total_residual_bytes
    }
}

/// Exact wire bytes of `[7] RESIDUALS` for `ResidualMode::Symbol`:
/// `stream_len (4) + stream_bytes + tok_counts_wire_len`.
#[inline]
#[must_use]
pub(crate) const fn symbol_residual_section_wire_len(
    stream_bytes: usize,
    tok_counts_wire_len: usize,
) -> usize {
    size_of::<u32>() + stream_bytes + tok_counts_wire_len
}

/// Exact wire bytes of a `Symbol` residual across `[1] SYMBOL_TABLE` + `[7] RESIDUALS`:
/// `symbol_table_wire_len + 4 + stream_bytes + tok_counts_wire_len`.
#[inline]
#[must_use]
pub(crate) const fn symbol_residual_total_wire_len(
    symbol_table_wire_len: usize,
    stream_bytes: usize,
    tok_counts_wire_len: usize,
) -> usize {
    symbol_table_wire_len + symbol_residual_section_wire_len(stream_bytes, tok_counts_wire_len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::layout::{
        AnchorEncoding, PrefixLayout, ResidualLayout, SLOT_ANCHOR_TABLE, SLOT_AUX_IDS,
        SLOT_EXCEPTIONS, SLOT_RADIX_META, SLOT_RESIDUALS, SLOT_ROW_LENS, SLOT_SYMBOL_TABLE,
        SLOT_VALIDITY, ValidatedLayout,
    };
    use crate::block::{EncodeInput, FrseCodec};
    use crate::config::CodecConfig;

    fn expected_anchor_section_len(anchor_bytes: &[u8], encoding: AnchorEncoding) -> usize {
        let n_anchors = u32::from_le_bytes([
            anchor_bytes[0],
            anchor_bytes[1],
            anchor_bytes[2],
            anchor_bytes[3],
        ]) as usize;
        match encoding {
            AnchorEncoding::Flat => {
                let data_off = 4 + (n_anchors + 1) * 4;
                flat_anchors_wire_len(n_anchors, anchor_bytes.len() - data_off)
            }
            AnchorEncoding::FrontCoded16 => {
                let n_groups = n_anchors.div_ceil(FRONT_CODE_GROUP_SIZE);
                let data_off = 4 + (n_groups + 1) * 4;
                front_coded16_anchors_wire_len(n_anchors, anchor_bytes.len() - data_off)
            }
            AnchorEncoding::SymbolFlat => {
                let tok_len = u32::from_le_bytes([
                    anchor_bytes[4],
                    anchor_bytes[5],
                    anchor_bytes[6],
                    anchor_bytes[7],
                ]) as usize;
                symbol_flat_anchors_wire_len(tok_len, anchor_bytes.len() - (8 + tok_len))
            }
            AnchorEncoding::FrontCodedSymbol16 => {
                let n_groups = n_anchors.div_ceil(FRONT_CODE_GROUP_SIZE);
                let stream_off = 24 + (n_groups + 1) * 4;
                front_coded_symbol16_anchors_wire_len(n_anchors, anchor_bytes.len() - stream_off)
            }
        }
    }

    fn expected_framed_residual_len(
        bytes: &[u8],
        anchor_mode: AnchorMode,
        row_count: usize,
        residuals: ResidualLayout,
        prefix_paid_symbol_table: bool,
        label: &str,
    ) -> usize {
        match residuals {
            ResidualLayout::Empty => 0,
            ResidualLayout::Raw { payload } => {
                let raw_bytes = payload.len as usize;
                let payload_only = if anchor_mode == AnchorMode::PrefixDictionary {
                    raw_bytes - group_offsets_wire_len(row_count)
                } else {
                    raw_bytes
                };
                let expected = raw_residual_wire_len(anchor_mode, row_count, payload_only);
                assert_eq!(read_slot(bytes, SLOT_RESIDUALS), expected, "{label}: Raw");
                expected
            }
            ResidualLayout::Symbol {
                symbol_table,
                payload,
            } => {
                let res_bytes = payload.slice(bytes);
                let stream_len =
                    u32::from_le_bytes([res_bytes[0], res_bytes[1], res_bytes[2], res_bytes[3]])
                        as usize;
                let tok_len = res_bytes.len() - (4 + stream_len);
                let expected_res = symbol_residual_section_wire_len(stream_len, tok_len);
                assert_eq!(
                    read_slot(bytes, SLOT_RESIDUALS),
                    expected_res,
                    "{label}: Symbol SLOT_RESIDUALS"
                );
                let expected_total =
                    symbol_residual_total_wire_len(symbol_table.len as usize, stream_len, tok_len);
                assert_eq!(
                    read_slot(bytes, SLOT_SYMBOL_TABLE) + read_slot(bytes, SLOT_RESIDUALS),
                    expected_total,
                    "{label}: Symbol total"
                );
                if prefix_paid_symbol_table {
                    expected_res
                } else {
                    expected_total
                }
            }
            ResidualLayout::Radix {
                meta,
                exceptions,
                payload,
                ..
            } => {
                let meta_len = meta.len as usize;
                let exc_len = exceptions.map_or(0, |s| s.len as usize);
                let packed_len = payload.len as usize - group_offsets_wire_len(row_count);
                let expected = radix_residual_wire_len(row_count, meta_len, packed_len, exc_len);
                assert_eq!(
                    read_slot(bytes, SLOT_RADIX_META)
                        + read_slot(bytes, SLOT_EXCEPTIONS)
                        + read_slot(bytes, SLOT_RESIDUALS),
                    expected,
                    "{label}: Radix total"
                );
                expected
            }
        }
    }

    fn assert_framed_body_parity(
        page: crate::FrsePage<'_>,
        hdr: crate::block::layout::BlockHeader,
        prefix: Option<PrefixLayout>,
        row_lens: crate::block::layout::SectionSpan,
        residuals: ResidualLayout,
        label: &str,
    ) -> usize {
        let bytes = page.bytes;
        let row_count = page.row_count() as usize;
        let (mut decoded, mut decoded_offs) = (Vec::new(), Vec::new());
        page.decode().all(&mut decoded, &mut decoded_offs);
        let expected_row_lens = indexed_packed_u32_lens_wire_len(&decoded_offs);
        assert_eq!(row_lens.len as usize, expected_row_lens, "{label}: lens");
        assert_eq!(
            read_slot(bytes, SLOT_ROW_LENS),
            expected_row_lens,
            "{label}: lens dir"
        );
        let mut total = expected_row_lens;

        let mut prefix_paid_symbol_table = false;
        if let Some(p) = prefix {
            let (anchors_span, aux_len, sym_span) = match p {
                PrefixLayout::Stride8Prefix {
                    anchors,
                    prefix_lens,
                    symbol_table,
                } => (anchors, prefix_lens.len as usize, symbol_table),
                PrefixLayout::PrefixDictionary {
                    anchors,
                    row_anchors,
                } => {
                    assert_eq!(row_anchors.len as usize, row_count, "{label}: row_anchors");
                    (anchors, row_anchors.len as usize, None)
                }
            };
            let anchor_len =
                expected_anchor_section_len(anchors_span.slice(bytes), hdr.anchor_encoding());
            assert_eq!(
                read_slot(bytes, SLOT_ANCHOR_TABLE),
                anchor_len,
                "{label}: framed anchors"
            );
            total += anchor_len + aux_len;
            if let Some(sym) = sym_span {
                total += sym.len as usize;
                prefix_paid_symbol_table = true;
            }
        }
        total
            + expected_framed_residual_len(
                bytes,
                hdr.anchor_mode,
                row_count,
                residuals,
                prefix_paid_symbol_table,
                label,
            )
    }

    /// Reconstruct the exact total wire byte count of any encoded `FrseBuf` using ONLY
    /// `wire_cost::*` formulas over its parsed layout/sections, and assert byte-for-byte parity
    /// with `buf.compressed_bytes()`.
    fn assert_wire_cost_parity(buf: &crate::FrseBuf<Vec<u8>>, label: &str) {
        let page = buf.as_page();
        let bytes = buf.as_bytes();
        let row_count = page.row_count() as usize;
        let (hdr, validity_span) = match page.layout {
            ValidatedLayout::WholeDictionary {
                header, validity, ..
            }
            | ValidatedLayout::Framed {
                header, validity, ..
            } => (header, validity),
        };
        let has_validity_section = validity_span.is_some();
        let null_count = if page.all_null() {
            row_count
        } else {
            usize::from(has_validity_section)
        };
        let expected_validity = validity_wire_len(row_count, null_count, has_validity_section);
        assert_eq!(
            read_slot(bytes, SLOT_VALIDITY),
            expected_validity,
            "{label}: SLOT_VALIDITY"
        );
        let mut total =
            header_and_dir_wire_len() + checksum_wire_len(hdr.has_checksum()) + expected_validity;

        match page.layout {
            ValidatedLayout::WholeDictionary {
                symbol_table,
                anchors,
                ids,
                ..
            } => {
                let sym_len = symbol_table.map_or(0, |s| s.len as usize);
                assert_eq!(read_slot(bytes, SLOT_SYMBOL_TABLE), sym_len, "{label}: sym");
                let anchor_len =
                    expected_anchor_section_len(anchors.slice(bytes), hdr.anchor_encoding());
                assert_eq!(
                    read_slot(bytes, SLOT_ANCHOR_TABLE),
                    anchor_len,
                    "{label}: anchors"
                );
                let ids_bytes = ids.slice(bytes);
                let group_count = row_count.div_ceil(MINI_BLOCK_ROWS);
                let packed_len = ids_bytes.len() - (MINI_BLOCK_HEADER_BYTES + group_count * 8);
                let ids_len = mini_block_ids_wire_len(row_count, packed_len);
                assert_eq!(read_slot(bytes, SLOT_AUX_IDS), ids_len, "{label}: ids");
                total += sym_len + anchor_len + ids_len;
            }
            ValidatedLayout::Framed {
                prefix,
                row_lens,
                residuals,
                ..
            } => {
                total += assert_framed_body_parity(page, hdr, prefix, row_lens, residuals, label);
            }
        }

        assert_eq!(
            total,
            buf.compressed_bytes(),
            "{label}: total wire_cost != compressed_bytes()"
        );
    }

    fn read_slot(bytes: &[u8], slot: usize) -> usize {
        let base = 16 + slot * 8;
        u32::from_le_bytes([
            bytes[base + 4],
            bytes[base + 5],
            bytes[base + 6],
            bytes[base + 7],
        ]) as usize
    }

    fn lcg_next(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        *state
    }

    #[derive(Default)]
    struct ModeCoverage {
        anchor_bits: u8,
        residual_bits: u8,
    }

    impl ModeCoverage {
        fn check(&mut self, buf: &crate::FrseBuf<Vec<u8>>, label: &str) {
            assert_wire_cost_parity(buf, label);
            let page = buf.as_page();
            self.anchor_bits |= 1u8 << (page.anchor_mode() as u8);
            self.residual_bits |= 1u8 << (page.residual_mode() as u8);
        }
    }

    fn check_radix_workloads(cov: &mut ModeCoverage, rng: &mut u64) {
        const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let no_wd = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false));

        let uuid_rows: Vec<Vec<u8>> = (0..512u16)
            .map(|i| {
                let a = u32::from(i).wrapping_mul(2_654_435_761);
                let b = i.wrapping_mul(40_503);
                let c = i.wrapping_mul(17_389) | 0x4000;
                let d = i.wrapping_mul(9_973) | 0x8000;
                let e = u64::from(i).wrapping_mul(0x9e37_79b9_7f4a_7c15) & 0x0000_ffff_ffff_ffff;
                format!("{a:08x}-{b:04x}-{c:04x}-{d:04x}-{e:012x}").into_bytes()
            })
            .collect();
        let uuid_refs: Vec<&[u8]> = uuid_rows.iter().map(Vec::as_slice).collect();
        let mut uuid_val = vec![0xFFu8; 512usize.div_ceil(8)];
        for i in (0..512).step_by(7) {
            uuid_val[i >> 3] &= !(1u8 << (i & 7));
        }
        for store_validity in [true, false] {
            let codec = FrseCodec::with_config(
                CodecConfig::default()
                    .with_whole_dictionary(false)
                    .with_store_validity(store_validity),
            );
            cov.check(
                &codec
                    .encode_with(EncodeInput::slices(&uuid_refs).with_validity(&uuid_val))
                    .expect("uuid"),
                "direct_skeleton",
            );
        }

        let hex_rows: Vec<Vec<u8>> = (0..512)
            .map(|i| {
                (0..(16 + (i % 17)))
                    .map(|_| b"0123456789abcdef"[((lcg_next(rng) >> 60) as usize) & 15])
                    .collect()
            })
            .collect();
        let hex_refs: Vec<&[u8]> = hex_rows.iter().map(Vec::as_slice).collect();
        cov.check(&no_wd.encode(&hex_refs).expect("nibble16"), "nibble16");

        let b64_rows: Vec<Vec<u8>> = (0..512)
            .map(|_| {
                (0..24)
                    .map(|_| B64[((lcg_next(rng) >> 58) as usize) & 63])
                    .collect()
            })
            .collect();
        let b64_refs: Vec<&[u8]> = b64_rows.iter().map(Vec::as_slice).collect();
        cov.check(&no_wd.encode(&b64_refs).expect("radix64"), "radix64");
    }

    fn check_prefix_workloads(cov: &mut ModeCoverage, rng: &mut u64) {
        const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let no_wd = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false));

        let mut stride8_rows: Vec<Vec<u8>> = (0..512u32)
            .map(|i| {
                let mut tail = [0u8; 16];
                for b in &mut tail {
                    *b = b"0123456789abcdef"[((lcg_next(rng) >> 60) as usize) & 15];
                }
                let g = i / 8;
                let h = g.wrapping_mul(0x9e37_79b9);
                format!(
                    "/var/lib/warehouse/tenant-{g:04}-org-{h:08x}/segment-2026-{g:04}/{}",
                    std::str::from_utf8(&tail).expect("ascii")
                )
                .into_bytes()
            })
            .collect();
        stride8_rows.sort();
        let stride8_refs: Vec<&[u8]> = stride8_rows.iter().map(Vec::as_slice).collect();
        cov.check(&no_wd.encode(&stride8_refs).expect("stride8"), "stride8");

        let prefixes = [
            "https://storage.googleapis.com/prod-analytics-bucket-us-central1/",
            "https://s3.us-west-2.amazonaws.com/telemetry-raw-events-archive/",
            "https://blob.core.windows.net/enterprise-datalake-bronze-ingest/",
            "https://r2.cloudflarestorage.com/global-edge-logs-parquets-v2/",
        ];
        let pdict_rows: Vec<Vec<u8>> = (0..512)
            .map(|i| {
                let mut tail = [0u8; 20];
                for b in &mut tail {
                    *b = B64[((lcg_next(rng) >> 58) as usize) & 63];
                }
                format!(
                    "{}{}",
                    prefixes[(i * 7 + 3) % prefixes.len()],
                    std::str::from_utf8(&tail).expect("ascii")
                )
                .into_bytes()
            })
            .collect();
        let pdict_refs: Vec<&[u8]> = pdict_rows.iter().map(Vec::as_slice).collect();
        cov.check(&no_wd.encode(&pdict_refs).expect("pdict"), "prefix_dict");
    }

    fn check_whole_dict_and_direct_workloads(cov: &mut ModeCoverage, rng: &mut u64) {
        let small_dict: Vec<&[u8]> = (0..200)
            .map(|i| {
                if i % 2 == 0 {
                    &b"alpha"[..]
                } else {
                    &b"beta"[..]
                }
            })
            .collect();
        cov.check(
            &FrseCodec::default()
                .encode(&small_dict)
                .expect("small_dict"),
            "whole_dict_small",
        );

        let sorted_urls: Vec<Vec<u8>> = (0..600)
            .map(|i| {
                format!(
                    "https://cdn.example.com/assets/v2/catalog/item-{:04}-thumb.webp",
                    i % 120
                )
                .into_bytes()
            })
            .collect();
        let url_refs: Vec<&[u8]> = sorted_urls.iter().map(Vec::as_slice).collect();
        cov.check(
            &FrseCodec::with_config(CodecConfig::default().with_checksum(true))
                .encode(&url_refs)
                .expect("whole_dict_urls"),
            "whole_dict_urls",
        );

        let no_wd = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false));
        let random_rows: Vec<Vec<u8>> = (0..256)
            .map(|_| (0..32).map(|_| (lcg_next(rng) >> 56) as u8).collect())
            .collect();
        let rand_refs: Vec<&[u8]> = random_rows.iter().map(Vec::as_slice).collect();
        cov.check(&no_wd.encode(&rand_refs).expect("raw"), "direct_raw");

        let log_rows: Vec<Vec<u8>> = (0..512u32)
            .map(|i| {
                format!(
                    "INFO service=checkout region=us-east-{} trace={:08x} latency_ms={} status=200",
                    i % 7,
                    i.wrapping_mul(2_654_435_761),
                    (i * 13) % 999
                )
                .into_bytes()
            })
            .collect();
        let log_refs: Vec<&[u8]> = log_rows.iter().map(Vec::as_slice).collect();
        cov.check(&no_wd.encode(&log_refs).expect("symbol"), "direct_symbol");
    }

    #[test]
    fn golden_wire_cost_parity_across_all_modes_and_nullability() {
        let mut cov = ModeCoverage::default();
        let mut rng = 0x1234_5678_9abc_def0u64;

        for checksum in [false, true] {
            for store_validity in [true, false] {
                let codec = FrseCodec::with_config(
                    CodecConfig::default()
                        .with_checksum(checksum)
                        .with_store_validity(store_validity),
                );
                let empty: &[&[u8]] = &[];
                cov.check(&codec.encode(empty).expect("empty"), "empty");
                let all_null_rows: Vec<&[u8]> = vec![b""; 130];
                let all_null_val = vec![0u8; 130usize.div_ceil(8)];
                cov.check(
                    &codec
                        .encode_with(
                            EncodeInput::slices(&all_null_rows).with_validity(&all_null_val),
                        )
                        .expect("all_null"),
                    "all_null",
                );
            }
        }

        check_whole_dict_and_direct_workloads(&mut cov, &mut rng);
        check_radix_workloads(&mut cov, &mut rng);
        check_prefix_workloads(&mut cov, &mut rng);

        assert_eq!(cov.anchor_bits, 0b1111, "all 4 AnchorModes covered");
        assert_eq!(cov.residual_bits, 0b11_1111, "all 6 ResidualModes covered");
    }
}
