//! Single-source-of-truth wire-length and scaled-estimate functions shared by all mode
//! selectors, residual encoders, and emitters.
//!
//! Every formula here mirrors the exact compact `16 + 4*k` `FRSE` (`version = 1`) wire layout in
//! [`crate::page::layout`], [`crate::codecs::mini_block`], and [`crate::util::indexed_packed`],
//! and is locked by a byte-exact golden parity test against [`crate::FrseBuf::compressed_bytes`].

use std::ops::RangeInclusive;

#[cfg(test)]
use crate::codecs::mini_block::MINI_CONST_U16_MAX_DICT;
use crate::codecs::mini_block::{
    INDEXED_HEADER_BYTES as MINI_BLOCK_HEADER_BYTES, MINI_BLOCK_ROWS, packed_group_bytes,
    sparse_group_wire_len,
};
use crate::config::CodecConfig;
use crate::page::layout::{
    AnchorMode, CHECKSUM_BYTES, DELTA16_GROUP_SIZE, ResidualMode, header_and_dir_bytes,
};
use crate::util::bytes::lcp_len;
use crate::util::wire::{
    CountingSink, PACKED_GROUP_SIZE, PackedLens, PackedValues, WireSink, packed_group_wire_len,
    write_packed_group,
};
use crate::util::{f64_to_usize, u64_to_usize};

/// `IndexedPackedU32` mode tag byte + 4-byte constant value (`mode = 0`).
const INDEXED_PACKED_CONSTANT_BYTES: usize = 1 + size_of::<u32>();
/// `IndexedPackedU32` per-group directory entry: `(wire_offset: u32, cumulative_sum: u32)`.
const INDEXED_PACKED_DIR_ENTRY_BYTES: usize = 8;

/// Fewest dictionary bytes worth attempting compressed framed encoding on `WholeDictionary`'s
/// embedded `dict_page` instead of zero-copy `Direct + Raw`.
pub(super) const COMPACT_ANCHOR_MIN_BYTES: usize = 512;

/// Blocks below this estimated uncompressed byte volume cap `SymbolTable::train` rounds to 2 via
/// [`effective_block_config`].
pub(super) const SMALL_BLOCK_BYTES_MAX: usize = 16 * 1024;

/// Cap symbol training rounds to 2 on blocks below [`SMALL_BLOCK_BYTES_MAX`] so small blocks do
/// not spend multi-round training overhead on tiny inputs.
#[inline]
#[must_use]
pub(super) fn effective_block_config(
    config: &CodecConfig,
    estimated_raw_bytes: usize,
) -> CodecConfig {
    if estimated_raw_bytes < SMALL_BLOCK_BYTES_MAX && config.train_rounds() > 2 {
        config.with_probe_limits(config.symbols_max(), 2)
    } else {
        *config
    }
}

/// Extrapolate a sampled byte count to the full block: `bytes * scale`, rounded to the nearest
/// byte.
#[inline]
#[must_use]
pub(super) fn scale_bytes(bytes: usize, scale: f64) -> usize {
    f64_to_usize(((bytes as f64) * scale).round())
}

/// Exact wire bytes of the compact `16 + 4*k` header + section directory for `section_count`
/// present sections.
#[inline]
#[must_use]
pub(super) const fn header_and_dir_wire_len(section_count: usize) -> usize {
    header_and_dir_bytes(section_count)
}

/// Number of present directory slots in a `WholeDictionary` wrapper block (`2` without partial
/// validity bitmap, `3` with it).
#[inline]
#[must_use]
pub(super) const fn whole_dict_section_count(has_validity_section: bool) -> usize {
    2 + (has_validity_section as usize)
}

/// Exact wire bytes of an uncompressed zero-copy `Direct + Raw`/`Empty` embedded `dict_page`
/// (`FLAG_SORTED_UNIQUE`, no validity bitmap, no checksum).
#[inline]
#[must_use]
pub(super) const fn flat_dict_page_wire_len(
    row_count: u32,
    row_lens_wire: usize,
    unique_bytes: usize,
) -> usize {
    let raw_nonempty = unique_bytes > 0;
    let slots = framed_section_count(FramedSectionSpec {
        anchor_mode: AnchorMode::Direct,
        residual_mode: if raw_nonempty {
            ResidualMode::Raw
        } else {
            ResidualMode::Empty
        },
        row_count,
        prefix: FramedPrefixSpec::None,
        has_validity_section: false,
        has_exceptions: false,
        has_raw_payload: raw_nonempty,
    });
    header_and_dir_wire_len(slots) + row_lens_wire + unique_bytes
}

/// Mutually exclusive optional prefix-framing section on a `Framed` block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FramedPrefixSpec {
    None,
    ConstPrefix,
    RadixMultiPrefix,
}

/// Section-presence specification for a `Framed` block (`Direct` or `Delta16`).
#[derive(Clone, Copy)]
pub(super) struct FramedSectionSpec {
    pub(super) anchor_mode: AnchorMode,
    pub(super) residual_mode: ResidualMode,
    pub(super) row_count: u32,
    pub(super) prefix: FramedPrefixSpec,
    pub(super) has_validity_section: bool,
    pub(super) has_exceptions: bool,
    pub(super) has_raw_payload: bool,
}

/// Number of present directory slots in a `Framed` block (`Direct` or `Delta16`).
#[inline]
#[must_use]
pub(super) const fn framed_section_count(spec: FramedSectionSpec) -> usize {
    let has_rows = spec.row_count > 0;
    let has_const_prefix = matches!(spec.prefix, FramedPrefixSpec::ConstPrefix);
    let has_aux = matches!(spec.anchor_mode, AnchorMode::Delta16)
        || matches!(spec.prefix, FramedPrefixSpec::RadixMultiPrefix);
    let mut count = (spec.has_validity_section as usize)
        + (has_const_prefix as usize)
        + (has_aux as usize)
        + (has_rows as usize);
    count += match spec.residual_mode {
        ResidualMode::Empty => 0,
        ResidualMode::Raw => spec.has_raw_payload as usize,
        ResidualMode::Symbol => 1 + (has_rows as usize),
        ResidualMode::SkeletonNibble16 | ResidualMode::Nibble16 | ResidualMode::Radix64 => {
            1 + (has_rows as usize) + (spec.has_exceptions as usize)
        }
        ResidualMode::RowLz => has_rows as usize,
    };
    count
}

/// Exact wire bytes of the optional trailing CRC32C checksum (`4` when enabled, `0` otherwise).
#[inline]
#[must_use]
pub(super) const fn checksum_wire_len(has_checksum: bool) -> usize {
    if has_checksum { CHECKSUM_BYTES } else { 0 }
}

/// Exact wire bytes of `[0] VALIDITY` for a block with `row_count` rows and `null_count` NULLs.
///
/// Empty when `!store_validity`, when there are no NULLs, or when every row is NULL
/// (`FLAG_ALL_NULL` omits the bitmap).
#[inline]
#[must_use]
pub(super) const fn validity_wire_len(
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
// IndexedPackedU32 (zero-copy directory-indexed 64-element FoR)
// ================================================================================================

/// Exact or scaled [`IndexedPackedU32`](crate::util::indexed_packed::IndexedPackedU32) wire length
/// for `full_count` values extrapolating from `values` (zero heap allocations). Returns the exact
/// byte length when `values.count() == full_count` and `active_groups >= full_groups`.
fn estimate_indexed_packed_scaled_with_nulls(
    values: &(impl PackedValues + ?Sized),
    full_count: usize,
    has_nulls: bool,
    active_groups: usize,
) -> usize {
    if full_count == 0 {
        return 0;
    }
    let sample_count = values.count();
    if sample_count == 0 {
        return INDEXED_PACKED_CONSTANT_BYTES;
    }
    let mut scratch = [0u32; PACKED_GROUP_SIZE];
    let mut sink = CountingSink::default();
    let mut first_value: Option<u32> = None;
    let mut all_equal = true;
    let mut start = 0usize;
    while start < sample_count {
        let end = (start + PACKED_GROUP_SIZE).min(sample_count);
        let group = values.group(start..end, &mut scratch);
        if all_equal {
            let first = *first_value.get_or_insert(group[0]);
            if group.iter().any(|&v| v != first) {
                all_equal = false;
            }
        }
        write_packed_group(group, &mut sink);
        start = end;
    }
    let exact_full = sample_count == full_count;
    let missed_null_breaks_constant =
        has_nulls && !exact_full && first_value.is_some_and(|v| v != 0);
    if all_equal && !missed_null_breaks_constant {
        return INDEXED_PACKED_CONSTANT_BYTES;
    }
    if full_count <= PACKED_GROUP_SIZE {
        let group_bytes = if exact_full {
            u64_to_usize(sink.written_bytes())
        } else if all_equal && missed_null_breaks_constant {
            let first = first_value.expect("non-empty sample sets first_value");
            packed_group_wire_len(full_count, 0..=first)
        } else {
            f64_to_usize(
                ((sink.written_bytes() as f64) * (full_count as f64) / (sample_count as f64))
                    .ceil(),
            )
        };
        return 1 + group_bytes;
    }
    let full_groups = full_count.div_ceil(PACKED_GROUP_SIZE);
    let active_groups = active_groups.min(full_groups);
    let inactive_groups = full_groups - active_groups;
    let group_bytes = if exact_full && inactive_groups == 0 {
        u64_to_usize(sink.written_bytes())
    } else if inactive_groups == 0 {
        f64_to_usize(
            ((sink.written_bytes() as f64) * (full_count as f64) / (sample_count as f64)).ceil(),
        )
    } else {
        let active_slots = active_groups
            .saturating_mul(PACKED_GROUP_SIZE)
            .min(full_count);
        let active_bytes = f64_to_usize(
            ((sink.written_bytes() as f64) * (active_slots as f64) / (sample_count as f64)).ceil(),
        );
        let inactive_bytes = inactive_groups * packed_group_wire_len(PACKED_GROUP_SIZE, 0..=0);
        active_bytes + inactive_bytes
    };
    1 + full_groups * INDEXED_PACKED_DIR_ENTRY_BYTES + group_bytes
}

/// Exact [`IndexedPackedU32`](crate::util::indexed_packed::IndexedPackedU32) wire length for
/// element lengths derived from monotonic prefix-sum `offsets` (`offsets.len() == count + 1`,
/// zero heap allocations).
#[must_use]
pub(super) fn indexed_packed_u32_lens_wire_len(offsets: &[u32]) -> usize {
    let lens = PackedLens::new(offsets);
    let count = lens.count();
    estimate_indexed_packed_scaled_with_nulls(
        &lens,
        count,
        false,
        count.div_ceil(PACKED_GROUP_SIZE),
    )
}

/// Scaled `IndexedPackedU32` wire-length estimate for `full_count` values extrapolating from
/// `sample_values`. Returns the exact byte length when `sample_values.len() == full_count`.
#[must_use]
pub(super) fn estimate_indexed_packed_u32_slice_scaled(
    sample_values: &[u32],
    full_count: usize,
) -> usize {
    estimate_indexed_packed_scaled_with_nulls(
        sample_values,
        full_count,
        false,
        full_count.div_ceil(PACKED_GROUP_SIZE),
    )
}

/// Sparse-NULL-aware scaled `IndexedPackedU32` wire-length estimate for `full_count` values
/// extrapolating from `sample_values` drawn from `active_groups` valid-bearing 64-element groups.
#[must_use]
pub(super) fn estimate_indexed_packed_u32_slice_scaled_with_nulls(
    sample_values: &[u32],
    full_count: usize,
    has_nulls: bool,
    active_groups: usize,
) -> usize {
    estimate_indexed_packed_scaled_with_nulls(sample_values, full_count, has_nulls, active_groups)
}

/// Sparse-NULL-aware scaled `IndexedPackedU32` wire-length estimate for `full_count` lengths
/// extrapolating from sample prefix-sum `sample_offsets` drawn from `active_groups` valid-bearing
/// 64-element groups.
#[must_use]
pub(super) fn estimate_indexed_packed_u32_lens_scaled_with_nulls(
    sample_offsets: &[u32],
    full_count: usize,
    has_nulls: bool,
    active_groups: usize,
) -> usize {
    if full_count == 0 {
        return 0;
    }
    if sample_offsets.len() <= 1 {
        return INDEXED_PACKED_CONSTANT_BYTES;
    }
    estimate_indexed_packed_scaled_with_nulls(
        &PackedLens::new(sample_offsets),
        full_count,
        has_nulls,
        active_groups,
    )
}

/// Exact wire bytes of a `Delta16 + Symbol` `IndexedPackedU32` token-count floor.
///
/// When `has_zero_suffix_rows` is true, every active 64-row group mixes `Delta16` leaders
/// (`>= 1` token) with zero-suffix duplicate rows (`0` tokens), ruling out `mode = 0` (`Constant`)
/// and requiring at least a `0..=1` FoR group per active group plus a `0..=0` group per inactive
/// all-NULL group.
#[inline]
#[must_use]
pub(super) const fn delta16_symbol_tok_counts_floor(
    row_count: usize,
    active_groups: usize,
    has_zero_suffix_rows: bool,
) -> usize {
    if row_count == 0 {
        return 0;
    }
    if !has_zero_suffix_rows {
        return INDEXED_PACKED_CONSTANT_BYTES;
    }
    if row_count <= PACKED_GROUP_SIZE {
        return 1 + packed_group_wire_len(row_count, 0..=1);
    }
    let full_groups = row_count.div_ceil(PACKED_GROUP_SIZE);
    let active = if active_groups < full_groups {
        active_groups
    } else {
        full_groups
    };
    let inactive = full_groups - active;
    1 + full_groups * INDEXED_PACKED_DIR_ENTRY_BYTES
        + active * packed_group_wire_len(PACKED_GROUP_SIZE, 0..=1)
        + inactive * packed_group_wire_len(PACKED_GROUP_SIZE, 0..=0)
}

/// Upper-bound `IndexedPackedU32` wire length for `count` values bounded by `values`.
#[must_use]
pub(super) const fn estimate_indexed_packed_u32_range(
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
// MiniBlockIds (inline-sparse indexed wire layout)
// ================================================================================================

/// Exact `MiniBlockIds` wire length matching `MiniBlockIds::indexed_wire_len`.
#[cfg(test)]
#[inline]
#[must_use]
pub(super) const fn mini_block_ids_wire_len(
    row_count: usize,
    dict_count: usize,
    packed_data_len: usize,
) -> usize {
    if dict_count <= 1 {
        return MINI_BLOCK_HEADER_BYTES;
    }
    let group_count = row_count.div_ceil(MINI_BLOCK_ROWS);
    let const_stride = if dict_count <= MINI_CONST_U16_MAX_DICT {
        size_of::<u16>()
    } else {
        size_of::<u32>()
    };
    let off_stride = if packed_data_len == 0 {
        0
    } else if packed_data_len <= u16::MAX as usize {
        size_of::<u16>()
    } else {
        size_of::<u32>()
    };
    MINI_BLOCK_HEADER_BYTES + group_count * (const_stride + off_stride) + packed_data_len
}

/// Scaled `MiniBlockIds` wire estimate for `WholeDictionary` pre-filtering.
#[must_use]
pub(super) fn estimate_mini_block_ids_wire(
    row_count: usize,
    bit_width: usize,
    constant_fraction: f64,
    chunk_exception_rates: &[f32],
) -> usize {
    let group_count = row_count.div_ceil(MINI_BLOCK_ROWS);
    if bit_width == 0 || group_count == 0 {
        return MINI_BLOCK_HEADER_BYTES;
    }
    let group_rows = row_count.min(MINI_BLOCK_ROWS);
    let dense_group_bytes = packed_group_bytes(group_rows, bit_width);
    let nonconstant_bytes_average = if chunk_exception_rates.is_empty() || group_rows <= 1 {
        dense_group_bytes as f64
    } else {
        let mut sum_bytes = 0.0f64;
        for &exception_rate in chunk_exception_rates {
            let exception_count = f64_to_usize(
                ((group_rows as f64) * f64::from(exception_rate))
                    .round()
                    .clamp(1.0, (group_rows - 1) as f64),
            );
            let sparse_bytes = sparse_group_wire_len(exception_count, bit_width);
            sum_bytes += dense_group_bytes.min(sparse_bytes) as f64;
        }
        sum_bytes / (chunk_exception_rates.len() as f64)
    };
    let packed_estimate = f64_to_usize(
        ((group_count as f64) * (1.0 - constant_fraction) * nonconstant_bytes_average).round(),
    );
    // bit_width <= 14 guarantees dict_count <= 16_384 <= MINI_CONST_U16_MAX_DICT.
    let const_stride = if bit_width <= 14 {
        size_of::<u16>()
    } else {
        size_of::<u32>()
    };
    let off_stride = if packed_estimate == 0 {
        0
    } else if packed_estimate <= usize::from(u16::MAX) {
        size_of::<u16>()
    } else {
        size_of::<u32>()
    };
    MINI_BLOCK_HEADER_BYTES + group_count * (const_stride + off_stride) + packed_estimate
}

// ================================================================================================
// Stage 2 Residuals (Radix, Raw, Symbol)
// ================================================================================================

/// Exact wire bytes of the per-group `u32` offset directory (`4 * ceil(row_count / 64)`)
/// stored at the start of `[7] RESIDUALS` for `Radix` modes.
#[inline]
#[must_use]
pub(super) const fn group_offsets_wire_len(row_count: usize) -> usize {
    row_count.div_ceil(PACKED_GROUP_SIZE) * size_of::<u32>()
}

/// Exact wire bytes of a `Radix` residual across `[2] RADIX_META`, `[6] EXCEPTIONS`, and
/// `[7] RESIDUALS`: `meta_bytes + 4 * G + packed_payload_bytes + exception_wire_bytes`.
#[inline]
#[must_use]
pub(super) const fn radix_residual_wire_len(
    row_count: usize,
    meta_bytes: usize,
    packed_payload_bytes: usize,
    exception_wire_bytes: usize,
) -> usize {
    meta_bytes + group_offsets_wire_len(row_count) + packed_payload_bytes + exception_wire_bytes
}

/// Exact wire bytes of the prefix-table header inside `[5] AUX` for `FLAG_RADIX_MULTI_PREFIX`:
/// `prefix_count (2) + prefix_offsets (4 * (prefix_count + 1)) + total_prefix_bytes`.
#[inline]
#[must_use]
pub(super) const fn radix_multi_prefix_table_wire_len(
    prefix_count: usize,
    total_prefix_bytes: usize,
) -> usize {
    size_of::<u16>() + (prefix_count + 1) * size_of::<u32>() + total_prefix_bytes
}

/// Exact wire bytes of `[7] RESIDUALS` for `ResidualMode::Raw`.
///
/// When `has_group_offsets` is true (`const_prefix` combined with zero-length NULL/empty rows)
/// and `total_residual_bytes > 0`, a `4 * ceil(row_count / 64)`-byte per-group offset directory
/// precedes the raw bytes for `O(1)` random access.
#[inline]
#[must_use]
pub(super) const fn raw_residual_wire_len(
    row_count: usize,
    total_residual_bytes: usize,
    has_group_offsets: bool,
) -> usize {
    if total_residual_bytes == 0 {
        0
    } else if has_group_offsets {
        group_offsets_wire_len(row_count) + total_residual_bytes
    } else {
        total_residual_bytes
    }
}

/// Exact wire bytes of `[7] RESIDUALS` for `ResidualMode::Symbol`:
/// `stream_len (4) + stream_bytes + tok_counts_wire_len`.
#[inline]
#[must_use]
const fn symbol_residual_section_wire_len(
    stream_bytes: usize,
    tok_counts_wire_len: usize,
) -> usize {
    size_of::<u32>() + stream_bytes + tok_counts_wire_len
}

/// Exact wire bytes of a `Symbol` residual across `[1] SYMBOL_TABLE` + `[7] RESIDUALS`:
/// `symbol_table_wire_len + 4 + stream_bytes + tok_counts_wire_len`.
#[inline]
#[must_use]
pub(super) const fn symbol_residual_total_wire_len(
    symbol_table_wire_len: usize,
    stream_bytes: usize,
    tok_counts_wire_len: usize,
) -> usize {
    symbol_table_wire_len + symbol_residual_section_wire_len(stream_bytes, tok_counts_wire_len)
}

/// Exact wire bytes of `[7] RESIDUALS` for `ResidualMode::RowLz`:
/// `dict_len (2) + dict_bytes + stream_len (4) + stream_bytes + offsets_wire_len`.
#[inline]
#[must_use]
pub(super) const fn row_lz_residual_wire_len(
    dict_len: usize,
    stream_len: usize,
    offsets_wire_len: usize,
) -> usize {
    size_of::<u16>() + dict_len + size_of::<u32>() + stream_len + offsets_wire_len
}

// ================================================================================================
// Delta16 Framing Helpers (Shared by Inspect, Plan, Estimate, and Emit)
// ================================================================================================

/// True iff a verified global `const_prefix` of length `cp_len` clears `Delta16`'s leader
/// break-even floor (`leaders * cp_len > 4 + cp_len`), where only the
/// `ceil(nonempty_rows / DELTA16_GROUP_SIZE)` group leaders save `cp_len` bytes because
/// non-leader rows already share `const_prefix` via `Delta16` prefix lengths.
#[inline]
#[must_use]
pub(super) const fn delta16_const_prefix_worthwhile(nonempty_rows: usize, cp_len: usize) -> bool {
    let leaders = nonempty_rows.div_ceil(DELTA16_GROUP_SIZE);
    leaders.saturating_mul(cp_len) > 4 + cp_len
}

/// Visit one `Delta16` group (up to [`DELTA16_GROUP_SIZE`] rows), chaining `prev` across rows
/// with `body_len > 0` (`row.len() > cp_len`; NULL, empty, and exact `const_prefix` rows emit
/// `plen = 0` without updating `prev`) and passing `(slot_idx, row_opt, body_prefix_len)` to
/// `on_row` with zero allocation.
#[inline(always)]
pub(super) fn for_each_delta16_group_row_stripped<'a>(
    group_len: usize,
    cp_len: usize,
    mut get_row: impl FnMut(usize) -> Option<&'a [u8]>,
    mut on_row: impl FnMut(usize, Option<&'a [u8]>, usize),
) {
    let mut prev_body: Option<&'a [u8]> = None;
    for i in 0..group_len {
        match get_row(i) {
            Some(row) if row.len() > cp_len => {
                let body = &row[cp_len..];
                let prefix_len = match prev_body {
                    Some(prev) => lcp_len(prev, body),
                    None => 0,
                };
                prev_body = Some(body);
                on_row(i, Some(row), prefix_len);
            }
            other => {
                on_row(i, other, 0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page::layout::{
        FramedLayout, ResidualLayout, SLOT_DICT_IDS, SLOT_DICT_PAGE, SLOT_EXCEPTIONS,
        SLOT_RADIX_META, SLOT_RESIDUALS, SLOT_ROW_LENS, SLOT_SYMBOL_TABLE, SLOT_VALIDITY,
        ValidatedLayout,
    };
    use crate::page::{EncodeInput, FrseCodec};

    fn read_slot(bytes: &[u8], slot: usize) -> usize {
        let mask = bytes[5];
        if (mask & (1u8 << slot)) == 0 {
            return 0;
        }
        let preceding = (mask & ((1u8 << slot) - 1)).count_ones() as usize;
        let pos = 16 + preceding * 4;
        u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]) as usize
    }

    fn expected_framed_residual_len(bytes: &[u8], framed: FramedLayout, label: &str) -> usize {
        let row_count = framed.header.num_rows as usize;
        match framed.residuals {
            ResidualLayout::Empty => 0,
            ResidualLayout::Raw { payload } => {
                let has_group_offsets = framed.raw_has_group_offsets();
                let raw_data_bytes = if has_group_offsets {
                    payload.len as usize - group_offsets_wire_len(row_count)
                } else {
                    payload.len as usize
                };
                let expected = raw_residual_wire_len(row_count, raw_data_bytes, has_group_offsets);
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
                expected_total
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
            ResidualLayout::RowLz { payload } => {
                assert_eq!(
                    read_slot(bytes, SLOT_RESIDUALS),
                    payload.len as usize,
                    "{label}: RowLz"
                );
                payload.len as usize
            }
        }
    }

    fn expected_rmp_aux_wire_len(aux_bytes: &[u8], row_count: usize, label: &str) -> usize {
        let prefix_count = usize::from(u16::from_le_bytes([aux_bytes[0], aux_bytes[1]]));
        let off_end = 2 + (prefix_count + 1) * 4;
        let total_prefix_bytes = u32::from_le_bytes([
            aux_bytes[off_end - 4],
            aux_bytes[off_end - 3],
            aux_bytes[off_end - 2],
            aux_bytes[off_end - 1],
        ]) as usize;
        let table_len = radix_multi_prefix_table_wire_len(prefix_count, total_prefix_bytes);
        let ids_bytes = &aux_bytes[table_len..];
        let view = crate::codecs::mini_block::MiniBlockIdsView::validate(
            ids_bytes,
            crate::util::narrow(row_count),
            crate::util::narrow(prefix_count),
        )
        .expect("valid RMP mini-block");
        let expected_aux =
            table_len + mini_block_ids_wire_len(row_count, prefix_count, view.packed_data_len());
        assert_eq!(
            aux_bytes.len(),
            expected_aux,
            "{label}: RadixMultiPrefix AUX"
        );
        expected_aux
    }

    fn assert_framed_page_parity(page: crate::FrsePage<'_>, framed: FramedLayout, label: &str) {
        let bytes = page.bytes;
        let row_count = page.row_count() as usize;
        let has_val = framed.validity.is_some();
        let null_count = if page.all_null() {
            row_count
        } else {
            usize::from(has_val)
        };
        let expected_validity = validity_wire_len(row_count, null_count, has_val);
        assert_eq!(
            read_slot(bytes, SLOT_VALIDITY),
            expected_validity,
            "{label}: SLOT_VALIDITY"
        );
        let has_raw_payload = matches!(
            framed.residuals,
            ResidualLayout::Raw { payload } if !payload.is_empty()
        );
        let prefix = if framed.const_prefix.is_some() {
            FramedPrefixSpec::ConstPrefix
        } else if framed.header.radix_multi_prefix() {
            FramedPrefixSpec::RadixMultiPrefix
        } else {
            FramedPrefixSpec::None
        };
        let section_count = framed_section_count(FramedSectionSpec {
            anchor_mode: framed.header.anchor_mode,
            residual_mode: framed.header.residual_mode,
            row_count: framed.header.num_rows,
            prefix,
            has_validity_section: has_val,
            has_exceptions: framed.header.has_exceptions(),
            has_raw_payload,
        });
        assert_eq!(
            framed.header.section_mask.count_ones() as usize,
            section_count,
            "{label}: section_count"
        );
        let mut total = header_and_dir_wire_len(section_count)
            + checksum_wire_len(framed.header.has_checksum())
            + expected_validity;

        let (mut decoded, mut decoded_offs) = (Vec::new(), Vec::new());
        page.decode().all(&mut decoded, &mut decoded_offs);
        let expected_row_lens = indexed_packed_u32_lens_wire_len(&decoded_offs);
        assert_eq!(
            framed.row_lens.len as usize, expected_row_lens,
            "{label}: lens"
        );
        assert_eq!(
            read_slot(bytes, SLOT_ROW_LENS),
            expected_row_lens,
            "{label}: lens dir"
        );
        total += expected_row_lens;
        if let Some(cp) = framed.const_prefix {
            total += cp.len as usize;
        }
        if let Some(aux) = framed.delta16_prefix_lens() {
            total += aux.len as usize;
        } else if let Some(aux) = framed.radix_multi_prefix() {
            total += expected_rmp_aux_wire_len(aux.slice(bytes), row_count, label);
        }
        total += expected_framed_residual_len(bytes, framed, label);
        assert_eq!(
            total,
            bytes.len(),
            "{label}: total wire_cost != compressed_bytes()"
        );
    }

    /// Reconstruct the exact total wire byte count of any encoded `FrseBuf` using ONLY
    /// `wire_cost::*` formulas over its parsed layout/sections, and assert byte-for-byte parity
    /// with `buf.compressed_bytes()`.
    fn assert_wire_cost_parity(buf: &crate::FrseBuf<Vec<u8>>, label: &str) {
        let page = buf.as_page();
        let bytes = buf.as_bytes();
        let row_count = page.row_count() as usize;
        match page.layout {
            ValidatedLayout::WholeDictionary {
                header,
                validity,
                dict_page,
                dict_layout,
                ids,
            } => {
                let has_val = validity.is_some();
                let expected_validity = validity_wire_len(row_count, usize::from(has_val), has_val);
                assert_eq!(
                    read_slot(bytes, SLOT_VALIDITY),
                    expected_validity,
                    "{label}: SLOT_VALIDITY"
                );
                let section_count = whole_dict_section_count(has_val);
                assert_eq!(
                    header.section_mask.count_ones() as usize,
                    section_count,
                    "{label}: whole_dict section_count"
                );
                let inner_page = crate::FrsePage::from_validated(
                    dict_page.slice(bytes),
                    ValidatedLayout::Framed(dict_layout),
                );
                assert_framed_page_parity(inner_page, dict_layout, label);
                assert_eq!(
                    read_slot(bytes, SLOT_DICT_PAGE),
                    dict_page.len as usize,
                    "{label}: dict_page"
                );
                let ids_bytes = ids.slice(bytes);
                let dict_count = inner_page.row_count() as usize;
                let view = crate::codecs::mini_block::MiniBlockIdsView::validate(
                    ids_bytes,
                    crate::util::narrow(row_count),
                    inner_page.row_count(),
                )
                .expect("valid WholeDict mini-block");
                let ids_len =
                    mini_block_ids_wire_len(row_count, dict_count, view.packed_data_len());
                assert_eq!(read_slot(bytes, SLOT_DICT_IDS), ids_len, "{label}: ids");

                let total = header_and_dir_wire_len(section_count)
                    + checksum_wire_len(header.has_checksum())
                    + expected_validity
                    + dict_page.len as usize
                    + ids_len;
                assert_eq!(
                    total,
                    buf.compressed_bytes(),
                    "{label}: total wire_cost != compressed_bytes()"
                );
            }
            ValidatedLayout::Framed(framed) => {
                assert_framed_page_parity(page, framed, label);
            }
        }
    }

    fn lcg_next(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        *state
    }

    const COV_CP_DIRECT: u8 = 1 << 0;
    const COV_CP_DELTA16: u8 = 1 << 1;
    const COV_CP_RAW_GROUPED: u8 = 1 << 2;
    const COV_LONG_PREFIX_SYMBOL: u8 = 1 << 3;
    const COV_RADIX_MULTI_PREFIX: u8 = 1 << 4;

    #[derive(Default)]
    struct ModeCoverage {
        anchor_bits: u8,
        residual_bits: u8,
        feature_bits: u8,
    }

    impl ModeCoverage {
        fn check(&mut self, buf: &crate::FrseBuf<Vec<u8>>, label: &str) {
            assert_wire_cost_parity(buf, label);
            let page = buf.as_page();
            self.anchor_bits |= 1u8 << (page.anchor_mode() as u8);
            self.residual_bits |= 1u8 << (page.residual_mode() as u8);
            if let ValidatedLayout::Framed(framed) = &page.layout {
                if framed.header.has_const_prefix() {
                    match framed.header.anchor_mode {
                        AnchorMode::Direct => self.feature_bits |= COV_CP_DIRECT,
                        AnchorMode::Delta16 => self.feature_bits |= COV_CP_DELTA16,
                        AnchorMode::WholeDictionary => {}
                    }
                    if framed.header.residual_mode == ResidualMode::Raw
                        && framed.raw_has_group_offsets()
                    {
                        self.feature_bits |= COV_CP_RAW_GROUPED;
                    }
                }
                if framed.header.radix_multi_prefix() {
                    self.feature_bits |= COV_RADIX_MULTI_PREFIX;
                }
                if let ResidualLayout::Symbol { symbol_table, .. } = framed.residuals {
                    let sym_wire = symbol_table.slice(page.wire_bytes());
                    if sym_wire.len() >= 3 && (sym_wire[2] & 0x80) != 0 {
                        self.feature_bits |= COV_LONG_PREFIX_SYMBOL;
                    }
                }
            }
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

    fn check_delta16_workloads(cov: &mut ModeCoverage, rng: &mut u64) {
        let no_wd = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false));

        // Sorted variable-length multi-level warehouse paths with >64 unique directory prefixes
        // so `const_prefix + Delta16 + Symbol` beats `SkeletonNibble16`, `RadixMultiPrefix`, and
        // `Direct + LongPrefix`.
        let datasets = ["events", "orders", "inventory", "clickstream", "audit-log"];
        let mut sorted_paths: Vec<Vec<u8>> = (0..512u32)
            .map(|i| {
                let tenant = i / 8;
                let schema = (i / 4) % 128;
                let table = i / 2;
                let ds = datasets[(i as usize) % datasets.len()];
                let h = (lcg_next(rng) >> 32) as u32;
                format!(
                    "/var/lib/warehouse/tenant-{tenant:04}/schema-{schema:03}/table-{table:03}/{ds}-part-{i}-leaf-{h:08x}.parquet"
                )
                .into_bytes()
            })
            .collect();
        sorted_paths.sort();
        let refs: Vec<&[u8]> = sorted_paths.iter().map(Vec::as_slice).collect();
        cov.check(&no_wd.encode(&refs).expect("delta16"), "delta16");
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
        check_delta16_workloads(&mut cov, &mut rng);
        check_phase2_const_prefix_workloads(&mut cov, &mut rng);
        check_phase2_lp_and_rmp_workloads(&mut cov, &mut rng);

        assert_eq!(cov.anchor_bits, 0b111, "all 3 AnchorModes covered");
        assert_eq!(cov.residual_bits, 0b11_1111, "all 6 ResidualModes covered");
        assert_ne!(
            cov.feature_bits & COV_CP_DIRECT,
            0,
            "const_prefix Direct covered"
        );
        assert_ne!(
            cov.feature_bits & COV_CP_DELTA16,
            0,
            "const_prefix Delta16 covered"
        );
        assert_ne!(
            cov.feature_bits & COV_CP_RAW_GROUPED,
            0,
            "const_prefix Raw with group_offsets covered"
        );
        assert_ne!(
            cov.feature_bits & COV_LONG_PREFIX_SYMBOL,
            0,
            "SymbolTable LongPrefix covered"
        );
        assert_ne!(
            cov.feature_bits & COV_RADIX_MULTI_PREFIX,
            0,
            "RadixMultiPrefix covered"
        );
    }

    fn check_phase2_const_prefix_workloads(cov: &mut ModeCoverage, rng: &mut u64) {
        let no_wd = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false));

        // 1. `const_prefix + Direct + Raw` with NULLs -> `raw_group_offsets = true`.
        let mut raw_cp_storage: Vec<Vec<u8>> = Vec::with_capacity(192);
        let mut raw_cp_val = vec![0xFFu8; 192usize.div_ceil(8)];
        for i in 0..192usize {
            if i % 9 == 0 {
                raw_cp_storage.push(Vec::new());
                raw_cp_val[i >> 3] &= !(1u8 << (i & 7));
            } else {
                let mut row = b"const-raw-prefix://bucket/".to_vec();
                for _ in 0..32 {
                    row.push((lcg_next(rng) >> 56) as u8);
                }
                raw_cp_storage.push(row);
            }
        }
        let raw_cp_refs: Vec<&[u8]> = raw_cp_storage.iter().map(Vec::as_slice).collect();
        cov.check(
            &no_wd
                .encode_with(EncodeInput::slices(&raw_cp_refs).with_validity(&raw_cp_val))
                .expect("cp_direct_raw_grouped"),
            "cp_direct_raw_grouped",
        );

        // 2. `const_prefix + Direct + Nibble16` (`"0x"` + 64-hex).
        let hex_cp_storage: Vec<Vec<u8>> = (0..256)
            .map(|_| {
                let mut row = b"0x".to_vec();
                for _ in 0..64 {
                    row.push(b"0123456789abcdef"[((lcg_next(rng) >> 60) as usize) & 15]);
                }
                row
            })
            .collect();
        let hex_cp_refs: Vec<&[u8]> = hex_cp_storage.iter().map(Vec::as_slice).collect();
        cov.check(&no_wd.encode(&hex_cp_refs).expect("cp_hex"), "cp_hex");
    }

    fn check_phase2_lp_and_rmp_workloads(cov: &mut ModeCoverage, rng: &mut u64) {
        let no_wd = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false));

        // 3. `Direct + Symbol` with token-0 `LongPrefix` tier (4 distinct 36 B prefixes + prose).
        let lp_prefixes = [
            "https://alpha-cluster.internal.org/v1/",
            "https://bravo-cluster.internal.org/v2/",
            "https://delta-cluster.internal.org/v3/",
            "https://omega-cluster.internal.org/v4/",
        ];
        let lp_storage: Vec<Vec<u8>> = (0..512usize)
            .map(|i| {
                format!(
                    "{}order_{:05}_status_{}_note_{}",
                    lp_prefixes[i % lp_prefixes.len()],
                    i * 7,
                    ["ok", "retry", "pending", "failed"][i % 4],
                    i % 97
                )
                .into_bytes()
            })
            .collect();
        let lp_refs: Vec<&[u8]> = lp_storage.iter().map(Vec::as_slice).collect();
        cov.check(
            &no_wd.encode(&lp_refs).expect("symbol_long_prefix"),
            "symbol_long_prefix",
        );

        // 4. `Direct + RadixMultiPrefix + Nibble16` (5 distinct ARN/URL prefixes + 32-hex tails).
        let rmp_prefixes = [
            "https://s3.us-east-1.example.org/obj/",
            "https://s3.eu-west-1.example.org/obj/",
            "arn:aws:s3:::prod-lake/blob/",
            "gs://analytics-archive/sha/",
            "az://blob-store/digest/",
        ];
        let rmp_storage: Vec<Vec<u8>> = (0..512usize)
            .map(|i| {
                let mut row = rmp_prefixes[i % rmp_prefixes.len()].as_bytes().to_vec();
                for _ in 0..32 {
                    row.push(b"0123456789abcdef"[((lcg_next(rng) >> 60) as usize) & 15]);
                }
                row
            })
            .collect();
        let rmp_refs: Vec<&[u8]> = rmp_storage.iter().map(Vec::as_slice).collect();
        cov.check(
            &no_wd.encode(&rmp_refs).expect("radix_multi_prefix"),
            "radix_multi_prefix",
        );
    }
}
