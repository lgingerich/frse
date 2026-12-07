//! Equality, inequality, and set membership filters (`=`, `!=`, `IN`).

use std::cell::Cell;
use std::collections::HashSet;

use super::patch_filter_exceptions;
use super::whole_dictionary::{broadcast_whole_dictionary_hits, filter_eq_whole_dictionary};
use crate::block::query::{STACK_ROW_CAPACITY, STACK_ROW_LEN_MAX};
use crate::block::{
    BlockData, FrseBlock, PackedResidual, PrefixFrame, PrefixIndex, RadixResidual, ResidualData,
    ResidualMode, SkeletonResidual, raw_row_span, row_len, skeleton_row_span,
};
use crate::codecs::radix::PackedAlphabet;
use crate::codecs::symbol::{SymbolStream, Verdict, scan_symbol_verdicts, symbol_early_exit_eq};
use crate::config::DECODE_BUFFER_PADDING;
use crate::errors::RowError;
use crate::util::bitmap::{ActiveRows, init_bitmap, set_bit};
use crate::util::narrow;

/// Maximum needle count for linear `IN` membership probing before building a `HashSet`.
const LINEAR_IN_NEEDLES_MAX: usize = 8;

/// Zero-allocation linear probe for tiny `IN` lists, switching to `HashSet` above
/// `LINEAR_IN_NEEDLES_MAX`.
enum NeedleLookup<'a> {
    Linear(&'a [&'a [u8]]),
    Hash(HashSet<&'a [u8]>),
}

impl<'a> NeedleLookup<'a> {
    #[inline]
    fn new(needles: &'a [&'a [u8]]) -> Self {
        if needles.len() <= LINEAR_IN_NEEDLES_MAX {
            Self::Linear(needles)
        } else {
            Self::Hash(needles.iter().copied().collect())
        }
    }

    #[inline]
    fn contains(&self, value: &[u8]) -> bool {
        match self {
            Self::Linear(slice) => slice.contains(&value),
            Self::Hash(set) => set.contains(value),
        }
    }
}

/// Length range of an `IN` needle set, for rejecting rows by length before decoding.
#[derive(Clone, Copy)]
struct NeedleLenBounds {
    min_len: usize,
    max_len: usize,
    /// Whether the set contains the empty needle.
    has_empty: bool,
}

impl FrseBlock {
    /// Vectorized compressed-domain equality filter (`row == needle`) with optional selection-mask
    /// pushdown `selection_mask` and SQL `NULL` exclusion.
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(num_rows / 64)` words.
    pub fn filter_eq(
        &self,
        needle: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        let active_rows = self.active_rows(selection_mask)?;
        if !init_bitmap(output_bitmap, self.num_rows as usize) || self.valid_count() == 0 {
            return Ok(());
        }
        let (prefix, row_out_offsets, residuals) = match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                filter_eq_whole_dictionary(anchors, ids, needle, active_rows, output_bitmap);
                return Ok(());
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => (prefix, row_out_offsets, residuals),
        };
        if let Some(prefix_frame) = prefix {
            if let PrefixIndex::Dictionary { row_anchors } = &prefix_frame.index {
                self.filter_eq_prefix_dictionary(
                    prefix_frame,
                    row_anchors,
                    row_out_offsets,
                    needle,
                    active_rows,
                    output_bitmap,
                );
                return Ok(());
            }
        } else if self.filter_eq_direct(
            row_out_offsets,
            residuals,
            needle,
            active_rows,
            output_bitmap,
        ) {
            return Ok(());
        }
        let needle_len = needle.len();
        let mut row_buf = Vec::new();
        active_rows.for_each(|row_idx| {
            if row_len(row_out_offsets, row_idx) == needle_len
                && self.eq_valid_buf(row_idx, needle, &mut row_buf)
            {
                set_bit(output_bitmap, row_idx);
            }
        });
        Ok(())
    }

    fn filter_eq_prefix_dictionary(
        &self,
        prefix_frame: &PrefixFrame,
        row_anchors: &[u8],
        row_out_offsets: &[u32],
        needle: &[u8],
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        let needle_len = needle.len();
        let no_residuals = self.residual_mode() == ResidualMode::Empty;
        let mut anchor_verdicts = [Verdict::Reject; 256];
        assert!(
            prefix_frame.anchors.count() <= anchor_verdicts.len(),
            "a PrefixDictionary row stores its anchor id in one byte"
        );
        for (anchor_idx, slot) in anchor_verdicts
            .iter_mut()
            .take(prefix_frame.anchors.count())
            .enumerate()
        {
            let anchor_slice = prefix_frame.anchors.slice(anchor_idx);
            *slot = if !needle.starts_with(anchor_slice) {
                Verdict::Reject
            } else if anchor_slice.len() == needle_len {
                Verdict::Accept
            } else if no_residuals {
                Verdict::Reject
            } else {
                Verdict::Undecided
            };
        }
        let mut row_buf = Vec::new();
        active_rows.for_each(
            |row_idx| match anchor_verdicts[usize::from(row_anchors[row_idx])] {
                Verdict::Reject => {}
                Verdict::Accept => {
                    if row_len(row_out_offsets, row_idx) == needle_len {
                        set_bit(output_bitmap, row_idx);
                    }
                }
                Verdict::Undecided => {
                    if row_len(row_out_offsets, row_idx) == needle_len
                        && self.eq_valid_buf(row_idx, needle, &mut row_buf)
                    {
                        set_bit(output_bitmap, row_idx);
                    }
                }
            },
        );
    }

    /// Compressed-domain `Direct` equality fast paths (`Symbol`, `SkeletonNibble16`, `Nibble16`,
    /// `Radix64`). Returns `true` if handled, `false` to fall back to generic active scan.
    fn filter_eq_direct(
        &self,
        row_out_offsets: &[u32],
        residuals: &ResidualData,
        needle: &[u8],
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) -> bool {
        let needle_len = needle.len();
        match residuals {
            ResidualData::Symbol {
                symbol_table,
                token_offsets,
                payload,
            } => {
                if needle_len == 0 {
                    active_rows.for_each(|row_idx| {
                        if row_len(row_out_offsets, row_idx) == 0 {
                            set_bit(output_bitmap, row_idx);
                        }
                    });
                    return true;
                }
                let verdicts = symbol_table.build_eq_verdicts(needle);
                if verdicts[..usize::from(symbol_table.symbol_count)]
                    .iter()
                    .all(|&verdict| verdict == Verdict::Reject)
                {
                    return true;
                }
                scan_symbol_verdicts(
                    SymbolStream::new(symbol_table, token_offsets, payload),
                    &verdicts,
                    active_rows,
                    false,
                    output_bitmap,
                    |row_idx| (row_len(row_out_offsets, row_idx) != needle_len).then_some(false),
                    |token_start, token_end| {
                        symbol_early_exit_eq(symbol_table, payload, token_start, token_end, needle)
                    },
                );
                true
            }
            ResidualData::Radix(RadixResidual::SkeletonNibble16(residual)) => {
                filter_eq_direct_skeleton(
                    residual,
                    row_out_offsets,
                    needle,
                    active_rows,
                    output_bitmap,
                );
                true
            }
            ResidualData::Radix(RadixResidual::Nibble16(residual)) => {
                let packed = residual.alphabet.covers(needle).then(|| {
                    let mut packed_buf = Vec::with_capacity(needle_len.div_ceil(2));
                    if needle_len > 0 {
                        residual.alphabet.encode(needle, &mut packed_buf);
                    }
                    packed_buf
                });
                filter_eq_direct_packed(
                    row_out_offsets,
                    residual,
                    needle,
                    packed.as_deref(),
                    active_rows,
                    output_bitmap,
                );
                true
            }
            ResidualData::Radix(RadixResidual::Radix64(residual)) => {
                let packed = residual.alphabet.covers(needle).then(|| {
                    let mut packed_buf = Vec::with_capacity((needle_len * 6).div_ceil(8));
                    if needle_len > 0 {
                        residual.alphabet.encode(needle, &mut packed_buf);
                    }
                    packed_buf
                });
                filter_eq_direct_packed(
                    row_out_offsets,
                    residual,
                    needle,
                    packed.as_deref(),
                    active_rows,
                    output_bitmap,
                );
                true
            }
            _ => false,
        }
    }

    /// Vectorized compressed-domain inequality filter (`row != needle`) with SQL three-valued
    /// `NULL` semantics (`NULL != needle` evaluates to `false`).
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(num_rows / 64)` words.
    pub fn filter_ne(
        &self,
        needle: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        let active_rows = self.active_rows(selection_mask)?;
        self.filter_eq(needle, selection_mask, output_bitmap)?;
        active_rows.invert_within(output_bitmap);
        Ok(())
    }

    /// Vectorized compressed-domain set-membership filter (`row IN needles`) with optional
    /// selection-mask pushdown `selection_mask` and SQL `NULL` exclusion.
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(num_rows / 64)` words.
    pub fn filter_in(
        &self,
        needles: &[&[u8]],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        let active_rows = self.active_rows(selection_mask)?;
        if !init_bitmap(output_bitmap, self.num_rows as usize)
            || needles.is_empty()
            || self.valid_count() == 0
        {
            return Ok(());
        }
        if needles.len() == 1 {
            return self.filter_eq(needles[0], selection_mask, output_bitmap);
        }
        let lookup = NeedleLookup::new(needles);
        let (prefix, row_out_offsets, residuals) = match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                broadcast_whole_dictionary_hits(
                    anchors,
                    ids,
                    active_rows,
                    output_bitmap,
                    |anchor_slice| lookup.contains(anchor_slice),
                );
                return Ok(());
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => (prefix, row_out_offsets, residuals),
        };

        let mut min_len = usize::MAX;
        let mut max_len = 0usize;
        let mut has_empty = false;
        for &needle in needles {
            if needle.is_empty() {
                has_empty = true;
            }
            min_len = min_len.min(needle.len());
            max_len = max_len.max(needle.len());
        }

        if prefix.is_none()
            && let ResidualData::Symbol {
                symbol_table,
                token_offsets,
                payload,
            } = residuals
        {
            Self::filter_in_direct_symbol(
                SymbolStream::new(symbol_table, token_offsets, payload),
                row_out_offsets,
                needles,
                &lookup,
                NeedleLenBounds {
                    min_len,
                    max_len,
                    has_empty,
                },
                active_rows,
                output_bitmap,
            );
            return Ok(());
        }

        if prefix.is_none()
            && let ResidualData::Raw { offsets, payload } = residuals
        {
            let offsets_ref = offsets.as_deref();
            active_rows.for_each(|row_idx| {
                let row_byte_len = row_len(row_out_offsets, row_idx);
                if row_byte_len >= min_len && row_byte_len <= max_len {
                    let (payload_start, payload_end) =
                        raw_row_span(offsets_ref, row_out_offsets, row_idx);
                    if lookup.contains(&payload[payload_start..payload_end]) {
                        set_bit(output_bitmap, row_idx);
                    }
                }
            });
            return Ok(());
        }

        let mut row_buf = Vec::new();
        active_rows.for_each(|row_idx| {
            let row_byte_len = row_len(row_out_offsets, row_idx);
            if row_byte_len < min_len || row_byte_len > max_len {
                return;
            }
            if row_byte_len == 0 {
                if has_empty {
                    set_bit(output_bitmap, row_idx);
                }
                return;
            }
            if self.with_decoded_valid_row_buf(row_idx, &mut row_buf, |decoded| {
                lookup.contains(decoded)
            }) {
                set_bit(output_bitmap, row_idx);
            }
        });
        Ok(())
    }

    fn filter_in_direct_symbol(
        stream: SymbolStream<'_>,
        row_out_offsets: &[u32],
        needles: &[&[u8]],
        lookup: &NeedleLookup<'_>,
        bounds: NeedleLenBounds,
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        let SymbolStream {
            symbol_table,
            payload,
            ..
        } = stream;
        let NeedleLenBounds {
            min_len,
            max_len,
            has_empty,
        } = bounds;
        let verdicts = symbol_table.build_in_verdicts(needles);
        let current_row_len = Cell::new(0usize);
        let mut heap_buf = Vec::new();
        scan_symbol_verdicts(
            stream,
            &verdicts,
            active_rows,
            false,
            output_bitmap,
            |row_idx| {
                let row_byte_len = row_len(row_out_offsets, row_idx);
                if row_byte_len == 0 {
                    Some(has_empty)
                } else if row_byte_len < min_len || row_byte_len > max_len {
                    Some(false)
                } else {
                    current_row_len.set(row_byte_len);
                    None
                }
            },
            |token_start, token_end| {
                let row_byte_len = current_row_len.get();
                if row_byte_len <= STACK_ROW_LEN_MAX {
                    let mut stack_buf = [0u8; STACK_ROW_CAPACITY];
                    let decoded_len = symbol_table.decode_random_access_tokens(
                        payload,
                        token_start,
                        token_end,
                        &mut stack_buf,
                    );
                    lookup.contains(&stack_buf[..decoded_len])
                } else {
                    // Cannot overflow: a `u32` row length plus padding (`config.rs` const assert).
                    let needed_capacity = row_byte_len + DECODE_BUFFER_PADDING as usize;
                    if heap_buf.len() < needed_capacity {
                        heap_buf.resize(needed_capacity, 0);
                    }
                    let decoded_len = symbol_table.decode_random_access_tokens(
                        payload,
                        token_start,
                        token_end,
                        &mut heap_buf,
                    );
                    lookup.contains(&heap_buf[..decoded_len])
                }
            },
        );
    }
}

fn filter_eq_direct_packed<A: PackedAlphabet>(
    row_out_offsets: &[u32],
    residual: &PackedResidual<A>,
    needle: &[u8],
    packed: Option<&[u8]>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let PackedResidual {
        offsets,
        payload,
        exceptions,
        ..
    } = residual;
    let payload = payload.as_slice();
    let offsets = offsets.as_slice();
    let exceptions = exceptions.as_deref();
    if let Some(packed_needle) = packed {
        let needle_len = needle.len();
        if needle_len == 0 {
            active_rows.for_each(|row_idx| {
                if row_len(row_out_offsets, row_idx) == 0 {
                    set_bit(output_bitmap, row_idx);
                }
            });
        } else {
            active_rows.for_each(|row_idx| {
                let (payload_start, payload_end) =
                    (offsets[row_idx] as usize, offsets[row_idx + 1] as usize);
                if row_len(row_out_offsets, row_idx) == needle_len
                    && payload_start < payload_end
                    && &payload[payload_start..payload_end] == packed_needle
                {
                    set_bit(output_bitmap, row_idx);
                }
            });
        }
    }
    patch_filter_exceptions(exceptions, active_rows, output_bitmap, |raw| raw == needle);
}

fn filter_eq_direct_skeleton(
    residual: &SkeletonResidual,
    row_out_offsets: &[u32],
    needle: &[u8],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let SkeletonResidual {
        alphabet,
        skeleton,
        offsets,
        payload,
        exceptions,
    } = residual;
    let alphabet = &**alphabet;
    let skeleton = &**skeleton;
    let payload = payload.as_slice();
    let offsets = offsets.as_deref();
    let exceptions = exceptions.as_deref();
    if skeleton.matches_row(needle, alphabet) {
        let packed_var_len = usize::from(skeleton.variable_len).div_ceil(2);
        let total_len = usize::from(skeleton.total_len);
        let mut packed = Vec::with_capacity(packed_var_len);
        skeleton.encode(needle, alphabet, &mut packed);
        active_rows.for_each(|row_idx| {
            let (payload_start, payload_end) = skeleton_row_span(offsets, packed_var_len, row_idx);
            if payload_start < payload_end {
                if &payload[payload_start..payload_end] == packed.as_slice() {
                    set_bit(output_bitmap, row_idx);
                }
            } else if packed_var_len == 0
                && row_len(row_out_offsets, row_idx) == total_len
                && exceptions
                    .and_then(|exc_store| exc_store.get(narrow(row_idx)))
                    .is_none()
            {
                set_bit(output_bitmap, row_idx);
            }
        });
    }
    patch_filter_exceptions(exceptions, active_rows, output_bitmap, |raw| raw == needle);
}
