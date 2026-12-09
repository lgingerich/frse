//! Scalar compressed-domain row operations and vectorized batch hashing with SQL three-valued
//! `NULL` semantics.

use std::cmp::Ordering;
use std::ops::Range;

use super::super::radix_residual::SuffixPlacement;
use super::super::{
    AnchorTable, BlockData, FrseBlock, ResidualData, Sorted, raw_row_span, row_len,
};
use crate::codecs::mini_block::{
    GroupKind, MINI_BLOCK_ROW_MASK, MINI_BLOCK_ROW_SHIFT, MINI_BLOCK_ROWS, MiniBlockIds,
    dispatch_u8_width, group_row_count,
};
use crate::codecs::symbol::{
    symbol_early_exit_compare, symbol_early_exit_ends_with, symbol_early_exit_eq,
    symbol_early_exit_eq_ignore_ascii_case, symbol_early_exit_starts_with,
    symbol_early_exit_starts_with_ignore_ascii_case, symbol_streams_cmp, symbol_streams_eq,
};
use crate::errors::RowError;
use crate::util::bitmap::{is_valid_bit, validity_word, word_tail_mask};
use crate::util::bytes::{ascii_eq_ignore_case, ascii_starts_with_ignore_case, slice_contains};
use crate::util::narrow;
use crate::util::scratch::with_query_scratch;

/// Target byte pattern for matching the suffix of a framed residual slice.
enum ResidualSuffixTarget<'a> {
    /// The entire residual must equal `residual_bytes` (when the full needle spans into the prefix).
    Exact { residual_bytes: &'a [u8] },
    /// The residual must end with `suffix` starting at byte offset `start_offset`.
    Tail { suffix: &'a [u8], start_offset: u32 },
}

impl FrseBlock {
    /// Exact uncompressed byte length of `row_id` in strict `O(1)` time (`0` for `NULL` rows).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline(always)]
    pub(in crate::block) fn byte_len_impl(&self, row_id: u32) -> Result<u32, RowError> {
        if row_id >= self.row_count {
            return Err(RowError::id_out_of_bounds(row_id));
        }
        Ok(narrow(self.row_byte_len(row_id as usize)))
    }

    /// Bulk uncompressed byte lengths for `range` written into `output[..range.len()]` (`0` for
    /// `NULL` rows).
    ///
    /// # Errors
    /// Returns [`RowError::RangeOutOfBounds`] if `range` is reversed or ends past
    /// `self.row_count()`, or [`RowError::BufferTooSmall`] if `output.len() < range.len()`.
    pub(in crate::block) fn byte_lengths_range_impl(
        &self,
        range: Range<u32>,
        output: &mut [u32],
    ) -> Result<(), RowError> {
        RowError::check_range(&range, self.row_count)?;
        let len = (range.end - range.start) as usize;
        if output.len() < len {
            return Err(RowError::buffer_too_small(len as u64));
        }
        if len == 0 {
            return Ok(());
        }
        let dst = &mut output[..len];
        let start = range.start as usize;
        let end = range.end as usize;
        match &self.data {
            BlockData::Framed {
                row_out_offsets, ..
            } => {
                if row_out_offsets[start] == row_out_offsets[end] {
                    dst.fill(0);
                    return Ok(());
                }
                // Prefix-sum differences; NULL rows already have zero span.
                let starts = &row_out_offsets[start..end];
                let ends = &row_out_offsets[start + 1..=end];
                for ((out_len, &row_start), &row_end) in dst.iter_mut().zip(starts).zip(ends) {
                    *out_len = row_end - row_start;
                }
            }
            BlockData::WholeDictionary { anchors, ids, .. } => {
                fill_whole_dictionary_byte_lengths(
                    &anchors.get().byte_offsets,
                    ids,
                    self.row_count as usize,
                    start..end,
                    dst,
                );
            }
        }
        Ok(())
    }

    /// Byte length of `row_id`, which the caller guarantees is `< self.row_count()`.
    #[inline(always)]
    pub(in crate::block) fn row_byte_len(&self, row_id: usize) -> usize {
        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                anchors.get().len_of(ids.get(row_id) as usize)
            }
            BlockData::Framed {
                row_out_offsets, ..
            } => row_len(row_out_offsets, row_id),
        }
    }

    /// Exact equality check `row == needle` with SQL `NULL` semantics (`false` if `row_id` is
    /// `NULL`), `O(1)` length reject, 1-hop anchor prefix short-circuit, and token early exit.
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub(in crate::block) fn eq_impl(&self, row_id: u32, needle: &[u8]) -> Result<bool, RowError> {
        Ok(self.is_valid(row_id)? && self.eq_valid(row_id as usize, needle))
    }

    /// Exact inequality check `row != needle` with SQL `NULL` semantics (`false` if `row_id` is
    /// `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub(in crate::block) fn ne_impl(&self, row_id: u32, needle: &[u8]) -> Result<bool, RowError> {
        Ok(self.is_valid(row_id)? && !self.eq_valid(row_id as usize, needle))
    }

    /// Inner equality check assuming `row_id` is known non-null.
    #[inline]
    pub(super) fn eq_valid(&self, row_id: usize, needle: &[u8]) -> bool {
        if needle.is_empty()
            && let BlockData::WholeDictionary { anchors, ids, .. } = &self.data
        {
            return anchors.first_anchor_is_empty() && ids.get(row_id) == 0;
        }
        if self.row_byte_len(row_id) != needle.len() {
            return false;
        }
        if needle.is_empty() {
            return true;
        }
        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                anchors.get().slice(ids.get(row_id) as usize) == needle
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                let prefix_len = if let Some(prefix_frame) = prefix {
                    let prefix_slice = prefix_frame.prefix_slice(row_id);
                    if !needle.starts_with(prefix_slice) {
                        return false;
                    }
                    prefix_slice.len()
                } else {
                    0
                };
                let remaining = &needle[prefix_len..];
                self.residual_eq(residuals, row_out_offsets, row_id, remaining)
            }
        }
    }

    /// Compare `row_id`'s residual against `remaining` (the tail of the needle past the row's
    /// already-verified prefix). Caller must ensure `row_len(row_id) == needle.len()`.
    #[inline]
    pub(super) fn residual_eq(
        &self,
        residuals: &ResidualData,
        row_out_offsets: &[u32],
        row_id: usize,
        remaining: &[u8],
    ) -> bool {
        self.residual_eq_inner::<false>(residuals, row_out_offsets, row_id, remaining)
    }

    /// Exact (`IGNORE_ASCII_CASE = false`) or ASCII case-insensitive (`true`) residual equality
    /// against `remaining` (the tail of the needle past the row's already-verified prefix).
    /// Caller must ensure `row_len(row_id) == prefix_len + remaining.len()`.
    #[inline]
    pub(super) fn residual_eq_inner<const IGNORE_ASCII_CASE: bool>(
        &self,
        residuals: &ResidualData,
        row_out_offsets: &[u32],
        row_id: usize,
        remaining: &[u8],
    ) -> bool {
        if remaining.is_empty() {
            return true;
        }
        match residuals {
            ResidualData::Empty => false,
            ResidualData::Raw {
                byte_offsets,
                payload,
            } => {
                let (payload_start, payload_end) =
                    raw_row_span(byte_offsets.as_deref(), row_out_offsets, row_id);
                let slice = &payload[payload_start..payload_end];
                if IGNORE_ASCII_CASE {
                    ascii_eq_ignore_case(slice, remaining)
                } else {
                    slice == remaining
                }
            }
            ResidualData::Symbol {
                symbol_table,
                token_offsets,
                payload,
            } => {
                let tokens = token_offsets[row_id] as usize..token_offsets[row_id + 1] as usize;
                if IGNORE_ASCII_CASE {
                    symbol_early_exit_eq_ignore_ascii_case(symbol_table, payload, tokens, remaining)
                } else {
                    symbol_early_exit_eq(symbol_table, payload, tokens, remaining)
                }
            }
            ResidualData::Radix(radix) => {
                if IGNORE_ASCII_CASE {
                    self.with_decoded_valid_row(row_id, |decoded| {
                        let tail = &decoded[decoded.len() - remaining.len()..];
                        ascii_eq_ignore_case(tail, remaining)
                    })
                } else {
                    radix.row_eq(row_id, remaining)
                }
            }
        }
    }

    /// Exact row-to-row equality (`WholeDictionary` ID compare or compressed-domain streaming
    /// compare) with SQL `NULL` semantics: returns `false` if either `left_row_id` or
    /// `right_row_id` is `NULL` (even when `left_row_id == right_row_id`).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `left_row_id` or `right_row_id` is
    /// `>= self.row_count()`.
    #[inline]
    pub(in crate::block) fn row_eq_impl(
        &self,
        left_row_id: u32,
        right_row_id: u32,
    ) -> Result<bool, RowError> {
        // `&`, not `&&`: both ids are bounds-checked even when the first row is `NULL`.
        let both_valid = self.is_valid(left_row_id)? & self.is_valid(right_row_id)?;
        Ok(both_valid
            && (left_row_id == right_row_id
                || self.row_eq_valid(left_row_id as usize, right_row_id as usize)))
    }

    /// Inner row-to-row equality assuming `left_row_id` and `right_row_id` are distinct, in bounds,
    /// and non-null.
    fn row_eq_valid(&self, left_row_id: usize, right_row_id: usize) -> bool {
        match &self.data {
            BlockData::WholeDictionary { ids, .. } => ids.get(left_row_id) == ids.get(right_row_id),
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                let left_len = row_len(row_out_offsets, left_row_id);
                let right_len = row_len(row_out_offsets, right_row_id);
                if left_len != right_len {
                    return false;
                }
                let left_prefix = prefix.as_ref().map_or(&[][..], |prefix_frame| {
                    prefix_frame.prefix_slice(left_row_id)
                });
                let right_prefix = prefix.as_ref().map_or(&[][..], |prefix_frame| {
                    prefix_frame.prefix_slice(right_row_id)
                });
                // Equal prefixes reduce row equality to residual equality, compared encoded.
                // Different prefixes can still spell equal rows (prefix `ab` plus residual `c`
                // equals prefix `a` plus residual `bc`), so those rows decode and compare whole.
                if left_prefix == right_prefix {
                    assert!(
                        left_prefix.len() <= left_len,
                        "a row's shared prefix is part of the row"
                    );
                    let residual_len = left_len - left_prefix.len();
                    if residual_len == 0 {
                        return true;
                    }
                    if let Some(matched) = row_eq_encoded_residuals(
                        residuals,
                        row_out_offsets,
                        left_row_id,
                        right_row_id,
                    ) {
                        return matched;
                    }
                }
                self.with_decoded_valid_row_pair(left_row_id, right_row_id, <[u8]>::eq)
            }
        }
    }

    /// Vectorized batch hashing across all rows using a caller-supplied hash function `hasher`
    /// (e.g. `ahash`, `xxh3`, `wyhash`, `SipHash`, or DuckDB/DataFusion join hashers).
    ///
    /// - For `WholeDictionary`, invokes `hasher` **once per distinct dictionary entry** and
    ///   broadcasts the resulting hashes across all `row_count` rows.
    /// - For `Direct + Raw`, hashes each row slice in place with zero copy.
    /// - For other framed modes, decodes in L1/L2-friendly row- and byte-bounded streaming batches
    ///   and hashes directly.
    /// - For `NULL` rows, writes `0u64` without invoking `hasher`.
    ///
    /// # Panics
    /// Panics only if an internal invariant is broken, which is a bug in this crate; never on
    /// caller input. A panic from `hasher` itself propagates.
    #[inline]
    pub(in crate::block) fn hash_all_with_impl<F>(&self, output: &mut Vec<u64>, mut hasher: F)
    where
        F: FnMut(&[u8]) -> u64,
    {
        output.clear();
        let row_count = self.row_count as usize;
        if row_count == 0 {
            return;
        }
        output.reserve(row_count);
        let validity = self.validity.as_deref();

        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                hash_whole_dictionary_with(anchors.get(), ids, row_count, validity, output, hasher);
            }
            BlockData::Framed {
                prefix: None,
                residuals: ResidualData::Empty,
                ..
            } => {
                let empty_hash = if self.valid_count() > 0 {
                    hasher(b"")
                } else {
                    0
                };
                match validity {
                    None => output.resize(row_count, empty_hash),
                    Some(bits) => {
                        output.extend((0..row_count).map(|row_index| {
                            if is_valid_bit(Some(bits), row_index) {
                                empty_hash
                            } else {
                                0
                            }
                        }));
                    }
                }
            }
            BlockData::Framed {
                row_out_offsets, ..
            } => {
                self.for_each_decoded_batch(
                    row_out_offsets,
                    |batch_range, batch_byte_base, batch_bytes| {
                        let starts = &row_out_offsets[batch_range.start..batch_range.end];
                        let ends = &row_out_offsets[batch_range.start + 1..=batch_range.end];
                        match validity {
                            None => {
                                output.extend(starts.iter().zip(ends).map(|(&start, &end)| {
                                    let row_start = start as usize - batch_byte_base;
                                    let row_end = end as usize - batch_byte_base;
                                    hasher(&batch_bytes[row_start..row_end])
                                }));
                            }
                            Some(bits) => {
                                let base_row = batch_range.start;
                                output.extend(starts.iter().zip(ends).enumerate().map(
                                    |(offset, (&start, &end))| {
                                        if is_valid_bit(Some(bits), base_row + offset) {
                                            let row_start = start as usize - batch_byte_base;
                                            let row_end = end as usize - batch_byte_base;
                                            hasher(&batch_bytes[row_start..row_end])
                                        } else {
                                            0
                                        }
                                    },
                                ));
                            }
                        }
                    },
                );
            }
        }
        assert_eq!(output.len(), row_count, "every row gets exactly one hash");
    }

    /// Exact prefix check `row.starts_with(prefix)` with SQL `NULL` semantics (`false` if `row_id`
    /// is `NULL`), anchor short-circuit, and early exit.
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub(in crate::block) fn starts_with_impl(
        &self,
        row_id: u32,
        prefix_needle: &[u8],
    ) -> Result<bool, RowError> {
        Ok(self.is_valid(row_id)? && self.starts_with_valid(row_id as usize, prefix_needle))
    }

    #[inline]
    pub(super) fn starts_with_valid(&self, row_id: usize, prefix_needle: &[u8]) -> bool {
        if prefix_needle.is_empty() {
            return true;
        }
        if self.row_byte_len(row_id) < prefix_needle.len() {
            return false;
        }
        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => anchors
                .get()
                .slice(ids.get(row_id) as usize)
                .starts_with(prefix_needle),
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                let prefix_slice = prefix
                    .as_ref()
                    .map_or(&[][..], |prefix_frame| prefix_frame.prefix_slice(row_id));
                let common_len = prefix_slice.len().min(prefix_needle.len());
                if prefix_slice[..common_len] != prefix_needle[..common_len] {
                    return false;
                }
                if prefix_needle.len() <= prefix_slice.len() {
                    return true;
                }
                let remaining = &prefix_needle[prefix_slice.len()..];
                self.residual_starts_with(residuals, row_out_offsets, row_id, remaining)
            }
        }
    }

    /// Check whether `row_id`'s residual starts with `remaining` (the tail of the prefix past the
    /// row's already-verified prefix). Caller must ensure `row_len(row_id) >= full_prefix.len()`.
    #[inline]
    pub(super) fn residual_starts_with(
        &self,
        residuals: &ResidualData,
        row_out_offsets: &[u32],
        row_id: usize,
        remaining: &[u8],
    ) -> bool {
        self.residual_starts_with_inner::<false>(residuals, row_out_offsets, row_id, 0, remaining)
    }

    /// Exact (`IGNORE_ASCII_CASE = false`) or ASCII case-insensitive (`true`) check whether
    /// `row_id`'s residual (starting at `prefix_len`) starts with `remaining`.
    /// Caller must ensure `row_len(row_id) >= prefix_len + remaining.len()`.
    #[inline]
    pub(super) fn residual_starts_with_inner<const IGNORE_ASCII_CASE: bool>(
        &self,
        residuals: &ResidualData,
        row_out_offsets: &[u32],
        row_id: usize,
        prefix_len: usize,
        remaining: &[u8],
    ) -> bool {
        if remaining.is_empty() {
            return true;
        }
        match residuals {
            ResidualData::Empty => false,
            ResidualData::Raw {
                byte_offsets,
                payload,
            } => {
                let (payload_start, payload_end) =
                    raw_row_span(byte_offsets.as_deref(), row_out_offsets, row_id);
                let slice = &payload[payload_start..payload_end];
                if IGNORE_ASCII_CASE {
                    ascii_starts_with_ignore_case(slice, remaining)
                } else {
                    slice.starts_with(remaining)
                }
            }
            ResidualData::Symbol {
                symbol_table,
                token_offsets,
                payload,
            } => {
                let tokens = token_offsets[row_id] as usize..token_offsets[row_id + 1] as usize;
                if IGNORE_ASCII_CASE {
                    symbol_early_exit_starts_with_ignore_ascii_case(
                        symbol_table,
                        payload,
                        tokens,
                        remaining,
                    )
                } else {
                    symbol_early_exit_starts_with(symbol_table, payload, tokens, remaining)
                }
            }
            ResidualData::Radix(radix) => {
                if IGNORE_ASCII_CASE {
                    self.with_decoded_valid_row(row_id, |decoded| {
                        ascii_starts_with_ignore_case(&decoded[prefix_len..], remaining)
                    })
                } else {
                    radix.row_starts_with(row_id, remaining)
                }
            }
        }
    }

    /// Exact suffix check `row.ends_with(suffix)` with SQL `NULL` semantics (`false` if `row_id`
    /// is `NULL`) and `O(|suffix|)` backward token early exit on `Symbol` blocks.
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub(in crate::block) fn ends_with_impl(
        &self,
        row_id: u32,
        suffix_needle: &[u8],
    ) -> Result<bool, RowError> {
        Ok(self.is_valid(row_id)? && self.ends_with_valid(row_id as usize, suffix_needle))
    }

    #[inline]
    pub(super) fn ends_with_valid(&self, row_id: usize, suffix_needle: &[u8]) -> bool {
        if suffix_needle.is_empty() {
            return true;
        }
        let total_len = self.row_byte_len(row_id);
        if total_len < suffix_needle.len() {
            return false;
        }
        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => anchors
                .get()
                .slice(ids.get(row_id) as usize)
                .ends_with(suffix_needle),
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                let prefix_slice = prefix
                    .as_ref()
                    .map_or(&[][..], |prefix_frame| prefix_frame.prefix_slice(row_id));
                let residual_len = total_len - prefix_slice.len();
                if suffix_needle.len() <= residual_len {
                    self.residual_matches_suffix(
                        residuals,
                        row_out_offsets,
                        row_id,
                        ResidualSuffixTarget::Tail {
                            suffix: suffix_needle,
                            start_offset: narrow(residual_len - suffix_needle.len()),
                        },
                    )
                } else {
                    let needed_prefix_len = suffix_needle.len() - residual_len;
                    if !prefix_slice.ends_with(&suffix_needle[..needed_prefix_len]) {
                        return false;
                    }
                    let remaining_suffix = &suffix_needle[needed_prefix_len..];
                    if remaining_suffix.is_empty() {
                        return true;
                    }
                    self.residual_matches_suffix(
                        residuals,
                        row_out_offsets,
                        row_id,
                        ResidualSuffixTarget::Exact {
                            residual_bytes: remaining_suffix,
                        },
                    )
                }
            }
        }
    }

    fn residual_matches_suffix(
        &self,
        residuals: &ResidualData,
        row_out_offsets: &[u32],
        row_id: usize,
        target: ResidualSuffixTarget<'_>,
    ) -> bool {
        let (target_bytes, placement) = match target {
            ResidualSuffixTarget::Exact { residual_bytes } => {
                (residual_bytes, SuffixPlacement::Whole)
            }
            ResidualSuffixTarget::Tail {
                suffix,
                start_offset,
            } => (suffix, SuffixPlacement::Tail { start_offset }),
        };
        let exact = matches!(placement, SuffixPlacement::Whole);
        match residuals {
            ResidualData::Empty => false,
            ResidualData::Raw {
                byte_offsets,
                payload,
            } => {
                let (payload_start, payload_end) =
                    raw_row_span(byte_offsets.as_deref(), row_out_offsets, row_id);
                if exact {
                    &payload[payload_start..payload_end] == target_bytes
                } else {
                    payload[payload_start..payload_end].ends_with(target_bytes)
                }
            }
            ResidualData::Symbol {
                symbol_table,
                token_offsets,
                payload,
            } => {
                let (token_start, token_end) = (
                    token_offsets[row_id] as usize,
                    token_offsets[row_id + 1] as usize,
                );
                if exact {
                    symbol_early_exit_eq(
                        symbol_table,
                        payload,
                        token_start..token_end,
                        target_bytes,
                    )
                } else {
                    symbol_early_exit_ends_with(
                        symbol_table,
                        payload,
                        token_start..token_end,
                        target_bytes,
                    )
                }
            }
            ResidualData::Radix(radix) => radix.row_matches_suffix(row_id, target_bytes, placement),
        }
    }

    /// Lexicographic comparison `row.cmp(bound)` returning `None` if `row_id` is `NULL`, with
    /// anchor short-circuit and token early exit.
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub(in crate::block) fn compare_bound_impl(
        &self,
        row_id: u32,
        bound: &[u8],
    ) -> Result<Option<Ordering>, RowError> {
        Ok(self
            .is_valid(row_id)?
            .then(|| self.compare_bound_valid(row_id as usize, bound)))
    }

    #[inline]
    pub(super) fn compare_bound_valid(&self, row_id: usize, bound: &[u8]) -> Ordering {
        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                if bound.is_empty() {
                    if anchors.first_anchor_is_empty() && ids.get(row_id) == 0 {
                        Ordering::Equal
                    } else {
                        Ordering::Greater
                    }
                } else {
                    anchors.get().slice(ids.get(row_id) as usize).cmp(bound)
                }
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                let prefix_slice = prefix
                    .as_ref()
                    .map_or(&[][..], |prefix_frame| prefix_frame.prefix_slice(row_id));
                let common_len = prefix_slice.len().min(bound.len());
                let prefix_order = prefix_slice[..common_len].cmp(&bound[..common_len]);
                if prefix_order != Ordering::Equal {
                    return prefix_order;
                }
                let total_len = row_len(row_out_offsets, row_id);
                if bound.len() <= prefix_slice.len() {
                    return total_len.cmp(&bound.len());
                }
                self.residual_compare(
                    residuals,
                    row_out_offsets,
                    row_id,
                    prefix_slice.len(),
                    bound,
                )
            }
        }
    }

    /// Compare `row_id`'s residual lexicographically against `&full_bound[prefix_len..]` (the tail
    /// of `full_bound` past the row's already-verified `prefix_len`-byte prefix).
    #[inline]
    pub(super) fn residual_compare(
        &self,
        residuals: &ResidualData,
        row_out_offsets: &[u32],
        row_id: usize,
        prefix_len: usize,
        full_bound: &[u8],
    ) -> Ordering {
        let residual_len = row_len(row_out_offsets, row_id) - prefix_len;
        let remaining_bound = &full_bound[prefix_len..];
        if residual_len == 0 {
            return if remaining_bound.is_empty() {
                Ordering::Equal
            } else {
                Ordering::Less
            };
        }
        match residuals {
            ResidualData::Empty => {
                if remaining_bound.is_empty() {
                    Ordering::Equal
                } else {
                    Ordering::Less
                }
            }
            ResidualData::Raw {
                byte_offsets,
                payload,
            } => {
                let (payload_start, payload_end) =
                    raw_row_span(byte_offsets.as_deref(), row_out_offsets, row_id);
                payload[payload_start..payload_end].cmp(remaining_bound)
            }
            ResidualData::Symbol {
                symbol_table,
                token_offsets,
                payload,
            } => symbol_early_exit_compare(
                symbol_table,
                payload,
                token_offsets[row_id] as usize..token_offsets[row_id + 1] as usize,
                remaining_bound,
            ),
            ResidualData::Radix(radix) => {
                if let Some(order) = radix.row_compare(row_id, residual_len, remaining_bound) {
                    order
                } else {
                    self.with_decoded_valid_row(row_id, |decoded| decoded.cmp(full_bound))
                }
            }
        }
    }

    /// Exact lexicographic less-than check `row < bound` (`false` if `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub(in crate::block) fn lt_impl(&self, row_id: u32, bound: &[u8]) -> Result<bool, RowError> {
        Ok(self.compare_bound_impl(row_id, bound)? == Some(Ordering::Less))
    }

    /// Exact lexicographic less-than-or-equal check `row <= bound` (`false` if `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub(in crate::block) fn le_impl(&self, row_id: u32, bound: &[u8]) -> Result<bool, RowError> {
        Ok(matches!(
            self.compare_bound_impl(row_id, bound)?,
            Some(Ordering::Less | Ordering::Equal)
        ))
    }

    /// Exact lexicographic greater-than check `row > bound` (`false` if `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub(in crate::block) fn gt_impl(&self, row_id: u32, bound: &[u8]) -> Result<bool, RowError> {
        Ok(self.compare_bound_impl(row_id, bound)? == Some(Ordering::Greater))
    }

    /// Exact lexicographic greater-than-or-equal check `row >= bound` (`false` if `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub(in crate::block) fn ge_impl(&self, row_id: u32, bound: &[u8]) -> Result<bool, RowError> {
        Ok(matches!(
            self.compare_bound_impl(row_id, bound)?,
            Some(Ordering::Greater | Ordering::Equal)
        ))
    }

    /// Exact lexicographic comparison between two rows in this block (`None` if either is `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `left_row_id` or `right_row_id` is
    /// `>= self.row_count()`.
    #[inline]
    pub(in crate::block) fn compare_rows_impl(
        &self,
        left_row_id: u32,
        right_row_id: u32,
    ) -> Result<Option<Ordering>, RowError> {
        // `&`, not `&&`: both ids are bounds-checked even when the first row is `NULL`.
        if !(self.is_valid(left_row_id)? & self.is_valid(right_row_id)?) {
            return Ok(None);
        }
        if left_row_id == right_row_id {
            return Ok(Some(Ordering::Equal));
        }
        let (left_row_index, right_row_index) = (left_row_id as usize, right_row_id as usize);
        let order = match &self.data {
            BlockData::WholeDictionary { ids, .. } => {
                ids.get(left_row_index).cmp(&ids.get(right_row_index))
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => self.compare_framed_rows(
                prefix.as_ref(),
                row_out_offsets,
                residuals,
                left_row_index,
                right_row_index,
            ),
        };
        Ok(Some(order))
    }

    fn compare_framed_rows(
        &self,
        prefix: Option<&super::super::PrefixFrame>,
        row_out_offsets: &[u32],
        residuals: &ResidualData,
        left_row_index: usize,
        right_row_index: usize,
    ) -> Ordering {
        let prefix_len = if let Some(prefix_frame) = prefix {
            let left_prefix = prefix_frame.prefix_slice(left_row_index);
            let right_prefix = prefix_frame.prefix_slice(right_row_index);
            let common_len = left_prefix.len().min(right_prefix.len());
            let prefix_order = left_prefix[..common_len].cmp(&right_prefix[..common_len]);
            if prefix_order != Ordering::Equal {
                return prefix_order;
            }
            if left_prefix.len() != right_prefix.len() {
                // Proper-prefix pair: never decide from prefix length alone
                // (e.g. ("ab", "cd") > ("abc", "a") despite len("ab") < len("abc")).
                return self.with_decoded_valid_row_pair(
                    left_row_index,
                    right_row_index,
                    <[u8]>::cmp,
                );
            }
            left_prefix.len()
        } else {
            0
        };
        if let Some(order) = compare_encoded_residuals(
            residuals,
            row_out_offsets,
            prefix_len,
            left_row_index,
            right_row_index,
        ) {
            return order;
        }
        self.with_decoded_valid_row_pair(left_row_index, right_row_index, <[u8]>::cmp)
    }

    /// Exact single-row substring check `row.contains(needle)` (`false` if `row_id` is `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub(in crate::block) fn contains_impl(
        &self,
        row_id: u32,
        needle: &[u8],
    ) -> Result<bool, RowError> {
        if !self.is_valid(row_id)? {
            return Ok(false);
        }
        if needle.is_empty() {
            return Ok(true);
        }
        let row_index = row_id as usize;
        if self.row_byte_len(row_index) < needle.len() {
            return Ok(false);
        }
        let matched = match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                slice_contains(anchors.get().slice(ids.get(row_index) as usize), needle)
            }
            BlockData::Framed {
                prefix: None,
                residuals: ResidualData::Empty,
                ..
            } => false,
            BlockData::Framed {
                prefix: None,
                row_out_offsets,
                residuals:
                    ResidualData::Raw {
                        byte_offsets,
                        payload,
                    },
            } => {
                let (payload_start, payload_end) =
                    raw_row_span(byte_offsets.as_deref(), row_out_offsets, row_index);
                slice_contains(&payload[payload_start..payload_end], needle)
            }
            BlockData::Framed { .. } => {
                self.with_decoded_valid_row(row_index, |decoded| slice_contains(decoded, needle))
            }
        };
        Ok(matched)
    }
}

/// Build a 256-entry anchor byte-length lookup table for `bit_width <= 8` (`anchor_count <= 256`).
#[inline]
fn build_u8_anchor_len_lut(anchor_offsets: &[u32]) -> [u32; 256] {
    let mut len_lut = [0u32; 256];
    let anchor_count = anchor_offsets.len() - 1;
    for (slot, pair) in len_lut[..anchor_count]
        .iter_mut()
        .zip(anchor_offsets.windows(2))
    {
        *slot = pair[1] - pair[0];
    }
    len_lut
}

/// Fill `output` with the uncompressed byte lengths for `range` in a `WholeDictionary` block.
///
/// `NULL` rows map to anchor `0` (`""`, length `0`), so no separate validity pass is required.
fn fill_whole_dictionary_byte_lengths(
    anchor_offsets: &[u32],
    ids: &MiniBlockIds,
    row_count: usize,
    range: Range<usize>,
    output: &mut [u32],
) {
    match ids.bit_width() {
        0 => output.fill(anchor_offsets[1] - anchor_offsets[0]),
        1 => {
            let lens = [
                anchor_offsets[1] - anchor_offsets[0],
                anchor_offsets[2] - anchor_offsets[1],
            ];
            fill_whole_dictionary_byte_lengths_loop(
                anchor_offsets,
                ids,
                row_count,
                range,
                output,
                |group_index, _group_len, lane, out_slice, _group_ids| {
                    let word = ids.packed_u1_word(group_index) >> lane;
                    for (i, out_len) in out_slice.iter_mut().enumerate() {
                        *out_len = lens[((word >> i) & 1) as usize];
                    }
                },
            );
        }
        bw @ 2..=8 if output.len() >= MINI_BLOCK_ROWS => {
            let len_lut = build_u8_anchor_len_lut(anchor_offsets);
            let mut u8_buf = [0u8; MINI_BLOCK_ROWS];
            dispatch_u8_width!(bw, WIDTH => {
                fill_whole_dictionary_byte_lengths_loop(
                    anchor_offsets,
                    ids,
                    row_count,
                    range,
                    output,
                    |group_index, group_len, lane, out_slice, _group_ids| {
                        fill_packed_byte_lengths_u8::<WIDTH>(
                            ids,
                            &len_lut,
                            (group_index, group_len, lane),
                            out_slice,
                            &mut u8_buf,
                        );
                    },
                );
            });
        }
        _ => fill_whole_dictionary_byte_lengths_loop(
            anchor_offsets,
            ids,
            row_count,
            range,
            output,
            |group_index, group_len, lane, out_slice, group_ids| {
                fill_packed_byte_lengths_wide(
                    anchor_offsets,
                    ids,
                    (group_index, group_len, lane),
                    out_slice,
                    group_ids,
                );
            },
        ),
    }
}

#[inline(always)]
fn fill_packed_byte_lengths_u8<const WIDTH: usize>(
    ids: &MiniBlockIds,
    len_lut: &[u32; 256],
    (group_index, group_len, lane): (usize, usize, usize),
    out_slice: &mut [u32],
    u8_buf: &mut [u8; MINI_BLOCK_ROWS],
) {
    let take = out_slice.len();
    let packed: &[u8] = if WIDTH == 8 {
        &ids.packed_u8_group(group_index, group_len)[lane..lane + take]
    } else if take <= 4 {
        for (i, out_len) in out_slice.iter_mut().enumerate() {
            let id = ids.read_packed_lane(group_index, lane + i) as usize;
            *out_len = len_lut[id & 0xFF];
        }
        return;
    } else {
        ids.unpack_group_u8_const::<WIDTH>(group_index, group_len, u8_buf);
        &u8_buf[lane..lane + take]
    };
    for (out_len, &anchor_id) in out_slice.iter_mut().zip(packed) {
        *out_len = len_lut[usize::from(anchor_id)];
    }
}

#[inline(always)]
fn fill_packed_byte_lengths_wide(
    anchor_offsets: &[u32],
    ids: &MiniBlockIds,
    (group_index, group_len, lane): (usize, usize, usize),
    out_slice: &mut [u32],
    group_ids: &mut [u32; MINI_BLOCK_ROWS],
) {
    let take = out_slice.len();
    if take <= 4 {
        for (i, out_len) in out_slice.iter_mut().enumerate() {
            let id = ids.read_packed_lane(group_index, lane + i) as usize;
            *out_len = anchor_offsets[id + 1] - anchor_offsets[id];
        }
    } else {
        ids.unpack_group(group_index, group_len, group_ids);
        for (out_len, &anchor_id) in out_slice.iter_mut().zip(&group_ids[lane..lane + take]) {
            let id = anchor_id as usize;
            *out_len = anchor_offsets[id + 1] - anchor_offsets[id];
        }
    }
}

#[inline(always)]
fn fill_whole_dictionary_byte_lengths_loop(
    anchor_offsets: &[u32],
    ids: &MiniBlockIds,
    row_count: usize,
    range: Range<usize>,
    output: &mut [u32],
    mut fill_packed: impl FnMut(usize, usize, usize, &mut [u32], &mut [u32; MINI_BLOCK_ROWS]),
) {
    let mut row_offset = range.start;
    let range_end = range.end;
    let mut out_offset = 0usize;
    let mut group_ids = [0u32; MINI_BLOCK_ROWS];
    while row_offset < range_end {
        let group_index = row_offset >> MINI_BLOCK_ROW_SHIFT;
        let lane = row_offset & MINI_BLOCK_ROW_MASK;
        let group_len = group_row_count(row_count, group_index);
        let take = (group_len - lane).min(range_end - row_offset);
        let out_slice = &mut output[out_offset..out_offset + take];
        match ids.group_kind(group_index) {
            GroupKind::Constant(constant_id) => {
                let id = constant_id as usize;
                let byte_len = anchor_offsets[id + 1] - anchor_offsets[id];
                out_slice.fill(byte_len);
            }
            GroupKind::Sparse {
                base_id,
                exception_mask,
            } => {
                let base_idx = base_id as usize;
                let base_len = anchor_offsets[base_idx + 1] - anchor_offsets[base_idx];
                out_slice.fill(base_len);

                let lower_mask = (1u64 << lane) - 1;
                let upper_mask = u64::MAX >> (MINI_BLOCK_ROWS - (lane + take));
                let mut mask = exception_mask & upper_mask & !lower_mask;
                if mask != 0 {
                    let exception_count = exception_mask.count_ones() as usize;
                    ids.unpack_sparse_exceptions(group_index, exception_count, &mut group_ids);
                    let mut exc_idx = (exception_mask & lower_mask).count_ones() as usize;
                    while mask != 0 {
                        let exc_lane = mask.trailing_zeros() as usize;
                        let id = group_ids[exc_idx] as usize;
                        out_slice[exc_lane - lane] = anchor_offsets[id + 1] - anchor_offsets[id];
                        exc_idx += 1;
                        mask &= mask - 1;
                    }
                }
            }
            GroupKind::Packed => {
                fill_packed(group_index, group_len, lane, out_slice, &mut group_ids);
            }
        }
        row_offset += take;
        out_offset += take;
    }
    assert_eq!(
        out_offset,
        output.len(),
        "the group walk writes exactly one byte length per requested row"
    );
}

/// Hash each `WholeDictionary` anchor once with `hasher` and broadcast the hashes to all
/// `row_count` rows (`0` for `NULL` rows).
fn hash_whole_dictionary_with(
    anchors: &AnchorTable<Sorted>,
    ids: &MiniBlockIds,
    row_count: usize,
    validity: Option<&[u8]>,
    output: &mut Vec<u64>,
    mut hasher: impl FnMut(&[u8]) -> u64,
) {
    with_query_scratch(
        |scratch| &scratch.anchor_hash,
        |anchor_hashes| {
            anchor_hashes.clear();
            anchor_hashes.extend(
                (0..anchors.count()).map(|anchor_index| hasher(anchors.slice(anchor_index))),
            );
            broadcast_whole_dictionary_hashes(anchor_hashes, ids, row_count, validity, output);
        },
    );
}

/// Broadcast per-anchor 64-bit hashes across all 64-row mini-blocks (`0` for `NULL` rows).
fn broadcast_whole_dictionary_hashes(
    anchor_hashes: &[u64],
    ids: &MiniBlockIds,
    row_count: usize,
    validity: Option<&[u8]>,
    out: &mut Vec<u64>,
) {
    out.clear();
    out.reserve(row_count);
    match ids.bit_width() {
        1 => {
            let hashes = [anchor_hashes[0], anchor_hashes[1]];
            broadcast_whole_dictionary_hashes_loop(
                anchor_hashes,
                ids,
                row_count,
                validity,
                out,
                |group_index, count, valid_word, all_valid, _group_ids, out| {
                    let word = ids.packed_u1_word(group_index);
                    extend_masked_hashes(
                        out,
                        valid_word,
                        all_valid,
                        (0..count).map(|lane| hashes[((word >> lane) & 1) as usize]),
                    );
                },
            );
        }
        bw @ 2..=8 => {
            let mut hash_lut = [0u64; 256];
            hash_lut[..anchor_hashes.len()].copy_from_slice(anchor_hashes);
            let mut u8_buf = [0u8; MINI_BLOCK_ROWS];
            dispatch_u8_width!(bw, WIDTH => {
                broadcast_whole_dictionary_hashes_loop(
                    anchor_hashes,
                    ids,
                    row_count,
                    validity,
                    out,
                    |group_index, count, valid_word, all_valid, _group_ids, out| {
                        let packed: &[u8] = if WIDTH == 8 {
                            ids.packed_u8_group(group_index, count)
                        } else {
                            ids.unpack_group_u8_const::<WIDTH>(group_index, count, &mut u8_buf);
                            &u8_buf[..count]
                        };
                        extend_masked_hashes(
                            out,
                            valid_word,
                            all_valid,
                            packed.iter().map(|&id| hash_lut[usize::from(id)]),
                        );
                    },
                );
            });
        }
        _ => broadcast_whole_dictionary_hashes_loop(
            anchor_hashes,
            ids,
            row_count,
            validity,
            out,
            |group_index, count, valid_word, all_valid, group_ids, out| {
                ids.unpack_group(group_index, count, group_ids);
                extend_masked_hashes(
                    out,
                    valid_word,
                    all_valid,
                    group_ids[..count]
                        .iter()
                        .map(|&id| anchor_hashes[id as usize]),
                );
            },
        ),
    }
}

#[inline(always)]
fn extend_masked_hashes(
    out: &mut Vec<u64>,
    valid_word: u64,
    all_valid: bool,
    hashes: impl Iterator<Item = u64>,
) {
    if all_valid {
        out.extend(hashes);
    } else {
        out.extend(hashes.enumerate().map(|(lane, hash)| {
            if ((valid_word >> lane) & 1) != 0 {
                hash
            } else {
                0
            }
        }));
    }
}

#[inline(always)]
fn broadcast_whole_dictionary_hashes_loop(
    anchor_hashes: &[u64],
    ids: &MiniBlockIds,
    row_count: usize,
    validity: Option<&[u8]>,
    out: &mut Vec<u64>,
    mut broadcast_packed: impl FnMut(
        usize,
        usize,
        u64,
        bool,
        &mut [u32; MINI_BLOCK_ROWS],
        &mut Vec<u64>,
    ),
) {
    let mut group_ids = [0u32; MINI_BLOCK_ROWS];
    for group_index in 0..ids.group_count() {
        let count = group_row_count(row_count, group_index);
        let valid_word = validity_word(validity, group_index, row_count);
        let all_valid = valid_word == word_tail_mask(count);
        match ids.group_kind(group_index) {
            GroupKind::Constant(constant_id) => {
                let constant_hash = anchor_hashes[constant_id as usize];
                if all_valid {
                    out.resize(out.len() + count, constant_hash);
                } else {
                    out.extend((0..count).map(|lane| {
                        if ((valid_word >> lane) & 1) != 0 {
                            constant_hash
                        } else {
                            0
                        }
                    }));
                }
            }
            GroupKind::Packed => {
                broadcast_packed(
                    group_index,
                    count,
                    valid_word,
                    all_valid,
                    &mut group_ids,
                    out,
                );
            }
            kind @ GroupKind::Sparse { .. } => {
                ids.unpack_group_ids(group_index, count, kind, &mut group_ids);
                if all_valid {
                    out.extend(
                        group_ids[..count]
                            .iter()
                            .map(|&anchor_id| anchor_hashes[anchor_id as usize]),
                    );
                } else {
                    out.extend(
                        group_ids[..count]
                            .iter()
                            .enumerate()
                            .map(|(lane, &anchor_id)| {
                                if ((valid_word >> lane) & 1) != 0 {
                                    anchor_hashes[anchor_id as usize]
                                } else {
                                    0
                                }
                            }),
                    );
                }
            }
        }
    }
    assert_eq!(
        out.len(),
        row_count,
        "the 64-row groups cover every row exactly once"
    );
}

/// Compare two valid rows' residuals in encoded form when their prefixes are equal; returns `None`
/// when a PFOR radix exception requires falling back to decoding.
fn row_eq_encoded_residuals(
    residuals: &ResidualData,
    row_out_offsets: &[u32],
    left_row_id: usize,
    right_row_id: usize,
) -> Option<bool> {
    match residuals {
        ResidualData::Empty => Some(true),
        ResidualData::Raw {
            byte_offsets,
            payload,
        } => {
            let (left_start, left_end) =
                raw_row_span(byte_offsets.as_deref(), row_out_offsets, left_row_id);
            let (right_start, right_end) =
                raw_row_span(byte_offsets.as_deref(), row_out_offsets, right_row_id);
            Some(payload[left_start..left_end] == payload[right_start..right_end])
        }
        ResidualData::Symbol {
            symbol_table,
            token_offsets,
            payload,
        } => {
            let left_tokens =
                token_offsets[left_row_id] as usize..token_offsets[left_row_id + 1] as usize;
            let right_tokens =
                token_offsets[right_row_id] as usize..token_offsets[right_row_id + 1] as usize;
            Some(symbol_streams_eq(
                symbol_table,
                payload,
                left_tokens,
                right_tokens,
            ))
        }
        ResidualData::Radix(radix) => radix.row_pair_eq(left_row_id, right_row_id),
    }
}

/// Lexicographically compare two valid rows' residuals in encoded form when their prefixes are
/// equal; returns `None` when a PFOR radix exception requires falling back to decoding.
fn compare_encoded_residuals(
    residuals: &ResidualData,
    row_out_offsets: &[u32],
    prefix_len: usize,
    left_row_index: usize,
    right_row_index: usize,
) -> Option<Ordering> {
    match residuals {
        ResidualData::Empty => Some(Ordering::Equal),
        ResidualData::Raw {
            byte_offsets,
            payload,
        } => {
            let (left_start, left_end) =
                raw_row_span(byte_offsets.as_deref(), row_out_offsets, left_row_index);
            let (right_start, right_end) =
                raw_row_span(byte_offsets.as_deref(), row_out_offsets, right_row_index);
            Some(payload[left_start..left_end].cmp(&payload[right_start..right_end]))
        }
        ResidualData::Symbol {
            symbol_table,
            token_offsets,
            payload,
        } => {
            let left_tokens =
                token_offsets[left_row_index] as usize..token_offsets[left_row_index + 1] as usize;
            let right_tokens = token_offsets[right_row_index] as usize
                ..token_offsets[right_row_index + 1] as usize;
            Some(symbol_streams_cmp(
                symbol_table,
                payload,
                left_tokens,
                right_tokens,
            ))
        }
        ResidualData::Radix(radix) => {
            let left_residual_len = row_len(row_out_offsets, left_row_index) - prefix_len;
            let right_residual_len = row_len(row_out_offsets, right_row_index) - prefix_len;
            if left_residual_len == 0 || right_residual_len == 0 {
                return Some(left_residual_len.cmp(&right_residual_len));
            }
            radix.row_pair_cmp(
                left_row_index,
                left_residual_len,
                right_row_index,
                right_residual_len,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::util::narrow;
    use crate::{EncodeInput, EncodeOptions, FrseBlock, FrseCodec, ReadOptions};

    fn build_narrow_dict_rows(bw: u8) -> (Vec<String>, Vec<usize>, Vec<u8>) {
        let distinct = if bw == 0 { 1usize } else { 1usize << bw };
        let dict: Vec<String> = (0..distinct)
            .map(|i| format!("k{i}_{}", "x".repeat(i % 13)))
            .collect();
        let seed_len = 229usize;
        let mut seed_ids = Vec::with_capacity(seed_len);
        for r in 0..seed_len {
            let group = r / 64;
            let lane = r % 64;
            let id = if bw == 0 {
                0
            } else {
                match group {
                    0 => (lane * 7 + 1) % distinct,
                    1 => distinct - 1,
                    2 => match lane {
                        3 => distinct - 1,
                        47 => 1.min(distinct - 1),
                        _ => 0,
                    },
                    _ => (r * 13 + 5) % distinct,
                }
            };
            seed_ids.push(id);
        }
        let mut ids = seed_ids.clone();
        while ids.len() < (distinct * 6).max(seed_len) + 193 {
            ids.extend_from_slice(&seed_ids);
        }
        let target_len = ids.len() - (ids.len() % 64) + 37;
        ids.truncate(target_len);
        for (i, slot) in ids.iter_mut().enumerate().take(distinct) {
            *slot = i;
        }
        let mut validity = vec![0u8; ids.len().div_ceil(8)];
        for r in 0..ids.len() {
            if r % 7 != 0 {
                validity[r / 8] |= 1u8 << (r % 8);
            }
        }
        (dict, ids, validity)
    }

    fn fnv1a(bytes: &[u8]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }

    fn assert_narrow_dict_block_parity(
        bw: u8,
        nullable: bool,
        rows: &[&[u8]],
        validity: &[u8],
        lazy: &FrseBlock,
    ) {
        let row_count_u32: u32 = narrow(rows.len());
        let is_valid = |r: usize| !nullable || ((validity[r / 8] >> (r % 8)) & 1) != 0;

        let expected_lens: Vec<u32> = rows
            .iter()
            .enumerate()
            .map(|(r, s)| if is_valid(r) { narrow(s.len()) } else { 0 })
            .collect();
        assert_eq!(
            lazy.total_raw_bytes(),
            expected_lens.iter().sum::<u32>(),
            "bw={bw} nullable={nullable} total_raw_bytes"
        );

        let mut got_lens = vec![0u32; rows.len()];
        lazy.rows()
            .byte_lengths(&mut got_lens)
            .expect("byte_lengths");
        assert_eq!(got_lens, expected_lens, "bw={bw} nullable={nullable}");

        for range in [
            0u32..3,
            62..66,
            63..131,
            (row_count_u32 - 39)..row_count_u32,
        ] {
            let mut slice_lens = vec![0u32; (range.end - range.start) as usize];
            lazy.rows()
                .byte_lengths_range(range.clone(), &mut slice_lens)
                .expect("byte_lengths_range");
            assert_eq!(
                slice_lens,
                expected_lens[range.start as usize..range.end as usize],
                "bw={bw} nullable={nullable} range={range:?}"
            );
        }

        let expected_hashes: Vec<u64> = rows
            .iter()
            .enumerate()
            .map(|(r, s)| if is_valid(r) { fnv1a(s) } else { 0 })
            .collect();
        let mut got_hashes = Vec::new();
        lazy.rows().hash_all_with(&mut got_hashes, fnv1a);
        assert_eq!(got_hashes, expected_hashes, "bw={bw} nullable={nullable}");

        let export = lazy.as_whole_dictionary().expect("whole_dictionary");
        let mut all_ids = vec![0u32; rows.len()];
        export.unpack_ids(&mut all_ids).expect("unpack_ids");
        let offsets = export.dictionary_offsets();
        let data = export.dictionary_data();
        for (r, &id) in all_ids.iter().enumerate() {
            let expected = if is_valid(r) { rows[r] } else { b"" };
            let got = &data[offsets[id as usize] as usize..offsets[id as usize + 1] as usize];
            assert_eq!(got, expected, "bw={bw} nullable={nullable} row={r}");
        }
        let range = 61u32..(row_count_u32 - 3);
        let mut range_ids = vec![0u32; (range.end - range.start) as usize];
        export
            .unpack_ids_range(range.clone(), &mut range_ids)
            .expect("unpack_ids_range");
        assert_eq!(
            range_ids,
            all_ids[range.start as usize..range.end as usize],
            "bw={bw} nullable={nullable} unpack_ids_range"
        );
    }

    #[test]
    fn narrow_whole_dictionary_scalar_hashes_offsets_and_unpack_ids_parity() {
        let codec = FrseCodec::default();
        for bw in 0u8..=9 {
            let (dict, row_ids, validity) = build_narrow_dict_rows(bw);
            let rows: Vec<&[u8]> = row_ids.iter().map(|&id| dict[id].as_bytes()).collect();
            for nullable in [false, true] {
                let input = if nullable {
                    EncodeInput::slices(&rows).with_validity(&validity)
                } else {
                    EncodeInput::slices(&rows)
                };
                let block = codec
                    .encode_with(input, EncodeOptions::new())
                    .expect("encode");
                assert!(
                    block.as_whole_dictionary().is_some(),
                    "expected WholeDictionary for bw={bw} nullable={nullable}"
                );
                let wire = block.to_bytes();
                let lazy = FrseBlock::from_bytes_trusted(&wire, &ReadOptions::default())
                    .expect("trusted load");
                assert_narrow_dict_block_parity(bw, nullable, &rows, &validity, &lazy);
            }
        }
    }
}
