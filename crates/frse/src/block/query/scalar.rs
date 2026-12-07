//! Scalar compressed-domain row operations and vectorized batch hashing with SQL three-valued
//! `NULL` semantics.

use std::cmp::Ordering;

use super::super::{BlockData, FrseBlock, ResidualData, raw_row_span, row_len};
use crate::codecs::mini_block::{GroupKind, MINI_BLOCK_ROWS};
use crate::codecs::symbol::{
    symbol_early_exit_compare, symbol_early_exit_ends_with, symbol_early_exit_eq,
    symbol_early_exit_starts_with, symbol_streams_eq,
};
use crate::config::{STREAM_BATCH_BYTES, STREAM_BATCH_ROWS};
use crate::errors::RowError;
use crate::util::bitmap::{is_valid_bit, validity_word};
use crate::util::bytes::{fnv1a_64, slice_contains};
use crate::util::narrow;

/// Target byte pattern for matching the suffix of a framed residual slice.
enum ResidualSuffixTarget<'a> {
    /// The entire residual must equal `residual_bytes`, the tail of `full_suffix` (when the full
    /// needle spans into the prefix).
    Exact {
        residual_bytes: &'a [u8],
        full_suffix: &'a [u8],
    },
    /// The residual must end with `suffix` (the full needle) starting at byte offset
    /// `start_offset`.
    Tail { suffix: &'a [u8], start_offset: u32 },
}

impl ResidualSuffixTarget<'_> {
    /// The whole suffix needle, for the decode-and-compare fallback.
    const fn full_suffix(&self) -> &[u8] {
        match self {
            Self::Exact { full_suffix, .. } => full_suffix,
            Self::Tail { suffix, .. } => suffix,
        }
    }
}

impl FrseBlock {
    /// Exact uncompressed byte length of `row_id` in strict `O(1)` time (`0` for `NULL` rows).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline(always)]
    pub fn byte_len(&self, row_id: u32) -> Result<u32, RowError> {
        if row_id >= self.row_count {
            return Err(RowError::id_out_of_bounds(row_id));
        }
        Ok(narrow(self.row_byte_len(row_id as usize)))
    }

    /// Byte length of `row_id`, which the caller guarantees is `< self.row_count()`.
    #[inline(always)]
    pub(in crate::block) fn row_byte_len(&self, row_id: usize) -> usize {
        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                anchors.len_of(ids.get(row_id) as usize)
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
    pub fn eq(&self, row_id: u32, needle: &[u8]) -> Result<bool, RowError> {
        Ok(self.is_valid(row_id)? && self.eq_valid(row_id as usize, needle))
    }

    /// Exact inequality check `row != needle` with SQL `NULL` semantics (`false` if `row_id` is
    /// `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub fn ne(&self, row_id: u32, needle: &[u8]) -> Result<bool, RowError> {
        Ok(self.is_valid(row_id)? && !self.eq_valid(row_id as usize, needle))
    }

    /// Inner equality check assuming `row_id` is known non-null.
    #[inline]
    pub(super) fn eq_valid(&self, row_id: usize, needle: &[u8]) -> bool {
        let mut scratch = Vec::new();
        self.eq_valid_buffer(row_id, needle, &mut scratch)
    }

    /// Inner equality check reusing a caller-owned scratch buffer if a long exception row must be
    /// decoded.
    #[inline]
    pub(super) fn eq_valid_buffer(
        &self,
        row_id: usize,
        needle: &[u8],
        scratch_buffer: &mut Vec<u8>,
    ) -> bool {
        if self.row_byte_len(row_id) != needle.len() {
            return false;
        }
        if needle.is_empty() {
            return true;
        }
        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                anchors.slice(ids.get(row_id) as usize) == needle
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
                if remaining.is_empty() {
                    return true;
                }
                match residuals {
                    ResidualData::Empty => true,
                    ResidualData::Raw { offsets, payload } => {
                        let (payload_start, payload_end) =
                            raw_row_span(offsets.as_deref(), row_out_offsets, row_id);
                        &payload[payload_start..payload_end] == remaining
                    }
                    ResidualData::Symbol {
                        symbol_table,
                        token_offsets,
                        payload,
                    } => symbol_early_exit_eq(
                        symbol_table,
                        payload,
                        token_offsets[row_id] as usize..token_offsets[row_id + 1] as usize,
                        remaining,
                    ),
                    ResidualData::Radix(radix) => {
                        if let Some(matched) = radix.row_eq(row_id, remaining) {
                            matched
                        } else {
                            self.with_decoded_valid_row_buffer(row_id, scratch_buffer, |decoded| {
                                decoded == needle
                            })
                        }
                    }
                }
            }
        }
    }

    /// Exact row-to-row equality (`WholeDictionary` ID compare or compressed-domain streaming compare)
    /// with SQL `NULL` semantics: returns `false` if either `left_row_id` or `right_row_id` is `NULL` (even when
    /// `left_row_id == right_row_id`).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `left_row_id` or `right_row_id` is
    /// `>= self.row_count()`.
    #[inline]
    pub fn row_eq(&self, left_row_id: u32, right_row_id: u32) -> Result<bool, RowError> {
        // `&`, not `&&`: both ids are bounds-checked even when the first row is `NULL`.
        let both_valid = self.is_valid(left_row_id)? & self.is_valid(right_row_id)?;
        Ok(both_valid
            && (left_row_id == right_row_id
                || self.row_eq_valid(left_row_id as usize, right_row_id as usize)))
    }

    /// Inner row-to-row equality assuming `left_row_id` and `right_row_id` are distinct, in bounds, and non-null.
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
                if left_prefix.len() == right_prefix.len() && left_prefix == right_prefix {
                    let residual_len = left_len - left_prefix.len();
                    if residual_len == 0 {
                        return true;
                    }
                    match residuals {
                        ResidualData::Empty => return true,
                        ResidualData::Raw { offsets, payload } => {
                            let (left_start, left_end) =
                                raw_row_span(offsets.as_deref(), row_out_offsets, left_row_id);
                            let (right_start, right_end) =
                                raw_row_span(offsets.as_deref(), row_out_offsets, right_row_id);
                            return payload[left_start..left_end]
                                == payload[right_start..right_end];
                        }
                        ResidualData::Symbol {
                            symbol_table,
                            token_offsets,
                            payload,
                        } => {
                            let (left_start, left_end) = (
                                token_offsets[left_row_id] as usize,
                                token_offsets[left_row_id + 1] as usize,
                            );
                            let (right_start, right_end) = (
                                token_offsets[right_row_id] as usize,
                                token_offsets[right_row_id + 1] as usize,
                            );
                            return symbol_streams_eq(
                                symbol_table,
                                payload,
                                left_start..left_end,
                                right_start..right_end,
                            );
                        }
                        ResidualData::Radix(radix) => {
                            if let Some(matched) = radix.row_pair_eq(left_row_id, right_row_id) {
                                return matched;
                            }
                        }
                    }
                }
                self.with_decoded_valid_row(left_row_id, |left_row| {
                    self.with_decoded_valid_row(right_row_id, |right_row| left_row == right_row)
                })
            }
        }
    }

    /// 64-bit FNV-1a hash of `row_id` (`O(1)` lazily cached anchor hash in `WholeDictionary`), returning
    /// `None` if `row_id` is `NULL`.
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub fn hash_row(&self, row_id: u32) -> Result<Option<u64>, RowError> {
        if !self.is_valid(row_id)? {
            return Ok(None);
        }
        let row_id = row_id as usize;
        if let BlockData::WholeDictionary { anchors, ids, .. } = &self.data {
            return Ok(Some(anchors.hashes()[ids.get(row_id) as usize]));
        }
        Ok(Some(self.with_decoded_valid_row(row_id, fnv1a_64)))
    }

    /// Vectorized batch 64-bit FNV-1a hashing across all rows into `output`
    /// (`output.len() == row_count`).
    ///
    /// - For `WholeDictionary`, reuses lazily cached per-anchor FNV-1a hashes and broadcasts across
    ///   64-row mini-blocks without rehashing duplicate values.
    /// - For `NULL` rows, writes `0u64` (inspect [`Self::validity_bitmap`] to identify `NULL`s).
    pub fn hash_all(&self, output: &mut Vec<u64>) {
        if let BlockData::WholeDictionary { anchors, ids, .. } = &self.data {
            let hashes = anchors.hashes();
            broadcast_whole_dictionary_hashes(
                hashes,
                ids,
                self.row_count as usize,
                self.validity.as_deref(),
                output,
            );
            return;
        }
        self.hash_all_with(output, fnv1a_64);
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
    pub fn hash_all_with<F>(&self, output: &mut Vec<u64>, mut hasher: F)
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
                let mut anchor_hashes = Vec::with_capacity(anchors.count());
                for anchor_index in 0..anchors.count() {
                    anchor_hashes.push(hasher(anchors.slice(anchor_index)));
                }
                broadcast_whole_dictionary_hashes(&anchor_hashes, ids, row_count, validity, output);
            }
            BlockData::Framed {
                prefix: None,
                row_out_offsets,
                residuals: ResidualData::Raw { offsets, payload },
            } => {
                let offsets_ref = offsets.as_deref();
                for row_index in 0..row_count {
                    if !is_valid_bit(validity, row_index) {
                        output.push(0);
                    } else {
                        let (payload_start, payload_end) =
                            raw_row_span(offsets_ref, row_out_offsets, row_index);
                        output.push(hasher(&payload[payload_start..payload_end]));
                    }
                }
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
                if let Some(validity_bytes) = validity {
                    for row_index in 0..row_count {
                        output.push(if is_valid_bit(Some(validity_bytes), row_index) {
                            empty_hash
                        } else {
                            0
                        });
                    }
                } else {
                    output.resize(row_count, empty_hash);
                }
            }
            BlockData::Framed {
                row_out_offsets, ..
            } => {
                let mut decoded_buffer = Vec::new();
                let mut batch_offsets = Vec::new();
                let mut batch_start = 0usize;
                while batch_start < row_count {
                    let row_limit = (batch_start + STREAM_BATCH_ROWS).min(row_count);
                    let base_offset = row_out_offsets[batch_start];
                    let mut batch_end = batch_start + 1;
                    while batch_end < row_limit
                        && (row_out_offsets[batch_end + 1]
                            .checked_sub(base_offset)
                            .expect(
                                "row_out_offsets are monotonic by construction and wire validation",
                            ) as usize)
                            <= STREAM_BATCH_BYTES
                    {
                        batch_end += 1;
                    }
                    self.decode_range(
                        narrow(batch_start)..narrow(batch_end),
                        &mut decoded_buffer,
                        &mut batch_offsets,
                    )
                    .expect(
                        "batch_start < batch_end <= row_count, so decode_range cannot reject the \
                         range",
                    );
                    for local_row in 0..(batch_end - batch_start) {
                        let row_index = batch_start + local_row;
                        if !is_valid_bit(validity, row_index) {
                            output.push(0);
                        } else {
                            let row_start = batch_offsets[local_row] as usize;
                            let row_end = batch_offsets[local_row + 1] as usize;
                            output.push(hasher(&decoded_buffer[row_start..row_end]));
                        }
                    }
                    batch_start = batch_end;
                }
            }
        }
    }

    /// Exact prefix check `row.starts_with(prefix)` with SQL `NULL` semantics (`false` if `row_id`
    /// is `NULL`), anchor short-circuit, and early exit.
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub fn starts_with(&self, row_id: u32, prefix_needle: &[u8]) -> Result<bool, RowError> {
        Ok(self.is_valid(row_id)? && self.starts_with_valid(row_id as usize, prefix_needle))
    }

    #[inline]
    pub(super) fn starts_with_valid(&self, row_id: usize, prefix_needle: &[u8]) -> bool {
        let mut scratch = Vec::new();
        self.starts_with_valid_buffer(row_id, prefix_needle, &mut scratch)
    }

    #[inline]
    pub(super) fn starts_with_valid_buffer(
        &self,
        row_id: usize,
        prefix_needle: &[u8],
        scratch_buffer: &mut Vec<u8>,
    ) -> bool {
        if prefix_needle.is_empty() {
            return true;
        }
        if self.row_byte_len(row_id) < prefix_needle.len() {
            return false;
        }
        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => anchors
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
                match residuals {
                    ResidualData::Empty => false,
                    ResidualData::Raw { offsets, payload } => {
                        let (payload_start, payload_end) =
                            raw_row_span(offsets.as_deref(), row_out_offsets, row_id);
                        payload[payload_start..payload_end].starts_with(remaining)
                    }
                    ResidualData::Symbol {
                        symbol_table,
                        token_offsets,
                        payload,
                    } => symbol_early_exit_starts_with(
                        symbol_table,
                        payload,
                        token_offsets[row_id] as usize..token_offsets[row_id + 1] as usize,
                        remaining,
                    ),
                    ResidualData::Radix(radix) => {
                        if let Some(matched) = radix.row_starts_with(row_id, remaining) {
                            matched
                        } else {
                            self.with_decoded_valid_row_buffer(row_id, scratch_buffer, |decoded| {
                                decoded.starts_with(prefix_needle)
                            })
                        }
                    }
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
    pub fn ends_with(&self, row_id: u32, suffix_needle: &[u8]) -> Result<bool, RowError> {
        Ok(self.is_valid(row_id)? && self.ends_with_valid(row_id as usize, suffix_needle))
    }

    #[inline]
    pub(super) fn ends_with_valid(&self, row_id: usize, suffix_needle: &[u8]) -> bool {
        let mut scratch = Vec::new();
        self.ends_with_valid_buffer(row_id, suffix_needle, &mut scratch)
    }

    #[inline]
    pub(super) fn ends_with_valid_buffer(
        &self,
        row_id: usize,
        suffix_needle: &[u8],
        scratch_buffer: &mut Vec<u8>,
    ) -> bool {
        if suffix_needle.is_empty() {
            return true;
        }
        let total_len = self.row_byte_len(row_id);
        if total_len < suffix_needle.len() {
            return false;
        }
        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => anchors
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
                        scratch_buffer,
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
                            full_suffix: suffix_needle,
                        },
                        scratch_buffer,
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
        scratch_buffer: &mut Vec<u8>,
    ) -> bool {
        let full_suffix = target.full_suffix();
        let (target_bytes, exact, start_offset) = match target {
            ResidualSuffixTarget::Exact { residual_bytes, .. } => (residual_bytes, true, 0),
            ResidualSuffixTarget::Tail {
                suffix,
                start_offset,
            } => (suffix, false, start_offset as usize),
        };
        match residuals {
            ResidualData::Empty => false,
            ResidualData::Raw { offsets, payload } => {
                let (payload_start, payload_end) =
                    raw_row_span(offsets.as_deref(), row_out_offsets, row_id);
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
            ResidualData::Radix(radix) => {
                if let Some(matched) =
                    radix.row_matches_suffix(row_id, start_offset, target_bytes, exact)
                {
                    matched
                } else {
                    self.with_decoded_valid_row_buffer(row_id, scratch_buffer, |decoded| {
                        decoded.ends_with(full_suffix)
                    })
                }
            }
        }
    }

    /// Lexicographic comparison `row.cmp(bound)` returning `None` if `row_id` is `NULL`, with
    /// anchor short-circuit and token early exit.
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub fn compare_bound(&self, row_id: u32, bound: &[u8]) -> Result<Option<Ordering>, RowError> {
        Ok(self
            .is_valid(row_id)?
            .then(|| self.compare_bound_valid(row_id as usize, bound)))
    }

    #[inline]
    pub(super) fn compare_bound_valid(&self, row_id: usize, bound: &[u8]) -> Ordering {
        let mut scratch = Vec::new();
        self.compare_bound_valid_buffer(row_id, bound, &mut scratch)
    }

    #[inline]
    pub(super) fn compare_bound_valid_buffer(
        &self,
        row_id: usize,
        bound: &[u8],
        scratch_buffer: &mut Vec<u8>,
    ) -> Ordering {
        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                anchors.slice(ids.get(row_id) as usize).cmp(bound)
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
                let residual_len = total_len - prefix_slice.len();
                if residual_len == 0 {
                    return Ordering::Less;
                }
                let remaining_bound = &bound[prefix_slice.len()..];
                match residuals {
                    ResidualData::Empty => Ordering::Less,
                    ResidualData::Raw { offsets, payload } => {
                        let (payload_start, payload_end) =
                            raw_row_span(offsets.as_deref(), row_out_offsets, row_id);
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
                        if let Some(order) =
                            radix.row_compare(row_id, residual_len, remaining_bound)
                        {
                            order
                        } else {
                            self.with_decoded_valid_row_buffer(row_id, scratch_buffer, |decoded| {
                                decoded.cmp(bound)
                            })
                        }
                    }
                }
            }
        }
    }

    /// Exact lexicographic less-than check `row < bound` (`false` if `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub fn lt(&self, row_id: u32, bound: &[u8]) -> Result<bool, RowError> {
        Ok(self.compare_bound(row_id, bound)? == Some(Ordering::Less))
    }

    /// Exact lexicographic less-than-or-equal check `row <= bound` (`false` if `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub fn le(&self, row_id: u32, bound: &[u8]) -> Result<bool, RowError> {
        Ok(matches!(
            self.compare_bound(row_id, bound)?,
            Some(Ordering::Less | Ordering::Equal)
        ))
    }

    /// Exact lexicographic greater-than check `row > bound` (`false` if `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub fn gt(&self, row_id: u32, bound: &[u8]) -> Result<bool, RowError> {
        Ok(self.compare_bound(row_id, bound)? == Some(Ordering::Greater))
    }

    /// Exact lexicographic greater-than-or-equal check `row >= bound` (`false` if `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub fn ge(&self, row_id: u32, bound: &[u8]) -> Result<bool, RowError> {
        Ok(matches!(
            self.compare_bound(row_id, bound)?,
            Some(Ordering::Greater | Ordering::Equal)
        ))
    }

    /// Exact lexicographic comparison between two rows in this block (`None` if either is `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `left_row_id` or `right_row_id` is
    /// `>= self.row_count()`.
    #[inline]
    pub fn compare_rows(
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
        let (left_row_id, right_row_id) = (left_row_id as usize, right_row_id as usize);
        if let BlockData::WholeDictionary { ids, .. } = &self.data {
            return Ok(Some(ids.get(left_row_id).cmp(&ids.get(right_row_id))));
        }
        Ok(Some(self.with_decoded_valid_row(left_row_id, |left_row| {
            self.with_decoded_valid_row(right_row_id, |right_row| left_row.cmp(right_row))
        })))
    }

    /// Exact single-row substring check `row.contains(needle)` (`false` if `row_id` is `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub fn contains(&self, row_id: u32, needle: &[u8]) -> Result<bool, RowError> {
        if !self.is_valid(row_id)? {
            return Ok(false);
        }
        if needle.is_empty() {
            return Ok(true);
        }
        let row_id = row_id as usize;
        if self.row_byte_len(row_id) < needle.len() {
            return Ok(false);
        }
        if let BlockData::WholeDictionary { anchors, ids, .. } = &self.data {
            return Ok(slice_contains(
                anchors.slice(ids.get(row_id) as usize),
                needle,
            ));
        }
        Ok(self.with_decoded_valid_row(row_id, |decoded| slice_contains(decoded, needle)))
    }
}

/// Broadcast per-anchor 64-bit hashes across all 64-row mini-blocks (`0` for `NULL` rows).
fn broadcast_whole_dictionary_hashes(
    anchor_hashes: &[u64],
    ids: &crate::codecs::mini_block::MiniBlockIds,
    row_count: usize,
    validity: Option<&[u8]>,
    out: &mut Vec<u64>,
) {
    out.clear();
    out.reserve(row_count);
    let mut group_ids = [0u32; MINI_BLOCK_ROWS];
    for group_index in 0..ids.group_count() {
        let count = (row_count - group_index * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS);
        let valid_word = validity_word(validity, group_index, row_count);
        let all_valid = count == MINI_BLOCK_ROWS && valid_word == u64::MAX
            || (count < MINI_BLOCK_ROWS && valid_word == (1u64 << count) - 1);
        match ids.group_kind(group_index) {
            GroupKind::Constant(constant_id) => {
                let constant_hash = anchor_hashes[constant_id as usize];
                if all_valid {
                    out.resize(out.len() + count, constant_hash);
                } else {
                    for lane in 0..count {
                        out.push(if ((valid_word >> lane) & 1) != 0 {
                            constant_hash
                        } else {
                            0
                        });
                    }
                }
            }
            kind @ (GroupKind::Packed | GroupKind::Sparse { .. }) => {
                ids.unpack_group_ids(group_index, count, kind, &mut group_ids);
                if all_valid {
                    for &anchor_id in group_ids.iter().take(count) {
                        out.push(anchor_hashes[anchor_id as usize]);
                    }
                } else {
                    for (lane, &anchor_id) in group_ids.iter().take(count).enumerate() {
                        out.push(if ((valid_word >> lane) & 1) != 0 {
                            anchor_hashes[anchor_id as usize]
                        } else {
                            0
                        });
                    }
                }
            }
        }
    }
}
