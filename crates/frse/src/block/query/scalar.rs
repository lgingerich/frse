//! Scalar compressed-domain row operations and vectorized batch hashing with SQL three-valued
//! `NULL` semantics.

use std::cmp::Ordering;

use super::super::{BlockData, FrseBlock, ResidualData, raw_row_span, row_len, skeleton_row_span};
use crate::codecs::mini_block::{GroupKind, MINI_BLOCK_ROWS};
use crate::codecs::symbol::{
    symbol_early_exit_compare, symbol_early_exit_ends_with, symbol_early_exit_eq,
    symbol_early_exit_starts_with, symbol_streams_eq,
};
use crate::config::{STREAM_BATCH_BYTES, STREAM_BATCH_ROWS};
use crate::errors::RowError;
use crate::util::bitmap::{is_valid_bit, validity_word};
use crate::util::bytes::{fnv1a_64, slice_contains};

impl FrseBlock {
    /// Exact uncompressed byte length of `row_id` in strict `O(1)` time (`0` for `NULL` rows).
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.row_count()`.
    #[inline(always)]
    pub fn byte_len(&self, row_id: usize) -> Result<usize, RowError> {
        if row_id >= self.num_rows {
            return Err(RowError::out_of_bounds(row_id));
        }
        Ok(self.row_byte_len(row_id))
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
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub fn eq(&self, row_id: usize, needle: &[u8]) -> Result<bool, RowError> {
        Ok(self.is_valid(row_id)? && self.eq_valid(row_id, needle))
    }

    /// Exact inequality check `row != needle` with SQL `NULL` semantics (`false` if `row_id` is
    /// `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub fn ne(&self, row_id: usize, needle: &[u8]) -> Result<bool, RowError> {
        Ok(self.is_valid(row_id)? && !self.eq_valid(row_id, needle))
    }

    /// Inner equality check assuming `row_id` is known non-null.
    #[inline]
    pub(super) fn eq_valid(&self, row_id: usize, needle: &[u8]) -> bool {
        let mut scratch = Vec::new();
        self.eq_valid_buf(row_id, needle, &mut scratch)
    }

    /// Inner equality check reusing a caller-owned scratch buffer if a long exception row must be
    /// decoded.
    #[inline]
    pub(super) fn eq_valid_buf(
        &self,
        row_id: usize,
        needle: &[u8],
        scratch_buf: &mut Vec<u8>,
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
                        dict,
                        offsets,
                        payload,
                    } => symbol_early_exit_eq(
                        dict,
                        payload,
                        offsets[row_id] as usize,
                        offsets[row_id + 1] as usize,
                        remaining,
                    ),
                    ResidualData::Nibble16 {
                        alphabet,
                        offsets,
                        payload,
                        exceptions,
                    } => {
                        let (payload_start, payload_end) =
                            (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                        if payload_start == payload_end {
                            exceptions
                                .as_deref()
                                .and_then(|exc_store| exc_store.get(row_id))
                                .is_some_and(|raw| raw == remaining)
                        } else {
                            let compressed = &payload[payload_start..payload_end];
                            remaining.iter().enumerate().all(|(byte_idx, &byte)| {
                                alphabet.byte_at(compressed, byte_idx) == byte
                            })
                        }
                    }
                    ResidualData::Radix64 {
                        alphabet,
                        offsets,
                        payload,
                        exceptions,
                    } => {
                        let (payload_start, payload_end) =
                            (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                        if payload_start == payload_end {
                            exceptions
                                .as_deref()
                                .and_then(|exc_store| exc_store.get(row_id))
                                .is_some_and(|raw| raw == remaining)
                        } else {
                            let compressed = &payload[payload_start..payload_end];
                            remaining.iter().enumerate().all(|(byte_idx, &byte)| {
                                alphabet.byte_at(compressed, byte_idx) == byte
                            })
                        }
                    }
                    ResidualData::SkeletonNibble16 { .. } => {
                        self.with_decoded_valid_row_buf(row_id, scratch_buf, |decoded| {
                            decoded == needle
                        })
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
    /// Returns [`RowError::OutOfBounds`] if `left_row_id` or `right_row_id` is `>= self.row_count()`.
    #[inline]
    pub fn row_eq(&self, left_row_id: usize, right_row_id: usize) -> Result<bool, RowError> {
        // `&`, not `&&`: both ids are bounds-checked even when the first row is `NULL`.
        let both_valid = self.is_valid(left_row_id)? & self.is_valid(right_row_id)?;
        Ok(both_valid
            && (left_row_id == right_row_id || self.row_eq_valid(left_row_id, right_row_id)))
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
                let len_a = row_len(row_out_offsets, left_row_id);
                let len_b = row_len(row_out_offsets, right_row_id);
                if len_a != len_b {
                    return false;
                }
                let prefix_a = prefix.as_ref().map_or(&[][..], |prefix_frame| {
                    prefix_frame.prefix_slice(left_row_id)
                });
                let prefix_b = prefix.as_ref().map_or(&[][..], |prefix_frame| {
                    prefix_frame.prefix_slice(right_row_id)
                });
                if prefix_a.len() == prefix_b.len() && prefix_a == prefix_b {
                    let residual_len = len_a - prefix_a.len();
                    if residual_len == 0 {
                        return true;
                    }
                    match residuals {
                        ResidualData::Empty => return true,
                        ResidualData::Raw { offsets, payload } => {
                            let (start_a, end_a) =
                                raw_row_span(offsets.as_deref(), row_out_offsets, left_row_id);
                            let (start_b, end_b) =
                                raw_row_span(offsets.as_deref(), row_out_offsets, right_row_id);
                            return payload[start_a..end_a] == payload[start_b..end_b];
                        }
                        ResidualData::Symbol {
                            dict,
                            offsets,
                            payload,
                        } => {
                            let (start_a, end_a) = (
                                offsets[left_row_id] as usize,
                                offsets[left_row_id + 1] as usize,
                            );
                            let (start_b, end_b) = (
                                offsets[right_row_id] as usize,
                                offsets[right_row_id + 1] as usize,
                            );
                            return symbol_streams_eq(
                                dict, payload, start_a, end_a, start_b, end_b,
                            );
                        }
                        ResidualData::SkeletonNibble16 {
                            skeleton,
                            offsets,
                            payload,
                            exceptions,
                            ..
                        } => {
                            let packed_var_len = usize::from(skeleton.var_len).div_ceil(2);
                            let (start_a, end_a) =
                                skeleton_row_span(offsets.as_deref(), packed_var_len, left_row_id);
                            let (start_b, end_b) =
                                skeleton_row_span(offsets.as_deref(), packed_var_len, right_row_id);
                            if exceptions.is_none() || (start_a < end_a && start_b < end_b) {
                                return payload[start_a..end_a] == payload[start_b..end_b];
                            }
                        }
                        ResidualData::Nibble16 {
                            offsets,
                            payload,
                            exceptions,
                            ..
                        }
                        | ResidualData::Radix64 {
                            offsets,
                            payload,
                            exceptions,
                            ..
                        } => {
                            let (start_a, end_a) = (
                                offsets[left_row_id] as usize,
                                offsets[left_row_id + 1] as usize,
                            );
                            let (start_b, end_b) = (
                                offsets[right_row_id] as usize,
                                offsets[right_row_id + 1] as usize,
                            );
                            if exceptions.is_none() || (start_a < end_a && start_b < end_b) {
                                return payload[start_a..end_a] == payload[start_b..end_b];
                            }
                        }
                    }
                }
                self.with_decoded_valid_row(left_row_id, |row_a| {
                    self.with_decoded_valid_row(right_row_id, |row_b| row_a == row_b)
                })
            }
        }
    }

    /// 64-bit FNV-1a hash of `row_id` (`O(1)` lazily cached anchor hash in `WholeDictionary`), returning
    /// `None` if `row_id` is `NULL`.
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub fn hash_row(&self, row_id: usize) -> Result<Option<u64>, RowError> {
        if !self.is_valid(row_id)? {
            return Ok(None);
        }
        if let BlockData::WholeDictionary { anchors, ids, .. } = &self.data {
            return Ok(Some(anchors.hashes()[ids.get(row_id) as usize]));
        }
        Ok(Some(self.with_decoded_valid_row(row_id, fnv1a_64)))
    }

    /// Vectorized batch 64-bit FNV-1a hashing across all rows into `output` (`output.len() == num_rows`).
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
                self.num_rows,
                self.validity.as_deref(),
                output,
            );
            return;
        }
        self.hash_all_with(fnv1a_64, output);
    }

    /// Vectorized batch hashing across all rows using a caller-supplied hash function `hasher`
    /// (e.g. `ahash`, `xxh3`, `wyhash`, `SipHash`, or DuckDB/DataFusion join hashers).
    ///
    /// - For `WholeDictionary`, invokes `hasher` **once per distinct dictionary entry** and broadcasts
    ///   the resulting hashes across all `num_rows` rows.
    /// - For `Direct + Raw`, hashes each row slice in place with zero copy.
    /// - For other framed modes, decodes in L1/L2-friendly row- and byte-bounded streaming batches
    ///   and hashes directly.
    /// - For `NULL` rows, writes `0u64` without invoking `hasher`.
    pub fn hash_all_with<F>(&self, mut hasher: F, output: &mut Vec<u64>)
    where
        F: FnMut(&[u8]) -> u64,
    {
        output.clear();
        if self.num_rows == 0 {
            return;
        }
        output.reserve(self.num_rows);
        let validity = self.validity.as_deref();

        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                let mut anchor_hashes = Vec::with_capacity(anchors.count());
                for anchor_idx in 0..anchors.count() {
                    anchor_hashes.push(hasher(anchors.slice(anchor_idx)));
                }
                broadcast_whole_dictionary_hashes(
                    &anchor_hashes,
                    ids,
                    self.num_rows,
                    validity,
                    output,
                );
            }
            BlockData::Framed {
                prefix: None,
                row_out_offsets,
                residuals: ResidualData::Raw { offsets, payload },
            } => {
                let offsets_ref = offsets.as_deref();
                for row_idx in 0..self.num_rows {
                    if !is_valid_bit(validity, row_idx) {
                        output.push(0);
                    } else {
                        let (payload_start, payload_end) =
                            raw_row_span(offsets_ref, row_out_offsets, row_idx);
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
                    for row_idx in 0..self.num_rows {
                        output.push(if is_valid_bit(Some(validity_bytes), row_idx) {
                            empty_hash
                        } else {
                            0
                        });
                    }
                } else {
                    output.resize(self.num_rows, empty_hash);
                }
            }
            BlockData::Framed {
                row_out_offsets, ..
            } => {
                let mut decoded_buf = Vec::new();
                let mut batch_offsets = Vec::new();
                let mut batch_start = 0usize;
                while batch_start < self.num_rows {
                    let row_limit = (batch_start + STREAM_BATCH_ROWS).min(self.num_rows);
                    let base_offset = row_out_offsets[batch_start];
                    let mut batch_end = batch_start + 1;
                    while batch_end < row_limit
                        && row_out_offsets[batch_end + 1].saturating_sub(base_offset)
                            <= STREAM_BATCH_BYTES
                    {
                        batch_end += 1;
                    }
                    if let Err(err) = self.decode_range(
                        batch_start..batch_end,
                        &mut decoded_buf,
                        &mut batch_offsets,
                    ) {
                        panic!("internal decode_range invariant violated in hash_all_with: {err}");
                    }
                    for local_row in 0..(batch_end - batch_start) {
                        let row_idx = batch_start + local_row;
                        if !is_valid_bit(validity, row_idx) {
                            output.push(0);
                        } else {
                            let row_start = batch_offsets[local_row] as usize;
                            let row_end = batch_offsets[local_row + 1] as usize;
                            output.push(hasher(&decoded_buf[row_start..row_end]));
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
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub fn starts_with(&self, row_id: usize, prefix_needle: &[u8]) -> Result<bool, RowError> {
        Ok(self.is_valid(row_id)? && self.starts_with_valid(row_id, prefix_needle))
    }

    #[inline]
    pub(super) fn starts_with_valid(&self, row_id: usize, prefix_needle: &[u8]) -> bool {
        let mut scratch = Vec::new();
        self.starts_with_valid_buf(row_id, prefix_needle, &mut scratch)
    }

    #[inline]
    pub(super) fn starts_with_valid_buf(
        &self,
        row_id: usize,
        prefix_needle: &[u8],
        scratch_buf: &mut Vec<u8>,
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
                        dict,
                        offsets,
                        payload,
                    } => symbol_early_exit_starts_with(
                        dict,
                        payload,
                        offsets[row_id] as usize,
                        offsets[row_id + 1] as usize,
                        remaining,
                    ),
                    ResidualData::Nibble16 {
                        alphabet,
                        offsets,
                        payload,
                        exceptions,
                    } => {
                        let (payload_start, payload_end) =
                            (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                        if payload_start == payload_end {
                            exceptions
                                .as_deref()
                                .and_then(|exc_store| exc_store.get(row_id))
                                .is_some_and(|raw| raw.starts_with(remaining))
                        } else {
                            let compressed = &payload[payload_start..payload_end];
                            remaining.iter().enumerate().all(|(byte_idx, &byte)| {
                                alphabet.byte_at(compressed, byte_idx) == byte
                            })
                        }
                    }
                    ResidualData::Radix64 {
                        alphabet,
                        offsets,
                        payload,
                        exceptions,
                    } => {
                        let (payload_start, payload_end) =
                            (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                        if payload_start == payload_end {
                            exceptions
                                .as_deref()
                                .and_then(|exc_store| exc_store.get(row_id))
                                .is_some_and(|raw| raw.starts_with(remaining))
                        } else {
                            let compressed = &payload[payload_start..payload_end];
                            remaining.iter().enumerate().all(|(byte_idx, &byte)| {
                                alphabet.byte_at(compressed, byte_idx) == byte
                            })
                        }
                    }
                    ResidualData::SkeletonNibble16 { .. } => {
                        self.with_decoded_valid_row_buf(row_id, scratch_buf, |decoded| {
                            decoded.starts_with(prefix_needle)
                        })
                    }
                }
            }
        }
    }

    /// Exact suffix check `row.ends_with(suffix)` with SQL `NULL` semantics (`false` if `row_id`
    /// is `NULL`) and `O(|suffix|)` backward token early exit on `Symbol` blocks.
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub fn ends_with(&self, row_id: usize, suffix_needle: &[u8]) -> Result<bool, RowError> {
        Ok(self.is_valid(row_id)? && self.ends_with_valid(row_id, suffix_needle))
    }

    #[inline]
    pub(super) fn ends_with_valid(&self, row_id: usize, suffix_needle: &[u8]) -> bool {
        let mut scratch = Vec::new();
        self.ends_with_valid_buf(row_id, suffix_needle, &mut scratch)
    }

    #[inline]
    pub(super) fn ends_with_valid_buf(
        &self,
        row_id: usize,
        suffix_needle: &[u8],
        scratch_buf: &mut Vec<u8>,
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
                        residual_len,
                        suffix_needle,
                        false,
                        suffix_needle,
                        scratch_buf,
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
                        residual_len,
                        remaining_suffix,
                        true,
                        suffix_needle,
                        scratch_buf,
                    )
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn residual_matches_suffix(
        &self,
        residuals: &ResidualData,
        row_out_offsets: &[u32],
        row_id: usize,
        residual_len: usize,
        target: &[u8],
        exact: bool,
        full_suffix: &[u8],
        scratch_buf: &mut Vec<u8>,
    ) -> bool {
        let start_offset = if exact {
            0
        } else {
            residual_len - target.len()
        };
        match residuals {
            ResidualData::Empty => false,
            ResidualData::Raw { offsets, payload } => {
                let (payload_start, payload_end) =
                    raw_row_span(offsets.as_deref(), row_out_offsets, row_id);
                if exact {
                    &payload[payload_start..payload_end] == target
                } else {
                    payload[payload_start..payload_end].ends_with(target)
                }
            }
            ResidualData::Symbol {
                dict,
                offsets,
                payload,
            } => {
                let (token_start, token_end) =
                    (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                if exact {
                    symbol_early_exit_eq(dict, payload, token_start, token_end, target)
                } else {
                    symbol_early_exit_ends_with(dict, payload, token_start, token_end, target)
                }
            }
            ResidualData::Nibble16 {
                alphabet,
                offsets,
                payload,
                exceptions,
            } => {
                let (payload_start, payload_end) =
                    (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                if payload_start == payload_end {
                    exceptions
                        .as_deref()
                        .and_then(|exc_store| exc_store.get(row_id))
                        .is_some_and(|raw| {
                            if exact {
                                raw == target
                            } else {
                                raw.ends_with(target)
                            }
                        })
                } else {
                    let compressed = &payload[payload_start..payload_end];
                    target.iter().enumerate().all(|(byte_idx, &byte)| {
                        alphabet.byte_at(compressed, start_offset + byte_idx) == byte
                    })
                }
            }
            ResidualData::Radix64 {
                alphabet,
                offsets,
                payload,
                exceptions,
            } => {
                let (payload_start, payload_end) =
                    (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                if payload_start == payload_end {
                    exceptions
                        .as_deref()
                        .and_then(|exc_store| exc_store.get(row_id))
                        .is_some_and(|raw| {
                            if exact {
                                raw == target
                            } else {
                                raw.ends_with(target)
                            }
                        })
                } else {
                    let compressed = &payload[payload_start..payload_end];
                    target.iter().enumerate().all(|(byte_idx, &byte)| {
                        alphabet.byte_at(compressed, start_offset + byte_idx) == byte
                    })
                }
            }
            ResidualData::SkeletonNibble16 { .. } => {
                self.with_decoded_valid_row_buf(row_id, scratch_buf, |decoded| {
                    decoded.ends_with(full_suffix)
                })
            }
        }
    }

    /// Lexicographic comparison `row.cmp(bound)` returning `None` if `row_id` is `NULL`, with
    /// anchor short-circuit and token early exit.
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub fn compare_bound(&self, row_id: usize, bound: &[u8]) -> Result<Option<Ordering>, RowError> {
        Ok(self
            .is_valid(row_id)?
            .then(|| self.compare_bound_valid(row_id, bound)))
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
        scratch_buf: &mut Vec<u8>,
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
                        dict,
                        offsets,
                        payload,
                    } => symbol_early_exit_compare(
                        dict,
                        payload,
                        offsets[row_id] as usize,
                        offsets[row_id + 1] as usize,
                        remaining_bound,
                    ),
                    ResidualData::Nibble16 {
                        alphabet,
                        offsets,
                        payload,
                        exceptions,
                    } => {
                        let (payload_start, payload_end) =
                            (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                        if payload_start == payload_end {
                            if let Some(raw) = exceptions
                                .as_deref()
                                .and_then(|exc_store| exc_store.get(row_id))
                            {
                                return raw.cmp(remaining_bound);
                            }
                            return self.with_decoded_valid_row_buf(
                                row_id,
                                scratch_buf,
                                |decoded| decoded.cmp(bound),
                            );
                        }
                        let compressed = &payload[payload_start..payload_end];
                        let compare_len = residual_len.min(remaining_bound.len());
                        for (byte_idx, &bound_byte) in
                            remaining_bound[..compare_len].iter().enumerate()
                        {
                            let byte_order =
                                alphabet.byte_at(compressed, byte_idx).cmp(&bound_byte);
                            if byte_order != Ordering::Equal {
                                return byte_order;
                            }
                        }
                        residual_len.cmp(&remaining_bound.len())
                    }
                    ResidualData::Radix64 {
                        alphabet,
                        offsets,
                        payload,
                        exceptions,
                    } => {
                        let (payload_start, payload_end) =
                            (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                        if payload_start == payload_end {
                            if let Some(raw) = exceptions
                                .as_deref()
                                .and_then(|exc_store| exc_store.get(row_id))
                            {
                                return raw.cmp(remaining_bound);
                            }
                            return self.with_decoded_valid_row_buf(
                                row_id,
                                scratch_buf,
                                |decoded| decoded.cmp(bound),
                            );
                        }
                        let compressed = &payload[payload_start..payload_end];
                        let compare_len = residual_len.min(remaining_bound.len());
                        for (byte_idx, &bound_byte) in
                            remaining_bound[..compare_len].iter().enumerate()
                        {
                            let byte_order =
                                alphabet.byte_at(compressed, byte_idx).cmp(&bound_byte);
                            if byte_order != Ordering::Equal {
                                return byte_order;
                            }
                        }
                        residual_len.cmp(&remaining_bound.len())
                    }
                    ResidualData::SkeletonNibble16 { .. } => {
                        self.with_decoded_valid_row_buf(row_id, scratch_buf, |decoded| {
                            decoded.cmp(bound)
                        })
                    }
                }
            }
        }
    }

    /// Exact lexicographic less-than check `row < bound` (`false` if `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub fn lt(&self, row_id: usize, bound: &[u8]) -> Result<bool, RowError> {
        Ok(self.compare_bound(row_id, bound)? == Some(Ordering::Less))
    }

    /// Exact lexicographic less-than-or-equal check `row <= bound` (`false` if `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub fn le(&self, row_id: usize, bound: &[u8]) -> Result<bool, RowError> {
        Ok(matches!(
            self.compare_bound(row_id, bound)?,
            Some(Ordering::Less | Ordering::Equal)
        ))
    }

    /// Exact lexicographic greater-than check `row > bound` (`false` if `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub fn gt(&self, row_id: usize, bound: &[u8]) -> Result<bool, RowError> {
        Ok(self.compare_bound(row_id, bound)? == Some(Ordering::Greater))
    }

    /// Exact lexicographic greater-than-or-equal check `row >= bound` (`false` if `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub fn ge(&self, row_id: usize, bound: &[u8]) -> Result<bool, RowError> {
        Ok(matches!(
            self.compare_bound(row_id, bound)?,
            Some(Ordering::Greater | Ordering::Equal)
        ))
    }

    /// Exact lexicographic comparison between two rows in this block (`None` if either is `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `left_row_id` or `right_row_id` is `>= self.row_count()`.
    #[inline]
    pub fn compare_rows(
        &self,
        left_row_id: usize,
        right_row_id: usize,
    ) -> Result<Option<Ordering>, RowError> {
        // `&`, not `&&`: both ids are bounds-checked even when the first row is `NULL`.
        if !(self.is_valid(left_row_id)? & self.is_valid(right_row_id)?) {
            return Ok(None);
        }
        if left_row_id == right_row_id {
            return Ok(Some(Ordering::Equal));
        }
        if let BlockData::WholeDictionary { ids, .. } = &self.data {
            return Ok(Some(ids.get(left_row_id).cmp(&ids.get(right_row_id))));
        }
        Ok(Some(self.with_decoded_valid_row(left_row_id, |row_a| {
            self.with_decoded_valid_row(right_row_id, |row_b| row_a.cmp(row_b))
        })))
    }

    /// Exact single-row substring check `row.contains(needle)` (`false` if `row_id` is `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub fn contains(&self, row_id: usize, needle: &[u8]) -> Result<bool, RowError> {
        if !self.is_valid(row_id)? {
            return Ok(false);
        }
        if needle.is_empty() {
            return Ok(true);
        }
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
    num_rows: usize,
    validity: Option<&[u8]>,
    out: &mut Vec<u64>,
) {
    out.clear();
    out.reserve(num_rows);
    let mut group_ids = [0u32; MINI_BLOCK_ROWS];
    for group_idx in 0..ids.group_count() {
        let count = (num_rows - group_idx * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS);
        let valid_word = validity_word(validity, group_idx, num_rows);
        let all_valid = count == MINI_BLOCK_ROWS && valid_word == u64::MAX
            || (count < MINI_BLOCK_ROWS && valid_word == (1u64 << count) - 1);
        match ids.group_kind(group_idx) {
            GroupKind::Constant(const_id) => {
                let const_hash = anchor_hashes[const_id as usize];
                if all_valid {
                    out.resize(out.len() + count, const_hash);
                } else {
                    for lane in 0..count {
                        out.push(if ((valid_word >> lane) & 1) != 0 {
                            const_hash
                        } else {
                            0
                        });
                    }
                }
            }
            kind @ (GroupKind::Packed | GroupKind::Sparse { .. }) => {
                match kind {
                    GroupKind::Packed => ids.unpack_group(group_idx, count, &mut group_ids),
                    GroupKind::Sparse { base_id, exc_mask } => {
                        ids.unpack_sparse_group(
                            group_idx,
                            count,
                            base_id,
                            exc_mask,
                            &mut group_ids,
                        );
                    }
                    GroupKind::Constant(_) => unreachable!(),
                }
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
