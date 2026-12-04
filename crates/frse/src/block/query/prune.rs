//! Block-level pruning metadata and zero-false-negative pruning predicates:
//! - Exact `(min, max)` zone maps over non-null rows, computed lazily once and cached in memory
//!   via `OnceLock` (hosts with external footers such as Parquet/Vortex/Iceberg can read
//!   [`FrseBlock::min_value`] / [`FrseBlock::max_value`] at encode time and persist them in their
//!   own page index).
//! - Clean `Direct` radix alphabet (`Alphabet16` / `Alphabet64`) and `SkeletonTemplate` character-set /
//!   format rejection in `O(1)`.

use super::super::{BlockData, FrseBlock, ResidualData, ZoneMapCache, raw_row_span};
use crate::codecs::mini_block::{GroupKind, MINI_BLOCK_ROWS, MiniBlockIds};
use crate::config::{STREAM_BATCH_BYTES, STREAM_BATCH_ROWS};
use crate::util::bitmap::{is_valid_bit, validity_word};
use crate::util::bytes::next_prefix_upper_bound;

impl FrseBlock {
    /// Minimum non-null value in this block under unsigned byte lexicographic order (`None` if the
    /// block has zero non-null rows).
    ///
    /// Lazily computed once and cached in memory. Container formats with external footers
    /// (Parquet, Vortex, Iceberg, Lance) can call this at encode time to record page-level
    /// statistics without duplicating raw strings inside the `FRSE` block header.
    #[inline]
    #[must_use]
    pub fn min_value(&self) -> Option<&[u8]> {
        self.zone_map_bounds().map(|(min_val, _)| min_val)
    }

    /// Maximum non-null value in this block under unsigned byte lexicographic order (`None` if the
    /// block has zero non-null rows).
    ///
    /// Lazily computed once and cached in memory.
    #[inline]
    #[must_use]
    pub fn max_value(&self) -> Option<&[u8]> {
        self.zone_map_bounds().map(|(_, max_val)| max_val)
    }

    /// Borrow already-cached `(min, max)` bounds if populated, without triggering computation.
    #[inline]
    pub(super) fn cached_zone_map_bounds(&self) -> Option<(&[u8], &[u8])> {
        self.zone_map
            .get()
            .and_then(|cached| cached.as_ref())
            .map(|cache| self.resolve_zone_map_cache(cache))
    }

    /// Borrow `(min, max)` over non-null rows, populating `self.zone_map` lazily on first call.
    #[inline]
    pub(super) fn zone_map_bounds(&self) -> Option<(&[u8], &[u8])> {
        self.zone_map
            .get_or_init(|| self.compute_zone_map())
            .as_ref()
            .map(|cache| self.resolve_zone_map_cache(cache))
    }

    #[inline]
    fn resolve_zone_map_cache<'a>(&'a self, cache: &'a ZoneMapCache) -> (&'a [u8], &'a [u8]) {
        match cache {
            ZoneMapCache::WholeDictAnchors(min_anchor_idx, max_anchor_idx) => {
                if let BlockData::WholeDictionary { anchors, .. } = &self.data {
                    (
                        anchors.slice(*min_anchor_idx as usize),
                        anchors.slice(*max_anchor_idx as usize),
                    )
                } else {
                    (&[], &[])
                }
            }
            ZoneMapCache::RawSpans((min_start, min_end), (max_start, max_end)) => {
                if let BlockData::Framed {
                    residuals: ResidualData::Raw { payload, .. },
                    ..
                } = &self.data
                {
                    (
                        &payload[*min_start..*min_end],
                        &payload[*max_start..*max_end],
                    )
                } else {
                    (&[], &[])
                }
            }
            ZoneMapCache::Owned(min_bytes, max_bytes) => {
                (min_bytes.as_slice(), max_bytes.as_slice())
            }
        }
    }

    /// Compute exact `(min, max)` over all non-null rows in this block.
    fn compute_zone_map(&self) -> Option<ZoneMapCache> {
        if self.valid_count() == 0 {
            return None;
        }
        let validity = self.validity.as_deref();
        match &self.data {
            BlockData::WholeDictionary { ids, .. } => {
                compute_zone_map_whole_dictionary(ids, self.num_rows, validity)
            }
            BlockData::Framed {
                prefix: None,
                row_out_offsets,
                residuals: ResidualData::Raw { offsets, payload },
            } => compute_zone_map_direct_raw(
                offsets.as_deref(),
                row_out_offsets,
                payload,
                self.num_rows,
                validity,
            ),
            BlockData::Framed {
                prefix: None,
                residuals: ResidualData::Empty,
                ..
            } => Some(ZoneMapCache::Owned(Vec::new(), Vec::new())),
            BlockData::Framed {
                row_out_offsets, ..
            } => self.compute_zone_map_framed(row_out_offsets, validity),
        }
    }

    fn compute_zone_map_framed(
        &self,
        row_out_offsets: &[u32],
        validity: Option<&[u8]>,
    ) -> Option<ZoneMapCache> {
        let mut decoded_buf = Vec::new();
        let mut batch_offsets = Vec::new();
        let mut min_buf = Vec::new();
        let mut max_buf = Vec::new();
        let mut has_bounds = false;
        let mut batch_start = 0usize;
        while batch_start < self.num_rows {
            let row_limit = (batch_start + STREAM_BATCH_ROWS).min(self.num_rows);
            let base_offset = row_out_offsets[batch_start];
            let mut batch_end = batch_start + 1;
            while batch_end < row_limit
                && row_out_offsets[batch_end + 1].saturating_sub(base_offset) <= STREAM_BATCH_BYTES
            {
                batch_end += 1;
            }
            if let Err(err) =
                self.decode_range(batch_start..batch_end, &mut decoded_buf, &mut batch_offsets)
            {
                panic!(
                    "internal decode_range invariant violated in compute_zone_map_framed: {err}"
                );
            }
            for local_row in 0..(batch_end - batch_start) {
                if !is_valid_bit(validity, batch_start + local_row) {
                    continue;
                }
                let row_slice = &decoded_buf
                    [batch_offsets[local_row] as usize..batch_offsets[local_row + 1] as usize];
                if !has_bounds {
                    min_buf.extend_from_slice(row_slice);
                    max_buf.extend_from_slice(row_slice);
                    has_bounds = true;
                } else {
                    if row_slice < min_buf.as_slice() {
                        min_buf.clear();
                        min_buf.extend_from_slice(row_slice);
                    }
                    if row_slice > max_buf.as_slice() {
                        max_buf.clear();
                        max_buf.extend_from_slice(row_slice);
                    }
                }
            }
            batch_start = batch_end;
        }
        if !has_bounds {
            return None;
        }
        min_buf.shrink_to_fit();
        max_buf.shrink_to_fit();
        Some(ZoneMapCache::Owned(min_buf, max_buf))
    }

    /// Block-level point pruning predicate with **zero false negatives**: returns `false` only when
    /// it is mathematically impossible for any non-null row in this block to equal `needle`.
    ///
    /// Combines:
    /// 1. All-null / empty-block rejection.
    /// 2. Clean `Direct` radix alphabet (`Alphabet16` / `Alphabet64`) and `SkeletonTemplate` format
    ///    rejection in `O(1)` when `exceptions.is_none()`.
    /// 3. Exact `(min, max)` zone-map bounds check (`needle < min || needle > max`).
    #[must_use]
    pub fn might_contain(&self, needle: &[u8]) -> bool {
        if self.valid_count() == 0 {
            return false;
        }
        // Check O(log D) sorted dictionary membership or O(1) alphabet/skeleton first (avoids
        // computing the lazy zone map when rejected!).
        if let BlockData::WholeDictionary { anchors, .. } = &self.data {
            if anchors.binary_search(needle).is_err() {
                return false;
            }
        } else if let BlockData::Framed {
            prefix: None,
            residuals,
            ..
        } = &self.data
        {
            match residuals {
                ResidualData::Empty => {
                    if !needle.is_empty() {
                        return false;
                    }
                }
                ResidualData::Nibble16 {
                    alphabet,
                    exceptions: None,
                    ..
                } => {
                    if !alphabet.covers(needle) {
                        return false;
                    }
                }
                ResidualData::Radix64 {
                    alphabet,
                    exceptions: None,
                    ..
                } => {
                    if !alphabet.covers(needle) {
                        return false;
                    }
                }
                ResidualData::SkeletonNibble16 {
                    alphabet,
                    skeleton,
                    exceptions: None,
                    ..
                } if !skeleton.matches_row(needle, alphabet) => {
                    return false;
                }
                _ => {}
            }
        }
        let Some((min_val, max_val)) = self.zone_map_bounds() else {
            return false;
        };
        needle >= min_val && needle <= max_val
    }

    /// Block-level range pruning predicate with **zero false negatives**: returns `false` only
    /// when no non-null row in this block can fall inside the interval bounded by `lower` and
    /// `upper`.
    ///
    /// Each bound is `Some((value, inclusive))` (`true` for `>=`/`<=`, `false` for `>`/`<`), or
    /// `None` for an unbounded side.
    #[must_use]
    pub fn might_contain_range(
        &self,
        lower: Option<(&[u8], bool)>,
        upper: Option<(&[u8], bool)>,
    ) -> bool {
        if self.valid_count() == 0 {
            return false;
        }
        if let (Some((lower_bound, lower_inclusive)), Some((upper_bound, upper_inclusive))) =
            (lower, upper)
            && (lower_bound > upper_bound
                || (lower_bound == upper_bound && !(lower_inclusive && upper_inclusive)))
        {
            return false;
        }
        if let BlockData::WholeDictionary { anchors, .. } = &self.data {
            let lo = match lower {
                Some((bound, true)) => anchors.partition_point(|entry| entry < bound),
                Some((bound, false)) => anchors.partition_point(|entry| entry <= bound),
                None => 0,
            };
            let hi = match upper {
                Some((bound, true)) => anchors.partition_point(|entry| entry <= bound),
                Some((bound, false)) => anchors.partition_point(|entry| entry < bound),
                None => anchors.count(),
            };
            if lo >= hi {
                return false;
            }
        }
        let Some((min_val, max_val)) = self.zone_map_bounds() else {
            return false;
        };
        if let Some((lower_bound, lower_inclusive)) = lower
            && (max_val < lower_bound || (!lower_inclusive && max_val == lower_bound))
        {
            return false;
        }
        if let Some((upper_bound, upper_inclusive)) = upper
            && (min_val > upper_bound || (!upper_inclusive && min_val == upper_bound))
        {
            return false;
        }
        true
    }

    /// Block-level prefix pruning predicate with **zero false negatives**: returns `false` only
    /// when no non-null row in this block can start with `prefix`.
    #[must_use]
    pub fn might_contain_prefix(&self, prefix: &[u8]) -> bool {
        if self.valid_count() == 0 {
            return false;
        }
        if prefix.is_empty() {
            return true;
        }
        if let BlockData::Framed {
            prefix: None,
            residuals,
            ..
        } = &self.data
        {
            match residuals {
                ResidualData::Empty => return false,
                ResidualData::Nibble16 {
                    alphabet,
                    exceptions: None,
                    ..
                } => {
                    if !alphabet.covers(prefix) {
                        return false;
                    }
                }
                ResidualData::Radix64 {
                    alphabet,
                    exceptions: None,
                    ..
                } => {
                    if !alphabet.covers(prefix) {
                        return false;
                    }
                }
                ResidualData::SkeletonNibble16 {
                    alphabet,
                    skeleton,
                    exceptions: None,
                    ..
                } => {
                    if prefix.len() > usize::from(skeleton.total_len) {
                        return false;
                    }
                    for (pos, &byte) in prefix.iter().enumerate() {
                        if ((skeleton.const_mask >> pos) & 1) != 0 {
                            if skeleton.template_bytes[pos] != byte {
                                return false;
                            }
                        } else if alphabet.inverse[usize::from(byte)] == 255 {
                            return false;
                        }
                    }
                }
                _ => {}
            }
        }
        let upper = next_prefix_upper_bound(prefix);
        self.might_contain_range(
            Some((prefix, true)),
            upper.as_deref().map(|upper_bytes| (upper_bytes, false)),
        )
    }

    /// Block-level substring pruning predicate with **zero false negatives**: returns `false` only
    /// when no non-null row in this block can contain `needle` (e.g. all-null block, `Direct +
    /// Empty`, or clean `Direct` radix alphabet/skeleton character-set rejection).
    #[must_use]
    pub fn might_contain_substring(&self, needle: &[u8]) -> bool {
        if self.valid_count() == 0 {
            return false;
        }
        if needle.is_empty() {
            return true;
        }
        if let BlockData::Framed {
            prefix: None,
            residuals,
            ..
        } = &self.data
        {
            match residuals {
                ResidualData::Empty => return false,
                ResidualData::Nibble16 {
                    alphabet,
                    exceptions: None,
                    ..
                } => return alphabet.covers(needle),
                ResidualData::Radix64 {
                    alphabet,
                    exceptions: None,
                    ..
                } => return alphabet.covers(needle),
                ResidualData::SkeletonNibble16 {
                    alphabet,
                    skeleton,
                    exceptions: None,
                    ..
                } => {
                    return needle.len() <= usize::from(skeleton.total_len)
                        && needle.iter().all(|&byte| {
                            alphabet.inverse[usize::from(byte)] != 255
                                || skeleton.has_const_byte(byte)
                        });
                }
                _ => {}
            }
        }
        true
    }
}

/// Track the minimum and maximum anchor IDs referenced by at least one valid row so a NULL-only
/// `""` placeholder (or unreferenced wire anchor) never skews `min_value()` / `max_value()`.
/// Because `WholeDictionary` anchors are strictly sorted, ID order equals lexicographic byte order
/// (zero allocations, zero byte comparisons).
fn compute_zone_map_whole_dictionary(
    ids: &MiniBlockIds,
    num_rows: usize,
    validity: Option<&[u8]>,
) -> Option<ZoneMapCache> {
    let mut min_id = u32::MAX;
    let mut max_id = 0u32;
    let mut found = false;
    let mut group_ids = [0u32; MINI_BLOCK_ROWS];
    for group_idx in 0..ids.group_count() {
        let count = (num_rows - group_idx * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS);
        let valid_word = validity_word(validity, group_idx, num_rows);
        if valid_word == 0 {
            continue;
        }
        match ids.group_kind(group_idx) {
            GroupKind::Constant(const_id) => {
                min_id = min_id.min(const_id);
                max_id = max_id.max(const_id);
                found = true;
            }
            GroupKind::Sparse { base_id, exc_mask } => {
                if (valid_word & !exc_mask) != 0 {
                    min_id = min_id.min(base_id);
                    max_id = max_id.max(base_id);
                    found = true;
                }
                if (valid_word & exc_mask) != 0 {
                    let exc_count = exc_mask.count_ones() as usize;
                    ids.unpack_sparse_exceptions(group_idx, exc_count, &mut group_ids);
                    let mut mask = exc_mask;
                    let mut exc_idx = 0usize;
                    while mask != 0 {
                        let lane = mask.trailing_zeros() as usize;
                        if ((valid_word >> lane) & 1) != 0 {
                            let anchor_id = group_ids[exc_idx];
                            min_id = min_id.min(anchor_id);
                            max_id = max_id.max(anchor_id);
                            found = true;
                        }
                        exc_idx += 1;
                        mask &= mask - 1;
                    }
                }
            }
            GroupKind::Packed => {
                ids.unpack_group(group_idx, count, &mut group_ids);
                let mut active_mask = valid_word;
                while active_mask != 0 {
                    let lane = active_mask.trailing_zeros() as usize;
                    let anchor_id = group_ids[lane];
                    min_id = min_id.min(anchor_id);
                    max_id = max_id.max(anchor_id);
                    found = true;
                    active_mask &= active_mask - 1;
                }
            }
        }
    }
    found.then_some(ZoneMapCache::WholeDictAnchors(min_id, max_id))
}

/// Find `(min, max)` spans directly in `Direct + Raw` payload (zero byte duplication).
fn compute_zone_map_direct_raw(
    offsets: Option<&[u32]>,
    row_out_offsets: &[u32],
    payload: &[u8],
    num_rows: usize,
    validity: Option<&[u8]>,
) -> Option<ZoneMapCache> {
    let mut min_entry: Option<((usize, usize), &[u8])> = None;
    let mut max_entry: Option<((usize, usize), &[u8])> = None;
    for row_idx in 0..num_rows {
        if !is_valid_bit(validity, row_idx) {
            continue;
        }
        let span = raw_row_span(offsets, row_out_offsets, row_idx);
        let row_slice = &payload[span.0..span.1];
        if min_entry.is_none_or(|(_, current)| row_slice < current) {
            min_entry = Some((span, row_slice));
        }
        if max_entry.is_none_or(|(_, current)| row_slice > current) {
            max_entry = Some((span, row_slice));
        }
    }
    Some(ZoneMapCache::RawSpans(min_entry?.0, max_entry?.0))
}
