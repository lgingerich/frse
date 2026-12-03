//! Block-level pruning metadata and zero-false-negative pruning predicates:
//! - Exact `(min, max)` zone maps over non-null rows, computed lazily once and cached in memory
//!   via `OnceLock` (hosts with external footers such as Parquet/Vortex/Iceberg can read
//!   [`FrseBlock::min_value`] / [`FrseBlock::max_value`] at encode time and persist them in their
//!   own page index).
//! - Clean `Direct` radix alphabet (`Alpha16` / `Alpha64`) and `SkeletonTemplate` character-set /
//!   format rejection in `O(1)`.

use super::super::{AnchorTable, BlockData, FrseBlock, ResidualData, ZoneMapCache, raw_row_span};
use crate::codecs::mini_block::{GroupKind, MiniBlockIds};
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
        self.zone_map_bounds().map(|(min, _)| min)
    }

    /// Maximum non-null value in this block under unsigned byte lexicographic order (`None` if the
    /// block has zero non-null rows).
    ///
    /// Lazily computed once and cached in memory.
    #[inline]
    #[must_use]
    pub fn max_value(&self) -> Option<&[u8]> {
        self.zone_map_bounds().map(|(_, max)| max)
    }

    /// Borrow already-cached `(min, max)` bounds if populated, without triggering computation.
    #[inline]
    pub(super) fn cached_zone_map_bounds(&self) -> Option<(&[u8], &[u8])> {
        self.zone_map
            .get()
            .and_then(|opt| opt.as_ref())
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
            ZoneMapCache::WholeDictAnchors(min_i, max_i) => {
                if let BlockData::WholeDict { anchors, .. } = &self.data {
                    (
                        anchors.slice(*min_i as usize),
                        anchors.slice(*max_i as usize),
                    )
                } else {
                    (&[], &[])
                }
            }
            ZoneMapCache::RawSpans((ms, me), (xs, xe)) => {
                if let BlockData::Framed {
                    residuals: ResidualData::Raw { payload, .. },
                    ..
                } = &self.data
                {
                    (&payload[*ms..*me], &payload[*xs..*xe])
                } else {
                    (&[], &[])
                }
            }
            ZoneMapCache::Owned(min, max) => (min.as_slice(), max.as_slice()),
        }
    }

    /// Compute exact `(min, max)` over all non-null rows in this block.
    fn compute_zone_map(&self) -> Option<ZoneMapCache> {
        if self.valid_count() == 0 {
            return None;
        }
        let validity = self.validity.as_deref();
        match &self.data {
            BlockData::WholeDict { anchors, ids, .. } => {
                compute_zone_map_whole_dict(anchors, ids, self.num_rows, validity)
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
        let mut buf = Vec::new();
        let mut offs = Vec::new();
        let mut min_buf = Vec::new();
        let mut max_buf = Vec::new();
        let mut has_bounds = false;
        let mut start = 0usize;
        while start < self.num_rows {
            let row_limit = (start + STREAM_BATCH_ROWS).min(self.num_rows);
            let base_off = row_out_offsets[start];
            let mut end = start + 1;
            while end < row_limit
                && row_out_offsets[end + 1].saturating_sub(base_off) <= STREAM_BATCH_BYTES
            {
                end += 1;
            }
            let _ = self.decode_range(start..end, &mut buf, &mut offs);
            for i in 0..(end - start) {
                if !is_valid_bit(validity, start + i) {
                    continue;
                }
                let s = &buf[offs[i] as usize..offs[i + 1] as usize];
                if !has_bounds {
                    min_buf.extend_from_slice(s);
                    max_buf.extend_from_slice(s);
                    has_bounds = true;
                } else {
                    if s < min_buf.as_slice() {
                        min_buf.clear();
                        min_buf.extend_from_slice(s);
                    }
                    if s > max_buf.as_slice() {
                        max_buf.clear();
                        max_buf.extend_from_slice(s);
                    }
                }
            }
            start = end;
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
    /// 2. Clean `Direct` radix alphabet (`Alpha16` / `Alpha64`) and `SkeletonTemplate` format
    ///    rejection in `O(1)` when `exceptions.is_none()`.
    /// 3. Exact `(min, max)` zone-map bounds check (`needle < min || needle > max`).
    #[must_use]
    pub fn might_contain(&self, needle: &[u8]) -> bool {
        if self.valid_count() == 0 {
            return false;
        }
        // Check O(1) alphabet/skeleton first (avoids computing lazy zone map when rejected!).
        if let BlockData::Framed {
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
                    alpha,
                    exceptions: None,
                    ..
                } => {
                    if !alpha.covers(needle) {
                        return false;
                    }
                }
                ResidualData::Radix64 {
                    alpha,
                    exceptions: None,
                    ..
                } => {
                    if !alpha.covers(needle) {
                        return false;
                    }
                }
                ResidualData::SkeletonNibble16 {
                    alpha,
                    skeleton,
                    exceptions: None,
                    ..
                } if !skeleton.matches_row(needle, alpha) => {
                    return false;
                }
                _ => {}
            }
        }
        let Some((min, max)) = self.zone_map_bounds() else {
            return false;
        };
        needle >= min && needle <= max
    }

    /// Block-level range pruning predicate with **zero false negatives**: returns `false` only
    /// when no non-null row in this block can fall inside the interval bounded by `lo` and `hi`.
    ///
    /// Each bound is `Some((value, inclusive))` (`true` for `>=`/`<=`, `false` for `>`/`<`), or
    /// `None` for an unbounded side.
    #[must_use]
    pub fn might_contain_range(
        &self,
        lo: Option<(&[u8], bool)>,
        hi: Option<(&[u8], bool)>,
    ) -> bool {
        if self.valid_count() == 0 {
            return false;
        }
        if let (Some((l, inc_l)), Some((h, inc_h))) = (lo, hi)
            && (l > h || (l == h && !(inc_l && inc_h)))
        {
            return false;
        }
        let Some((min, max)) = self.zone_map_bounds() else {
            return false;
        };
        if let Some((l, inc_l)) = lo
            && (max < l || (!inc_l && max == l))
        {
            return false;
        }
        if let Some((h, inc_h)) = hi
            && (min > h || (!inc_h && min == h))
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
                    alpha,
                    exceptions: None,
                    ..
                } => {
                    if !alpha.covers(prefix) {
                        return false;
                    }
                }
                ResidualData::Radix64 {
                    alpha,
                    exceptions: None,
                    ..
                } => {
                    if !alpha.covers(prefix) {
                        return false;
                    }
                }
                ResidualData::SkeletonNibble16 {
                    alpha,
                    skeleton,
                    exceptions: None,
                    ..
                } => {
                    if prefix.len() > usize::from(skeleton.total_len) {
                        return false;
                    }
                    for (pos, &b) in prefix.iter().enumerate() {
                        if ((skeleton.const_mask >> pos) & 1) != 0 {
                            if skeleton.template_bytes[pos] != b {
                                return false;
                            }
                        } else if alpha.inv[usize::from(b)] == 255 {
                            return false;
                        }
                    }
                }
                _ => {}
            }
        }
        let upper = next_prefix_upper_bound(prefix);
        self.might_contain_range(Some((prefix, true)), upper.as_deref().map(|u| (u, false)))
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
                    alpha,
                    exceptions: None,
                    ..
                } => return alpha.covers(needle),
                ResidualData::Radix64 {
                    alpha,
                    exceptions: None,
                    ..
                } => return alpha.covers(needle),
                ResidualData::SkeletonNibble16 {
                    alpha,
                    skeleton,
                    exceptions: None,
                    ..
                } => {
                    return needle.len() <= usize::from(skeleton.total_len)
                        && needle.iter().all(|&b| {
                            alpha.inv[usize::from(b)] != 255 || skeleton.has_const_byte(b)
                        });
                }
                _ => {}
            }
        }
        true
    }
}

/// Track which anchors are referenced by at least one valid row so a NULL-only `""` placeholder
/// anchor never skews `min_value()`. Stores lightweight anchor indices (zero byte duplication).
fn compute_zone_map_whole_dict(
    anchors: &AnchorTable,
    ids: &MiniBlockIds,
    num_rows: usize,
    validity: Option<&[u8]>,
) -> Option<ZoneMapCache> {
    let mut used = vec![false; anchors.count()];
    let mut grp_ids = [0u32; 64];
    for g in 0..ids.group_count() {
        let count = (num_rows - g * 64).min(64);
        let vw = validity_word(validity, g, num_rows);
        if vw == 0 {
            continue;
        }
        match ids.group_kind(g) {
            GroupKind::Constant(c) => used[c as usize] = true,
            GroupKind::Packed => {
                ids.unpack_group(g, count, &mut grp_ids);
                let mut m = vw;
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    used[grp_ids[lane] as usize] = true;
                    m &= m - 1;
                }
            }
        }
    }
    let mut min_entry: Option<(u32, &[u8])> = None;
    let mut max_entry: Option<(u32, &[u8])> = None;
    for (a, &is_used) in used.iter().enumerate() {
        if !is_used {
            continue;
        }
        let s = anchors.slice(a);
        if min_entry.is_none_or(|(_, cur)| s < cur) {
            min_entry = Some((a as u32, s));
        }
        if max_entry.is_none_or(|(_, cur)| s > cur) {
            max_entry = Some((a as u32, s));
        }
    }
    Some(ZoneMapCache::WholeDictAnchors(min_entry?.0, max_entry?.0))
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
    for r in 0..num_rows {
        if !is_valid_bit(validity, r) {
            continue;
        }
        let span = raw_row_span(offsets, row_out_offsets, r);
        let s = &payload[span.0..span.1];
        if min_entry.is_none_or(|(_, cur)| s < cur) {
            min_entry = Some((span, s));
        }
        if max_entry.is_none_or(|(_, cur)| s > cur) {
            max_entry = Some((span, s));
        }
    }
    Some(ZoneMapCache::RawSpans(min_entry?.0, max_entry?.0))
}
