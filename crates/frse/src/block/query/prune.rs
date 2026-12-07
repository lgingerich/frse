//! Block-level pruning metadata and zero-false-negative pruning predicates:
//! - Exact `(min, max)` zone maps over non-null rows, computed lazily once and cached in memory
//!   via `OnceLock` (hosts with external footers such as Parquet/Vortex/Iceberg can read
//!   [`FrseBlock::value_min`] / [`FrseBlock::value_max`] at encode time and persist them in their
//!   own page index).
//! - Clean `Direct` radix alphabet (`Alphabet16` / `Alphabet64`) and `SkeletonTemplate`
//!   character-set / format rejection in `O(1)`.

use std::ops::{Bound, Range};

use super::super::{
    AnchorTable, BlockData, FrseBlock, ResidualData, Sorted, ZoneMapCache, raw_row_span,
};
use crate::codecs::mini_block::{GroupKind, MINI_BLOCK_ROWS, MiniBlockIds, group_row_count};
use crate::util::bitmap::{is_valid_bit, validity_word};
use crate::util::bytes::next_prefix_upper_bound;
use crate::util::narrow;
use crate::util::scratch::with_query_scratch;

impl FrseBlock {
    /// Minimum non-null value in this block under unsigned byte lexicographic order (`None` if the
    /// block has zero non-null rows).
    ///
    /// Lazily computed once and cached in memory. Container formats with external footers
    /// (Parquet, Vortex, Iceberg, Lance) can call this at encode time to record page-level
    /// statistics without duplicating raw strings inside the `FRSE` block header.
    #[inline]
    #[must_use]
    pub(in crate::block) fn value_min_impl(&self) -> Option<&[u8]> {
        self.zone_map_bounds().map(|(value_min, _)| value_min)
    }

    /// Maximum non-null value in this block under unsigned byte lexicographic order (`None` if the
    /// block has zero non-null rows).
    ///
    /// Lazily computed once and cached in memory.
    #[inline]
    #[must_use]
    pub(in crate::block) fn value_max_impl(&self) -> Option<&[u8]> {
        self.zone_map_bounds().map(|(_, value_max)| value_max)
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
            ZoneMapCache::WholeDictionaryAnchors { id_min, id_max } => {
                if let BlockData::WholeDictionary { anchors, .. } = &self.data {
                    (
                        anchors.slice(*id_min as usize),
                        anchors.slice(*id_max as usize),
                    )
                } else {
                    unreachable!("ZoneMapCache variant is built from, and must match, BlockData")
                }
            }
            ZoneMapCache::RawSpans { min, max } => {
                if let BlockData::Framed {
                    residuals: ResidualData::Raw { payload, .. },
                    ..
                } = &self.data
                {
                    (
                        &payload[min.start as usize..min.end as usize],
                        &payload[max.start as usize..max.end as usize],
                    )
                } else {
                    unreachable!("ZoneMapCache variant is built from, and must match, BlockData")
                }
            }
            ZoneMapCache::Owned { min, max } => (min.as_slice(), max.as_slice()),
        }
    }

    /// Compute exact `(min, max)` over all non-null rows in this block.
    fn compute_zone_map(&self) -> Option<ZoneMapCache> {
        if self.valid_count() == 0 {
            return None;
        }
        let validity = self.validity.as_deref();
        let zone_map = match &self.data {
            BlockData::WholeDictionary { ids, .. } => {
                compute_zone_map_whole_dictionary(ids, self.row_count as usize, validity)
            }
            BlockData::Framed {
                prefix: None,
                row_out_offsets,
                residuals:
                    ResidualData::Raw {
                        byte_offsets,
                        payload,
                    },
            } => compute_zone_map_direct_raw(
                byte_offsets.as_deref(),
                row_out_offsets,
                payload,
                self.row_count as usize,
                validity,
            ),
            BlockData::Framed {
                prefix: None,
                residuals: ResidualData::Empty,
                ..
            } => Some(ZoneMapCache::Owned {
                min: Vec::new(),
                max: Vec::new(),
            }),
            BlockData::Framed {
                row_out_offsets, ..
            } => self.compute_zone_map_framed(row_out_offsets, validity),
        };
        assert!(
            zone_map.is_some(),
            "a block with a valid row has bounds: its validity bitmap marks valid_count rows"
        );
        zone_map
    }

    fn compute_zone_map_framed(
        &self,
        row_out_offsets: &[u32],
        validity: Option<&[u8]>,
    ) -> Option<ZoneMapCache> {
        let mut value_min_buffer = Vec::new();
        let mut value_max_buffer = Vec::new();
        let mut has_bounds = false;
        self.for_each_row_batched(row_out_offsets, |row_index, row_slice| {
            if !is_valid_bit(validity, row_index) {
                return;
            }
            if has_bounds {
                if row_slice < value_min_buffer.as_slice() {
                    value_min_buffer.clear();
                    value_min_buffer.extend_from_slice(row_slice);
                }
                if row_slice > value_max_buffer.as_slice() {
                    value_max_buffer.clear();
                    value_max_buffer.extend_from_slice(row_slice);
                }
            } else {
                value_min_buffer.extend_from_slice(row_slice);
                value_max_buffer.extend_from_slice(row_slice);
                has_bounds = true;
            }
        });
        if !has_bounds {
            return None;
        }
        assert!(
            value_min_buffer <= value_max_buffer,
            "min and max are the least and greatest of the same rows"
        );
        value_min_buffer.shrink_to_fit();
        value_max_buffer.shrink_to_fit();
        Some(ZoneMapCache::Owned {
            min: value_min_buffer,
            max: value_max_buffer,
        })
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
    pub(in crate::block) fn might_contain_impl(&self, needle: &[u8]) -> bool {
        if self.valid_count() == 0 {
            return false;
        }
        // Check O(log D) sorted dictionary membership or O(1) alphabet/skeleton first, so a
        // rejected needle never computes the lazy zone map.
        match &self.data {
            BlockData::WholeDictionary { anchors, .. } => {
                if anchors.binary_search(needle).is_err() {
                    return false;
                }
            }
            BlockData::Framed {
                prefix: None,
                residuals,
                ..
            } => match residuals {
                ResidualData::Empty if !needle.is_empty() => return false,
                ResidualData::Radix(radix) if !radix.might_contain_needle(needle) => return false,
                _ => {}
            },
            // A prefix frame has no O(1) membership check; the zone map decides.
            BlockData::Framed {
                prefix: Some(_), ..
            } => {}
        }
        let Some((value_min, value_max)) = self.zone_map_bounds() else {
            return false;
        };
        needle >= value_min && needle <= value_max
    }

    /// Block-level range pruning predicate with **zero false negatives**: returns `false` only
    /// when no non-null row in this block can fall inside the interval bounded by `lower` and
    /// `upper` (each side `Included`, `Excluded`, or `Unbounded`).
    #[must_use]
    pub(in crate::block) fn might_contain_range_impl(
        &self,
        lower: Bound<&[u8]>,
        upper: Bound<&[u8]>,
    ) -> bool {
        if self.valid_count() == 0 {
            return false;
        }
        if interval_is_empty(lower, upper) {
            return false;
        }
        if let BlockData::WholeDictionary { anchors, .. } = &self.data
            && anchor_id_range(anchors, lower, upper).is_empty()
        {
            return false;
        }
        let Some((value_min, value_max)) = self.zone_map_bounds() else {
            return false;
        };
        !zone_map_excludes(value_min, value_max, lower, upper)
    }

    /// Block-level prefix pruning predicate with **zero false negatives**: returns `false` only
    /// when no non-null row in this block can start with `prefix`.
    #[must_use]
    pub(in crate::block) fn might_contain_prefix_impl(&self, prefix: &[u8]) -> bool {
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
                ResidualData::Radix(radix) if !radix.might_start_with(prefix) => return false,
                _ => {}
            }
        }
        with_query_scratch(
            |scratch| &scratch.bound,
            |bound_buffer| {
                let upper = next_prefix_upper_bound(prefix, bound_buffer);
                self.might_contain_range_impl(
                    Bound::Included(prefix),
                    upper.map_or(Bound::Unbounded, Bound::Excluded),
                )
            },
        )
    }

    /// Block-level substring pruning predicate with **zero false negatives**: returns `false` only
    /// when no non-null row in this block can contain `needle` (e.g. all-null block, `Direct +
    /// Empty`, or clean `Direct` radix alphabet/skeleton character-set rejection).
    #[must_use]
    pub(in crate::block) fn might_contain_substring_impl(&self, needle: &[u8]) -> bool {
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
                ResidualData::Radix(radix) => return radix.might_contain_substring(needle),
                _ => {}
            }
        }
        true
    }
}

/// Whether no value can lie between `lower` and `upper`: `lower > upper`, or `lower == upper`
/// with either side exclusive.
pub(super) fn interval_is_empty(lower: Bound<&[u8]>, upper: Bound<&[u8]>) -> bool {
    match (lower, upper) {
        (Bound::Included(low), Bound::Included(high)) => low > high,
        (
            Bound::Included(low) | Bound::Excluded(low),
            Bound::Included(high) | Bound::Excluded(high),
        ) => low >= high,
        (Bound::Unbounded, _) | (_, Bound::Unbounded) => false,
    }
}

/// Whether a block whose non-null values span `value_min..=value_max` (its zone map) has none
/// between `lower` and `upper`.
pub(super) fn zone_map_excludes(
    value_min: &[u8],
    value_max: &[u8],
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
) -> bool {
    let all_below = match lower {
        Bound::Included(bound) => value_max < bound,
        Bound::Excluded(bound) => value_max <= bound,
        Bound::Unbounded => false,
    };
    let all_above = match upper {
        Bound::Included(bound) => value_min > bound,
        Bound::Excluded(bound) => value_min >= bound,
        Bound::Unbounded => false,
    };
    all_below || all_above
}

/// Ids of the (strictly sorted) `WholeDictionary` anchors between `lower` and `upper`; empty
/// (possibly with `start > end`) when none are.
pub(super) fn anchor_id_range(
    anchors: &AnchorTable<Sorted>,
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
) -> Range<usize> {
    let start = match lower {
        Bound::Included(bound) => anchors.partition_point(|anchor| anchor < bound),
        Bound::Excluded(bound) => anchors.partition_point(|anchor| anchor <= bound),
        Bound::Unbounded => 0,
    };
    let end = match upper {
        Bound::Included(bound) => anchors.partition_point(|anchor| anchor <= bound),
        Bound::Excluded(bound) => anchors.partition_point(|anchor| anchor < bound),
        Bound::Unbounded => anchors.count(),
    };
    assert!(
        end <= anchors.count(),
        "a partition point never passes the anchor count, so ids up to end exist"
    );
    start..end
}

/// Track the minimum and maximum anchor IDs referenced by at least one valid row so a NULL-only
/// `""` placeholder (or unreferenced wire anchor) never skews `value_min()` / `value_max()`.
/// Because `WholeDictionary` anchors are strictly sorted, ID order equals lexicographic byte order
/// (zero allocations, zero byte comparisons).
fn compute_zone_map_whole_dictionary(
    ids: &MiniBlockIds,
    row_count: usize,
    validity: Option<&[u8]>,
) -> Option<ZoneMapCache> {
    let mut id_bounds: Option<(u32, u32)> = None;
    let mut include = |id: u32| {
        id_bounds = Some(id_bounds.map_or((id, id), |(id_min, id_max)| {
            (id_min.min(id), id_max.max(id))
        }));
    };
    let mut group_ids = [0u32; MINI_BLOCK_ROWS];
    for group_index in 0..ids.group_count() {
        let count = group_row_count(row_count, group_index);
        let valid_word = validity_word(validity, group_index, row_count);
        if valid_word == 0 {
            continue;
        }
        match ids.group_kind(group_index) {
            GroupKind::Constant(constant_id) => {
                include(constant_id);
            }
            GroupKind::Sparse {
                base_id,
                exception_mask,
            } => {
                if (valid_word & !exception_mask) != 0 {
                    include(base_id);
                }
                if (valid_word & exception_mask) != 0 {
                    let exception_count = exception_mask.count_ones() as usize;
                    ids.unpack_sparse_exceptions(group_index, exception_count, &mut group_ids);
                    let mut mask = exception_mask;
                    let mut exception_index = 0usize;
                    while mask != 0 {
                        let lane = mask.trailing_zeros() as usize;
                        if ((valid_word >> lane) & 1) != 0 {
                            include(group_ids[exception_index]);
                        }
                        exception_index += 1;
                        mask &= mask - 1;
                    }
                }
            }
            GroupKind::Packed => {
                ids.unpack_group(group_index, count, &mut group_ids);
                let mut active_mask = valid_word;
                while active_mask != 0 {
                    let lane = active_mask.trailing_zeros() as usize;
                    include(group_ids[lane]);
                    active_mask &= active_mask - 1;
                }
            }
        }
    }
    if let Some((id_min, id_max)) = id_bounds {
        assert!(
            id_min <= id_max,
            "both bounds fold the same ids with min and max"
        );
    }
    id_bounds.map(|(id_min, id_max)| ZoneMapCache::WholeDictionaryAnchors { id_min, id_max })
}

/// Find `(min, max)` spans directly in `Direct + Raw` payload (zero byte duplication).
fn compute_zone_map_direct_raw(
    byte_offsets: Option<&[u32]>,
    row_out_offsets: &[u32],
    payload: &[u8],
    row_count: usize,
    validity: Option<&[u8]>,
) -> Option<ZoneMapCache> {
    let mut entry_min: Option<((usize, usize), &[u8])> = None;
    let mut entry_max: Option<((usize, usize), &[u8])> = None;
    for row_index in 0..row_count {
        if !is_valid_bit(validity, row_index) {
            continue;
        }
        let span = raw_row_span(byte_offsets, row_out_offsets, row_index);
        let row_slice = &payload[span.0..span.1];
        if entry_min.is_none_or(|(_, current)| row_slice < current) {
            entry_min = Some((span, row_slice));
        }
        if entry_max.is_none_or(|(_, current)| row_slice > current) {
            entry_max = Some((span, row_slice));
        }
    }
    let (span_min, row_min) = entry_min?;
    let (span_max, row_max) = entry_max?;
    assert!(
        row_min <= row_max,
        "row_min and row_max are the least and greatest of the same rows"
    );
    Some(ZoneMapCache::RawSpans {
        min: narrow(span_min.0)..narrow(span_min.1),
        max: narrow(span_max.0)..narrow(span_max.1),
    })
}
