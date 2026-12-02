//! Block-level pruning metadata and zero-false-negative pruning predicates:
//! - Exact `(min, max)` zone maps over non-null rows, computed lazily once and cached in memory
//!   via `OnceLock` (hosts with external footers such as Parquet/Vortex/Iceberg can read
//!   [`FrseBlock::min_value`] / [`FrseBlock::max_value`] at encode time and persist them in their
//!   own page index).
//! - Clean `Direct` radix alphabet (`Alpha16` / `Alpha64`) and `SkeletonTemplate` character-set /
//!   format rejection in `O(1)`.

use super::super::{BlockData, FrseBlock, ResidualData, raw_row_span};
use crate::codecs::mini_block::GroupKind;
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

    /// Borrow `(min, max)` over non-null rows, populating `self.zone_map` lazily on first call.
    #[inline]
    pub(super) fn zone_map_bounds(&self) -> Option<(&[u8], &[u8])> {
        self.zone_map
            .get_or_init(|| self.compute_zone_map())
            .as_ref()
            .map(|(min, max)| (min.as_slice(), max.as_slice()))
    }

    /// Compute exact `(min, max)` over all non-null rows in this block.
    fn compute_zone_map(&self) -> Option<(Vec<u8>, Vec<u8>)> {
        if self.valid_count() == 0 {
            return None;
        }
        let validity = self.validity.as_deref();
        match &self.data {
            BlockData::WholeDict { anchors, ids, .. } => {
                // Track which anchors are actually referenced by at least one valid row so a
                // NULL-only `""` placeholder anchor never skews `min_value()`.
                let n_anc = anchors.count();
                let mut used = vec![false; n_anc];
                let mut grp_ids = [0u32; 64];
                for g in 0..ids.group_count() {
                    let count = (self.num_rows - g * 64).min(64);
                    let vw = validity_word(validity, g, self.num_rows);
                    if vw == 0 {
                        continue;
                    }
                    match ids.group_kind(g) {
                        GroupKind::Constant(c) => {
                            used[c as usize] = true;
                        }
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
                let mut min_s: Option<&[u8]> = None;
                let mut max_s: Option<&[u8]> = None;
                for (a, &is_used) in used.iter().enumerate() {
                    if !is_used {
                        continue;
                    }
                    let s = anchors.slice(a);
                    min_s = Some(match min_s {
                        Some(cur) if cur <= s => cur,
                        _ => s,
                    });
                    max_s = Some(match max_s {
                        Some(cur) if cur >= s => cur,
                        _ => s,
                    });
                }
                Some((min_s?.to_vec(), max_s?.to_vec()))
            }
            BlockData::Framed {
                prefix: None,
                row_out_offsets,
                residuals: ResidualData::Raw { offsets, payload },
            } => {
                let offs_ref = offsets.as_deref();
                let mut min_s: Option<&[u8]> = None;
                let mut max_s: Option<&[u8]> = None;
                for r in 0..self.num_rows {
                    if !is_valid_bit(validity, r) {
                        continue;
                    }
                    let (ps, pe) = raw_row_span(offs_ref, row_out_offsets, r);
                    let s = &payload[ps..pe];
                    min_s = Some(match min_s {
                        Some(cur) if cur <= s => cur,
                        _ => s,
                    });
                    max_s = Some(match max_s {
                        Some(cur) if cur >= s => cur,
                        _ => s,
                    });
                }
                Some((min_s?.to_vec(), max_s?.to_vec()))
            }
            BlockData::Framed {
                prefix: None,
                residuals: ResidualData::Empty,
                ..
            } => Some((Vec::new(), Vec::new())),
            BlockData::Framed {
                row_out_offsets, ..
            } => {
                const MAX_BATCH_ROWS: usize = 2048;
                const MAX_BATCH_BYTES: u32 = 65_536;
                let mut buf = Vec::new();
                let mut offs = Vec::new();
                let mut min_v: Option<Vec<u8>> = None;
                let mut max_v: Option<Vec<u8>> = None;
                let mut start = 0usize;
                while start < self.num_rows {
                    let row_limit = (start + MAX_BATCH_ROWS).min(self.num_rows);
                    let base_off = row_out_offsets[start];
                    let mut end = start + 1;
                    while end < row_limit
                        && row_out_offsets[end + 1].saturating_sub(base_off) <= MAX_BATCH_BYTES
                    {
                        end += 1;
                    }
                    let _ = self.decode_range(start..end, &mut buf, &mut offs);
                    for i in 0..(end - start) {
                        let r = start + i;
                        if !is_valid_bit(validity, r) {
                            continue;
                        }
                        let s = &buf[offs[i] as usize..offs[i + 1] as usize];
                        if min_v.as_deref().is_none_or(|cur| s < cur) {
                            min_v = Some(s.to_vec());
                        }
                        if max_v.as_deref().is_none_or(|cur| s > cur) {
                            max_v = Some(s.to_vec());
                        }
                    }
                    start = end;
                }
                Some((min_v?, max_v?))
            }
        }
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
