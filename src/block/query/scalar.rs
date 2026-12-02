//! Scalar compressed-domain row operations (`byte_len`, `eq`, `row_eq`, `hash_row`,
//! `starts_with`, `cmp_bound`, `lt`, `gt`, `cmp_rows`, `contains`).

use std::cmp::Ordering;

use super::super::{BlockData, FrseBlock, ResidualData, raw_row_span, row_len, skel_row_span};
use crate::codecs::sym::{
    SymWidth, sym_early_exit_cmp, sym_early_exit_eq, sym_early_exit_starts_with, sym_u12_tokens_eq,
};
use crate::util::bytes::{fnv1a_64, slice_contains};

impl FrseBlock {
    /// Exact uncompressed byte length of `row_id` in strict `O(1)` time.
    #[inline(always)]
    #[must_use]
    pub fn byte_len(&self, row_id: usize) -> usize {
        match &self.data {
            BlockData::WholeDict { anchors, ids, .. } => anchors.len_of(ids.get(row_id) as usize),
            BlockData::Framed {
                row_out_offsets, ..
            } => row_len(row_out_offsets, row_id),
        }
    }

    /// Exact equality check `row == needle` with `O(1)` length reject, 1-hop anchor prefix
    /// short-circuit, and token-level early exit.
    #[inline]
    #[must_use]
    pub fn eq(&self, row_id: usize, needle: &[u8]) -> bool {
        if self.byte_len(row_id) != needle.len() {
            return false;
        }
        if needle.is_empty() {
            return true;
        }
        match &self.data {
            BlockData::WholeDict { anchors, ids, .. } => {
                anchors.slice(ids.get(row_id) as usize) == needle
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                let plen = if let Some(p) = prefix {
                    let ps = p.prefix_slice(row_id);
                    if !needle.starts_with(ps) {
                        return false;
                    }
                    ps.len()
                } else {
                    0
                };
                let rem = &needle[plen..];
                if rem.is_empty() {
                    return true;
                }
                match residuals {
                    ResidualData::Empty => true,
                    ResidualData::Raw { offsets, payload } => {
                        let (ps, pe) = raw_row_span(offsets.as_deref(), row_out_offsets, row_id);
                        &payload[ps..pe] == rem
                    }
                    ResidualData::Sym {
                        dict,
                        offsets,
                        payload,
                    } => sym_early_exit_eq(
                        dict,
                        payload,
                        offsets[row_id] as usize,
                        offsets[row_id + 1] as usize,
                        rem,
                    ),
                    ResidualData::Nibble16 { .. }
                    | ResidualData::SkeletonNibble16 { .. }
                    | ResidualData::Radix64 { .. } => {
                        self.with_decoded_row(row_id, |decoded| decoded == needle)
                    }
                }
            }
        }
    }

    /// Exact row-to-row equality (`WholeDict` ID compare or canonical compressed-token compare).
    ///
    /// Note: on `Sym` blocks produced by [`crate::FrseCodec::encode`], deterministic greedy
    /// parsing guarantees identical residuals have identical compressed tokens; adversarially
    /// crafted wire payloads with non-greedy symbol spellings are not re-parsed on load.
    #[inline]
    #[must_use]
    pub fn row_eq(&self, id_a: usize, id_b: usize) -> bool {
        if id_a == id_b {
            return true;
        }
        match &self.data {
            BlockData::WholeDict { ids, .. } => ids.get(id_a) == ids.get(id_b),
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                let len_a = row_len(row_out_offsets, id_a);
                let len_b = row_len(row_out_offsets, id_b);
                if len_a != len_b {
                    return false;
                }
                let pa = prefix.as_ref().map_or(&[][..], |p| p.prefix_slice(id_a));
                let pb = prefix.as_ref().map_or(&[][..], |p| p.prefix_slice(id_b));
                if pa.len() == pb.len() && pa == pb {
                    let rlen = len_a - pa.len();
                    if rlen == 0 {
                        return true;
                    }
                    match residuals {
                        ResidualData::Empty => return true,
                        ResidualData::Raw { offsets, payload } => {
                            let (sa, ea) = raw_row_span(offsets.as_deref(), row_out_offsets, id_a);
                            let (sb, eb) = raw_row_span(offsets.as_deref(), row_out_offsets, id_b);
                            return payload[sa..ea] == payload[sb..eb];
                        }
                        ResidualData::Sym {
                            dict,
                            offsets,
                            payload,
                        } => {
                            let (sa, ea) = (offsets[id_a] as usize, offsets[id_a + 1] as usize);
                            let (sb, eb) = (offsets[id_b] as usize, offsets[id_b + 1] as usize);
                            if ea - sa != eb - sb {
                                return false;
                            }
                            return match dict.width {
                                SymWidth::U8 => payload[sa..ea] == payload[sb..eb],
                                SymWidth::U12 => sym_u12_tokens_eq(payload, sa, sb, ea - sa),
                            };
                        }
                        ResidualData::SkeletonNibble16 {
                            skeleton,
                            offsets,
                            payload,
                            exceptions,
                            ..
                        } => {
                            let skel_plen = usize::from(skeleton.var_len).div_ceil(2);
                            let (sa, ea) = skel_row_span(offsets.as_deref(), skel_plen, id_a);
                            let (sb, eb) = skel_row_span(offsets.as_deref(), skel_plen, id_b);
                            if exceptions.is_none() || (sa < ea && sb < eb) {
                                return payload[sa..ea] == payload[sb..eb];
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
                            let (sa, ea) = (offsets[id_a] as usize, offsets[id_a + 1] as usize);
                            let (sb, eb) = (offsets[id_b] as usize, offsets[id_b + 1] as usize);
                            if exceptions.is_none() || (sa < ea && sb < eb) {
                                return payload[sa..ea] == payload[sb..eb];
                            }
                        }
                    }
                }
                self.with_decoded_row(id_a, |a| self.with_decoded_row(id_b, |b| a == b))
            }
        }
    }

    /// 64-bit FNV-1a hash of `row_id` (`O(1)` lazily cached anchor hash in `WholeDict`).
    #[inline]
    #[must_use]
    pub fn hash_row(&self, row_id: usize) -> u64 {
        if let BlockData::WholeDict { anchors, ids, .. } = &self.data {
            return anchors.hashes()[ids.get(row_id) as usize];
        }
        self.with_decoded_row(row_id, fnv1a_64)
    }

    /// Exact prefix check `row.starts_with(prefix)` with anchor short-circuit and early exit.
    #[inline]
    #[must_use]
    pub fn starts_with(&self, row_id: usize, prefix_needle: &[u8]) -> bool {
        if prefix_needle.is_empty() {
            return true;
        }
        if self.byte_len(row_id) < prefix_needle.len() {
            return false;
        }
        match &self.data {
            BlockData::WholeDict { anchors, ids, .. } => anchors
                .slice(ids.get(row_id) as usize)
                .starts_with(prefix_needle),
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                let pslice = prefix.as_ref().map_or(&[][..], |p| p.prefix_slice(row_id));
                let check = pslice.len().min(prefix_needle.len());
                if pslice[..check] != prefix_needle[..check] {
                    return false;
                }
                if prefix_needle.len() <= pslice.len() {
                    return true;
                }
                let rem = &prefix_needle[pslice.len()..];
                match residuals {
                    ResidualData::Empty => false,
                    ResidualData::Raw { offsets, payload } => {
                        let (ps, pe) = raw_row_span(offsets.as_deref(), row_out_offsets, row_id);
                        payload[ps..pe].starts_with(rem)
                    }
                    ResidualData::Sym {
                        dict,
                        offsets,
                        payload,
                    } => sym_early_exit_starts_with(
                        dict,
                        payload,
                        offsets[row_id] as usize,
                        offsets[row_id + 1] as usize,
                        rem,
                    ),
                    ResidualData::Nibble16 { .. }
                    | ResidualData::SkeletonNibble16 { .. }
                    | ResidualData::Radix64 { .. } => {
                        self.with_decoded_row(row_id, |decoded| decoded.starts_with(prefix_needle))
                    }
                }
            }
        }
    }

    /// Lexicographic comparison `row.cmp(bound)` with anchor short-circuit and token early exit.
    #[inline]
    #[must_use]
    pub fn cmp_bound(&self, row_id: usize, bound: &[u8]) -> Ordering {
        match &self.data {
            BlockData::WholeDict { anchors, ids, .. } => {
                anchors.slice(ids.get(row_id) as usize).cmp(bound)
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                let pslice = prefix.as_ref().map_or(&[][..], |p| p.prefix_slice(row_id));
                let common = pslice.len().min(bound.len());
                let ord = pslice[..common].cmp(&bound[..common]);
                if ord != Ordering::Equal {
                    return ord;
                }
                if bound.len() <= pslice.len() {
                    return row_len(row_out_offsets, row_id).cmp(&bound.len());
                }
                let rem_bound = &bound[pslice.len()..];
                match residuals {
                    ResidualData::Empty => Ordering::Less,
                    ResidualData::Raw { offsets, payload } => {
                        let (ps, pe) = raw_row_span(offsets.as_deref(), row_out_offsets, row_id);
                        payload[ps..pe].cmp(rem_bound)
                    }
                    ResidualData::Sym {
                        dict,
                        offsets,
                        payload,
                    } => sym_early_exit_cmp(
                        dict,
                        payload,
                        offsets[row_id] as usize,
                        offsets[row_id + 1] as usize,
                        rem_bound,
                    ),
                    ResidualData::Nibble16 { .. }
                    | ResidualData::SkeletonNibble16 { .. }
                    | ResidualData::Radix64 { .. } => {
                        self.with_decoded_row(row_id, |decoded| decoded.cmp(bound))
                    }
                }
            }
        }
    }

    /// Exact lexicographic less-than check `row < bound`.
    #[inline]
    #[must_use]
    pub fn lt(&self, row_id: usize, bound: &[u8]) -> bool {
        self.cmp_bound(row_id, bound) == Ordering::Less
    }

    /// Exact lexicographic greater-than check `row > bound`.
    #[inline]
    #[must_use]
    pub fn gt(&self, row_id: usize, bound: &[u8]) -> bool {
        self.cmp_bound(row_id, bound) == Ordering::Greater
    }

    /// Exact lexicographic comparison between two rows in this block.
    #[inline]
    #[must_use]
    pub fn cmp_rows(&self, id_a: usize, id_b: usize) -> Ordering {
        if id_a == id_b {
            return Ordering::Equal;
        }
        if let BlockData::WholeDict { anchors, ids, .. } = &self.data {
            let (ia, ib) = (ids.get(id_a) as usize, ids.get(id_b) as usize);
            return if ia == ib {
                Ordering::Equal
            } else {
                anchors.slice(ia).cmp(anchors.slice(ib))
            };
        }
        self.with_decoded_row(id_a, |a| self.with_decoded_row(id_b, |b| a.cmp(b)))
    }

    /// Exact single-row substring check `row.contains(needle)`.
    #[inline]
    #[must_use]
    pub fn contains(&self, row_id: usize, needle: &[u8]) -> bool {
        if needle.is_empty() {
            return true;
        }
        if self.byte_len(row_id) < needle.len() {
            return false;
        }
        if let BlockData::WholeDict { anchors, ids, .. } = &self.data {
            return slice_contains(anchors.slice(ids.get(row_id) as usize), needle);
        }
        self.with_decoded_row(row_id, |decoded| slice_contains(decoded, needle))
    }
}
