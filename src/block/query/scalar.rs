//! Scalar compressed-domain row operations and vectorized batch hashing with SQL three-valued
//! `NULL` semantics.

use std::cmp::Ordering;

use super::super::{BlockData, FrseBlock, ResidualData, raw_row_span, row_len, skel_row_span};
use crate::codecs::mini_block::GroupKind;
use crate::codecs::sym::{
    sym_early_exit_cmp, sym_early_exit_ends_with, sym_early_exit_eq, sym_early_exit_starts_with,
    sym_streams_eq,
};
use crate::config::{STREAM_BATCH_BYTES, STREAM_BATCH_ROWS};
use crate::errors::RowError;
use crate::util::bitmap::{is_valid_bit, validity_word};
use crate::util::bytes::{fnv1a_64, slice_contains};

impl FrseBlock {
    /// Exact uncompressed byte length of `row_id` in strict `O(1)` time (`0` for `NULL` rows).
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.num_rows()`.
    #[inline(always)]
    pub fn byte_len(&self, row_id: usize) -> Result<usize, RowError> {
        if row_id >= self.num_rows {
            return Err(RowError::out_of_bounds(row_id));
        }
        Ok(self.row_byte_len(row_id))
    }

    /// Byte length of `row_id`, which the caller guarantees is `< self.num_rows()`.
    #[inline(always)]
    pub(in crate::block) fn row_byte_len(&self, row_id: usize) -> usize {
        match &self.data {
            BlockData::WholeDict { anchors, ids, .. } => anchors.len_of(ids.get(row_id) as usize),
            BlockData::Framed {
                row_out_offsets, ..
            } => row_len(row_out_offsets, row_id),
        }
    }

    /// Exact equality check `row == needle` with SQL `NULL` semantics (`false` if `row_id` is
    /// `NULL`), `O(1)` length reject, 1-hop anchor prefix short-circuit, and token early exit.
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.num_rows()`.
    #[inline]
    pub fn eq(&self, row_id: usize, needle: &[u8]) -> Result<bool, RowError> {
        Ok(self.is_valid(row_id)? && self.eq_valid(row_id, needle))
    }

    /// Exact inequality check `row != needle` with SQL `NULL` semantics (`false` if `row_id` is
    /// `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.num_rows()`.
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
    pub(super) fn eq_valid_buf(&self, row_id: usize, needle: &[u8], buf: &mut Vec<u8>) -> bool {
        if self.row_byte_len(row_id) != needle.len() {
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
                    ResidualData::Nibble16 {
                        alpha,
                        offsets,
                        payload,
                        exceptions,
                    } => {
                        let (ps, pe) = (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                        if ps == pe {
                            exceptions
                                .as_deref()
                                .and_then(|e| e.get(row_id))
                                .is_some_and(|raw| raw == rem)
                        } else {
                            let comp = &payload[ps..pe];
                            rem.iter()
                                .enumerate()
                                .all(|(i, &b)| alpha.byte_at(comp, i) == b)
                        }
                    }
                    ResidualData::Radix64 {
                        alpha,
                        offsets,
                        payload,
                        exceptions,
                    } => {
                        let (ps, pe) = (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                        if ps == pe {
                            exceptions
                                .as_deref()
                                .and_then(|e| e.get(row_id))
                                .is_some_and(|raw| raw == rem)
                        } else {
                            let comp = &payload[ps..pe];
                            rem.iter()
                                .enumerate()
                                .all(|(i, &b)| alpha.byte_at(comp, i) == b)
                        }
                    }
                    ResidualData::SkeletonNibble16 { .. } => {
                        self.with_decoded_valid_row_buf(row_id, buf, |decoded| decoded == needle)
                    }
                }
            }
        }
    }

    /// Exact row-to-row equality (`WholeDict` ID compare or compressed-domain streaming compare)
    /// with SQL `NULL` semantics: returns `false` if either `id_a` or `id_b` is `NULL` (even when
    /// `id_a == id_b`).
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `id_a` or `id_b` is `>= self.num_rows()`.
    #[inline]
    pub fn row_eq(&self, id_a: usize, id_b: usize) -> Result<bool, RowError> {
        // `&`, not `&&`: both ids are bounds-checked even when the first row is `NULL`.
        let both_valid = self.is_valid(id_a)? & self.is_valid(id_b)?;
        Ok(both_valid && (id_a == id_b || self.row_eq_valid(id_a, id_b)))
    }

    /// Inner row-to-row equality assuming `id_a` and `id_b` are distinct, in bounds, and non-null.
    fn row_eq_valid(&self, id_a: usize, id_b: usize) -> bool {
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
                            return sym_streams_eq(dict, payload, sa, ea, sb, eb);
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
                self.with_decoded_valid_row(id_a, |a| self.with_decoded_valid_row(id_b, |b| a == b))
            }
        }
    }

    /// 64-bit FNV-1a hash of `row_id` (`O(1)` lazily cached anchor hash in `WholeDict`), returning
    /// `None` if `row_id` is `NULL`.
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.num_rows()`.
    #[inline]
    pub fn hash_row(&self, row_id: usize) -> Result<Option<u64>, RowError> {
        if !self.is_valid(row_id)? {
            return Ok(None);
        }
        if let BlockData::WholeDict { anchors, ids, .. } = &self.data {
            return Ok(Some(anchors.hashes()[ids.get(row_id) as usize]));
        }
        Ok(Some(self.with_decoded_valid_row(row_id, fnv1a_64)))
    }

    /// Vectorized batch 64-bit FNV-1a hashing across all rows into `out` (`out.len() == num_rows`).
    ///
    /// - For `WholeDict`, reuses lazily cached per-anchor FNV-1a hashes and broadcasts across
    ///   64-row mini-blocks without rehashing duplicate values.
    /// - For `NULL` rows, writes `0u64` (inspect [`Self::validity_bitmap`] to identify `NULL`s).
    pub fn hash_all(&self, out: &mut Vec<u64>) {
        if let BlockData::WholeDict { anchors, ids, .. } = &self.data {
            let hashes = anchors.hashes();
            broadcast_whole_dict_hashes(hashes, ids, self.num_rows, self.validity.as_deref(), out);
            return;
        }
        self.hash_all_with(fnv1a_64, out);
    }

    /// Vectorized batch hashing across all rows using a caller-supplied hash function `hasher`
    /// (e.g. `ahash`, `xxh3`, `wyhash`, `SipHash`, or DuckDB/DataFusion join hashers).
    ///
    /// - For `WholeDict`, invokes `hasher` **once per distinct dictionary entry** and broadcasts
    ///   the resulting hashes across all `num_rows` rows.
    /// - For `Direct + Raw`, hashes each row slice in place with zero copy.
    /// - For other framed modes, decodes in L1/L2-friendly row- and byte-bounded streaming batches
    ///   and hashes directly.
    /// - For `NULL` rows, writes `0u64` without invoking `hasher`.
    pub fn hash_all_with<F>(&self, mut hasher: F, out: &mut Vec<u64>)
    where
        F: FnMut(&[u8]) -> u64,
    {
        out.clear();
        if self.num_rows == 0 {
            return;
        }
        out.reserve(self.num_rows);
        let validity = self.validity.as_deref();

        match &self.data {
            BlockData::WholeDict { anchors, ids, .. } => {
                let mut anchor_hashes = Vec::with_capacity(anchors.count());
                for a in 0..anchors.count() {
                    anchor_hashes.push(hasher(anchors.slice(a)));
                }
                broadcast_whole_dict_hashes(&anchor_hashes, ids, self.num_rows, validity, out);
            }
            BlockData::Framed {
                prefix: None,
                row_out_offsets,
                residuals: ResidualData::Raw { offsets, payload },
            } => {
                let offs_ref = offsets.as_deref();
                for r in 0..self.num_rows {
                    if !is_valid_bit(validity, r) {
                        out.push(0);
                    } else {
                        let (ps, pe) = raw_row_span(offs_ref, row_out_offsets, r);
                        out.push(hasher(&payload[ps..pe]));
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
                if let Some(val) = validity {
                    for r in 0..self.num_rows {
                        out.push(if is_valid_bit(Some(val), r) {
                            empty_hash
                        } else {
                            0
                        });
                    }
                } else {
                    out.resize(self.num_rows, empty_hash);
                }
            }
            BlockData::Framed {
                row_out_offsets, ..
            } => {
                let mut buf = Vec::new();
                let mut offs = Vec::new();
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
                        let r = start + i;
                        if !is_valid_bit(validity, r) {
                            out.push(0);
                        } else {
                            let s = offs[i] as usize;
                            let e = offs[i + 1] as usize;
                            out.push(hasher(&buf[s..e]));
                        }
                    }
                    start = end;
                }
            }
        }
    }

    /// Exact prefix check `row.starts_with(prefix)` with SQL `NULL` semantics (`false` if `row_id`
    /// is `NULL`), anchor short-circuit, and early exit.
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.num_rows()`.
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
        buf: &mut Vec<u8>,
    ) -> bool {
        if prefix_needle.is_empty() {
            return true;
        }
        if self.row_byte_len(row_id) < prefix_needle.len() {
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
                    ResidualData::Nibble16 {
                        alpha,
                        offsets,
                        payload,
                        exceptions,
                    } => {
                        let (ps, pe) = (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                        if ps == pe {
                            exceptions
                                .as_deref()
                                .and_then(|e| e.get(row_id))
                                .is_some_and(|raw| raw.starts_with(rem))
                        } else {
                            let comp = &payload[ps..pe];
                            rem.iter()
                                .enumerate()
                                .all(|(i, &b)| alpha.byte_at(comp, i) == b)
                        }
                    }
                    ResidualData::Radix64 {
                        alpha,
                        offsets,
                        payload,
                        exceptions,
                    } => {
                        let (ps, pe) = (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                        if ps == pe {
                            exceptions
                                .as_deref()
                                .and_then(|e| e.get(row_id))
                                .is_some_and(|raw| raw.starts_with(rem))
                        } else {
                            let comp = &payload[ps..pe];
                            rem.iter()
                                .enumerate()
                                .all(|(i, &b)| alpha.byte_at(comp, i) == b)
                        }
                    }
                    ResidualData::SkeletonNibble16 { .. } => {
                        self.with_decoded_valid_row_buf(row_id, buf, |decoded| {
                            decoded.starts_with(prefix_needle)
                        })
                    }
                }
            }
        }
    }

    /// Exact suffix check `row.ends_with(suffix)` with SQL `NULL` semantics (`false` if `row_id`
    /// is `NULL`) and `O(|suffix|)` backward token early exit on `Sym` blocks.
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.num_rows()`.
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
        buf: &mut Vec<u8>,
    ) -> bool {
        if suffix_needle.is_empty() {
            return true;
        }
        let total_len = self.row_byte_len(row_id);
        if total_len < suffix_needle.len() {
            return false;
        }
        match &self.data {
            BlockData::WholeDict { anchors, ids, .. } => anchors
                .slice(ids.get(row_id) as usize)
                .ends_with(suffix_needle),
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                let pslice = prefix.as_ref().map_or(&[][..], |p| p.prefix_slice(row_id));
                let rlen = total_len - pslice.len();
                if suffix_needle.len() <= rlen {
                    self.residual_matches_suffix(
                        residuals,
                        row_out_offsets,
                        row_id,
                        rlen,
                        suffix_needle,
                        false,
                        suffix_needle,
                        buf,
                    )
                } else {
                    let need_pref = suffix_needle.len() - rlen;
                    if !pslice.ends_with(&suffix_needle[..need_pref]) {
                        return false;
                    }
                    let rem_suf = &suffix_needle[need_pref..];
                    if rem_suf.is_empty() {
                        return true;
                    }
                    self.residual_matches_suffix(
                        residuals,
                        row_out_offsets,
                        row_id,
                        rlen,
                        rem_suf,
                        true,
                        suffix_needle,
                        buf,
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
        rlen: usize,
        target: &[u8],
        exact: bool,
        full_suffix: &[u8],
        buf: &mut Vec<u8>,
    ) -> bool {
        let start = if exact { 0 } else { rlen - target.len() };
        match residuals {
            ResidualData::Empty => false,
            ResidualData::Raw { offsets, payload } => {
                let (ps, pe) = raw_row_span(offsets.as_deref(), row_out_offsets, row_id);
                if exact {
                    &payload[ps..pe] == target
                } else {
                    payload[ps..pe].ends_with(target)
                }
            }
            ResidualData::Sym {
                dict,
                offsets,
                payload,
            } => {
                let (ts, te) = (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                if exact {
                    sym_early_exit_eq(dict, payload, ts, te, target)
                } else {
                    sym_early_exit_ends_with(dict, payload, ts, te, target)
                }
            }
            ResidualData::Nibble16 {
                alpha,
                offsets,
                payload,
                exceptions,
            } => {
                let (ps, pe) = (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                if ps == pe {
                    exceptions
                        .as_deref()
                        .and_then(|e| e.get(row_id))
                        .is_some_and(|raw| {
                            if exact {
                                raw == target
                            } else {
                                raw.ends_with(target)
                            }
                        })
                } else {
                    let comp = &payload[ps..pe];
                    target
                        .iter()
                        .enumerate()
                        .all(|(i, &b)| alpha.byte_at(comp, start + i) == b)
                }
            }
            ResidualData::Radix64 {
                alpha,
                offsets,
                payload,
                exceptions,
            } => {
                let (ps, pe) = (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                if ps == pe {
                    exceptions
                        .as_deref()
                        .and_then(|e| e.get(row_id))
                        .is_some_and(|raw| {
                            if exact {
                                raw == target
                            } else {
                                raw.ends_with(target)
                            }
                        })
                } else {
                    let comp = &payload[ps..pe];
                    target
                        .iter()
                        .enumerate()
                        .all(|(i, &b)| alpha.byte_at(comp, start + i) == b)
                }
            }
            ResidualData::SkeletonNibble16 { .. } => {
                self.with_decoded_valid_row_buf(row_id, buf, |decoded| {
                    decoded.ends_with(full_suffix)
                })
            }
        }
    }

    /// Lexicographic comparison `row.cmp(bound)` returning `None` if `row_id` is `NULL`, with
    /// anchor short-circuit and token early exit.
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.num_rows()`.
    #[inline]
    pub fn cmp_bound(&self, row_id: usize, bound: &[u8]) -> Result<Option<Ordering>, RowError> {
        Ok(self
            .is_valid(row_id)?
            .then(|| self.cmp_bound_valid(row_id, bound)))
    }

    #[inline]
    pub(super) fn cmp_bound_valid(&self, row_id: usize, bound: &[u8]) -> Ordering {
        let mut scratch = Vec::new();
        self.cmp_bound_valid_buf(row_id, bound, &mut scratch)
    }

    #[inline]
    pub(super) fn cmp_bound_valid_buf(
        &self,
        row_id: usize,
        bound: &[u8],
        buf: &mut Vec<u8>,
    ) -> Ordering {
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
                let total_len = row_len(row_out_offsets, row_id);
                if bound.len() <= pslice.len() {
                    return total_len.cmp(&bound.len());
                }
                let rlen = total_len - pslice.len();
                if rlen == 0 {
                    return Ordering::Less;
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
                    ResidualData::Nibble16 {
                        alpha,
                        offsets,
                        payload,
                        exceptions,
                    } => {
                        let (ps, pe) = (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                        if ps == pe {
                            if let Some(raw) = exceptions.as_deref().and_then(|e| e.get(row_id)) {
                                return raw.cmp(rem_bound);
                            }
                            return self.with_decoded_valid_row_buf(row_id, buf, |d| d.cmp(bound));
                        }
                        let comp = &payload[ps..pe];
                        let n = rlen.min(rem_bound.len());
                        for (i, &b) in rem_bound[..n].iter().enumerate() {
                            let c = alpha.byte_at(comp, i).cmp(&b);
                            if c != Ordering::Equal {
                                return c;
                            }
                        }
                        rlen.cmp(&rem_bound.len())
                    }
                    ResidualData::Radix64 {
                        alpha,
                        offsets,
                        payload,
                        exceptions,
                    } => {
                        let (ps, pe) = (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                        if ps == pe {
                            if let Some(raw) = exceptions.as_deref().and_then(|e| e.get(row_id)) {
                                return raw.cmp(rem_bound);
                            }
                            return self.with_decoded_valid_row_buf(row_id, buf, |d| d.cmp(bound));
                        }
                        let comp = &payload[ps..pe];
                        let n = rlen.min(rem_bound.len());
                        for (i, &b) in rem_bound[..n].iter().enumerate() {
                            let c = alpha.byte_at(comp, i).cmp(&b);
                            if c != Ordering::Equal {
                                return c;
                            }
                        }
                        rlen.cmp(&rem_bound.len())
                    }
                    ResidualData::SkeletonNibble16 { .. } => {
                        self.with_decoded_valid_row_buf(row_id, buf, |decoded| decoded.cmp(bound))
                    }
                }
            }
        }
    }

    /// Exact lexicographic less-than check `row < bound` (`false` if `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.num_rows()`.
    #[inline]
    pub fn lt(&self, row_id: usize, bound: &[u8]) -> Result<bool, RowError> {
        Ok(self.cmp_bound(row_id, bound)? == Some(Ordering::Less))
    }

    /// Exact lexicographic less-than-or-equal check `row <= bound` (`false` if `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.num_rows()`.
    #[inline]
    pub fn le(&self, row_id: usize, bound: &[u8]) -> Result<bool, RowError> {
        Ok(matches!(
            self.cmp_bound(row_id, bound)?,
            Some(Ordering::Less | Ordering::Equal)
        ))
    }

    /// Exact lexicographic greater-than check `row > bound` (`false` if `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.num_rows()`.
    #[inline]
    pub fn gt(&self, row_id: usize, bound: &[u8]) -> Result<bool, RowError> {
        Ok(self.cmp_bound(row_id, bound)? == Some(Ordering::Greater))
    }

    /// Exact lexicographic greater-than-or-equal check `row >= bound` (`false` if `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.num_rows()`.
    #[inline]
    pub fn ge(&self, row_id: usize, bound: &[u8]) -> Result<bool, RowError> {
        Ok(matches!(
            self.cmp_bound(row_id, bound)?,
            Some(Ordering::Greater | Ordering::Equal)
        ))
    }

    /// Exact lexicographic comparison between two rows in this block (`None` if either is `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `id_a` or `id_b` is `>= self.num_rows()`.
    #[inline]
    pub fn cmp_rows(&self, id_a: usize, id_b: usize) -> Result<Option<Ordering>, RowError> {
        // `&`, not `&&`: both ids are bounds-checked even when the first row is `NULL`.
        if !(self.is_valid(id_a)? & self.is_valid(id_b)?) {
            return Ok(None);
        }
        if id_a == id_b {
            return Ok(Some(Ordering::Equal));
        }
        if let BlockData::WholeDict { anchors, ids, .. } = &self.data {
            let (ia, ib) = (ids.get(id_a) as usize, ids.get(id_b) as usize);
            return Ok(Some(if ia == ib {
                Ordering::Equal
            } else {
                anchors.slice(ia).cmp(anchors.slice(ib))
            }));
        }
        Ok(Some(self.with_decoded_valid_row(id_a, |a| {
            self.with_decoded_valid_row(id_b, |b| a.cmp(b))
        })))
    }

    /// Exact single-row substring check `row.contains(needle)` (`false` if `row_id` is `NULL`).
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.num_rows()`.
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
        if let BlockData::WholeDict { anchors, ids, .. } = &self.data {
            return Ok(slice_contains(
                anchors.slice(ids.get(row_id) as usize),
                needle,
            ));
        }
        Ok(self.with_decoded_valid_row(row_id, |decoded| slice_contains(decoded, needle)))
    }
}

/// Broadcast per-anchor 64-bit hashes across all 64-row mini-blocks (`0` for `NULL` rows).
fn broadcast_whole_dict_hashes(
    anchor_hashes: &[u64],
    ids: &crate::codecs::mini_block::MiniBlockIds,
    num_rows: usize,
    validity: Option<&[u8]>,
    out: &mut Vec<u64>,
) {
    out.clear();
    out.reserve(num_rows);
    let mut grp_ids = [0u32; 64];
    for g in 0..ids.group_count() {
        let count = (num_rows - g * 64).min(64);
        let vw = validity_word(validity, g, num_rows);
        let all_valid = count == 64 && vw == u64::MAX || (count < 64 && vw == (1u64 << count) - 1);
        match ids.group_kind(g) {
            GroupKind::Constant(c) => {
                let h = anchor_hashes[c as usize];
                if all_valid {
                    out.resize(out.len() + count, h);
                } else {
                    for lane in 0..count {
                        out.push(if ((vw >> lane) & 1) != 0 { h } else { 0 });
                    }
                }
            }
            GroupKind::Packed => {
                ids.unpack_group(g, count, &mut grp_ids);
                if all_valid {
                    for &id in grp_ids.iter().take(count) {
                        out.push(anchor_hashes[id as usize]);
                    }
                } else {
                    for (lane, &id) in grp_ids.iter().take(count).enumerate() {
                        out.push(if ((vw >> lane) & 1) != 0 {
                            anchor_hashes[id as usize]
                        } else {
                            0
                        });
                    }
                }
            }
        }
    }
}
