//! First-class compressed-domain operations: `byte_len`, `eq`, `row_eq`, `hash_row`,
//! `starts_with`, `cmp_bound`, `lt`, `gt`, `cmp_rows`, `contains`, and vectorized bitmap filters
//! (`filter_eq`, `filter_starts_with`, `filter_lt`, `filter_contains`).

use std::cmp::Ordering;
use std::ops::ControlFlow;

use fearless_simd::{Level, dispatch, prelude::*, u8x16};

use super::{AnchorTable, BlockData, FrseBlock, PrefixIndex, ResidualData};
use crate::bytes::{find_substring_pos, fnv1a_64, lcp_len, slice_contains};
use crate::mini_block::{GroupKind, MiniBlockIds};
use crate::radix::{
    NibbleNeedleSimd, NibbleSimdRegs, Radix64SimdRegs, RadixExceptions, decode_radix64_simd,
    nibble16_compressed_contains_simd,
};
use crate::sym::{NfaFilter, SymDict, SymWidth, Verdict, read_u12_token, unpack_u12_pair};

/// Stack buffer size for zero-allocation scalar row fallback (`256B` row + `64B` SIMD tail pad).
const STACK_ROW_CAP: usize = 320;
const STACK_ROW_MAX: usize = STACK_ROW_CAP - 64;

#[inline(always)]
fn init_bitmap(bitmap: &mut Vec<u64>, num_rows: usize) -> bool {
    bitmap.clear();
    bitmap.resize(num_rows.div_ceil(64), 0);
    num_rows > 0
}

#[inline(always)]
fn set_bit(bitmap: &mut [u64], row_id: usize) {
    bitmap[row_id >> 6] |= 1u64 << (row_id & 63);
}

#[inline(always)]
fn clear_bit(bitmap: &mut [u64], row_id: usize) {
    bitmap[row_id >> 6] &= !(1u64 << (row_id & 63));
}

#[inline(always)]
fn set_all_bits(bitmap: &mut [u64], num_rows: usize) {
    let full_words = num_rows / 64;
    for w in bitmap.iter_mut().take(full_words) {
        *w = u64::MAX;
    }
    let rem = num_rows & 63;
    if rem > 0 {
        bitmap[full_words] = (1u64 << rem) - 1;
    }
}

/// Evaluate `pred` over PFOR sparse radix exception rows (`O(|exceptions|)`, zero cost when `None`).
#[inline]
fn patch_filter_exceptions(
    exceptions: Option<&RadixExceptions>,
    out_bitmap: &mut [u64],
    mut pred: impl FnMut(&[u8]) -> bool,
) {
    if let Some(ex) = exceptions {
        for (r, raw) in ex.iter() {
            if pred(raw) {
                set_bit(out_bitmap, r);
            }
        }
    }
}

impl FrseBlock {
    // ============================================================================================
    // SCALAR COMPRESSED-DOMAIN OPERATIONS
    // ============================================================================================

    /// Exact uncompressed byte length of `row_id` in strict `O(1)` time.
    #[inline(always)]
    #[must_use]
    pub fn byte_len(&self, row_id: usize) -> usize {
        match &self.data {
            BlockData::WholeDict { anchors, ids, .. } => anchors.len_of(ids.get(row_id) as usize),
            BlockData::Framed { row_lens, .. } => row_lens[row_id] as usize,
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
                prefix, residuals, ..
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
                        &payload[offsets[row_id] as usize..offsets[row_id + 1] as usize] == rem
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
                row_lens,
                residuals,
                ..
            } => {
                if row_lens[id_a] != row_lens[id_b] {
                    return false;
                }
                let pa = prefix.as_ref().map_or(&[][..], |p| p.prefix_slice(id_a));
                let pb = prefix.as_ref().map_or(&[][..], |p| p.prefix_slice(id_b));
                if pa.len() == pb.len() && pa == pb {
                    let rlen = row_lens[id_a] as usize - pa.len();
                    if rlen == 0 {
                        return true;
                    }
                    match residuals {
                        ResidualData::Empty => return true,
                        ResidualData::Raw { offsets, payload } => {
                            return payload[offsets[id_a] as usize..offsets[id_a + 1] as usize]
                                == payload[offsets[id_b] as usize..offsets[id_b + 1] as usize];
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
                        ResidualData::Nibble16 {
                            offsets,
                            payload,
                            exceptions,
                            ..
                        }
                        | ResidualData::SkeletonNibble16 {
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

    /// 64-bit FNV-1a hash of `row_id` (`O(1)` precomputed anchor hash in `WholeDict`).
    #[inline]
    #[must_use]
    pub fn hash_row(&self, row_id: usize) -> u64 {
        if let BlockData::WholeDict { anchors, ids, .. } = &self.data {
            return anchors.hashes[ids.get(row_id) as usize];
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
                prefix, residuals, ..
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
                    ResidualData::Raw { offsets, payload } => payload
                        [offsets[row_id] as usize..offsets[row_id + 1] as usize]
                        .starts_with(rem),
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
                row_lens,
                residuals,
                ..
            } => {
                let pslice = prefix.as_ref().map_or(&[][..], |p| p.prefix_slice(row_id));
                let common = pslice.len().min(bound.len());
                let ord = pslice[..common].cmp(&bound[..common]);
                if ord != Ordering::Equal {
                    return ord;
                }
                if bound.len() <= pslice.len() {
                    return (row_lens[row_id] as usize).cmp(&bound.len());
                }
                let rem_bound = &bound[pslice.len()..];
                match residuals {
                    ResidualData::Empty => Ordering::Less,
                    ResidualData::Raw { offsets, payload } => payload
                        [offsets[row_id] as usize..offsets[row_id + 1] as usize]
                        .cmp(rem_bound),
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

    // ============================================================================================
    // VECTORIZED COMPRESSED-DOMAIN BITMAP FILTERS
    // ============================================================================================

    /// Vectorized compressed-domain equality filter (`row == needle`) writing 64-bit mask words.
    pub fn filter_eq(&self, needle: &[u8], out_bitmap: &mut Vec<u64>) {
        if !init_bitmap(out_bitmap, self.num_rows) {
            return;
        }
        if let BlockData::WholeDict { anchors, ids, .. } = &self.data {
            filter_eq_whole_dict(anchors, ids, self.num_rows, needle, out_bitmap);
            return;
        }
        let BlockData::Framed {
            prefix,
            row_lens,
            residuals,
            ..
        } = &self.data
        else {
            unreachable!()
        };
        if prefix.is_none() {
            match residuals {
                ResidualData::SkeletonNibble16 {
                    alpha,
                    skeleton,
                    offsets,
                    payload,
                    exceptions,
                } => {
                    if skeleton.matches_row(needle, alpha) {
                        let mut packed =
                            Vec::with_capacity(usize::from(skeleton.var_len).div_ceil(2));
                        skeleton.encode(needle, alpha, &mut packed);
                        for r in 0..self.num_rows {
                            let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                            if ps < pe && &payload[ps..pe] == packed.as_slice() {
                                set_bit(out_bitmap, r);
                            }
                        }
                    }
                    patch_filter_exceptions(exceptions.as_deref(), out_bitmap, |raw| raw == needle);
                    return;
                }
                ResidualData::Nibble16 {
                    alpha,
                    offsets,
                    payload,
                    exceptions,
                } => {
                    if alpha.covers(needle) {
                        let nlen = needle.len() as u32;
                        if nlen == 0 {
                            for (r, &rl) in row_lens.iter().enumerate().take(self.num_rows) {
                                if rl == 0 {
                                    set_bit(out_bitmap, r);
                                }
                            }
                        } else {
                            let mut packed = Vec::with_capacity(needle.len().div_ceil(2));
                            alpha.encode(needle, &mut packed);
                            for r in 0..self.num_rows {
                                let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                                if row_lens[r] == nlen
                                    && ps < pe
                                    && &payload[ps..pe] == packed.as_slice()
                                {
                                    set_bit(out_bitmap, r);
                                }
                            }
                        }
                    }
                    patch_filter_exceptions(exceptions.as_deref(), out_bitmap, |raw| raw == needle);
                    return;
                }
                ResidualData::Radix64 {
                    alpha,
                    offsets,
                    payload,
                    exceptions,
                } => {
                    if alpha.covers(needle) {
                        let nlen = needle.len() as u32;
                        if nlen == 0 {
                            for (r, &rl) in row_lens.iter().enumerate().take(self.num_rows) {
                                if rl == 0 {
                                    set_bit(out_bitmap, r);
                                }
                            }
                        } else {
                            let mut packed = Vec::with_capacity((needle.len() * 6).div_ceil(8));
                            alpha.encode(needle, &mut packed);
                            for r in 0..self.num_rows {
                                let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                                if row_lens[r] == nlen
                                    && ps < pe
                                    && &payload[ps..pe] == packed.as_slice()
                                {
                                    set_bit(out_bitmap, r);
                                }
                            }
                        }
                    }
                    patch_filter_exceptions(exceptions.as_deref(), out_bitmap, |raw| raw == needle);
                    return;
                }
                _ => {}
            }
        }
        let nlen = needle.len() as u32;
        for (r, &rl) in row_lens.iter().enumerate().take(self.num_rows) {
            if rl == nlen && self.eq(r, needle) {
                set_bit(out_bitmap, r);
            }
        }
    }

    /// Vectorized compressed-domain prefix filter (`row.starts_with(prefix)`).
    pub fn filter_starts_with(&self, prefix_needle: &[u8], out_bitmap: &mut Vec<u64>) {
        if !init_bitmap(out_bitmap, self.num_rows) {
            return;
        }
        if prefix_needle.is_empty() {
            set_all_bits(out_bitmap, self.num_rows);
            return;
        }
        if let BlockData::WholeDict { anchors, ids, .. } = &self.data {
            broadcast_whole_dict_hits(anchors, ids, self.num_rows, out_bitmap, |s| {
                s.starts_with(prefix_needle)
            });
            return;
        }
        let BlockData::Framed {
            prefix,
            row_lens,
            residuals,
            ..
        } = &self.data
        else {
            unreachable!()
        };
        if let Some(p) = prefix {
            match &p.index {
                PrefixIndex::Stride8 { prefix_lens } => {
                    for g in 0..p.anchors.count() {
                        let anc_lcp = lcp_len(p.anchors.slice(g), prefix_needle);
                        let base = g * 8;
                        let end = (base + 8).min(self.num_rows);
                        for (offset, &pl) in prefix_lens[base..end].iter().enumerate() {
                            let r = base + offset;
                            let plen = usize::from(pl);
                            if anc_lcp >= prefix_needle.len() && plen >= prefix_needle.len() {
                                set_bit(out_bitmap, r);
                            } else if anc_lcp < plen && anc_lcp < prefix_needle.len() {
                                continue;
                            } else if self.starts_with(r, prefix_needle) {
                                set_bit(out_bitmap, r);
                            }
                        }
                    }
                }
                PrefixIndex::Dict { row_anchors } => {
                    // Precompute prefix verdict once per unique dictionary anchor (<= 256).
                    let mut anc_verdict = [Verdict::Reject; 256];
                    for (i, slot) in anc_verdict.iter_mut().take(p.anchors.count()).enumerate() {
                        let anc = p.anchors.slice(i);
                        *slot = if anc.len() >= prefix_needle.len() {
                            if anc.starts_with(prefix_needle) {
                                Verdict::Accept
                            } else {
                                Verdict::Reject
                            }
                        } else if prefix_needle.starts_with(anc) {
                            Verdict::Undecided
                        } else {
                            Verdict::Reject
                        };
                    }
                    let plen_u32 = prefix_needle.len() as u32;
                    for (r, &aid) in row_anchors.iter().enumerate() {
                        match anc_verdict[usize::from(aid)] {
                            Verdict::Reject => {}
                            Verdict::Accept => set_bit(out_bitmap, r),
                            Verdict::Undecided => {
                                if row_lens[r] >= plen_u32 && self.starts_with(r, prefix_needle) {
                                    set_bit(out_bitmap, r);
                                }
                            }
                        }
                    }
                }
            }
            return;
        }
        match residuals {
            ResidualData::Empty => {}
            ResidualData::Raw { offsets, payload } => {
                for r in 0..self.num_rows {
                    if payload[offsets[r] as usize..offsets[r + 1] as usize]
                        .starts_with(prefix_needle)
                    {
                        set_bit(out_bitmap, r);
                    }
                }
            }
            ResidualData::Sym {
                dict,
                offsets,
                payload,
            } => {
                let verdicts = dict.build_prefix_verdicts(prefix_needle);
                let plen = prefix_needle.len() as u32;
                scan_sym_verdicts(
                    dict,
                    &verdicts,
                    offsets,
                    payload,
                    self.num_rows,
                    out_bitmap,
                    |r| (row_lens[r] < plen).then_some(false),
                    |ts, te| sym_early_exit_starts_with(dict, payload, ts, te, prefix_needle),
                );
            }
            ResidualData::Nibble16 {
                alpha,
                offsets,
                payload,
                exceptions,
            } => {
                if alpha.covers(prefix_needle) {
                    let plen = prefix_needle.len();
                    let nib0 = alpha.inv[usize::from(prefix_needle[0])];
                    let mut nib_pref = Vec::with_capacity(plen.div_ceil(2));
                    alpha.encode(prefix_needle, &mut nib_pref);
                    let full = plen / 2;
                    for r in 0..self.num_rows {
                        let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                        if (row_lens[r] as usize) < plen || ps == pe {
                            continue;
                        }
                        let comp = &payload[ps..pe];
                        if (comp[0] & 0x0F) == nib0
                            && comp[..full] == nib_pref[..full]
                            && (plen & 1 == 0 || (comp[full] & 0x0F) == (nib_pref[full] & 0x0F))
                        {
                            set_bit(out_bitmap, r);
                        }
                    }
                }
                patch_filter_exceptions(exceptions.as_deref(), out_bitmap, |raw| {
                    raw.starts_with(prefix_needle)
                });
            }
            ResidualData::Radix64 {
                alpha,
                offsets,
                payload,
                exceptions,
            } => {
                if alpha.covers(prefix_needle) {
                    let plen = prefix_needle.len();
                    let d0 = alpha.inv[usize::from(prefix_needle[0])];
                    let full_bytes = (plen / 4) * 3;
                    let mut r64_pref = Vec::with_capacity((plen * 6).div_ceil(8));
                    alpha.encode(prefix_needle, &mut r64_pref);
                    for r in 0..self.num_rows {
                        let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                        if (row_lens[r] as usize) < plen || ps == pe {
                            continue;
                        }
                        let comp = &payload[ps..pe];
                        if (comp[0] & 0x3F) != d0 || comp[..full_bytes] != r64_pref[..full_bytes] {
                            continue;
                        }
                        if plen.is_multiple_of(4) || self.starts_with(r, prefix_needle) {
                            set_bit(out_bitmap, r);
                        }
                    }
                }
                patch_filter_exceptions(exceptions.as_deref(), out_bitmap, |raw| {
                    raw.starts_with(prefix_needle)
                });
            }
            ResidualData::SkeletonNibble16 {
                alpha,
                skeleton,
                offsets,
                payload,
                exceptions,
            } => {
                let plen = prefix_needle.len();
                let normal_ok = plen <= usize::from(skeleton.total_len)
                    && (0..plen).all(|pos| {
                        if ((skeleton.const_mask >> pos) & 1) != 0 {
                            skeleton.template_bytes[pos] == prefix_needle[pos]
                        } else {
                            alpha.inv[usize::from(prefix_needle[pos])] != 255
                        }
                    });
                if normal_ok {
                    let nib0 = alpha.inv[usize::from(prefix_needle[0])];
                    let first_is_var = (skeleton.const_mask & 1) == 0;
                    let mut row_buf = [0u8; 64];
                    dispatch!(Level::new(), simd => {
                        let regs = NibbleSimdRegs::load(simd, alpha);
                        for r in 0..self.num_rows {
                            let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                            if ps == pe {
                                continue;
                            }
                            let comp = &payload[ps..pe];
                            if first_is_var && (comp[0] & 0x0F) != nib0 {
                                continue;
                            }
                            skeleton.decode_simd(simd, comp, regs, alpha, &mut row_buf);
                            if row_buf[..plen] == *prefix_needle {
                                set_bit(out_bitmap, r);
                            }
                        }
                    });
                }
                patch_filter_exceptions(exceptions.as_deref(), out_bitmap, |raw| {
                    raw.starts_with(prefix_needle)
                });
            }
        }
    }

    /// Vectorized compressed-domain range filter (`row < bound`).
    pub fn filter_lt(&self, bound: &[u8], out_bitmap: &mut Vec<u64>) {
        if !init_bitmap(out_bitmap, self.num_rows) || bound.is_empty() {
            return;
        }
        if let BlockData::WholeDict { anchors, ids, .. } = &self.data {
            broadcast_whole_dict_hits(anchors, ids, self.num_rows, out_bitmap, |s| s < bound);
            return;
        }
        let BlockData::Framed {
            prefix,
            row_lens,
            residuals,
            ..
        } = &self.data
        else {
            unreachable!()
        };
        if let Some(p) = prefix
            && let PrefixIndex::Dict { row_anchors } = &p.index
        {
            let mut anc_verdict = [Verdict::Undecided; 256];
            for (i, slot) in anc_verdict.iter_mut().take(p.anchors.count()).enumerate() {
                let anc = p.anchors.slice(i);
                let common = anc.len().min(bound.len());
                *slot = match anc[..common].cmp(&bound[..common]) {
                    Ordering::Less => Verdict::Accept,
                    Ordering::Greater => Verdict::Reject,
                    Ordering::Equal if anc.len() >= bound.len() => Verdict::Reject,
                    Ordering::Equal => Verdict::Undecided,
                };
            }
            for (r, &aid) in row_anchors.iter().enumerate() {
                match anc_verdict[usize::from(aid)] {
                    Verdict::Reject => {}
                    Verdict::Accept => set_bit(out_bitmap, r),
                    Verdict::Undecided => {
                        if self.lt(r, bound) {
                            set_bit(out_bitmap, r);
                        }
                    }
                }
            }
            return;
        }
        if prefix.is_none() {
            match residuals {
                ResidualData::Sym {
                    dict,
                    offsets,
                    payload,
                } => {
                    let verdicts = dict.build_lt_verdicts(bound);
                    scan_sym_verdicts(
                        dict,
                        &verdicts,
                        offsets,
                        payload,
                        self.num_rows,
                        out_bitmap,
                        |r| (row_lens[r] == 0).then_some(true),
                        |ts, te| sym_early_exit_cmp(dict, payload, ts, te, bound) == Ordering::Less,
                    );
                    return;
                }
                ResidualData::Nibble16 {
                    alpha,
                    offsets,
                    payload,
                    exceptions,
                } => {
                    let b0 = bound[0];
                    for r in 0..self.num_rows {
                        if row_lens[r] == 0 {
                            set_bit(out_bitmap, r);
                            continue;
                        }
                        let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                        if ps == pe {
                            continue;
                        }
                        let first = alpha.alpha[usize::from(payload[ps] & 0x0F)];
                        if first < b0 || (first == b0 && self.lt(r, bound)) {
                            set_bit(out_bitmap, r);
                        }
                    }
                    patch_filter_exceptions(exceptions.as_deref(), out_bitmap, |raw| raw < bound);
                    return;
                }
                ResidualData::Radix64 {
                    alpha,
                    offsets,
                    payload,
                    exceptions,
                } => {
                    let b0 = bound[0];
                    for r in 0..self.num_rows {
                        if row_lens[r] == 0 {
                            set_bit(out_bitmap, r);
                            continue;
                        }
                        let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                        if ps == pe {
                            continue;
                        }
                        let first = alpha.alpha[usize::from(payload[ps] & 0x3F)];
                        if first < b0 || (first == b0 && self.lt(r, bound)) {
                            set_bit(out_bitmap, r);
                        }
                    }
                    patch_filter_exceptions(exceptions.as_deref(), out_bitmap, |raw| raw < bound);
                    return;
                }
                ResidualData::SkeletonNibble16 {
                    alpha,
                    skeleton,
                    offsets,
                    payload,
                    exceptions,
                } => {
                    let b0 = bound[0];
                    let first_const = (skeleton.const_mask & 1) != 0;
                    let const_b0 = skeleton.template_bytes[0];
                    if first_const && const_b0 > b0 {
                        patch_filter_exceptions(exceptions.as_deref(), out_bitmap, |raw| {
                            raw < bound
                        });
                        return;
                    }
                    if first_const && const_b0 < b0 {
                        set_all_bits(out_bitmap, self.num_rows);
                        if let Some(ex) = exceptions {
                            for (r, raw) in ex.iter() {
                                if raw >= bound {
                                    clear_bit(out_bitmap, r);
                                }
                            }
                        }
                        return;
                    }
                    let mut row_buf = [0u8; 64];
                    let tlen = usize::from(skeleton.total_len);
                    dispatch!(Level::new(), simd => {
                        let regs = NibbleSimdRegs::load(simd, alpha);
                        for r in 0..self.num_rows {
                            let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                            if ps == pe {
                                continue;
                            }
                            let comp = &payload[ps..pe];
                            let first = if first_const {
                                const_b0
                            } else {
                                alpha.alpha[usize::from(comp[0] & 0x0F)]
                            };
                            if first < b0 {
                                set_bit(out_bitmap, r);
                            } else if first == b0 {
                                skeleton.decode_simd(simd, comp, regs, alpha, &mut row_buf);
                                if &row_buf[..tlen] < bound {
                                    set_bit(out_bitmap, r);
                                }
                            }
                        }
                    });
                    patch_filter_exceptions(exceptions.as_deref(), out_bitmap, |raw| raw < bound);
                    return;
                }
                _ => {}
            }
        }
        for r in 0..self.num_rows {
            if self.lt(r, bound) {
                set_bit(out_bitmap, r);
            }
        }
    }

    /// Vectorized exact compressed-domain `CONTAINS(needle)` filter:
    /// - `WholeDict`: anchor table pre-scan + 64-row mini-block broadcast.
    /// - `Sym`: homomorphic compressed-symbol Shift-And NFA (`NfaFilter`) with 64-row
    ///   super-block monotonic skipping (`U8` and continuous `U12`).
    /// - `Nibble16` / `SkeletonNibble16` / `Radix64`: alphabet rejection + SIMD compressed scan
    ///   plus `O(|exceptions|)` PFOR patch scan.
    /// - 100% exact (zero false positives, zero false negatives, arbitrary needle).
    pub fn filter_contains(&self, needle: &[u8], out_bitmap: &mut Vec<u64>) {
        if !init_bitmap(out_bitmap, self.num_rows) {
            return;
        }
        if needle.is_empty() {
            set_all_bits(out_bitmap, self.num_rows);
            return;
        }
        if let BlockData::WholeDict { anchors, ids, .. } = &self.data {
            broadcast_whole_dict_hits(anchors, ids, self.num_rows, out_bitmap, |s| {
                slice_contains(s, needle)
            });
            return;
        }
        if !self.ablations.enable_compressed_queries {
            let (mut full, mut offs) = (Vec::new(), Vec::new());
            self.decode_all(&mut full, &mut offs);
            for r in 0..self.num_rows {
                if slice_contains(&full[offs[r] as usize..offs[r + 1] as usize], needle) {
                    set_bit(out_bitmap, r);
                }
            }
            return;
        }

        let BlockData::Framed {
            prefix,
            row_lens,
            residuals,
            ..
        } = &self.data
        else {
            unreachable!()
        };
        let nlen = needle.len();

        let Some(p) = prefix else {
            match residuals {
                ResidualData::Empty => {}
                ResidualData::Raw { offsets, payload } => {
                    for r in 0..self.num_rows {
                        if (row_lens[r] as usize) >= nlen
                            && slice_contains(
                                &payload[offsets[r] as usize..offsets[r + 1] as usize],
                                needle,
                            )
                        {
                            set_bit(out_bitmap, r);
                        }
                    }
                }
                ResidualData::Sym {
                    dict,
                    offsets,
                    payload,
                } => {
                    let nfa = dict.build_nfa_filter(needle);
                    filter_contains_direct_sym(
                        dict,
                        &nfa,
                        row_lens,
                        offsets,
                        payload,
                        self.num_rows,
                        needle,
                        out_bitmap,
                    );
                }
                ResidualData::Nibble16 {
                    alpha,
                    offsets,
                    payload,
                    exceptions,
                } => {
                    if alpha.covers(needle) {
                        dispatch!(Level::new(), simd => {
                            let pat = NibbleNeedleSimd::prepare(simd, needle, alpha, true);
                            for r in 0..self.num_rows {
                                let rlen = row_lens[r] as usize;
                                let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                                if rlen < nlen || ps == pe {
                                    continue;
                                }
                                if nibble16_compressed_contains_simd(
                                    simd,
                                    &payload[ps..pe],
                                    rlen,
                                    needle,
                                    alpha,
                                    pat,
                                ) {
                                    set_bit(out_bitmap, r);
                                }
                            }
                        });
                    }
                    patch_filter_exceptions(exceptions.as_deref(), out_bitmap, |raw| {
                        slice_contains(raw, needle)
                    });
                }
                ResidualData::Radix64 {
                    alpha,
                    offsets,
                    payload,
                    exceptions,
                } => {
                    if alpha.covers(needle) {
                        let mut row_buf = vec![0u8; 512];
                        dispatch!(Level::new(), simd => {
                            let regs = Radix64SimdRegs::load(simd, alpha);
                            for r in 0..self.num_rows {
                                let rlen = row_lens[r] as usize;
                                let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                                if rlen < nlen || ps == pe {
                                    continue;
                                }
                                if row_buf.len() < rlen + 64 {
                                    row_buf.resize(rlen + 64, 0);
                                }
                                decode_radix64_simd(
                                    simd,
                                    &payload[ps..],
                                    pe - ps,
                                    rlen,
                                    regs,
                                    alpha,
                                    &mut row_buf,
                                );
                                if slice_contains(&row_buf[..rlen], needle) {
                                    set_bit(out_bitmap, r);
                                }
                            }
                        });
                    }
                    patch_filter_exceptions(exceptions.as_deref(), out_bitmap, |raw| {
                        slice_contains(raw, needle)
                    });
                }
                ResidualData::SkeletonNibble16 {
                    alpha,
                    skeleton,
                    offsets,
                    payload,
                    exceptions,
                } => {
                    let possible = nlen <= usize::from(skeleton.total_len)
                        && needle.iter().all(|&b| {
                            alpha.inv[usize::from(b)] != 255 || skeleton.has_const_byte(b)
                        });
                    if possible {
                        let has_delim = needle.iter().any(|&b| skeleton.has_const_byte(b));
                        let nib_ok = alpha.covers(needle);
                        let mut row_buf = [0u8; 64];
                        let (tlen, vlen) = (
                            usize::from(skeleton.total_len),
                            usize::from(skeleton.var_len),
                        );
                        dispatch!(Level::new(), simd => {
                            let regs = NibbleSimdRegs::load(simd, alpha);
                            let pat = NibbleNeedleSimd::prepare(simd, needle, alpha, nib_ok);
                            for r in 0..self.num_rows {
                                let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                                if ps == pe {
                                    continue;
                                }
                                let comp = &payload[ps..pe];
                                if !has_delim
                                    && nib_ok
                                    && !nibble16_compressed_contains_simd(
                                        simd, comp, vlen, needle, alpha, pat,
                                    )
                                {
                                    continue;
                                }
                                skeleton.decode_simd(simd, comp, regs, alpha, &mut row_buf);
                                if slice_contains(&row_buf[..tlen], needle) {
                                    set_bit(out_bitmap, r);
                                }
                            }
                        });
                    }
                    patch_filter_exceptions(exceptions.as_deref(), out_bitmap, |raw| {
                        slice_contains(raw, needle)
                    });
                }
            }
            return;
        };

        // Unified `PrefixFrame` (`Stride8Prefix` or `PrefixDict`) path: pre-scan anchors once,
        // then run Shift-And NFA on `Sym` residuals seeded with the anchor's tail state.
        let nfa = match residuals {
            ResidualData::Sym { dict, .. } => Some(dict.build_nfa_filter(needle)),
            _ => None,
        };
        let pat = &needle[nlen.saturating_sub(16)..];
        let n_anc = p.anchors.count();
        let mut anc_state = Vec::with_capacity(n_anc);
        let mut anc_match_end = Vec::with_capacity(n_anc);
        let mut anc_pat_end = Vec::with_capacity(n_anc);
        for i in 0..n_anc {
            let s = p.anchors.slice(i);
            anc_state.push(nfa.as_ref().map_or(0, |f| f.eval_tail_state(s)));
            let me = find_substring_pos(s, needle).map_or(usize::MAX, |pos| pos + nlen);
            anc_match_end.push(me);
            let pe = if pat.len() == nlen {
                me
            } else {
                find_substring_pos(s, pat).map_or(usize::MAX, |pos| pos + pat.len())
            };
            anc_pat_end.push(pe);
        }

        let mut row_buf = vec![0u8; 512];
        for r in 0..self.num_rows {
            let rlen = row_lens[r] as usize;
            if rlen < nlen {
                continue;
            }
            let ai = p.anchor_id(r);
            let plen = p.prefix_len(r);
            if anc_match_end[ai] <= plen {
                set_bit(out_bitmap, r);
                continue;
            }
            let prefix_has_pat = anc_pat_end[ai] <= plen;
            if let (
                ResidualData::Sym {
                    dict,
                    offsets,
                    payload,
                },
                Some(f),
            ) = (residuals, &nfa)
                && !prefix_has_pat
            {
                let init_st = if plen == 0 {
                    0
                } else {
                    let a_off = p.anchors.offsets[ai] as usize;
                    let a_full_len = p.anchors.offsets[ai + 1] as usize - a_off;
                    if plen == a_full_len {
                        anc_state[ai]
                    } else {
                        f.eval_tail_state(&p.anchors.data[a_off..a_off + plen])
                    }
                };
                let (ts, te) = (offsets[r] as usize, offsets[r + 1] as usize);
                let matched = match dict.width {
                    SymWidth::U8 => f.scan_u8(&payload[ts..te], init_st),
                    SymWidth::U12 => f.scan_u12(payload, ts, te, init_st),
                };
                if !matched {
                    continue;
                }
                if f.is_exact() {
                    set_bit(out_bitmap, r);
                    continue;
                }
            }
            if row_buf.len() < rlen + 64 {
                row_buf.resize(rlen + 64, 0);
            }
            let len = self.decode_row_into_slice(r, &mut row_buf);
            if slice_contains(&row_buf[..len], needle) {
                set_bit(out_bitmap, r);
            }
        }
    }

    // ============================================================================================
    // INTERNAL QUERY HELPERS
    // ============================================================================================

    /// Decode `row_id` into a stack buffer for rows `<= 256B` (zero heap allocation), falling
    /// back to a `Vec` only for long rows.
    #[inline]
    fn with_decoded_row<R>(&self, row_id: usize, f: impl FnOnce(&[u8]) -> R) -> R {
        let rlen = self.byte_len(row_id);
        if rlen <= STACK_ROW_MAX {
            let mut stack = [0u8; STACK_ROW_CAP];
            let len = self.decode_row_into_slice(row_id, &mut stack);
            f(&stack[..len])
        } else {
            let mut heap = Vec::with_capacity(rlen + 64);
            self.decode_row(row_id, &mut heap);
            f(&heap)
        }
    }
}

/// Shared first-token verdict scanner for `Direct + Sym` prefix and range filters.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn scan_sym_verdicts(
    dict: &SymDict,
    verdicts: &[Verdict],
    offsets: &[u32],
    payload: &[u8],
    num_rows: usize,
    out_bitmap: &mut [u64],
    mut precheck: impl FnMut(usize) -> Option<bool>,
    mut check_undecided: impl FnMut(usize, usize) -> bool,
) {
    for r in 0..num_rows {
        if let Some(decided) = precheck(r) {
            if decided {
                set_bit(out_bitmap, r);
            }
            continue;
        }
        let ts = offsets[r] as usize;
        match verdicts[first_sym_code(dict, payload, ts)] {
            Verdict::Reject => {}
            Verdict::Accept => set_bit(out_bitmap, r),
            Verdict::Undecided => {
                if check_undecided(ts, offsets[r + 1] as usize) {
                    set_bit(out_bitmap, r);
                }
            }
        }
    }
}

fn filter_eq_whole_dict(
    anchors: &AnchorTable,
    ids: &MiniBlockIds,
    num_rows: usize,
    needle: &[u8],
    out_bitmap: &mut [u64],
) {
    let Some(tid) = (0..anchors.count())
        .find(|&i| anchors.slice(i) == needle)
        .map(|i| i as u32)
    else {
        return;
    };
    if ids.bit_width() == 8 {
        let t8 = tid as u8;
        dispatch!(Level::new(), simd => {
            let vt = u8x16::splat(simd, t8);
            for (g, out_w) in out_bitmap.iter_mut().enumerate().take(ids.group_count()) {
                let count = (num_rows - g * 64).min(64);
                match ids.group_kind(g) {
                    GroupKind::Constant(c) if c == tid => {
                        *out_w = if count == 64 { u64::MAX } else { (1u64 << count) - 1 };
                    }
                    GroupKind::Constant(_) => {}
                    GroupKind::Packed if count == 64 => {
                        let d = ids.packed_u8_group(g, 64);
                        let m0 = u64::from(u8x16::from_slice(simd, &d[0..16]).simd_eq(vt).to_bitmask() as u16);
                        let m1 = u64::from(u8x16::from_slice(simd, &d[16..32]).simd_eq(vt).to_bitmask() as u16);
                        let m2 = u64::from(u8x16::from_slice(simd, &d[32..48]).simd_eq(vt).to_bitmask() as u16);
                        let m3 = u64::from(u8x16::from_slice(simd, &d[48..64]).simd_eq(vt).to_bitmask() as u16);
                        *out_w = m0 | (m1 << 16) | (m2 << 32) | (m3 << 48);
                    }
                    GroupKind::Packed => {
                        let mut bits = 0u64;
                        for (lane, &b) in ids.packed_u8_group(g, count).iter().enumerate() {
                            if b == t8 {
                                bits |= 1u64 << lane;
                            }
                        }
                        *out_w = bits;
                    }
                }
            }
        });
        return;
    }
    broadcast_whole_dict_hits(anchors, ids, num_rows, out_bitmap, |s| s == needle);
}

/// Evaluate `pred` once per distinct `WholeDict` anchor and broadcast to all 64-row groups.
fn broadcast_whole_dict_hits(
    anchors: &AnchorTable,
    ids: &MiniBlockIds,
    num_rows: usize,
    out_bitmap: &mut [u64],
    mut pred: impl FnMut(&[u8]) -> bool,
) {
    let mut hit = vec![false; anchors.count()];
    for (i, slot) in hit.iter_mut().enumerate() {
        *slot = pred(anchors.slice(i));
    }
    let mut grp_ids = [0u32; 64];
    for (g, out_w) in out_bitmap.iter_mut().enumerate().take(ids.group_count()) {
        let count = (num_rows - g * 64).min(64);
        match ids.group_kind(g) {
            GroupKind::Constant(c) => {
                if hit[c as usize] {
                    *out_w = if count == 64 {
                        u64::MAX
                    } else {
                        (1u64 << count) - 1
                    };
                }
            }
            GroupKind::Packed => {
                ids.unpack_group(g, count, &mut grp_ids);
                let mut bits = 0u64;
                for (lane, &id) in grp_ids.iter().take(count).enumerate() {
                    if hit[id as usize] {
                        bits |= 1u64 << lane;
                    }
                }
                *out_w = bits;
            }
        }
    }
}

#[inline(always)]
fn first_sym_code(dict: &SymDict, payload: &[u8], ts: usize) -> usize {
    match dict.width {
        SymWidth::U8 => usize::from(payload[ts]),
        SymWidth::U12 => read_u12_token(payload, ts),
    }
}

#[inline(always)]
fn sym_u12_tokens_eq(payload: &[u8], sa: usize, sb: usize, n_toks: usize) -> bool {
    if (sa & 1) == 0 && (sb & 1) == 0 && (n_toks & 1) == 0 {
        let ba = (sa * 3) >> 1;
        let bb = (sb * 3) >> 1;
        let blen = (n_toks * 3) >> 1;
        return payload[ba..ba + blen] == payload[bb..bb + blen];
    }
    for k in 0..n_toks {
        if read_u12_token(payload, sa + k) != read_u12_token(payload, sb + k) {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn filter_contains_direct_sym(
    dict: &SymDict,
    f: &NfaFilter,
    row_lens: &[u32],
    offsets: &[u32],
    payload: &[u8],
    num_rows: usize,
    needle: &[u8],
    out_bitmap: &mut [u64],
) {
    let nlen = needle.len();
    let mut row_buf = vec![0u8; 512];
    match dict.width {
        SymWidth::U8 => {
            for (g, out_w) in out_bitmap.iter_mut().enumerate() {
                let gs = g * 64;
                let ge = (gs + 64).min(num_rows);
                let (ts_g, te_g) = (offsets[gs] as usize, offsets[ge] as usize);
                if ts_g == te_g || !f.scan_u8_super(&payload[ts_g..te_g]) {
                    continue;
                }
                let mut bits = 0u64;
                for r in gs..ge {
                    let rlen = row_lens[r] as usize;
                    if rlen < nlen {
                        continue;
                    }
                    let (ts, te) = (offsets[r] as usize, offsets[r + 1] as usize);
                    if !f.scan_u8(&payload[ts..te], 0) {
                        continue;
                    }
                    if f.is_exact() {
                        bits |= 1u64 << (r - gs);
                    } else {
                        if row_buf.len() < rlen + 64 {
                            row_buf.resize(rlen + 64, 0);
                        }
                        let len = dict.decode_ra_tokens(payload, ts, te, &mut row_buf);
                        if slice_contains(&row_buf[..len], needle) {
                            bits |= 1u64 << (r - gs);
                        }
                    }
                }
                *out_w = bits;
            }
        }
        SymWidth::U12 => {
            for (g, out_w) in out_bitmap.iter_mut().enumerate() {
                let gs = g * 64;
                let ge = (gs + 64).min(num_rows);
                let (ts_g, te_g) = (offsets[gs] as usize, offsets[ge] as usize);
                if ts_g == te_g || !f.scan_u12(payload, ts_g, te_g, 0) {
                    continue;
                }
                let mut bits = 0u64;
                for r in gs..ge {
                    let rlen = row_lens[r] as usize;
                    if rlen < nlen {
                        continue;
                    }
                    let (ts, te) = (offsets[r] as usize, offsets[r + 1] as usize);
                    if !f.scan_u12(payload, ts, te, 0) {
                        continue;
                    }
                    if f.is_exact() {
                        bits |= 1u64 << (r - gs);
                    } else {
                        if row_buf.len() < rlen + 64 {
                            row_buf.resize(rlen + 64, 0);
                        }
                        let len = dict.decode_ra_tokens(payload, ts, te, &mut row_buf);
                        if slice_contains(&row_buf[..len], needle) {
                            bits |= 1u64 << (r - gs);
                        }
                    }
                }
                *out_w = bits;
            }
        }
    }
}

/// Iterate over decoded phrase slices in a `Sym` token range `[ts..te)` (`U8` or continuous `U12`)
/// with zero allocations and early exit via `ControlFlow`.
#[inline(always)]
fn try_for_each_sym_phrase<T>(
    dict: &SymDict,
    payload: &[u8],
    ts: usize,
    te: usize,
    mut f: impl FnMut(&[u8]) -> ControlFlow<T>,
) -> ControlFlow<T> {
    match dict.width {
        SymWidth::U8 => {
            for &c in &payload[ts..te] {
                f(dict.phrase(usize::from(c)))?;
            }
        }
        SymWidth::U12 => {
            let mut t = ts;
            if t < te && (t & 1) != 0 {
                f(dict.phrase(read_u12_token(payload, t)))?;
                t += 1;
            }
            let mut b = (t * 3) >> 1;
            while t + 2 <= te {
                let (c0, c1) = unpack_u12_pair([payload[b], payload[b + 1], payload[b + 2]]);
                f(dict.phrase(c0))?;
                f(dict.phrase(c1))?;
                b += 3;
                t += 2;
            }
            if t < te {
                f(dict.phrase(read_u12_token(payload, t)))?;
            }
        }
    }
    ControlFlow::Continue(())
}

#[inline]
fn sym_early_exit_eq(dict: &SymDict, payload: &[u8], ts: usize, te: usize, target: &[u8]) -> bool {
    let mut tpos = 0usize;
    match try_for_each_sym_phrase(dict, payload, ts, te, |phrase| {
        let len = phrase.len();
        if tpos + len > target.len() || phrase != &target[tpos..tpos + len] {
            return ControlFlow::Break(false);
        }
        tpos += len;
        ControlFlow::Continue(())
    }) {
        ControlFlow::Break(res) => res,
        ControlFlow::Continue(()) => tpos == target.len(),
    }
}

#[inline]
fn sym_early_exit_starts_with(
    dict: &SymDict,
    payload: &[u8],
    ts: usize,
    te: usize,
    prefix: &[u8],
) -> bool {
    let mut tpos = 0usize;
    match try_for_each_sym_phrase(dict, payload, ts, te, |phrase| {
        let check = phrase.len().min(prefix.len() - tpos);
        if phrase[..check] != prefix[tpos..tpos + check] {
            return ControlFlow::Break(false);
        }
        tpos += check;
        if tpos == prefix.len() {
            return ControlFlow::Break(true);
        }
        ControlFlow::Continue(())
    }) {
        ControlFlow::Break(res) => res,
        ControlFlow::Continue(()) => tpos == prefix.len(),
    }
}

#[inline]
fn sym_early_exit_cmp(
    dict: &SymDict,
    payload: &[u8],
    ts: usize,
    te: usize,
    bound: &[u8],
) -> Ordering {
    let mut tpos = 0usize;
    match try_for_each_sym_phrase(dict, payload, ts, te, |phrase| {
        let rem = bound.len() - tpos;
        let check = phrase.len().min(rem);
        let ord = phrase[..check].cmp(&bound[tpos..tpos + check]);
        if ord != Ordering::Equal {
            return ControlFlow::Break(ord);
        }
        tpos += check;
        if phrase.len() > rem {
            return ControlFlow::Break(Ordering::Greater);
        }
        ControlFlow::Continue(())
    }) {
        ControlFlow::Break(ord) => ord,
        ControlFlow::Continue(()) => tpos.cmp(&bound.len()),
    }
}
