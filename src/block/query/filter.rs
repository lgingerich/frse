//! Vectorized compressed-domain bitmap filters with active selection-mask pushdown (`in_mask`)
//! and SQL three-valued `NULL` semantics across all SQL operators and pluggable collations.

use std::cell::Cell;
use std::cmp::Ordering;
use std::collections::HashSet;

use fearless_simd::{Level, dispatch, prelude::*, u8x16};

use super::super::{
    AnchorTable, BlockData, Collation, CompareOp, FrseBlock, PrefixFrame, PrefixIndex,
    ResidualData, raw_row_span, row_len, skel_row_span,
};
use super::{STACK_ROW_CAP, STACK_ROW_MAX};
use crate::codecs::mini_block::{GroupKind, MiniBlockIds};
use crate::codecs::radix::{
    Alpha16, Alpha64, NibbleNeedleSimd, NibbleSimdRegs, Radix64SimdRegs, RadixExceptions,
    SkeletonSimdRegs, SkeletonTemplate, decode_radix64_simd, nibble16_compressed_contains_simd,
};
use crate::codecs::sym::{
    SymWidth, Verdict, filter_contains_direct_sym, filter_contains_direct_sym_ignore_ascii_case,
    scan_sym_verdicts, sym_early_exit_cmp, sym_early_exit_ends_with,
    sym_early_exit_ends_with_ignore_ascii_case, sym_early_exit_eq,
    sym_early_exit_eq_ignore_ascii_case, sym_early_exit_starts_with,
    sym_early_exit_starts_with_ignore_ascii_case,
};
use crate::config::DECODE_BUFFER_PADDING;
use crate::util::bitmap::{
    active_word, clear_bit, fill_active_bits, init_bitmap, invert_within_active, is_row_active,
    set_bit, validity_word, word_tail_mask,
};
use crate::util::bytes::{
    ascii_contains_ignore_case, ascii_ends_with_ignore_case, ascii_eq_ignore_case,
    ascii_starts_with_ignore_case, find_substring_pos, lcp_len, slice_contains,
};

/// Maximum needle count for linear `IN` membership probing before building a `HashSet`.
const LINEAR_IN_MAX: usize = 8;

/// Zero-allocation linear probe for tiny `IN` lists, switching to `HashSet` above `LINEAR_IN_MAX`.
enum NeedleLookup<'a> {
    Linear(&'a [&'a [u8]]),
    Hash(HashSet<&'a [u8]>),
}

impl<'a> NeedleLookup<'a> {
    #[inline]
    fn new(needles: &'a [&'a [u8]]) -> Self {
        if needles.len() <= LINEAR_IN_MAX {
            Self::Linear(needles)
        } else {
            Self::Hash(needles.iter().copied().collect())
        }
    }

    #[inline]
    fn contains(&self, s: &[u8]) -> bool {
        match self {
            Self::Linear(slice) => slice.contains(&s),
            Self::Hash(set) => set.contains(s),
        }
    }
}

/// Iterate every active (`in_mask == 1 && validity == 1`) row index with 64-row word skipping.
#[inline(always)]
fn for_each_active_row(
    in_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    num_rows: usize,
    mut f: impl FnMut(usize),
) {
    if in_mask.is_none() && validity.is_none() {
        for r in 0..num_rows {
            f(r);
        }
        return;
    }
    let n_words = num_rows.div_ceil(64);
    for w in 0..n_words {
        let mut active = active_word(in_mask, validity, w, num_rows);
        let base = w * 64;
        while active != 0 {
            let bit = active.trailing_zeros() as usize;
            active &= active - 1;
            f(base + bit);
        }
    }
}

/// Evaluate `pred` over active PFOR sparse radix exception rows (`O(|exceptions|)`, zero cost
/// when `None`).
#[inline]
fn patch_filter_exceptions(
    exceptions: Option<&RadixExceptions>,
    in_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    out_bitmap: &mut [u64],
    mut pred: impl FnMut(&[u8]) -> bool,
) {
    if let Some(ex) = exceptions {
        for (r, raw) in ex.iter() {
            if is_row_active(in_mask, validity, r) && pred(raw) {
                set_bit(out_bitmap, r);
            }
        }
    }
}

/// Check whether cached block zone-map bounds `(min, max)` decisively resolve `row <op> bound`.
#[inline]
fn zone_map_cmp_verdict(op: CompareOp, bound: &[u8], min_s: &[u8], max_s: &[u8]) -> Verdict {
    match op {
        CompareOp::Lt => {
            if min_s >= bound {
                Verdict::Reject
            } else if max_s < bound {
                Verdict::Accept
            } else {
                Verdict::Undecided
            }
        }
        CompareOp::Le => {
            if min_s > bound {
                Verdict::Reject
            } else if max_s <= bound {
                Verdict::Accept
            } else {
                Verdict::Undecided
            }
        }
        CompareOp::Gt => {
            if max_s <= bound {
                Verdict::Reject
            } else if min_s > bound {
                Verdict::Accept
            } else {
                Verdict::Undecided
            }
        }
        CompareOp::Ge => {
            if max_s < bound {
                Verdict::Reject
            } else if min_s >= bound {
                Verdict::Accept
            } else {
                Verdict::Undecided
            }
        }
        CompareOp::Eq | CompareOp::Ne => Verdict::Undecided,
    }
}

impl FrseBlock {
    // ============================================================================================
    // NULL PREDICATES (`IS NULL` / `IS NOT NULL`)
    // ============================================================================================

    /// Vectorized `IS NULL` filter respecting optional selection-mask pushdown `in_mask`.
    pub fn filter_is_null(&self, in_mask: Option<&[u64]>, out_bitmap: &mut Vec<u64>) {
        if !init_bitmap(out_bitmap, self.num_rows) || self.null_count == 0 {
            return;
        }
        let validity = self.validity.as_deref();
        let n_words = self.num_rows.div_ceil(64);
        for (w, out_w) in out_bitmap.iter_mut().enumerate().take(n_words) {
            let count = (self.num_rows - w * 64).min(64);
            let mask = in_mask.map_or(u64::MAX, |m| m.get(w).copied().unwrap_or(0));
            let vw = validity_word(validity, w, self.num_rows);
            *out_w = mask & !vw & word_tail_mask(count);
        }
    }

    /// Vectorized `IS NOT NULL` filter respecting optional selection-mask pushdown `in_mask`.
    pub fn filter_is_not_null(&self, in_mask: Option<&[u64]>, out_bitmap: &mut Vec<u64>) {
        if !init_bitmap(out_bitmap, self.num_rows) {
            return;
        }
        fill_active_bits(out_bitmap, in_mask, self.validity.as_deref(), self.num_rows);
    }

    // ============================================================================================
    // EQUALITY & INEQUALITY (`=` / `!=` / `IN`)
    // ============================================================================================

    /// Vectorized compressed-domain equality filter (`row == needle`) with optional selection-mask
    /// pushdown `in_mask` and SQL `NULL` exclusion.
    pub fn filter_eq(&self, needle: &[u8], in_mask: Option<&[u64]>, out_bitmap: &mut Vec<u64>) {
        if !init_bitmap(out_bitmap, self.num_rows) || self.valid_count() == 0 {
            return;
        }
        let validity = self.validity.as_deref();
        if let BlockData::WholeDict { anchors, ids, .. } = &self.data {
            filter_eq_whole_dict(
                anchors,
                ids,
                self.num_rows,
                needle,
                in_mask,
                validity,
                out_bitmap,
            );
            return;
        }
        let BlockData::Framed {
            prefix,
            row_out_offsets,
            residuals,
        } = &self.data
        else {
            unreachable!()
        };
        if let Some(p) = prefix {
            if let PrefixIndex::Dict { row_anchors } = &p.index {
                self.filter_eq_prefix_dict(
                    p,
                    row_anchors,
                    row_out_offsets,
                    residuals,
                    needle,
                    in_mask,
                    validity,
                    out_bitmap,
                );
                return;
            }
        } else if self.filter_eq_direct(
            row_out_offsets,
            residuals,
            needle,
            in_mask,
            validity,
            out_bitmap,
        ) {
            return;
        }
        let nlen = needle.len();
        let mut row_buf = Vec::new();
        for_each_active_row(in_mask, validity, self.num_rows, |r| {
            if row_len(row_out_offsets, r) == nlen && self.eq_valid_buf(r, needle, &mut row_buf) {
                set_bit(out_bitmap, r);
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn filter_eq_prefix_dict(
        &self,
        p: &PrefixFrame,
        row_anchors: &[u8],
        row_out_offsets: &[u32],
        residuals: &ResidualData,
        needle: &[u8],
        in_mask: Option<&[u64]>,
        validity: Option<&[u8]>,
        out_bitmap: &mut [u64],
    ) {
        let nlen = needle.len();
        let no_residuals = matches!(residuals, ResidualData::Empty);
        let mut anc_verdict = [Verdict::Reject; 256];
        for (i, slot) in anc_verdict.iter_mut().take(p.anchors.count()).enumerate() {
            let anc = p.anchors.slice(i);
            *slot = if !needle.starts_with(anc) {
                Verdict::Reject
            } else if anc.len() == nlen {
                Verdict::Accept
            } else if no_residuals {
                Verdict::Reject
            } else {
                Verdict::Undecided
            };
        }
        let mut row_buf = Vec::new();
        for_each_active_row(in_mask, validity, self.num_rows, |r| {
            match anc_verdict[usize::from(row_anchors[r])] {
                Verdict::Reject => {}
                Verdict::Accept => {
                    if row_len(row_out_offsets, r) == nlen {
                        set_bit(out_bitmap, r);
                    }
                }
                Verdict::Undecided => {
                    if row_len(row_out_offsets, r) == nlen
                        && self.eq_valid_buf(r, needle, &mut row_buf)
                    {
                        set_bit(out_bitmap, r);
                    }
                }
            }
        });
    }

    /// Compressed-domain `Direct` equality fast paths (`Sym`, `SkeletonNibble16`, `Nibble16`,
    /// `Radix64`). Returns `true` if handled, `false` to fall back to generic active scan.
    fn filter_eq_direct(
        &self,
        row_out_offsets: &[u32],
        residuals: &ResidualData,
        needle: &[u8],
        in_mask: Option<&[u64]>,
        validity: Option<&[u8]>,
        out_bitmap: &mut [u64],
    ) -> bool {
        let nlen = needle.len();
        match residuals {
            ResidualData::Sym {
                dict,
                offsets,
                payload,
            } => {
                if nlen == 0 {
                    for_each_active_row(in_mask, validity, self.num_rows, |r| {
                        if row_len(row_out_offsets, r) == 0 {
                            set_bit(out_bitmap, r);
                        }
                    });
                    return true;
                }
                let verdicts = dict.build_eq_verdicts(needle);
                if verdicts[..dict.n_syms]
                    .iter()
                    .all(|&v| v == Verdict::Reject)
                {
                    return true;
                }
                scan_sym_verdicts(
                    dict,
                    &verdicts,
                    offsets,
                    payload,
                    self.num_rows,
                    in_mask,
                    validity,
                    false,
                    out_bitmap,
                    |r| (row_len(row_out_offsets, r) != nlen).then_some(false),
                    |ts, te| sym_early_exit_eq(dict, payload, ts, te, needle),
                );
                true
            }
            ResidualData::SkeletonNibble16 {
                alpha,
                skeleton,
                offsets,
                payload,
                exceptions,
            } => {
                filter_eq_direct_skeleton(
                    alpha,
                    skeleton,
                    offsets.as_deref(),
                    payload,
                    exceptions.as_deref(),
                    row_out_offsets,
                    needle,
                    self.num_rows,
                    in_mask,
                    validity,
                    out_bitmap,
                );
                true
            }
            ResidualData::Nibble16 {
                alpha,
                offsets,
                payload,
                exceptions,
            } => {
                let packed = alpha.covers(needle).then(|| {
                    let mut p = Vec::with_capacity(nlen.div_ceil(2));
                    if nlen > 0 {
                        alpha.encode(needle, &mut p);
                    }
                    p
                });
                filter_eq_direct_packed(
                    row_out_offsets,
                    offsets,
                    payload,
                    exceptions.as_deref(),
                    needle,
                    packed.as_deref(),
                    self.num_rows,
                    in_mask,
                    validity,
                    out_bitmap,
                );
                true
            }
            ResidualData::Radix64 {
                alpha,
                offsets,
                payload,
                exceptions,
            } => {
                let packed = alpha.covers(needle).then(|| {
                    let mut p = Vec::with_capacity(((nlen as u64) * 6).div_ceil(8) as usize);
                    if nlen > 0 {
                        alpha.encode(needle, &mut p);
                    }
                    p
                });
                filter_eq_direct_packed(
                    row_out_offsets,
                    offsets,
                    payload,
                    exceptions.as_deref(),
                    needle,
                    packed.as_deref(),
                    self.num_rows,
                    in_mask,
                    validity,
                    out_bitmap,
                );
                true
            }
            _ => false,
        }
    }

    /// Vectorized compressed-domain inequality filter (`row != needle`) with SQL three-valued
    /// `NULL` semantics (`NULL != needle` evaluates to `false`).
    pub fn filter_ne(&self, needle: &[u8], in_mask: Option<&[u64]>, out_bitmap: &mut Vec<u64>) {
        self.filter_eq(needle, in_mask, out_bitmap);
        if self.num_rows > 0 {
            invert_within_active(out_bitmap, in_mask, self.validity.as_deref(), self.num_rows);
        }
    }

    /// Vectorized compressed-domain set-membership filter (`row IN needles`) with optional
    /// selection-mask pushdown `in_mask` and SQL `NULL` exclusion.
    pub fn filter_in(&self, needles: &[&[u8]], in_mask: Option<&[u64]>, out_bitmap: &mut Vec<u64>) {
        if !init_bitmap(out_bitmap, self.num_rows) || needles.is_empty() || self.valid_count() == 0
        {
            return;
        }
        if needles.len() == 1 {
            self.filter_eq(needles[0], in_mask, out_bitmap);
            return;
        }
        let validity = self.validity.as_deref();
        let lookup = NeedleLookup::new(needles);
        if let BlockData::WholeDict { anchors, ids, .. } = &self.data {
            broadcast_whole_dict_hits(
                anchors,
                ids,
                self.num_rows,
                in_mask,
                validity,
                out_bitmap,
                |s| lookup.contains(s),
            );
            return;
        }
        let BlockData::Framed {
            prefix,
            row_out_offsets,
            residuals,
        } = &self.data
        else {
            unreachable!()
        };

        let mut min_len = usize::MAX;
        let mut max_len = 0usize;
        let mut has_empty = false;
        for &n in needles {
            if n.is_empty() {
                has_empty = true;
            }
            min_len = min_len.min(n.len());
            max_len = max_len.max(n.len());
        }

        if prefix.is_none()
            && let ResidualData::Sym {
                dict,
                offsets,
                payload,
            } = residuals
        {
            Self::filter_in_direct_sym(
                dict,
                offsets,
                payload,
                row_out_offsets,
                needles,
                &lookup,
                (min_len, max_len, has_empty),
                self.num_rows,
                in_mask,
                validity,
                out_bitmap,
            );
            return;
        }

        if prefix.is_none()
            && let ResidualData::Raw { offsets, payload } = residuals
        {
            let offs_ref = offsets.as_deref();
            for_each_active_row(in_mask, validity, self.num_rows, |r| {
                let rlen = row_len(row_out_offsets, r);
                if rlen >= min_len && rlen <= max_len {
                    let (ps, pe) = raw_row_span(offs_ref, row_out_offsets, r);
                    if lookup.contains(&payload[ps..pe]) {
                        set_bit(out_bitmap, r);
                    }
                }
            });
            return;
        }

        let mut row_buf = Vec::new();
        for_each_active_row(in_mask, validity, self.num_rows, |r| {
            let rlen = row_len(row_out_offsets, r);
            if rlen < min_len || rlen > max_len {
                return;
            }
            if rlen == 0 {
                if has_empty {
                    set_bit(out_bitmap, r);
                }
                return;
            }
            if self.with_decoded_valid_row_buf(r, &mut row_buf, |decoded| lookup.contains(decoded))
            {
                set_bit(out_bitmap, r);
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn filter_in_direct_sym(
        dict: &crate::codecs::sym::SymDict,
        offsets: &[u32],
        payload: &[u8],
        row_out_offsets: &[u32],
        needles: &[&[u8]],
        lookup: &NeedleLookup<'_>,
        bounds: (usize, usize, bool),
        num_rows: usize,
        in_mask: Option<&[u64]>,
        validity: Option<&[u8]>,
        out_bitmap: &mut [u64],
    ) {
        let (min_len, max_len, has_empty) = bounds;
        let verdicts = dict.build_in_verdicts(needles);
        let cur_rlen = Cell::new(0usize);
        let mut heap_buf = Vec::new();
        scan_sym_verdicts(
            dict,
            &verdicts,
            offsets,
            payload,
            num_rows,
            in_mask,
            validity,
            false,
            out_bitmap,
            |r| {
                let rlen = row_len(row_out_offsets, r);
                if rlen == 0 {
                    Some(has_empty)
                } else if rlen < min_len || rlen > max_len {
                    Some(false)
                } else {
                    cur_rlen.set(rlen);
                    None
                }
            },
            |ts, te| {
                let rlen = cur_rlen.get();
                if rlen <= STACK_ROW_MAX {
                    let mut stack = [0u8; STACK_ROW_CAP];
                    let len = dict.decode_ra_tokens(payload, ts, te, &mut stack);
                    lookup.contains(&stack[..len])
                } else {
                    let needed = rlen.saturating_add(DECODE_BUFFER_PADDING);
                    if heap_buf.len() < needed {
                        heap_buf.resize(needed, 0);
                    }
                    let len = dict.decode_ra_tokens(payload, ts, te, &mut heap_buf);
                    lookup.contains(&heap_buf[..len])
                }
            },
        );
    }

    // ============================================================================================
    // PREFIX & SUFFIX (`STARTS WITH` / `ENDS WITH`)
    // ============================================================================================

    /// Vectorized compressed-domain prefix filter (`row.starts_with(prefix)`) with optional
    /// selection-mask pushdown `in_mask` and SQL `NULL` exclusion.
    pub fn filter_starts_with(
        &self,
        prefix_needle: &[u8],
        in_mask: Option<&[u64]>,
        out_bitmap: &mut Vec<u64>,
    ) {
        if !init_bitmap(out_bitmap, self.num_rows) || self.valid_count() == 0 {
            return;
        }
        let validity = self.validity.as_deref();
        if prefix_needle.is_empty() {
            fill_active_bits(out_bitmap, in_mask, validity, self.num_rows);
            return;
        }
        if let BlockData::WholeDict { anchors, ids, .. } = &self.data {
            broadcast_whole_dict_hits(
                anchors,
                ids,
                self.num_rows,
                in_mask,
                validity,
                out_bitmap,
                |s| s.starts_with(prefix_needle),
            );
            return;
        }
        let BlockData::Framed {
            prefix,
            row_out_offsets,
            residuals,
        } = &self.data
        else {
            unreachable!()
        };
        if let Some(p) = prefix {
            self.filter_starts_with_prefix(
                p,
                row_out_offsets,
                prefix_needle,
                in_mask,
                validity,
                out_bitmap,
            );
        } else {
            self.filter_starts_with_direct(
                row_out_offsets,
                residuals,
                prefix_needle,
                in_mask,
                validity,
                out_bitmap,
            );
        }
    }

    fn filter_starts_with_prefix(
        &self,
        p: &PrefixFrame,
        row_out_offsets: &[u32],
        prefix_needle: &[u8],
        in_mask: Option<&[u64]>,
        validity: Option<&[u8]>,
        out_bitmap: &mut [u64],
    ) {
        let mut row_buf = Vec::new();
        match &p.index {
            PrefixIndex::Stride8 { prefix_lens } => {
                for g in 0..p.anchors.count() {
                    let base = g * 8;
                    let end = (base + 8).min(self.num_rows);
                    let anc_lcp = lcp_len(p.anchors.slice(g), prefix_needle);
                    for (offset, &pl) in prefix_lens[base..end].iter().enumerate() {
                        let r = base + offset;
                        if !is_row_active(in_mask, validity, r) {
                            continue;
                        }
                        let plen = usize::from(pl);
                        if anc_lcp >= prefix_needle.len() && plen >= prefix_needle.len() {
                            set_bit(out_bitmap, r);
                        } else if anc_lcp < plen && anc_lcp < prefix_needle.len() {
                            continue;
                        } else if self.starts_with_valid_buf(r, prefix_needle, &mut row_buf) {
                            set_bit(out_bitmap, r);
                        }
                    }
                }
            }
            PrefixIndex::Dict { row_anchors } => {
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
                let plen = prefix_needle.len();
                for_each_active_row(in_mask, validity, self.num_rows, |r| {
                    match anc_verdict[usize::from(row_anchors[r])] {
                        Verdict::Reject => {}
                        Verdict::Accept => set_bit(out_bitmap, r),
                        Verdict::Undecided => {
                            if row_len(row_out_offsets, r) >= plen
                                && self.starts_with_valid_buf(r, prefix_needle, &mut row_buf)
                            {
                                set_bit(out_bitmap, r);
                            }
                        }
                    }
                });
            }
        }
    }

    fn filter_starts_with_direct(
        &self,
        row_out_offsets: &[u32],
        residuals: &ResidualData,
        prefix_needle: &[u8],
        in_mask: Option<&[u64]>,
        validity: Option<&[u8]>,
        out_bitmap: &mut [u64],
    ) {
        let plen = prefix_needle.len();
        match residuals {
            ResidualData::Empty => {}
            ResidualData::Raw { offsets, payload } => {
                let offs_ref = offsets.as_deref();
                for_each_active_row(in_mask, validity, self.num_rows, |r| {
                    let (ps, pe) = raw_row_span(offs_ref, row_out_offsets, r);
                    if payload[ps..pe].starts_with(prefix_needle) {
                        set_bit(out_bitmap, r);
                    }
                });
            }
            ResidualData::Sym {
                dict,
                offsets,
                payload,
            } => {
                let verdicts = dict.build_prefix_verdicts(prefix_needle);
                scan_sym_verdicts(
                    dict,
                    &verdicts,
                    offsets,
                    payload,
                    self.num_rows,
                    in_mask,
                    validity,
                    false,
                    out_bitmap,
                    |r| (row_len(row_out_offsets, r) < plen).then_some(false),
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
                    let nib0 = alpha.inv[usize::from(prefix_needle[0])];
                    let mut nib_pref = Vec::with_capacity(plen.div_ceil(2));
                    alpha.encode(prefix_needle, &mut nib_pref);
                    let full = plen / 2;
                    for_each_active_row(in_mask, validity, self.num_rows, |r| {
                        let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                        if row_len(row_out_offsets, r) < plen || ps == pe {
                            return;
                        }
                        let comp = &payload[ps..pe];
                        if (comp[0] & 0x0F) == nib0
                            && comp[..full] == nib_pref[..full]
                            && (plen & 1 == 0 || (comp[full] & 0x0F) == (nib_pref[full] & 0x0F))
                        {
                            set_bit(out_bitmap, r);
                        }
                    });
                }
                patch_filter_exceptions(
                    exceptions.as_deref(),
                    in_mask,
                    validity,
                    out_bitmap,
                    |raw| raw.starts_with(prefix_needle),
                );
            }
            ResidualData::Radix64 {
                alpha,
                offsets,
                payload,
                exceptions,
            } => {
                Self::filter_starts_with_direct_radix64(
                    alpha,
                    offsets,
                    payload,
                    exceptions.as_deref(),
                    row_out_offsets,
                    prefix_needle,
                    self.num_rows,
                    in_mask,
                    validity,
                    out_bitmap,
                );
            }
            ResidualData::SkeletonNibble16 {
                alpha,
                skeleton,
                offsets,
                payload,
                exceptions,
            } => {
                filter_starts_with_direct_skeleton(
                    alpha,
                    skeleton,
                    offsets.as_deref(),
                    payload,
                    exceptions.as_deref(),
                    row_out_offsets,
                    prefix_needle,
                    self.num_rows,
                    in_mask,
                    validity,
                    out_bitmap,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn filter_starts_with_direct_radix64(
        alpha: &Alpha64,
        offsets: &[u32],
        payload: &[u8],
        exceptions: Option<&RadixExceptions>,
        row_out_offsets: &[u32],
        prefix_needle: &[u8],
        num_rows: usize,
        in_mask: Option<&[u64]>,
        validity: Option<&[u8]>,
        out_bitmap: &mut [u64],
    ) {
        let plen = prefix_needle.len();
        if alpha.covers(prefix_needle) {
            let d0 = alpha.inv[usize::from(prefix_needle[0])];
            let full_bytes = (plen / 4) * 3;
            let tail_start = plen & !3;
            let mut r64_pref = Vec::with_capacity(((plen as u64) * 6).div_ceil(8) as usize);
            alpha.encode(prefix_needle, &mut r64_pref);
            for_each_active_row(in_mask, validity, num_rows, |r| {
                let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                if row_len(row_out_offsets, r) < plen || ps == pe {
                    return;
                }
                let comp = &payload[ps..pe];
                if (comp[0] & 0x3F) != d0 || comp[..full_bytes] != r64_pref[..full_bytes] {
                    return;
                }
                if (tail_start..plen).all(|i| alpha.byte_at(comp, i) == prefix_needle[i]) {
                    set_bit(out_bitmap, r);
                }
            });
        }
        patch_filter_exceptions(exceptions, in_mask, validity, out_bitmap, |raw| {
            raw.starts_with(prefix_needle)
        });
    }

    /// Vectorized compressed-domain suffix filter (`row.ends_with(suffix)`) with last-token
    /// verdict pruning on `Direct + Sym`, alphabet rejection on radix blocks, optional
    /// selection-mask pushdown `in_mask`, and SQL `NULL` exclusion.
    pub fn filter_ends_with(
        &self,
        suffix_needle: &[u8],
        in_mask: Option<&[u64]>,
        out_bitmap: &mut Vec<u64>,
    ) {
        if !init_bitmap(out_bitmap, self.num_rows) || self.valid_count() == 0 {
            return;
        }
        let validity = self.validity.as_deref();
        if suffix_needle.is_empty() {
            fill_active_bits(out_bitmap, in_mask, validity, self.num_rows);
            return;
        }
        if let BlockData::WholeDict { anchors, ids, .. } = &self.data {
            broadcast_whole_dict_hits(
                anchors,
                ids,
                self.num_rows,
                in_mask,
                validity,
                out_bitmap,
                |s| s.ends_with(suffix_needle),
            );
            return;
        }
        let BlockData::Framed {
            prefix,
            row_out_offsets,
            residuals,
        } = &self.data
        else {
            unreachable!()
        };
        if prefix.is_none()
            && filter_ends_with_direct(
                row_out_offsets,
                residuals,
                suffix_needle,
                self.num_rows,
                in_mask,
                validity,
                out_bitmap,
            )
        {
            return;
        }
        let slen = suffix_needle.len();
        let mut row_buf = Vec::new();
        for_each_active_row(in_mask, validity, self.num_rows, |r| {
            if row_len(row_out_offsets, r) >= slen
                && self.ends_with_valid_buf(r, suffix_needle, &mut row_buf)
            {
                set_bit(out_bitmap, r);
            }
        });
    }

    // ============================================================================================
    // LEXICOGRAPHIC RANGE OPERATORS (`<`, `<=`, `>`, `>=`, `BETWEEN`)
    // ============================================================================================

    /// Vectorized compressed-domain range filter (`row < bound`) with optional selection-mask
    /// pushdown `in_mask` and SQL `NULL` exclusion.
    pub fn filter_lt(&self, bound: &[u8], in_mask: Option<&[u64]>, out_bitmap: &mut Vec<u64>) {
        self.filter_cmp_inner(CompareOp::Lt, bound, in_mask, out_bitmap);
    }

    /// Vectorized compressed-domain range filter (`row <= bound`) with optional selection-mask
    /// pushdown `in_mask` and SQL `NULL` exclusion.
    pub fn filter_le(&self, bound: &[u8], in_mask: Option<&[u64]>, out_bitmap: &mut Vec<u64>) {
        self.filter_cmp_inner(CompareOp::Le, bound, in_mask, out_bitmap);
    }

    /// Vectorized compressed-domain range filter (`row > bound`) with optional selection-mask
    /// pushdown `in_mask` and SQL `NULL` exclusion.
    pub fn filter_gt(&self, bound: &[u8], in_mask: Option<&[u64]>, out_bitmap: &mut Vec<u64>) {
        self.filter_cmp_inner(CompareOp::Gt, bound, in_mask, out_bitmap);
    }

    /// Vectorized compressed-domain range filter (`row >= bound`) with optional selection-mask
    /// pushdown `in_mask` and SQL `NULL` exclusion.
    pub fn filter_ge(&self, bound: &[u8], in_mask: Option<&[u64]>, out_bitmap: &mut Vec<u64>) {
        self.filter_cmp_inner(CompareOp::Ge, bound, in_mask, out_bitmap);
    }

    /// Vectorized compressed-domain interval filter (`lo <=/< row <=/< hi`) with optional
    /// selection-mask pushdown `in_mask` and SQL `NULL` exclusion.
    pub fn filter_between(
        &self,
        lo: &[u8],
        hi: &[u8],
        inclusive_lo: bool,
        inclusive_hi: bool,
        in_mask: Option<&[u64]>,
        out_bitmap: &mut Vec<u64>,
    ) {
        if !init_bitmap(out_bitmap, self.num_rows) || self.valid_count() == 0 {
            return;
        }
        match lo.cmp(hi) {
            Ordering::Greater => return,
            Ordering::Equal => {
                if inclusive_lo && inclusive_hi {
                    self.filter_eq(lo, in_mask, out_bitmap);
                }
                return;
            }
            Ordering::Less => {}
        }
        // O(1) zone-map reject if bounds are already cached or wire-loaded.
        if let Some((min_s, max_s)) = self.cached_zone_map_bounds() {
            if max_s < lo || (!inclusive_lo && max_s == lo) {
                return;
            }
            if min_s > hi || (!inclusive_hi && min_s == hi) {
                return;
            }
        }
        let validity = self.validity.as_deref();
        if let BlockData::WholeDict { anchors, ids, .. } = &self.data {
            let lo_op = if inclusive_lo {
                CompareOp::Ge
            } else {
                CompareOp::Gt
            };
            let hi_op = if inclusive_hi {
                CompareOp::Le
            } else {
                CompareOp::Lt
            };
            broadcast_whole_dict_hits(
                anchors,
                ids,
                self.num_rows,
                in_mask,
                validity,
                out_bitmap,
                |s| lo_op.matches(s.cmp(lo)) && hi_op.matches(s.cmp(hi)),
            );
            return;
        }
        let mut lo_mask = Vec::new();
        if inclusive_lo {
            self.filter_ge(lo, in_mask, &mut lo_mask);
        } else {
            self.filter_gt(lo, in_mask, &mut lo_mask);
        }
        if inclusive_hi {
            self.filter_le(hi, Some(&lo_mask), out_bitmap);
        } else {
            self.filter_lt(hi, Some(&lo_mask), out_bitmap);
        }
    }

    /// Unified compressed-domain range engine powering `filter_lt`, `filter_le`, `filter_gt`,
    /// and `filter_ge`.
    fn filter_cmp_inner(
        &self,
        op: CompareOp,
        bound: &[u8],
        in_mask: Option<&[u64]>,
        out_bitmap: &mut Vec<u64>,
    ) {
        if !init_bitmap(out_bitmap, self.num_rows) || self.valid_count() == 0 {
            return;
        }
        let validity = self.validity.as_deref();
        if bound.is_empty() {
            match op {
                CompareOp::Lt => {}
                CompareOp::Le | CompareOp::Eq => self.filter_eq(b"", in_mask, out_bitmap),
                CompareOp::Ge => fill_active_bits(out_bitmap, in_mask, validity, self.num_rows),
                CompareOp::Gt | CompareOp::Ne => self.filter_ne(b"", in_mask, out_bitmap),
            }
            return;
        }
        if let Some((min, max)) = self.cached_zone_map_bounds() {
            match zone_map_cmp_verdict(op, bound, min, max) {
                Verdict::Reject => return,
                Verdict::Accept => {
                    fill_active_bits(out_bitmap, in_mask, validity, self.num_rows);
                    return;
                }
                Verdict::Undecided => {}
            }
        }
        if let BlockData::WholeDict { anchors, ids, .. } = &self.data {
            broadcast_whole_dict_hits(
                anchors,
                ids,
                self.num_rows,
                in_mask,
                validity,
                out_bitmap,
                |s| op.matches(s.cmp(bound)),
            );
            return;
        }
        let BlockData::Framed {
            prefix,
            row_out_offsets,
            residuals,
        } = &self.data
        else {
            unreachable!()
        };
        if let Some(p) = prefix {
            self.filter_cmp_prefix(p, row_out_offsets, op, bound, in_mask, validity, out_bitmap);
        } else {
            self.filter_cmp_direct(
                row_out_offsets,
                residuals,
                op,
                bound,
                in_mask,
                validity,
                out_bitmap,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn filter_cmp_prefix(
        &self,
        p: &PrefixFrame,
        row_out_offsets: &[u32],
        op: CompareOp,
        bound: &[u8],
        in_mask: Option<&[u64]>,
        validity: Option<&[u8]>,
        out_bitmap: &mut [u64],
    ) {
        let mut row_buf = Vec::new();
        match &p.index {
            PrefixIndex::Stride8 { prefix_lens } => {
                for g in 0..p.anchors.count() {
                    let anc = p.anchors.slice(g);
                    let anc_lcp = lcp_len(anc, bound);
                    let base = g * 8;
                    let end = (base + 8).min(self.num_rows);
                    for (offset, &pl) in prefix_lens[base..end].iter().enumerate() {
                        let r = base + offset;
                        if !is_row_active(in_mask, validity, r) {
                            continue;
                        }
                        let plen = usize::from(pl);
                        let matched = if anc_lcp < anc.len() && anc_lcp < bound.len() {
                            if plen > anc_lcp {
                                op.matches(anc[anc_lcp].cmp(&bound[anc_lcp]))
                            } else if row_len(row_out_offsets, r) == plen {
                                op.matches(Ordering::Less)
                            } else {
                                op.matches(self.cmp_bound_valid_buf(r, bound, &mut row_buf))
                            }
                        } else if anc_lcp == bound.len() && plen >= bound.len() {
                            op.matches(row_len(row_out_offsets, r).cmp(&bound.len()))
                        } else if row_len(row_out_offsets, r) == plen {
                            op.matches(Ordering::Less)
                        } else {
                            op.matches(self.cmp_bound_valid_buf(r, bound, &mut row_buf))
                        };
                        if matched {
                            set_bit(out_bitmap, r);
                        }
                    }
                }
            }
            PrefixIndex::Dict { row_anchors } => {
                // 0 = Reject, 1 = Accept, 2 = Undecided, 3 = CheckLenEqBound (for Le/Gt when anc == bound).
                let mut anc_verdict = [2u8; 256];
                for (i, slot) in anc_verdict.iter_mut().take(p.anchors.count()).enumerate() {
                    let anc = p.anchors.slice(i);
                    let common = anc.len().min(bound.len());
                    *slot = match anc[..common].cmp(&bound[..common]) {
                        Ordering::Less => u8::from(op.matches(Ordering::Less)),
                        Ordering::Greater => u8::from(op.matches(Ordering::Greater)),
                        Ordering::Equal if anc.len() > bound.len() => {
                            u8::from(op.matches(Ordering::Greater))
                        }
                        Ordering::Equal if anc.len() == bound.len() => match op {
                            CompareOp::Lt => 0,
                            CompareOp::Ge => 1,
                            CompareOp::Le | CompareOp::Gt => 3,
                            CompareOp::Eq | CompareOp::Ne => 2,
                        },
                        Ordering::Equal => 2,
                    };
                }
                let blen = bound.len();
                for_each_active_row(in_mask, validity, self.num_rows, |r| {
                    match anc_verdict[usize::from(row_anchors[r])] {
                        0 => {}
                        1 => set_bit(out_bitmap, r),
                        3 => {
                            if op.matches(row_len(row_out_offsets, r).cmp(&blen)) {
                                set_bit(out_bitmap, r);
                            }
                        }
                        _ => {
                            if op.matches(self.cmp_bound_valid_buf(r, bound, &mut row_buf)) {
                                set_bit(out_bitmap, r);
                            }
                        }
                    }
                });
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn filter_cmp_direct(
        &self,
        row_out_offsets: &[u32],
        residuals: &ResidualData,
        op: CompareOp,
        bound: &[u8],
        in_mask: Option<&[u64]>,
        validity: Option<&[u8]>,
        out_bitmap: &mut [u64],
    ) {
        let less_matches = op.matches(Ordering::Less);
        let greater_matches = op.matches(Ordering::Greater);
        match residuals {
            ResidualData::Empty => {
                if less_matches {
                    fill_active_bits(out_bitmap, in_mask, validity, self.num_rows);
                }
            }
            ResidualData::Raw { offsets, payload } => {
                let offs_ref = offsets.as_deref();
                for_each_active_row(in_mask, validity, self.num_rows, |r| {
                    let (ps, pe) = raw_row_span(offs_ref, row_out_offsets, r);
                    if op.matches(payload[ps..pe].cmp(bound)) {
                        set_bit(out_bitmap, r);
                    }
                });
            }
            ResidualData::Sym {
                dict,
                offsets,
                payload,
            } => {
                let verdicts = match op {
                    CompareOp::Lt => dict.build_lt_verdicts(bound),
                    CompareOp::Le => dict.build_le_verdicts(bound),
                    CompareOp::Gt => dict.build_gt_verdicts(bound),
                    CompareOp::Ge => dict.build_ge_verdicts(bound),
                    CompareOp::Eq | CompareOp::Ne => unreachable!(),
                };
                scan_sym_verdicts(
                    dict,
                    &verdicts,
                    offsets,
                    payload,
                    self.num_rows,
                    in_mask,
                    validity,
                    false,
                    out_bitmap,
                    |r| (row_len(row_out_offsets, r) == 0).then_some(less_matches),
                    |ts, te| op.matches(sym_early_exit_cmp(dict, payload, ts, te, bound)),
                );
            }
            ResidualData::Nibble16 {
                alpha,
                offsets,
                payload,
                exceptions,
            } => {
                self.filter_cmp_direct_radix_first_byte(
                    row_out_offsets,
                    offsets,
                    payload,
                    exceptions.as_deref(),
                    op,
                    bound,
                    in_mask,
                    validity,
                    out_bitmap,
                    |b| alpha.alpha[usize::from(b & 0x0F)],
                );
            }
            ResidualData::Radix64 {
                alpha,
                offsets,
                payload,
                exceptions,
            } => {
                self.filter_cmp_direct_radix_first_byte(
                    row_out_offsets,
                    offsets,
                    payload,
                    exceptions.as_deref(),
                    op,
                    bound,
                    in_mask,
                    validity,
                    out_bitmap,
                    |b| alpha.alpha[usize::from(b & 0x3F)],
                );
            }
            ResidualData::SkeletonNibble16 {
                alpha,
                skeleton,
                offsets,
                payload,
                exceptions,
            } => {
                filter_cmp_direct_skeleton(
                    alpha,
                    skeleton,
                    offsets.as_deref(),
                    payload,
                    exceptions.as_deref(),
                    row_out_offsets,
                    op,
                    bound,
                    less_matches,
                    greater_matches,
                    self.num_rows,
                    in_mask,
                    validity,
                    out_bitmap,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn filter_cmp_direct_radix_first_byte(
        &self,
        row_out_offsets: &[u32],
        offsets: &[u32],
        payload: &[u8],
        exceptions: Option<&RadixExceptions>,
        op: CompareOp,
        bound: &[u8],
        in_mask: Option<&[u64]>,
        validity: Option<&[u8]>,
        out_bitmap: &mut [u64],
        first_byte: impl Fn(u8) -> u8,
    ) {
        let b0 = bound[0];
        let less_matches = op.matches(Ordering::Less);
        let greater_matches = op.matches(Ordering::Greater);
        let mut row_buf = Vec::new();
        for_each_active_row(in_mask, validity, self.num_rows, |r| {
            if row_len(row_out_offsets, r) == 0 {
                if less_matches {
                    set_bit(out_bitmap, r);
                }
                return;
            }
            let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
            if ps == pe {
                return;
            }
            let matched = match first_byte(payload[ps]).cmp(&b0) {
                Ordering::Less => less_matches,
                Ordering::Greater => greater_matches,
                Ordering::Equal => op.matches(self.cmp_bound_valid_buf(r, bound, &mut row_buf)),
            };
            if matched {
                set_bit(out_bitmap, r);
            }
        });
        patch_filter_exceptions(exceptions, in_mask, validity, out_bitmap, |raw| {
            op.matches(raw.cmp(bound))
        });
    }

    // ============================================================================================
    // SUBSTRING (`CONTAINS`)
    // ============================================================================================

    /// Vectorized exact compressed-domain `CONTAINS(needle)` filter with optional selection-mask
    /// pushdown `in_mask` and SQL `NULL` exclusion:
    /// - `WholeDict`: anchor table pre-scan + 64-row mini-block broadcast.
    /// - `Sym`: homomorphic compressed-symbol Shift-And NFA (`NfaFilter`) with 64-row
    ///   super-block monotonic skipping (`U8` and continuous `U12`).
    /// - `Nibble16` / `SkeletonNibble16` / `Radix64`: alphabet rejection + SIMD compressed scan
    ///   plus `O(|exceptions|)` PFOR patch scan.
    /// - 100% exact (zero false positives, zero false negatives, arbitrary needle).
    pub fn filter_contains(
        &self,
        needle: &[u8],
        in_mask: Option<&[u64]>,
        out_bitmap: &mut Vec<u64>,
    ) {
        if !init_bitmap(out_bitmap, self.num_rows) || self.valid_count() == 0 {
            return;
        }
        let validity = self.validity.as_deref();
        if needle.is_empty() {
            fill_active_bits(out_bitmap, in_mask, validity, self.num_rows);
            return;
        }
        if let BlockData::WholeDict { anchors, ids, .. } = &self.data {
            broadcast_whole_dict_hits(
                anchors,
                ids,
                self.num_rows,
                in_mask,
                validity,
                out_bitmap,
                |s| slice_contains(s, needle),
            );
            return;
        }
        let BlockData::Framed {
            prefix,
            row_out_offsets,
            residuals,
        } = &self.data
        else {
            unreachable!()
        };
        if let Some(p) = prefix {
            self.filter_contains_prefix(
                p,
                row_out_offsets,
                residuals,
                needle,
                in_mask,
                validity,
                out_bitmap,
            );
        } else {
            filter_contains_direct(
                row_out_offsets,
                residuals,
                needle,
                self.num_rows,
                in_mask,
                validity,
                out_bitmap,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn filter_contains_prefix(
        &self,
        p: &PrefixFrame,
        row_out_offsets: &[u32],
        residuals: &ResidualData,
        needle: &[u8],
        in_mask: Option<&[u64]>,
        validity: Option<&[u8]>,
        out_bitmap: &mut [u64],
    ) {
        let nlen = needle.len();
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

        let mut row_buf = Vec::new();
        for_each_active_row(in_mask, validity, self.num_rows, |r| {
            let rlen = row_len(row_out_offsets, r);
            if rlen < nlen {
                return;
            }
            let ai = p.anchor_id(r);
            let plen = p.prefix_len(r);
            if anc_match_end[ai] <= plen {
                set_bit(out_bitmap, r);
                return;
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
                    return;
                }
                if f.is_exact() {
                    set_bit(out_bitmap, r);
                    return;
                }
            }
            if self.with_decoded_valid_row_buf(r, &mut row_buf, |decoded| {
                slice_contains(decoded, needle)
            }) {
                set_bit(out_bitmap, r);
            }
        });
    }

    // ============================================================================================
    // CASE-INSENSITIVE, COLLATION & GENERIC PREDICATE FILTERS
    // ============================================================================================

    /// Vectorized ASCII case-insensitive equality filter (`ILIKE` exact match) with compressed
    /// `WholeDict` and `Direct + Sym` acceleration, selection-mask pushdown, and SQL `NULL`
    /// exclusion.
    pub fn filter_eq_ignore_ascii_case(
        &self,
        needle: &[u8],
        in_mask: Option<&[u64]>,
        out_bitmap: &mut Vec<u64>,
    ) {
        if !init_bitmap(out_bitmap, self.num_rows) || self.valid_count() == 0 {
            return;
        }
        let validity = self.validity.as_deref();
        if let BlockData::WholeDict { anchors, ids, .. } = &self.data {
            broadcast_whole_dict_hits(
                anchors,
                ids,
                self.num_rows,
                in_mask,
                validity,
                out_bitmap,
                |s| ascii_eq_ignore_case(s, needle),
            );
            return;
        }
        let BlockData::Framed {
            prefix,
            row_out_offsets,
            residuals,
        } = &self.data
        else {
            unreachable!()
        };
        let nlen = needle.len();
        if prefix.is_none()
            && let ResidualData::Sym {
                dict,
                offsets,
                payload,
            } = residuals
        {
            if nlen == 0 {
                for_each_active_row(in_mask, validity, self.num_rows, |r| {
                    if row_len(row_out_offsets, r) == 0 {
                        set_bit(out_bitmap, r);
                    }
                });
                return;
            }
            let verdicts = dict.build_eq_ignore_ascii_case_verdicts(needle);
            scan_sym_verdicts(
                dict,
                &verdicts,
                offsets,
                payload,
                self.num_rows,
                in_mask,
                validity,
                false,
                out_bitmap,
                |r| (row_len(row_out_offsets, r) != nlen).then_some(false),
                |ts, te| sym_early_exit_eq_ignore_ascii_case(dict, payload, ts, te, needle),
            );
            return;
        }
        if prefix.is_none()
            && let ResidualData::Raw { offsets, payload } = residuals
        {
            let offs_ref = offsets.as_deref();
            for_each_active_row(in_mask, validity, self.num_rows, |r| {
                if row_len(row_out_offsets, r) == nlen {
                    let (ps, pe) = raw_row_span(offs_ref, row_out_offsets, r);
                    if ascii_eq_ignore_case(&payload[ps..pe], needle) {
                        set_bit(out_bitmap, r);
                    }
                }
            });
            return;
        }
        let mut row_buf = Vec::new();
        for_each_active_row(in_mask, validity, self.num_rows, |r| {
            if row_len(row_out_offsets, r) != nlen {
                return;
            }
            if nlen == 0 {
                set_bit(out_bitmap, r);
                return;
            }
            if self.with_decoded_valid_row_buf(r, &mut row_buf, |decoded| {
                ascii_eq_ignore_case(decoded, needle)
            }) {
                set_bit(out_bitmap, r);
            }
        });
    }

    /// Vectorized ASCII case-insensitive prefix filter (`ILIKE 'prefix%'`) with compressed
    /// `WholeDict`, `PrefixDict`, and `Direct + Sym` acceleration.
    pub fn filter_starts_with_ignore_ascii_case(
        &self,
        prefix_needle: &[u8],
        in_mask: Option<&[u64]>,
        out_bitmap: &mut Vec<u64>,
    ) {
        if !init_bitmap(out_bitmap, self.num_rows) || self.valid_count() == 0 {
            return;
        }
        let validity = self.validity.as_deref();
        if prefix_needle.is_empty() {
            fill_active_bits(out_bitmap, in_mask, validity, self.num_rows);
            return;
        }
        if let BlockData::WholeDict { anchors, ids, .. } = &self.data {
            broadcast_whole_dict_hits(
                anchors,
                ids,
                self.num_rows,
                in_mask,
                validity,
                out_bitmap,
                |s| ascii_starts_with_ignore_case(s, prefix_needle),
            );
            return;
        }
        let BlockData::Framed {
            prefix,
            row_out_offsets,
            residuals,
        } = &self.data
        else {
            unreachable!()
        };
        let plen = prefix_needle.len();
        if prefix.is_none()
            && let ResidualData::Sym {
                dict,
                offsets,
                payload,
            } = residuals
        {
            let verdicts = dict.build_prefix_ignore_ascii_case_verdicts(prefix_needle);
            scan_sym_verdicts(
                dict,
                &verdicts,
                offsets,
                payload,
                self.num_rows,
                in_mask,
                validity,
                false,
                out_bitmap,
                |r| (row_len(row_out_offsets, r) < plen).then_some(false),
                |ts, te| {
                    sym_early_exit_starts_with_ignore_ascii_case(
                        dict,
                        payload,
                        ts,
                        te,
                        prefix_needle,
                    )
                },
            );
            return;
        }
        self.filter_predicate(
            |row| ascii_starts_with_ignore_case(row, prefix_needle),
            in_mask,
            out_bitmap,
        );
    }

    /// Vectorized ASCII case-insensitive suffix filter (`ILIKE '%suffix'`) with compressed
    /// `WholeDict` and `Direct + Sym` backward-token acceleration.
    pub fn filter_ends_with_ignore_ascii_case(
        &self,
        suffix_needle: &[u8],
        in_mask: Option<&[u64]>,
        out_bitmap: &mut Vec<u64>,
    ) {
        if !init_bitmap(out_bitmap, self.num_rows) || self.valid_count() == 0 {
            return;
        }
        let validity = self.validity.as_deref();
        if suffix_needle.is_empty() {
            fill_active_bits(out_bitmap, in_mask, validity, self.num_rows);
            return;
        }
        if let BlockData::WholeDict { anchors, ids, .. } = &self.data {
            broadcast_whole_dict_hits(
                anchors,
                ids,
                self.num_rows,
                in_mask,
                validity,
                out_bitmap,
                |s| ascii_ends_with_ignore_case(s, suffix_needle),
            );
            return;
        }
        let BlockData::Framed {
            prefix,
            row_out_offsets,
            residuals,
        } = &self.data
        else {
            unreachable!()
        };
        let slen = suffix_needle.len();
        if prefix.is_none()
            && let ResidualData::Sym {
                dict,
                offsets,
                payload,
            } = residuals
        {
            let verdicts = dict.build_suffix_ignore_ascii_case_verdicts(suffix_needle);
            scan_sym_verdicts(
                dict,
                &verdicts,
                offsets,
                payload,
                self.num_rows,
                in_mask,
                validity,
                true,
                out_bitmap,
                |r| (row_len(row_out_offsets, r) < slen).then_some(false),
                |ts, te| {
                    sym_early_exit_ends_with_ignore_ascii_case(dict, payload, ts, te, suffix_needle)
                },
            );
            return;
        }
        self.filter_predicate(
            |row| ascii_ends_with_ignore_case(row, suffix_needle),
            in_mask,
            out_bitmap,
        );
    }

    /// Vectorized ASCII case-insensitive substring filter (`ILIKE '%needle%'`) with compressed
    /// `WholeDict` and `Direct + Sym` Shift-And NFA acceleration.
    pub fn filter_contains_ignore_ascii_case(
        &self,
        needle: &[u8],
        in_mask: Option<&[u64]>,
        out_bitmap: &mut Vec<u64>,
    ) {
        if !init_bitmap(out_bitmap, self.num_rows) || self.valid_count() == 0 {
            return;
        }
        let validity = self.validity.as_deref();
        if needle.is_empty() {
            fill_active_bits(out_bitmap, in_mask, validity, self.num_rows);
            return;
        }
        if let BlockData::WholeDict { anchors, ids, .. } = &self.data {
            broadcast_whole_dict_hits(
                anchors,
                ids,
                self.num_rows,
                in_mask,
                validity,
                out_bitmap,
                |s| ascii_contains_ignore_case(s, needle),
            );
            return;
        }
        if let BlockData::Framed {
            prefix: None,
            row_out_offsets,
            residuals:
                ResidualData::Sym {
                    dict,
                    offsets,
                    payload,
                },
        } = &self.data
        {
            let nfa = dict.build_nfa_filter_ignore_ascii_case(needle);
            filter_contains_direct_sym_ignore_ascii_case(
                dict,
                &nfa,
                row_out_offsets,
                offsets,
                payload,
                self.num_rows,
                needle,
                in_mask,
                validity,
                out_bitmap,
            );
            return;
        }
        self.filter_predicate(
            |row| ascii_contains_ignore_case(row, needle),
            in_mask,
            out_bitmap,
        );
    }

    /// Vectorized comparison filter evaluated under a caller-supplied [`Collation`] (e.g.
    /// [`BinaryCollation`](super::super::BinaryCollation),
    /// [`AsciiCaseInsensitiveCollation`](super::super::AsciiCaseInsensitiveCollation), or a
    /// locale-aware ICU/SQL collation).
    ///
    /// On `WholeDict`, evaluates the collation **once per distinct dictionary entry** and
    /// broadcasts across all rows. Respects `in_mask` and SQL three-valued `NULL` semantics.
    pub fn filter_with_collation<C: Collation>(
        &self,
        op: CompareOp,
        bound: &[u8],
        collation: &C,
        in_mask: Option<&[u64]>,
        out_bitmap: &mut Vec<u64>,
    ) {
        self.filter_predicate(
            |row| match op {
                CompareOp::Eq => collation.eq(row, bound),
                CompareOp::Ne => !collation.eq(row, bound),
                _ => op.matches(collation.compare(row, bound)),
            },
            in_mask,
            out_bitmap,
        );
    }

    /// Evaluate an arbitrary predicate `pred(&[u8]) -> bool` over all active non-null rows with
    /// `WholeDict` dictionary-level evaluation and `Direct + Raw` zero-copy slicing.
    pub fn filter_predicate<F>(
        &self,
        mut pred: F,
        in_mask: Option<&[u64]>,
        out_bitmap: &mut Vec<u64>,
    ) where
        F: FnMut(&[u8]) -> bool,
    {
        if !init_bitmap(out_bitmap, self.num_rows) || self.valid_count() == 0 {
            return;
        }
        let validity = self.validity.as_deref();
        match &self.data {
            BlockData::WholeDict { anchors, ids, .. } => {
                broadcast_whole_dict_hits(
                    anchors,
                    ids,
                    self.num_rows,
                    in_mask,
                    validity,
                    out_bitmap,
                    pred,
                );
            }
            BlockData::Framed {
                prefix: None,
                row_out_offsets,
                residuals: ResidualData::Raw { offsets, payload },
            } => {
                let offs_ref = offsets.as_deref();
                for_each_active_row(in_mask, validity, self.num_rows, |r| {
                    let (ps, pe) = raw_row_span(offs_ref, row_out_offsets, r);
                    if pred(&payload[ps..pe]) {
                        set_bit(out_bitmap, r);
                    }
                });
            }
            BlockData::Framed {
                row_out_offsets, ..
            } => {
                let mut row_buf = Vec::new();
                for_each_active_row(in_mask, validity, self.num_rows, |r| {
                    let rlen = row_len(row_out_offsets, r);
                    if rlen == 0 {
                        if pred(b"") {
                            set_bit(out_bitmap, r);
                        }
                        return;
                    }
                    if self.with_decoded_valid_row_buf(r, &mut row_buf, |decoded| pred(decoded)) {
                        set_bit(out_bitmap, r);
                    }
                });
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_eq_direct_packed(
    row_out_offsets: &[u32],
    offsets: &[u32],
    payload: &[u8],
    exceptions: Option<&RadixExceptions>,
    needle: &[u8],
    packed: Option<&[u8]>,
    num_rows: usize,
    in_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    out_bitmap: &mut [u64],
) {
    if let Some(packed) = packed {
        let nlen = needle.len();
        if nlen == 0 {
            for_each_active_row(in_mask, validity, num_rows, |r| {
                if row_len(row_out_offsets, r) == 0 {
                    set_bit(out_bitmap, r);
                }
            });
        } else {
            for_each_active_row(in_mask, validity, num_rows, |r| {
                let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                if row_len(row_out_offsets, r) == nlen && ps < pe && &payload[ps..pe] == packed {
                    set_bit(out_bitmap, r);
                }
            });
        }
    }
    patch_filter_exceptions(exceptions, in_mask, validity, out_bitmap, |raw| {
        raw == needle
    });
}

#[allow(clippy::too_many_arguments)]
fn filter_starts_with_direct_skeleton(
    alpha: &Alpha16,
    skeleton: &SkeletonTemplate,
    offsets: Option<&[u32]>,
    payload: &[u8],
    exceptions: Option<&RadixExceptions>,
    row_out_offsets: &[u32],
    prefix_needle: &[u8],
    num_rows: usize,
    in_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    out_bitmap: &mut [u64],
) {
    let plen = prefix_needle.len();
    let tlen = usize::from(skeleton.total_len);
    let normal_ok = plen <= tlen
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
        let skel_plen = usize::from(skeleton.var_len).div_ceil(2);
        let mut row_buf = [0u8; 64];
        dispatch!(Level::new(), simd => {
            let regs = NibbleSimdRegs::load(simd, alpha);
            let skel_regs = SkeletonSimdRegs::load(simd, skeleton);
            for_each_active_row(in_mask, validity, num_rows, |r| {
                let (ps, pe) = skel_row_span(offsets, skel_plen, r);
                if ps == pe {
                    if skel_plen == 0
                        && row_len(row_out_offsets, r) == tlen
                        && exceptions.and_then(|e| e.get(r)).is_none()
                    {
                        set_bit(out_bitmap, r);
                    }
                    return;
                }
                if first_is_var && (payload[ps] & 0x0F) != nib0 {
                    return;
                }
                skeleton.decode_row_simd(simd, &payload[ps..], regs, skel_regs, alpha, &mut row_buf);
                if row_buf[..plen] == *prefix_needle {
                    set_bit(out_bitmap, r);
                }
            });
        });
    }
    patch_filter_exceptions(exceptions, in_mask, validity, out_bitmap, |raw| {
        raw.starts_with(prefix_needle)
    });
}

fn filter_ends_with_direct(
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    suffix_needle: &[u8],
    num_rows: usize,
    in_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    out_bitmap: &mut [u64],
) -> bool {
    let slen = suffix_needle.len();
    match residuals {
        ResidualData::Empty => true,
        ResidualData::Raw { offsets, payload } => {
            let offs_ref = offsets.as_deref();
            for_each_active_row(in_mask, validity, num_rows, |r| {
                let (ps, pe) = raw_row_span(offs_ref, row_out_offsets, r);
                if payload[ps..pe].ends_with(suffix_needle) {
                    set_bit(out_bitmap, r);
                }
            });
            true
        }
        ResidualData::Sym {
            dict,
            offsets,
            payload,
        } => {
            let verdicts = dict.build_suffix_verdicts(suffix_needle);
            scan_sym_verdicts(
                dict,
                &verdicts,
                offsets,
                payload,
                num_rows,
                in_mask,
                validity,
                true,
                out_bitmap,
                |r| (row_len(row_out_offsets, r) < slen).then_some(false),
                |ts, te| sym_early_exit_ends_with(dict, payload, ts, te, suffix_needle),
            );
            true
        }
        ResidualData::Nibble16 {
            alpha, exceptions, ..
        } if !alpha.covers(suffix_needle) => {
            patch_filter_exceptions(
                exceptions.as_deref(),
                in_mask,
                validity,
                out_bitmap,
                |raw| raw.ends_with(suffix_needle),
            );
            true
        }
        ResidualData::Radix64 {
            alpha, exceptions, ..
        } if !alpha.covers(suffix_needle) => {
            patch_filter_exceptions(
                exceptions.as_deref(),
                in_mask,
                validity,
                out_bitmap,
                |raw| raw.ends_with(suffix_needle),
            );
            true
        }
        ResidualData::SkeletonNibble16 {
            alpha,
            skeleton,
            offsets,
            payload,
            exceptions,
        } => {
            let tlen = usize::from(skeleton.total_len);
            let normal_ok = slen <= tlen && {
                let start = tlen - slen;
                (0..slen).all(|j| {
                    let pos = start + j;
                    if ((skeleton.const_mask >> pos) & 1) != 0 {
                        skeleton.template_bytes[pos] == suffix_needle[j]
                    } else {
                        alpha.inv[usize::from(suffix_needle[j])] != 255
                    }
                })
            };
            if normal_ok {
                let skel_plen = usize::from(skeleton.var_len).div_ceil(2);
                let offs_ref = offsets.as_deref();
                let mut row_buf = [0u8; 64];
                dispatch!(Level::new(), simd => {
                    let regs = NibbleSimdRegs::load(simd, alpha);
                    let skel_regs = SkeletonSimdRegs::load(simd, skeleton);
                    for_each_active_row(in_mask, validity, num_rows, |r| {
                        let (ps, pe) = skel_row_span(offs_ref, skel_plen, r);
                        if ps == pe {
                            if skel_plen == 0
                                && row_len(row_out_offsets, r) == tlen
                                && exceptions.as_deref().and_then(|e| e.get(r)).is_none()
                            {
                                set_bit(out_bitmap, r);
                            }
                            return;
                        }
                        skeleton.decode_row_simd(
                            simd,
                            &payload[ps..],
                            regs,
                            skel_regs,
                            alpha,
                            &mut row_buf,
                        );
                        if row_buf[tlen - slen..tlen] == *suffix_needle {
                            set_bit(out_bitmap, r);
                        }
                    });
                });
            }
            patch_filter_exceptions(
                exceptions.as_deref(),
                in_mask,
                validity,
                out_bitmap,
                |raw| raw.ends_with(suffix_needle),
            );
            true
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_cmp_direct_skeleton(
    alpha: &Alpha16,
    skeleton: &SkeletonTemplate,
    offsets: Option<&[u32]>,
    payload: &[u8],
    exceptions: Option<&RadixExceptions>,
    row_out_offsets: &[u32],
    op: CompareOp,
    bound: &[u8],
    less_matches: bool,
    greater_matches: bool,
    num_rows: usize,
    in_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    out_bitmap: &mut [u64],
) {
    let b0 = bound[0];
    let first_const = (skeleton.const_mask & 1) != 0;
    let const_b0 = skeleton.template_bytes[0];
    if first_const && const_b0 != b0 {
        if op.matches(const_b0.cmp(&b0)) {
            fill_active_bits(out_bitmap, in_mask, validity, num_rows);
            if let Some(ex) = exceptions {
                for (r, raw) in ex.iter() {
                    if is_row_active(in_mask, validity, r) && !op.matches(raw.cmp(bound)) {
                        clear_bit(out_bitmap, r);
                    }
                }
            }
        } else {
            patch_filter_exceptions(exceptions, in_mask, validity, out_bitmap, |raw| {
                op.matches(raw.cmp(bound))
            });
        }
        return;
    }
    let mut row_buf = [0u8; 64];
    let tlen = usize::from(skeleton.total_len);
    let skel_plen = usize::from(skeleton.var_len).div_ceil(2);
    dispatch!(Level::new(), simd => {
        let regs = NibbleSimdRegs::load(simd, alpha);
        let skel_regs = SkeletonSimdRegs::load(simd, skeleton);
        for_each_active_row(in_mask, validity, num_rows, |r| {
            let (ps, pe) = skel_row_span(offsets, skel_plen, r);
            if ps == pe {
                if skel_plen == 0
                    && row_len(row_out_offsets, r) == tlen
                    && exceptions.and_then(|e| e.get(r)).is_none()
                    && op.matches(skeleton.template_bytes[..tlen].cmp(bound))
                {
                    set_bit(out_bitmap, r);
                }
                return;
            }
            let first = if first_const {
                const_b0
            } else {
                alpha.alpha[usize::from(payload[ps] & 0x0F)]
            };
            let matched = match first.cmp(&b0) {
                Ordering::Less => less_matches,
                Ordering::Greater => greater_matches,
                Ordering::Equal => {
                    skeleton.decode_row_simd(
                        simd,
                        &payload[ps..],
                        regs,
                        skel_regs,
                        alpha,
                        &mut row_buf,
                    );
                    op.matches(row_buf[..tlen].cmp(bound))
                }
            };
            if matched {
                set_bit(out_bitmap, r);
            }
        });
    });
    patch_filter_exceptions(exceptions, in_mask, validity, out_bitmap, |raw| {
        op.matches(raw.cmp(bound))
    });
}

fn filter_contains_direct(
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    needle: &[u8],
    num_rows: usize,
    in_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    out_bitmap: &mut [u64],
) {
    let nlen = needle.len();
    match residuals {
        ResidualData::Empty => {}
        ResidualData::Raw { offsets, payload } => {
            let offs_ref = offsets.as_deref();
            for_each_active_row(in_mask, validity, num_rows, |r| {
                if row_len(row_out_offsets, r) >= nlen {
                    let (ps, pe) = raw_row_span(offs_ref, row_out_offsets, r);
                    if slice_contains(&payload[ps..pe], needle) {
                        set_bit(out_bitmap, r);
                    }
                }
            });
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
                row_out_offsets,
                offsets,
                payload,
                num_rows,
                needle,
                in_mask,
                validity,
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
                    for_each_active_row(in_mask, validity, num_rows, |r| {
                        let rlen = row_len(row_out_offsets, r);
                        let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                        if rlen < nlen || ps == pe {
                            return;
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
                    });
                });
            }
            patch_filter_exceptions(
                exceptions.as_deref(),
                in_mask,
                validity,
                out_bitmap,
                |raw| slice_contains(raw, needle),
            );
        }
        ResidualData::Radix64 {
            alpha,
            offsets,
            payload,
            exceptions,
        } => filter_contains_direct_radix64(
            alpha,
            offsets,
            payload,
            exceptions.as_deref(),
            row_out_offsets,
            needle,
            num_rows,
            in_mask,
            validity,
            out_bitmap,
        ),
        ResidualData::SkeletonNibble16 {
            alpha,
            skeleton,
            offsets,
            payload,
            exceptions,
        } => {
            filter_contains_direct_skeleton(
                alpha,
                skeleton,
                offsets.as_deref(),
                payload,
                exceptions.as_deref(),
                row_out_offsets,
                needle,
                num_rows,
                in_mask,
                validity,
                out_bitmap,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_contains_direct_skeleton(
    alpha: &Alpha16,
    skeleton: &SkeletonTemplate,
    offsets: Option<&[u32]>,
    payload: &[u8],
    exceptions: Option<&RadixExceptions>,
    row_out_offsets: &[u32],
    needle: &[u8],
    num_rows: usize,
    in_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    out_bitmap: &mut [u64],
) {
    let nlen = needle.len();
    let tlen = usize::from(skeleton.total_len);
    let possible = nlen <= tlen
        && needle
            .iter()
            .all(|&b| alpha.inv[usize::from(b)] != 255 || skeleton.has_const_byte(b));
    if possible {
        let has_delim = needle.iter().any(|&b| skeleton.has_const_byte(b));
        let nib_ok = alpha.covers(needle);
        let mut row_buf = [0u8; 64];
        let vlen = usize::from(skeleton.var_len);
        let skel_plen = vlen.div_ceil(2);
        dispatch!(Level::new(), simd => {
            let regs = NibbleSimdRegs::load(simd, alpha);
            let skel_regs = SkeletonSimdRegs::load(simd, skeleton);
            let pat = NibbleNeedleSimd::prepare(simd, needle, alpha, nib_ok);
            for_each_active_row(in_mask, validity, num_rows, |r| {
                let (ps, pe) = skel_row_span(offsets, skel_plen, r);
                if ps == pe {
                    if skel_plen == 0
                        && row_len(row_out_offsets, r) == tlen
                        && exceptions.and_then(|e| e.get(r)).is_none()
                        && slice_contains(&skeleton.template_bytes[..tlen], needle)
                    {
                        set_bit(out_bitmap, r);
                    }
                    return;
                }
                if !has_delim
                    && nib_ok
                    && !nibble16_compressed_contains_simd(
                        simd,
                        &payload[ps..pe],
                        vlen,
                        needle,
                        alpha,
                        pat,
                    )
                {
                    return;
                }
                skeleton.decode_row_simd(
                    simd,
                    &payload[ps..],
                    regs,
                    skel_regs,
                    alpha,
                    &mut row_buf,
                );
                if slice_contains(&row_buf[..tlen], needle) {
                    set_bit(out_bitmap, r);
                }
            });
        });
    }
    patch_filter_exceptions(exceptions, in_mask, validity, out_bitmap, |raw| {
        slice_contains(raw, needle)
    });
}

fn filter_eq_whole_dict(
    anchors: &AnchorTable,
    ids: &MiniBlockIds,
    num_rows: usize,
    needle: &[u8],
    in_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    out_bitmap: &mut [u64],
) {
    let Some(tid) = (0..anchors.count())
        .find(|&i| anchors.slice(i) == needle)
        .map(|i| i as u32)
    else {
        return;
    };
    let masked = in_mask.is_some() || validity.is_some();
    if ids.bit_width() == 8 {
        let t8 = tid as u8;
        dispatch!(Level::new(), simd => {
            let vt = u8x16::splat(simd, t8);
            for (g, out_w) in out_bitmap.iter_mut().enumerate().take(ids.group_count()) {
                let count = (num_rows - g * 64).min(64);
                let act = if masked {
                    let a = active_word(in_mask, validity, g, num_rows);
                    if a == 0 {
                        continue;
                    }
                    a
                } else {
                    word_tail_mask(count)
                };
                match ids.group_kind(g) {
                    GroupKind::Constant(c) if c == tid => {
                        *out_w = act;
                    }
                    GroupKind::Constant(_) => {}
                    GroupKind::Packed if count == 64 => {
                        let d = ids.packed_u8_group(g, 64);
                        let m0 = u64::from(u8x16::from_slice(simd, &d[0..16]).simd_eq(vt).to_bitmask() as u16);
                        let m1 = u64::from(u8x16::from_slice(simd, &d[16..32]).simd_eq(vt).to_bitmask() as u16);
                        let m2 = u64::from(u8x16::from_slice(simd, &d[32..48]).simd_eq(vt).to_bitmask() as u16);
                        let m3 = u64::from(u8x16::from_slice(simd, &d[48..64]).simd_eq(vt).to_bitmask() as u16);
                        *out_w = (m0 | (m1 << 16) | (m2 << 32) | (m3 << 48)) & act;
                    }
                    GroupKind::Packed => {
                        let mut bits = 0u64;
                        for (lane, &b) in ids.packed_u8_group(g, count).iter().enumerate() {
                            if b == t8 {
                                bits |= 1u64 << lane;
                            }
                        }
                        *out_w = bits & act;
                    }
                }
            }
        });
        return;
    }
    let mut grp_ids = [0u32; 64];
    for (g, out_w) in out_bitmap.iter_mut().enumerate().take(ids.group_count()) {
        let count = (num_rows - g * 64).min(64);
        let act = if masked {
            let a = active_word(in_mask, validity, g, num_rows);
            if a == 0 {
                continue;
            }
            a
        } else {
            word_tail_mask(count)
        };
        match ids.group_kind(g) {
            GroupKind::Constant(c) if c == tid => {
                *out_w = act;
            }
            GroupKind::Constant(_) => {}
            GroupKind::Packed => {
                ids.unpack_group(g, count, &mut grp_ids);
                let mut bits = 0u64;
                for (lane, &id) in grp_ids.iter().take(count).enumerate() {
                    if id == tid {
                        bits |= 1u64 << lane;
                    }
                }
                *out_w = bits & act;
            }
        }
    }
}

/// Evaluate `pred` once per distinct `WholeDict` anchor and broadcast to all 64-row groups,
/// masking with `in_mask` and `validity`.
fn broadcast_whole_dict_hits(
    anchors: &AnchorTable,
    ids: &MiniBlockIds,
    num_rows: usize,
    in_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    out_bitmap: &mut [u64],
    mut pred: impl FnMut(&[u8]) -> bool,
) {
    let mut hit = vec![false; anchors.count()];
    for (i, slot) in hit.iter_mut().enumerate() {
        *slot = pred(anchors.slice(i));
    }
    let masked = in_mask.is_some() || validity.is_some();
    let mut grp_ids = [0u32; 64];
    for (g, out_w) in out_bitmap.iter_mut().enumerate().take(ids.group_count()) {
        let count = (num_rows - g * 64).min(64);
        let act = if masked {
            let a = active_word(in_mask, validity, g, num_rows);
            if a == 0 {
                continue;
            }
            a
        } else {
            word_tail_mask(count)
        };
        match ids.group_kind(g) {
            GroupKind::Constant(c) => {
                if hit[c as usize] {
                    *out_w = act;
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
                *out_w = bits & act;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_eq_direct_skeleton(
    alpha: &Alpha16,
    skeleton: &SkeletonTemplate,
    offsets: Option<&[u32]>,
    payload: &[u8],
    exceptions: Option<&RadixExceptions>,
    row_out_offsets: &[u32],
    needle: &[u8],
    num_rows: usize,
    in_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    out_bitmap: &mut [u64],
) {
    if skeleton.matches_row(needle, alpha) {
        let skel_plen = usize::from(skeleton.var_len).div_ceil(2);
        let tlen = usize::from(skeleton.total_len);
        let mut packed = Vec::with_capacity(skel_plen);
        skeleton.encode(needle, alpha, &mut packed);
        for_each_active_row(in_mask, validity, num_rows, |r| {
            let (ps, pe) = skel_row_span(offsets, skel_plen, r);
            if ps < pe {
                if &payload[ps..pe] == packed.as_slice() {
                    set_bit(out_bitmap, r);
                }
            } else if skel_plen == 0
                && row_len(row_out_offsets, r) == tlen
                && exceptions.and_then(|e| e.get(r)).is_none()
            {
                set_bit(out_bitmap, r);
            }
        });
    }
    patch_filter_exceptions(exceptions, in_mask, validity, out_bitmap, |raw| {
        raw == needle
    });
}

#[allow(clippy::too_many_arguments)]
fn filter_contains_direct_radix64(
    alpha: &Alpha64,
    offsets: &[u32],
    payload: &[u8],
    exceptions: Option<&RadixExceptions>,
    row_out_offsets: &[u32],
    needle: &[u8],
    num_rows: usize,
    in_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    out_bitmap: &mut [u64],
) {
    let nlen = needle.len();
    if alpha.covers(needle) {
        let mut heap_buf = Vec::new();
        let mut stack_buf = [0u8; STACK_ROW_CAP];
        dispatch!(Level::new(), simd => {
            let regs = Radix64SimdRegs::load(simd, alpha);
            for_each_active_row(in_mask, validity, num_rows, |r| {
                let rlen = row_len(row_out_offsets, r);
                let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                if rlen < nlen || ps == pe {
                    return;
                }
                let dst: &mut [u8] = if rlen <= STACK_ROW_MAX {
                    &mut stack_buf
                } else {
                    let needed = rlen.saturating_add(DECODE_BUFFER_PADDING);
                    if heap_buf.len() < needed {
                        heap_buf.resize(needed, 0);
                    }
                    &mut heap_buf
                };
                decode_radix64_simd(
                    simd,
                    &payload[ps..],
                    pe - ps,
                    rlen,
                    regs,
                    alpha,
                    dst,
                );
                if slice_contains(&dst[..rlen], needle) {
                    set_bit(out_bitmap, r);
                }
            });
        });
    }
    patch_filter_exceptions(exceptions, in_mask, validity, out_bitmap, |raw| {
        slice_contains(raw, needle)
    });
}

#[cfg(test)]
mod tests {
    use std::sync::OnceLock;

    use super::*;

    fn build_anchor_table(n: usize) -> AnchorTable {
        let mut data = Vec::with_capacity(n * 8 + 64);
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0);
        let mut max_len = 0usize;
        for i in 0..n {
            let s = format!("v{i}");
            max_len = max_len.max(s.len());
            data.extend_from_slice(s.as_bytes());
            offsets.push(data.len() as u32);
        }
        data.resize(data.len() + 64, 0);
        AnchorTable {
            data,
            offsets,
            hashes: OnceLock::new(),
            wire_compressed: None,
            max_len,
        }
    }

    #[test]
    fn filter_eq_whole_dict_covers_bit_widths_0_through_16() {
        for bw in 0u8..=16 {
            let distinct = if bw == 0 {
                1usize
            } else {
                (1usize << (bw - 1)) + 1
            };
            let anchors = build_anchor_table(distinct);
            let last = (distinct - 1) as u32;
            let mid = (distinct / 2) as u32;

            // 165 rows: group 0 constant (64 rows), group 1 packed (64 rows), group 2 partial (37 rows).
            let mut row_ids = Vec::with_capacity(165);
            row_ids.extend(std::iter::repeat_n(0u32, 64));
            for i in 0..101usize {
                let id = match i % 5 {
                    0 => 0,
                    1 => last,
                    2 => mid,
                    _ => (i as u32) % (distinct as u32),
                };
                row_ids.push(id);
            }
            let ids = MiniBlockIds::encode(&row_ids, distinct).unwrap();
            assert_eq!(
                ids.bit_width(),
                bw,
                "unexpected bit_width for distinct={distinct}"
            );

            let mut bm = Vec::new();
            for probe in [
                b"v0".to_vec(),
                format!("v{mid}").into_bytes(),
                format!("v{last}").into_bytes(),
                b"__absent__".to_vec(),
            ] {
                init_bitmap(&mut bm, row_ids.len());
                filter_eq_whole_dict(&anchors, &ids, row_ids.len(), &probe, None, None, &mut bm);
                for (r, &id) in row_ids.iter().enumerate() {
                    let want = anchors.slice(id as usize) == probe.as_slice();
                    let got = ((bm[r / 64] >> (r % 64)) & 1) != 0;
                    assert_eq!(got, want, "bw={bw} row={r} probe={probe:?}");
                }
                let used = row_ids.len() % 64;
                if used != 0 {
                    assert_eq!(bm[bm.len() - 1] >> used, 0, "bw={bw} dirty tail bits");
                }
            }
        }
    }
}
