//! Vectorized compressed-domain bitmap filters (`filter_eq`, `filter_starts_with`, `filter_lt`,
//! `filter_contains`).

use std::cmp::Ordering;

use fearless_simd::{Level, dispatch, prelude::*, u8x16};

use super::super::{
    AnchorTable, BlockData, FrseBlock, PrefixIndex, ResidualData, raw_row_span, row_len,
    skel_row_span,
};
use crate::codecs::mini_block::{GroupKind, MiniBlockIds};
use crate::codecs::radix::{
    NibbleNeedleSimd, NibbleSimdRegs, Radix64SimdRegs, RadixExceptions, SkeletonSimdRegs,
    decode_radix64_simd, nibble16_compressed_contains_simd,
};
use crate::codecs::sym::{
    SymWidth, Verdict, filter_contains_direct_sym, scan_sym_verdicts, sym_early_exit_cmp,
    sym_early_exit_eq, sym_early_exit_starts_with,
};
use crate::util::bitmap::{clear_bit, init_bitmap, set_all_bits, set_bit};
use crate::util::bytes::{find_substring_pos, lcp_len, slice_contains};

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
            row_out_offsets,
            residuals,
        } = &self.data
        else {
            unreachable!()
        };
        let nlen = needle.len();
        if let Some(p) = prefix {
            if let PrefixIndex::Dict { row_anchors } = &p.index {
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
                for (r, &aid) in row_anchors.iter().enumerate() {
                    match anc_verdict[usize::from(aid)] {
                        Verdict::Reject => {}
                        Verdict::Accept => {
                            if row_len(row_out_offsets, r) == nlen {
                                set_bit(out_bitmap, r);
                            }
                        }
                        Verdict::Undecided => {
                            if row_len(row_out_offsets, r) == nlen && self.eq(r, needle) {
                                set_bit(out_bitmap, r);
                            }
                        }
                    }
                }
                return;
            }
        } else {
            match residuals {
                ResidualData::Sym {
                    dict,
                    offsets,
                    payload,
                } => {
                    if nlen == 0 {
                        for r in 0..self.num_rows {
                            if row_len(row_out_offsets, r) == 0 {
                                set_bit(out_bitmap, r);
                            }
                        }
                        return;
                    }
                    let verdicts = dict.build_eq_verdicts(needle);
                    if verdicts[..dict.n_syms]
                        .iter()
                        .all(|&v| v == Verdict::Reject)
                    {
                        return;
                    }
                    scan_sym_verdicts(
                        dict,
                        &verdicts,
                        offsets,
                        payload,
                        self.num_rows,
                        out_bitmap,
                        |r| (row_len(row_out_offsets, r) != nlen).then_some(false),
                        |ts, te| sym_early_exit_eq(dict, payload, ts, te, needle),
                    );
                    return;
                }
                ResidualData::SkeletonNibble16 {
                    alpha,
                    skeleton,
                    offsets,
                    payload,
                    exceptions,
                } => {
                    if skeleton.matches_row(needle, alpha) {
                        let skel_plen = usize::from(skeleton.var_len).div_ceil(2);
                        let mut packed = Vec::with_capacity(skel_plen);
                        skeleton.encode(needle, alpha, &mut packed);
                        let offs_ref = offsets.as_deref();
                        for r in 0..self.num_rows {
                            let (ps, pe) = skel_row_span(offs_ref, skel_plen, r);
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
                        if nlen == 0 {
                            for r in 0..self.num_rows {
                                if row_len(row_out_offsets, r) == 0 {
                                    set_bit(out_bitmap, r);
                                }
                            }
                        } else {
                            let mut packed = Vec::with_capacity(nlen.div_ceil(2));
                            alpha.encode(needle, &mut packed);
                            for r in 0..self.num_rows {
                                let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                                if row_len(row_out_offsets, r) == nlen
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
                        if nlen == 0 {
                            for r in 0..self.num_rows {
                                if row_len(row_out_offsets, r) == 0 {
                                    set_bit(out_bitmap, r);
                                }
                            }
                        } else {
                            let mut packed =
                                Vec::with_capacity(((nlen as u64) * 6).div_ceil(8) as usize);
                            alpha.encode(needle, &mut packed);
                            for r in 0..self.num_rows {
                                let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                                if row_len(row_out_offsets, r) == nlen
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
        for r in 0..self.num_rows {
            if row_len(row_out_offsets, r) == nlen && self.eq(r, needle) {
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
            row_out_offsets,
            residuals,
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
                    let plen = prefix_needle.len();
                    for (r, &aid) in row_anchors.iter().enumerate() {
                        match anc_verdict[usize::from(aid)] {
                            Verdict::Reject => {}
                            Verdict::Accept => set_bit(out_bitmap, r),
                            Verdict::Undecided => {
                                if row_len(row_out_offsets, r) >= plen
                                    && self.starts_with(r, prefix_needle)
                                {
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
                let offs_ref = offsets.as_deref();
                for r in 0..self.num_rows {
                    let (ps, pe) = raw_row_span(offs_ref, row_out_offsets, r);
                    if payload[ps..pe].starts_with(prefix_needle) {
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
                let plen = prefix_needle.len();
                scan_sym_verdicts(
                    dict,
                    &verdicts,
                    offsets,
                    payload,
                    self.num_rows,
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
                    let plen = prefix_needle.len();
                    let nib0 = alpha.inv[usize::from(prefix_needle[0])];
                    let mut nib_pref = Vec::with_capacity(plen.div_ceil(2));
                    alpha.encode(prefix_needle, &mut nib_pref);
                    let full = plen / 2;
                    for r in 0..self.num_rows {
                        let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                        if row_len(row_out_offsets, r) < plen || ps == pe {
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
                    let mut r64_pref = Vec::with_capacity(((plen as u64) * 6).div_ceil(8) as usize);
                    alpha.encode(prefix_needle, &mut r64_pref);
                    for r in 0..self.num_rows {
                        let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                        if row_len(row_out_offsets, r) < plen || ps == pe {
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
                    let skel_plen = usize::from(skeleton.var_len).div_ceil(2);
                    let offs_ref = offsets.as_deref();
                    let mut row_buf = [0u8; 64];
                    dispatch!(Level::new(), simd => {
                        let regs = NibbleSimdRegs::load(simd, alpha);
                        let skel_regs = SkeletonSimdRegs::load(simd, skeleton);
                        for r in 0..self.num_rows {
                            let (ps, pe) = skel_row_span(offs_ref, skel_plen, r);
                            if ps == pe {
                                continue;
                            }
                            if first_is_var && (payload[ps] & 0x0F) != nib0 {
                                continue;
                            }
                            skeleton.decode_row_simd(
                                simd,
                                &payload[ps..],
                                regs,
                                skel_regs,
                                alpha,
                                &mut row_buf,
                            );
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
            row_out_offsets,
            residuals,
        } = &self.data
        else {
            unreachable!()
        };
        if let Some(p) = prefix {
            match &p.index {
                PrefixIndex::Stride8 { prefix_lens } => {
                    for g in 0..p.anchors.count() {
                        let anc = p.anchors.slice(g);
                        let anc_lcp = lcp_len(anc, bound);
                        let (decided_min_plen, decided_lt) = if anc_lcp == bound.len() {
                            (bound.len(), false)
                        } else if anc_lcp < anc.len() {
                            (anc_lcp + 1, anc[anc_lcp] < bound[anc_lcp])
                        } else {
                            (usize::MAX, false)
                        };
                        let base = g * 8;
                        let end = (base + 8).min(self.num_rows);
                        for (offset, &pl) in prefix_lens[base..end].iter().enumerate() {
                            let r = base + offset;
                            let plen = usize::from(pl);
                            if plen >= decided_min_plen {
                                if decided_lt {
                                    set_bit(out_bitmap, r);
                                }
                            } else if row_len(row_out_offsets, r) == plen || self.lt(r, bound) {
                                set_bit(out_bitmap, r);
                            }
                        }
                    }
                }
                PrefixIndex::Dict { row_anchors } => {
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
                }
            }
            return;
        }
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
                    |r| (row_len(row_out_offsets, r) == 0).then_some(true),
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
                    if row_len(row_out_offsets, r) == 0 {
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
                    if row_len(row_out_offsets, r) == 0 {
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
                    patch_filter_exceptions(exceptions.as_deref(), out_bitmap, |raw| raw < bound);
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
                let skel_plen = usize::from(skeleton.var_len).div_ceil(2);
                let offs_ref = offsets.as_deref();
                dispatch!(Level::new(), simd => {
                    let regs = NibbleSimdRegs::load(simd, alpha);
                    let skel_regs = SkeletonSimdRegs::load(simd, skeleton);
                    for r in 0..self.num_rows {
                        let (ps, pe) = skel_row_span(offs_ref, skel_plen, r);
                        if ps == pe {
                            continue;
                        }
                        let first = if first_const {
                            const_b0
                        } else {
                            alpha.alpha[usize::from(payload[ps] & 0x0F)]
                        };
                        if first < b0 {
                            set_bit(out_bitmap, r);
                        } else if first == b0 {
                            skeleton.decode_row_simd(
                                simd,
                                &payload[ps..],
                                regs,
                                skel_regs,
                                alpha,
                                &mut row_buf,
                            );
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

        let BlockData::Framed {
            prefix,
            row_out_offsets,
            residuals,
        } = &self.data
        else {
            unreachable!()
        };
        let nlen = needle.len();

        let Some(p) = prefix else {
            match residuals {
                ResidualData::Empty => {}
                ResidualData::Raw { offsets, payload } => {
                    let offs_ref = offsets.as_deref();
                    for r in 0..self.num_rows {
                        if row_len(row_out_offsets, r) >= nlen {
                            let (ps, pe) = raw_row_span(offs_ref, row_out_offsets, r);
                            if slice_contains(&payload[ps..pe], needle) {
                                set_bit(out_bitmap, r);
                            }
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
                        row_out_offsets,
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
                                let rlen = row_len(row_out_offsets, r);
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
                                let rlen = row_len(row_out_offsets, r);
                                let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
                                if rlen < nlen || ps == pe {
                                    continue;
                                }
                                let needed = rlen.saturating_add(64);
                                if row_buf.len() < needed {
                                    row_buf.resize(needed, 0);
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
                        let skel_plen = vlen.div_ceil(2);
                        let offs_ref = offsets.as_deref();
                        dispatch!(Level::new(), simd => {
                            let regs = NibbleSimdRegs::load(simd, alpha);
                            let skel_regs = SkeletonSimdRegs::load(simd, skeleton);
                            let pat = NibbleNeedleSimd::prepare(simd, needle, alpha, nib_ok);
                            for r in 0..self.num_rows {
                                let (ps, pe) = skel_row_span(offs_ref, skel_plen, r);
                                if ps == pe {
                                    continue;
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
                                    continue;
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
            let rlen = row_len(row_out_offsets, r);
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
            let needed = rlen.saturating_add(64);
            if row_buf.len() < needed {
                row_buf.resize(needed, 0);
            }
            let len = self.decode_row_into_slice(r, &mut row_buf);
            if slice_contains(&row_buf[..len], needle) {
                set_bit(out_bitmap, r);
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
    let mut grp_ids = [0u32; 64];
    for (g, out_w) in out_bitmap.iter_mut().enumerate().take(ids.group_count()) {
        let count = (num_rows - g * 64).min(64);
        match ids.group_kind(g) {
            GroupKind::Constant(c) if c == tid => {
                *out_w = if count == 64 {
                    u64::MAX
                } else {
                    (1u64 << count) - 1
                };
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
                *out_w = bits;
            }
        }
    }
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
            let ids = MiniBlockIds::encode(&row_ids, distinct);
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
                filter_eq_whole_dict(&anchors, &ids, row_ids.len(), &probe, &mut bm);
                for (r, &id) in row_ids.iter().enumerate() {
                    let want = anchors.slice(id as usize) == probe.as_slice();
                    let got = ((bm[r / 64] >> (r % 64)) & 1) != 0;
                    assert_eq!(got, want, "bw={bw} row={r} probe={probe:?}");
                }
                // Trailing bits past num_rows in the final word must stay zero.
                let used = row_ids.len() % 64;
                if used != 0 {
                    assert_eq!(bm[bm.len() - 1] >> used, 0, "bw={bw} dirty tail bits");
                }
            }
        }
    }
}
