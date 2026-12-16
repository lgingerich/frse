use std::cmp::Ordering;
use std::ops::{Bound, ControlFlow};

use super::super::{
    GroupLens, RadixGroupBuf, RadixGroupCtx, delta16_backward_walk, radix_row_cmp_lcp,
    radix_row_lcp_case, slice_cmp_lcp,
};
use super::fallback::LenRange;
use super::{FramedScan, bytes_eq, with_query_scratch};
use crate::codecs::symbol::{
    SymbolTable, Verdict, symbol_early_exit_compare_lcp, symbol_early_exit_ends_with,
    symbol_early_exit_eq, symbol_early_exit_lcp,
};
use crate::errors::FrseError;
use crate::page::DELTA16_GROUP_SIZE;
use crate::page::layout::{ResidualLayout, SectionSpan};
use crate::util::bytes::lcp_len_case;
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::wire::PACKED_GROUP_SIZE;

// ================================================================================================
// Compressed-domain LCP-propagating `Delta16` filters (`between`, `starts_with`, `eq`, `ends_with`)
// ================================================================================================

/// Advance `(prev_ord, prev_lcp)` for one non-empty `Delta16` row (`rlen > cp_len`) against
/// `bound` using only `plen` and the compressed suffix. When `plen > prev_lcp`, the previous row's
/// ordering and LCP are inherited in `O(1)` with zero suffix reads.
#[inline(always)]
fn delta16_step_bound(
    state: &mut (Ordering, usize),
    plen: usize,
    s_len: usize,
    bound: &[u8],
    cmp_suffix: impl FnOnce(&[u8]) -> (Ordering, usize),
) -> Ordering {
    if plen > state.1 {
        return state.0;
    }
    if plen == bound.len() {
        let ord = if s_len == 0 {
            Ordering::Equal
        } else {
            Ordering::Greater
        };
        *state = (ord, bound.len());
        return ord;
    }
    let (s_ord, s_lcp) = cmp_suffix(&bound[plen..]);
    *state = (s_ord, plen + s_lcp);
    s_ord
}

/// Advance `prev_lcp` for one non-empty `Delta16` row (`rlen > cp_len`) against `target`
/// (`eq` or `starts_with`). Inherits in `O(1)` when `plen > prev_lcp` or `plen >= target.len()`.
#[inline(always)]
fn delta16_step_lcp(
    prev_lcp: &mut usize,
    plen: usize,
    target: &[u8],
    lcp_suffix: impl FnOnce(&[u8]) -> usize,
) -> usize {
    if plen > *prev_lcp {
        return *prev_lcp;
    }
    if plen >= target.len() {
        *prev_lcp = target.len();
        return target.len();
    }
    let s_lcp = lcp_suffix(&target[plen..]);
    *prev_lcp = plen + s_lcp;
    *prev_lcp
}

#[inline]
fn delta16_between_word(
    (active, glen, cp_len): (u64, usize, u32),
    gbuf: &GroupLens,
    (body_lower, body_upper): (Bound<&[u8]>, Bound<&[u8]>),
    (empty_matches, exact_cp_matches): (bool, bool),
    mut cmp_suffix: impl FnMut(usize, usize, &[u8]) -> (Ordering, usize),
) -> u64 {
    let mut bits = 0u64;
    let mut q_start = 0usize;
    while q_start < glen {
        let q_len = (glen - q_start).min(DELTA16_GROUP_SIZE);
        let q_active = u16::try_from((active >> q_start) & ((1u64 << q_len) - 1))
            .expect("q_len <= 16 fits in u16");
        if q_active == 0 {
            q_start += DELTA16_GROUP_SIZE;
            continue;
        }
        let last_off = (u16::BITS - 1 - q_active.leading_zeros()) as usize;
        let mut lo_state = (Ordering::Equal, 0usize);
        let mut hi_state = (Ordering::Equal, 0usize);
        for off in 0..=last_off {
            let lane = q_start + off;
            let rlen = gbuf.rlens[lane];
            if rlen == 0 {
                if ((q_active >> off) & 1) != 0 && empty_matches {
                    bits |= 1u64 << lane;
                }
                continue;
            }
            if cp_len > 0 && rlen == cp_len {
                if ((q_active >> off) & 1) != 0 && exact_cp_matches {
                    bits |= 1u64 << lane;
                }
                continue;
            }
            let plen = gbuf.plens[lane] as usize;
            let s_len = (rlen - cp_len) as usize - plen;
            let lo_ok = match body_lower {
                Bound::Unbounded => true,
                Bound::Included(lo) => {
                    delta16_step_bound(&mut lo_state, plen, s_len, lo, |rem| {
                        cmp_suffix(lane, s_len, rem)
                    }) != Ordering::Less
                }
                Bound::Excluded(lo) => {
                    delta16_step_bound(&mut lo_state, plen, s_len, lo, |rem| {
                        cmp_suffix(lane, s_len, rem)
                    }) == Ordering::Greater
                }
            };
            let hi_ok = match body_upper {
                Bound::Unbounded => true,
                Bound::Included(hi) => {
                    delta16_step_bound(&mut hi_state, plen, s_len, hi, |rem| {
                        cmp_suffix(lane, s_len, rem)
                    }) != Ordering::Greater
                }
                Bound::Excluded(hi) => {
                    delta16_step_bound(&mut hi_state, plen, s_len, hi, |rem| {
                        cmp_suffix(lane, s_len, rem)
                    }) == Ordering::Less
                }
            };
            if ((q_active >> off) & 1) != 0 && lo_ok && hi_ok {
                bits |= 1u64 << lane;
            }
        }
        q_start += DELTA16_GROUP_SIZE;
    }
    bits
}

#[inline(always)]
pub(super) const fn delta16_supports_lcp_scan(residuals: ResidualLayout) -> bool {
    matches!(
        residuals,
        ResidualLayout::Symbol { .. } | ResidualLayout::Raw { .. } | ResidualLayout::Radix { .. }
    )
}

trait Delta16GroupOps {
    fn cmp_suffix_lcp(&self, lane: usize, s_len: usize, rem: &[u8]) -> (Ordering, usize);
    fn suffix_lcp<const IGNORE_ASCII_CASE: bool>(
        &self,
        lane: usize,
        s_len: usize,
        rem: &[u8],
    ) -> usize;
}

struct Delta16SymbolGroup<'a> {
    table: &'a SymbolTable,
    stream: &'a [u8],
    tok_offs: [usize; PACKED_GROUP_SIZE + 1],
}

impl Delta16GroupOps for Delta16SymbolGroup<'_> {
    #[inline(always)]
    fn cmp_suffix_lcp(&self, lane: usize, _: usize, rem: &[u8]) -> (Ordering, usize) {
        symbol_early_exit_compare_lcp(
            self.table,
            self.stream,
            self.tok_offs[lane]..self.tok_offs[lane + 1],
            rem,
        )
    }

    #[inline(always)]
    fn suffix_lcp<const IGNORE_ASCII_CASE: bool>(
        &self,
        lane: usize,
        _: usize,
        rem: &[u8],
    ) -> usize {
        symbol_early_exit_lcp::<IGNORE_ASCII_CASE>(
            self.table,
            self.stream,
            self.tok_offs[lane]..self.tok_offs[lane + 1],
            rem,
        )
    }
}

struct Delta16RawGroup<'a> {
    data: &'a [u8],
    offs: [usize; PACKED_GROUP_SIZE + 1],
}

impl Delta16GroupOps for Delta16RawGroup<'_> {
    #[inline(always)]
    fn cmp_suffix_lcp(&self, lane: usize, _: usize, rem: &[u8]) -> (Ordering, usize) {
        slice_cmp_lcp(&self.data[self.offs[lane]..self.offs[lane + 1]], rem)
    }

    #[inline(always)]
    fn suffix_lcp<const IGNORE_ASCII_CASE: bool>(
        &self,
        lane: usize,
        _: usize,
        rem: &[u8],
    ) -> usize {
        lcp_len_case::<IGNORE_ASCII_CASE>(&self.data[self.offs[lane]..self.offs[lane + 1]], rem)
    }
}

struct Delta16RadixGroup<'a> {
    ctx: RadixGroupCtx<'a>,
    base: usize,
    spans: &'a [(u32, u32); PACKED_GROUP_SIZE],
}

impl Delta16GroupOps for Delta16RadixGroup<'_> {
    #[inline(always)]
    fn cmp_suffix_lcp(&self, lane: usize, s_len: usize, rem: &[u8]) -> (Ordering, usize) {
        radix_row_cmp_lcp(self.ctx, self.base + lane, s_len, self.spans[lane], rem)
    }

    #[inline(always)]
    fn suffix_lcp<const IGNORE_ASCII_CASE: bool>(
        &self,
        lane: usize,
        s_len: usize,
        rem: &[u8],
    ) -> usize {
        radix_row_lcp_case::<IGNORE_ASCII_CASE>(
            self.ctx,
            self.base + lane,
            s_len,
            self.spans[lane],
            rem,
        )
    }
}

trait Delta16WordEval {
    fn eval_word<O: Delta16GroupOps>(
        &self,
        active: u64,
        glen: usize,
        cp_len: u32,
        gbuf: &GroupLens,
        ops: &O,
    ) -> u64;
}

struct Delta16BetweenEval<'a> {
    bounds: (Bound<&'a [u8]>, Bound<&'a [u8]>),
    specials: (bool, bool),
}

impl Delta16WordEval for Delta16BetweenEval<'_> {
    #[inline(always)]
    fn eval_word<O: Delta16GroupOps>(
        &self,
        active: u64,
        glen: usize,
        cp_len: u32,
        gbuf: &GroupLens,
        ops: &O,
    ) -> u64 {
        delta16_between_word(
            (active, glen, cp_len),
            gbuf,
            self.bounds,
            self.specials,
            |l, sl, rem| ops.cmp_suffix_lcp(l, sl, rem),
        )
    }
}

#[inline]
fn delta16_prefix_word(
    (active, glen, cp_len): (u64, usize, u32),
    gbuf: &GroupLens,
    len_range: LenRange,
    target: &[u8],
    mut lcp_suffix: impl FnMut(usize, usize, &[u8]) -> usize,
) -> u64 {
    let mut bits = 0u64;
    let mut q_start = 0usize;
    while q_start < glen {
        let q_len = (glen - q_start).min(DELTA16_GROUP_SIZE);
        let mut q_active = u16::try_from((active >> q_start) & ((1u64 << q_len) - 1))
            .expect("q_len <= 16 fits in u16");
        let q_cand = if len_range.is_any() || q_active == 0 {
            q_active
        } else {
            let mut cand = 0u16;
            while q_active != 0 {
                let off = q_active.trailing_zeros() as usize;
                q_active &= q_active - 1;
                if len_range.matches(gbuf.rlens[q_start + off]) {
                    cand |= 1u16 << off;
                }
            }
            cand
        };
        if q_cand == 0 {
            q_start += DELTA16_GROUP_SIZE;
            continue;
        }
        let last_off = (u16::BITS - 1 - q_cand.leading_zeros()) as usize;
        let mut prev_lcp = 0usize;
        for off in 0..=last_off {
            let lane = q_start + off;
            let rlen = gbuf.rlens[lane];
            if rlen <= cp_len {
                continue;
            }
            let plen = gbuf.plens[lane] as usize;
            let s_len = (rlen - cp_len) as usize - plen;
            let cur_lcp = delta16_step_lcp(&mut prev_lcp, plen, target, |rem| {
                lcp_suffix(lane, s_len, rem)
            });
            if ((q_cand >> off) & 1) != 0 && cur_lcp == target.len() {
                bits |= 1u64 << lane;
            }
        }
        q_start += DELTA16_GROUP_SIZE;
    }
    bits
}

struct Delta16PrefixEval<'a, const IGNORE_ASCII_CASE: bool> {
    len_range: LenRange,
    target: &'a [u8],
}

impl<const IGNORE_ASCII_CASE: bool> Delta16WordEval for Delta16PrefixEval<'_, IGNORE_ASCII_CASE> {
    #[inline(always)]
    fn eval_word<O: Delta16GroupOps>(
        &self,
        active: u64,
        glen: usize,
        cp_len: u32,
        gbuf: &GroupLens,
        ops: &O,
    ) -> u64 {
        delta16_prefix_word(
            (active, glen, cp_len),
            gbuf,
            self.len_range,
            self.target,
            |l, sl, rem| ops.suffix_lcp::<IGNORE_ASCII_CASE>(l, sl, rem),
        )
    }
}

#[inline]
fn delta16_symbol_ends_with_across_prefix<const IGNORE_ASCII_CASE: bool>(
    (table, stream, cp, suffix): (&SymbolTable, &[u8], &[u8], &[u8]),
    (gbuf, tok_offs): (&GroupLens, &[usize; PACKED_GROUP_SIZE + 1]),
    lane: usize,
    walk_buf: &mut Vec<u8>,
) -> bool {
    let rlen = gbuf.rlens[lane] as usize;
    let cp_len = cp.len();
    let body_len = rlen - cp_len;
    let plen = gbuf.plens[lane] as usize;
    let s_len = body_len - plen;
    if body_len < suffix.len() {
        let cp_need = suffix.len() - body_len;
        if !bytes_eq(
            &cp[cp_len - cp_need..],
            &suffix[..cp_need],
            IGNORE_ASCII_CASE,
        ) {
            return false;
        }
    }
    let suf_end = suffix.len() - s_len;
    if s_len > 0
        && !symbol_early_exit_eq::<IGNORE_ASCII_CASE>(
            table,
            stream,
            tok_offs[lane]..tok_offs[lane + 1],
            &suffix[suf_end..],
        )
    {
        return false;
    }
    let need_from_prefix = suf_end.min(plen);
    if need_from_prefix == 0 {
        return true;
    }
    let check_start = plen - need_from_prefix;
    delta16_backward_walk(
        &gbuf.rlens,
        &gbuf.plens,
        crate::util::narrow(cp_len),
        lane,
        plen,
        |k, pk, needed| {
            let lo = pk.max(check_start);
            let hi = needed;
            if lo < hi {
                let dec_len = hi - pk;
                walk_buf.resize(dec_len, 0);
                let _ = table.decode_prefix_exact(
                    stream,
                    tok_offs[k]..tok_offs[k + 1],
                    &mut walk_buf[..dec_len],
                );
                let suf_lo = suf_end - (plen - lo);
                let suf_hi = suf_end - (plen - hi);
                if !bytes_eq(
                    &walk_buf[lo - pk..hi - pk],
                    &suffix[suf_lo..suf_hi],
                    IGNORE_ASCII_CASE,
                ) {
                    return ControlFlow::Break(false);
                }
            }
            if pk <= check_start {
                ControlFlow::Break(true)
            } else {
                ControlFlow::Continue(())
            }
        },
    )
}

#[inline(always)]
fn eval_ends_with_delta16_symbol_group<const IGNORE_ASCII_CASE: bool>(
    (table, stream, verdicts, cp, suffix): (&SymbolTable, &[u8], &[Verdict], &[u8], &[u8]),
    (gbuf, tok_offs): (&GroupLens, &[usize; PACKED_GROUP_SIZE + 1]),
    mut cand: u64,
    walk_buf: &mut Vec<u8>,
) -> u64 {
    let cp_len = cp.len();
    let mut bits = 0u64;
    while cand != 0 {
        let lane = cand.trailing_zeros() as usize;
        cand &= cand - 1;
        let body_len = gbuf.rlens[lane] as usize - cp_len;
        let s_len = body_len - gbuf.plens[lane] as usize;
        let matched = if s_len >= suffix.len() {
            let toks = tok_offs[lane]..tok_offs[lane + 1];
            match verdicts[table.token_at(stream, toks.end - 1)] {
                Verdict::Reject => false,
                Verdict::Accept => true,
                Verdict::Undecided => {
                    symbol_early_exit_ends_with::<IGNORE_ASCII_CASE>(table, stream, toks, suffix)
                }
            }
        } else {
            delta16_symbol_ends_with_across_prefix::<IGNORE_ASCII_CASE>(
                (table, stream, cp, suffix),
                (gbuf, tok_offs),
                lane,
                walk_buf,
            )
        };
        if matched {
            bits |= 1u64 << lane;
        }
    }
    bits
}

impl FramedScan<'_> {
    fn scan_delta16_lcp_groups<E: Delta16WordEval>(
        self,
        plens: IndexedPackedU32<'_>,
        eval: E,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let lens = self.fp.row_lens()?;
        let cp_len = self.fp.cp_len();
        match self.fp.layout.residuals {
            ResidualLayout::Symbol {
                symbol_table,
                payload,
            } => {
                let sym_view = self.fp.symbol_view(payload)?;
                self.fp.with_symbol_table(symbol_table, |table| {
                    let mut gbuf = GroupLens::new();
                    let mut grp = Delta16SymbolGroup {
                        table,
                        stream: sym_view.stream,
                        tok_offs: [0usize; PACKED_GROUP_SIZE + 1],
                    };
                    for (g, out_word) in self.groups(out) {
                        let active = self.active_word(g);
                        if active == 0 {
                            continue;
                        }
                        let glen = gbuf.unpack(g, lens, Some(plens));
                        let _ = sym_view.unpack_group_tok_offsets(g, &mut grp.tok_offs);
                        *out_word = eval.eval_word(active, glen, cp_len, &gbuf, &grp);
                    }
                });
                Ok(())
            }
            ResidualLayout::Raw { payload } => {
                let raw_view = self.fp.raw_view(payload)?;
                let mut gbuf = GroupLens::new();
                let mut grp = Delta16RawGroup {
                    data: raw_view.data,
                    offs: [0usize; PACKED_GROUP_SIZE + 1],
                };
                for (g, out_word) in self.groups(out) {
                    let active = self.active_word(g);
                    if active == 0 {
                        continue;
                    }
                    let glen = raw_view.unpack_group_offsets(
                        g,
                        lens,
                        Some(plens),
                        &mut gbuf,
                        &mut grp.offs,
                    );
                    *out_word = eval.eval_word(active, glen, cp_len, &gbuf, &grp);
                }
                Ok(())
            }
            ResidualLayout::Radix { .. } => self.fp.with_radix_ctx(|ctx| {
                let mut rbuf = RadixGroupBuf::new();
                for (g, out_word) in self.groups(out) {
                    let active = self.active_word(g);
                    if active == 0 {
                        continue;
                    }
                    let glen = rbuf.unpack(ctx, g, lens, Some(plens));
                    let grp = Delta16RadixGroup {
                        ctx,
                        base: g * PACKED_GROUP_SIZE,
                        spans: &rbuf.spans,
                    };
                    *out_word = eval.eval_word(active, glen, cp_len, &rbuf.lens, &grp);
                }
            }),
            ResidualLayout::Empty | ResidualLayout::RowLz { .. } => {
                unreachable!("caller checked delta16_supports_lcp_scan")
            }
        }
    }

    pub(super) fn filter_between_delta16(
        self,
        plens: IndexedPackedU32<'_>,
        bounds: (Bound<&[u8]>, Bound<&[u8]>),
        specials: (bool, bool),
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        self.scan_delta16_lcp_groups(plens, Delta16BetweenEval { bounds, specials }, out)
    }

    pub(super) fn dispatch_prefix_delta16(
        self,
        plens: IndexedPackedU32<'_>,
        len_range: LenRange,
        target: &[u8],
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        if ignore_ascii_case {
            self.filter_prefix_delta16::<true>(plens, len_range, target, out)
        } else {
            self.filter_prefix_delta16::<false>(plens, len_range, target, out)
        }
    }

    fn filter_prefix_delta16<const IGNORE_ASCII_CASE: bool>(
        self,
        plens: IndexedPackedU32<'_>,
        len_range: LenRange,
        target: &[u8],
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        self.scan_delta16_lcp_groups(
            plens,
            Delta16PrefixEval::<IGNORE_ASCII_CASE> { len_range, target },
            out,
        )
    }

    pub(super) fn filter_ends_with_delta16_symbol<const IGNORE_ASCII_CASE: bool>(
        self,
        (symbol_table, payload): (SectionSpan, SectionSpan),
        plens: IndexedPackedU32<'_>,
        suffix: &[u8],
        min_rlen: u32,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let lens = self.fp.row_lens()?;
        let sym_view = self.fp.symbol_view(payload)?;
        let cp = self.fp.const_prefix();
        self.fp.with_symbol_table(symbol_table, |table| {
            with_query_scratch(
                |s| &s.verdicts,
                |vbuf| {
                    let verdicts = if IGNORE_ASCII_CASE {
                        table.build_suffix_ignore_ascii_case_verdicts(suffix, vbuf)
                    } else {
                        table.build_suffix_verdicts(suffix, vbuf)
                    };
                    let mut gbuf = GroupLens::new();
                    let mut tok_offs = [0usize; PACKED_GROUP_SIZE + 1];
                    let mut walk_buf = Vec::new();
                    for (g, out_word) in self.groups(out) {
                        let mut active = self.active_word(g);
                        if active == 0 {
                            continue;
                        }
                        let _ = gbuf.unpack(g, lens, Some(plens));
                        let mut cand = 0u64;
                        while active != 0 {
                            let lane = active.trailing_zeros() as usize;
                            active &= active - 1;
                            if gbuf.rlens[lane] >= min_rlen {
                                cand |= 1u64 << lane;
                            }
                        }
                        if cand == 0 {
                            continue;
                        }
                        let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offs);
                        *out_word = eval_ends_with_delta16_symbol_group::<IGNORE_ASCII_CASE>(
                            (table, sym_view.stream, verdicts, cp, suffix),
                            (&gbuf, &tok_offs),
                            cand,
                            &mut walk_buf,
                        );
                    }
                },
            );
        });
        Ok(())
    }
}
