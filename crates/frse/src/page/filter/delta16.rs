use std::cmp::Ordering;
use std::ops::{Bound, ControlFlow};

use fearless_simd::{Level, Simd, dispatch, prelude::*, u32x4};

use super::scan::{
    FramedScan, LenRange, bytes_eq, unpack_group_and_filter_len, with_query_scratch,
};
use crate::codecs::Verdict;
use crate::codecs::symbol::{
    PHRASE_LEN_MAX, SuffixMatch, SymbolTable, SymbolWidth, TOK0_LCP_MATCHED, TOK0_ORD_GT_BASE,
    TOK0_ORD_UNDECIDED, read_u12_token,
};
use crate::errors::FrseError;
use crate::page::layout::{DELTA16_GROUP_SIZE, ResidualLayout, SectionSpan};
use crate::page::repr::{
    GroupLens, RadixGroupBuf, RadixGroupCtx, delta16_backward_walk, slice_cmp_lcp,
};
use crate::util::bytes::lcp_len_case;
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::wire::PACKED_GROUP_SIZE;

// ================================================================================================
// Compressed-domain LCP-propagating `Delta16` filters (`between`, `starts_with`, `eq`, `ends_with`)
// ================================================================================================

/// Minimum `plen` across the trailing rows `q_start + 1 .. q_start + q_len` of a `Delta16`
/// quarter (`u32::MAX` when `q_len <= 1`).
///
/// In `Delta16`, any empty, NULL, or exact-`const_prefix` row (`rlen <= cp_len`) has `plen == 0`,
/// so `quarter_min_plen_tail(...) > lcp` (for any `lcp >= 0`) guarantees both that every trailing
/// lane has `rlen > cp_len` and that every trailing lane inherits row 0's comparison outcome
/// without inspecting any suffix bytes.
#[inline(always)]
pub(super) fn quarter_min_plen_tail<S: Simd>(
    simd: S,
    plens: &[u32; PACKED_GROUP_SIZE],
    q_start: usize,
    q_len: usize,
) -> u32 {
    if q_len == DELTA16_GROUP_SIZE {
        let p = &plens[q_start..q_start + DELTA16_GROUP_SIZE];
        let v0 = u32x4::from_slice(simd, &[u32::MAX, p[1], p[2], p[3]]);
        let v1 = u32x4::from_slice(simd, &p[4..8]);
        let v2 = u32x4::from_slice(simd, &p[8..12]);
        let v3 = u32x4::from_slice(simd, &p[12..16]);
        let [a, b, c, d]: [u32; 4] = v0.min(v1).min(v2).min(v3).into();
        a.min(b).min(c).min(d)
    } else {
        plens[q_start + 1..q_start + q_len]
            .iter()
            .copied()
            .min()
            .unwrap_or(u32::MAX)
    }
}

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

#[inline(always)]
fn eval_lower_ord(bound: Bound<&[u8]>, ord: Ordering) -> bool {
    match bound {
        Bound::Unbounded => true,
        Bound::Included(_) => ord != Ordering::Less,
        Bound::Excluded(_) => ord == Ordering::Greater,
    }
}

#[inline(always)]
fn eval_upper_ord(bound: Bound<&[u8]>, ord: Ordering) -> bool {
    match bound {
        Bound::Unbounded => true,
        Bound::Included(_) => ord != Ordering::Greater,
        Bound::Excluded(_) => ord == Ordering::Less,
    }
}

#[derive(Clone, Copy)]
struct BetweenQuery<'a> {
    lower: Bound<&'a [u8]>,
    upper: Bound<&'a [u8]>,
    empty_matches: bool,
    exact_cp_matches: bool,
}

struct BetweenAnchorState {
    lo: (Ordering, u32),
    hi: (Ordering, u32),
    lane0_bit: u64,
}

#[inline(always)]
fn eval_delta16_between_anchor<S: Simd, O: Delta16GroupOps>(
    simd: S,
    (q_start, q_len, q_active, cp_len): (usize, usize, u16, u32),
    gbuf: &GroupLens,
    query: BetweenQuery<'_>,
    ops: &O,
) -> ControlFlow<u64, BetweenAnchorState> {
    let s_len0 = (gbuf.rlens[q_start] - cp_len) as usize;
    let mut lo_state = (Ordering::Equal, 0usize);
    let lo_ok = match query.lower {
        Bound::Unbounded => true,
        Bound::Included(lo) | Bound::Excluded(lo) => {
            let res = if lo.is_empty() {
                (Ordering::Greater, 0)
            } else {
                ops.cmp_suffix_lcp_lo_plen0(q_start, s_len0, lo)
            };
            lo_state = res;
            eval_lower_ord(query.lower, res.0)
        }
    };
    let min_plen = quarter_min_plen_tail(simd, &gbuf.plens, q_start, q_len) as usize;
    if !lo_ok && min_plen > lo_state.1 {
        return ControlFlow::Break(0);
    }
    let mut hi_state = (Ordering::Equal, 0usize);
    let hi_ok = match query.upper {
        Bound::Unbounded => true,
        Bound::Included(hi) | Bound::Excluded(hi) => {
            let res = if hi.is_empty() {
                (Ordering::Greater, 0)
            } else {
                ops.cmp_suffix_lcp_hi_plen0(q_start, s_len0, hi)
            };
            hi_state = res;
            eval_upper_ord(query.upper, res.0)
        }
    };
    if !hi_ok && min_plen > hi_state.1 {
        return ControlFlow::Break(0);
    }
    let mut lane0_bit = 0u64;
    if lo_ok && hi_ok {
        let need_lcp = match (query.lower, query.upper) {
            (Bound::Unbounded, Bound::Unbounded) => 0,
            (_, Bound::Unbounded) => lo_state.1,
            (Bound::Unbounded, _) => hi_state.1,
            (_, _) => lo_state.1.max(hi_state.1),
        };
        if min_plen > need_lcp {
            return ControlFlow::Break(u64::from(q_active) << q_start);
        }
        if (q_active & 1) != 0 {
            lane0_bit = 1u64 << q_start;
        }
    }
    ControlFlow::Continue(BetweenAnchorState {
        lo: (lo_state.0, u32::try_from(lo_state.1).expect("LCP fits u32")),
        hi: (hi_state.0, u32::try_from(hi_state.1).expect("LCP fits u32")),
        lane0_bit,
    })
}

#[inline(always)]
fn eval_delta16_between_tail<O: Delta16GroupOps>(
    (q_start, start_off, last_off, q_active, cp_len): (usize, usize, usize, u16, u32),
    gbuf: &GroupLens,
    query: BetweenQuery<'_>,
    (mut lo_state, mut hi_state): ((Ordering, usize), (Ordering, usize)),
    ops: &O,
) -> u64 {
    let mut bits = 0u64;
    for off in start_off..=last_off {
        let lane = q_start + off;
        let rlen = gbuf.rlens[lane];
        if rlen == 0 {
            if ((q_active >> off) & 1) != 0 && query.empty_matches {
                bits |= 1u64 << lane;
            }
            continue;
        }
        if cp_len > 0 && rlen == cp_len {
            if ((q_active >> off) & 1) != 0 && query.exact_cp_matches {
                bits |= 1u64 << lane;
            }
            continue;
        }
        let plen = gbuf.plens[lane] as usize;
        let s_len = (rlen - cp_len) as usize - plen;
        let lo_ok = match query.lower {
            Bound::Unbounded => true,
            Bound::Included(lo) | Bound::Excluded(lo) => {
                let ord = delta16_step_bound(&mut lo_state, plen, s_len, lo, |rem| {
                    if plen == 0 {
                        ops.cmp_suffix_lcp_lo_plen0(lane, s_len, rem)
                    } else {
                        ops.cmp_suffix_lcp(lane, s_len, rem)
                    }
                });
                eval_lower_ord(query.lower, ord)
            }
        };
        let hi_ok = match query.upper {
            Bound::Unbounded => true,
            Bound::Included(hi) | Bound::Excluded(hi) => {
                let ord = delta16_step_bound(&mut hi_state, plen, s_len, hi, |rem| {
                    if plen == 0 {
                        ops.cmp_suffix_lcp_hi_plen0(lane, s_len, rem)
                    } else {
                        ops.cmp_suffix_lcp(lane, s_len, rem)
                    }
                });
                eval_upper_ord(query.upper, ord)
            }
        };
        if ((q_active >> off) & 1) != 0 && lo_ok && hi_ok {
            bits |= 1u64 << lane;
        }
    }
    bits
}

#[inline]
fn delta16_between_word<S: Simd, O: Delta16GroupOps>(
    simd: S,
    (active, glen, cp_len): (u64, usize, u32),
    gbuf: &GroupLens,
    query: BetweenQuery<'_>,
    ops: &O,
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
        let (lo_state, hi_state, start_off) = if gbuf.rlens[q_start] > cp_len {
            match eval_delta16_between_anchor(
                simd,
                (q_start, q_len, q_active, cp_len),
                gbuf,
                query,
                ops,
            ) {
                ControlFlow::Break(q_bits) => {
                    bits |= q_bits;
                    q_start += DELTA16_GROUP_SIZE;
                    continue;
                }
                ControlFlow::Continue(st) => {
                    bits |= st.lane0_bit;
                    (
                        (st.lo.0, st.lo.1 as usize),
                        (st.hi.0, st.hi.1 as usize),
                        1usize,
                    )
                }
            }
        } else {
            ((Ordering::Equal, 0usize), (Ordering::Equal, 0usize), 0usize)
        };
        bits |= eval_delta16_between_tail(
            (q_start, start_off, last_off, q_active, cp_len),
            gbuf,
            query,
            (lo_state, hi_state),
            ops,
        );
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

    #[inline(always)]
    fn cmp_suffix_lcp_lo_plen0(
        &self,
        lane: usize,
        s_len: usize,
        bound: &[u8],
    ) -> (Ordering, usize) {
        self.cmp_suffix_lcp(lane, s_len, bound)
    }

    #[inline(always)]
    fn cmp_suffix_lcp_hi_plen0(
        &self,
        lane: usize,
        s_len: usize,
        bound: &[u8],
    ) -> (Ordering, usize) {
        self.cmp_suffix_lcp(lane, s_len, bound)
    }

    fn suffix_lcp<const IGNORE_ASCII_CASE: bool>(
        &self,
        lane: usize,
        s_len: usize,
        rem: &[u8],
    ) -> usize;

    #[inline(always)]
    fn suffix_lcp_plen0<const IGNORE_ASCII_CASE: bool>(
        &self,
        lane: usize,
        s_len: usize,
        target: &[u8],
    ) -> usize {
        self.suffix_lcp::<IGNORE_ASCII_CASE>(lane, s_len, target)
    }
}

#[inline(always)]
fn read_symbol_code<const IS_U8: bool>(stream: &[u8], tok_idx: usize) -> usize {
    if IS_U8 {
        usize::from(stream[tok_idx])
    } else {
        read_u12_token(stream, tok_idx)
    }
}

#[inline(always)]
fn eval_tok0_ord_lcp<const IS_U8: bool>(
    table: &SymbolTable,
    stream: &[u8],
    toks: std::ops::Range<usize>,
    tok0: &[u8],
    bound: &[u8],
) -> (Ordering, usize) {
    if !tok0.is_empty() && toks.start < toks.end {
        let v = tok0[read_symbol_code::<IS_U8>(stream, toks.start)];
        if v < TOK0_ORD_GT_BASE {
            return (Ordering::Less, usize::from(v));
        }
        if v < TOK0_ORD_UNDECIDED {
            return (Ordering::Greater, usize::from(v - TOK0_ORD_GT_BASE));
        }
    }
    table.early_exit_compare_lcp(stream, toks, bound)
}

struct Delta16SymbolGroup<'a, const IS_U8: bool> {
    table: &'a SymbolTable,
    stream: &'a [u8],
    tok0_lo: &'a [u8],
    tok0_hi: &'a [u8],
    tok_offs: [usize; PACKED_GROUP_SIZE + 1],
}

impl<const IS_U8: bool> Delta16GroupOps for Delta16SymbolGroup<'_, IS_U8> {
    #[inline(always)]
    fn cmp_suffix_lcp(&self, lane: usize, _: usize, rem: &[u8]) -> (Ordering, usize) {
        self.table.early_exit_compare_lcp(
            self.stream,
            self.tok_offs[lane]..self.tok_offs[lane + 1],
            rem,
        )
    }

    #[inline(always)]
    fn cmp_suffix_lcp_lo_plen0(&self, lane: usize, _: usize, bound: &[u8]) -> (Ordering, usize) {
        eval_tok0_ord_lcp::<IS_U8>(
            self.table,
            self.stream,
            self.tok_offs[lane]..self.tok_offs[lane + 1],
            self.tok0_lo,
            bound,
        )
    }

    #[inline(always)]
    fn cmp_suffix_lcp_hi_plen0(&self, lane: usize, _: usize, bound: &[u8]) -> (Ordering, usize) {
        eval_tok0_ord_lcp::<IS_U8>(
            self.table,
            self.stream,
            self.tok_offs[lane]..self.tok_offs[lane + 1],
            self.tok0_hi,
            bound,
        )
    }

    #[inline(always)]
    fn suffix_lcp<const IGNORE_ASCII_CASE: bool>(
        &self,
        lane: usize,
        _: usize,
        rem: &[u8],
    ) -> usize {
        self.table.early_exit_lcp::<IGNORE_ASCII_CASE>(
            self.stream,
            self.tok_offs[lane]..self.tok_offs[lane + 1],
            rem,
        )
    }

    #[inline(always)]
    fn suffix_lcp_plen0<const IGNORE_ASCII_CASE: bool>(
        &self,
        lane: usize,
        _: usize,
        target: &[u8],
    ) -> usize {
        let toks = self.tok_offs[lane]..self.tok_offs[lane + 1];
        if !self.tok0_lo.is_empty() && toks.start < toks.end {
            let v = self.tok0_lo[read_symbol_code::<IS_U8>(self.stream, toks.start)];
            if v < TOK0_LCP_MATCHED {
                return usize::from(v);
            }
            if v == TOK0_LCP_MATCHED {
                return target.len();
            }
        }
        self.table
            .early_exit_lcp::<IGNORE_ASCII_CASE>(self.stream, toks, target)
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
        self.ctx
            .row_cmp_lcp(self.base + lane, s_len, self.spans[lane], rem)
    }

    #[inline(always)]
    fn suffix_lcp<const IGNORE_ASCII_CASE: bool>(
        &self,
        lane: usize,
        s_len: usize,
        rem: &[u8],
    ) -> usize {
        self.ctx
            .row_lcp_case::<IGNORE_ASCII_CASE>(self.base + lane, s_len, self.spans[lane], rem)
    }
}

#[inline]
fn delta16_prefix_word<S: Simd, O: Delta16GroupOps, const IGNORE_ASCII_CASE: bool>(
    simd: S,
    (cand, glen, cp_len): (u64, usize, u32),
    gbuf: &GroupLens,
    target: &[u8],
    ops: &O,
) -> u64 {
    let mut bits = 0u64;
    let mut q_start = 0usize;
    while q_start < glen {
        let q_len = (glen - q_start).min(DELTA16_GROUP_SIZE);
        let q_cand = u16::try_from((cand >> q_start) & ((1u64 << q_len) - 1))
            .expect("q_len <= 16 fits in u16");
        if q_cand == 0 {
            q_start += DELTA16_GROUP_SIZE;
            continue;
        }
        let last_off = (u16::BITS - 1 - q_cand.leading_zeros()) as usize;
        let rlen0 = gbuf.rlens[q_start];
        let (mut prev_lcp, start_off) = if rlen0 > cp_len {
            let s_len0 = (rlen0 - cp_len) as usize;
            let lcp0 = ops.suffix_lcp_plen0::<IGNORE_ASCII_CASE>(q_start, s_len0, target);
            let min_plen = quarter_min_plen_tail(simd, &gbuf.plens, q_start, q_len) as usize;
            if lcp0 == target.len() {
                if !target.is_empty() && min_plen >= target.len() {
                    bits |= u64::from(q_cand) << q_start;
                    q_start += DELTA16_GROUP_SIZE;
                    continue;
                }
                if (q_cand & 1) != 0 {
                    bits |= 1u64 << q_start;
                }
            } else if min_plen > lcp0 {
                q_start += DELTA16_GROUP_SIZE;
                continue;
            }
            (lcp0, 1usize)
        } else {
            (0usize, 0usize)
        };
        for off in start_off..=last_off {
            let lane = q_start + off;
            let rlen = gbuf.rlens[lane];
            if rlen <= cp_len {
                continue;
            }
            let plen = gbuf.plens[lane] as usize;
            let s_len = (rlen - cp_len) as usize - plen;
            let cur_lcp = delta16_step_lcp(&mut prev_lcp, plen, target, |rem| {
                if plen == 0 {
                    ops.suffix_lcp_plen0::<IGNORE_ASCII_CASE>(lane, s_len, rem)
                } else {
                    ops.suffix_lcp::<IGNORE_ASCII_CASE>(lane, s_len, rem)
                }
            });
            if ((q_cand >> off) & 1) != 0 && cur_lcp == target.len() {
                bits |= 1u64 << lane;
            }
        }
        q_start += DELTA16_GROUP_SIZE;
    }
    bits
}

/// Fast padded `Delta16 + Symbol` quarter scan using `decode_random_access_tokens::<false>`
/// (16B wild copies with `PHRASE_LEN_MAX` scratch headroom and zero per-row zero-fill).
#[inline]
pub(super) fn scan_delta16_symbol_padded(
    (cand, glen, cp): (u64, usize, &[u8]),
    (table, stream): (&SymbolTable, &[u8]),
    (gbuf, tok_offs): (&GroupLens, &[usize; PACKED_GROUP_SIZE + 1]),
    row_buf: &mut Vec<u8>,
    mut pred: impl FnMut(&[u8]) -> bool,
) -> u64 {
    let cp_len = cp.len();
    let pad = usize::from(PHRASE_LEN_MAX);
    let mut bits = 0u64;
    let mut q_start = 0usize;
    while q_start < glen {
        let q_len = (glen - q_start).min(DELTA16_GROUP_SIZE);
        let q_cand = u16::try_from((cand >> q_start) & ((1u64 << q_len) - 1))
            .expect("q_len <= DELTA16_GROUP_SIZE (16) fits in u16");
        if q_cand == 0 {
            q_start += DELTA16_GROUP_SIZE;
            continue;
        }
        let last_off = (u16::BITS - 1 - q_cand.leading_zeros()) as usize;
        if row_buf.len() < cp_len + pad {
            row_buf.resize(cp_len + pad, 0);
        }
        if cp_len > 0 {
            row_buf[..cp_len].copy_from_slice(cp);
        }
        for off in 0..=last_off {
            let lane = q_start + off;
            let rlen = gbuf.rlens[lane] as usize;
            let is_cand = ((q_cand >> off) & 1) != 0;
            if rlen == 0 {
                if is_cand && pred(b"") {
                    bits |= 1u64 << lane;
                }
                continue;
            }
            if rlen == cp_len {
                if is_cand && pred(cp) {
                    bits |= 1u64 << lane;
                }
                continue;
            }
            if row_buf.len() < rlen + pad {
                row_buf.resize(rlen + pad, 0);
            }
            let dst_start = cp_len + gbuf.plens[lane] as usize;
            let _ = table.decode_random_access_tokens::<false>(
                stream,
                tok_offs[lane]..tok_offs[lane + 1],
                &mut row_buf[dst_start..rlen + pad],
            );
            if is_cand && pred(&row_buf[..rlen]) {
                bits |= 1u64 << lane;
            }
        }
        q_start += DELTA16_GROUP_SIZE;
    }
    bits
}

#[cold]
#[inline(never)]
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
        && !table.early_exit_eq::<IGNORE_ASCII_CASE>(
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
fn scan_ends_with_delta16_symbol_verdicts<const IS_U8: bool>(
    mut active: u64,
    stream: &[u8],
    verdicts: &[Verdict],
    tok_offs: &[usize; PACKED_GROUP_SIZE + 1],
) -> (u64, u64) {
    let mut bits = 0u64;
    let mut undecided = 0u64;
    if active == u64::MAX {
        for lane in 0..PACKED_GROUP_SIZE {
            let (ts, te) = (tok_offs[lane], tok_offs[lane + 1]);
            if ts < te {
                match verdicts[read_symbol_code::<IS_U8>(stream, te - 1)] {
                    Verdict::Reject => {}
                    Verdict::Accept => bits |= 1u64 << lane,
                    Verdict::Undecided => undecided |= 1u64 << lane,
                }
            } else {
                undecided |= 1u64 << lane;
            }
        }
        return (bits, undecided);
    }
    while active != 0 {
        let lane = active.trailing_zeros() as usize;
        active &= active - 1;
        let (ts, te) = (tok_offs[lane], tok_offs[lane + 1]);
        if ts < te {
            match verdicts[read_symbol_code::<IS_U8>(stream, te - 1)] {
                Verdict::Reject => {}
                Verdict::Accept => bits |= 1u64 << lane,
                Verdict::Undecided => undecided |= 1u64 << lane,
            }
        } else {
            undecided |= 1u64 << lane;
        }
    }
    (bits, undecided)
}

#[inline]
fn resolve_ends_with_delta16_symbol_undecided<const IGNORE_ASCII_CASE: bool>(
    (table, stream, cp, suffix, min_rlen): (&SymbolTable, &[u8], &[u8], &[u8], u32),
    (g, lens, plens): (usize, IndexedPackedU32<'_>, IndexedPackedU32<'_>),
    (gbuf, tok_offs): (&mut GroupLens, &[usize; PACKED_GROUP_SIZE + 1]),
    mut undecided: u64,
    walk_buf: &mut Vec<u8>,
) -> u64 {
    let mut bits = 0u64;
    let mut need_prefix = 0u64;
    while undecided != 0 {
        let lane = undecided.trailing_zeros() as usize;
        undecided &= undecided - 1;
        let toks = tok_offs[lane]..tok_offs[lane + 1];
        if toks.is_empty() {
            need_prefix |= 1u64 << lane;
            continue;
        }
        match table.early_exit_ends_with_status::<IGNORE_ASCII_CASE>(stream, toks, suffix) {
            SuffixMatch::Match => bits |= 1u64 << lane,
            SuffixMatch::Mismatch => {}
            SuffixMatch::NeedPrefix => need_prefix |= 1u64 << lane,
        }
    }
    if need_prefix == 0 {
        return bits;
    }
    let _ = gbuf.unpack(g, lens, Some(plens));
    while need_prefix != 0 {
        let lane = need_prefix.trailing_zeros() as usize;
        need_prefix &= need_prefix - 1;
        if gbuf.rlens[lane] < min_rlen {
            continue;
        }
        if delta16_symbol_ends_with_across_prefix::<IGNORE_ASCII_CASE>(
            (table, stream, cp, suffix),
            (gbuf, tok_offs),
            lane,
            walk_buf,
        ) {
            bits |= 1u64 << lane;
        }
    }
    bits
}

impl FramedScan<'_> {
    fn scan_delta16_between_symbol_width<S: Simd, const IS_U8: bool>(
        self,
        simd: S,
        (lens, plens, sym_view): (
            IndexedPackedU32<'_>,
            IndexedPackedU32<'_>,
            crate::page::repr::SymbolPayloadView<'_>,
        ),
        (table, tok0_lo, tok0_hi): (&SymbolTable, &[u8], &[u8]),
        query: BetweenQuery<'_>,
        out: &mut [u64],
    ) {
        let cp_len = self.fp.cp_len();
        let mut gbuf = GroupLens::new();
        let mut grp = Delta16SymbolGroup::<IS_U8> {
            table,
            stream: sym_view.stream,
            tok0_lo,
            tok0_hi,
            tok_offs: [0usize; PACKED_GROUP_SIZE + 1],
        };
        for (g, out_word) in self.groups(out) {
            let active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let glen = gbuf.unpack(g, lens, Some(plens));
            let _ = sym_view.unpack_group_tok_offsets(g, &mut grp.tok_offs);
            *out_word = delta16_between_word(simd, (active, glen, cp_len), &gbuf, query, &grp);
        }
    }

    fn filter_between_delta16_symbol(
        self,
        (symbol_table, payload): (SectionSpan, SectionSpan),
        (lens, plens): (IndexedPackedU32<'_>, IndexedPackedU32<'_>),
        query: BetweenQuery<'_>,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let sym_view = self.fp.symbol_view(payload)?;
        self.fp.with_symbol_table(symbol_table, |table| {
            with_query_scratch(
                |s| &s.nfa_start,
                |lo_buf| {
                    with_query_scratch(
                        |s| &s.packed_needle,
                        |hi_buf| {
                            let tok0_lo: &[u8] = match query.lower {
                                Bound::Included(lo) | Bound::Excluded(lo) if !lo.is_empty() => {
                                    table.build_range_tok0_ord_lcp(lo, lo_buf)
                                }
                                _ => &[],
                            };
                            let tok0_hi: &[u8] = match query.upper {
                                Bound::Included(hi) | Bound::Excluded(hi) if !hi.is_empty() => {
                                    table.build_range_tok0_ord_lcp(hi, hi_buf)
                                }
                                _ => &[],
                            };
                            dispatch!(Level::new(), simd => match table.width() {
                                SymbolWidth::U8 => self.scan_delta16_between_symbol_width::<_, true>(
                                    simd,
                                    (lens, plens, sym_view),
                                    (table, tok0_lo, tok0_hi),
                                    query,
                                    out,
                                ),
                                SymbolWidth::U12 => self.scan_delta16_between_symbol_width::<_, false>(
                                    simd,
                                    (lens, plens, sym_view),
                                    (table, tok0_lo, tok0_hi),
                                    query,
                                    out,
                                ),
                            });
                        },
                    );
                },
            );
        });
        Ok(())
    }

    fn filter_between_delta16_raw(
        self,
        payload: SectionSpan,
        (lens, plens): (IndexedPackedU32<'_>, IndexedPackedU32<'_>),
        query: BetweenQuery<'_>,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let raw_view = self.fp.raw_view(payload)?;
        let cp_len = self.fp.cp_len();
        dispatch!(Level::new(), simd => {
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
                *out_word = delta16_between_word(simd, (active, glen, cp_len), &gbuf, query, &grp);
            }
        });
        Ok(())
    }

    pub(super) fn filter_between_delta16(
        self,
        plens: IndexedPackedU32<'_>,
        (lower, upper): (Bound<&[u8]>, Bound<&[u8]>),
        (empty_matches, exact_cp_matches): (bool, bool),
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let lens = self.fp.row_lens()?;
        let cp_len = self.fp.cp_len();
        let query = BetweenQuery {
            lower,
            upper,
            empty_matches,
            exact_cp_matches,
        };
        match self.fp.layout.residuals {
            ResidualLayout::Symbol {
                symbol_table,
                payload,
            } => self.filter_between_delta16_symbol(
                (symbol_table, payload),
                (lens, plens),
                query,
                out,
            ),
            ResidualLayout::Raw { payload } => {
                self.filter_between_delta16_raw(payload, (lens, plens), query, out)
            }
            ResidualLayout::Radix { .. } => self.fp.with_radix_ctx(|ctx| {
                dispatch!(Level::new(), simd => {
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
                        *out_word = delta16_between_word(
                            simd,
                            (active, glen, cp_len),
                            &rbuf.lens,
                            query,
                            &grp,
                        );
                    }
                });
            }),
            ResidualLayout::Empty | ResidualLayout::RowLz { .. } => {
                unreachable!("caller checked delta16_supports_lcp_scan")
            }
        }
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

    fn scan_delta16_prefix_symbol_width<
        S: Simd,
        const IGNORE_ASCII_CASE: bool,
        const IS_U8: bool,
    >(
        self,
        simd: S,
        (lens, plens, sym_view): (
            IndexedPackedU32<'_>,
            IndexedPackedU32<'_>,
            crate::page::repr::SymbolPayloadView<'_>,
        ),
        (table, tok0_lcp): (&SymbolTable, &[u8]),
        (len_range, target): (LenRange, &[u8]),
        out: &mut [u64],
    ) {
        let cp_len = self.fp.cp_len();
        let mut gbuf = GroupLens::new();
        let mut grp = Delta16SymbolGroup::<IS_U8> {
            table,
            stream: sym_view.stream,
            tok0_lo: tok0_lcp,
            tok0_hi: &[],
            tok_offs: [0usize; PACKED_GROUP_SIZE + 1],
        };
        for (g, out_word) in self.groups(out) {
            let active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let cand =
                unpack_group_and_filter_len(simd, lens, len_range, g, active, &mut gbuf.rlens);
            if cand == 0 {
                continue;
            }
            let glen = plens.unpack_group(g, &mut gbuf.plens);
            let _ = sym_view.unpack_group_tok_offsets(g, &mut grp.tok_offs);
            *out_word = delta16_prefix_word::<_, _, IGNORE_ASCII_CASE>(
                simd,
                (cand, glen, cp_len),
                &gbuf,
                target,
                &grp,
            );
        }
    }

    fn filter_prefix_delta16_symbol<const IGNORE_ASCII_CASE: bool>(
        self,
        (symbol_table, payload): (SectionSpan, SectionSpan),
        (lens, plens): (IndexedPackedU32<'_>, IndexedPackedU32<'_>),
        (len_range, target): (LenRange, &[u8]),
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let sym_view = self.fp.symbol_view(payload)?;
        self.fp.with_symbol_table(symbol_table, |table| {
            with_query_scratch(
                |s| &s.nfa_start,
                |tok0_buf| {
                    let tok0_lcp =
                        table.build_prefix_tok0_lcp::<IGNORE_ASCII_CASE>(target, tok0_buf);
                    dispatch!(Level::new(), simd => {
                        match table.width() {
                            SymbolWidth::U8 => self
                                .scan_delta16_prefix_symbol_width::<_, IGNORE_ASCII_CASE, true>(
                                    simd,
                                    (lens, plens, sym_view),
                                    (table, tok0_lcp),
                                    (len_range, target),
                                    out,
                                ),
                            SymbolWidth::U12 => self
                                .scan_delta16_prefix_symbol_width::<_, IGNORE_ASCII_CASE, false>(
                                    simd,
                                    (lens, plens, sym_view),
                                    (table, tok0_lcp),
                                    (len_range, target),
                                    out,
                                ),
                        }
                    });
                },
            );
        });
        Ok(())
    }

    fn filter_prefix_delta16_raw<const IGNORE_ASCII_CASE: bool>(
        self,
        payload: SectionSpan,
        (lens, plens): (IndexedPackedU32<'_>, IndexedPackedU32<'_>),
        (len_range, target): (LenRange, &[u8]),
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let raw_view = self.fp.raw_view(payload)?;
        let cp_len = self.fp.cp_len();
        dispatch!(Level::new(), simd => {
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
                let cand =
                unpack_group_and_filter_len(simd, lens, len_range, g, active, &mut gbuf.rlens);
                if cand == 0 {
                    continue;
                }
                let glen = raw_view.unpack_group_offsets(
                    g,
                    lens,
                    Some(plens),
                    &mut gbuf,
                    &mut grp.offs,
                );
                *out_word = delta16_prefix_word::<_, _, IGNORE_ASCII_CASE>(
                    simd,
                    (cand, glen, cp_len),
                    &gbuf,
                    target,
                    &grp,
                );
            }
        });
        Ok(())
    }

    fn filter_prefix_delta16<const IGNORE_ASCII_CASE: bool>(
        self,
        plens: IndexedPackedU32<'_>,
        len_range: LenRange,
        target: &[u8],
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let lens = self.fp.row_lens()?;
        let cp_len = self.fp.cp_len();
        match self.fp.layout.residuals {
            ResidualLayout::Symbol {
                symbol_table,
                payload,
            } => self.filter_prefix_delta16_symbol::<IGNORE_ASCII_CASE>(
                (symbol_table, payload),
                (lens, plens),
                (len_range, target),
                out,
            ),
            ResidualLayout::Raw { payload } => self.filter_prefix_delta16_raw::<IGNORE_ASCII_CASE>(
                payload,
                (lens, plens),
                (len_range, target),
                out,
            ),
            ResidualLayout::Radix { .. } => self.fp.with_radix_ctx(|ctx| {
                dispatch!(Level::new(), simd => {
                    let mut rbuf = RadixGroupBuf::new();
                    for (g, out_word) in self.groups(out) {
                        let active = self.active_word(g);
                        if active == 0 {
                            continue;
                        }
                        let cand = unpack_group_and_filter_len(
                            simd,
                            lens,
                            len_range,
                            g,
                            active,
                            &mut rbuf.lens.rlens,
                        );
                        if cand == 0 {
                            continue;
                        }
                        let glen = rbuf.unpack(ctx, g, lens, Some(plens));
                        let grp = Delta16RadixGroup {
                            ctx,
                            base: g * PACKED_GROUP_SIZE,
                            spans: &rbuf.spans,
                        };
                        *out_word = delta16_prefix_word::<_, _, IGNORE_ASCII_CASE>(
                            simd,
                            (cand, glen, cp_len),
                            &rbuf.lens,
                            target,
                            &grp,
                        );
                    }
                });
            }),
            ResidualLayout::Empty | ResidualLayout::RowLz { .. } => {
                unreachable!("caller checked delta16_supports_lcp_scan")
            }
        }
    }

    fn scan_ends_with_delta16_symbol_width<const IGNORE_ASCII_CASE: bool, const IS_U8: bool>(
        self,
        (lens, plens, sym_view): (
            IndexedPackedU32<'_>,
            IndexedPackedU32<'_>,
            crate::page::repr::SymbolPayloadView<'_>,
        ),
        (table, verdicts, cp, suffix, min_rlen): (&SymbolTable, &[Verdict], &[u8], &[u8], u32),
        out: &mut [u64],
    ) {
        let mut gbuf = GroupLens::new();
        let mut tok_offs = [0usize; PACKED_GROUP_SIZE + 1];
        let mut walk_buf = Vec::new();
        for (g, out_word) in self.groups(out) {
            let active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offs);
            let (mut bits, undecided) = scan_ends_with_delta16_symbol_verdicts::<IS_U8>(
                active,
                sym_view.stream,
                verdicts,
                &tok_offs,
            );
            if undecided != 0 {
                bits |= resolve_ends_with_delta16_symbol_undecided::<IGNORE_ASCII_CASE>(
                    (table, sym_view.stream, cp, suffix, min_rlen),
                    (g, lens, plens),
                    (&mut gbuf, &tok_offs),
                    undecided,
                    &mut walk_buf,
                );
            }
            *out_word = bits;
        }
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
                    match table.width() {
                        SymbolWidth::U8 => self
                            .scan_ends_with_delta16_symbol_width::<IGNORE_ASCII_CASE, true>(
                                (lens, plens, sym_view),
                                (table, verdicts, cp, suffix, min_rlen),
                                out,
                            ),
                        SymbolWidth::U12 => self
                            .scan_ends_with_delta16_symbol_width::<IGNORE_ASCII_CASE, false>(
                                (lens, plens, sym_view),
                                (table, verdicts, cp, suffix, min_rlen),
                                out,
                            ),
                    }
                },
            );
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Bound;

    use crate::{CodecConfig, EncodeInput, FrseCodec, FrsePage};

    fn expected_bitmap(
        rows: &[Option<Vec<u8>>],
        range: std::ops::Range<usize>,
        mask: Option<&[u64]>,
        mut pred: impl FnMut(Option<&[u8]>) -> bool,
    ) -> Vec<u64> {
        let len = range.len();
        let mut out = vec![0u64; len.div_ceil(64)];
        for (i, row) in rows[range].iter().enumerate() {
            if let Some(m) = mask
                && ((m[i >> 6] >> (i & 63)) & 1) == 0
            {
                continue;
            }
            if pred(row.as_deref()) {
                out[i >> 6] |= 1u64 << (i & 63);
            }
        }
        out
    }

    fn assert_delta16_probe_parity(
        page: FrsePage<'_>,
        rows: &[Option<Vec<u8>>],
        r: &std::ops::Range<usize>,
        mask: Option<&[u64]>,
        probe: &[u8],
        out: &mut Vec<u64>,
    ) {
        let r_u32 = u32::try_from(r.start).expect("fits")..u32::try_from(r.end).expect("fits");
        let build = |ci: bool| {
            let mut f = page.filter().with_row_range(r_u32.clone());
            if let Some(m) = mask {
                f = f.with_selection_mask(m);
            }
            if ci { f.ignore_ascii_case() } else { f }
        };
        let eq_slice = |a: &[u8], b: &[u8], ci: bool| {
            if ci {
                a.eq_ignore_ascii_case(b)
            } else {
                a == b
            }
        };
        for ci in [false, true] {
            out.fill(u64::MAX);
            build(ci).eq(probe, out).expect("eq");
            assert_eq!(
                *out,
                expected_bitmap(rows, r.clone(), mask, |v| {
                    v.is_some_and(|s| eq_slice(s, probe, ci))
                })
            );
            out.fill(u64::MAX);
            build(ci).starts_with(probe, out).expect("starts_with");
            assert_eq!(
                *out,
                expected_bitmap(rows, r.clone(), mask, |v| {
                    v.is_some_and(|s| {
                        s.len() >= probe.len() && eq_slice(&s[..probe.len()], probe, ci)
                    })
                })
            );
            out.fill(u64::MAX);
            build(ci).ends_with(probe, out).expect("ends_with");
            assert_eq!(
                *out,
                expected_bitmap(rows, r.clone(), mask, |v| {
                    v.is_some_and(|s| {
                        s.len() >= probe.len() && eq_slice(&s[s.len() - probe.len()..], probe, ci)
                    })
                })
            );
            out.fill(u64::MAX);
            build(ci).contains(probe, out).expect("contains");
            assert_eq!(
                *out,
                expected_bitmap(rows, r.clone(), mask, |v| {
                    v.is_some_and(|s| {
                        probe.is_empty() || s.windows(probe.len()).any(|w| eq_slice(w, probe, ci))
                    })
                })
            );
        }
        out.fill(u64::MAX);
        build(false).lt(probe, out).expect("lt");
        assert_eq!(
            *out,
            expected_bitmap(rows, r.clone(), mask, |v| v.is_some_and(|s| s < probe))
        );
        out.fill(u64::MAX);
        build(false).ge(probe, out).expect("ge");
        assert_eq!(
            *out,
            expected_bitmap(rows, r.clone(), mask, |v| v.is_some_and(|s| s >= probe))
        );
    }

    fn assert_delta16_between_and_in_parity(
        page: FrsePage<'_>,
        rows: &[Option<Vec<u8>>],
        r: &std::ops::Range<usize>,
        mask: Option<&[u64]>,
        (lo, hi): (&[u8], &[u8]),
        in_lists: &[Vec<Vec<u8>>],
    ) {
        let mut out = vec![u64::MAX; 16];
        let r_u32 = u32::try_from(r.start).expect("fits")..u32::try_from(r.end).expect("fits");
        for (b_lo, b_hi) in [
            (Bound::Included(lo), Bound::Included(hi)),
            (Bound::Excluded(lo), Bound::Excluded(hi)),
            (Bound::Included(lo), Bound::Excluded(hi)),
        ] {
            let mut f = page.filter().with_row_range(r_u32.clone());
            if let Some(m) = mask {
                f = f.with_selection_mask(m);
            }
            out.fill(u64::MAX);
            f.between(b_lo, b_hi, &mut out).expect("between");
            let exp = expected_bitmap(rows, r.clone(), mask, |v| {
                v.is_some_and(|s| {
                    let ok_lo = match b_lo {
                        Bound::Included(b) => s >= b,
                        Bound::Excluded(b) => s > b,
                        Bound::Unbounded => true,
                    };
                    let ok_hi = match b_hi {
                        Bound::Included(b) => s <= b,
                        Bound::Excluded(b) => s < b,
                        Bound::Unbounded => true,
                    };
                    ok_lo && ok_hi
                })
            });
            assert_eq!(out, exp);
        }
        for list in in_lists {
            let refs: Vec<&[u8]> = list.iter().map(Vec::as_slice).collect();
            for ci in [false, true] {
                let mut f = page.filter().with_row_range(r_u32.clone());
                if let Some(m) = mask {
                    f = f.with_selection_mask(m);
                }
                if ci {
                    f = f.ignore_ascii_case();
                }
                out.fill(u64::MAX);
                f.in_values(&refs, &mut out).expect("in_values");
                let exp = expected_bitmap(rows, r.clone(), mask, |v| {
                    v.is_some_and(|s| {
                        refs.iter().any(|&n| {
                            if ci {
                                s.eq_ignore_ascii_case(n)
                            } else {
                                s == n
                            }
                        })
                    })
                });
                assert_eq!(out, exp);
            }
        }
    }

    fn assert_delta16_full_filter_parity(
        page: FrsePage<'_>,
        rows: &[Option<Vec<u8>>],
        probes: &[&[u8]],
        in_lists: &[Vec<Vec<u8>>],
        ranges: &[std::ops::Range<usize>],
    ) {
        let mut out = vec![u64::MAX; 16];
        for r in ranges {
            let words = r.len().div_ceil(64);
            let mask_dense = vec![0xAAAA_5555_AAAA_5555u64; words];
            let mut mask_sparse = vec![0u64; words];
            for idx in [0usize, 1, 15, 16, 31, 63] {
                if idx < r.len() {
                    mask_sparse[idx >> 6] |= 1u64 << (idx & 63);
                }
            }
            for mask in [
                None,
                Some(mask_dense.as_slice()),
                Some(mask_sparse.as_slice()),
            ] {
                for &probe in probes {
                    assert_delta16_probe_parity(page, rows, r, mask, probe, &mut out);
                }
                assert_delta16_between_and_in_parity(
                    page,
                    rows,
                    r,
                    mask,
                    (probes[0].min(probes[1]), probes[0].max(probes[1])),
                    in_lists,
                );
            }
        }
    }

    fn delta16_test_configs() -> Vec<CodecConfig> {
        #[cfg(feature = "ablation")]
        {
            [256u16, 1024u16]
                .into_iter()
                .map(|n| CodecConfig::default().with_symbols_max(n).expect("valid"))
                .collect()
        }
        #[cfg(not(feature = "ablation"))]
        {
            vec![CodecConfig::default()]
        }
    }

    #[test]
    fn delta16_symbol_u8_u12_edge_cases_nulls_empty_exact_cp_and_duplicates() {
        let domains = ["api.svc-01.example.com", "cdn.svc-02.example.com"];
        let sections = ["orders", "products", "accounts"];
        let rows: Vec<Option<Vec<u8>>> = (0..135usize)
            .map(|i| match i {
                0 | 20 => None,
                16 | 37 => Some(Vec::new()),
                32 | 55 => Some(b"https://".to_vec()),
                25 => Some(b"https://zzz-outlier/reset".to_vec()),
                _ => {
                    let d = domains[(i / 48) % domains.len()];
                    let s = sections[(i / 16) % sections.len()];
                    let id = if i == 11 || i == 71 { i - 1 } else { i };
                    Some(format!("https://{d}/v2/{s}/item-{id:05}?lang=en").into_bytes())
                }
            })
            .collect();
        let slices: Vec<Vec<u8>> = rows.iter().map(|r| r.clone().unwrap_or_default()).collect();
        let refs: Vec<&[u8]> = slices.iter().map(Vec::as_slice).collect();
        let mut validity = vec![0u8; rows.len().div_ceil(8)];
        for (i, r) in rows.iter().enumerate() {
            if r.is_some() {
                validity[i >> 3] |= 1u8 << (i & 7);
            }
        }

        let mut in_large: Vec<Vec<u8>> = (0..40)
            .filter_map(|k| rows[(k * 3) % rows.len()].clone())
            .collect();
        in_large.push(b"https://missing.example.com/nope".to_vec());
        let in_lists = [
            vec![b"".to_vec()],
            vec![b"https://".to_vec()],
            vec![
                b"".to_vec(),
                b"https://".to_vec(),
                slices[10].clone(),
                b"https://API.SVC-01.EXAMPLE.COM/v2/orders/item-00010?lang=en".to_vec(),
            ],
            in_large,
        ];
        let probes: &[&[u8]] = &[
            b"",
            b"https://",
            b"https://api.svc-01.example.com/v2/orders/",
            b"https://api.svc-01.example.com/v2/orders/item-00010?lang=en",
            b"https://cdn.svc-02.example.com/v2/products/",
            b"?lang=en",
            b"item-00010?lang=en",
            b"/v2/orders/",
            b"svc-01.example.com/v2/orders/item-",
            b"https://zzz",
            b"not_present_anywhere",
        ];

        for cfg in delta16_test_configs() {
            let buf = FrseCodec::with_config(cfg)
                .encode_with(EncodeInput::slices(&refs).with_validity(&validity))
                .expect("encode delta16");
            assert_delta16_full_filter_parity(
                buf.as_page(),
                &rows,
                probes,
                &in_lists,
                &[0..135, 0..1, 1..17, 15..33, 63..135],
            );
        }
    }
}
