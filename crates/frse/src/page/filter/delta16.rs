use std::cmp::Ordering;
use std::ops::{Bound, ControlFlow};

use super::scan::{FramedScan, LenRange, bytes_eq, eval_lanes, unpack_group_and_filter_len};
use crate::codecs::symbol::{SuffixMatch, SymbolTable};
use crate::errors::FrseError;
use crate::page::layout::{DELTA16_GROUP_SIZE, ResidualLayout, SectionSpan};
use crate::page::repr::{GroupLens, RadixGroupBuf, delta16_backward_walk};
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
pub(super) fn quarter_min_plen_tail(
    plens: &[u32; PACKED_GROUP_SIZE],
    q_start: usize,
    q_len: usize,
) -> u32 {
    if q_len == DELTA16_GROUP_SIZE {
        // Explicit contiguous 4-wide tree min over `p[1..16]` so LLVM emits contiguous 128-bit
        // `ldr q` + `umin` + `uminv` instead of strided `ld4` de-interleaving loads.
        let p = &plens[q_start..q_start + DELTA16_GROUP_SIZE];
        let m01 = [p[4], p[1].min(p[5]), p[2].min(p[6]), p[3].min(p[7])];
        let m23 = [
            p[8].min(p[12]),
            p[9].min(p[13]),
            p[10].min(p[14]),
            p[11].min(p[15]),
        ];
        let m = [
            m01[0].min(m23[0]),
            m01[1].min(m23[1]),
            m01[2].min(m23[2]),
            m01[3].min(m23[3]),
        ];
        m[0].min(m[1]).min(m[2].min(m[3]))
    } else if q_len > 1 {
        plens[q_start + 1..q_start + q_len]
            .iter()
            .copied()
            .min()
            .expect("q_len > 1 guarantees a non-empty tail slice")
    } else {
        u32::MAX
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
    // Hot per-row range step: debug-only check since `state.1 <= bound.len()` and `plen <= state.1`.
    debug_assert!(
        plen <= bound.len(),
        "delta16_step_bound requires plen <= bound.len()"
    );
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
fn eval_bound_ord(bound: Bound<&[u8]>, is_upper: bool, ord: Ordering) -> bool {
    match (bound, is_upper) {
        (Bound::Unbounded, _) => true,
        (Bound::Included(_), false) => ord != Ordering::Less,
        (Bound::Excluded(_), false) => ord == Ordering::Greater,
        (Bound::Included(_), true) => ord != Ordering::Greater,
        (Bound::Excluded(_), true) => ord == Ordering::Less,
    }
}

#[derive(Clone, Copy)]
struct BetweenQuery<'a> {
    lower: Bound<&'a [u8]>,
    upper: Bound<&'a [u8]>,
    empty_matches: bool,
    exact_cp_matches: bool,
}

/// Iterate each active 16-row `Delta16` quarter `(q_start, q_len, q_mask)` within a 64-row group.
#[inline(always)]
pub(super) fn for_each_delta16_quarter(
    mask: u64,
    glen: usize,
    mut f: impl FnMut(usize, usize, u16) -> u64,
) -> u64 {
    let mut bits = 0u64;
    let mut q_start = 0usize;
    while q_start < glen {
        let q_len = (glen - q_start).min(DELTA16_GROUP_SIZE);
        let q_mask = u16::try_from((mask >> q_start) & ((1u64 << q_len) - 1))
            .expect("q_len <= DELTA16_GROUP_SIZE (16) fits in u16");
        if q_mask != 0 {
            bits |= f(q_start, q_len, q_mask);
        }
        q_start += DELTA16_GROUP_SIZE;
    }
    bits
}

#[inline(always)]
fn eval_delta16_bound_anchor(
    bound: Bound<&[u8]>,
    is_upper: bool,
    cmp_plen0: impl FnOnce(&[u8]) -> (Ordering, usize),
) -> (bool, (Ordering, usize)) {
    match bound {
        Bound::Unbounded => (true, (Ordering::Equal, 0)),
        Bound::Included(b) | Bound::Excluded(b) => {
            let res = if b.is_empty() {
                (Ordering::Greater, 0)
            } else {
                cmp_plen0(b)
            };
            (eval_bound_ord(bound, is_upper, res.0), res)
        }
    }
}

type BetweenAnchor = ((Ordering, usize), (Ordering, usize), u64);

#[inline(always)]
fn eval_delta16_between_anchor(
    (q_start, q_len, q_active): (usize, usize, u16),
    gbuf: &GroupLens,
    query: BetweenQuery<'_>,
    cmp_suffix: &mut impl FnMut(usize, &[u8]) -> (Ordering, usize),
) -> ControlFlow<u64, BetweenAnchor> {
    let min_plen = quarter_min_plen_tail(&gbuf.plens, q_start, q_len) as usize;
    let (lo_ok, lo_state) =
        eval_delta16_bound_anchor(query.lower, false, |lo| cmp_suffix(q_start, lo));
    if !lo_ok && min_plen > lo_state.1 {
        return ControlFlow::Break(0);
    }
    let (hi_ok, hi_state) =
        eval_delta16_bound_anchor(query.upper, true, |hi| cmp_suffix(q_start, hi));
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
        lane0_bit = u64::from((q_active & 1) != 0) << q_start;
    }
    ControlFlow::Continue((lo_state, hi_state, lane0_bit))
}

#[inline(always)]
fn eval_delta16_between_tail(
    (q_start, start_off, last_off, q_active, cp_len): (usize, usize, usize, u16, u32),
    gbuf: &GroupLens,
    query: BetweenQuery<'_>,
    (mut lo_state, mut hi_state): ((Ordering, usize), (Ordering, usize)),
    cmp_suffix: &mut impl FnMut(usize, &[u8]) -> (Ordering, usize),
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
        let mut step = |bound: Bound<&[u8]>, is_upper: bool, st: &mut (Ordering, usize)| match bound
        {
            Bound::Unbounded => true,
            Bound::Included(b) | Bound::Excluded(b) => {
                let ord = delta16_step_bound(st, plen, s_len, b, |rem| cmp_suffix(lane, rem));
                eval_bound_ord(bound, is_upper, ord)
            }
        };
        let lo_ok = step(query.lower, false, &mut lo_state);
        let hi_ok = step(query.upper, true, &mut hi_state);
        if ((q_active >> off) & 1) != 0 && lo_ok && hi_ok {
            bits |= 1u64 << lane;
        }
    }
    bits
}

#[inline]
fn delta16_between_word(
    (active, glen, cp_len): (u64, usize, u32),
    gbuf: &GroupLens,
    query: BetweenQuery<'_>,
    mut cmp_suffix: impl FnMut(usize, &[u8]) -> (Ordering, usize),
) -> u64 {
    for_each_delta16_quarter(active, glen, |q_start, q_len, q_active| {
        let last_off = (u16::BITS - 1 - q_active.leading_zeros()) as usize;
        let (mut bits, lo_state, hi_state, start_off) = if gbuf.rlens[q_start] > cp_len {
            match eval_delta16_between_anchor(
                (q_start, q_len, q_active),
                gbuf,
                query,
                &mut cmp_suffix,
            ) {
                ControlFlow::Break(q_bits) => return q_bits,
                ControlFlow::Continue((lo, hi, lane0_bit)) => (lane0_bit, lo, hi, 1usize),
            }
        } else {
            (0u64, (Ordering::Equal, 0), (Ordering::Equal, 0), 0usize)
        };
        bits |= eval_delta16_between_tail(
            (q_start, start_off, last_off, q_active, cp_len),
            gbuf,
            query,
            (lo_state, hi_state),
            &mut cmp_suffix,
        );
        bits
    })
}

pub(super) struct Delta16SymbolGroup<'a> {
    pub(super) table: &'a SymbolTable,
    pub(super) stream: &'a [u8],
    pub(super) tok_offs: [usize; PACKED_GROUP_SIZE + 1],
}

impl Delta16SymbolGroup<'_> {
    #[inline(always)]
    fn cmp_suffix_lcp(&self, lane: usize, rem: &[u8]) -> (Ordering, usize) {
        self.table.early_exit_cmp_lcp::<false, false>(
            self.stream,
            self.tok_offs[lane]..self.tok_offs[lane + 1],
            rem,
        )
    }

    #[inline(always)]
    fn suffix_lcp<const IGNORE_ASCII_CASE: bool>(&self, lane: usize, rem: &[u8]) -> usize {
        self.table
            .early_exit_cmp_lcp::<IGNORE_ASCII_CASE, true>(
                self.stream,
                self.tok_offs[lane]..self.tok_offs[lane + 1],
                rem,
            )
            .1
    }
}

#[inline]
fn delta16_prefix_word(
    (cand, glen, cp_len): (u64, usize, u32),
    gbuf: &GroupLens,
    target: &[u8],
    mut suffix_lcp: impl FnMut(usize, &[u8]) -> usize,
) -> u64 {
    for_each_delta16_quarter(cand, glen, |q_start, q_len, q_cand| {
        let last_off = (u16::BITS - 1 - q_cand.leading_zeros()) as usize;
        let mut bits = 0u64;
        let (mut prev_lcp, start_off) = if gbuf.rlens[q_start] > cp_len {
            let lcp0 = suffix_lcp(q_start, target);
            let min_plen = quarter_min_plen_tail(&gbuf.plens, q_start, q_len) as usize;
            if lcp0 == target.len() {
                if !target.is_empty() && min_plen >= target.len() {
                    return u64::from(q_cand) << q_start;
                }
                if (q_cand & 1) != 0 {
                    bits |= 1u64 << q_start;
                }
            } else if min_plen > lcp0 {
                return 0;
            }
            (lcp0, 1usize)
        } else {
            (0usize, 0usize)
        };
        for off in start_off..=last_off {
            let lane = q_start + off;
            if gbuf.rlens[lane] <= cp_len {
                continue;
            }
            let plen = gbuf.plens[lane] as usize;
            let cur_lcp =
                delta16_step_lcp(&mut prev_lcp, plen, target, |rem| suffix_lcp(lane, rem));
            if ((q_cand >> off) & 1) != 0 && cur_lcp == target.len() {
                bits |= 1u64 << lane;
            }
        }
        bits
    })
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
    let plen = gbuf.plens[lane] as usize;
    let (body_len, s_len) = (rlen - cp_len, rlen - cp_len - plen);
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
    let Some(suf_end) = suffix.len().checked_sub(s_len) else {
        // Only reachable on corrupt `open_trusted` pages where suffix tokens decoded fewer than
        // `s_len` bytes (e.g., zeroed `SymbolTable`), causing `NeedPrefix` despite `s_len > suffix.len()`.
        return false;
    };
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
            let (lo, hi) = (pk.max(check_start), needed);
            if lo < hi {
                let dec_len = hi - pk;
                walk_buf.resize(dec_len, 0);
                let decoded = table.decode_prefix_exact(
                    stream,
                    tok_offs[k]..tok_offs[k + 1],
                    &mut walk_buf[..dec_len],
                );
                if decoded < dec_len {
                    return ControlFlow::Break(false);
                }
                let (suf_lo, suf_hi) = (suf_end - (plen - lo), suf_end - (plen - hi));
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

#[inline]
fn resolve_ends_with_delta16_symbol_undecided<const IGNORE_ASCII_CASE: bool>(
    (table, stream, cp, suffix, min_rlen): (&SymbolTable, &[u8], &[u8], &[u8], u32),
    (g, lens, plens): (usize, IndexedPackedU32<'_>, IndexedPackedU32<'_>),
    (gbuf, tok_offs): (&mut GroupLens, &[usize; PACKED_GROUP_SIZE + 1]),
    mut undecided: u64,
    walk_buf: &mut Vec<u8>,
) -> u64 {
    let (mut bits, mut need_prefix) = (0u64, 0u64);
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
    bits | eval_lanes(need_prefix, |lane| {
        gbuf.rlens[lane] >= min_rlen
            && delta16_symbol_ends_with_across_prefix::<IGNORE_ASCII_CASE>(
                (table, stream, cp, suffix),
                (gbuf, tok_offs),
                lane,
                walk_buf,
            )
    })
}

impl FramedScan<'_> {
    pub(super) fn scan_delta16_symbol(
        self,
        (symbol_table, payload): (SectionSpan, SectionSpan),
        plens: IndexedPackedU32<'_>,
        len_filter: Option<LenRange>,
        out: &mut [u64],
        mut eval_word: impl FnMut((u64, usize, u32), &GroupLens, &Delta16SymbolGroup<'_>) -> u64,
    ) -> Result<(), FrseError> {
        let lens = self.fp.row_lens()?;
        let sym_view = self.fp.symbol_view(payload)?;
        let cp_len = self.fp.cp_len();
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
                let (cand, glen) = match len_filter {
                    Some(lr) => {
                        let c = unpack_group_and_filter_len(lens, lr, g, active, &mut gbuf.rlens);
                        if c == 0 {
                            continue;
                        }
                        (c, plens.unpack_group(g, &mut gbuf.plens))
                    }
                    None => (active, gbuf.unpack(g, lens, Some(plens))),
                };
                let _ = sym_view.unpack_group_tok_offsets(g, &mut grp.tok_offs);
                *out_word |= eval_word((cand, glen, cp_len), &gbuf, &grp);
            }
        });
        Ok(())
    }

    fn scan_delta16_radix(
        self,
        plens: IndexedPackedU32<'_>,
        len_filter: Option<LenRange>,
        out: &mut [u64],
        mut eval_word: impl FnMut(
            (u64, usize, u32),
            &GroupLens,
            &mut dyn FnMut(usize, &[u8]) -> (Ordering, usize),
        ) -> u64,
    ) -> Result<(), FrseError> {
        let lens = self.fp.row_lens()?;
        let cp_len = self.fp.cp_len();
        self.fp.with_radix_ctx(|ctx| {
            let mut rbuf = RadixGroupBuf::new();
            for (g, out_word) in self.groups(out) {
                let active = self.active_word(g);
                if active == 0 {
                    continue;
                }
                let cand = match len_filter {
                    Some(lr) => {
                        let c =
                            unpack_group_and_filter_len(lens, lr, g, active, &mut rbuf.lens.rlens);
                        if c == 0 {
                            continue;
                        }
                        c
                    }
                    None => active,
                };
                let glen = rbuf.unpack(ctx, g, lens, Some(plens));
                let gstart = g * PACKED_GROUP_SIZE;
                let mut cmp = |lane: usize, rem: &[u8]| {
                    ctx.row_cmp_lcp(
                        gstart + lane,
                        rbuf.res_lens[lane] as usize,
                        rbuf.spans[lane],
                        rem,
                    )
                };
                *out_word |= eval_word((cand, glen, cp_len), &rbuf.lens, &mut cmp);
            }
        })
    }

    pub(super) fn filter_between_delta16(
        self,
        plens: IndexedPackedU32<'_>,
        (lower, upper): (Bound<&[u8]>, Bound<&[u8]>),
        (empty_matches, exact_cp_matches): (bool, bool),
        out: &mut [u64],
    ) -> Result<bool, FrseError> {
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
            } => self.scan_delta16_symbol(
                (symbol_table, payload),
                plens,
                None,
                out,
                |meta, gbuf, grp| {
                    delta16_between_word(meta, gbuf, query, |l, r| grp.cmp_suffix_lcp(l, r))
                },
            )?,
            ResidualLayout::Radix { .. } => {
                self.scan_delta16_radix(plens, None, out, |meta, gbuf, cmp| {
                    delta16_between_word(meta, gbuf, query, cmp)
                })?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    pub(super) fn dispatch_prefix_delta16<const IGNORE_ASCII_CASE: bool>(
        self,
        plens: IndexedPackedU32<'_>,
        len_range: LenRange,
        target: &[u8],
        out: &mut [u64],
    ) -> Result<bool, FrseError> {
        match self.fp.layout.residuals {
            ResidualLayout::Symbol {
                symbol_table,
                payload,
            } => self.scan_delta16_symbol(
                (symbol_table, payload),
                plens,
                Some(len_range),
                out,
                |meta, gbuf, grp| {
                    delta16_prefix_word(meta, gbuf, target, |l, r| {
                        grp.suffix_lcp::<IGNORE_ASCII_CASE>(l, r)
                    })
                },
            )?,
            ResidualLayout::Radix { .. } if !IGNORE_ASCII_CASE => {
                self.scan_delta16_radix(plens, Some(len_range), out, |meta, gbuf, cmp| {
                    delta16_prefix_word(meta, gbuf, target, |l, r| cmp(l, r).1)
                })?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    pub(super) fn filter_ends_with_delta16_symbol<const IGNORE_ASCII_CASE: bool>(
        self,
        plens: IndexedPackedU32<'_>,
        suffix: &[u8],
        min_rlen: u32,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let lens = self.fp.row_lens()?;
        let cp = self.fp.const_prefix();
        let mut gbuf = GroupLens::new();
        let mut walk_buf = Vec::new();
        self.run_symbol_verdict_query::<true, false, true>(
            (None, None, false),
            out,
            |t, v| {
                let _ = t.build_suffix_verdicts(suffix, IGNORE_ASCII_CASE, v);
            },
            |table, stream, g, und, _, offs| {
                resolve_ends_with_delta16_symbol_undecided::<IGNORE_ASCII_CASE>(
                    (table, stream, cp, suffix, min_rlen),
                    (g, lens, plens),
                    (&mut gbuf, offs),
                    und,
                    &mut walk_buf,
                )
            },
        )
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

    #[test]
    fn quarter_min_plen_tail_matches_scalar_reference_all_positions() {
        use super::{DELTA16_GROUP_SIZE, PACKED_GROUP_SIZE, quarter_min_plen_tail};

        for q_start in [0usize, 16, 32, 48] {
            for q_len in 0..=DELTA16_GROUP_SIZE {
                let mut plens = [100u32; PACKED_GROUP_SIZE];
                // Leader `plens[q_start] == 0` must always be ignored.
                plens[q_start] = 0;
                if q_len <= 1 {
                    assert_eq!(quarter_min_plen_tail(&plens, q_start, q_len), u32::MAX);
                    continue;
                }
                for min_lane in 1..q_len {
                    plens.fill(100);
                    plens[q_start] = 0;
                    plens[q_start + min_lane] = 7;
                    assert_eq!(
                        quarter_min_plen_tail(&plens, q_start, q_len),
                        7,
                        "q_start={q_start}, q_len={q_len}, min_lane={min_lane}"
                    );
                }
            }
        }
    }
}
