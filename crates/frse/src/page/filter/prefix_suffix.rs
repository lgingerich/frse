use std::ops::Range;

use super::delta16::delta16_supports_lcp_scan;
use super::scan::{
    FramedScan, LenRange, PageScan, TokenProbe, ascii_ci_word4, ascii_ci_word8, bytes_eq,
    has_prefix_needle_overlap, with_query_scratch,
};
use crate::codecs::Verdict;
use crate::codecs::symbol::{SymbolTable, SymbolWidth};
use crate::errors::FrseError;
use crate::page::layout::ResidualLayout;
use crate::page::repr::{PageKind, SymbolPayloadView};
use crate::util::bytes::next_prefix_upper_bound;
use crate::util::wire::PACKED_GROUP_SIZE;

// ================================================================================================
// Prefix / Suffix (`starts_with`, `ends_with`)
// ================================================================================================

impl PageScan<'_> {
    pub(super) fn starts_with(self, prefix: &[u8], out: &mut Vec<u64>) -> Result<(), FrseError> {
        if !self.prepare_output(out) {
            return Ok(());
        }
        if prefix.is_empty() {
            return self.all_active_valid(out);
        }
        if self.page.is_ascii() && !prefix.is_ascii() {
            return Ok(());
        }
        match self.page.kind() {
            PageKind::WholeDict(wd) if !self.ignore_ascii_case => {
                let dict_page = wd.dict_page();
                let start = dict_page.sorted_partition_point_lt(prefix)?;
                let end = with_query_scratch(
                    |s| &s.packed_needle,
                    |upper_buf| match next_prefix_upper_bound(prefix, upper_buf) {
                        Some(hi) => dict_page.sorted_partition_point_lt(hi),
                        None => Ok(wd.dict_count()),
                    },
                )?;
                if start >= end {
                    return Ok(());
                }
                self.project_whole_dict(wd, |ids, active| {
                    ids.filter_id_range(start..end, active, out);
                })
            }
            PageKind::WholeDict(wd) => {
                self.filter_whole_dict_delegated(wd, out, |s, hits| s.starts_with(prefix, hits))
            }
            PageKind::Framed(fp) => {
                self.framed(fp)
                    .filter_starts_with(prefix, self.ignore_ascii_case, out)
            }
        }
    }

    pub(super) fn ends_with(self, suffix: &[u8], out: &mut Vec<u64>) -> Result<(), FrseError> {
        if !self.prepare_output(out) {
            return Ok(());
        }
        if suffix.is_empty() {
            return self.all_active_valid(out);
        }
        if self.page.is_ascii() && !suffix.is_ascii() {
            return Ok(());
        }
        match self.page.kind() {
            PageKind::WholeDict(wd) => {
                self.filter_whole_dict_delegated(wd, out, |s, hits| s.ends_with(suffix, hits))
            }
            PageKind::Framed(fp) => {
                self.framed(fp)
                    .filter_ends_with(suffix, self.ignore_ascii_case, out)
            }
        }
    }
}

#[inline(always)]
fn read_sym_tok<const IS_U8: bool>(table: &SymbolTable, stream: &[u8], idx: usize) -> usize {
    if IS_U8 {
        usize::from(stream[idx])
    } else {
        table.token_at_u12(stream, idx)
    }
}

/// Branchless first/last-token verdict scan for `Direct + Symbol` `starts_with` and non-straddling
/// `ends_with`: hoists `SymbolWidth::U8` vs `U12`, avoids `ROW_LENS` unpacking, and evaluates
/// full-active groups in a straight `0..64` loop.
#[inline(always)]
fn scan_symbol_token_verdicts<const IS_U8: bool, const PROBE_LAST: bool>(
    scan: FramedScan<'_>,
    (table, sym_view): (&SymbolTable, SymbolPayloadView<'_>),
    vbuf: &[Verdict],
    out: &mut [u64],
    mut check_undecided: impl FnMut(&SymbolTable, &[u8], Range<usize>) -> bool,
) {
    let stream = sym_view.stream;
    let mut tok_offsets = [0usize; PACKED_GROUP_SIZE + 1];
    for (g, out_word) in scan.groups(out) {
        let mut active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offsets);
        let (mut bits, mut undecided) = (0u64, 0u64);
        if active == u64::MAX {
            for lane in 0..PACKED_GROUP_SIZE {
                let s = tok_offsets[lane];
                let e = tok_offsets[lane + 1];
                if s < e {
                    let idx = if PROBE_LAST { e - 1 } else { s };
                    let v = vbuf[read_sym_tok::<IS_U8>(table, stream, idx)] as u64;
                    bits |= (v & 1) << lane;
                    undecided |= (v >> 1) << lane;
                }
            }
        } else {
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                let s = tok_offsets[lane];
                let e = tok_offsets[lane + 1];
                if s < e {
                    let idx = if PROBE_LAST { e - 1 } else { s };
                    let v = vbuf[read_sym_tok::<IS_U8>(table, stream, idx)] as u64;
                    bits |= (v & 1) << lane;
                    undecided |= (v >> 1) << lane;
                }
            }
        }
        while undecided != 0 {
            let lane = undecided.trailing_zeros() as usize;
            undecided &= undecided - 1;
            let toks = tok_offsets[lane]..tok_offsets[lane + 1];
            if check_undecided(table, stream, toks) {
                bits |= 1u64 << lane;
            }
        }
        *out_word = bits;
    }
}

fn cp_can_straddle_suffix(cp: &[u8], suffix: &[u8], ignore_ascii_case: bool) -> bool {
    if cp.is_empty() {
        return false;
    }
    (cp.len() >= suffix.len()
        && bytes_eq(&cp[cp.len() - suffix.len()..], suffix, ignore_ascii_case))
        || has_prefix_needle_overlap(cp, suffix, ignore_ascii_case)
}

impl FramedScan<'_> {
    fn scan_direct_symbol_affix<const PROBE_LAST: bool>(
        self,
        out: &mut [u64],
        build_verdicts: impl FnOnce(&SymbolTable, &mut Vec<Verdict>),
        mut check_undecided: impl FnMut(&SymbolTable, &[u8], Range<usize>) -> bool,
    ) -> Result<(), FrseError> {
        let ResidualLayout::Symbol {
            symbol_table,
            payload,
        } = self.fp.layout.residuals
        else {
            unreachable!("scan_direct_symbol_affix requires ResidualLayout::Symbol");
        };
        let sym_view = self.fp.symbol_view(payload)?;
        let max_active = self.max_active_rows();
        self.fp.with_symbol_table(symbol_table, |table| {
            // Skip `O(S)` verdict construction when `active_rows * 2 < S` (small pages, narrow
            // `with_row_range`, or sparse masks).
            if max_active.saturating_mul(2) < usize::from(table.symbol_count()) {
                let mut tok_offsets = [0usize; PACKED_GROUP_SIZE + 1];
                for (g, out_word) in self.groups(out) {
                    let mut active = self.active_word(g);
                    if active == 0 {
                        continue;
                    }
                    let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offsets);
                    let mut bits = 0u64;
                    while active != 0 {
                        let lane = active.trailing_zeros() as usize;
                        active &= active - 1;
                        let s = tok_offsets[lane];
                        let e = tok_offsets[lane + 1];
                        if s < e && check_undecided(table, sym_view.stream, s..e) {
                            bits |= 1u64 << lane;
                        }
                    }
                    *out_word = bits;
                }
                return;
            }
            with_query_scratch(
                |s| &s.verdicts,
                |vbuf| {
                    build_verdicts(table, vbuf);
                    if vbuf.iter().all(|&v| v == Verdict::Reject) {
                        return;
                    }
                    match table.width() {
                        SymbolWidth::U8 => scan_symbol_token_verdicts::<true, PROBE_LAST>(
                            self,
                            (table, sym_view),
                            vbuf,
                            out,
                            check_undecided,
                        ),
                        SymbolWidth::U12 => scan_symbol_token_verdicts::<false, PROBE_LAST>(
                            self,
                            (table, sym_view),
                            vbuf,
                            out,
                            check_undecided,
                        ),
                    }
                },
            );
        });
        Ok(())
    }

    fn filter_starts_with_direct_symbol(
        self,
        body_prefix: &[u8],
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        self.scan_direct_symbol_affix::<false>(
            out,
            |t, v| {
                let _ = if ignore_ascii_case {
                    t.build_prefix_ignore_ascii_case_verdicts(body_prefix, v)
                } else {
                    t.build_prefix_verdicts(body_prefix, v)
                };
            },
            |t, s, toks| {
                if ignore_ascii_case {
                    t.early_exit_starts_with::<true>(s, toks, body_prefix)
                } else {
                    t.early_exit_starts_with::<false>(s, toks, body_prefix)
                }
            },
        )
    }

    fn filter_starts_with_direct_residual(
        self,
        min_len: u32,
        body_prefix: &[u8],
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<bool, FrseError> {
        match self.fp.layout.residuals {
            ResidualLayout::Symbol { .. } => {
                self.filter_starts_with_direct_symbol(body_prefix, ignore_ascii_case, out)?;
            }
            ResidualLayout::Radix { .. } if ignore_ascii_case => {
                self.filter_starts_with_direct_radix::<true>(body_prefix, min_len, out)?;
            }
            ResidualLayout::Radix { .. } => {
                self.filter_starts_with_direct_radix::<false>(body_prefix, min_len, out)?;
            }
            ResidualLayout::RowLz { payload } => {
                self.filter_starts_with_direct_row_lz(
                    payload,
                    min_len,
                    body_prefix,
                    ignore_ascii_case,
                    out,
                )?;
            }
            ResidualLayout::Empty | ResidualLayout::Raw { .. } => return Ok(false),
        }
        Ok(true)
    }

    fn filter_starts_with(
        self,
        prefix: &[u8],
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let Some(len_range) = LenRange::at_least(prefix.len()) else {
            return Ok(());
        };
        if self
            .fp
            .row_lens()?
            .constant_value()
            .is_some_and(|c| c < len_range.min)
        {
            return Ok(());
        }
        let cp = self.fp.const_prefix();
        let body_prefix = if cp.is_empty() {
            prefix
        } else if prefix.len() <= cp.len() {
            if bytes_eq(&cp[..prefix.len()], prefix, ignore_ascii_case) {
                return self.filter_nonempty_active(out);
            }
            return Ok(());
        } else if bytes_eq(&prefix[..cp.len()], cp, ignore_ascii_case) {
            &prefix[cp.len()..]
        } else {
            return Ok(());
        };
        if self.fp.layout.radix_multi_prefix().is_some()
            && matches!(self.fp.layout.residuals, ResidualLayout::Radix { .. })
        {
            return self.filter_starts_with_radix_multi_prefix(prefix, ignore_ascii_case, out);
        }
        if let Some(plens) = self.fp.delta16_prefix_lens()? {
            if delta16_supports_lcp_scan(self.fp.layout.residuals) {
                return self.dispatch_prefix_delta16(
                    plens,
                    len_range,
                    body_prefix,
                    ignore_ascii_case,
                    out,
                );
            }
        } else if self.filter_starts_with_direct_residual(
            len_range.min,
            body_prefix,
            ignore_ascii_case,
            out,
        )? {
            return Ok(());
        }
        if ignore_ascii_case {
            let matcher = CiPrefix::new(prefix);
            if !matcher.try_filter_direct_raw(self, len_range, out)? {
                self.filter_rows(out, len_range, |row| matcher.matches(row))?;
            }
            Ok(())
        } else {
            let matcher = ExactPrefix::new(prefix);
            if !matcher.try_filter_direct_raw(self, len_range, out)? {
                self.filter_rows(out, len_range, |row| matcher.matches(row))?;
            }
            Ok(())
        }
    }

    fn filter_ends_with_direct_symbol(
        self,
        suffix: &[u8],
        ignore_ascii_case: bool,
        min_len: u32,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let cp = self.fp.const_prefix();
        if !cp_can_straddle_suffix(cp, suffix, ignore_ascii_case) {
            return self.scan_direct_symbol_affix::<true>(
                out,
                |t, v| {
                    if ignore_ascii_case {
                        let _ = t.build_suffix_ignore_ascii_case_verdicts(suffix, v);
                    } else {
                        let _ = t.build_suffix_verdicts(suffix, v);
                    }
                },
                |t, s, toks| {
                    if ignore_ascii_case {
                        t.early_exit_ends_with::<true>(s, toks, suffix)
                    } else {
                        t.early_exit_ends_with::<false>(s, toks, suffix)
                    }
                },
            );
        }
        let cp_plus_suf = cp.len().saturating_add(suffix.len());
        self.scan_direct_symbol_verdicts(
            out,
            (
                TokenProbe::Last,
                false,
                LenRange {
                    min: min_len,
                    max_incl: u32::MAX,
                },
            ),
            |t, v| {
                if ignore_ascii_case {
                    let _ = t.build_suffix_ignore_ascii_case_verdicts(suffix, v);
                } else {
                    let _ = t.build_suffix_verdicts(suffix, v);
                }
            },
            |table, stream, rlen, toks| {
                if (rlen as usize) < cp_plus_suf {
                    let body_len = rlen as usize - cp.len();
                    let cp_need = suffix.len() - body_len;
                    let matched = bytes_eq(
                        &cp[cp.len() - cp_need..],
                        &suffix[..cp_need],
                        ignore_ascii_case,
                    ) && (body_len == 0
                        || if ignore_ascii_case {
                            table.early_exit_eq::<true>(stream, toks, &suffix[cp_need..])
                        } else {
                            table.early_exit_eq::<false>(stream, toks, &suffix[cp_need..])
                        });
                    return Some(matched);
                }
                None
            },
            |t, s, _, toks| {
                if ignore_ascii_case {
                    t.early_exit_ends_with::<true>(s, toks, suffix)
                } else {
                    t.early_exit_ends_with::<false>(s, toks, suffix)
                }
            },
        )
    }

    fn filter_ends_with(
        self,
        suffix: &[u8],
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let Some(len_range) = LenRange::at_least(suffix.len()) else {
            return Ok(());
        };
        if self
            .fp
            .row_lens()?
            .constant_value()
            .is_some_and(|c| c < len_range.min)
        {
            return Ok(());
        }
        if let Some(plens) = self.fp.delta16_prefix_lens()? {
            if let ResidualLayout::Symbol {
                symbol_table,
                payload,
            } = self.fp.layout.residuals
            {
                return if ignore_ascii_case {
                    self.filter_ends_with_delta16_symbol::<true>(
                        (symbol_table, payload),
                        plens,
                        suffix,
                        len_range.min,
                        out,
                    )
                } else {
                    self.filter_ends_with_delta16_symbol::<false>(
                        (symbol_table, payload),
                        plens,
                        suffix,
                        len_range.min,
                        out,
                    )
                };
            }
        } else {
            match self.fp.layout.residuals {
                ResidualLayout::Symbol { .. } => {
                    return self.filter_ends_with_direct_symbol(
                        suffix,
                        ignore_ascii_case,
                        len_range.min,
                        out,
                    );
                }
                ResidualLayout::Radix { .. } => {
                    return if ignore_ascii_case {
                        self.filter_ends_with_direct_radix::<true>(suffix, len_range.min, out)
                    } else {
                        self.filter_ends_with_direct_radix::<false>(suffix, len_range.min, out)
                    };
                }
                ResidualLayout::Empty
                | ResidualLayout::Raw { .. }
                | ResidualLayout::RowLz { .. } => {}
            }
        }
        if ignore_ascii_case {
            let matcher = CiSuffix::new(suffix);
            if !matcher.try_filter_direct_raw(self, len_range, out)? {
                self.filter_rows(out, len_range, |row| matcher.matches(row))?;
            }
            Ok(())
        } else {
            let matcher = ExactSuffix::new(suffix);
            if !matcher.try_filter_direct_raw(self, len_range, out)? {
                self.filter_rows(out, len_range, |row| matcher.matches(row))?;
            }
            Ok(())
        }
    }
}

/// Inline zero-`memcmp` prefix matcher for `filter_rows` (single monomorphization across all
/// lengths).
#[derive(Clone, Copy)]
enum ExactPrefix<'a> {
    Len1(u8),
    Len2_3(u16, u8, u8),
    Len4_7(u32, u32, u8),
    Len8_15(u64, u64, u8),
    Len16(u128),
    Long(u128, &'a [u8]),
}

impl<'a> ExactPrefix<'a> {
    #[inline]
    fn new(prefix: &'a [u8]) -> Self {
        let len = prefix.len();
        match len {
            1 => Self::Len1(prefix[0]),
            2..=3 => Self::Len2_3(
                u16::from_ne_bytes(*prefix.first_chunk::<2>().expect("len >= 2")),
                prefix[len - 1],
                u8::try_from(len).expect("len in 2..=3 fits u8"),
            ),
            4..=7 => Self::Len4_7(
                u32::from_ne_bytes(*prefix.first_chunk::<4>().expect("len >= 4")),
                u32::from_ne_bytes(*prefix.last_chunk::<4>().expect("len >= 4")),
                u8::try_from(len).expect("len in 4..=7 fits u8"),
            ),
            8..=15 => Self::Len8_15(
                u64::from_ne_bytes(*prefix.first_chunk::<8>().expect("len >= 8")),
                u64::from_ne_bytes(*prefix.last_chunk::<8>().expect("len >= 8")),
                u8::try_from(len).expect("len in 8..=15 fits u8"),
            ),
            16 => Self::Len16(u128::from_ne_bytes(
                *prefix.first_chunk::<16>().expect("len == 16"),
            )),
            _ => {
                let (&h, rest) = prefix.split_first_chunk::<16>().expect("len > 16");
                Self::Long(u128::from_ne_bytes(h), rest)
            }
        }
    }

    #[inline(always)]
    fn matches(self, row: &[u8]) -> bool {
        match self {
            Self::Len1(b0) => row.first().copied() == Some(b0),
            Self::Len2_3(h, last, len) => {
                let n = usize::from(len);
                row.get(..n).is_some_and(|head| {
                    u16::from_ne_bytes(*head.first_chunk::<2>().expect("len >= 2")) == h
                        && head[n - 1] == last
                })
            }
            Self::Len4_7(h, t, len) => row.get(..usize::from(len)).is_some_and(|head| {
                u32::from_ne_bytes(*head.first_chunk::<4>().expect("len >= 4")) == h
                    && u32::from_ne_bytes(*head.last_chunk::<4>().expect("len >= 4")) == t
            }),
            Self::Len8_15(h, t, len) => row.get(..usize::from(len)).is_some_and(|head| {
                u64::from_ne_bytes(*head.first_chunk::<8>().expect("len >= 8")) == h
                    && u64::from_ne_bytes(*head.last_chunk::<8>().expect("len >= 8")) == t
            }),
            Self::Len16(target) => row
                .first_chunk::<16>()
                .is_some_and(|&c| u128::from_ne_bytes(c) == target),
            Self::Long(head, rest) => row.split_first_chunk::<16>().is_some_and(|(&c, tail)| {
                u128::from_ne_bytes(c) == head && tail.get(..rest.len()) == Some(rest)
            }),
        }
    }

    fn try_filter_direct_raw(
        self,
        scan: FramedScan<'_>,
        len_range: LenRange,
        out: &mut [u64],
    ) -> Result<bool, FrseError> {
        match self {
            Self::Len1(b0) => {
                scan.try_filter_direct_raw_nocp(len_range, out, |r| r.first().copied() == Some(b0))
            }
            Self::Len2_3(h, last, len) => {
                let n = usize::from(len);
                scan.try_filter_direct_raw_nocp(len_range, out, |r| {
                    r.get(..n).is_some_and(|head| {
                        u16::from_ne_bytes(*head.first_chunk::<2>().expect("len >= 2")) == h
                            && head[n - 1] == last
                    })
                })
            }
            Self::Len4_7(h, t, len) => {
                let n = usize::from(len);
                scan.try_filter_direct_raw_nocp(len_range, out, |r| {
                    r.get(..n).is_some_and(|head| {
                        u32::from_ne_bytes(*head.first_chunk::<4>().expect("len >= 4")) == h
                            && u32::from_ne_bytes(*head.last_chunk::<4>().expect("len >= 4")) == t
                    })
                })
            }
            Self::Len8_15(h, t, len) => {
                let n = usize::from(len);
                scan.try_filter_direct_raw_nocp(len_range, out, |r| {
                    r.get(..n).is_some_and(|head| {
                        u64::from_ne_bytes(*head.first_chunk::<8>().expect("len >= 8")) == h
                            && u64::from_ne_bytes(*head.last_chunk::<8>().expect("len >= 8")) == t
                    })
                })
            }
            Self::Len16(target) => scan.try_filter_direct_raw_nocp(len_range, out, |r| {
                r.first_chunk::<16>()
                    .is_some_and(|&c| u128::from_ne_bytes(c) == target)
            }),
            Self::Long(head, rest) => scan.try_filter_direct_raw_nocp(len_range, out, |r| {
                r.split_first_chunk::<16>().is_some_and(|(&c, tail)| {
                    u128::from_ne_bytes(c) == head && tail.get(..rest.len()) == Some(rest)
                })
            }),
        }
    }
}

#[derive(Clone, Copy)]
enum CiPrefix<'a> {
    Short(&'a [u8]),
    Len4_7(u32, u32, u32, u32, u8),
    Long(u64, u64, &'a [u8]),
}

impl<'a> CiPrefix<'a> {
    #[inline]
    fn new(prefix: &'a [u8]) -> Self {
        if let Some((&head, rest)) = prefix.split_first_chunk::<8>() {
            let (mask, target) = ascii_ci_word8(head);
            Self::Long(mask, target, rest)
        } else if let Some(&head) = prefix.first_chunk::<4>() {
            let (hm, ht) = ascii_ci_word4(head);
            let (tm, tt) = ascii_ci_word4(*prefix.last_chunk::<4>().expect("len >= 4"));
            Self::Len4_7(
                hm,
                ht,
                tm,
                tt,
                u8::try_from(prefix.len()).expect("len in 4..=7 fits u8"),
            )
        } else {
            Self::Short(prefix)
        }
    }

    #[inline(always)]
    fn matches(self, row: &[u8]) -> bool {
        match self {
            Self::Short(p) => row
                .get(..p.len())
                .is_some_and(|s| s.eq_ignore_ascii_case(p)),
            Self::Len4_7(hm, ht, tm, tt, len) => row.get(..usize::from(len)).is_some_and(|head| {
                (u32::from_ne_bytes(*head.first_chunk::<4>().expect("len >= 4")) | hm) == ht
                    && (u32::from_ne_bytes(*head.last_chunk::<4>().expect("len >= 4")) | tm) == tt
            }),
            Self::Long(mask, target, rest) => {
                row.split_first_chunk::<8>().is_some_and(|(&c, tail)| {
                    (u64::from_ne_bytes(c) | mask) == target
                        && (rest.is_empty()
                            || tail
                                .get(..rest.len())
                                .is_some_and(|s| s.eq_ignore_ascii_case(rest)))
                })
            }
        }
    }

    fn try_filter_direct_raw(
        self,
        scan: FramedScan<'_>,
        len_range: LenRange,
        out: &mut [u64],
    ) -> Result<bool, FrseError> {
        match self {
            Self::Short(p) => scan.try_filter_direct_raw_nocp(len_range, out, |r| {
                r.get(..p.len()).is_some_and(|s| s.eq_ignore_ascii_case(p))
            }),
            Self::Len4_7(hm, ht, tm, tt, len) => {
                let n = usize::from(len);
                scan.try_filter_direct_raw_nocp(len_range, out, |r| {
                    r.get(..n).is_some_and(|head| {
                        (u32::from_ne_bytes(*head.first_chunk::<4>().expect("len >= 4")) | hm) == ht
                            && (u32::from_ne_bytes(*head.last_chunk::<4>().expect("len >= 4")) | tm)
                                == tt
                    })
                })
            }
            Self::Long(mask, target, rest) => {
                scan.try_filter_direct_raw_nocp(len_range, out, |r| {
                    r.split_first_chunk::<8>().is_some_and(|(&c, tail)| {
                        (u64::from_ne_bytes(c) | mask) == target
                            && (rest.is_empty()
                                || tail
                                    .get(..rest.len())
                                    .is_some_and(|s| s.eq_ignore_ascii_case(rest)))
                    })
                })
            }
        }
    }
}

#[derive(Clone, Copy)]
enum ExactSuffix<'a> {
    Len1(u8),
    Len2_3(u8, u16, u8),
    Len4_7(u32, u32, u8),
    Len8_15(u64, u64, u8),
    Len16(u128),
    Long(&'a [u8], u128),
}

impl<'a> ExactSuffix<'a> {
    #[inline]
    fn new(suffix: &'a [u8]) -> Self {
        let len = suffix.len();
        match len {
            1 => Self::Len1(suffix[0]),
            2..=3 => Self::Len2_3(
                suffix[0],
                u16::from_ne_bytes(*suffix.last_chunk::<2>().expect("len >= 2")),
                u8::try_from(len).expect("len in 2..=3 fits u8"),
            ),
            4..=7 => Self::Len4_7(
                u32::from_ne_bytes(*suffix.first_chunk::<4>().expect("len >= 4")),
                u32::from_ne_bytes(*suffix.last_chunk::<4>().expect("len >= 4")),
                u8::try_from(len).expect("len in 4..=7 fits u8"),
            ),
            8..=15 => Self::Len8_15(
                u64::from_ne_bytes(*suffix.first_chunk::<8>().expect("len >= 8")),
                u64::from_ne_bytes(*suffix.last_chunk::<8>().expect("len >= 8")),
                u8::try_from(len).expect("len in 8..=15 fits u8"),
            ),
            16 => Self::Len16(u128::from_ne_bytes(
                *suffix.last_chunk::<16>().expect("len == 16"),
            )),
            _ => {
                let (lead, &t) = suffix.split_last_chunk::<16>().expect("len > 16");
                Self::Long(lead, u128::from_ne_bytes(t))
            }
        }
    }

    #[inline(always)]
    fn matches(self, row: &[u8]) -> bool {
        match self {
            Self::Len1(b0) => row.last().copied() == Some(b0),
            Self::Len2_3(first, t, len) => {
                row.len()
                    .checked_sub(usize::from(len))
                    .is_some_and(|start| {
                        let tail = &row[start..];
                        u16::from_ne_bytes(*tail.last_chunk::<2>().expect("len >= 2")) == t
                            && tail[0] == first
                    })
            }
            Self::Len4_7(h, t, len) => {
                row.len()
                    .checked_sub(usize::from(len))
                    .is_some_and(|start| {
                        let tail = &row[start..];
                        u32::from_ne_bytes(*tail.last_chunk::<4>().expect("len >= 4")) == t
                            && u32::from_ne_bytes(*tail.first_chunk::<4>().expect("len >= 4")) == h
                    })
            }
            Self::Len8_15(h, t, len) => {
                row.len()
                    .checked_sub(usize::from(len))
                    .is_some_and(|start| {
                        let tail = &row[start..];
                        u64::from_ne_bytes(*tail.last_chunk::<8>().expect("len >= 8")) == t
                            && u64::from_ne_bytes(*tail.first_chunk::<8>().expect("len >= 8")) == h
                    })
            }
            Self::Len16(target) => row
                .last_chunk::<16>()
                .is_some_and(|&c| u128::from_ne_bytes(c) == target),
            Self::Long(lead, tail) => row.split_last_chunk::<16>().is_some_and(|(head, &c)| {
                u128::from_ne_bytes(c) == tail
                    && head
                        .len()
                        .checked_sub(lead.len())
                        .is_some_and(|s| &head[s..] == lead)
            }),
        }
    }

    fn try_filter_direct_raw(
        self,
        scan: FramedScan<'_>,
        len_range: LenRange,
        out: &mut [u64],
    ) -> Result<bool, FrseError> {
        match self {
            Self::Len1(b0) => {
                scan.try_filter_direct_raw_nocp(len_range, out, |r| r.last().copied() == Some(b0))
            }
            Self::Len2_3(first, t, len) => {
                let n = usize::from(len);
                scan.try_filter_direct_raw_nocp(len_range, out, |r| {
                    r.len().checked_sub(n).is_some_and(|start| {
                        let tail = &r[start..];
                        u16::from_ne_bytes(*tail.last_chunk::<2>().expect("len >= 2")) == t
                            && tail[0] == first
                    })
                })
            }
            Self::Len4_7(h, t, len) => {
                let n = usize::from(len);
                scan.try_filter_direct_raw_nocp(len_range, out, |r| {
                    r.len().checked_sub(n).is_some_and(|start| {
                        let tail = &r[start..];
                        u32::from_ne_bytes(*tail.last_chunk::<4>().expect("len >= 4")) == t
                            && u32::from_ne_bytes(*tail.first_chunk::<4>().expect("len >= 4")) == h
                    })
                })
            }
            Self::Len8_15(h, t, len) => {
                let n = usize::from(len);
                scan.try_filter_direct_raw_nocp(len_range, out, |r| {
                    r.len().checked_sub(n).is_some_and(|start| {
                        let tail = &r[start..];
                        u64::from_ne_bytes(*tail.last_chunk::<8>().expect("len >= 8")) == t
                            && u64::from_ne_bytes(*tail.first_chunk::<8>().expect("len >= 8")) == h
                    })
                })
            }
            Self::Len16(target) => scan.try_filter_direct_raw_nocp(len_range, out, |r| {
                r.last_chunk::<16>()
                    .is_some_and(|&c| u128::from_ne_bytes(c) == target)
            }),
            Self::Long(lead, tail) => scan.try_filter_direct_raw_nocp(len_range, out, |r| {
                r.split_last_chunk::<16>().is_some_and(|(head, &c)| {
                    u128::from_ne_bytes(c) == tail
                        && head
                            .len()
                            .checked_sub(lead.len())
                            .is_some_and(|s| &head[s..] == lead)
                })
            }),
        }
    }
}

#[derive(Clone, Copy)]
enum CiSuffix<'a> {
    Short(&'a [u8]),
    Len4_7(u32, u32, u32, u32, u8),
    Long(&'a [u8], u64, u64),
}

impl<'a> CiSuffix<'a> {
    #[inline]
    fn new(suffix: &'a [u8]) -> Self {
        if let Some((lead, &tail)) = suffix.split_last_chunk::<8>() {
            let (mask, target) = ascii_ci_word8(tail);
            Self::Long(lead, mask, target)
        } else if let Some(&tail) = suffix.last_chunk::<4>() {
            let (hm, ht) = ascii_ci_word4(*suffix.first_chunk::<4>().expect("len >= 4"));
            let (tm, tt) = ascii_ci_word4(tail);
            Self::Len4_7(
                hm,
                ht,
                tm,
                tt,
                u8::try_from(suffix.len()).expect("len in 4..=7 fits u8"),
            )
        } else {
            Self::Short(suffix)
        }
    }

    #[inline(always)]
    fn matches(self, row: &[u8]) -> bool {
        match self {
            Self::Short(s) => row
                .len()
                .checked_sub(s.len())
                .is_some_and(|start| row[start..].eq_ignore_ascii_case(s)),
            Self::Len4_7(hm, ht, tm, tt, len) => row
                .len()
                .checked_sub(usize::from(len))
                .is_some_and(|start| {
                    let tail = &row[start..];
                    (u32::from_ne_bytes(*tail.last_chunk::<4>().expect("len >= 4")) | tm) == tt
                        && (u32::from_ne_bytes(*tail.first_chunk::<4>().expect("len >= 4")) | hm)
                            == ht
                }),
            Self::Long(lead, mask, target) => {
                row.split_last_chunk::<8>().is_some_and(|(head, &c)| {
                    (u64::from_ne_bytes(c) | mask) == target
                        && (lead.is_empty()
                            || head
                                .len()
                                .checked_sub(lead.len())
                                .is_some_and(|s| head[s..].eq_ignore_ascii_case(lead)))
                })
            }
        }
    }

    fn try_filter_direct_raw(
        self,
        scan: FramedScan<'_>,
        len_range: LenRange,
        out: &mut [u64],
    ) -> Result<bool, FrseError> {
        match self {
            Self::Short(s) => scan.try_filter_direct_raw_nocp(len_range, out, |r| {
                r.len()
                    .checked_sub(s.len())
                    .is_some_and(|start| r[start..].eq_ignore_ascii_case(s))
            }),
            Self::Len4_7(hm, ht, tm, tt, len) => {
                let n = usize::from(len);
                scan.try_filter_direct_raw_nocp(len_range, out, |r| {
                    r.len().checked_sub(n).is_some_and(|start| {
                        let tail = &r[start..];
                        (u32::from_ne_bytes(*tail.last_chunk::<4>().expect("len >= 4")) | tm) == tt
                            && (u32::from_ne_bytes(*tail.first_chunk::<4>().expect("len >= 4"))
                                | hm)
                                == ht
                    })
                })
            }
            Self::Long(lead, mask, target) => {
                scan.try_filter_direct_raw_nocp(len_range, out, |r| {
                    r.split_last_chunk::<8>().is_some_and(|(head, &c)| {
                        (u64::from_ne_bytes(c) | mask) == target
                            && (lead.is_empty()
                                || head
                                    .len()
                                    .checked_sub(lead.len())
                                    .is_some_and(|s| head[s..].eq_ignore_ascii_case(lead)))
                    })
                })
            }
        }
    }
}
