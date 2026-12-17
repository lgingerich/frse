use std::ops::Range;

use fearless_simd::{Level, Simd, dispatch};

use super::delta16::{delta16_supports_lcp_scan, quarter_min_plen_tail};
use super::needle_set::{
    Fast8Prefilter, NEEDLE_HASH_SET_MIN, NeedleSet, PackedNeedleSet, PrefixIndexMode,
    PrefixNeedleIndex, bloom_word_may_hit, pack_head16,
};
use super::radix::{
    TryPackCi, try_pack_radix_eq_needle, try_pack_radix_eq_needle_ci, unpack_radix_cp_spans,
};
use super::scan::{
    DictHitShape, FramedScan, LenRange, PageScan, ascii_ci_word8, bytes_eq, classify_dict_hits,
    read_sym_tok, should_build_symbol_verdicts, unpack_group_and_filter_len, with_query_scratch,
};
use crate::codecs::Verdict;
use crate::codecs::radix::RadixExceptions;
use crate::codecs::symbol::{
    NeedleHeads, NeedleTails, PHRASE_LEN_MAX, SymbolTable, SymbolWidth, TOK0_LCP_UNDECIDED,
    cmp_bytes_case, max_lcp_in_sorted, read_u12_token,
};
use crate::errors::FrseError;
use crate::page::layout::{DELTA16_GROUP_SIZE, ResidualLayout, SectionSpan};
use crate::page::repr::{
    FramedPage, GroupLens, PageKind, PageValidity, ParsedRadixMeta, RADIX_MULTI_PREFIX_MAX,
    RadixGroupCtx, RadixMultiPrefixView, SymbolPayloadView,
};
use crate::util::bitmap::{BITMAP_WORD_BITS, set_bit};
use crate::util::bytes::ascii_lower_word;
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::wire::PACKED_GROUP_SIZE;

// ================================================================================================
// Equality (`eq` exact & ASCII CI) and `IN` values
// ================================================================================================

impl PageScan<'_> {
    pub(super) fn eq(self, needle: &[u8], out: &mut Vec<u64>) -> Result<(), FrseError> {
        if !self.prepare_output(out) {
            return Ok(());
        }
        // ASCII case folding only maps `A-Z <-> a-z` (`<= 0x7F`), so a non-ASCII byte can never match
        // any byte of an all-ASCII page under either exact or ASCII case-insensitive comparison.
        if self.page.is_ascii() && !needle.is_ascii() {
            return Ok(());
        }
        match self.page.kind() {
            PageKind::WholeDict(wd) if !self.ignore_ascii_case => {
                let Ok(target_id) = wd.dict_page().sorted_binary_search(needle)? else {
                    return Ok(());
                };
                self.project_whole_dict(wd, |ids, active| {
                    ids.filter_id_eq(target_id, active, out);
                })
            }
            PageKind::WholeDict(wd) => {
                self.filter_whole_dict_delegated(wd, out, |s, hits| s.eq(needle, hits))
            }
            PageKind::Framed(fp) => self
                .framed(fp)
                .filter_eq(needle, self.ignore_ascii_case, out),
        }
    }

    pub(super) fn in_values(self, needles: &[&[u8]], out: &mut Vec<u64>) -> Result<(), FrseError> {
        if !self.prepare_output(out) || needles.is_empty() {
            return Ok(());
        }
        if needles.len() == 1 {
            return self.eq(needles[0], out);
        }
        match self.page.kind() {
            PageKind::WholeDict(wd) if !self.ignore_ascii_case => {
                let dict_count = wd.dict_count() as usize;
                if dict_count == 0 {
                    return Ok(());
                }
                // Binary-searching `K` needles against a sorted dictionary costs `~K * ceil(log2(D))`
                // row compares, whereas hashing `needles` and scanning `D` entries once costs `~D`.
                // Switch to a single dict-page pass once `K * bit_len(D) > 2 * D`.
                let bsearch_work = needles
                    .len()
                    .saturating_mul((usize::BITS - dict_count.leading_zeros()) as usize);
                if needles.len() >= NEEDLE_HASH_SET_MIN
                    && bsearch_work > dict_count.saturating_mul(2)
                {
                    return self.filter_whole_dict_delegated(wd, out, |s, hits| {
                        s.in_values(needles, hits)
                    });
                }
                let dict_page = wd.dict_page();
                with_query_scratch(
                    |s| &s.dict_hits,
                    |hit_bits| {
                        hit_bits.clear();
                        hit_bits.resize(dict_count.div_ceil(BITMAP_WORD_BITS), 0);
                        let mut any = false;
                        for &needle in needles {
                            if let Ok(id) = dict_page.sorted_binary_search(needle)? {
                                set_bit(hit_bits, id as usize);
                                any = true;
                            }
                        }
                        if !any {
                            return Ok(());
                        }
                        self.project_whole_dict_hits(wd, hit_bits, out)
                    },
                )
            }
            PageKind::WholeDict(wd) => {
                self.filter_whole_dict_delegated(wd, out, |s, hits| s.in_values(needles, hits))
            }
            PageKind::Framed(fp) => {
                let scan = self.framed(fp);
                if self.ignore_ascii_case {
                    scan.filter_in_values::<true>(needles, out)
                } else {
                    scan.filter_in_values::<false>(needles, out)
                }
            }
        }
    }
}

struct PreparedInBody<'b> {
    has_empty: bool,
    has_exact_cp: bool,
    stripped: Vec<&'b [u8]>,
}

fn scan_symbol_eq_direct(
    scan: FramedScan<'_>,
    (table, sym_view, lens): (&SymbolTable, SymbolPayloadView<'_>, IndexedPackedU32<'_>),
    target_len: u32,
    out: &mut [u64],
    mut check_row: impl FnMut(&SymbolTable, &[u8], Range<usize>) -> bool,
) {
    let len_range = LenRange::exact(target_len);
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut tok_offsets = [0usize; PACKED_GROUP_SIZE + 1];
    for (g, out_word) in scan.groups(out) {
        let active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let mut cand = unpack_group_and_filter_len(lens, len_range, g, active, &mut rlen_buf);
        if cand == 0 {
            continue;
        }
        let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offsets);
        let mut bits = 0u64;
        while cand != 0 {
            let lane = cand.trailing_zeros() as usize;
            cand &= cand - 1;
            let s = tok_offsets[lane];
            let e = tok_offsets[lane + 1];
            if check_row(table, sym_view.stream, s..e) {
                bits |= 1u64 << lane;
            }
        }
        *out_word = bits;
    }
}

/// Width-hoisted first-token verdict scan for `Direct + Symbol` `eq` / `eq_ci` / `ne`: filters
/// each group by `LenRange::exact(target_len)` first (skipping `TOK_LENS` unpacking on groups with
/// zero length matches), then probes `vbuf` with `SymbolWidth::U8` vs `U12` hoisted outside the loop.
#[inline(always)]
fn scan_symbol_eq_verdicts<const IS_U8: bool>(
    scan: FramedScan<'_>,
    (table, sym_view, lens): (&SymbolTable, SymbolPayloadView<'_>, IndexedPackedU32<'_>),
    (target_len, vbuf): (u32, &[Verdict]),
    out: &mut [u64],
    mut check_undecided: impl FnMut(&SymbolTable, &[u8], Range<usize>) -> bool,
) {
    let stream = sym_view.stream;
    let len_range = LenRange::exact(target_len);
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut tok_offsets = [0usize; PACKED_GROUP_SIZE + 1];
    for (g, out_word) in scan.groups(out) {
        let active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let mut cand = unpack_group_and_filter_len(lens, len_range, g, active, &mut rlen_buf);
        if cand == 0 {
            continue;
        }
        let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offsets);
        let mut bits = 0u64;
        while cand != 0 {
            let lane = cand.trailing_zeros() as usize;
            cand &= cand - 1;
            let s = tok_offsets[lane];
            let e = tok_offsets[lane + 1];
            match vbuf[read_sym_tok::<IS_U8>(stream, s)] {
                Verdict::Reject => {}
                Verdict::Accept => bits |= 1u64 << lane,
                Verdict::Undecided => {
                    if check_undecided(table, stream, s..e) {
                        bits |= 1u64 << lane;
                    }
                }
            }
        }
        *out_word = bits;
    }
}

impl FramedScan<'_> {
    fn filter_eq_direct_symbol(
        self,
        target_len: u32,
        body_needle: &[u8],
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let ResidualLayout::Symbol {
            symbol_table,
            payload,
        } = self.fp.layout.residuals
        else {
            unreachable!("filter_eq_direct_symbol requires ResidualLayout::Symbol");
        };
        let lens = self.fp.row_lens()?;
        let sym_view = self.fp.symbol_view(payload)?;
        let max_active = self.max_active_rows();
        let check_row = |t: &SymbolTable, s: &[u8], toks: Range<usize>| {
            if ignore_ascii_case {
                t.early_exit_eq::<true>(s, toks, body_needle)
            } else {
                t.early_exit_eq::<false>(s, toks, body_needle)
            }
        };
        self.fp.with_symbol_table(symbol_table, |table| {
            if !should_build_symbol_verdicts(max_active, table.symbol_count()) {
                scan_symbol_eq_direct(self, (table, sym_view, lens), target_len, out, check_row);
                return;
            }
            with_query_scratch(
                |s| &s.verdicts,
                |vbuf| {
                    let _ = if ignore_ascii_case {
                        table.build_eq_ignore_ascii_case_verdicts(body_needle, vbuf)
                    } else {
                        table.build_eq_verdicts(body_needle, vbuf)
                    };
                    if vbuf.iter().all(|&v| v == Verdict::Reject) {
                        return;
                    }
                    match table.width() {
                        SymbolWidth::U8 => scan_symbol_eq_verdicts::<true>(
                            self,
                            (table, sym_view, lens),
                            (target_len, vbuf),
                            out,
                            check_row,
                        ),
                        SymbolWidth::U12 => scan_symbol_eq_verdicts::<false>(
                            self,
                            (table, sym_view, lens),
                            (target_len, vbuf),
                            out,
                            check_row,
                        ),
                    }
                },
            );
        });
        Ok(())
    }

    fn filter_eq_direct_residual(
        self,
        target_len: u32,
        (needle, body_needle): (&[u8], &[u8]),
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<bool, FrseError> {
        match self.fp.layout.residuals {
            ResidualLayout::Symbol { .. } => {
                self.filter_eq_direct_symbol(target_len, body_needle, ignore_ascii_case, out)?;
            }
            ResidualLayout::Radix { .. } if self.fp.layout.radix_multi_prefix().is_some() => {
                self.filter_eq_radix_multi_prefix(needle, ignore_ascii_case, out)?;
            }
            ResidualLayout::Radix { .. } => {
                self.filter_eq_direct_radix(target_len, body_needle, ignore_ascii_case, out)?;
            }
            ResidualLayout::RowLz { payload } => {
                self.filter_eq_direct_row_lz(
                    payload,
                    target_len,
                    body_needle,
                    ignore_ascii_case,
                    out,
                )?;
            }
            ResidualLayout::Empty | ResidualLayout::Raw { .. } => return Ok(false),
        }
        Ok(true)
    }

    fn filter_eq(
        self,
        needle: &[u8],
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let cp = self.fp.const_prefix();
        if needle.is_empty() {
            if !cp.is_empty() && !self.fp.layout.header.const_prefix_allows_empty() {
                return Ok(());
            }
            return self.filter_by_len_range(LenRange::exact(0), out);
        }
        let Ok(target_len) = u32::try_from(needle.len()) else {
            return Ok(());
        };
        let lens = self.fp.row_lens()?;
        if lens.constant_value().is_some_and(|c| c != target_len) {
            return Ok(());
        }
        if self.group_count() <= 4
            && !self.any_active_row_matches_len(lens, |rlen| rlen == target_len)
        {
            return Ok(());
        }
        let body_needle = if cp.is_empty() {
            needle
        } else if needle.len() < cp.len() || !bytes_eq(&needle[..cp.len()], cp, ignore_ascii_case) {
            return Ok(());
        } else if needle.len() == cp.len() {
            return self.filter_by_len_range(LenRange::exact(target_len), out);
        } else {
            &needle[cp.len()..]
        };

        if let Some(plens) = self.fp.delta16_prefix_lens()? {
            if delta16_supports_lcp_scan(self.fp.layout.residuals) {
                return self.dispatch_prefix_delta16(
                    plens,
                    LenRange::exact(target_len),
                    body_needle,
                    ignore_ascii_case,
                    out,
                );
            }
        } else if self.filter_eq_direct_residual(
            target_len,
            (needle, body_needle),
            ignore_ascii_case,
            out,
        )? {
            return Ok(());
        }
        if ignore_ascii_case {
            if let Some((&head_bytes, tail)) = needle.split_first_chunk::<8>() {
                let (alpha_mask, target_head) = ascii_ci_word8(head_bytes);
                self.filter_rows(out, LenRange::exact(target_len), |row| {
                    row.split_first_chunk::<8>().is_some_and(|(&c, rest)| {
                        (u64::from_ne_bytes(c) | alpha_mask) == target_head
                            && rest.eq_ignore_ascii_case(tail)
                    })
                })
            } else {
                self.filter_rows(out, LenRange::exact(target_len), |row| {
                    row.eq_ignore_ascii_case(needle)
                })
            }
        } else if let Some((&head_bytes, tail)) = needle.split_first_chunk::<8>() {
            let head = u64::from_ne_bytes(head_bytes);
            self.filter_rows(out, LenRange::exact(target_len), |row| {
                row.split_first_chunk::<8>()
                    .is_some_and(|(&c, rest)| u64::from_ne_bytes(c) == head && rest == tail)
            })
        } else {
            self.filter_rows(out, LenRange::exact(target_len), |row| row == needle)
        }
    }

    fn filter_in_values<const IGNORE_ASCII_CASE: bool>(
        self,
        needles: &[&[u8]],
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        if let Some(plens) = self.fp.delta16_prefix_lens()? {
            if let ResidualLayout::Symbol {
                symbol_table,
                payload,
            } = self.fp.layout.residuals
            {
                return self.filter_in_delta16_symbol::<IGNORE_ASCII_CASE>(
                    (symbol_table, payload),
                    plens,
                    needles,
                    out,
                );
            }
        } else {
            match self.fp.layout.residuals {
                ResidualLayout::Symbol { .. } => {
                    return self.filter_in_direct_symbol::<IGNORE_ASCII_CASE>(needles, out);
                }
                ResidualLayout::Radix { .. } if self.fp.layout.radix_multi_prefix().is_some() => {
                    return self.filter_in_radix_multi_prefix::<IGNORE_ASCII_CASE>(needles, out);
                }
                ResidualLayout::Radix { .. } => {
                    return self.filter_in_direct_radix::<IGNORE_ASCII_CASE>(needles, out);
                }
                ResidualLayout::RowLz { payload } => {
                    return self
                        .filter_in_direct_row_lz::<IGNORE_ASCII_CASE>(payload, needles, out);
                }
                _ => {}
            }
        }
        let set = NeedleSet::<IGNORE_ASCII_CASE>::new(needles);
        let Some(len_range) = LenRange::between(set.min_len(), set.max_len()) else {
            return Ok(());
        };
        self.filter_rows_needle_set(&set, len_range, out)
    }

    fn filter_raw_const_len_needle_set<const IGNORE_ASCII_CASE: bool>(
        self,
        data: &[u8],
        step: usize,
        set: &NeedleSet<'_, IGNORE_ASCII_CASE>,
        out: &mut [u64],
    ) {
        match set.fast8_prefilter() {
            Fast8Prefilter::Small {
                anchors: [a0, a1, a2, a3],
                from_end,
                offset,
            } if step >= 8 + offset as usize => {
                let pos = if from_end {
                    step - 8 - offset as usize
                } else {
                    offset as usize
                };
                self.scan_raw_const_len_pred(data, step, out, |row| {
                    let w = u64::from_le_bytes(
                        *row[pos..]
                            .first_chunk::<8>()
                            .expect("pos + 8 <= step verified"),
                    );
                    let w = if IGNORE_ASCII_CASE {
                        ascii_lower_word(w)
                    } else {
                        w
                    };
                    ((w == a0) | (w == a1) | (w == a2) | (w == a3))
                        && set.contains_after_prefilter(row)
                });
            }
            Fast8Prefilter::Bloom {
                words,
                mask,
                from_end,
                offset,
            } if step >= 8 + offset as usize => {
                let pos = if from_end {
                    step - 8 - offset as usize
                } else {
                    offset as usize
                };
                self.scan_raw_const_len_pred(data, step, out, |row| {
                    let w = u64::from_le_bytes(
                        *row[pos..]
                            .first_chunk::<8>()
                            .expect("pos + 8 <= step verified"),
                    );
                    let w = if IGNORE_ASCII_CASE {
                        ascii_lower_word(w)
                    } else {
                        w
                    };
                    bloom_word_may_hit(words, mask, w) && set.contains_after_prefilter(row)
                });
            }
            _ => {
                self.scan_raw_const_len_pred(data, step, out, |row| set.contains(row));
            }
        }
    }

    fn filter_rows_needle_set<const IGNORE_ASCII_CASE: bool>(
        self,
        set: &NeedleSet<'_, IGNORE_ASCII_CASE>,
        len_range: LenRange,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        if let ResidualLayout::Raw { payload } = self.fp.layout.residuals
            && self.fp.delta16_prefix_lens()?.is_none()
            && self.fp.const_prefix().is_empty()
        {
            let lens = self.fp.row_lens()?;
            let raw_view = self.fp.raw_view(payload)?;
            if let Some(const_len) = lens.constant_value() {
                let step = const_len as usize;
                if len_range.matches(const_len) && set.may_match_len(step) {
                    self.filter_raw_const_len_needle_set(raw_view.data, step, set, out);
                }
                return Ok(());
            }
            let read8 = |row: &[u8], from_end: bool, off: usize| -> Option<u64> {
                let pos = if from_end {
                    row.len().checked_sub(8 + off)?
                } else {
                    off
                };
                let w = u64::from_le_bytes(*row.get(pos..)?.first_chunk::<8>()?);
                Some(if IGNORE_ASCII_CASE {
                    ascii_lower_word(w)
                } else {
                    w
                })
            };
            match set.fast8_prefilter() {
                Fast8Prefilter::Small {
                    anchors: [a0, a1, a2, a3],
                    from_end,
                    offset,
                } => {
                    let offset = offset as usize;
                    self.scan_raw_var_len_pred(lens, raw_view, len_range, out, |row| {
                        set.may_match_len(row.len())
                            && read8(row, from_end, offset)
                                .is_some_and(|w| (w == a0) | (w == a1) | (w == a2) | (w == a3))
                            && set.contains_after_prefilter(row)
                    });
                }
                Fast8Prefilter::Bloom {
                    words,
                    mask,
                    from_end,
                    offset,
                } => {
                    let offset = offset as usize;
                    self.scan_raw_var_len_pred(lens, raw_view, len_range, out, |row| {
                        set.may_match_len(row.len())
                            && read8(row, from_end, offset)
                                .is_some_and(|w| bloom_word_may_hit(words, mask, w))
                            && set.contains_after_prefilter(row)
                    });
                }
                Fast8Prefilter::General => {
                    self.scan_raw_var_len_pred(lens, raw_view, len_range, out, |row| {
                        set.contains(row)
                    });
                }
            }
            return Ok(());
        }
        self.filter_rows(out, len_range, |row| set.contains(row))
    }

    /// Build `Direct + Symbol` last-token suffix verdicts for `IN` lists; returns `true` when every
    /// symbol is `Verdict::Reject` (proving no non-empty body can match).
    fn build_in_symbol_tail_verdicts<const IGNORE_ASCII_CASE: bool>(
        self,
        body_needles: &[&[u8]],
        tail_verdicts: &mut Vec<Verdict>,
    ) -> bool {
        let ResidualLayout::Symbol { symbol_table, .. } = self.fp.layout.residuals else {
            return false;
        };
        let tails = NeedleTails::new::<IGNORE_ASCII_CASE>(body_needles);
        let max_active = self.max_active_rows();
        self.fp.with_symbol_table(symbol_table, |table| {
            if max_active.saturating_mul(2) < usize::from(table.symbol_count()) {
                return false;
            }
            let tv = table.build_in_suffix_verdicts::<IGNORE_ASCII_CASE>(&tails, tail_verdicts);
            tv.iter().all(|&x| x == Verdict::Reject)
        })
    }

    /// Strip `const_prefix` from `needles` and handle the degenerate case where `const_prefix` is
    /// non-empty and no needle extends past it (matching only empty rows and/or exact `cp` rows).
    fn prepare_in_body_needles<'b, const IGNORE_ASCII_CASE: bool>(
        self,
        needles: &'b [&'b [u8]],
        out: &mut [u64],
    ) -> Result<Option<PreparedInBody<'b>>, FrseError> {
        let cp = self.fp.const_prefix();
        let cp_len = self.fp.cp_len();
        let (has_empty, has_exact_cp, stripped) =
            strip_in_body_needles::<IGNORE_ASCII_CASE>(self.fp, needles);
        if !cp.is_empty() && stripped.is_empty() {
            match (has_empty, has_exact_cp) {
                (false, false) => {}
                (true, false) => self.filter_by_len_range(LenRange::exact(0), out)?,
                (false, true) => self.filter_by_len_range(LenRange::exact(cp_len), out)?,
                (true, true) => {
                    self.filter_by_row_len(out, |rlen| rlen == 0 || rlen == cp_len)?;
                }
            }
            return Ok(None);
        }
        Ok(Some(PreparedInBody {
            has_empty,
            has_exact_cp,
            stripped,
        }))
    }

    fn filter_in_direct_symbol<const IGNORE_ASCII_CASE: bool>(
        self,
        needles: &[&[u8]],
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let ResidualLayout::Symbol {
            symbol_table,
            payload,
        } = self.fp.layout.residuals
        else {
            unreachable!("filter_in_direct_symbol requires ResidualLayout::Symbol");
        };
        let cp_len_u32 = self.fp.cp_len();
        let Some(PreparedInBody {
            has_empty,
            has_exact_cp,
            stripped,
        }) = self.prepare_in_body_needles::<IGNORE_ASCII_CASE>(needles, out)?
        else {
            return Ok(());
        };
        let body_needles: &[&[u8]] = if cp_len_u32 == 0 { needles } else { &stripped };
        let Some(len_range) =
            in_needles_len_range(cp_len_u32, has_empty, has_exact_cp, body_needles)
        else {
            return Ok(());
        };
        let lens = self.fp.row_lens()?;
        if !len_range.is_any() && lens.constant_value().is_some_and(|c| !len_range.matches(c)) {
            return Ok(());
        }
        let sym_view = self.fp.symbol_view(payload)?;
        let index = PrefixNeedleIndex::<IGNORE_ASCII_CASE>::new(body_needles);
        let full_set = matches!(index.mode(), PrefixIndexMode::Colliding)
            .then(|| NeedleSet::<IGNORE_ASCII_CASE>::new(body_needles));
        let heads = NeedleHeads::new::<IGNORE_ASCII_CASE>(body_needles);
        let mut tail_verdicts = Vec::new();
        if self.build_in_symbol_tail_verdicts::<IGNORE_ASCII_CASE>(body_needles, &mut tail_verdicts)
            && !has_empty
            && !has_exact_cp
        {
            return Ok(());
        }
        let max_active = self.max_active_rows();
        self.fp.with_symbol_table(symbol_table, |table| {
            let use_verdicts = should_build_symbol_verdicts(max_active, table.symbol_count());
            with_query_scratch(
                |s| &s.verdicts,
                |vbuf| {
                    if use_verdicts {
                        let _ = table.build_in_verdicts::<IGNORE_ASCII_CASE>(&heads, vbuf);
                        if !has_empty && !has_exact_cp && vbuf.iter().all(|&v| v == Verdict::Reject)
                        {
                            return;
                        }
                    }
                    let head_v: &[Verdict] = if use_verdicts { vbuf.as_slice() } else { &[] };
                    let views = (table, sym_view, lens);
                    let cfg = (cp_len_u32, has_empty, has_exact_cp, len_range);
                    let verdicts = (head_v, tail_verdicts.as_slice());
                    let ctx = (body_needles, &index, full_set.as_ref());
                    match table.width() {
                        SymbolWidth::U8 => self
                            .scan_in_direct_symbol_width::<true, IGNORE_ASCII_CASE>(
                                views, cfg, verdicts, ctx, out,
                            ),
                        SymbolWidth::U12 => self
                            .scan_in_direct_symbol_width::<false, IGNORE_ASCII_CASE>(
                                views, cfg, verdicts, ctx, out,
                            ),
                    }
                },
            );
        });
        Ok(())
    }

    #[inline(always)]
    fn scan_in_direct_symbol_width<const IS_U8: bool, const IGNORE_ASCII_CASE: bool>(
        self,
        (table, sym_view, lens): (&SymbolTable, SymbolPayloadView<'_>, IndexedPackedU32<'_>),
        (cp_len_u32, has_empty, has_exact_cp, len_range): (u32, bool, bool, LenRange),
        (head_v, tail_v): (&[Verdict], &[Verdict]),
        (body_needles, index, full_set): (
            &[&[u8]],
            &PrefixNeedleIndex<'_, IGNORE_ASCII_CASE>,
            Option<&NeedleSet<'_, IGNORE_ASCII_CASE>>,
        ),
        out: &mut [u64],
    ) {
        let stream = sym_view.stream;
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut tok_offsets = [0usize; PACKED_GROUP_SIZE + 1];
        let (mut head_buf, mut row_buf) = ([0u8; 32], Vec::new());
        for (g, out_word) in self.groups(out) {
            let active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let mut cand = unpack_group_and_filter_len(lens, len_range, g, active, &mut rlen_buf);
            if cand == 0 {
                continue;
            }
            let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offsets);
            let mut bits = 0u64;
            while cand != 0 {
                let lane = cand.trailing_zeros() as usize;
                cand &= cand - 1;
                let rlen = rlen_buf[lane];
                if rlen == 0 {
                    if has_empty {
                        bits |= 1u64 << lane;
                    }
                    continue;
                }
                if cp_len_u32 > 0 && rlen <= cp_len_u32 {
                    if rlen == cp_len_u32 && has_exact_cp {
                        bits |= 1u64 << lane;
                    }
                    continue;
                }
                let blen_u32 = rlen - cp_len_u32;
                if !index.may_match_len(blen_u32 as usize) {
                    continue;
                }
                let s = tok_offsets[lane];
                let e = tok_offsets[lane + 1];
                let first_tok = read_sym_tok::<IS_U8>(stream, s);
                if (!head_v.is_empty() && head_v[first_tok] == Verdict::Reject)
                    || (!tail_v.is_empty()
                        && tail_v[read_sym_tok::<IS_U8>(stream, e - 1)] == Verdict::Reject)
                {
                    continue;
                }
                if eval_in_direct_symbol_row_width::<IS_U8, IGNORE_ASCII_CASE>(
                    (table, stream, first_tok, blen_u32, s..e),
                    (body_needles, index, full_set),
                    (&mut head_buf, &mut row_buf),
                ) {
                    bits |= 1u64 << lane;
                }
            }
            *out_word = bits;
        }
    }

    fn filter_in_direct_row_lz<const IGNORE_ASCII_CASE: bool>(
        self,
        payload: SectionSpan,
        needles: &[&[u8]],
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let cp_len_u32 = self.fp.cp_len();
        let Some(PreparedInBody {
            has_empty,
            has_exact_cp,
            stripped,
        }) = self.prepare_in_body_needles::<IGNORE_ASCII_CASE>(needles, out)?
        else {
            return Ok(());
        };
        let body_needles: &[&[u8]] = if cp_len_u32 == 0 { needles } else { &stripped };
        let Some(len_range) =
            in_needles_len_range(cp_len_u32, has_empty, has_exact_cp, body_needles)
        else {
            return Ok(());
        };
        let index = PrefixNeedleIndex::<IGNORE_ASCII_CASE>::new(body_needles);
        let full_set = (!matches!(index.mode(), PrefixIndexMode::Hashed(_)))
            .then(|| NeedleSet::<IGNORE_ASCII_CASE>::new(body_needles));
        let mut head_buf = [0u8; 16];
        let mut row_buf = Vec::new();
        self.scan_direct_row_lz_groups(payload, len_range, out, |lz_view, span, rlen| {
            if rlen == 0 {
                return has_empty;
            }
            if cp_len_u32 > 0 && rlen == cp_len_u32 {
                return has_exact_cp;
            }
            if rlen < cp_len_u32 {
                return false;
            }
            let blen_u32 = rlen - cp_len_u32;
            let blen = blen_u32 as usize;
            if !index.may_match_len(blen) {
                return false;
            }
            match index.mode() {
                PrefixIndexMode::Hashed(table) => {
                    let prefix_len = blen.min(16);
                    let _ = lz_view.decode_span_prefix(span.clone(), &mut head_buf[..prefix_len]);
                    let head16 = pack_head16::<IGNORE_ASCII_CASE>(&head_buf[..prefix_len]);
                    table.probe_head16(head16, blen_u32, |bn| {
                        row_buf.resize(blen, 0);
                        lz_view.decode_span(span.clone(), &mut row_buf[..blen]);
                        bytes_eq(&row_buf[..blen], bn, IGNORE_ASCII_CASE)
                    })
                }
                PrefixIndexMode::Linear | PrefixIndexMode::Colliding => {
                    let set = full_set
                        .as_ref()
                        .expect("non-hashed RowLz IN builds NeedleSet");
                    row_buf.resize(blen, 0);
                    lz_view.decode_span(span, &mut row_buf[..blen]);
                    set.contains(&row_buf[..blen])
                }
            }
        })
    }

    fn scan_in_direct_radix_const_len(
        self,
        ctx: RadixGroupCtx<'_>,
        (const_len, cp_len): (u32, u32),
        packed_set: &PackedNeedleSet,
        out: &mut [u64],
    ) {
        if !packed_set.may_match_rlen(const_len) {
            return;
        }
        let step = ctx
            .meta
            .packed_len_for_clean_row((const_len - cp_len) as usize);
        let payload = ctx.radix_view.payload;
        for (g, out_word) in self.groups(out) {
            let mut active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let base = ctx.radix_view.group_packed_offset(g);
            let mut bits = 0u64;
            if active == u64::MAX {
                let group_bytes = &payload[base..base + PACKED_GROUP_SIZE * step];
                bits = packed_set.scan_const_stride_64(const_len, group_bytes, step);
            } else {
                while active != 0 {
                    let lane = active.trailing_zeros() as usize;
                    active &= active - 1;
                    let s = base + lane * step;
                    if packed_set.contains_known_len(const_len, &payload[s..s + step]) {
                        bits |= 1u64 << lane;
                    }
                }
            }
            *out_word = bits;
        }
    }

    fn scan_in_direct_radix_groups(
        self,
        ctx: RadixGroupCtx<'_>,
        lens: IndexedPackedU32<'_>,
        (cp_len, has_empty, has_exact_cp): (u32, bool, bool),
        packed_set: &PackedNeedleSet,
        out: &mut [u64],
    ) {
        if ctx.exceptions.is_none()
            && matches!(ctx.validity, PageValidity::AllValid)
            && let Some(const_len) = lens.constant_value()
            && const_len > cp_len
        {
            self.scan_in_direct_radix_const_len(ctx, (const_len, cp_len), packed_set, out);
            return;
        }
        let fast_len_range = (!has_empty && !has_exact_cp && !packed_set.is_empty())
            .then(|| LenRange::between(packed_set.min_rlen(), packed_set.max_rlen()))
            .flatten();
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut res_lens = [0u32; PACKED_GROUP_SIZE];
        let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
        for (g, out_word) in self.groups(out) {
            let active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let (glen, mut bits, mut check_packed) = if let Some(lr) = fast_len_range {
                let cand = unpack_group_and_filter_len(lens, lr, g, active, &mut rlen_buf);
                if cand == 0 {
                    continue;
                }
                let glen =
                    (self.fp.num_rows() as usize - g * PACKED_GROUP_SIZE).min(PACKED_GROUP_SIZE);
                (
                    glen,
                    0u64,
                    filter_rlen_set_mask(cand, &rlen_buf, packed_set),
                )
            } else {
                let glen = lens.unpack_group(g, &mut rlen_buf);
                let (bits, check) = classify_radix_in_lanes(
                    active,
                    &rlen_buf,
                    (cp_len, has_empty, has_exact_cp),
                    packed_set,
                );
                (glen, bits, check)
            };
            if check_packed != 0 {
                let _ = unpack_radix_cp_spans(ctx, g, glen, &rlen_buf, &mut res_lens, &mut spans);
                while check_packed != 0 {
                    let lane = check_packed.trailing_zeros() as usize;
                    check_packed &= check_packed - 1;
                    let (ps, pe) = spans[lane];
                    if ps < pe
                        && packed_set.contains_known_len(
                            rlen_buf[lane],
                            &ctx.radix_view.payload[ps as usize..pe as usize],
                        )
                    {
                        bits |= 1u64 << lane;
                    }
                }
            }
            *out_word = bits;
        }
    }

    fn filter_in_direct_radix<const IGNORE_ASCII_CASE: bool>(
        self,
        needles: &[&[u8]],
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let cp_len = self.fp.cp_len();
        let Some(PreparedInBody {
            has_empty,
            has_exact_cp,
            stripped,
        }) = self.prepare_in_body_needles::<IGNORE_ASCII_CASE>(needles, out)?
        else {
            return Ok(());
        };
        let body_needles: &[&[u8]] = if cp_len == 0 { needles } else { &stripped };
        let lens = self.fp.row_lens()?;
        let fallback = self.fp.with_radix_ctx(|ctx| {
            let Some(packed_set) =
                build_packed_radix_needle_set::<IGNORE_ASCII_CASE>(ctx.meta, cp_len, body_needles)
            else {
                return true;
            };
            if !packed_set.is_empty() || has_empty || has_exact_cp {
                self.scan_in_direct_radix_groups(
                    ctx,
                    lens,
                    (cp_len, has_empty, has_exact_cp),
                    &packed_set,
                    out,
                );
            }
            if ctx.exceptions.is_some() {
                let raw_set = NeedleSet::<IGNORE_ASCII_CASE>::new(body_needles);
                self.patch_page_exceptions(ctx.exceptions, out, |raw| raw_set.contains(raw));
            }
            false
        })?;
        if fallback {
            let set = NeedleSet::<IGNORE_ASCII_CASE>::new(needles);
            if let Some(len_range) = LenRange::between(set.min_len(), set.max_len()) {
                self.filter_rows_needle_set(&set, len_range, out)?;
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn eval_in_delta16_anchor<S: Simd, const IGNORE_ASCII_CASE: bool, const IS_U8: bool>(
        simd: S,
        (q_start, q_len, q_cand, cp_len_u32): (usize, usize, u16, u32),
        (table, stream, tok0_max_lcp, sorted_bodies): (&SymbolTable, &[u8], &[u8], &[&[u8]]),
        (gbuf, tok_offs, row_buf): (&GroupLens, &[usize; PACKED_GROUP_SIZE + 1], &mut Vec<u8>),
    ) -> std::ops::ControlFlow<u64, u64> {
        let (ts0, te0) = (tok_offs[q_start], tok_offs[q_start + 1]);
        let min_plen = quarter_min_plen_tail(simd, &gbuf.plens, q_start, q_len) as usize;
        if ts0 < te0 {
            let code0 = if IS_U8 {
                usize::from(stream[ts0])
            } else {
                read_u12_token(stream, ts0)
            };
            let m0 = tok0_max_lcp[code0];
            if m0 < TOK0_LCP_UNDECIDED && min_plen > usize::from(m0) {
                return std::ops::ControlFlow::Break(0);
            }
        }
        let pad = usize::from(PHRASE_LEN_MAX);
        let blen0 = (gbuf.rlens[q_start] - cp_len_u32) as usize;
        if row_buf.len() < blen0 + pad {
            row_buf.resize(blen0 + pad, 0);
        }
        let _ = table.decode_random_access_tokens::<false>(
            stream,
            ts0..te0,
            &mut row_buf[..blen0 + pad],
        );
        let (row0_max_lcp, row0_exact) =
            max_lcp_in_sorted::<IGNORE_ASCII_CASE>(&row_buf[..blen0], sorted_bodies);
        let lane0_bit = if (q_cand & 1) != 0 && row0_exact {
            1u64 << q_start
        } else {
            0
        };
        if min_plen > row0_max_lcp {
            std::ops::ControlFlow::Break(lane0_bit)
        } else {
            std::ops::ControlFlow::Continue(lane0_bit)
        }
    }

    #[inline]
    fn eval_in_delta16_quarter<S: Simd, const IGNORE_ASCII_CASE: bool, const IS_U8: bool>(
        simd: S,
        (q_start, q_len, q_cand, cp_len_u32): (usize, usize, u16, u32),
        (table, stream, tok0_max_lcp, tail_verdicts): (&SymbolTable, &[u8], &[u8], &[Verdict]),
        (sorted_bodies, set, has_empty, has_exact_cp): (
            &[&[u8]],
            &NeedleSet<'_, IGNORE_ASCII_CASE>,
            bool,
            bool,
        ),
        (gbuf, tok_offs, row_buf): (&GroupLens, &[usize; PACKED_GROUP_SIZE + 1], &mut Vec<u8>),
    ) -> u64 {
        let cp_len = cp_len_u32 as usize;
        let pad = usize::from(PHRASE_LEN_MAX);
        let last_off = (u16::BITS - 1 - q_cand.leading_zeros()) as usize;
        let (mut bits, start_off) = if gbuf.rlens[q_start] > cp_len_u32 {
            match Self::eval_in_delta16_anchor::<_, IGNORE_ASCII_CASE, IS_U8>(
                simd,
                (q_start, q_len, q_cand, cp_len_u32),
                (table, stream, tok0_max_lcp, sorted_bodies),
                (gbuf, tok_offs, row_buf),
            ) {
                std::ops::ControlFlow::Break(q_bits) => return q_bits,
                std::ops::ControlFlow::Continue(lane0_bit) => (lane0_bit, 1usize),
            }
        } else {
            (0u64, 0usize)
        };
        for off in start_off..=last_off {
            let lane = q_start + off;
            let rlen = gbuf.rlens[lane] as usize;
            let is_cand = ((q_cand >> off) & 1) != 0;
            if rlen == 0 {
                if is_cand && has_empty {
                    bits |= 1u64 << lane;
                }
                continue;
            }
            if rlen == cp_len {
                if is_cand && has_exact_cp {
                    bits |= 1u64 << lane;
                }
                continue;
            }
            let blen = rlen - cp_len;
            if row_buf.len() < blen + pad {
                row_buf.resize(blen + pad, 0);
            }
            let dst_start = gbuf.plens[lane] as usize;
            let (ts, te) = (tok_offs[lane], tok_offs[lane + 1]);
            let _ = table.decode_random_access_tokens::<false>(
                stream,
                ts..te,
                &mut row_buf[dst_start..blen + pad],
            );
            if is_cand && set.may_match_len(blen) {
                let tail_ok = tail_verdicts.is_empty()
                    || ts >= te
                    || tail_verdicts[if IS_U8 {
                        usize::from(stream[te - 1])
                    } else {
                        read_u12_token(stream, te - 1)
                    }] != Verdict::Reject;
                if tail_ok && set.contains(&row_buf[..blen]) {
                    bits |= 1u64 << lane;
                }
            }
        }
        bits
    }

    fn scan_in_delta16_symbol_width<S: Simd, const IGNORE_ASCII_CASE: bool, const IS_U8: bool>(
        self,
        simd: S,
        (lens, plens, sym_view): (
            IndexedPackedU32<'_>,
            IndexedPackedU32<'_>,
            crate::page::repr::SymbolPayloadView<'_>,
        ),
        (table, tok0_max_lcp, tail_verdicts): (&SymbolTable, &[u8], &[Verdict]),
        (sorted_bodies, set, len_range, has_empty, has_exact_cp): (
            &[&[u8]],
            &NeedleSet<'_, IGNORE_ASCII_CASE>,
            LenRange,
            bool,
            bool,
        ),
        out: &mut [u64],
    ) {
        let cp_len_u32 = self.fp.cp_len();
        let mut gbuf = GroupLens::new();
        let mut tok_offs = [0usize; PACKED_GROUP_SIZE + 1];
        let mut row_buf = Vec::new();
        for (g, out_word) in self.groups(out) {
            let active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let len_cand = unpack_group_and_filter_len(lens, len_range, g, active, &mut gbuf.rlens);
            if len_cand == 0 {
                continue;
            }
            let glen = plens.unpack_group(g, &mut gbuf.plens);
            let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offs);
            let mut bits = 0u64;
            let mut q_start = 0usize;
            while q_start < glen {
                let q_len = (glen - q_start).min(DELTA16_GROUP_SIZE);
                let q_cand = u16::try_from((len_cand >> q_start) & ((1u64 << q_len) - 1))
                    .expect("q_len <= DELTA16_GROUP_SIZE (16) fits in u16");
                if q_cand != 0 {
                    bits |= Self::eval_in_delta16_quarter::<_, IGNORE_ASCII_CASE, IS_U8>(
                        simd,
                        (q_start, q_len, q_cand, cp_len_u32),
                        (table, sym_view.stream, tok0_max_lcp, tail_verdicts),
                        (sorted_bodies, set, has_empty, has_exact_cp),
                        (&gbuf, &tok_offs, &mut row_buf),
                    );
                }
                q_start += DELTA16_GROUP_SIZE;
            }
            *out_word = bits;
        }
    }

    fn filter_in_delta16_symbol<const IGNORE_ASCII_CASE: bool>(
        self,
        (symbol_table, payload): (SectionSpan, SectionSpan),
        plens: IndexedPackedU32<'_>,
        needles: &[&[u8]],
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let cp_len_u32 = self.fp.cp_len();
        let Some(PreparedInBody {
            has_empty,
            has_exact_cp,
            stripped,
        }) = self.prepare_in_body_needles::<IGNORE_ASCII_CASE>(needles, out)?
        else {
            return Ok(());
        };
        let raw_bodies: &[&[u8]] = if cp_len_u32 == 0 { needles } else { &stripped };
        let mut sorted_bodies: Vec<&[u8]> = raw_bodies
            .iter()
            .copied()
            .filter(|b| !b.is_empty())
            .collect();
        if sorted_bodies.is_empty() {
            return match (has_empty, has_exact_cp) {
                (false, false) => Ok(()),
                (true, false) => self.filter_by_len_range(LenRange::exact(0), out),
                (false, true) => self.filter_by_len_range(LenRange::exact(cp_len_u32), out),
                (true, true) => self.filter_by_row_len(out, |rlen| rlen == 0 || rlen == cp_len_u32),
            };
        }
        sorted_bodies.sort_unstable_by(|a, b| cmp_bytes_case::<IGNORE_ASCII_CASE>(a, b));
        sorted_bodies.dedup_by(|a, b| bytes_eq(a, b, IGNORE_ASCII_CASE));

        let Some(len_range) =
            in_needles_len_range(cp_len_u32, has_empty, has_exact_cp, &sorted_bodies)
        else {
            return Ok(());
        };
        let set = NeedleSet::<IGNORE_ASCII_CASE>::new(&sorted_bodies);
        // Building a per-token tail-verdict table costs `O(T * K)` against `T <= 4096` symbols;
        // past 32 distinct needles, the setup cost outweighs per-row suffix skipping.
        const DELTA16_IN_TAIL_VERDICT_MAX_NEEDLES: usize = 32;
        let mut tail_verdicts = Vec::new();
        if sorted_bodies.len() <= DELTA16_IN_TAIL_VERDICT_MAX_NEEDLES
            && self.build_in_symbol_tail_verdicts::<IGNORE_ASCII_CASE>(
                &sorted_bodies,
                &mut tail_verdicts,
            )
            && !has_empty
            && !has_exact_cp
        {
            return Ok(());
        }
        let lens = self.fp.row_lens()?;
        let sym_view = self.fp.symbol_view(payload)?;
        self.fp.with_symbol_table(symbol_table, |table| {
            with_query_scratch(
                |s| &s.nfa_start,
                |tok0_buf| {
                    let tok0_max_lcp =
                        table.build_in_tok0_max_lcp::<IGNORE_ASCII_CASE>(&sorted_bodies, tok0_buf);
                    let cfg = (&sorted_bodies[..], &set, len_range, has_empty, has_exact_cp);
                    let views = (lens, plens, sym_view);
                    let tables = (table, tok0_max_lcp, &tail_verdicts[..]);
                    dispatch!(Level::new(), simd => match table.width() {
                        SymbolWidth::U8 => self
                            .scan_in_delta16_symbol_width::<_, IGNORE_ASCII_CASE, true>(
                                simd, views, tables, cfg, out,
                            ),
                        SymbolWidth::U12 => self
                            .scan_in_delta16_symbol_width::<_, IGNORE_ASCII_CASE, false>(
                                simd, views, tables, cfg, out,
                            ),
                    });
                },
            );
        });
        Ok(())
    }

    fn try_scan_in_rmp_radix_const_len<const IGNORE_ASCII_CASE: bool>(
        self,
        (ctx, lens, rmp): (
            RadixGroupCtx<'_>,
            IndexedPackedU32<'_>,
            RadixMultiPrefixView<'_>,
        ),
        (sets, needles): (&[PackedNeedleSet], &[&[u8]]),
        out: &mut [u64],
    ) -> Result<bool, FrseError> {
        let pcount = rmp.prefix_count();
        let (Some(const_len), Some(plen)) = (lens.constant_value(), rmp.uniform_prefix_len())
        else {
            return Ok(false);
        };
        if ctx.exceptions.is_some()
            || !matches!(ctx.validity, PageValidity::AllValid)
            || (const_len as usize) <= plen
        {
            return Ok(false);
        }
        let mut hit_bits = [0u64; RADIX_MULTI_PREFIX_MAX.div_ceil(64)];
        let mut hit_prefix_count = 0usize;
        for (id, set) in sets.iter().enumerate().take(pcount) {
            if !set.is_empty() && set.may_match_rlen(const_len) {
                hit_bits[id >> 6] |= 1u64 << (id & 63);
                hit_prefix_count += 1;
            }
        }
        let pcount_u32 = u32::try_from(pcount).expect("prefix count < 256 fits u32");
        let hit_shape = classify_dict_hits(&hit_bits, pcount_u32);
        let step = ctx.meta.packed_len_for_clean_row(const_len as usize - plen);
        match hit_shape {
            DictHitShape::Empty => return Ok(true),
            DictHitShape::Single(id) => {
                self.fill_rmp_prefix_matches(rmp, hit_shape, &hit_bits, out)?;
                self.scan_in_rmp_const_len_prefiltered(
                    (ctx, rmp),
                    (const_len, step, true, id as usize),
                    sets,
                    out,
                );
                return Ok(true);
            }
            // When <= 25% of distinct prefixes match any needle, prefiltering `MiniBlockIds`
            // eliminates >= 75% of rows (expected uniform) before touching the packed radix payload;
            // above 25%, scanning the fixed-stride packed payload directly with a combined tail set
            // and only unpacking `MiniBlockIds` on rare tail hits avoids a full `MiniBlockIds` pass.
            _ if hit_prefix_count.saturating_mul(4) <= pcount => {
                self.fill_rmp_prefix_matches(rmp, hit_shape, &hit_bits, out)?;
                self.scan_in_rmp_const_len_prefiltered(
                    (ctx, rmp),
                    (const_len, step, false, 0),
                    sets,
                    out,
                );
                return Ok(true);
            }
            _ => {}
        }
        self.scan_in_rmp_const_len_combined::<IGNORE_ASCII_CASE>(
            (ctx, rmp),
            (const_len, plen, step),
            (sets, needles, &hit_bits),
            out,
        )
    }

    fn scan_in_rmp_const_len_combined<const IGNORE_ASCII_CASE: bool>(
        self,
        (ctx, rmp): (RadixGroupCtx<'_>, RadixMultiPrefixView<'_>),
        (const_len, plen, step): (u32, usize, usize),
        (sets, needles, hit_bits): (&[PackedNeedleSet], &[&[u8]], &[u64]),
        out: &mut [u64],
    ) -> Result<bool, FrseError> {
        let pcount = rmp.prefix_count();
        let payload = ctx.radix_view.payload;
        let plen_u32 = u32::try_from(plen).expect("uniform prefix len < const_len fits u32");
        let mut combined_tails: Vec<&[u8]> = Vec::new();
        for &n in needles {
            if n.len() == const_len as usize {
                for id in 0..pcount {
                    if ((hit_bits[id >> 6] >> (id & 63)) & 1) != 0
                        && bytes_eq(&n[..plen], rmp.prefix(id), IGNORE_ASCII_CASE)
                    {
                        combined_tails.push(&n[plen..]);
                        break;
                    }
                }
            }
        }
        let Some(combined) =
            build_packed_radix_needle_set::<IGNORE_ASCII_CASE>(ctx.meta, plen_u32, &combined_tails)
        else {
            return Ok(false);
        };
        let mut id_buf = [0u32; PACKED_GROUP_SIZE];
        for (g, out_word) in self.groups(out) {
            let mut active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let base = ctx.radix_view.group_packed_offset(g);
            let mut cand = if active == u64::MAX {
                let group_bytes = &payload[base..base + PACKED_GROUP_SIZE * step];
                combined.scan_const_stride_64(const_len, group_bytes, step)
            } else {
                let mut hits = 0u64;
                while active != 0 {
                    let lane = active.trailing_zeros() as usize;
                    active &= active - 1;
                    let s = base + lane * step;
                    if combined.contains_known_len(const_len, &payload[s..s + step]) {
                        hits |= 1u64 << lane;
                    }
                }
                hits
            };
            if cand == 0 {
                continue;
            }
            let _ = rmp.unpack_ids_group(g, &mut id_buf);
            let mut bits = 0u64;
            while cand != 0 {
                let lane = cand.trailing_zeros() as usize;
                cand &= cand - 1;
                let s = base + lane * step;
                if sets[id_buf[lane] as usize].contains_known_len(const_len, &payload[s..s + step])
                {
                    bits |= 1u64 << lane;
                }
            }
            *out_word = bits;
        }
        Ok(true)
    }

    fn scan_in_rmp_const_len_prefiltered(
        self,
        (ctx, rmp): (RadixGroupCtx<'_>, RadixMultiPrefixView<'_>),
        (const_len, step, single_prefix, first_id): (u32, usize, bool, usize),
        sets: &[PackedNeedleSet],
        out: &mut [u64],
    ) {
        let payload = ctx.radix_view.payload;
        if single_prefix {
            let set = &sets[first_id];
            for (g, out_word) in self.groups(out) {
                let mut cand = *out_word;
                if cand == 0 {
                    continue;
                }
                let base = ctx.radix_view.group_packed_offset(g);
                let mut bits = 0u64;
                while cand != 0 {
                    let lane = cand.trailing_zeros() as usize;
                    cand &= cand - 1;
                    let s = base + lane * step;
                    if set.contains_known_len(const_len, &payload[s..s + step]) {
                        bits |= 1u64 << lane;
                    }
                }
                *out_word = bits;
            }
            return;
        }
        let mut id_buf = [0u32; PACKED_GROUP_SIZE];
        for (g, out_word) in self.groups(out) {
            let mut cand = *out_word;
            if cand == 0 {
                continue;
            }
            let _ = rmp.unpack_ids_group(g, &mut id_buf);
            let base = ctx.radix_view.group_packed_offset(g);
            let mut bits = 0u64;
            while cand != 0 {
                let lane = cand.trailing_zeros() as usize;
                cand &= cand - 1;
                let s = base + lane * step;
                if sets[id_buf[lane] as usize].contains_known_len(const_len, &payload[s..s + step])
                {
                    bits |= 1u64 << lane;
                }
            }
            *out_word = bits;
        }
    }

    fn scan_in_rmp_radix_groups<const IGNORE_ASCII_CASE: bool>(
        self,
        (ctx, lens, rmp): (
            RadixGroupCtx<'_>,
            IndexedPackedU32<'_>,
            RadixMultiPrefixView<'_>,
        ),
        (sets, exact_prefix, has_empty, needles): (
            &[PackedNeedleSet],
            &[bool; RADIX_MULTI_PREFIX_MAX],
            bool,
            &[&[u8]],
        ),
        raw_set: Option<&NeedleSet<'_, IGNORE_ASCII_CASE>>,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        if self.try_scan_in_rmp_radix_const_len::<IGNORE_ASCII_CASE>(
            (ctx, lens, rmp),
            (sets, needles),
            out,
        )? {
            return Ok(());
        }
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut id_buf = [0u32; PACKED_GROUP_SIZE];
        let mut res_lens = [0u32; PACKED_GROUP_SIZE];
        let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
        let mut ex_buf = Vec::new();
        for (g, out_word) in self.groups(out) {
            let mut active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let glen = lens.unpack_group(g, &mut rlen_buf);
            let _ = rmp.unpack_ids_group(g, &mut id_buf);
            let ex_mask = ctx.exceptions.map_or(0u64, |ex| ex.group_mask(g)) & active;
            let (mut bits, mut check_clean) = (0u64, 0u64);
            active &= !ex_mask;
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                let (rlen, id) = (rlen_buf[lane], id_buf[lane] as usize);
                if rlen == 0 {
                    if has_empty {
                        bits |= 1u64 << lane;
                    }
                } else if rlen as usize == rmp.prefix_len(id) {
                    if exact_prefix[id] {
                        bits |= 1u64 << lane;
                    }
                } else if sets[id].may_match_rlen(rlen) {
                    check_clean |= 1u64 << lane;
                }
            }
            if check_clean != 0 {
                rmp.fill_res_lens(&rlen_buf[..glen], &id_buf, &mut res_lens);
                ctx.compute_group_spans(g, &res_lens, &mut spans);
                while check_clean != 0 {
                    let lane = check_clean.trailing_zeros() as usize;
                    check_clean &= check_clean - 1;
                    let (ps, pe) = spans[lane];
                    if ps < pe
                        && sets[id_buf[lane] as usize].contains(
                            rlen_buf[lane],
                            &ctx.radix_view.payload[ps as usize..pe as usize],
                        )
                    {
                        bits |= 1u64 << lane;
                    }
                }
            }
            if ex_mask != 0
                && let (Some(ex), Some(rset)) = (ctx.exceptions, raw_set)
            {
                bits |= patch_rmp_in_exceptions(
                    rmp,
                    ex,
                    rset,
                    (g * PACKED_GROUP_SIZE, ex_mask, &id_buf),
                    &mut ex_buf,
                );
            }
            *out_word = bits;
        }
        Ok(())
    }

    fn filter_in_radix_multi_prefix<const IGNORE_ASCII_CASE: bool>(
        self,
        needles: &[&[u8]],
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let rmp = self
            .fp
            .radix_multi_prefix()?
            .expect("caller checked radix_multi_prefix");
        let has_empty = needles.iter().any(|n| n.is_empty());
        let lens = self.fp.row_lens()?;
        let fallback = self.fp.with_radix_ctx(|ctx| {
            let Some((sets, exact_prefix)) =
                build_rmp_packed_needle_sets::<IGNORE_ASCII_CASE>(ctx.meta, rmp, needles)
            else {
                return Ok(true);
            };
            let raw_set = ctx
                .exceptions
                .map(|_| NeedleSet::<IGNORE_ASCII_CASE>::new(needles));
            self.scan_in_rmp_radix_groups(
                (ctx, lens, rmp),
                (&sets, &exact_prefix, has_empty, needles),
                raw_set.as_ref(),
                out,
            )?;
            Ok(false)
        })??;
        if fallback {
            let set = NeedleSet::<IGNORE_ASCII_CASE>::new(needles);
            if let Some(len_range) = LenRange::between(set.min_len(), set.max_len()) {
                self.filter_rows_needle_set(&set, len_range, out)?;
            }
        }
        Ok(())
    }
}

#[inline(always)]
fn filter_rlen_set_mask(
    mut cand: u64,
    rlen_buf: &[u32; PACKED_GROUP_SIZE],
    packed_set: &PackedNeedleSet,
) -> u64 {
    let mut check = 0u64;
    while cand != 0 {
        let lane = cand.trailing_zeros() as usize;
        cand &= cand - 1;
        if packed_set.may_match_rlen(rlen_buf[lane]) {
            check |= 1u64 << lane;
        }
    }
    check
}

#[inline(always)]
fn classify_radix_in_lanes(
    mut cand: u64,
    rlen_buf: &[u32; PACKED_GROUP_SIZE],
    (cp_len, has_empty, has_exact_cp): (u32, bool, bool),
    packed_set: &PackedNeedleSet,
) -> (u64, u64) {
    let (mut bits, mut check) = (0u64, 0u64);
    while cand != 0 {
        let lane = cand.trailing_zeros() as usize;
        cand &= cand - 1;
        let rlen = rlen_buf[lane];
        if rlen == 0 {
            if has_empty {
                bits |= 1u64 << lane;
            }
        } else if cp_len > 0 && rlen == cp_len {
            if has_exact_cp {
                bits |= 1u64 << lane;
            }
        } else if packed_set.may_match_rlen(rlen) {
            check |= 1u64 << lane;
        }
    }
    (bits, check)
}

fn strip_in_body_needles<'n, const IGNORE_ASCII_CASE: bool>(
    fp: FramedPage<'_>,
    needles: &'n [&'n [u8]],
) -> (bool, bool, Vec<&'n [u8]>) {
    let cp = fp.const_prefix();
    let has_empty = (cp.is_empty() || fp.layout.header.const_prefix_allows_empty())
        && needles.iter().any(|n| n.is_empty());
    let has_exact_cp = !cp.is_empty()
        && needles
            .iter()
            .any(|&n| n.len() == cp.len() && bytes_eq(n, cp, IGNORE_ASCII_CASE));
    let stripped = if cp.is_empty() {
        Vec::new()
    } else {
        needles
            .iter()
            .filter(|&&n| n.len() > cp.len() && bytes_eq(&n[..cp.len()], cp, IGNORE_ASCII_CASE))
            .map(|&n| &n[cp.len()..])
            .collect()
    };
    (has_empty, has_exact_cp, stripped)
}

#[inline(always)]
fn eval_in_direct_symbol_row_width<const IS_U8: bool, const IGNORE_ASCII_CASE: bool>(
    (table, stream, first_tok, blen_u32, toks): (&SymbolTable, &[u8], usize, u32, Range<usize>),
    (body_needles, index, full_set): (
        &[&[u8]],
        &PrefixNeedleIndex<'_, IGNORE_ASCII_CASE>,
        Option<&NeedleSet<'_, IGNORE_ASCII_CASE>>,
    ),
    (head_buf, row_buf): (&mut [u8; 32], &mut Vec<u8>),
) -> bool {
    let blen = blen_u32 as usize;
    match index.mode() {
        PrefixIndexMode::Hashed(ht) => {
            let prefix_len = blen.min(16);
            table.decode_head16_from_first::<IS_U8>(
                stream,
                first_tok,
                toks.start + 1..toks.end,
                prefix_len,
                head_buf,
            );
            let head16 = pack_head16::<IGNORE_ASCII_CASE>(&head_buf[..prefix_len]);
            ht.probe_head16(head16, blen_u32, |bn| {
                table.early_exit_eq::<IGNORE_ASCII_CASE>(stream, toks.clone(), bn)
            })
        }
        PrefixIndexMode::Linear => body_needles.iter().any(|&bn| {
            bn.len() == blen && table.early_exit_eq::<IGNORE_ASCII_CASE>(stream, toks.clone(), bn)
        }),
        PrefixIndexMode::Colliding => {
            let set = full_set.expect("colliding PrefixNeedleIndex builds NeedleSet");
            let pad = usize::from(PHRASE_LEN_MAX);
            if row_buf.len() < blen + pad {
                row_buf.resize(blen + pad, 0);
            }
            let _ = table.decode_random_access_tokens::<false>(
                stream,
                toks,
                &mut row_buf[..blen + pad],
            );
            set.contains(&row_buf[..blen])
        }
    }
}

fn in_needles_len_range(
    cp_len: u32,
    has_empty: bool,
    has_exact_cp: bool,
    body_needles: &[&[u8]],
) -> Option<LenRange> {
    if has_empty {
        return Some(LenRange::ANY);
    }
    let (mut min_r, mut max_r) = (u32::MAX, 0u32);
    if has_exact_cp {
        min_r = min_r.min(cp_len);
        max_r = max_r.max(cp_len);
    }
    for &bn in body_needles {
        if let Ok(blen) = u32::try_from(bn.len())
            && let Some(rlen) = cp_len.checked_add(blen)
        {
            min_r = min_r.min(rlen);
            max_r = max_r.max(rlen);
        }
    }
    (min_r <= max_r).then_some(LenRange {
        min: min_r,
        max_incl: max_r,
    })
}

fn build_packed_radix_needle_set<const IGNORE_ASCII_CASE: bool>(
    meta: &ParsedRadixMeta,
    cp_len: u32,
    body_needles: &[&[u8]],
) -> Option<PackedNeedleSet> {
    let mut packed_buf = Vec::new();
    let mut entries = Vec::with_capacity(body_needles.len());
    let mut tmp = Vec::new();
    for &bn in body_needles {
        if bn.is_empty() {
            continue;
        }
        let Ok(bn_len_u32) = u32::try_from(bn.len()) else {
            continue;
        };
        let Some(rlen) = cp_len.checked_add(bn_len_u32) else {
            continue;
        };
        let packed = if IGNORE_ASCII_CASE {
            match try_pack_radix_eq_needle_ci(meta, bn, &mut tmp) {
                TryPackCi::Packed => true,
                TryPackCi::Impossible => false,
                TryPackCi::AmbiguousCase => return None,
            }
        } else {
            try_pack_radix_eq_needle(meta, bn, &mut tmp)
        };
        if packed {
            let start = u32::try_from(packed_buf.len()).ok()?;
            packed_buf.extend_from_slice(&tmp);
            let end = u32::try_from(packed_buf.len()).ok()?;
            entries.push((start, end, rlen));
        }
    }
    Some(PackedNeedleSet::new(packed_buf, entries))
}

fn build_rmp_packed_needle_sets<const IGNORE_ASCII_CASE: bool>(
    meta: &ParsedRadixMeta,
    rmp: RadixMultiPrefixView<'_>,
    needles: &[&[u8]],
) -> Option<(Vec<PackedNeedleSet>, [bool; RADIX_MULTI_PREFIX_MAX])> {
    let pcount = rmp.prefix_count();
    let mut exact_prefix = [false; RADIX_MULTI_PREFIX_MAX];
    let mut sets = Vec::with_capacity(pcount);
    let mut sub = Vec::new();
    for (id, exact_slot) in exact_prefix.iter_mut().enumerate().take(pcount) {
        let p = rmp.prefix(id);
        let plen_u32 = u32::try_from(p.len()).ok()?;
        sub.clear();
        for &n in needles {
            if n.len() >= p.len() && bytes_eq(&n[..p.len()], p, IGNORE_ASCII_CASE) {
                if n.len() == p.len() {
                    *exact_slot = true;
                } else {
                    sub.push(&n[p.len()..]);
                }
            }
        }
        let packed = build_packed_radix_needle_set::<IGNORE_ASCII_CASE>(meta, plen_u32, &sub)?;
        sets.push(packed);
    }
    Some((sets, exact_prefix))
}

#[inline]
fn patch_rmp_in_exceptions<const IGNORE_ASCII_CASE: bool>(
    rmp: RadixMultiPrefixView<'_>,
    ex: &RadixExceptions,
    rset: &NeedleSet<'_, IGNORE_ASCII_CASE>,
    (base, mut ex_mask, id_buf): (usize, u64, &[u32; PACKED_GROUP_SIZE]),
    ex_buf: &mut Vec<u8>,
) -> u64 {
    let mut bits = 0u64;
    while ex_mask != 0 {
        let lane = ex_mask.trailing_zeros() as usize;
        ex_mask &= ex_mask - 1;
        let row_id = u32::try_from(base + lane).expect("row_id < num_rows fits in u32");
        if let Some(tail) = ex.get(row_id) {
            ex_buf.clear();
            ex_buf.extend_from_slice(rmp.prefix(id_buf[lane] as usize));
            ex_buf.extend_from_slice(tail);
            if rset.contains(ex_buf) {
                bits |= 1u64 << lane;
            }
        }
    }
    bits
}

#[cfg(test)]
mod tests {
    use super::super::tests::expected_bitmap;
    use super::ascii_ci_word8;
    use crate::{EncodeInput, FrseCodec};

    fn assert_eq_ne_parity(
        page: crate::FrsePage<'_>,
        rows: &[Option<Vec<u8>>],
        needles: &[&[u8]],
        ranges: &[std::ops::Range<usize>],
    ) {
        let mut out = vec![u64::MAX; 16];
        for r in ranges {
            let r_u32 = u32::try_from(r.start).expect("fits")..u32::try_from(r.end).expect("fits");
            let words = r.len().div_ceil(64);
            let mask_dense = vec![0xAAAA_5555_AAAA_5555u64; words];
            let mut mask_sparse = vec![0u64; words];
            for idx in [0usize, 5, 63] {
                if idx < r.len() {
                    mask_sparse[idx >> 6] |= 1u64 << (idx & 63);
                }
            }
            for mask in [
                None,
                Some(mask_dense.as_slice()),
                Some(mask_sparse.as_slice()),
            ] {
                for &needle in needles {
                    for ci in [false, true] {
                        let build = || {
                            let mut f = page.filter().with_row_range(r_u32.clone());
                            if let Some(m) = mask {
                                f = f.with_selection_mask(m);
                            }
                            if ci {
                                f = f.ignore_ascii_case();
                            }
                            f
                        };
                        let eq_pred = |v: Option<&[u8]>| {
                            v.is_some_and(|s| {
                                if ci {
                                    s.eq_ignore_ascii_case(needle)
                                } else {
                                    s == needle
                                }
                            })
                        };
                        let ne_pred = |v: Option<&[u8]>| {
                            v.is_some_and(|s| {
                                if ci {
                                    !s.eq_ignore_ascii_case(needle)
                                } else {
                                    s != needle
                                }
                            })
                        };
                        out.fill(u64::MAX);
                        build().eq(needle, &mut out).expect("eq");
                        assert_eq!(out, expected_bitmap(rows, r.clone(), mask, eq_pred));

                        out.fill(u64::MAX);
                        build().ne(needle, &mut out).expect("ne");
                        assert_eq!(out, expected_bitmap(rows, r.clone(), mask, ne_pred));
                    }
                }
            }
        }
    }

    #[test]
    fn ascii_ci_head8_is_exact_over_all_byte_values() {
        for base in 0..=255u8 {
            let head = [base; 8];
            let (mask, target) = ascii_ci_word8(head);
            for probe in 0..=255u8 {
                let c = [probe; 8];
                let swar = (u64::from_ne_bytes(c) | mask) == target;
                assert_eq!(swar, probe.eq_ignore_ascii_case(&base));
            }
        }
    }

    #[test]
    fn eq_eq_ci_ne_direct_raw_binary_and_nulls() {
        let codec = FrseCodec::default();
        let mut raw_rows: Vec<Option<Vec<u8>>> = Vec::new();
        let mut raw_slices: Vec<Vec<u8>> = Vec::new();
        let mut raw_val = vec![0u8; 130usize.div_ceil(8)];
        for i in 0..130usize {
            let mut row = vec![0u8; 16];
            row[0] = b'A' + u8::try_from(i % 26).expect("fits");
            row[1] = b'a' + u8::try_from(i % 26).expect("fits");
            row[2] = 0x80u8.wrapping_add(u8::try_from(i).expect("fits"));
            row[3] = 0xFF;
            row[4..12].copy_from_slice(&(i as u64).to_le_bytes());
            row[12..16].copy_from_slice(b"AbCd");
            if i % 17 == 0 {
                raw_rows.push(None);
                raw_slices.push(Vec::new());
            } else {
                raw_val[i >> 3] |= 1u8 << (i & 7);
                raw_rows.push(Some(row.clone()));
                raw_slices.push(row);
            }
        }
        let raw_refs: Vec<&[u8]> = raw_slices.iter().map(Vec::as_slice).collect();
        let raw_buf = codec
            .encode_with(EncodeInput::slices(&raw_refs).with_validity(&raw_val))
            .expect("encode raw");
        let target_raw = raw_slices[5].clone();
        let mut target_raw_flipped = target_raw.clone();
        target_raw_flipped[0] ^= 0x20;
        target_raw_flipped[12] ^= 0x20;
        assert_eq_ne_parity(
            raw_buf.as_page(),
            &raw_rows,
            &[
                b"",
                b"short",
                &target_raw,
                &target_raw_flipped,
                b"\x80\xffnot_present_16",
            ],
            &[0..130, 0..1, 7..71, 63..129],
        );
    }

    #[test]
    fn eq_eq_ci_ne_whole_dict_hit_shapes() {
        let codec = FrseCodec::default();
        let vocab: [&[u8]; 6] = [
            b"Alpha/01",
            b"ALPHA/01",
            b"alpha/01",
            b"Beta/02",
            b"gamma/03",
            b"GAMMA/03",
        ];
        let mut wd_rows = Vec::new();
        let mut wd_slices = Vec::new();
        for i in 0..200usize {
            let s = vocab[i % vocab.len()].to_vec();
            wd_rows.push(Some(s.clone()));
            wd_slices.push(s);
        }
        let wd_refs: Vec<&[u8]> = wd_slices.iter().map(Vec::as_slice).collect();
        let wd_buf = codec.encode(&wd_refs).expect("encode whole_dict");
        assert_eq_ne_parity(
            wd_buf.as_page(),
            &wd_rows,
            &[
                b"",
                b"Alpha/01",
                b"aLpHa/01",
                b"Beta/02",
                b"beta/02",
                b"GAMMA/03",
                b"missing",
                b"\xc3\xa9",
            ],
            &[0..200, 1..65, 13..140],
        );
    }

    #[test]
    fn eq_eq_ci_ne_radix_and_multi_prefix_const_len_fast_paths() {
        let codec = FrseCodec::default();
        let mut hex_rows = Vec::new();
        let mut hex_slices = Vec::new();
        let mut rmp_rows = Vec::new();
        let mut rmp_slices = Vec::new();
        let prefixes = ["usr_", "USR_", "ord_", "txn_"];
        for i in 0..140usize {
            let h = format!("{:016x}{:016x}", i as u64 * 0x9E37_79B9, i as u64 ^ 0xCAFE);
            hex_rows.push(Some(h.as_bytes().to_vec()));
            hex_slices.push(h.as_bytes().to_vec());

            let p = prefixes[i % prefixes.len()];
            let r = format!("{p}{h}");
            rmp_rows.push(Some(r.as_bytes().to_vec()));
            rmp_slices.push(r.as_bytes().to_vec());
        }
        let hex_refs: Vec<&[u8]> = hex_slices.iter().map(Vec::as_slice).collect();
        let hex_buf = codec.encode(&hex_refs).expect("encode hex");
        let hex_target = hex_slices[70].clone();
        let hex_upper: Vec<u8> = hex_target.iter().map(u8::to_ascii_uppercase).collect();
        assert_eq_ne_parity(
            hex_buf.as_page(),
            &hex_rows,
            &[
                b"",
                b"short",
                &hex_target,
                &hex_upper,
                b"zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz",
            ],
            &[0..140, 0..1, 5..70, 64..135],
        );

        let rmp_refs: Vec<&[u8]> = rmp_slices.iter().map(Vec::as_slice).collect();
        let rmp_buf = codec.encode(&rmp_refs).expect("encode rmp");
        let rmp_target = rmp_slices[70].clone();
        let rmp_upper: Vec<u8> = rmp_target.iter().map(u8::to_ascii_uppercase).collect();
        assert_eq_ne_parity(
            rmp_buf.as_page(),
            &rmp_rows,
            &[
                b"",
                b"usr_",
                &rmp_target,
                &rmp_upper,
                b"ord_zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz",
            ],
            &[0..140, 3..68, 63..139],
        );
    }

    fn assert_in_values_parity(
        page: crate::FrsePage<'_>,
        rows: &[Option<Vec<u8>>],
        needle_sets: &[Vec<Vec<u8>>],
        ranges: &[std::ops::Range<usize>],
    ) {
        let mut out = vec![u64::MAX; 16];
        for r in ranges {
            let r_u32 = u32::try_from(r.start).expect("fits")..u32::try_from(r.end).expect("fits");
            let words = r.len().div_ceil(64);
            let mask_dense = vec![0xAAAA_5555_AAAA_5555u64; words];
            let mut mask_sparse = vec![0u64; words];
            for idx in [0usize, 5, 63] {
                if idx < r.len() {
                    mask_sparse[idx >> 6] |= 1u64 << (idx & 63);
                }
            }
            for mask in [
                None,
                Some(mask_dense.as_slice()),
                Some(mask_sparse.as_slice()),
            ] {
                for nset in needle_sets {
                    let refs: Vec<&[u8]> = nset.iter().map(Vec::as_slice).collect();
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
                        let expected = expected_bitmap(rows, r.clone(), mask, |v| {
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
                        assert_eq!(
                            out,
                            expected,
                            "in_values mismatch (ci={ci}, count={}, range={r:?})",
                            refs.len()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn in_values_whole_dict_all_bit_widths() {
        let codec = FrseCodec::default();
        for card in [2usize, 12, 96, 200] {
            let vocab: Vec<Vec<u8>> = (0..card)
                .map(|i| format!("Region-{:03}/Svc-{:02}", i, i % 7).into_bytes())
                .collect();
            let mut rows = Vec::with_capacity(260);
            let mut slices = Vec::with_capacity(260);
            for i in 0..260usize {
                let s = vocab[i % card].clone();
                rows.push(Some(s.clone()));
                slices.push(s);
            }
            let refs: Vec<&[u8]> = slices.iter().map(Vec::as_slice).collect();
            let buf = codec.encode(&refs).expect("encode whole_dict");
            let mut large: Vec<Vec<u8>> = (0..card.min(40))
                .step_by(2)
                .map(|i| vocab[i].clone())
                .collect();
            large.push(b"missing_key".to_vec());
            large.push(vocab[0].clone());
            let mut small = vec![vocab[0].clone(), b"missing".to_vec()];
            if card > 1 {
                let mut flipped = vocab[card - 1].clone();
                flipped[0] = flipped[0].to_ascii_lowercase();
                small.push(flipped);
            }
            assert_in_values_parity(
                buf.as_page(),
                &rows,
                &[
                    vec![],
                    vec![vocab[0].clone()],
                    vec![b"".to_vec(), vocab[0].clone()],
                    small,
                    large,
                ],
                &[0..260, 0..1, 7..71, 63..259],
            );
        }
    }

    #[test]
    fn in_values_radix_and_multi_prefix_const_len() {
        let codec = FrseCodec::default();
        let mut hex_rows = Vec::new();
        let mut hex_slices = Vec::new();
        let mut rmp_rows = Vec::new();
        let mut rmp_slices = Vec::new();
        let prefixes = ["usr_", "ord_", "txn_", "pay_", "inv_", "log_"];
        for i in 0..160usize {
            let h = format!("{:016x}{:016x}", i as u64 * 0x9E37_79B9, i as u64 ^ 0xBEEF);
            hex_rows.push(Some(h.as_bytes().to_vec()));
            hex_slices.push(h.as_bytes().to_vec());

            let p = prefixes[i % prefixes.len()];
            let r = format!("{p}{h}");
            rmp_rows.push(Some(r.as_bytes().to_vec()));
            rmp_slices.push(r.as_bytes().to_vec());
        }
        for (rows, slices) in [(&hex_rows, &hex_slices), (&rmp_rows, &rmp_slices)] {
            let refs: Vec<&[u8]> = slices.iter().map(Vec::as_slice).collect();
            let buf = codec.encode(&refs).expect("encode radix");
            let mut n4 = vec![
                slices[0].clone(),
                slices[17].clone(),
                slices[64].clone(),
                slices[159].clone(),
            ];
            n4[1] = n4[1].to_ascii_uppercase();
            let mut n32: Vec<Vec<u8>> = (0..32)
                .map(|k| slices[(k * 5) % slices.len()].clone())
                .collect();
            n32.push(slices[0].clone());
            n32.push(b"".to_vec());
            n32.push(b"short".to_vec());
            assert_in_values_parity(
                buf.as_page(),
                rows,
                &[
                    vec![],
                    vec![slices[3].clone()],
                    vec![slices[3].clone(), b"x".to_vec()],
                    n4,
                    n32,
                ],
                &[0..160, 0..1, 5..70, 63..159],
            );
        }
    }
}
