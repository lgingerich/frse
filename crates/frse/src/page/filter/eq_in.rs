use std::ops::Range;

use super::super::{
    FramedPage, GroupLens, PageKind, PageValidity, ParsedRadixMeta, RADIX_MULTI_PREFIX_MAX,
    RadixGroupCtx, RadixMultiPrefixView, bitmap_words, compute_radix_group_spans,
    fill_rmp_res_lens, sorted_binary_search,
};
use super::delta16::delta16_supports_lcp_scan;
use super::fallback::LenRange;
use super::radix::{
    TryPackCi, try_pack_radix_eq_needle, try_pack_radix_eq_needle_ci, unpack_radix_cp_spans,
};
use super::{FramedScan, PageScan, TokenProbe, bytes_eq};
use crate::codecs::radix::RadixExceptions;
use crate::codecs::row_lz::{decode_row_lz, decode_row_lz_prefix};
use crate::codecs::symbol::{
    NeedleHeads, NeedleTails, PHRASE_LEN_MAX, SymbolTable, Verdict, symbol_early_exit_eq,
};
use crate::errors::FrseError;
use crate::page::DELTA16_GROUP_SIZE;
use crate::page::layout::{ResidualLayout, SectionSpan};
use crate::util::bitmap::set_bit;
use crate::util::bytes::{
    NEEDLE_HASH_SET_MIN, NeedleSet, PackedNeedleSet, PrefixNeedleIndex, pack_head16,
};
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
                let Ok(target_id) = sorted_binary_search(wd.dict_page(), needle)? else {
                    return Ok(());
                };
                self.project_whole_dict(wd, |ids, active| {
                    ids.filter_id_eq(target_id, active, out);
                })
            }
            PageKind::WholeDict(wd) => self.filter_whole_dict_delegated(wd, out, |f, hits| {
                f.ignore_ascii_case().eq(needle, hits)
            }),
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
                    return self.filter_whole_dict_delegated(wd, out, |f, hits| {
                        f.in_values(needles, hits)
                    });
                }
                let dict_page = wd.dict_page();
                let mut hit_bits = vec![0u64; bitmap_words(dict_count)];
                let mut any = false;
                for &needle in needles {
                    if let Ok(id) = sorted_binary_search(dict_page, needle)? {
                        set_bit(&mut hit_bits, id as usize);
                        any = true;
                    }
                }
                if !any {
                    return Ok(());
                }
                self.project_whole_dict(wd, |ids, active| {
                    ids.filter_hit_set(&hit_bits, active, out);
                })
            }
            PageKind::WholeDict(wd) => self.filter_whole_dict_delegated(wd, out, |f, hits| {
                f.ignore_ascii_case().in_values(needles, hits)
            }),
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

impl FramedScan<'_> {
    fn filter_eq_direct_symbol(
        self,
        target_len: u32,
        body_needle: &[u8],
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        self.scan_direct_symbol_verdicts(
            out,
            (TokenProbe::First, true, LenRange::exact(target_len)),
            |t, v| {
                let _ = if ignore_ascii_case {
                    t.build_eq_ignore_ascii_case_verdicts(body_needle, v)
                } else {
                    t.build_eq_verdicts(body_needle, v)
                };
            },
            |_, _, _, _| None,
            |t, s, _, toks| {
                if ignore_ascii_case {
                    symbol_early_exit_eq::<true>(t, s, toks, body_needle)
                } else {
                    symbol_early_exit_eq::<false>(t, s, toks, body_needle)
                }
            },
        )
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
            return self.filter_by_row_len(out, |rlen| rlen == 0);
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
            return self.filter_by_row_len(out, |rlen| rlen == target_len);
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
            self.filter_rows(out, LenRange::exact(target_len), |row| {
                row.eq_ignore_ascii_case(needle)
            })
        } else if needle.len() >= 8 {
            let head = u64::from_ne_bytes([
                needle[0], needle[1], needle[2], needle[3], needle[4], needle[5], needle[6],
                needle[7],
            ]);
            self.filter_rows(out, LenRange::exact(target_len), |row| {
                let rhead = u64::from_ne_bytes([
                    row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7],
                ]);
                rhead == head && row[8..] == needle[8..]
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

    fn filter_in_direct_symbol<const IGNORE_ASCII_CASE: bool>(
        self,
        needles: &[&[u8]],
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let cp = self.fp.const_prefix();
        let cp_len_u32 = self.fp.cp_len();
        let (has_empty, has_exact_cp, stripped) =
            strip_in_body_needles::<IGNORE_ASCII_CASE>(self.fp, needles);
        let body_needles: &[&[u8]] = if cp.is_empty() { needles } else { &stripped };
        if !cp.is_empty() && body_needles.is_empty() {
            if !has_empty && !has_exact_cp {
                return Ok(());
            }
            return self.filter_by_row_len(out, |rlen| {
                (has_empty && rlen == 0) || (has_exact_cp && rlen == cp_len_u32)
            });
        }
        let index = PrefixNeedleIndex::<IGNORE_ASCII_CASE>::new(body_needles);
        let full_set = index
            .has_colliding_heads()
            .then(|| NeedleSet::<IGNORE_ASCII_CASE>::new(body_needles));
        let heads = NeedleHeads::new::<IGNORE_ASCII_CASE>(body_needles);
        let mut tail_verdicts = Vec::new();
        if self.build_in_symbol_tail_verdicts::<IGNORE_ASCII_CASE>(body_needles, &mut tail_verdicts)
            && !has_empty
            && !has_exact_cp
        {
            return Ok(());
        }
        let (mut head_buf, mut row_buf) = ([0u8; 32], Vec::new());
        self.scan_direct_symbol_verdicts(
            out,
            (
                TokenProbe::First,
                !has_empty && !has_exact_cp,
                LenRange::ANY,
            ),
            |t, v| {
                let _ = t.build_in_verdicts::<IGNORE_ASCII_CASE>(&heads, v);
            },
            |_, _, rlen, _| {
                if rlen == 0 {
                    Some(has_empty)
                } else if cp_len_u32 > 0 && rlen == cp_len_u32 {
                    Some(has_exact_cp)
                } else if rlen < cp_len_u32 || !index.may_match_len((rlen - cp_len_u32) as usize) {
                    Some(false)
                } else {
                    None
                }
            },
            |t, s, rlen, toks| {
                if !tail_verdicts.is_empty()
                    && tail_verdicts[t.token_at(s, toks.end - 1)] == Verdict::Reject
                {
                    return false;
                }
                eval_in_direct_symbol_row(
                    (t, s, rlen - cp_len_u32, toks),
                    body_needles,
                    &index,
                    full_set.as_ref(),
                    (&mut head_buf, &mut row_buf),
                )
            },
        )
    }

    fn filter_in_direct_row_lz<const IGNORE_ASCII_CASE: bool>(
        self,
        payload: SectionSpan,
        needles: &[&[u8]],
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let cp = self.fp.const_prefix();
        let cp_len_u32 = self.fp.cp_len();
        let (has_empty, has_exact_cp, stripped) =
            strip_in_body_needles::<IGNORE_ASCII_CASE>(self.fp, needles);
        let body_needles: &[&[u8]] = if cp.is_empty() { needles } else { &stripped };
        if !cp.is_empty() && body_needles.is_empty() {
            if !has_empty && !has_exact_cp {
                return Ok(());
            }
            return self.filter_by_row_len(out, |rlen| {
                (has_empty && rlen == 0) || (has_exact_cp && rlen == cp_len_u32)
            });
        }
        let Some(len_range) =
            in_needles_len_range(cp_len_u32, has_empty, has_exact_cp, body_needles)
        else {
            return Ok(());
        };
        let index = PrefixNeedleIndex::<IGNORE_ASCII_CASE>::new(body_needles);
        let full_set =
            (!index.is_hashed()).then(|| NeedleSet::<IGNORE_ASCII_CASE>::new(body_needles));
        let mut head_buf = [0u8; 16];
        let mut row_buf = Vec::new();
        self.scan_direct_row_lz_groups(payload, len_range, out, |dict, comp, rlen| {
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
            if let Some(ref set) = full_set {
                row_buf.resize(blen, 0);
                decode_row_lz(dict, comp, &mut row_buf[..blen]);
                return set.contains(&row_buf[..blen]);
            }
            let prefix_len = blen.min(16);
            let _ = decode_row_lz_prefix(dict, comp, &mut head_buf[..prefix_len]);
            let head16 = pack_head16::<IGNORE_ASCII_CASE>(&head_buf[..prefix_len]);
            index.probe_head16(head16, blen_u32, |bn| {
                row_buf.resize(blen, 0);
                decode_row_lz(dict, comp, &mut row_buf[..blen]);
                bytes_eq(&row_buf[..blen], bn, IGNORE_ASCII_CASE)
            })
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
                for lane in 0..PACKED_GROUP_SIZE {
                    let s = base + lane * step;
                    if packed_set.contains(const_len, &payload[s..s + step]) {
                        bits |= 1u64 << lane;
                    }
                }
            } else {
                while active != 0 {
                    let lane = active.trailing_zeros() as usize;
                    active &= active - 1;
                    let s = base + lane * step;
                    if packed_set.contains(const_len, &payload[s..s + step]) {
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
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut res_lens = [0u32; PACKED_GROUP_SIZE];
        let mut spans = [(0u32, 0u32); PACKED_GROUP_SIZE];
        for (g, out_word) in self.groups(out) {
            let mut cand = self.active_word(g);
            if cand == 0 {
                continue;
            }
            let glen = lens.unpack_group(g, &mut rlen_buf);
            let mut bits = 0u64;
            let mut check_packed = 0u64;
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
                    check_packed |= 1u64 << lane;
                }
            }
            if check_packed != 0 {
                let _ = unpack_radix_cp_spans(ctx, g, glen, &rlen_buf, &mut res_lens, &mut spans);
                while check_packed != 0 {
                    let lane = check_packed.trailing_zeros() as usize;
                    check_packed &= check_packed - 1;
                    let (ps, pe) = spans[lane];
                    if ps < pe
                        && packed_set.contains(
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
        let cp = self.fp.const_prefix();
        let cp_len = self.fp.cp_len();
        let (has_empty, has_exact_cp, stripped) =
            strip_in_body_needles::<IGNORE_ASCII_CASE>(self.fp, needles);
        let body_needles: &[&[u8]] = if cp.is_empty() { needles } else { &stripped };
        if !cp.is_empty() && body_needles.is_empty() {
            if !has_empty && !has_exact_cp {
                return Ok(());
            }
            return self.filter_by_row_len(out, |rlen| {
                (has_empty && rlen == 0) || (has_exact_cp && rlen == cp_len)
            });
        }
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
                self.filter_rows(out, len_range, |row| set.contains(row))?;
            }
        }
        Ok(())
    }

    fn filter_in_delta16_symbol<const IGNORE_ASCII_CASE: bool>(
        self,
        (symbol_table, payload): (SectionSpan, SectionSpan),
        plens: IndexedPackedU32<'_>,
        needles: &[&[u8]],
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let set = NeedleSet::<IGNORE_ASCII_CASE>::new(needles);
        let Some(len_range) = LenRange::between(set.min_len(), set.max_len()) else {
            return Ok(());
        };
        if needles.len() > 32 && self.should_use_tiled_symbol_scan() {
            return self.filter_delta16_symbol_tiled_in_place(
                (symbol_table, payload),
                plens,
                len_range,
                out,
                |row| set.contains(row),
            );
        }
        let mut tail_verdicts = Vec::new();
        if needles.len() <= 32 {
            let _ = self
                .build_in_symbol_tail_verdicts::<IGNORE_ASCII_CASE>(needles, &mut tail_verdicts);
        }
        let lens = self.fp.row_lens()?;
        let sym_view = self.fp.symbol_view(payload)?;
        let cp = self.fp.const_prefix();
        let mut row_buf = Vec::new();
        self.fp.with_symbol_table(symbol_table, |table| {
            let mut gbuf = GroupLens::new();
            let mut tok_offs = [0usize; PACKED_GROUP_SIZE + 1];
            for (g, out_word) in self.groups(out) {
                let active = self.active_word(g);
                if active == 0 {
                    continue;
                }
                let glen = gbuf.unpack(g, lens, Some(plens));
                let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offs);
                let cand = filter_delta16_in_candidates(
                    active,
                    &set,
                    &tail_verdicts,
                    (table, sym_view.stream),
                    (&gbuf, &tok_offs),
                );
                if cand == 0 {
                    continue;
                }
                *out_word = scan_delta16_symbol_padded(
                    (cand, glen, cp),
                    (table, sym_view.stream),
                    (&gbuf, &tok_offs),
                    &mut row_buf,
                    |row| set.contains(row),
                );
            }
        });
        Ok(())
    }

    fn try_scan_in_rmp_radix_const_len(
        self,
        (ctx, lens, rmp): (
            RadixGroupCtx<'_>,
            IndexedPackedU32<'_>,
            RadixMultiPrefixView<'_>,
        ),
        sets: &[PackedNeedleSet],
        out: &mut [u64],
    ) -> bool {
        let pcount = rmp.prefix_count();
        let uniform_plen = (pcount > 0)
            .then(|| rmp.prefix_len(0))
            .filter(|&p0| (1..pcount).all(|id| rmp.prefix_len(id) == p0));
        let (Some(const_len), Some(plen)) = (lens.constant_value(), uniform_plen) else {
            return false;
        };
        if ctx.exceptions.is_some()
            || !matches!(ctx.validity, PageValidity::AllValid)
            || (const_len as usize) <= plen
        {
            return false;
        }
        let step = ctx.meta.packed_len_for_clean_row(const_len as usize - plen);
        let payload = ctx.radix_view.payload;
        let mut id_buf = [0u32; PACKED_GROUP_SIZE];
        for (g, out_word) in self.groups(out) {
            let mut active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let _ = rmp.unpack_ids_group(g, &mut id_buf);
            let base = ctx.radix_view.group_packed_offset(g);
            let mut bits = 0u64;
            if active == u64::MAX {
                for lane in 0..PACKED_GROUP_SIZE {
                    let s = base + lane * step;
                    if sets[id_buf[lane] as usize].contains(const_len, &payload[s..s + step]) {
                        bits |= 1u64 << lane;
                    }
                }
            } else {
                while active != 0 {
                    let lane = active.trailing_zeros() as usize;
                    active &= active - 1;
                    let s = base + lane * step;
                    if sets[id_buf[lane] as usize].contains(const_len, &payload[s..s + step]) {
                        bits |= 1u64 << lane;
                    }
                }
            }
            *out_word = bits;
        }
        true
    }

    fn scan_in_rmp_radix_groups<const IGNORE_ASCII_CASE: bool>(
        self,
        (ctx, lens, rmp): (
            RadixGroupCtx<'_>,
            IndexedPackedU32<'_>,
            RadixMultiPrefixView<'_>,
        ),
        (sets, exact_prefix, has_empty): (
            &[PackedNeedleSet],
            &[bool; RADIX_MULTI_PREFIX_MAX],
            bool,
        ),
        raw_set: Option<&NeedleSet<'_, IGNORE_ASCII_CASE>>,
        out: &mut [u64],
    ) {
        if self.try_scan_in_rmp_radix_const_len((ctx, lens, rmp), sets, out) {
            return;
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
                fill_rmp_res_lens(rmp, &rlen_buf[..glen], &id_buf, &mut res_lens);
                compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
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
                return true;
            };
            let raw_set = ctx
                .exceptions
                .map(|_| NeedleSet::<IGNORE_ASCII_CASE>::new(needles));
            self.scan_in_rmp_radix_groups(
                (ctx, lens, rmp),
                (&sets, &exact_prefix, has_empty),
                raw_set.as_ref(),
                out,
            );
            false
        })?;
        if fallback {
            let set = NeedleSet::<IGNORE_ASCII_CASE>::new(needles);
            if let Some(len_range) = LenRange::between(set.min_len(), set.max_len()) {
                self.filter_rows(out, len_range, |row| set.contains(row))?;
            }
        }
        Ok(())
    }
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

#[inline]
fn eval_in_direct_symbol_row<const IGNORE_ASCII_CASE: bool>(
    (t, s, blen_u32, toks): (&SymbolTable, &[u8], u32, Range<usize>),
    body_needles: &[&[u8]],
    index: &PrefixNeedleIndex<'_, IGNORE_ASCII_CASE>,
    full_set: Option<&NeedleSet<'_, IGNORE_ASCII_CASE>>,
    (head_buf, row_buf): (&mut [u8; 32], &mut Vec<u8>),
) -> bool {
    let blen = blen_u32 as usize;
    if let Some(set) = full_set {
        let pad = usize::from(PHRASE_LEN_MAX);
        if row_buf.len() < blen + pad {
            row_buf.resize(blen + pad, 0);
        }
        let _ = t.decode_random_access_tokens::<false>(s, toks, &mut row_buf[..blen + pad]);
        return set.contains(&row_buf[..blen]);
    }
    if !index.is_hashed() {
        return body_needles.iter().any(|&bn| {
            bn.len() == blen && symbol_early_exit_eq::<IGNORE_ASCII_CASE>(t, s, toks.clone(), bn)
        });
    }
    let prefix_len = blen.min(16);
    let _ = t.decode_prefix_exact(s, toks.clone(), &mut head_buf[..prefix_len + 16]);
    let head16 = pack_head16::<IGNORE_ASCII_CASE>(&head_buf[..prefix_len]);
    index.probe_head16(head16, blen_u32, |bn| {
        symbol_early_exit_eq::<IGNORE_ASCII_CASE>(t, s, toks.clone(), bn)
    })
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

/// Fast padded `Delta16 + Symbol` quarter scan using `decode_random_access_tokens::<false>`
/// (16B wild copies with `PHRASE_LEN_MAX` scratch headroom and zero per-row zero-fill).
#[inline]
fn scan_delta16_symbol_padded(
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

#[inline]
fn filter_delta16_in_candidates<const IGNORE_ASCII_CASE: bool>(
    mut active: u64,
    set: &NeedleSet<'_, IGNORE_ASCII_CASE>,
    tail_verdicts: &[Verdict],
    (table, stream): (&SymbolTable, &[u8]),
    (gbuf, tok_offs): (&GroupLens, &[usize; PACKED_GROUP_SIZE + 1]),
) -> u64 {
    let mut cand = 0u64;
    while active != 0 {
        let lane = active.trailing_zeros() as usize;
        active &= active - 1;
        if !set.may_match_len(gbuf.rlens[lane] as usize) {
            continue;
        }
        let (ts, te) = (tok_offs[lane], tok_offs[lane + 1]);
        if !tail_verdicts.is_empty()
            && ts < te
            && tail_verdicts[table.token_at(stream, te - 1)] == Verdict::Reject
        {
            continue;
        }
        cand |= 1u64 << lane;
    }
    cand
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
