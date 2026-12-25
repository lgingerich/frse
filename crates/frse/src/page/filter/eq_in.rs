use std::ops::Range;

use super::delta16::{for_each_delta16_quarter, quarter_min_plen_tail};
use super::needle_set::{Fast8Prefilter, NEEDLE_HASH_SET_MIN, NeedleSet, PackedNeedleSet};
use super::radix::{
    TryPackCi, clean_radix_const_res_len, scan_fixed_stride_groups_with, try_pack_radix_eq_needle,
};
use super::scan::{
    FramedScan, LenRange, PageScan, bytes_eq, eval_lanes, read_sym_tok,
    should_build_symbol_verdicts, unpack_group_and_filter_len, with_query_scratch,
};
use crate::codecs::Verdict;
use crate::codecs::symbol::{
    NeedleAffixes, PHRASE_LEN_MAX, SymbolTable, SymbolWidth, cmp_bytes_case, max_lcp_in_sorted,
};
use crate::errors::FrseError;
use crate::page::layout::{ResidualLayout, SectionSpan};
use crate::page::repr::{FramedPage, GroupLens, PageKind, ParsedRadixMeta, SymbolPayloadView};
use crate::util::bitmap::{BITMAP_WORD_BITS, set_bit};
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
            PageKind::Constant(cp) => {
                self.fill_if(bytes_eq(cp.value(), needle, self.ignore_ascii_case), out)
            }
            PageKind::Framed(fp) if self.ignore_ascii_case => self
                .framed(fp)
                .filter_eq_or_starts_with::<false, true>(needle, out),
            PageKind::Framed(fp) => self
                .framed(fp)
                .filter_eq_or_starts_with::<false, false>(needle, out),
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
            PageKind::Constant(cp) => {
                let val = cp.value();
                let matched = needles
                    .iter()
                    .any(|&n| bytes_eq(val, n, self.ignore_ascii_case));
                self.fill_if(matched, out)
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

impl FramedScan<'_> {
    fn filter_in_values<const IGNORE_ASCII_CASE: bool>(
        self,
        needles: &[&[u8]],
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let cp_len = self.fp.cp_len();
        let (has_empty, has_exact_cp, stripped) =
            strip_in_body_needles::<IGNORE_ASCII_CASE>(self.fp, needles);
        if has_empty {
            self.filter_by_len_range::<false>(LenRange::exact(0), out)?;
        }
        if has_exact_cp {
            self.filter_by_len_range::<false>(LenRange::exact(cp_len), out)?;
        }
        let body_needles: &[&[u8]] = if cp_len == 0 && !has_empty {
            needles
        } else {
            &stripped
        };
        if body_needles.is_empty() {
            return Ok(());
        }
        let Some(len_range) = in_needles_len_range(cp_len, body_needles) else {
            return Ok(());
        };
        let lens = self.fp.row_lens()?;
        if lens.constant_value().is_some_and(|c| !len_range.matches(c)) {
            return Ok(());
        }
        if let Some(plens) = self.fp.delta16_prefix_lens()? {
            if let ResidualLayout::Symbol {
                symbol_table,
                payload,
            } = self.fp.layout.residuals
            {
                return self.filter_in_delta16_symbol::<IGNORE_ASCII_CASE>(
                    (symbol_table, payload),
                    (plens, len_range),
                    body_needles,
                    out,
                );
            }
        } else if self.filter_in_direct_residual::<IGNORE_ASCII_CASE>(
            lens,
            cp_len,
            len_range,
            body_needles,
            out,
        )? {
            return Ok(());
        }
        out.fill(0);
        let set = NeedleSet::<IGNORE_ASCII_CASE>::new(needles);
        let Some(full_range) = LenRange::between(set.min_len(), set.max_len()) else {
            return Ok(());
        };
        self.filter_rows(out, full_range, |row| set.contains(row))
    }

    fn filter_in_direct_residual<const IGNORE_ASCII_CASE: bool>(
        self,
        lens: IndexedPackedU32<'_>,
        cp_len: u32,
        len_range: LenRange,
        body_needles: &[&[u8]],
        out: &mut [u64],
    ) -> Result<bool, FrseError> {
        match self.fp.layout.residuals {
            ResidualLayout::Symbol { .. } => {
                self.filter_in_direct_symbol::<IGNORE_ASCII_CASE>(
                    lens,
                    len_range,
                    body_needles,
                    out,
                )?;
                Ok(true)
            }
            ResidualLayout::Radix { .. } => {
                self.filter_in_direct_radix::<IGNORE_ASCII_CASE>(lens, body_needles, out)
            }
            ResidualLayout::RowLz { payload } => {
                self.filter_in_direct_row_lz::<IGNORE_ASCII_CASE>(
                    payload,
                    len_range,
                    body_needles,
                    out,
                )?;
                Ok(true)
            }
            ResidualLayout::Raw { payload } if cp_len == 0 => {
                if let Some(const_len) = lens.constant_value() {
                    self.filter_in_direct_raw_const_len::<IGNORE_ASCII_CASE>(
                        payload,
                        const_len,
                        body_needles,
                        out,
                    )?;
                    return Ok(true);
                }
                Ok(false)
            }
            _ => Ok(false),
        }
    }

    fn filter_in_direct_raw_const_len<const IGNORE_ASCII_CASE: bool>(
        self,
        payload: SectionSpan,
        const_len: u32,
        body_needles: &[&[u8]],
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let set = NeedleSet::<IGNORE_ASCII_CASE>::new(body_needles);
        if !set.may_match_len(const_len as usize) {
            return Ok(());
        }
        let raw_view = self.fp.raw_view(payload)?;
        let step = const_len as usize;
        match set.build_fast8_prefilter() {
            Fast8Prefilter::Small(anchors) if step >= 8 => {
                self.scan_raw_const_len(raw_view.data, step, out, &mut |row| {
                    Fast8Prefilter::may_match_small(
                        anchors,
                        super::needle_set::read_word8::<IGNORE_ASCII_CASE>(row),
                    ) && set.contains_cold(row)
                });
            }
            Fast8Prefilter::Bloom { words, mask } if step >= 8 => {
                self.scan_raw_const_len(raw_view.data, step, out, &mut |row| {
                    Fast8Prefilter::may_match_bloom(
                        &words,
                        mask,
                        super::needle_set::read_word8::<IGNORE_ASCII_CASE>(row),
                    ) && set.contains_cold(row)
                });
            }
            _ => {
                self.scan_raw_const_len(raw_view.data, step, out, &mut |row| set.contains(row));
            }
        }
        Ok(())
    }

    fn filter_in_direct_symbol<const IGNORE_ASCII_CASE: bool>(
        self,
        lens: IndexedPackedU32<'_>,
        len_range: LenRange,
        body_needles: &[&[u8]],
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let ResidualLayout::Symbol {
            symbol_table,
            payload,
        } = self.fp.layout.residuals
        else {
            unreachable!("filter_in_direct_symbol requires ResidualLayout::Symbol");
        };
        let cp_len = self.fp.cp_len();
        let sym_view = self.fp.symbol_view(payload)?;
        let set = NeedleSet::<IGNORE_ASCII_CASE>::new(body_needles);
        let max_active = self.scope.max_active_rows();
        self.fp.with_symbol_table(symbol_table, |table| {
            let use_verdicts = should_build_symbol_verdicts(max_active, table.symbol_count());
            with_query_scratch(
                |s| &s.tail_verdicts,
                |tail_v| {
                    tail_v.clear();
                    if use_verdicts {
                        let tails = NeedleAffixes::tails::<IGNORE_ASCII_CASE>(body_needles);
                        if table
                            .build_in_affix_verdicts::<true, IGNORE_ASCII_CASE>(&tails, tail_v)
                            .iter()
                            .all(|&x| x == Verdict::Reject)
                        {
                            return;
                        }
                    }
                    with_query_scratch(
                        |s| &s.verdicts,
                        |head_v| {
                            if use_verdicts {
                                let heads = NeedleAffixes::heads::<IGNORE_ASCII_CASE>(body_needles);
                                if table
                                    .build_in_affix_verdicts::<false, IGNORE_ASCII_CASE>(
                                        &heads, head_v,
                                    )
                                    .iter()
                                    .all(|&v| v == Verdict::Reject)
                                {
                                    return;
                                }
                            }
                            let verdicts = if use_verdicts {
                                (head_v.as_slice(), tail_v.as_slice())
                            } else {
                                (&[][..], &[][..])
                            };
                            let args = ((table, sym_view, lens), (cp_len, len_range), verdicts);
                            if table.width() == SymbolWidth::U8 {
                                self.scan_in_direct_symbol_width::<true, IGNORE_ASCII_CASE>(
                                    args.0, args.1, args.2, &set, out,
                                );
                            } else {
                                self.scan_in_direct_symbol_width::<false, IGNORE_ASCII_CASE>(
                                    args.0, args.1, args.2, &set, out,
                                );
                            }
                        },
                    );
                },
            );
        });
        Ok(())
    }

    #[inline(never)]
    fn scan_in_direct_symbol_width<const IS_U8: bool, const IGNORE_ASCII_CASE: bool>(
        self,
        (table, sym_view, lens): (&SymbolTable, SymbolPayloadView<'_>, IndexedPackedU32<'_>),
        (cp_len_u32, len_range): (u32, LenRange),
        (head_v, tail_v): (&[Verdict], &[Verdict]),
        set: &NeedleSet<'_, IGNORE_ASCII_CASE>,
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
            let cand = unpack_group_and_filter_len(lens, len_range, g, active, &mut rlen_buf);
            if cand == 0 {
                continue;
            }
            let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offsets);
            *out_word |= eval_lanes(cand, |lane| {
                let blen_u32 = rlen_buf[lane] - cp_len_u32;
                if !set.may_match_len(blen_u32 as usize) {
                    return false;
                }
                let (tok_start, tok_end) = (tok_offsets[lane], tok_offsets[lane + 1]);
                // Hot inner loop: debug-only guard since `blen_u32 > 0` implies >= 1 token.
                debug_assert!(
                    tok_start < tok_end,
                    "non-empty symbol body must have at least one token"
                );
                let first_tok = read_sym_tok::<IS_U8>(stream, tok_start);
                if (!head_v.is_empty() && head_v[first_tok] == Verdict::Reject)
                    || (!tail_v.is_empty()
                        && tail_v[read_sym_tok::<IS_U8>(stream, tok_end - 1)] == Verdict::Reject)
                {
                    return false;
                }
                eval_in_direct_symbol_row_width::<IS_U8, IGNORE_ASCII_CASE>(
                    (table, stream, first_tok, blen_u32, tok_start..tok_end),
                    set,
                    (&mut head_buf, &mut row_buf),
                )
            });
        }
    }

    fn filter_in_direct_row_lz<const IGNORE_ASCII_CASE: bool>(
        self,
        payload: SectionSpan,
        len_range: LenRange,
        body_needles: &[&[u8]],
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let cp_len_u32 = self.fp.cp_len();
        let set = NeedleSet::<IGNORE_ASCII_CASE>::new(body_needles);
        let mut head_buf = [0u8; 16];
        let mut row_buf = Vec::new();
        self.scan_direct_row_lz_groups(payload, len_range, out, |lz_view, span, rlen| {
            let blen_u32 = rlen - cp_len_u32;
            let blen = blen_u32 as usize;
            if !set.may_match_len(blen) {
                return false;
            }
            let prefix_len = blen.min(16);
            let _ = lz_view.decode_span_prefix(span.clone(), &mut head_buf[..prefix_len]);
            set.verify_head16(&head_buf[..prefix_len], blen_u32, |uniq| {
                row_buf.resize(blen + crate::codecs::row_lz::ROW_LZ_DECODE_PAD, 0);
                lz_view.decode_span_padded(span, &mut row_buf, blen);
                match uniq {
                    Some(bn) => bytes_eq(&row_buf[..blen], bn, IGNORE_ASCII_CASE),
                    None => set.contains_after_prefilter(&row_buf[..blen]),
                }
            })
        })
    }

    fn filter_in_direct_radix<const IGNORE_ASCII_CASE: bool>(
        self,
        lens: IndexedPackedU32<'_>,
        body_needles: &[&[u8]],
        out: &mut [u64],
    ) -> Result<bool, FrseError> {
        let cp_len = self.fp.cp_len();
        self.fp.with_radix_ctx(|ctx| {
            let Some(packed_set) =
                build_packed_radix_needle_set::<IGNORE_ASCII_CASE>(ctx.meta, cp_len, body_needles)
            else {
                return false;
            };
            if let Some(stride) = clean_radix_const_res_len(ctx, lens) {
                let const_len = cp_len + stride.res_len_u32();
                if packed_set.may_match_rlen(const_len) {
                    scan_in_direct_radix_const_len(
                        self,
                        ctx,
                        (const_len, stride.step()),
                        &packed_set,
                        out,
                    );
                }
                return true;
            }
            if let Some(lr) = (!packed_set.is_empty())
                .then(|| LenRange::between(packed_set.min_rlen(), packed_set.max_rlen()))
                .flatten()
            {
                self.scan_direct_radix_groups(
                    (ctx, lens),
                    (lr, false),
                    out,
                    |check, spans, rlens| {
                        eval_lanes(check, |lane| {
                            let (ps, pe) = spans[lane];
                            let rlen = cp_len + rlens[lane];
                            ps < pe
                                && packed_set.may_match_rlen(rlen)
                                && packed_set.contains_known_len(
                                    rlen,
                                    &ctx.radix_view.payload[ps as usize..pe as usize],
                                )
                        })
                    },
                );
            }
            if ctx.exceptions.is_some() {
                let raw_set = NeedleSet::<IGNORE_ASCII_CASE>::new(body_needles);
                self.patch_page_exceptions(ctx.exceptions, out, |raw| raw_set.contains(raw));
            }
            true
        })
    }

    #[inline]
    fn eval_in_delta16_quarter<const IGNORE_ASCII_CASE: bool>(
        (q_start, q_len, q_cand, cp_len_u32): (usize, usize, u16, u32),
        (table, stream): (&SymbolTable, &[u8]),
        (sorted_bodies, set): (&[&[u8]], &NeedleSet<'_, IGNORE_ASCII_CASE>),
        (gbuf, tok_offs, row_buf): (&GroupLens, &[usize; PACKED_GROUP_SIZE + 1], &mut Vec<u8>),
    ) -> u64 {
        let cp_len = cp_len_u32 as usize;
        let pad = usize::from(PHRASE_LEN_MAX);
        let last_off = (u16::BITS - 1 - q_cand.leading_zeros()) as usize;
        let (mut bits, start_off) = if gbuf.rlens[q_start] > cp_len_u32 {
            let blen0 = (gbuf.rlens[q_start] - cp_len_u32) as usize;
            if row_buf.len() < blen0 + pad {
                row_buf.resize(blen0 + pad, 0);
            }
            let _ = table.decode_random_access_tokens(
                stream,
                tok_offs[q_start]..tok_offs[q_start + 1],
                &mut row_buf[..blen0 + pad],
            );
            let (row0_max_lcp, row0_exact) =
                max_lcp_in_sorted::<IGNORE_ASCII_CASE>(&row_buf[..blen0], sorted_bodies);
            let lane0_bit = u64::from((q_cand & 1) != 0 && row0_exact) << q_start;
            if (quarter_min_plen_tail(&gbuf.plens, q_start, q_len) as usize) > row0_max_lcp {
                return lane0_bit;
            }
            (lane0_bit, 1usize)
        } else {
            (0u64, 0usize)
        };
        for off in start_off..=last_off {
            let lane = q_start + off;
            let rlen = gbuf.rlens[lane] as usize;
            if rlen <= cp_len {
                continue;
            }
            let blen = rlen - cp_len;
            if row_buf.len() < blen + pad {
                row_buf.resize(blen + pad, 0);
            }
            let dst_start = gbuf.plens[lane] as usize;
            let _ = table.decode_random_access_tokens(
                stream,
                tok_offs[lane]..tok_offs[lane + 1],
                &mut row_buf[dst_start..blen + pad],
            );
            if ((q_cand >> off) & 1) != 0 && set.contains(&row_buf[..blen]) {
                bits |= 1u64 << lane;
            }
        }
        bits
    }

    fn filter_in_delta16_symbol<const IGNORE_ASCII_CASE: bool>(
        self,
        sym: (SectionSpan, SectionSpan),
        (plens, len_range): (IndexedPackedU32<'_>, LenRange),
        body_needles: &[&[u8]],
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let mut sorted_bodies: Vec<&[u8]> = body_needles.to_vec();
        sorted_bodies.sort_unstable_by(|a, b| cmp_bytes_case::<IGNORE_ASCII_CASE>(a, b));
        sorted_bodies.dedup_by(|a, b| bytes_eq(a, b, IGNORE_ASCII_CASE));
        let set = NeedleSet::<IGNORE_ASCII_CASE>::new(&sorted_bodies);
        let mut row_buf = Vec::new();
        self.scan_delta16_symbol(
            sym,
            plens,
            Some(len_range),
            out,
            |(cand, glen, cp_len), gbuf, grp| {
                for_each_delta16_quarter(cand, glen, |q_start, q_len, q_cand| {
                    Self::eval_in_delta16_quarter::<IGNORE_ASCII_CASE>(
                        (q_start, q_len, q_cand, cp_len),
                        (grp.table, grp.stream),
                        (&sorted_bodies, &set),
                        (gbuf, &grp.tok_offs, &mut row_buf),
                    )
                })
            },
        )
    }
}

fn scan_in_direct_radix_const_len(
    scan: FramedScan<'_>,
    ctx: crate::page::repr::RadixGroupCtx<'_>,
    (const_len, step): (u32, usize),
    packed_set: &PackedNeedleSet,
    out: &mut [u64],
) {
    let read8 = super::needle_set::read_word8::<false>;
    match (packed_set.prefilter(), step) {
        (Fast8Prefilter::Small(anchors), 16) => {
            let a = *anchors;
            scan_fixed_stride_groups_with::<16>(scan, ctx, 16, out, |c| {
                Fast8Prefilter::may_match_small(a, read8(c))
                    && packed_set.contains_after_prefilter(const_len, c)
            });
        }
        (Fast8Prefilter::Small(anchors), _) if step >= 8 => {
            let a = *anchors;
            scan_fixed_stride_groups_with::<0>(scan, ctx, step, out, |c| {
                Fast8Prefilter::may_match_small(a, read8(c))
                    && packed_set.contains_after_prefilter(const_len, c)
            });
        }
        (Fast8Prefilter::Bloom { words, mask }, 16) => {
            let m = *mask;
            scan_fixed_stride_groups_with::<16>(scan, ctx, 16, out, |c| {
                Fast8Prefilter::may_match_bloom(words, m, read8(c))
                    && packed_set.contains_after_prefilter(const_len, c)
            });
        }
        (Fast8Prefilter::Bloom { words, mask }, _) if step >= 8 => {
            let m = *mask;
            scan_fixed_stride_groups_with::<0>(scan, ctx, step, out, |c| {
                Fast8Prefilter::may_match_bloom(words, m, read8(c))
                    && packed_set.contains_after_prefilter(const_len, c)
            });
        }
        _ => {
            scan_fixed_stride_groups_with::<0>(scan, ctx, step, out, |c| {
                packed_set.contains_known_len(const_len, c)
            });
        }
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
        if has_empty {
            needles.iter().copied().filter(|n| !n.is_empty()).collect()
        } else {
            Vec::new()
        }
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
    set: &NeedleSet<'_, IGNORE_ASCII_CASE>,
    (head_buf, row_buf): (&mut [u8; 32], &mut Vec<u8>),
) -> bool {
    let blen = blen_u32 as usize;
    let prefix_len = blen.min(16);
    table.decode_head16_from_first::<IS_U8>(
        stream,
        first_tok,
        toks.start + 1..toks.end,
        prefix_len,
        head_buf,
    );
    set.verify_head16(&head_buf[..prefix_len], blen_u32, |uniq| {
        if let Some(bn) = uniq
            && blen <= 64
        {
            return table.early_exit_eq::<IGNORE_ASCII_CASE>(stream, toks, bn);
        }
        // After a 16-byte head + exact-length match on a long row (`> 64 B`), most candidates are
        // full matches where quad-unrolled decode + SIMD `memcmp` beats token-by-token compare.
        let pad = usize::from(PHRASE_LEN_MAX);
        if row_buf.len() < blen + pad {
            row_buf.resize(blen + pad, 0);
        }
        let decoded = table.decode_random_access_tokens(stream, toks, &mut row_buf[..blen + pad]);
        if decoded != blen {
            return false;
        }
        match uniq {
            Some(bn) => bytes_eq(&row_buf[..blen], bn, IGNORE_ASCII_CASE),
            None => set.contains_after_prefilter(&row_buf[..blen]),
        }
    })
}

fn in_needles_len_range(cp_len: u32, body_needles: &[&[u8]]) -> Option<LenRange> {
    let (mut min_r, mut max_r) = (u32::MAX, 0u32);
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
        let Some(rlen) = u32::try_from(bn.len())
            .ok()
            .and_then(|l| cp_len.checked_add(l))
        else {
            continue;
        };
        if bn.is_empty() {
            continue;
        }
        let packed = match try_pack_radix_eq_needle::<IGNORE_ASCII_CASE>(meta, bn, &mut tmp) {
            TryPackCi::Packed => true,
            TryPackCi::Impossible => false,
            TryPackCi::AmbiguousCase => return None,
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

#[cfg(test)]
mod tests {
    use super::super::tests::expected_bitmap;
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
