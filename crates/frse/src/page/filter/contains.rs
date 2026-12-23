use std::num::NonZeroU64;
use std::ops::Range;

use fearless_simd::{Simd, dispatch};

use super::radix::can_use_direct_radix_contains;
use super::scan::{
    FramedScan, LenRange, PageScan, bytes_contains, has_cached_nfa_for_table, with_cached_nfa_if,
    with_query_scratch,
};
use crate::codecs::symbol::{
    NFA_PATTERN_LEN_MAX, NfaFilter, PHRASE_LEN_MAX, SYMBOLS_MAX, SymbolTable, SymbolWidth,
};
use crate::errors::FrseError;
use crate::page::layout::{DELTA16_GROUP_SIZE, ResidualLayout, SectionSpan};
use crate::page::repr::{GroupLens, PageKind, RawPayloadView, SymbolPayloadView};
use crate::util::bytes::{PreparedSubstring, SimdSubstringScanner};
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::slop::simd_level;
use crate::util::wire::PACKED_GROUP_SIZE;
use crate::util::{FastDivU32, narrow};

// ================================================================================================
// Substring `contains` (Direct+Symbol NFA, Direct+Radix SIMD, Delta16 quarter-skip)
// ================================================================================================

impl PageScan<'_> {
    pub(super) fn contains(self, needle: &[u8], out: &mut Vec<u64>) -> Result<(), FrseError> {
        if !self.prepare_output(out) {
            return Ok(());
        }
        if needle.is_empty() {
            return self.all_active_valid(out);
        }
        // ASCII case folding only maps `A-Z <-> a-z` (`<= 0x7F`), so a non-ASCII byte can never match
        // any byte of an all-ASCII page under either exact or ASCII case-insensitive comparison.
        if self.page.is_ascii() && !needle.is_ascii() {
            return Ok(());
        }
        match self.page.kind() {
            PageKind::WholeDict(wd) => {
                self.filter_whole_dict_delegated(wd, out, |s, hits| s.contains(needle, hits))
            }
            PageKind::Constant(c) => self.fill_if(
                bytes_contains(c.value(), needle, self.ignore_ascii_case),
                out,
            ),
            PageKind::Framed(fp) => {
                self.framed(fp)
                    .filter_contains(needle, self.ignore_ascii_case, out)
            }
        }
    }
}

impl FramedScan<'_> {
    fn filter_contains_rows_simd<const CI: bool>(
        self,
        len_range: LenRange,
        needle: &[u8],
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let finder = PreparedSubstring::<CI>::new(needle);
        dispatch!(simd_level(), simd => {
            let scanner = finder.scanner(simd);
            self.filter_rows_simd(simd, out, len_range, |row| scanner.contains(row))
        })
    }

    #[inline(always)]
    fn scan_contains_direct_raw_const_single<S: fearless_simd::Simd, const CI: bool>(
        self,
        data: &[u8],
        (byte_start, byte_end, step): (usize, usize, usize),
        scanner: &SimdSubstringScanner<'_, S, CI>,
        out: &mut [u64],
    ) {
        if step == 0 {
            return;
        }
        let g_range = self.scope.group_range();
        let (g_start, g_end) = (g_range.start, g_range.end);
        let step_div = FastDivU32::new(narrow(step));
        let mut cur_row = step_div.div_usize(byte_start);
        let mut cur_row_end = (cur_row + 1) * step;
        let linear_cap = step.saturating_mul(8);
        scanner.scan_single_blocks64(&data[byte_start..byte_end], |rel_base, mut mask| {
            let chunk_start = byte_start + rel_base;
            let chunk_end = chunk_start + 64;
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                let abs_off = chunk_start + bit;
                if abs_off >= cur_row_end {
                    if step >= 16 && abs_off - cur_row_end < linear_cap {
                        while cur_row_end <= abs_off {
                            cur_row += 1;
                            cur_row_end += step;
                        }
                    } else {
                        cur_row = step_div.div_usize(abs_off);
                        cur_row_end = (cur_row + 1) * step;
                    }
                }
                let g = cur_row / PACKED_GROUP_SIZE;
                let lane = cur_row % PACKED_GROUP_SIZE;
                if g >= g_start && g < g_end && ((self.active_word(g) >> lane) & 1) != 0 {
                    out[g - g_start] |= 1u64 << lane;
                }
                if cur_row_end < chunk_end {
                    // Skip remaining match bits within the already-matched row.
                    let next_bit = cur_row_end - chunk_start;
                    // Hot scan loop: debug-only check since `cur_row_end < chunk_start + 64`.
                    debug_assert!(
                        next_bit < 64,
                        "cur_row_end < chunk_end guarantees next_bit < 64"
                    );
                    mask &= !((1u64 << next_bit) - 1);
                } else {
                    break;
                }
            }
        });
    }

    #[inline(always)]
    fn scan_contains_direct_raw_const(
        self,
        data: &[u8],
        (byte_start, byte_end, nlen, step): (usize, usize, usize, usize),
        mut find_next: impl FnMut(&[u8]) -> Option<usize>,
        out: &mut [u64],
    ) {
        if step < nlen {
            return;
        }
        let g_range = self.scope.group_range();
        let (g_start, g_end) = (g_range.start, g_range.end);
        let step_div = FastDivU32::new(narrow(step));
        let mut pos = byte_start;
        while pos + nlen <= byte_end {
            let Some(rel) = find_next(&data[pos..byte_end]) else {
                break;
            };
            let abs_off = pos + rel;
            let row_idx = step_div.div_usize(abs_off);
            let row_end = (row_idx + 1) * step;
            if abs_off + nlen <= row_end {
                let g = row_idx / PACKED_GROUP_SIZE;
                let lane = row_idx % PACKED_GROUP_SIZE;
                if g >= g_start && g < g_end && ((self.active_word(g) >> lane) & 1) != 0 {
                    out[g - g_start] |= 1u64 << lane;
                }
            }
            pos = row_end;
        }
    }

    #[inline(always)]
    fn scan_contains_direct_raw_var(
        self,
        lens: IndexedPackedU32<'_>,
        raw_view: RawPayloadView<'_>,
        (byte_start, byte_end, nlen): (usize, usize, usize),
        mut find_next: impl FnMut(&[u8]) -> Option<usize>,
        out: &mut [u64],
    ) {
        let g_range = self.scope.group_range();
        let (g_start, g_end) = (g_range.start, g_range.end);
        let data = raw_view.data;
        let mut gbuf = GroupLens::new();
        let mut offs = [0usize; PACKED_GROUP_SIZE + 1];
        let mut cached_g: Option<usize> = None;
        let (mut glen, mut cur_active, mut cur_lane) = (0usize, 0u64, 0usize);
        let mut pos = byte_start;
        while pos + nlen <= byte_end {
            let Some(rel) = find_next(&data[pos..byte_end]) else {
                break;
            };
            let abs_off = pos + rel;
            let g = match cached_g {
                Some(g) if abs_off < offs[glen] => g,
                prev => {
                    let (mut lo, mut hi) = (prev.unwrap_or(g_start), g_end);
                    while lo + 1 < hi {
                        let mid = lo + (hi - lo) / 2;
                        if (lens.group_cum(mid) as usize) <= abs_off {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    cached_g = Some(lo);
                    glen = raw_view.unpack_group_offsets(lo, lens, None, &mut gbuf, &mut offs);
                    cur_active = self.active_word(lo);
                    cur_lane = 0;
                    lo
                }
            };
            while cur_lane < glen && offs[cur_lane + 1] <= abs_off {
                cur_lane += 1;
            }
            if cur_lane >= glen {
                break;
            }
            let row_end = offs[cur_lane + 1];
            if abs_off + nlen <= row_end && ((cur_active >> cur_lane) & 1) != 0 {
                out[g - g_start] |= 1u64 << cur_lane;
            }
            pos = row_end;
            cur_lane += 1;
        }
    }

    /// Whole-buffer SIMD substring scan for plain `Direct + Raw` (`const_prefix == empty`).
    ///
    /// Scans `raw_view.data[byte_start..byte_end]` once as a flat contiguous slice instead of paying
    /// per-row SIMD setup across thousands of short rows, mapping only rare byte-offset hits back to
    /// `(group, lane)` and rejecting matches that straddle a row boundary.
    fn filter_contains_direct_raw<const CI: bool>(
        self,
        payload: SectionSpan,
        needle: &[u8],
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let g_range = self.scope.group_range();
        let (g_start, g_end) = (g_range.start, g_range.end);
        if g_start >= g_end {
            return Ok(());
        }
        let lens = self.fp.row_lens()?;
        let raw_view = self.fp.raw_view(payload)?;
        let total_groups = (self.fp.num_rows() as usize).div_ceil(PACKED_GROUP_SIZE);
        let byte_start = raw_view.group_offset(g_start, lens, None);
        let byte_end = if g_end >= total_groups {
            raw_view.data.len()
        } else {
            raw_view.group_offset(g_end, lens, None)
        };
        let nlen = needle.len();
        if byte_end.saturating_sub(byte_start) < nlen {
            return Ok(());
        }
        let finder = PreparedSubstring::<CI>::new(needle);
        dispatch!(simd_level(), simd => {
            let scanner = finder.scanner(simd);
            if let Some(const_len) = lens.constant_value() {
                if nlen == 1 {
                    self.scan_contains_direct_raw_const_single(
                        raw_view.data,
                        (byte_start, byte_end, const_len as usize),
                        &scanner,
                        out,
                    );
                } else {
                    self.scan_contains_direct_raw_const(
                        raw_view.data,
                        (byte_start, byte_end, nlen, const_len as usize),
                        |s| scanner.find(s),
                        out,
                    );
                }
            } else {
                self.scan_contains_direct_raw_var(
                    lens,
                    raw_view,
                    (byte_start, byte_end, nlen),
                    |s| scanner.find(s),
                    out,
                );
            }
        });
        Ok(())
    }

    fn filter_contains_direct(
        self,
        cp: &[u8],
        needle: &[u8],
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<bool, FrseError> {
        match self.fp.layout.residuals {
            ResidualLayout::Symbol { .. } => {
                self.filter_contains_direct_symbol_nfa(needle, ignore_ascii_case, out)
            }
            ResidualLayout::Radix { .. }
                if can_use_direct_radix_contains(cp, needle, ignore_ascii_case) =>
            {
                if ignore_ascii_case {
                    self.filter_contains_direct_radix::<true>(needle, out)?;
                } else {
                    self.filter_contains_direct_radix::<false>(needle, out)?;
                }
                Ok(true)
            }
            ResidualLayout::Raw { payload }
                if cp.is_empty() && self.scope.selection_mask.is_none() =>
            {
                if ignore_ascii_case {
                    self.filter_contains_direct_raw::<true>(payload, needle, out)?;
                } else {
                    self.filter_contains_direct_raw::<false>(payload, needle, out)?;
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    pub(super) fn filter_contains(
        self,
        needle: &[u8],
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let Some(len_range) = LenRange::at_least(needle.len()) else {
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
        if !cp.is_empty() && bytes_contains(cp, needle, ignore_ascii_case) {
            return self.filter_nonempty_active(out);
        }
        if let Some(plens) = self.fp.delta16_prefix_lens()? {
            if let ResidualLayout::Symbol {
                symbol_table,
                payload,
            } = self.fp.layout.residuals
                && self.filter_contains_delta16_symbol_nfa(
                    (symbol_table, payload),
                    plens,
                    needle,
                    ignore_ascii_case,
                    out,
                )?
            {
                return Ok(());
            }
        } else if self.filter_contains_direct(cp, needle, ignore_ascii_case, out)? {
            return Ok(());
        }
        if ignore_ascii_case {
            self.filter_contains_rows_simd::<true>(len_range, needle, out)
        } else {
            self.filter_contains_rows_simd::<false>(len_range, needle, out)
        }
    }

    fn run_delta16_nfa_verified<S: Simd, const CI: bool>(
        self,
        simd: S,
        cfg: (&SymbolTable, &NfaFilter, u32, u32, u32),
        views: (
            IndexedPackedU32<'_>,
            IndexedPackedU32<'_>,
            SymbolPayloadView<'_>,
        ),
        (cp, needle): (&[u8], &[u8]),
        out: &mut [u64],
    ) {
        let finder = PreparedSubstring::<CI>::new(needle);
        let table = cfg.0;
        let stream = views.2.stream;
        let scanner = finder.scanner(simd);
        let mut row_buf = Vec::new();
        self.run_delta16_nfa_group_loop(simd, cfg, views, out, |glen, gbuf, tok_offsets, cand| {
            scan_delta16_nfa_word(
                &mut row_buf,
                (cand, glen, cp),
                gbuf,
                |lane, dst| {
                    let _ = table.decode_random_access_tokens(
                        stream,
                        tok_offsets[lane]..tok_offsets[lane + 1],
                        dst,
                    );
                },
                |row| scanner.contains(row),
            )
        });
    }

    /// Select the `<= 16 B` NFA window for `needle`, returning `Ok(Some((win_off, window)))` to
    /// run NFA, `Ok(None)` when the dictionary provably lacks a byte of `needle` (0 matches), or
    /// `Err(())` when a cold `> 16 B` query should fall back to decoded scanning without paying
    /// for `select_rarest_nfa_window`.
    #[inline]
    fn select_nfa_window<'n>(
        self,
        table_id: Option<NonZeroU64>,
        table: &SymbolTable,
        cp: &[u8],
        needle: &'n [u8],
        ignore_ascii_case: bool,
    ) -> Result<Option<(usize, &'n [u8])>, ()> {
        if needle.len() <= NFA_PATTERN_LEN_MAX {
            return Ok(Some((0, needle)));
        }
        if !has_cached_nfa_for_table(table_id, ignore_ascii_case)
            && !self.cold_nfa_worthwhile(table, NFA_PATTERN_LEN_MAX)
        {
            return Err(());
        }
        Ok(table.select_rarest_nfa_window(cp, needle, ignore_ascii_case))
    }

    fn with_prepared_symbol_nfa(
        self,
        (symbol_table, payload): (SectionSpan, SectionSpan),
        (needle, ignore_ascii_case): (&[u8], bool),
        allow_cp_window_hit: bool,
        run: impl FnOnce(
            (&SymbolTable, &NfaFilter, usize, bool),
            (IndexedPackedU32<'_>, SymbolPayloadView<'_>),
            u32,
        ),
    ) -> Result<bool, FrseError> {
        let Ok(min_row_len) = u32::try_from(needle.len()) else {
            return Ok(true);
        };
        let cp = self.fp.const_prefix();
        let is_exact = needle.len() <= NFA_PATTERN_LEN_MAX;
        let lens = self.fp.row_lens()?;
        let sym_view = self.fp.symbol_view(payload)?;

        let handled = self
            .fp
            .with_symbol_table_id(symbol_table, |table_id, table| {
                if self.active_rows_capped(1) == 0 {
                    return true;
                }
                if table.has_present_bytes()
                    && !symbol_table_covers_needle(table, cp, needle, ignore_ascii_case)
                {
                    return true;
                }
                let (win_off, nfa_window) =
                    match self.select_nfa_window(table_id, table, cp, needle, ignore_ascii_case) {
                        Ok(Some(sel)) => sel,
                        Ok(None) => return true,
                        Err(()) => return false,
                    };
                let cp_contains_window = !is_exact
                    && !cp.is_empty()
                    && bytes_contains(cp, nfa_window, ignore_ascii_case);
                if cp_contains_window && !allow_cp_window_hit {
                    return false;
                }
                with_cached_nfa_if(
                    table_id,
                    table,
                    nfa_window,
                    ignore_ascii_case,
                    || self.cold_nfa_worthwhile(table, nfa_window.len()),
                    |nfa| {
                        run(
                            (table, nfa, win_off, cp_contains_window),
                            (lens, sym_view),
                            min_row_len,
                        );
                    },
                )
                .is_some()
            });
        Ok(handled)
    }

    fn filter_contains_delta16_symbol_nfa(
        self,
        sym_spans: (SectionSpan, SectionSpan),
        plens: IndexedPackedU32<'_>,
        needle: &[u8],
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<bool, FrseError> {
        let cp = self.fp.const_prefix();
        let is_exact = needle.len() <= NFA_PATTERN_LEN_MAX;
        self.with_prepared_symbol_nfa(
            sym_spans,
            (needle, ignore_ascii_case),
            false,
            |(table, nfa, _, _), (lens, sym_view), min_row_len| {
                let init_state = nfa.eval_tail_state(cp);
                if init_state == 0 && nfa.no_start_symbols() {
                    return;
                }
                let cfg = (table, nfa, init_state, min_row_len, self.fp.cp_len());
                let views = (lens, plens, sym_view);
                dispatch!(simd_level(), simd => {
                    if is_exact {
                        self.run_delta16_nfa_group_loop(simd, cfg, views, out, |_, _, _, c| c);
                    } else if ignore_ascii_case {
                        self.run_delta16_nfa_verified::<_, true>(
                            simd,
                            cfg,
                            views,
                            (cp, needle),
                            out,
                        );
                    } else {
                        self.run_delta16_nfa_verified::<_, false>(
                            simd,
                            cfg,
                            views,
                            (cp, needle),
                            out,
                        );
                    }
                });
            },
        )
    }

    fn run_delta16_nfa_group_loop<S: Simd>(
        self,
        simd: S,
        cfg: (&SymbolTable, &NfaFilter, u32, u32, u32),
        views: (
            IndexedPackedU32<'_>,
            IndexedPackedU32<'_>,
            SymbolPayloadView<'_>,
        ),
        out: &mut [u64],
        verify_group: impl FnMut(usize, &GroupLens, &[usize; PACKED_GROUP_SIZE + 1], u64) -> u64,
    ) {
        let (table, nfa) = (cfg.0, cfg.1);
        match table.width() {
            SymbolWidth::U8 => {
                let u8_simd = nfa.u8_simd(simd);
                self.run_delta16_nfa_group_loop_width::<_, true, 256>(
                    (simd, cfg),
                    views,
                    out,
                    |stream, toks, state| {
                        if toks.len() >= 16 {
                            nfa.scan_u8_find_simd(simd, &u8_simd, &stream[toks], state)
                                .is_some()
                        } else {
                            nfa.scan_u8_find(&stream[toks], state).is_some()
                        }
                    },
                    verify_group,
                );
            }
            SymbolWidth::U12 => {
                let u12_simd = nfa.u12_simd(simd);
                self.run_delta16_nfa_group_loop_width::<_, false, SYMBOLS_MAX>(
                    (simd, cfg),
                    views,
                    out,
                    |stream, toks, state| {
                        if toks.len() >= 16 {
                            nfa.scan_u12_tier_find_simd::<_, SYMBOLS_MAX>(
                                simd, &u12_simd, stream, toks, state,
                            )
                            .is_some()
                        } else {
                            nfa.scan_u12_tier_short_find::<SYMBOLS_MAX>(stream, toks, state)
                                .is_some()
                        }
                    },
                    verify_group,
                );
            }
        }
    }

    #[inline(never)]
    fn run_delta16_nfa_group_loop_width<S: Simd, const IS_U8: bool, const N: usize>(
        self,
        (simd, cfg): (S, (&SymbolTable, &NfaFilter, u32, u32, u32)),
        (lens, plens, sym_view): (
            IndexedPackedU32<'_>,
            IndexedPackedU32<'_>,
            SymbolPayloadView<'_>,
        ),
        out: &mut [u64],
        mut scan_tail: impl FnMut(&[u8], Range<usize>, u32) -> bool,
        mut verify_group: impl FnMut(usize, &GroupLens, &[usize; PACKED_GROUP_SIZE + 1], u64) -> u64,
    ) {
        simd.vectorize(
            #[inline(always)]
            || {
                let mut gbuf = GroupLens::new();
                let mut tok_offsets = [0usize; PACKED_GROUP_SIZE + 1];
                with_query_scratch(
                    |s| &s.nfa_state,
                    |state_at| {
                        state_at.clear();
                        state_at.resize(256, 0);
                        let mut dirty_hi = 0usize;

                        for (g, out_word) in self.groups(out) {
                            let active = self.active_word(g);
                            if active == 0 {
                                continue;
                            }
                            let glen = gbuf.unpack(g, lens, Some(plens));
                            let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offsets);
                            let mut bits = 0u64;
                            for q in 0..4usize {
                                let q_start = q * DELTA16_GROUP_SIZE;
                                if q_start >= glen {
                                    break;
                                }
                                let q_active = active & (0xFFFFu64 << q_start);
                                if q_active == 0 {
                                    continue;
                                }
                                let q_stop = ((63 - q_active.leading_zeros() as usize) + 1)
                                    .min((q_start + DELTA16_GROUP_SIZE).min(glen));
                                bits |= scan_delta16_nfa_quarter::<IS_U8, N>(
                                    cfg,
                                    sym_view.stream,
                                    (&gbuf.rlens, &gbuf.plens, &tok_offsets),
                                    (q_start, q_stop, q_active),
                                    (state_at, &mut dirty_hi),
                                    &mut scan_tail,
                                );
                            }
                            if bits != 0 {
                                bits = verify_group(glen, &gbuf, &tok_offsets, bits);
                            }
                            *out_word = bits;
                        }
                    },
                );
            },
        );
    }

    /// Returns whether a cold `O(S)` [`NfaFilter`] build amortizes over decoding and SIMD-scanning
    /// the active rows of this page.
    ///
    /// Cold NFA construction walks `~symbol_count * 6` phrase bytes (~12 ops/symbol), while decode
    /// and SIMD scan scales with active payload bytes (~0.75 ops/raw-byte), giving a byte-based
    /// break-even of `active_bytes >= symbol_count * 16` (`>= 4` active rows). Short 1–2 byte
    /// needles have high anchor density (`U12NfaKind::Scalar` + frequent anchor verification),
    /// reducing per-byte NFA savings and requiring `symbol_count * 96` active bytes to amortize a
    /// cold build (cached NFAs bypass this check via [`with_cached_nfa_if`]).
    #[inline]
    fn cold_nfa_worthwhile(self, table: &SymbolTable, window_len: usize) -> bool {
        let num_rows = self.fp.num_rows() as usize;
        // `num_rows == 0` has zero active rows, so `checked_div` returning `None` safely falls
        // back to `1` and `active_rows_capped(nfa_min_rows) >= nfa_min_rows` returns `false`.
        let avg_row_len = (self.fp.layout.header.total_raw_bytes as usize)
            .checked_div(num_rows)
            .map_or(1, |avg| avg.max(1));
        let bytes_per_symbol = if window_len <= 2 { 96 } else { 16 };
        let min_active_bytes = usize::from(table.symbol_count()).saturating_mul(bytes_per_symbol);
        let nfa_min_rows = min_active_bytes.div_ceil(avg_row_len).max(4);
        self.active_rows_capped(nfa_min_rows) >= nfa_min_rows
    }

    fn filter_contains_direct_symbol_nfa(
        self,
        needle: &[u8],
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<bool, FrseError> {
        let ResidualLayout::Symbol {
            symbol_table,
            payload,
        } = self.fp.layout.residuals
        else {
            unreachable!("filter_contains_direct_symbol_nfa requires ResidualLayout::Symbol");
        };
        let cp = self.fp.const_prefix();
        let is_exact = needle.len() <= NFA_PATTERN_LEN_MAX;
        self.with_prepared_symbol_nfa(
            (symbol_table, payload),
            (needle, ignore_ascii_case),
            true,
            |(table, nfa, win_off, cp_contains_window), (lens, sym_view), min_row_len| {
                let init_state = if cp_contains_window || cp.is_empty() {
                    0
                } else {
                    nfa.eval_tail_state(cp)
                };
                if init_state == 0 && !cp_contains_window && nfa.no_start_symbols() {
                    return;
                }
                let base_cfg = NfaScanBase {
                    table,
                    nfa,
                    cp,
                    init_state,
                    cp_contains_window,
                    min_row_len,
                };
                dispatch!(simd_level(), simd => {
                    if is_exact {
                        self.run_direct_nfa_group_loop(simd, (&base_cfg, true), (lens, sym_view), out, |_, _, _, _| true);
                    } else if ignore_ascii_case {
                        let finder = PreparedSubstring::<true>::new(needle);
                        self.run_direct_nfa_group_loop_verified((simd, &base_cfg), (lens, sym_view), (win_off, needle.len()), finder.scanner(simd), out);
                    } else {
                        let finder = PreparedSubstring::<false>::new(needle);
                        self.run_direct_nfa_group_loop_verified((simd, &base_cfg), (lens, sym_view), (win_off, needle.len()), finder.scanner(simd), out);
                    }
                });
            },
        )
    }

    #[inline(never)]
    fn run_direct_nfa_group_loop_verified<S: fearless_simd::Simd, const CI: bool>(
        self,
        (simd, cfg): (S, &NfaScanBase<'_>),
        views: (IndexedPackedU32<'_>, SymbolPayloadView<'_>),
        (win_off, nlen): (usize, usize),
        scanner: SimdSubstringScanner<'_, S, CI>,
        out: &mut [u64],
    ) {
        const PAD: usize = PHRASE_LEN_MAX as usize;
        let cp = cfg.cp;
        let table = cfg.table;
        let mut row_buf = Vec::new();
        if !cp.is_empty() {
            row_buf.resize(cp.len() + PAD, 0);
            row_buf[..cp.len()].copy_from_slice(cp);
        }
        self.run_direct_nfa_group_loop(
            simd,
            (cfg, false),
            views,
            out,
            |stream, rlen, toks, hit_tok| {
                // Decode only the exact byte-bounded local token neighborhood around `hit_tok` first
                // (`win_off + 15` bytes before `hit_tok`, `nlen - win_off - 16` bytes after `hit_tok`).
                // On a miss, fall through to full-row decode so later occurrences cannot be missed.
                if let Some(hit_tok) = hit_tok {
                    let local = local_verify_token_window(
                        table,
                        stream,
                        toks.clone(),
                        hit_tok,
                        (win_off, nlen),
                    );
                    if local.end - local.start < toks.end - toks.start {
                        let max_decoded = if table.has_long_prefixes() {
                            rlen - cp.len()
                        } else {
                            (local.end - local.start)
                                .saturating_mul(PAD)
                                .min(rlen - cp.len())
                        };
                        let need = cp.len() + max_decoded + PAD;
                        if row_buf.len() < need {
                            row_buf.resize(need, 0);
                            if !cp.is_empty() {
                                row_buf[..cp.len()].copy_from_slice(cp);
                            }
                        }
                        let written = table.decode_random_access_tokens(
                            stream,
                            local.clone(),
                            &mut row_buf[cp.len()..need],
                        );
                        let start_off = if local.start == toks.start {
                            0
                        } else {
                            cp.len()
                        };
                        if scanner.contains(&row_buf[start_off..cp.len() + written]) {
                            return true;
                        }
                    }
                }
                if row_buf.len() < rlen + PAD {
                    row_buf.resize(rlen + PAD, 0);
                    if !cp.is_empty() {
                        row_buf[..cp.len()].copy_from_slice(cp);
                    }
                }
                if rlen > cp.len() {
                    let _ = table.decode_random_access_tokens(
                        stream,
                        toks,
                        &mut row_buf[cp.len()..rlen + PAD],
                    );
                }
                scanner.contains(&row_buf[..rlen])
            },
        );
    }

    fn run_direct_nfa_group_loop<S: Simd>(
        self,
        simd: S,
        (cfg, is_exact): (&NfaScanBase<'_>, bool),
        (lens, sym_view): (IndexedPackedU32<'_>, SymbolPayloadView<'_>),
        out: &mut [u64],
        verify_row: impl FnMut(&[u8], usize, Range<usize>, Option<usize>) -> bool,
    ) {
        match cfg.table.width() {
            SymbolWidth::U8 => {
                let u8_simd = cfg.nfa.u8_simd(simd);
                self.run_direct_nfa_group_loop_with::<_, true>(
                    (simd, cfg, is_exact),
                    (lens, sym_view),
                    out,
                    |stream, toks, state| {
                        cfg.nfa
                            .scan_u8_find_simd(simd, &u8_simd, &stream[toks.start..toks.end], state)
                            .map(|rel| toks.start + rel)
                    },
                    verify_row,
                );
            }
            SymbolWidth::U12 => {
                let u12_simd = cfg.nfa.u12_simd(simd);
                self.run_direct_nfa_group_loop_with::<_, false>(
                    (simd, cfg, is_exact),
                    (lens, sym_view),
                    out,
                    |stream, toks, state| {
                        cfg.nfa.scan_u12_tier_find_simd::<_, SYMBOLS_MAX>(
                            simd, &u12_simd, stream, toks, state,
                        )
                    },
                    verify_row,
                );
            }
        }
    }

    #[inline(never)]
    fn run_direct_nfa_group_loop_with<S: Simd, const IS_U8: bool>(
        self,
        (simd, cfg, is_exact): (S, &NfaScanBase<'_>, bool),
        (lens, sym_view): (IndexedPackedU32<'_>, SymbolPayloadView<'_>),
        out: &mut [u64],
        mut find_hit: impl FnMut(&[u8], Range<usize>, u32) -> Option<usize>,
        mut verify_row: impl FnMut(&[u8], usize, Range<usize>, Option<usize>) -> bool,
    ) {
        simd.vectorize(
            #[inline(always)]
            || {
                let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
                let mut tok_offsets = [0usize; PACKED_GROUP_SIZE + 1];
                let total_groups = sym_view.tok_index.group_count();
                for (g, out_word) in self.groups(out) {
                    let active = self.active_word(g);
                    if active == 0 {
                        continue;
                    }
                    if cfg.init_state == 0 && !cfg.cp_contains_window && active.count_ones() > 16 {
                        let first_hit = if g + 1 < total_groups {
                            let g_start = sym_view.tok_index.group_tok_base(g);
                            let g_end = sym_view.tok_index.group_tok_base(g + 1);
                            let Some(hit) = find_hit(sym_view.stream, g_start..g_end, 0) else {
                                continue;
                            };
                            Some((g_start, hit))
                        } else {
                            None
                        };
                        let glen = sym_view.unpack_group_tok_offsets(g, &mut tok_offsets);
                        let rlens_opt = (!is_exact).then(|| {
                            let _ = lens.unpack_group(g, &mut rlen_buf);
                            &rlen_buf
                        });
                        *out_word = scan_direct_nfa_group_resumable::<IS_U8>(
                            cfg,
                            sym_view.stream,
                            (rlens_opt, &tok_offsets),
                            (active, glen, first_hit),
                            &mut find_hit,
                            &mut verify_row,
                        );
                        continue;
                    }
                    *out_word = scan_direct_nfa_group_sparse(
                        (cfg, is_exact),
                        (lens, sym_view, g, active),
                        (&mut rlen_buf, &mut tok_offsets),
                        &mut find_hit,
                        &mut verify_row,
                    );
                }
            },
        );
    }
}

#[inline]
fn local_verify_token_window(
    table: &SymbolTable,
    stream: &[u8],
    toks: Range<usize>,
    hit_tok: usize,
    (win_off, nlen): (usize, usize),
) -> Range<usize> {
    // The 16-byte NFA window ends at `needle[win_off + 15]`, which lies inside `hit_tok`.
    // Walk backward until at least `win_off + 15` bytes precede `hit_tok`, and forward until at
    // least `nlen - (win_off + 16)` bytes follow `hit_tok`.
    let need_before = win_off + NFA_PATTERN_LEN_MAX - 1;
    let need_after = nlen.saturating_sub(win_off + NFA_PATTERN_LEN_MAX);
    let mut local_start = hit_tok.clamp(toks.start, toks.end);
    let mut before = 0usize;
    while local_start > toks.start && before < need_before {
        local_start -= 1;
        before += table.any_phrase_len(table.token_at(stream, local_start));
    }
    let mut local_end = (hit_tok + 1).clamp(toks.start, toks.end);
    let mut after = 0usize;
    while local_end < toks.end && after < need_after {
        after += table.any_phrase_len(table.token_at(stream, local_end));
        local_end += 1;
    }
    local_start..local_end
}

#[inline]
fn symbol_table_covers_needle(
    table: &SymbolTable,
    cp: &[u8],
    needle: &[u8],
    ignore_ascii_case: bool,
) -> bool {
    if needle.is_empty() {
        return true;
    }
    if cp.is_empty() {
        if ignore_ascii_case {
            table.might_contain_bytes_ignore_ascii_case(needle)
        } else {
            table.might_contain_bytes(needle)
        }
    } else {
        let mut mask = *table.present_bytes();
        mask.insert_slice(cp);
        mask.covers(needle, ignore_ascii_case)
    }
}

struct NfaScanBase<'a> {
    table: &'a SymbolTable,
    nfa: &'a NfaFilter,
    cp: &'a [u8],
    init_state: u32,
    cp_contains_window: bool,
    min_row_len: u32,
}

#[inline(always)]
fn compute_quarter_plen_meta(
    rlen_buf: &[u32; PACKED_GROUP_SIZE],
    plen_buf: &[u32; PACKED_GROUP_SIZE],
    q_start: usize,
    q_len: usize,
    cp_len: u32,
) -> ([u32; DELTA16_GROUP_SIZE], [u32; DELTA16_GROUP_SIZE]) {
    let mut next_plen = [0u32; DELTA16_GROUP_SIZE];
    let mut min_read = [0u32; DELTA16_GROUP_SIZE];
    let mut following_plen = 0u32;
    let mut running_min = u32::MAX;
    for local in (0..q_len).rev() {
        let lane = q_start + local;
        // Delta16 chains strictly across rows with `body_len > 0` (`rlen > cp_len`); NULL, empty,
        // and exact `const_prefix` rows have `plen == 0` and do not update `prev`.
        if rlen_buf[lane] > cp_len {
            next_plen[local] = following_plen;
            min_read[local] = if running_min == u32::MAX {
                0
            } else {
                running_min
            };
            let p = plen_buf[lane];
            following_plen = p;
            running_min = running_min.min(p);
        }
    }
    (next_plen, min_read)
}

#[inline(always)]
fn accept_remaining_quarter_lanes(
    rlen_buf: &[u32; PACKED_GROUP_SIZE],
    (q_start, q_len, local, q_active): (usize, usize, usize, u64),
    (cp_len, min_row_len): (u32, u32),
) -> u64 {
    let mut bits = 0u64;
    for rem_local in (local + 1)..q_len {
        let rem_lane = q_start + rem_local;
        let rem_rlen = rlen_buf[rem_lane];
        if ((q_active >> rem_lane) & 1) != 0 && rem_rlen > cp_len && rem_rlen >= min_row_len {
            bits |= 1u64 << rem_lane;
        }
    }
    bits
}

#[inline]
fn scan_delta16_nfa_quarter<const IS_U8: bool, const N: usize>(
    (table, nfa, init_state, min_row_len, cp_len): (&SymbolTable, &NfaFilter, u32, u32, u32),
    stream: &[u8],
    (rlen_buf, plen_buf, tok_offsets): (
        &[u32; PACKED_GROUP_SIZE],
        &[u32; PACKED_GROUP_SIZE],
        &[usize; PACKED_GROUP_SIZE + 1],
    ),
    (q_start, q_stop, q_active): (usize, usize, u64),
    (state_at, dirty_hi): (&mut Vec<u32>, &mut usize),
    scan_tail: &mut impl FnMut(&[u8], Range<usize>, u32) -> bool,
) -> u64 {
    // Hot quarter loop: debug-only guard paired with the caller's 16-row quarter slicing.
    debug_assert!(
        q_stop > q_start && q_stop - q_start <= DELTA16_GROUP_SIZE,
        "scan_delta16_nfa_quarter requires non-empty quarter <= DELTA16_GROUP_SIZE"
    );
    let q_len = q_stop - q_start;
    let (next_plen, min_read) =
        compute_quarter_plen_meta(rlen_buf, plen_buf, q_start, q_len, cp_len);
    if *dirty_hi > 0 {
        let clear_end = (*dirty_hi).min(state_at.len() - 1);
        state_at[1..=clear_end].fill(0);
        *dirty_hi = 0;
    }
    state_at[0] = init_state;
    let mut match_end = usize::MAX;
    let mut bits = 0u64;
    for (local, &nplen_u32) in next_plen.iter().enumerate().take(q_len) {
        let lane = q_start + local;
        let rlen = rlen_buf[lane];
        if rlen <= cp_len {
            continue;
        }
        let plen = plen_buf[lane] as usize;
        let nplen = nplen_u32 as usize;
        let min_read_pos = min_read[local] as usize;
        let is_active = ((q_active >> lane) & 1) != 0;
        let mut row_matched = match_end <= plen;
        if !row_matched {
            match_end = usize::MAX;
        }
        let toks = tok_offsets[lane]..tok_offsets[lane + 1];
        if nplen > plen {
            if state_at.len() <= nplen {
                state_at.resize(nplen + 1, 0);
            }
            let (next_tok, end_state, hit_prefix) = nfa.step_tokens_prefix_width::<IS_U8, N>(
                table,
                stream,
                toks.clone(),
                (plen, nplen, min_read_pos),
                (state_at[plen], state_at, dirty_hi, &mut match_end),
            );
            row_matched |= hit_prefix;
            if is_active
                && rlen >= min_row_len
                && (row_matched
                    || (next_tok < toks.end && scan_tail(stream, next_tok..toks.end, end_state)))
            {
                bits |= 1u64 << lane;
            }
            // `min_read[local]` is the minimum `plen` of all subsequent non-empty rows in the
            // quarter (0 when none exist), so every remaining non-empty row inherits `0..min_read_pos`,
            // which already contains a complete match ending at `match_end`.
            if match_end <= min_read_pos && min_read_pos > 0 {
                bits |= accept_remaining_quarter_lanes(
                    rlen_buf,
                    (q_start, q_len, local, q_active),
                    (cp_len, min_row_len),
                );
                break;
            }
        } else if is_active
            && rlen >= min_row_len
            && (row_matched || (!toks.is_empty() && scan_tail(stream, toks, state_at[plen])))
        {
            bits |= 1u64 << lane;
        }
    }
    bits
}

#[inline]
fn scan_direct_nfa_group_sparse(
    (cfg, is_exact): (&NfaScanBase<'_>, bool),
    (lens, sym_view, g, mut active): (IndexedPackedU32<'_>, SymbolPayloadView<'_>, usize, u64),
    (rlen_buf, tok_offsets): (
        &mut [u32; PACKED_GROUP_SIZE],
        &mut [usize; PACKED_GROUP_SIZE + 1],
    ),
    find_hit: &mut impl FnMut(&[u8], Range<usize>, u32) -> Option<usize>,
    verify_row: &mut impl FnMut(&[u8], usize, Range<usize>, Option<usize>) -> bool,
) -> u64 {
    if !is_exact {
        let _ = lens.unpack_group(g, rlen_buf);
    }
    let _ = sym_view.unpack_group_tok_offsets(g, tok_offsets);
    let mut bits = 0u64;
    while active != 0 {
        let lane = active.trailing_zeros() as usize;
        active &= active - 1;
        if !is_exact && rlen_buf[lane] < cfg.min_row_len {
            continue;
        }
        let toks = tok_offsets[lane]..tok_offsets[lane + 1];
        let hit_tok = if cfg.cp_contains_window {
            None
        } else {
            if toks.is_empty() {
                continue;
            }
            let Some(h) = find_hit(sym_view.stream, toks.clone(), cfg.init_state) else {
                continue;
            };
            Some(h)
        };
        if is_exact || verify_row(sym_view.stream, rlen_buf[lane] as usize, toks, hit_tok) {
            bits |= 1u64 << lane;
        }
    }
    bits
}

fn scan_direct_nfa_remaining_lanes(
    cfg: &NfaScanBase<'_>,
    stream: &[u8],
    (rlen_buf, tok_offsets): (
        Option<&[u32; PACKED_GROUP_SIZE]>,
        &[usize; PACKED_GROUP_SIZE + 1],
    ),
    mut next_mask: u64,
    find_hit: &mut impl FnMut(&[u8], Range<usize>, u32) -> Option<usize>,
    verify_row: &mut impl FnMut(&[u8], usize, Range<usize>, Option<usize>) -> bool,
) -> u64 {
    let mut bits = 0u64;
    while next_mask != 0 {
        let l = next_mask.trailing_zeros() as usize;
        next_mask &= next_mask - 1;
        if rlen_buf.is_some_and(|rb| rb[l] < cfg.min_row_len) {
            continue;
        }
        let toks = tok_offsets[l]..tok_offsets[l + 1];
        if !toks.is_empty()
            && let Some(hit_tok) = find_hit(stream, toks.clone(), 0)
            && rlen_buf.is_none_or(|rb| verify_row(stream, rb[l] as usize, toks, Some(hit_tok)))
        {
            bits |= 1u64 << l;
        }
    }
    bits
}

fn scan_direct_nfa_group_resumable<const IS_U8: bool>(
    cfg: &NfaScanBase<'_>,
    stream: &[u8],
    (rlen_buf, tok_offsets): (
        Option<&[u32; PACKED_GROUP_SIZE]>,
        &[usize; PACKED_GROUP_SIZE + 1],
    ),
    (active, glen, mut pre_hit): (u64, usize, Option<(usize, usize)>),
    find_hit: &mut impl FnMut(&[u8], Range<usize>, u32) -> Option<usize>,
    verify_row: &mut impl FnMut(&[u8], usize, Range<usize>, Option<usize>) -> bool,
) -> u64 {
    let group_end = tok_offsets[glen];
    let mut bits = 0u64;
    let mut hits_in_group = 0u32;
    let mut start_lane = active.trailing_zeros() as usize;
    while start_lane < glen {
        let (scan_start, hit_tok) = if let Some((pre_start, hit)) = pre_hit.take() {
            (pre_start, hit)
        } else {
            let scan_start = tok_offsets[start_lane];
            if scan_start >= group_end {
                break;
            }
            let Some(hit) = find_hit(stream, scan_start..group_end, 0) else {
                break;
            };
            (scan_start, hit)
        };
        let search_lo = if scan_start < tok_offsets[start_lane] {
            0
        } else {
            start_lane
        };
        let lane =
            search_lo + tok_offsets[search_lo + 1..=glen].partition_point(|&off| off <= hit_tok);
        // Hot NFA hit loop: debug-only check that `hit_tok < tok_offsets[glen]` yields `lane < glen`.
        debug_assert!(
            lane < glen,
            "partition_point over hit_tok must resolve to a valid lane < glen"
        );
        let len_ok = rlen_buf.is_none_or(|rb| rb[lane] >= cfg.min_row_len);
        if ((active >> lane) & 1) != 0 && len_ok {
            let toks = tok_offsets[lane]..tok_offsets[lane + 1];
            // `find_hit` returns the exact token where the match completed. Because every phrase
            // is >= 1 byte, a match of length `m` completing at `hit_tok` uses at most `m` tokens
            // (`hit_tok - (m - 1) ..= hit_tok`). Thus the match is guaranteed intra-row (zero
            // cross-row state) whenever `scan_start == toks.start`, `hit_tok >= toks.start + m - 1`,
            // or the hitting token itself is `START_HIT`.
            let hit_code = super::scan::read_sym_tok::<IS_U8>(stream, hit_tok);
            let max_prev_toks = cfg.nfa.pattern_len().saturating_sub(1);
            let verified_hit = if scan_start == toks.start
                || hit_tok >= toks.start + max_prev_toks
                || cfg.nfa.is_start_hit(hit_code)
            {
                Some(hit_tok)
            } else {
                find_hit(stream, toks.clone(), 0)
            };
            if let Some(row_hit_tok) = verified_hit
                && rlen_buf
                    .is_none_or(|rb| verify_row(stream, rb[lane] as usize, toks, Some(row_hit_tok)))
            {
                bits |= 1u64 << lane;
                hits_in_group += 1;
            }
        }
        if lane + 1 >= glen {
            break;
        }
        let next_mask = active & (u64::MAX << (lane + 1));
        if next_mask == 0 {
            break;
        }
        // Dense-group bailout: after 16 hits in one 64-row group (25% selectivity), per-row
        // `find_hit` avoids repeated `partition_point` lookups across dense groups.
        if hits_in_group >= 16 {
            bits |= scan_direct_nfa_remaining_lanes(
                cfg,
                stream,
                (rlen_buf, tok_offsets),
                next_mask,
                find_hit,
                verify_row,
            );
            break;
        }
        start_lane = next_mask.trailing_zeros() as usize;
    }
    bits
}

/// Chain `Delta16` quarters in-place inside `row_buf` for NFA-verified candidates, skipping
/// inactive quarters and stopping at the last candidate lane of each active quarter.
#[inline]
fn scan_delta16_nfa_word(
    row_buf: &mut Vec<u8>,
    (active, glen, cp): (u64, usize, &[u8]),
    gbuf: &GroupLens,
    mut decode_suffix: impl FnMut(usize, &mut [u8]),
    mut pred: impl FnMut(&[u8]) -> bool,
) -> u64 {
    const PAD: usize = PHRASE_LEN_MAX as usize;
    let cp_len = cp.len();
    let mut bits = 0u64;
    let mut q_start = 0usize;
    while q_start < glen {
        let q_len = (glen - q_start).min(DELTA16_GROUP_SIZE);
        let q_cand = u16::try_from((active >> q_start) & ((1u64 << q_len) - 1))
            .expect("q_len <= DELTA16_GROUP_SIZE (16) fits in u16");
        if q_cand == 0 {
            q_start += DELTA16_GROUP_SIZE;
            continue;
        }
        let last_off = (u16::BITS - 1 - q_cand.leading_zeros()) as usize;
        if row_buf.len() < cp_len + PAD {
            row_buf.resize(cp_len + PAD, 0);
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
            let keep = cp_len + gbuf.plens[lane] as usize;
            if row_buf.len() < rlen + PAD {
                row_buf.resize(rlen + PAD, 0);
            }
            if rlen > keep {
                decode_suffix(lane, &mut row_buf[keep..rlen + PAD]);
            }
            if is_cand && pred(&row_buf[..rlen]) {
                bits |= 1u64 << lane;
            }
        }
        q_start += DELTA16_GROUP_SIZE;
    }
    bits
}
