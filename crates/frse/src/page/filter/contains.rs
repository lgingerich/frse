use std::num::NonZeroU64;
use std::ops::Range;

use fearless_simd::{Simd, dispatch};

use super::radix::can_use_direct_radix_contains;
use super::scan::{
    FramedScan, LenRange, PageScan, bytes_contains, eval_lanes, has_cached_nfa_for_table,
    with_cached_nfa_if, with_query_scratch,
};
use crate::codecs::symbol::{
    NFA_PATTERN_LEN_MAX, NfaFilter, PHRASE_LEN_MAX, SymbolTable, SymbolWidth,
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
        if !self.prepare_byte_query(needle, out)? {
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
            PageKind::Framed(fp) if self.ignore_ascii_case => {
                self.framed(fp).filter_contains::<true>(needle, out)
            }
            PageKind::Framed(fp) => self.framed(fp).filter_contains::<false>(needle, out),
        }
    }
}

enum NfaOutcome {
    Done,
    Fallback,
    VerifyCandidates,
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
    fn scan_contains_direct_raw_const_single<S: Simd, const CI: bool>(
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
        let linear_cap = step.saturating_mul(8);
        let mut cur_row = step_div.div_usize(byte_start);
        let mut cur_row_end = (cur_row + 1) * step;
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
                    mask &= !((1u64 << (cur_row_end - chunk_start)) - 1);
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
                    let start = prev.unwrap_or(g_start);
                    let lo = crate::util::partition_point_usize(start + 1, g_end, |mid| {
                        (lens.group_cum(mid) as usize) <= abs_off
                    }) - 1;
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

    pub(super) fn filter_contains<const CI: bool>(
        self,
        needle: &[u8],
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
        if !cp.is_empty() && bytes_contains(cp, needle, CI) {
            return self.filter_nonempty_active(out);
        }
        let handled = if let Some(plens) = self.fp.delta16_prefix_lens()? {
            if let ResidualLayout::Symbol {
                symbol_table,
                payload,
            } = self.fp.layout.residuals
            {
                self.filter_contains_symbol_nfa::<CI>(
                    (symbol_table, payload),
                    Some(plens),
                    needle,
                    len_range,
                    out,
                )?
            } else {
                false
            }
        } else {
            match self.fp.layout.residuals {
                ResidualLayout::Symbol {
                    symbol_table,
                    payload,
                } => self.filter_contains_symbol_nfa::<CI>(
                    (symbol_table, payload),
                    None,
                    needle,
                    len_range,
                    out,
                )?,
                ResidualLayout::Radix { .. } if can_use_direct_radix_contains(cp, needle, CI) => {
                    self.filter_contains_direct_radix::<CI>(needle, out)?
                }
                ResidualLayout::Raw { payload }
                    if cp.is_empty() && self.scope.selection_mask.is_none() =>
                {
                    self.filter_contains_direct_raw::<CI>(payload, needle, out)?;
                    true
                }
                _ => false,
            }
        };
        if !handled {
            self.filter_contains_rows_simd::<CI>(len_range, needle, out)?;
        }
        Ok(())
    }

    /// Select the `<= 16 B` NFA window `(win_off, window)` for `needle`, returning
    /// `Ok(Some((win_off, window)))` to run NFA, `Ok(None)` when the dictionary provably lacks a
    /// byte of `needle` (0 matches), or `Err(())` when a cold `> 16 B` query should fall back to
    /// decoded scanning without paying for `select_rarest_nfa_window`.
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

    fn run_symbol_nfa_pass<const CI: bool>(
        self,
        (table_id, table): (Option<NonZeroU64>, &SymbolTable),
        (lens, plens, sym_view): (
            Option<IndexedPackedU32<'_>>,
            Option<IndexedPackedU32<'_>>,
            SymbolPayloadView<'_>,
        ),
        (needle, min_len): (&[u8], u32),
        (out, mut cand): (&mut [u64], Option<&mut Vec<u64>>),
    ) -> NfaOutcome {
        let cp = self.fp.const_prefix();
        let is_exact = needle.len() <= NFA_PATTERN_LEN_MAX;
        if self.scope.active_rows_capped(1) == 0
            || (table.has_present_bytes() && !symbol_table_covers_needle(table, cp, needle, CI))
        {
            return NfaOutcome::Done;
        }
        let (win_off, nfa_window) = match self.select_nfa_window(table_id, table, cp, needle, CI) {
            Ok(Some(sel)) => sel,
            Ok(None) => return NfaOutcome::Done,
            Err(()) => return NfaOutcome::Fallback,
        };
        if !is_exact && !cp.is_empty() && bytes_contains(cp, nfa_window, CI) {
            return NfaOutcome::Fallback;
        }
        let ran = with_cached_nfa_if(
            table_id,
            table,
            nfa_window,
            CI,
            || self.cold_nfa_worthwhile(table, nfa_window.len()),
            |nfa| {
                let init_state = if cp.is_empty() {
                    0
                } else {
                    nfa.eval_tail_state(cp)
                };
                if init_state == 0 && nfa.no_start_symbols() {
                    return;
                }
                let dst: &mut [u64] = match cand.as_deref_mut() {
                    None => out,
                    Some(buf) => {
                        buf.clear();
                        buf.resize(out.len(), 0);
                        buf.as_mut_slice()
                    }
                };
                if let Some(pl) = plens {
                    let l = lens.expect("delta16 opens row_lens");
                    let cfg = (table, nfa, init_state, min_len, self.fp.cp_len());
                    self.run_delta16_nfa_group_loop(cfg, (l, pl, sym_view), dst);
                } else {
                    let verify = (!is_exact).then_some((win_off, needle));
                    self.run_direct_nfa_group_loop::<CI>(
                        (table, nfa, init_state, min_len),
                        (lens, sym_view),
                        verify,
                        dst,
                    );
                }
            },
        );
        match ran {
            None => NfaOutcome::Fallback,
            Some(()) if cand.is_none_or(|c| c.iter().all(|&w| w == 0)) => NfaOutcome::Done,
            Some(()) => NfaOutcome::VerifyCandidates,
        }
    }

    /// Run compressed-domain NFA `contains` (for `Direct + Symbol` when `plens.is_none()` or
    /// `Delta16 + Symbol` when `plens.is_some()`). `Direct + Symbol` verifies `> 16 B` hits inline
    /// over only the local token neighborhood around `hit_tok`; `Delta16 + Symbol` with `> 16 B`
    /// needles prefilters into `nfa_cand` and verifies survivors via [`Self::filter_contains_rows_simd`].
    fn filter_contains_symbol_nfa<const CI: bool>(
        self,
        (symbol_table, payload): (SectionSpan, SectionSpan),
        plens: Option<IndexedPackedU32<'_>>,
        needle: &[u8],
        len_range: LenRange,
        out: &mut [u64],
    ) -> Result<bool, FrseError> {
        let sym_view = self.fp.symbol_view(payload)?;
        let need_lens = plens.is_some() || needle.len() > NFA_PATTERN_LEN_MAX;
        let lens = need_lens.then(|| self.fp.row_lens()).transpose()?;
        let run = |dst: &mut [u64], cand: Option<&mut Vec<u64>>| {
            self.fp.with_symbol_table_id(symbol_table, |id, table| {
                self.run_symbol_nfa_pass::<CI>(
                    (id, table),
                    (lens, plens, sym_view),
                    (needle, len_range.min),
                    (dst, cand),
                )
            })
        };
        if plens.is_none() || needle.len() <= NFA_PATTERN_LEN_MAX {
            return Ok(matches!(run(out, None), NfaOutcome::Done));
        }
        with_query_scratch(
            |s| &s.nfa_cand,
            |cand| match run(out, Some(cand)) {
                NfaOutcome::Done => Ok(true),
                NfaOutcome::Fallback => Ok(false),
                NfaOutcome::VerifyCandidates => {
                    FramedScan::new(self.fp, self.scope.with_aligned_mask(cand))
                        .filter_contains_rows_simd::<CI>(len_range, needle, out)?;
                    Ok(true)
                }
            },
        )
    }

    fn run_delta16_nfa_group_loop(
        self,
        cfg: (&SymbolTable, &NfaFilter, u32, u32, u32),
        views: (
            IndexedPackedU32<'_>,
            IndexedPackedU32<'_>,
            SymbolPayloadView<'_>,
        ),
        out: &mut [u64],
    ) {
        let (table, nfa) = (cfg.0, cfg.1);
        dispatch!(simd_level(), simd => {
            match table.width() {
                SymbolWidth::U8 => {
                    let u8_simd = nfa.u8_simd(simd);
                    self.run_delta16_nfa_group_loop_width::<_, true>(
                        (simd, cfg),
                        views,
                        out,
                        |stream, toks, state| {
                            if toks.len() >= 16 {
                                nfa.scan_u8_find_simd(simd, &u8_simd, &stream[toks], state)
                                    .is_some()
                            } else {
                                nfa.scan_short_find::<true>(stream, toks, state).is_some()
                            }
                        },
                    );
                }
                SymbolWidth::U12 => {
                    let u12_simd = nfa.u12_simd(simd);
                    self.run_delta16_nfa_group_loop_width::<_, false>(
                        (simd, cfg),
                        views,
                        out,
                        |stream, toks, state| {
                            if toks.len() >= 16 {
                                nfa.scan_u12_find_simd(simd, &u12_simd, stream, toks, state)
                                    .is_some()
                            } else {
                                nfa.scan_short_find::<false>(stream, toks, state).is_some()
                            }
                        },
                    );
                }
            }
        });
    }

    #[inline(never)]
    fn run_delta16_nfa_group_loop_width<S: Simd, const IS_U8: bool>(
        self,
        (simd, cfg): (S, (&SymbolTable, &NfaFilter, u32, u32, u32)),
        (lens, plens, sym_view): (
            IndexedPackedU32<'_>,
            IndexedPackedU32<'_>,
            SymbolPayloadView<'_>,
        ),
        out: &mut [u64],
        mut scan_tail: impl FnMut(&[u8], Range<usize>, u32) -> bool,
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
                            *out_word = super::delta16::for_each_delta16_quarter(
                                active,
                                glen,
                                |q_start, _, q_cand| {
                                    let q_stop =
                                        q_start + (u16::BITS - q_cand.leading_zeros()) as usize;
                                    scan_delta16_nfa_quarter::<IS_U8>(
                                        cfg,
                                        sym_view.stream,
                                        (&gbuf.rlens, &gbuf.plens, &tok_offsets),
                                        (q_start, q_stop, u64::from(q_cand) << q_start),
                                        (state_at, &mut dirty_hi),
                                        &mut scan_tail,
                                    )
                                },
                            );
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
        self.scope.active_rows_capped(nfa_min_rows) >= nfa_min_rows
    }

    fn run_direct_nfa_group_loop<const CI: bool>(
        self,
        (table, nfa, init_state, min_len): (&SymbolTable, &NfaFilter, u32, u32),
        views: (Option<IndexedPackedU32<'_>>, SymbolPayloadView<'_>),
        verify_needle: Option<(usize, &[u8])>,
        out: &mut [u64],
    ) {
        let cp = self.fp.const_prefix();
        dispatch!(simd_level(), simd => {
            if let Some((win_off, needle)) = verify_needle {
                let finder = PreparedSubstring::<CI>::new(needle);
                let scanner = finder.scanner(simd);
                let mut row_buf = Vec::new();
                self.run_direct_nfa_width(
                    simd,
                    (table.width(), nfa, init_state, min_len),
                    views,
                    out,
                    |stream, rlen, toks, hit_tok| {
                        verify_direct_nfa_hit(
                            (table, cp, stream, &scanner),
                            (rlen, toks, hit_tok, win_off, needle.len()),
                            &mut row_buf,
                        )
                    },
                );
            } else {
                self.run_direct_nfa_width(
                    simd,
                    (table.width(), nfa, init_state, min_len),
                    views,
                    out,
                    |_, _, _, _| true,
                );
            }
        });
    }

    #[inline(always)]
    fn run_direct_nfa_width<S: Simd>(
        self,
        simd: S,
        (width, nfa, init_state, min_len): (SymbolWidth, &NfaFilter, u32, u32),
        views: (Option<IndexedPackedU32<'_>>, SymbolPayloadView<'_>),
        out: &mut [u64],
        verify_row: impl FnMut(&[u8], usize, Range<usize>, usize) -> bool,
    ) {
        match width {
            SymbolWidth::U8 => {
                let u8_simd = nfa.u8_simd(simd);
                self.run_direct_nfa_group_loop_with::<_, true>(
                    (simd, nfa, init_state, min_len),
                    views,
                    out,
                    |stream, toks, state| {
                        nfa.scan_u8_find_simd(simd, &u8_simd, &stream[toks.start..toks.end], state)
                            .map(|rel| toks.start + rel)
                    },
                    verify_row,
                );
            }
            SymbolWidth::U12 => {
                let u12_simd = nfa.u12_simd(simd);
                self.run_direct_nfa_group_loop_with::<_, false>(
                    (simd, nfa, init_state, min_len),
                    views,
                    out,
                    |stream, toks, state| {
                        nfa.scan_u12_find_simd(simd, &u12_simd, stream, toks, state)
                    },
                    verify_row,
                );
            }
        }
    }

    #[inline(never)]
    fn run_direct_nfa_group_loop_with<S: Simd, const IS_U8: bool>(
        self,
        (simd, nfa, init_state, min_len): (S, &NfaFilter, u32, u32),
        (lens, sym_view): (Option<IndexedPackedU32<'_>>, SymbolPayloadView<'_>),
        out: &mut [u64],
        mut find_hit: impl FnMut(&[u8], Range<usize>, u32) -> Option<usize>,
        mut verify_row: impl FnMut(&[u8], usize, Range<usize>, usize) -> bool,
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
                    if init_state == 0 && active.count_ones() > 16 {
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
                        let rlens_opt = lens.map(|l| {
                            let _ = l.unpack_group(g, &mut rlen_buf);
                            &rlen_buf
                        });
                        *out_word = scan_direct_nfa_group_resumable::<IS_U8>(
                            (nfa, min_len),
                            sym_view.stream,
                            (rlens_opt, &tok_offsets),
                            (active, glen, first_hit),
                            &mut find_hit,
                            &mut verify_row,
                        );
                        continue;
                    }
                    let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offsets);
                    let rlens_opt = lens.map(|l| {
                        let _ = l.unpack_group(g, &mut rlen_buf);
                        &rlen_buf
                    });
                    *out_word = scan_direct_nfa_lanes(
                        (init_state, min_len),
                        sym_view.stream,
                        (rlens_opt, &tok_offsets),
                        active,
                        &mut find_hit,
                        &mut verify_row,
                    );
                }
            },
        );
    }
}

/// Verify a `> 16 B` `Direct + Symbol` NFA hit by decoding only the byte-bounded local token
/// neighborhood around `hit_tok` first (`win_off + 15` B before, `nlen - win_off - 16` B after),
/// falling back to a full-row decode only if that local window misses.
#[inline]
fn verify_direct_nfa_hit<S: Simd, const CI: bool>(
    (table, cp, stream, scanner): (&SymbolTable, &[u8], &[u8], &SimdSubstringScanner<'_, S, CI>),
    (rlen, toks, hit_tok, win_off, nlen): (usize, Range<usize>, usize, usize, usize),
    row_buf: &mut Vec<u8>,
) -> bool {
    const PAD: usize = PHRASE_LEN_MAX as usize;
    let ensure_buf = |buf: &mut Vec<u8>, need: usize| {
        if buf.len() < need {
            buf.resize(need, 0);
            if !cp.is_empty() {
                buf[..cp.len()].copy_from_slice(cp);
            }
        }
    };
    let local = local_verify_token_window(table, stream, toks.clone(), hit_tok, (win_off, nlen));
    if local.len() < toks.len() {
        let body_cap = rlen - cp.len();
        let max_dec = if table.has_long_prefixes() {
            body_cap
        } else {
            local.len().saturating_mul(PAD).min(body_cap)
        };
        let need = cp.len() + max_dec + PAD;
        ensure_buf(row_buf, need);
        let written =
            table.decode_random_access_tokens(stream, local.clone(), &mut row_buf[cp.len()..need]);
        let start_off = if local.start == toks.start {
            0
        } else {
            cp.len()
        };
        if scanner.contains(&row_buf[start_off..cp.len() + written]) {
            return true;
        }
    }
    ensure_buf(row_buf, rlen + PAD);
    if rlen > cp.len() {
        let _ = table.decode_random_access_tokens(stream, toks, &mut row_buf[cp.len()..rlen + PAD]);
    }
    scanner.contains(&row_buf[..rlen])
}

#[inline]
fn local_verify_token_window(
    table: &SymbolTable,
    stream: &[u8],
    toks: Range<usize>,
    hit_tok: usize,
    (win_off, nlen): (usize, usize),
) -> Range<usize> {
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
    if cp.is_empty() {
        table.might_contain_bytes(needle, ignore_ascii_case)
    } else {
        let mut mask = *table.present_bytes();
        mask.insert_slice(cp);
        mask.covers(needle, ignore_ascii_case)
    }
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
fn scan_delta16_nfa_quarter<const IS_U8: bool>(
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
            let (next_tok, end_state, hit_prefix) = nfa.step_tokens_prefix_width::<IS_U8>(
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
fn scan_direct_nfa_lanes(
    (init_state, min_len): (u32, u32),
    stream: &[u8],
    (rlen_buf, tok_offsets): (
        Option<&[u32; PACKED_GROUP_SIZE]>,
        &[usize; PACKED_GROUP_SIZE + 1],
    ),
    active: u64,
    find_hit: &mut impl FnMut(&[u8], Range<usize>, u32) -> Option<usize>,
    verify_row: &mut impl FnMut(&[u8], usize, Range<usize>, usize) -> bool,
) -> u64 {
    eval_lanes(active, |lane| {
        if rlen_buf.is_some_and(|rb| rb[lane] < min_len) {
            return false;
        }
        let toks = tok_offsets[lane]..tok_offsets[lane + 1];
        !toks.is_empty()
            && find_hit(stream, toks.clone(), init_state).is_some_and(|hit_tok| {
                rlen_buf.is_none_or(|rb| verify_row(stream, rb[lane] as usize, toks, hit_tok))
            })
    })
}

fn scan_direct_nfa_group_resumable<const IS_U8: bool>(
    (nfa, min_len): (&NfaFilter, u32),
    stream: &[u8],
    (rlen_buf, tok_offsets): (
        Option<&[u32; PACKED_GROUP_SIZE]>,
        &[usize; PACKED_GROUP_SIZE + 1],
    ),
    (active, glen, mut pre_hit): (u64, usize, Option<(usize, usize)>),
    find_hit: &mut impl FnMut(&[u8], Range<usize>, u32) -> Option<usize>,
    verify_row: &mut impl FnMut(&[u8], usize, Range<usize>, usize) -> bool,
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
        if ((active >> lane) & 1) != 0 && rlen_buf.is_none_or(|rb| rb[lane] >= min_len) {
            let toks = tok_offsets[lane]..tok_offsets[lane + 1];
            // `find_hit` returns the exact token where the match completed. Because every phrase
            // is >= 1 byte, a match of length `m` completing at `hit_tok` uses at most `m` tokens
            // (`hit_tok - (m - 1) ..= hit_tok`). Thus the match is guaranteed intra-row (zero
            // cross-row state) whenever `scan_start == toks.start`, `hit_tok >= toks.start + m - 1`,
            // or the hitting token itself is `START_HIT`.
            let hit_code = super::scan::read_sym_tok::<IS_U8>(stream, hit_tok);
            let max_prev_toks = nfa.pattern_len().saturating_sub(1);
            let intra_row = scan_start == toks.start
                || hit_tok >= toks.start + max_prev_toks
                || nfa.is_start_hit(hit_code);
            let row_hit = if intra_row {
                Some(hit_tok)
            } else {
                find_hit(stream, toks.clone(), 0)
            };
            if let Some(local_hit) = row_hit
                && rlen_buf.is_none_or(|rb| verify_row(stream, rb[lane] as usize, toks, local_hit))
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
            bits |= scan_direct_nfa_lanes(
                (0, min_len),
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
