use std::cmp::Ordering;
use std::ops::{Bound, Range};

use fearless_simd::{Level, dispatch};

use super::scan::{FramedScan, LenRange, bytes_eq, unpack_group_and_filter_len};
use crate::codecs::radix::{
    Alphabet16, NibbleSimdRegisters, SkeletonSimdRegisters, SkeletonTemplate, decode_nibble16_simd,
};
use crate::codecs::row_lz::{ROW_LZ_DECODE_PAD, RowLzPayloadView};
use crate::codecs::symbol::PHRASE_LEN_MAX;
use crate::errors::FrseError;
use crate::page::decode::{
    RadixRegs, RadixRow, SYMBOL_2H_MIN_BYTES, SYMBOL_SCRATCH_TILE_BYTES_MAX,
    decode_delta16_symbol_tile, decode_symbol_2h_or_span, delta16_slice_suffix_bytes,
    unpack_delta16_tile_meta,
};
use crate::page::layout::{DELTA16_GROUP_SIZE, ResidualLayout, SectionSpan};
use crate::page::pattern::SimdLikeMatcher;
use crate::page::repr::{
    GroupLens, PageValidity, ParsedRadixMeta, RadixGroupBuf, RadixGroupCtx, RawPayloadView,
};
use crate::util::bytes::SimdSubstringScanner;
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::slop::{SIMD_SLOP, padded_tail_copy};
use crate::util::wire::PACKED_GROUP_SIZE;

// ================================================================================================
// General Framed row scanner (`Direct` and in-place-chaining `Delta16`)
// ================================================================================================

/// Maximum decoded bytes buffered per `Direct + Radix` batch before evaluating the row predicate.
/// Fits comfortably in L1d (16 KiB = 64 rows × 256 B) while keeping `RadixRegs` completely dead
/// during predicate evaluation and bounding peak RAM for multi-MiB rows.
const RADIX_BATCH_BYTES_MAX: usize = 16 * 1024;

/// Row-predicate abstraction allowing [`RowMatcher`] to run both statically dispatched SIMD
/// matchers ([`RowPred`]) without per-row `simd.vectorize` re-entry / indirect `blr` calls and
/// arbitrary closures (`FnMut(&[u8]) -> bool`).
pub(super) trait RowPredicate {
    fn matches(&mut self, row: &[u8]) -> bool;
}

impl<F: FnMut(&[u8]) -> bool> RowPredicate for F {
    #[inline(always)]
    fn matches(&mut self, row: &[u8]) -> bool {
        self(row)
    }
}

/// Closed row-predicate enum for [`FramedScan::filter_rows_simd`], avoiding indirect `dyn FnMut`
/// calls and per-row `simd.vectorize` re-entry for hot internal substring/`LIKE` matchers while
/// keeping `filter_rows_simd` monomorphized once per SIMD level `S`.
pub(super) enum RowPred<'a, S: fearless_simd::Simd> {
    SubstringExact(&'a SimdSubstringScanner<'a, S, false>),
    SubstringCi(&'a SimdSubstringScanner<'a, S, true>),
    TrailingUnderscoresExact {
        scanner: &'a SimdSubstringScanner<'a, S, false>,
        cp_skip: u32,
        trailing_bytes: u32,
        min_tail: u32,
    },
    TrailingUnderscoresCi {
        scanner: &'a SimdSubstringScanner<'a, S, true>,
        cp_skip: u32,
        trailing_bytes: u32,
        min_tail: u32,
    },
    LikeExact {
        matcher: &'a SimdLikeMatcher<'a, S, false>,
        cp_skip: u32,
    },
    LikeCi {
        matcher: &'a SimdLikeMatcher<'a, S, true>,
        cp_skip: u32,
    },
    Custom(&'a mut dyn FnMut(&[u8]) -> bool),
}

/// Marker type bridging `const CI: bool`-generic callers into [`RowPred`] without making
/// [`RowPred`] or [`FramedScan::filter_rows_simd`] generic over `CI`.
pub(super) enum RowPredCase {}

pub(super) trait RowPredForCase<const CI: bool> {
    fn substring<'a, S: fearless_simd::Simd>(
        scanner: &'a SimdSubstringScanner<'a, S, CI>,
    ) -> RowPred<'a, S>;

    fn trailing_underscores<'a, S: fearless_simd::Simd>(
        scanner: &'a SimdSubstringScanner<'a, S, CI>,
        cp_skip: u32,
        trailing_bytes: u32,
        min_tail: u32,
    ) -> RowPred<'a, S>;

    fn like<'a, S: fearless_simd::Simd>(
        matcher: &'a SimdLikeMatcher<'a, S, CI>,
        cp_skip: u32,
    ) -> RowPred<'a, S>;
}

impl RowPredForCase<false> for RowPredCase {
    #[inline(always)]
    fn substring<'a, S: fearless_simd::Simd>(
        scanner: &'a SimdSubstringScanner<'a, S, false>,
    ) -> RowPred<'a, S> {
        RowPred::SubstringExact(scanner)
    }

    #[inline(always)]
    fn trailing_underscores<'a, S: fearless_simd::Simd>(
        scanner: &'a SimdSubstringScanner<'a, S, false>,
        cp_skip: u32,
        trailing_bytes: u32,
        min_tail: u32,
    ) -> RowPred<'a, S> {
        assert!(
            min_tail >= trailing_bytes,
            "trailing_underscores requires min_tail >= trailing_bytes"
        );
        RowPred::TrailingUnderscoresExact {
            scanner,
            cp_skip,
            trailing_bytes,
            min_tail,
        }
    }

    #[inline(always)]
    fn like<'a, S: fearless_simd::Simd>(
        matcher: &'a SimdLikeMatcher<'a, S, false>,
        cp_skip: u32,
    ) -> RowPred<'a, S> {
        RowPred::LikeExact { matcher, cp_skip }
    }
}

impl RowPredForCase<true> for RowPredCase {
    #[inline(always)]
    fn substring<'a, S: fearless_simd::Simd>(
        scanner: &'a SimdSubstringScanner<'a, S, true>,
    ) -> RowPred<'a, S> {
        RowPred::SubstringCi(scanner)
    }

    #[inline(always)]
    fn trailing_underscores<'a, S: fearless_simd::Simd>(
        scanner: &'a SimdSubstringScanner<'a, S, true>,
        cp_skip: u32,
        trailing_bytes: u32,
        min_tail: u32,
    ) -> RowPred<'a, S> {
        assert!(
            min_tail >= trailing_bytes,
            "trailing_underscores requires min_tail >= trailing_bytes"
        );
        RowPred::TrailingUnderscoresCi {
            scanner,
            cp_skip,
            trailing_bytes,
            min_tail,
        }
    }

    #[inline(always)]
    fn like<'a, S: fearless_simd::Simd>(
        matcher: &'a SimdLikeMatcher<'a, S, true>,
        cp_skip: u32,
    ) -> RowPred<'a, S> {
        RowPred::LikeCi { matcher, cp_skip }
    }
}

impl<S: fearless_simd::Simd> RowPredicate for RowPred<'_, S> {
    #[inline(always)]
    fn matches(&mut self, row: &[u8]) -> bool {
        match self {
            Self::SubstringExact(scanner) => scanner.contains(row),
            Self::SubstringCi(scanner) => scanner.contains(row),
            Self::TrailingUnderscoresExact {
                scanner,
                cp_skip,
                trailing_bytes,
                min_tail,
            } => {
                let tail = &row[*cp_skip as usize..];
                tail.len() >= *min_tail as usize
                    && scanner.contains(&tail[..tail.len() - *trailing_bytes as usize])
            }
            Self::TrailingUnderscoresCi {
                scanner,
                cp_skip,
                trailing_bytes,
                min_tail,
            } => {
                let tail = &row[*cp_skip as usize..];
                tail.len() >= *min_tail as usize
                    && scanner.contains(&tail[..tail.len() - *trailing_bytes as usize])
            }
            Self::LikeExact { matcher, cp_skip } => matcher.matches(&row[*cp_skip as usize..]),
            Self::LikeCi { matcher, cp_skip } => matcher.matches(&row[*cp_skip as usize..]),
            Self::Custom(pred) => pred(row),
        }
    }
}

type SimdRowMatcher<'a, S> = RowMatcher<RowPred<'a, S>>;

pub(super) struct RowMatcher<P> {
    lens: LenRange,
    row_buf: Vec<u8>,
    pred: P,
}

impl<P: RowPredicate> RowMatcher<P> {
    #[inline]
    pub(super) fn new(lens: LenRange, pred: P) -> Self {
        Self {
            lens,
            row_buf: Vec::new(),
            pred,
        }
    }

    /// Bitmask (`u16`) of lanes in 16-row quarter `q_start..q_start + q_len` that are active and
    /// satisfy `self.lens`.
    #[inline(always)]
    fn delta16_quarter_candidates(
        &self,
        active: u64,
        rlens: &[u32; PACKED_GROUP_SIZE],
        q_start: usize,
        q_len: usize,
    ) -> u16 {
        let q_mask = (1u64 << q_len) - 1;
        let mut q_active = u16::try_from((active >> q_start) & q_mask)
            .expect("q_len <= DELTA16_GROUP_SIZE (16) fits in u16");
        if self.lens.is_any() || q_active == 0 {
            return q_active;
        }
        let mut cand = 0u16;
        while q_active != 0 {
            let off = q_active.trailing_zeros() as usize;
            q_active &= q_active - 1;
            if self.lens.matches(rlens[q_start + off]) {
                cand |= 1u16 << off;
            }
        }
        cand
    }

    /// Scan up to 4 independent 16-row `Delta16` quarters inside one 64-row group by chaining
    /// `prev` in-place inside `self.row_buf`, skipping inactive quarters and stopping at the last
    /// candidate lane of each active quarter. Reserves `PAD` trailing headroom bytes on every
    /// `decode_suffix` destination slice so padded decoders (`Symbol` 16B wild copies) avoid exact-tail
    /// copies.
    #[inline]
    pub(super) fn scan_delta16_word<const PAD: usize>(
        &mut self,
        active: u64,
        glen: usize,
        cp: &[u8],
        gbuf: &GroupLens,
        mut decode_suffix: impl FnMut(usize, &mut [u8]),
    ) -> u64 {
        let cp_len = cp.len();
        let mut bits = 0u64;
        let mut q_start = 0usize;
        while q_start < glen {
            let q_len = (glen - q_start).min(DELTA16_GROUP_SIZE);
            let q_cand = self.delta16_quarter_candidates(active, &gbuf.rlens, q_start, q_len);
            if q_cand == 0 {
                q_start += DELTA16_GROUP_SIZE;
                continue;
            }
            let last_off = (u16::BITS - 1 - q_cand.leading_zeros()) as usize;
            if self.row_buf.len() < cp_len + PAD {
                self.row_buf.resize(cp_len + PAD, 0);
            }
            if cp_len > 0 {
                self.row_buf[..cp_len].copy_from_slice(cp);
            }
            for off in 0..=last_off {
                let lane = q_start + off;
                let rlen = gbuf.rlens[lane] as usize;
                let is_cand = ((q_cand >> off) & 1) != 0;
                if rlen == 0 {
                    if is_cand && self.pred.matches(b"") {
                        bits |= 1u64 << lane;
                    }
                    continue;
                }
                if rlen == cp_len {
                    if is_cand && self.pred.matches(cp) {
                        bits |= 1u64 << lane;
                    }
                    continue;
                }
                let keep = cp_len + gbuf.plens[lane] as usize;
                if self.row_buf.len() < rlen + PAD {
                    self.row_buf.resize(rlen + PAD, 0);
                }
                if rlen > keep {
                    decode_suffix(lane, &mut self.row_buf[keep..rlen + PAD]);
                }
                if is_cand && self.pred.matches(&self.row_buf[..rlen]) {
                    bits |= 1u64 << lane;
                }
            }
            q_start += DELTA16_GROUP_SIZE;
        }
        bits
    }

    /// Scan active lanes of a `Direct` 64-row group into `self.row_buf` (`Raw` with `const_prefix`,
    /// `Symbol`, or `Radix`).
    #[inline]
    pub(super) fn scan_direct_word<'p>(
        &mut self,
        mut active: u64,
        rlens: &[u32; PACKED_GROUP_SIZE],
        mut row_prefix: impl FnMut(usize) -> &'p [u8],
        mut decode_tail: impl FnMut(usize, &mut [u8]),
    ) -> u64 {
        let mut bits = 0u64;
        while active != 0 {
            let lane = active.trailing_zeros() as usize;
            active &= active - 1;
            let rlen_u32 = rlens[lane];
            if !self.lens.matches(rlen_u32) {
                continue;
            }
            let rlen = rlen_u32 as usize;
            let matched = if rlen == 0 {
                self.pred.matches(b"")
            } else {
                let pref = row_prefix(lane);
                if rlen == pref.len() {
                    self.pred.matches(pref)
                } else {
                    if self.row_buf.len() < rlen {
                        self.row_buf.resize(rlen, 0);
                    }
                    if !pref.is_empty() {
                        self.row_buf[..pref.len()].copy_from_slice(pref);
                    }
                    decode_tail(lane, &mut self.row_buf[pref.len()..rlen]);
                    self.pred.matches(&self.row_buf[..rlen])
                }
            };
            if matched {
                bits |= 1u64 << lane;
            }
        }
        bits
    }

    /// Fast padded `Direct` scan (`Symbol` / `RowLz`) using monotonic `row_buf` with `PAD` scratch
    /// headroom and one-time `const_prefix` copy (no per-row zeroing or tail `memcpy` fallback).
    ///
    /// Expects `cand` to already be filtered by `self.lens`.
    #[inline]
    fn scan_direct_padded_word<const PAD: usize>(
        &mut self,
        mut cand: u64,
        rlens: &[u32; PACKED_GROUP_SIZE],
        cp: &[u8],
        mut decode_body: impl FnMut(usize, &mut [u8], usize),
    ) -> u64 {
        let cp_len = cp.len();
        if cp_len > 0 {
            if self.row_buf.len() < cp_len + PAD {
                self.row_buf.resize(cp_len + PAD, 0);
            }
            self.row_buf[..cp_len].copy_from_slice(cp);
        }
        let mut bits = 0u64;
        while cand != 0 {
            let lane = cand.trailing_zeros() as usize;
            cand &= cand - 1;
            let rlen = rlens[lane] as usize;
            let matched = if rlen == 0 {
                self.pred.matches(b"")
            } else if rlen == cp_len {
                self.pred.matches(cp)
            } else {
                if self.row_buf.len() < rlen + PAD {
                    self.row_buf.resize(rlen + PAD, 0);
                }
                decode_body(lane, &mut self.row_buf[cp_len..rlen + PAD], rlen - cp_len);
                self.pred.matches(&self.row_buf[..rlen])
            };
            if matched {
                bits |= 1u64 << lane;
            }
        }
        bits
    }

    /// Zero-copy direct scan for plain `Direct + Raw` (`const_prefix == empty`).
    #[inline]
    fn scan_direct_raw_nocp(
        &mut self,
        mut active: u64,
        rlens: &[u32; PACKED_GROUP_SIZE],
        raw: &[u8],
        offs: &[usize; PACKED_GROUP_SIZE + 1],
    ) -> u64 {
        let mut bits = 0u64;
        if active == u64::MAX {
            if self.lens.is_any() {
                for lane in 0..PACKED_GROUP_SIZE {
                    if self.pred.matches(&raw[offs[lane]..offs[lane + 1]]) {
                        bits |= 1u64 << lane;
                    }
                }
            } else {
                for lane in 0..PACKED_GROUP_SIZE {
                    if self.lens.matches(rlens[lane])
                        && self.pred.matches(&raw[offs[lane]..offs[lane + 1]])
                    {
                        bits |= 1u64 << lane;
                    }
                }
            }
            return bits;
        }
        while active != 0 {
            let lane = active.trailing_zeros() as usize;
            active &= active - 1;
            if self.lens.matches(rlens[lane]) && self.pred.matches(&raw[offs[lane]..offs[lane + 1]])
            {
                bits |= 1u64 << lane;
            }
        }
        bits
    }
}

impl FramedScan<'_> {
    pub(super) fn filter_rows(
        self,
        out: &mut [u64],
        len_range: LenRange,
        mut pred: impl FnMut(&[u8]) -> bool,
    ) -> Result<(), FrseError> {
        dispatch!(Level::new(), simd => {
            self.filter_rows_simd(simd, out, len_range, RowPred::Custom(&mut pred))
        })
    }

    /// Decoded-row fallback reusing an already-dispatched `simd` token and closed [`RowPred`],
    /// eliminating nested `dispatch!` (`L × L`) fan-out, per-row `simd.vectorize` re-entry, and
    /// indirect `dyn FnMut` calls for internal SIMD substring/`LIKE` matchers.
    #[inline(never)]
    pub(super) fn filter_rows_simd<S: fearless_simd::Simd>(
        self,
        simd: S,
        out: &mut [u64],
        len_range: LenRange,
        pred: RowPred<'_, S>,
    ) -> Result<(), FrseError> {
        let lens = self.fp.row_lens()?;
        let plens = self.fp.delta16_prefix_lens()?;
        let mut matcher = RowMatcher::new(len_range, pred);
        match self.fp.layout.residuals {
            ResidualLayout::Empty => {
                if matcher.lens.matches(0)
                    && simd.vectorize(
                        #[inline(always)]
                        || matcher.pred.matches(b""),
                    )
                {
                    self.fill_all_active(out);
                }
                Ok(())
            }
            ResidualLayout::Raw { payload } => {
                self.filter_raw(simd, (lens, plens), payload, out, &mut matcher)
            }
            ResidualLayout::Symbol {
                symbol_table,
                payload,
            } => self.filter_symbol(
                simd,
                (lens, plens),
                (symbol_table, payload),
                out,
                &mut matcher,
            ),
            ResidualLayout::Radix { .. } => self.filter_radix(simd, lens, plens, out, &mut matcher),
            ResidualLayout::RowLz { payload } => {
                self.filter_row_lz(simd, (lens, plens), payload, out, &mut matcher)
            }
        }
    }

    fn filter_symbol<S: fearless_simd::Simd>(
        self,
        simd: S,
        (lens, plens): (IndexedPackedU32<'_>, Option<IndexedPackedU32<'_>>),
        (symbol_table, payload): (SectionSpan, SectionSpan),
        out: &mut [u64],
        matcher: &mut SimdRowMatcher<'_, S>,
    ) -> Result<(), FrseError> {
        if let Some(plens) = plens
            && self.should_use_tiled_symbol_scan()
        {
            return self.filter_delta16_symbol_tiled_in_place_simd(
                simd,
                (symbol_table, payload),
                (plens, matcher.lens),
                out,
                &mut matcher.pred,
            );
        }
        self.filter_symbol_untiled(simd, (lens, plens), (symbol_table, payload), out, matcher)
    }

    #[inline(never)]
    fn filter_symbol_untiled<S: fearless_simd::Simd>(
        self,
        simd: S,
        (lens, plens): (IndexedPackedU32<'_>, Option<IndexedPackedU32<'_>>),
        (symbol_table, payload): (SectionSpan, SectionSpan),
        out: &mut [u64],
        matcher: &mut SimdRowMatcher<'_, S>,
    ) -> Result<(), FrseError> {
        let sym_view = self.fp.symbol_view(payload)?;
        let cp = self.fp.const_prefix();
        self.fp.with_symbol_table(symbol_table, |table| {
            simd.vectorize(
                #[inline(always)]
                || {
                    let mut gbuf = GroupLens::new();
                    let mut tok_offs = [0usize; PACKED_GROUP_SIZE + 1];
                    if let Some(plens) = plens {
                        for (g, out_word) in self.groups(out) {
                            let active = self.active_word(g);
                            if active == 0 {
                                continue;
                            }
                            let glen = gbuf.unpack(g, lens, Some(plens));
                            let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offs);
                            *out_word = matcher.scan_delta16_word::<{ PHRASE_LEN_MAX as usize }>(
                                active,
                                glen,
                                cp,
                                &gbuf,
                                |lane, dst| {
                                    let _ = table.decode_random_access_tokens(
                                        sym_view.stream,
                                        tok_offs[lane]..tok_offs[lane + 1],
                                        dst,
                                    );
                                },
                            );
                        }
                        return;
                    }
                    for (g, out_word) in self.groups(out) {
                        let active = self.active_word(g);
                        if active == 0 {
                            continue;
                        }
                        let cand = unpack_group_and_filter_len(
                            lens,
                            matcher.lens,
                            g,
                            active,
                            &mut gbuf.rlens,
                        );
                        if cand == 0 {
                            continue;
                        }
                        let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offs);
                        *out_word = matcher.scan_direct_padded_word::<{ PHRASE_LEN_MAX as usize }>(
                            cand,
                            &gbuf.rlens,
                            cp,
                            |lane, dst, _| {
                                let _ = table.decode_random_access_tokens(
                                    sym_view.stream,
                                    tok_offs[lane]..tok_offs[lane + 1],
                                    dst,
                                );
                            },
                        );
                    }
                },
            );
        });
        Ok(())
    }

    #[inline(never)]
    fn filter_row_lz<S: fearless_simd::Simd>(
        self,
        simd: S,
        (lens, plens): (IndexedPackedU32<'_>, Option<IndexedPackedU32<'_>>),
        payload: SectionSpan,
        out: &mut [u64],
        matcher: &mut SimdRowMatcher<'_, S>,
    ) -> Result<(), FrseError> {
        let lz_view = self.fp.row_lz_view(payload)?;
        let cp = self.fp.const_prefix();
        simd.vectorize(
            #[inline(always)]
            || {
                let mut gbuf = GroupLens::new();
                let mut comp_offs = [0usize; PACKED_GROUP_SIZE + 1];
                if let Some(plens) = plens {
                    for (g, out_word) in self.groups(out) {
                        let active = self.active_word(g);
                        if active == 0 {
                            continue;
                        }
                        let glen = gbuf.unpack(g, lens, Some(plens));
                        let _ = lz_view.unpack_group_offsets(g, &mut comp_offs);
                        *out_word =
                            matcher.scan_delta16_word::<0>(active, glen, cp, &gbuf, |lane, dst| {
                                lz_view.decode_span(comp_offs[lane]..comp_offs[lane + 1], dst);
                            });
                    }
                    return;
                }
                for (g, out_word) in self.groups(out) {
                    let active = self.active_word(g);
                    if active == 0 {
                        continue;
                    }
                    let cand =
                        unpack_group_and_filter_len(lens, matcher.lens, g, active, &mut gbuf.rlens);
                    if cand == 0 {
                        continue;
                    }
                    let _ = lz_view.unpack_group_offsets(g, &mut comp_offs);
                    *out_word = matcher.scan_direct_padded_word::<ROW_LZ_DECODE_PAD>(
                        cand,
                        &gbuf.rlens,
                        cp,
                        |lane, dst, body_len| {
                            lz_view.decode_span_padded(
                                comp_offs[lane]..comp_offs[lane + 1],
                                dst,
                                body_len,
                            );
                        },
                    );
                }
            },
        );
        Ok(())
    }

    pub(super) fn scan_direct_row_lz_groups(
        self,
        payload: SectionSpan,
        len_range: LenRange,
        out: &mut [u64],
        mut eval_row: impl FnMut(RowLzPayloadView<'_>, Range<usize>, u32) -> bool,
    ) -> Result<(), FrseError> {
        let lens = self.fp.row_lens()?;
        let lz_view = self.fp.row_lz_view(payload)?;
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut comp_offs = [0usize; PACKED_GROUP_SIZE + 1];
        for (g, out_word) in self.groups(out) {
            let active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let mut active = unpack_group_and_filter_len(lens, len_range, g, active, &mut rlen_buf);
            if active == 0 {
                continue;
            }
            let _ = lz_view.unpack_group_offsets(g, &mut comp_offs);
            let mut bits = 0u64;
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                if eval_row(
                    lz_view,
                    comp_offs[lane]..comp_offs[lane + 1],
                    rlen_buf[lane],
                ) {
                    bits |= 1u64 << lane;
                }
            }
            *out_word = bits;
        }
        Ok(())
    }

    pub(super) fn filter_eq_direct_row_lz(
        self,
        payload: SectionSpan,
        target_len: u32,
        body_needle: &[u8],
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let probe_len = body_needle.len().min(64);
        let mut prefix_buf = [0u8; 64];
        let mut full_buf = Vec::new();
        self.scan_direct_row_lz_groups(
            payload,
            LenRange::exact(target_len),
            out,
            |lz_view, span, _| {
                let _ = lz_view.decode_span_prefix(span.clone(), &mut prefix_buf[..probe_len]);
                if !bytes_eq(
                    &prefix_buf[..probe_len],
                    &body_needle[..probe_len],
                    ignore_ascii_case,
                ) {
                    return false;
                }
                if body_needle.len() <= probe_len {
                    return true;
                }
                if full_buf.len() < body_needle.len() + ROW_LZ_DECODE_PAD {
                    full_buf.resize(body_needle.len() + ROW_LZ_DECODE_PAD, 0);
                }
                lz_view.decode_span_padded(span, &mut full_buf, body_needle.len());
                bytes_eq(
                    &full_buf[..body_needle.len()],
                    body_needle,
                    ignore_ascii_case,
                )
            },
        )
    }

    pub(super) fn filter_starts_with_direct_row_lz(
        self,
        payload: SectionSpan,
        min_len: u32,
        body_prefix: &[u8],
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let probe_len = body_prefix.len().min(64);
        let mut probe_buf = [0u8; 64];
        let mut full_buf = Vec::new();
        self.scan_direct_row_lz_groups(
            payload,
            LenRange {
                min: min_len,
                max_incl: u32::MAX,
            },
            out,
            |lz_view, span, _| {
                let _ = lz_view.decode_span_prefix(span.clone(), &mut probe_buf[..probe_len]);
                if !bytes_eq(
                    &probe_buf[..probe_len],
                    &body_prefix[..probe_len],
                    ignore_ascii_case,
                ) {
                    return false;
                }
                if body_prefix.len() <= probe_len {
                    return true;
                }
                if full_buf.len() < body_prefix.len() {
                    full_buf.resize(body_prefix.len(), 0);
                }
                let _ = lz_view.decode_span_prefix(span, &mut full_buf[..body_prefix.len()]);
                bytes_eq(
                    &full_buf[..body_prefix.len()],
                    body_prefix,
                    ignore_ascii_case,
                )
            },
        )
    }

    pub(super) fn filter_between_direct_row_lz(
        self,
        payload: SectionSpan,
        (body_lower, body_upper): (Bound<&[u8]>, Bound<&[u8]>),
        (empty_matches, exact_cp_matches): (bool, bool),
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let cp_len = self.fp.cp_len();
        let lo_len = match body_lower {
            Bound::Included(b) | Bound::Excluded(b) => b.len(),
            Bound::Unbounded => 0,
        };
        let hi_len = match body_upper {
            Bound::Included(b) | Bound::Excluded(b) => b.len(),
            Bound::Unbounded => 0,
        };
        let max_need = lo_len.max(hi_len);
        let mut probe_buf = [0u8; 64];
        let mut full_buf = Vec::new();
        self.scan_direct_row_lz_groups(payload, LenRange::ANY, out, |lz_view, span, rlen| {
            if rlen == 0 {
                return empty_matches;
            }
            if cp_len > 0 && rlen == cp_len {
                return exact_cp_matches;
            }
            let body_len = (rlen - cp_len) as usize;
            let probe = max_need.min(body_len).min(probe_buf.len());
            let _ = lz_view.decode_span_prefix(span.clone(), &mut probe_buf[..probe]);
            let lo_res = eval_probe_bound(&probe_buf[..probe], body_len, body_lower, true);
            if lo_res == Some(false) {
                return false;
            }
            let hi_res = eval_probe_bound(&probe_buf[..probe], body_len, body_upper, false);
            if hi_res == Some(false) {
                return false;
            }
            if lo_res == Some(true) && hi_res == Some(true) {
                return true;
            }
            let want = max_need.min(body_len);
            if want == body_len {
                if full_buf.len() < want + ROW_LZ_DECODE_PAD {
                    full_buf.resize(want + ROW_LZ_DECODE_PAD, 0);
                }
                lz_view.decode_span_padded(span, &mut full_buf, want);
            } else {
                if full_buf.len() < want {
                    full_buf.resize(want, 0);
                }
                let _ = lz_view.decode_span_prefix(span, &mut full_buf[..want]);
            }
            let decoded = &full_buf[..want];
            let lo_ok = lo_res.unwrap_or_else(|| {
                eval_probe_bound(decoded, body_len, body_lower, true)
                    .expect("full prefix decides lo")
            });
            lo_ok
                && hi_res.unwrap_or_else(|| {
                    eval_probe_bound(decoded, body_len, body_upper, false)
                        .expect("full prefix decides hi")
                })
        })
    }

    fn scan_raw_const_len<P: RowPredicate>(
        self,
        data: &[u8],
        step: usize,
        out: &mut [u64],
        matcher: &mut RowMatcher<P>,
    ) {
        if step == 0 {
            if matcher.pred.matches(b"") {
                self.fill_all_active(out);
            }
            return;
        }
        for (g, out_word) in self.groups(out) {
            let mut active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let base = g * PACKED_GROUP_SIZE * step;
            let mut bits = 0u64;
            if active == u64::MAX {
                for (lane, row) in data[base..base + PACKED_GROUP_SIZE * step]
                    .chunks_exact(step)
                    .enumerate()
                {
                    if matcher.pred.matches(row) {
                        bits |= 1u64 << lane;
                    }
                }
            } else {
                while active != 0 {
                    let lane = active.trailing_zeros() as usize;
                    active &= active - 1;
                    let s = base + lane * step;
                    if matcher.pred.matches(&data[s..s + step]) {
                        bits |= 1u64 << lane;
                    }
                }
            }
            *out_word = bits;
        }
    }

    /// Fast path for constant-length plain `Direct + Raw` (`plens.is_none() && cp.is_empty()`),
    /// exposing `step` to the caller so byte offsets and length checks can be hoisted outside the
    /// per-row loop.
    #[inline]
    pub(super) fn scan_raw_const_len_pred(
        self,
        data: &[u8],
        step: usize,
        out: &mut [u64],
        pred: impl FnMut(&[u8]) -> bool,
    ) {
        let mut matcher = RowMatcher::new(LenRange::ANY, pred);
        self.scan_raw_const_len(data, step, out, &mut matcher);
    }

    /// Scan variable-length `Direct + Raw` (`plens.is_none() && cp.is_empty()`) groups directly
    /// with an already-opened `lens` and `raw_view`.
    pub(super) fn scan_raw_var_len_pred(
        self,
        lens: IndexedPackedU32<'_>,
        raw_view: RawPayloadView<'_>,
        len_range: LenRange,
        out: &mut [u64],
        pred: impl FnMut(&[u8]) -> bool,
    ) {
        let mut matcher = RowMatcher::new(len_range, pred);
        let mut gbuf = GroupLens::new();
        let mut offs = [0usize; PACKED_GROUP_SIZE + 1];
        for (g, out_word) in self.groups(out) {
            let active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let _ = raw_view.unpack_group_offsets(g, lens, None, &mut gbuf, &mut offs);
            *out_word = matcher.scan_direct_raw_nocp(active, &gbuf.rlens, raw_view.data, &offs);
        }
    }

    /// Fast path for plain `Direct + Raw` (`plens.is_none() && cp.is_empty()`), avoiding
    /// monomorphizing `Delta16` / `Symbol` / `Radix` / `RowLz` scanners when callers specialize
    /// short byte-slice predicates by needle length.
    pub(super) fn try_filter_direct_raw_nocp(
        self,
        len_range: LenRange,
        out: &mut [u64],
        pred: impl FnMut(&[u8]) -> bool,
    ) -> Result<bool, FrseError> {
        let ResidualLayout::Raw { payload } = self.fp.layout.residuals else {
            return Ok(false);
        };
        if self.fp.delta16_prefix_lens()?.is_some() || !self.fp.const_prefix().is_empty() {
            return Ok(false);
        }
        let lens = self.fp.row_lens()?;
        let raw_view = self.fp.raw_view(payload)?;
        if let Some(const_len) = lens.constant_value() {
            if len_range.matches(const_len) {
                let mut matcher = RowMatcher::new(len_range, pred);
                self.scan_raw_const_len(raw_view.data, const_len as usize, out, &mut matcher);
            }
            return Ok(true);
        }
        self.scan_raw_var_len_pred(lens, raw_view, len_range, out, pred);
        Ok(true)
    }

    #[inline(never)]
    fn filter_raw<S: fearless_simd::Simd>(
        self,
        simd: S,
        (lens, plens): (IndexedPackedU32<'_>, Option<IndexedPackedU32<'_>>),
        payload: SectionSpan,
        out: &mut [u64],
        matcher: &mut SimdRowMatcher<'_, S>,
    ) -> Result<(), FrseError> {
        let raw_view = self.fp.raw_view(payload)?;
        let cp = self.fp.const_prefix();
        simd.vectorize(
            #[inline(always)]
            || {
                if plens.is_none()
                    && cp.is_empty()
                    && let Some(const_len) = lens.constant_value()
                {
                    if matcher.lens.matches(const_len) {
                        self.scan_raw_const_len(raw_view.data, const_len as usize, out, matcher);
                    }
                    return;
                }
                let mut gbuf = GroupLens::new();
                let mut offs = [0usize; PACKED_GROUP_SIZE + 1];
                for (g, out_word) in self.groups(out) {
                    let active = self.active_word(g);
                    if active == 0 {
                        continue;
                    }
                    let glen = raw_view.unpack_group_offsets(g, lens, plens, &mut gbuf, &mut offs);
                    *out_word = if plens.is_some() {
                        matcher.scan_delta16_word::<0>(active, glen, cp, &gbuf, |lane, dst| {
                            dst.copy_from_slice(&raw_view.data[offs[lane]..offs[lane + 1]]);
                        })
                    } else if cp.is_empty() {
                        matcher.scan_direct_raw_nocp(active, &gbuf.rlens, raw_view.data, &offs)
                    } else {
                        matcher.scan_direct_word(
                            active,
                            &gbuf.rlens,
                            |_| cp,
                            |lane, dst| {
                                dst.copy_from_slice(&raw_view.data[offs[lane]..offs[lane + 1]]);
                            },
                        )
                    };
                }
            },
        );
        Ok(())
    }

    /// Out-of-line batch decoder for constant-length `Direct + Radix` rows so `RadixRegs` (up to
    /// 9 vector registers for `Radix64`) stays exclusively inside this decode frame and is
    /// completely dead during predicate evaluation.
    #[inline(never)]
    fn decode_radix_const_len_batch<S: fearless_simd::Simd>(
        simd: S,
        ctx: RadixGroupCtx<'_>,
        (base, group_off, step_u32, rlen, res_len_u32): (usize, u32, u32, usize, u32),
        lanes: &[u8],
        decode_buf: &mut [u8],
    ) {
        let cp_len = ctx.cp.len();
        simd.vectorize(
            #[inline(always)]
            || {
                let regs = RadixRegs::load(simd, ctx.meta);
                for (idx, &lane_u8) in lanes.iter().enumerate() {
                    let lane = usize::from(lane_u8);
                    let dst_off = idx * rlen;
                    if cp_len > 0 {
                        decode_buf[dst_off..dst_off + cp_len].copy_from_slice(ctx.cp);
                    }
                    let ps = group_off + u32::from(lane_u8) * step_u32;
                    let row = RadixRow {
                        id: u32::try_from(base + lane).expect("row_id < num_rows fits in u32"),
                        span: (ps, ps + step_u32),
                        res_len: res_len_u32,
                    };
                    regs.decode_row(simd, ctx, row, &mut decode_buf[dst_off + cp_len..]);
                }
            },
        );
    }

    /// Single-row direct loop for low-register-pressure clean constant-length radix modes
    /// (`Nibble16` / `SkeletonNibble16Fast`) paired with statically dispatched [`RowPred`]
    /// variants, avoiding 64-row `decode_buf` write+re-read roundtrips.
    #[inline(always)]
    fn scan_radix_const_len_direct_loop<S: fearless_simd::Simd>(
        self,
        ctx: RadixGroupCtx<'_>,
        (cp_len, rlen, step): (usize, usize, usize),
        out: &mut [u64],
        matcher: &mut SimdRowMatcher<'_, S>,
        mut decode_clean: impl FnMut(&[u8], &mut [u8]),
    ) {
        let payload = ctx.radix_view.payload;
        for (g, out_word) in self.groups(out) {
            let mut active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let group_off = ctx.radix_view.group_packed_offset(g);
            let group_has_slop =
                group_off + (PACKED_GROUP_SIZE - 1) * step + SIMD_SLOP <= payload.len();
            let mut bits = 0u64;
            if active == u64::MAX && group_has_slop {
                let mut pstart = group_off;
                for lane in 0..PACKED_GROUP_SIZE {
                    decode_clean(&payload[pstart..], &mut matcher.row_buf[cp_len..]);
                    if matcher.pred.matches(&matcher.row_buf[..rlen]) {
                        bits |= 1u64 << lane;
                    }
                    pstart += step;
                }
            } else if group_has_slop {
                while active != 0 {
                    let lane = active.trailing_zeros() as usize;
                    active &= active - 1;
                    let pstart = group_off + lane * step;
                    decode_clean(&payload[pstart..], &mut matcher.row_buf[cp_len..]);
                    if matcher.pred.matches(&matcher.row_buf[..rlen]) {
                        bits |= 1u64 << lane;
                    }
                }
            } else {
                while active != 0 {
                    let lane = active.trailing_zeros() as usize;
                    active &= active - 1;
                    let pstart = group_off + lane * step;
                    if pstart + SIMD_SLOP <= payload.len() {
                        decode_clean(&payload[pstart..], &mut matcher.row_buf[cp_len..]);
                    } else {
                        let padded = padded_tail_copy::<96>(&payload[pstart..pstart + step]);
                        decode_clean(&padded, &mut matcher.row_buf[cp_len..]);
                    }
                    if matcher.pred.matches(&matcher.row_buf[..rlen]) {
                        bits |= 1u64 << lane;
                    }
                }
            }
            *out_word = bits;
        }
    }

    #[inline(never)]
    fn scan_radix_const_len_direct_nibble16<S: fearless_simd::Simd>(
        self,
        (simd, ctx): (S, RadixGroupCtx<'_>),
        alphabet: &Alphabet16,
        (cp_len, rlen, res_len, step): (usize, usize, usize, usize),
        out: &mut [u64],
        matcher: &mut SimdRowMatcher<'_, S>,
    ) {
        simd.vectorize(
            #[inline(always)]
            || {
                let nibble = NibbleSimdRegisters::load(simd, alphabet);
                self.scan_radix_const_len_direct_loop(
                    ctx,
                    (cp_len, rlen, step),
                    out,
                    matcher,
                    #[inline(always)]
                    |packed, dst| decode_nibble16_simd(simd, packed, res_len, nibble, dst),
                );
            },
        );
    }

    #[inline(never)]
    fn scan_radix_const_len_direct_skeleton_fast<S: fearless_simd::Simd>(
        self,
        (simd, ctx): (S, RadixGroupCtx<'_>),
        (alphabet, skeleton): (&Alphabet16, &SkeletonTemplate),
        (cp_len, rlen, step): (usize, usize, usize),
        out: &mut [u64],
        matcher: &mut SimdRowMatcher<'_, S>,
    ) {
        simd.vectorize(
            #[inline(always)]
            || {
                let nibble = NibbleSimdRegisters::load(simd, alphabet);
                let skel = SkeletonSimdRegisters::load(simd, skeleton);
                self.scan_radix_const_len_direct_loop(
                    ctx,
                    (cp_len, rlen, step),
                    out,
                    matcher,
                    #[inline(always)]
                    |packed, dst| skeleton.decode_fast_simd(simd, packed, nibble, skel, dst),
                );
            },
        );
    }

    #[inline(never)]
    fn scan_radix_const_len_batched<S: fearless_simd::Simd>(
        self,
        (simd, ctx): (S, RadixGroupCtx<'_>),
        (rlen, res_len, step): (usize, usize, usize),
        out: &mut [u64],
        matcher: &mut SimdRowMatcher<'_, S>,
    ) {
        let res_len_u32 = u32::try_from(res_len).expect("res_len < const_len fits u32");
        let step_u32 = u32::try_from(step).expect("packed row step fits u32");
        let batch_cap = (RADIX_BATCH_BYTES_MAX / rlen).clamp(1, PACKED_GROUP_SIZE);
        let buf_need = batch_cap * rlen + SIMD_SLOP;
        if matcher.row_buf.len() < buf_need {
            matcher.row_buf.resize(buf_need, 0);
        }
        let mut lanes = [0u8; PACKED_GROUP_SIZE];
        simd.vectorize(
            #[inline(always)]
            || {
                for (g, out_word) in self.groups(out) {
                    let mut active = self.active_word(g);
                    if active == 0 {
                        continue;
                    }
                    let group_off = u32::try_from(ctx.radix_view.group_packed_offset(g))
                        .expect("group packed offset fits u32");
                    let base = g * PACKED_GROUP_SIZE;
                    let mut bits = 0u64;
                    while active != 0 {
                        let mut count = 0usize;
                        while active != 0 && count < batch_cap {
                            let lane = active.trailing_zeros() as usize;
                            active &= active - 1;
                            lanes[count] =
                                u8::try_from(lane).expect("lane < PACKED_GROUP_SIZE (64)");
                            count += 1;
                        }
                        Self::decode_radix_const_len_batch(
                            simd,
                            ctx,
                            (base, group_off, step_u32, rlen, res_len_u32),
                            &lanes[..count],
                            &mut matcher.row_buf,
                        );
                        for (idx, &lane_u8) in lanes[..count].iter().enumerate() {
                            let start = idx * rlen;
                            if matcher.pred.matches(&matcher.row_buf[start..start + rlen]) {
                                bits |= 1u64 << lane_u8;
                            }
                        }
                    }
                    *out_word = bits;
                }
            },
        );
    }

    #[inline(never)]
    fn try_scan_radix_const_len<S: fearless_simd::Simd>(
        self,
        simd: S,
        ctx: RadixGroupCtx<'_>,
        lens: IndexedPackedU32<'_>,
        out: &mut [u64],
        matcher: &mut SimdRowMatcher<'_, S>,
    ) -> bool {
        if ctx.exceptions.is_some() || !matches!(ctx.validity, PageValidity::AllValid) {
            return false;
        }
        let Some(const_len) = lens.constant_value() else {
            return false;
        };
        let cp_len = ctx.cp.len();
        if (const_len as usize) <= cp_len {
            return false;
        }
        if !matcher.lens.matches(const_len) {
            return true;
        }
        let rlen = const_len as usize;
        let res_len = rlen - cp_len;
        let step = ctx.meta.packed_len_for_clean_row(res_len);
        // Statically dispatched `RowPred` variants (no indirect `blr`) paired with low-register
        // `Nibble16` / `SkeletonNibble16Fast` evaluate directly on one L1-hot row buffer without
        // writing and re-reading 64 rows through `decode_buf`.
        if !matches!(matcher.pred, RowPred::Custom(_)) {
            let prep_row_buf = |row_buf: &mut Vec<u8>| {
                let buf_need = rlen + SIMD_SLOP;
                if row_buf.len() < buf_need {
                    row_buf.resize(buf_need, 0);
                }
                if cp_len > 0 {
                    row_buf[..cp_len].copy_from_slice(ctx.cp);
                }
            };
            match ctx.meta {
                ParsedRadixMeta::Nibble16 { alphabet } => {
                    prep_row_buf(&mut matcher.row_buf);
                    self.scan_radix_const_len_direct_nibble16(
                        (simd, ctx),
                        alphabet,
                        (cp_len, rlen, res_len, step),
                        out,
                        matcher,
                    );
                    return true;
                }
                ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton }
                    if skeleton.variable_len() <= 32 && skeleton.total_len() <= 48 =>
                {
                    prep_row_buf(&mut matcher.row_buf);
                    self.scan_radix_const_len_direct_skeleton_fast(
                        (simd, ctx),
                        (alphabet, skeleton),
                        (cp_len, rlen, step),
                        out,
                        matcher,
                    );
                    return true;
                }
                _ => {}
            }
        }
        self.scan_radix_const_len_batched((simd, ctx), (rlen, res_len, step), out, matcher);
        true
    }

    #[inline(never)]
    fn filter_radix_delta16<S: fearless_simd::Simd>(
        self,
        simd: S,
        ctx: RadixGroupCtx<'_>,
        (lens, plens): (IndexedPackedU32<'_>, IndexedPackedU32<'_>),
        out: &mut [u64],
        matcher: &mut SimdRowMatcher<'_, S>,
    ) {
        simd.vectorize(
            #[inline(always)]
            || {
                let mut rbuf = RadixGroupBuf::new();
                for (g, out_word) in self.groups(out) {
                    let active = self.active_word(g);
                    if active == 0 {
                        continue;
                    }
                    let glen = rbuf.unpack(ctx, g, lens, Some(plens));
                    let base = g * PACKED_GROUP_SIZE;
                    *out_word = matcher.scan_delta16_word::<0>(
                        active,
                        glen,
                        ctx.cp,
                        &rbuf.lens,
                        |lane, dst| {
                            ctx.decode_row_prefix(base + lane, rbuf.spans[lane], dst);
                        },
                    );
                }
            },
        );
    }

    /// Out-of-line batch decoder for variable-length `Direct + Radix` rows so `RadixRegs` never
    /// spills around predicate evaluation.
    #[inline(never)]
    fn decode_radix_var_batch<S: fearless_simd::Simd>(
        simd: S,
        ctx: RadixGroupCtx<'_>,
        base: usize,
        items: &[(u8, u32, (u32, u32))],
        row_offs: &mut [usize; PACKED_GROUP_SIZE],
        decode_buf: &mut Vec<u8>,
    ) {
        let cp_len = ctx.cp.len();
        let cp_len_u32 = u32::try_from(cp_len).expect("prefix len fits in u32");
        let mut total = 0usize;
        for (idx, &(_, rlen_u32, _)) in items.iter().enumerate() {
            row_offs[idx] = total;
            total += rlen_u32 as usize;
        }
        let need = total + SIMD_SLOP;
        if decode_buf.len() < need {
            decode_buf.resize(need, 0);
        }
        simd.vectorize(
            #[inline(always)]
            || {
                let regs = RadixRegs::load(simd, ctx.meta);
                for (idx, &(lane_u8, rlen_u32, span)) in items.iter().enumerate() {
                    let dst_off = row_offs[idx];
                    if cp_len > 0 {
                        decode_buf[dst_off..dst_off + cp_len].copy_from_slice(ctx.cp);
                    }
                    let row = RadixRow {
                        id: u32::try_from(base + usize::from(lane_u8))
                            .expect("row_id < num_rows fits in u32"),
                        span,
                        res_len: rlen_u32 - cp_len_u32,
                    };
                    regs.decode_row(simd, ctx, row, &mut decode_buf[dst_off + cp_len..]);
                }
            },
        );
    }

    #[inline(always)]
    fn flush_radix_var_batch<S: fearless_simd::Simd>(
        simd: S,
        ctx: RadixGroupCtx<'_>,
        base: usize,
        items: &[(u8, u32, (u32, u32))],
        row_offs: &mut [usize; PACKED_GROUP_SIZE],
        matcher: &mut SimdRowMatcher<'_, S>,
    ) -> u64 {
        Self::decode_radix_var_batch(simd, ctx, base, items, row_offs, &mut matcher.row_buf);
        let mut bits = 0u64;
        for (idx, &(lane_u8, item_rlen, _)) in items.iter().enumerate() {
            let s = row_offs[idx];
            if matcher
                .pred
                .matches(&matcher.row_buf[s..s + item_rlen as usize])
            {
                bits |= 1u64 << lane_u8;
            }
        }
        bits
    }

    fn filter_radix<S: fearless_simd::Simd>(
        self,
        simd: S,
        lens: IndexedPackedU32<'_>,
        plens: Option<IndexedPackedU32<'_>>,
        out: &mut [u64],
        matcher: &mut SimdRowMatcher<'_, S>,
    ) -> Result<(), FrseError> {
        self.fp.with_radix_ctx(|ctx| {
            if let Some(plens) = plens {
                self.filter_radix_delta16(simd, ctx, (lens, plens), out, matcher);
                return;
            }
            if self.try_scan_radix_const_len(simd, ctx, lens, out, matcher) {
                return;
            }
            self.filter_radix_var_len(simd, ctx, lens, out, matcher);
        })
    }

    #[inline(never)]
    fn filter_radix_var_len<S: fearless_simd::Simd>(
        self,
        simd: S,
        ctx: RadixGroupCtx<'_>,
        lens: IndexedPackedU32<'_>,
        out: &mut [u64],
        matcher: &mut SimdRowMatcher<'_, S>,
    ) {
        let mut rbuf = RadixGroupBuf::new();
        let mut items = [(0u8, 0u32, (0u32, 0u32)); PACKED_GROUP_SIZE];
        let mut row_offs = [0usize; PACKED_GROUP_SIZE];
        let pref = ctx.cp;
        let cp_len = pref.len();
        simd.vectorize(
            #[inline(always)]
            || {
                for (g, out_word) in self.groups(out) {
                    let mut active = self.active_word(g);
                    if active == 0 {
                        continue;
                    }
                    let _ = rbuf.unpack(ctx, g, lens, None);
                    let base = g * PACKED_GROUP_SIZE;
                    let (mut bits, mut count, mut batch_bytes) = (0u64, 0usize, 0usize);
                    while active != 0 {
                        let lane = active.trailing_zeros() as usize;
                        active &= active - 1;
                        let rlen_u32 = rbuf.lens.rlens[lane];
                        if !matcher.lens.matches(rlen_u32) {
                            continue;
                        }
                        let rlen = rlen_u32 as usize;
                        if rlen == 0 || rlen == cp_len {
                            let slice = if rlen == 0 { b"" } else { pref };
                            if matcher.pred.matches(slice) {
                                bits |= 1u64 << lane;
                            }
                            continue;
                        }
                        if count > 0 && batch_bytes + rlen > RADIX_BATCH_BYTES_MAX {
                            bits |= Self::flush_radix_var_batch(
                                simd,
                                ctx,
                                base,
                                &items[..count],
                                &mut row_offs,
                                matcher,
                            );
                            count = 0;
                            batch_bytes = 0;
                        }
                        items[count] = (
                            u8::try_from(lane).expect("lane < PACKED_GROUP_SIZE (64)"),
                            rlen_u32,
                            rbuf.spans[lane],
                        );
                        count += 1;
                        batch_bytes += rlen;
                    }
                    if count > 0 {
                        bits |= Self::flush_radix_var_batch(
                            simd,
                            ctx,
                            base,
                            &items[..count],
                            &mut row_offs,
                            matcher,
                        );
                    }
                    *out_word = bits;
                }
            },
        );
    }

    #[inline(never)]
    fn eval_delta16_tile_groups<S: fearless_simd::Simd>(
        self,
        (simd, row, next_row, g_range_start): (S, usize, usize, usize),
        (cp, len_range): (&[u8], LenRange),
        (tile_rlens, tile_plens, suf_scratch): (&[u32], &[u32], &[u8]),
        (row_buf, out): (&mut Vec<u8>, &mut [u64]),
        pred: &mut RowPred<'_, S>,
    ) {
        simd.vectorize(
            #[inline(always)]
            || {
                let cp_len_u32 = crate::util::narrow(cp.len());
                let g_start = row / PACKED_GROUP_SIZE;
                let g_end = next_row.div_ceil(PACKED_GROUP_SIZE);
                let tile_len = next_row - row;
                let mut suf_off = 0usize;
                for cur_g in g_start..g_end {
                    let base = (cur_g - g_start) * PACKED_GROUP_SIZE;
                    let glen = (tile_len - base).min(PACKED_GROUP_SIZE);
                    let active = self.active_word(cur_g);
                    if active == 0 {
                        suf_off += delta16_slice_suffix_bytes(
                            &tile_rlens[base..base + glen],
                            &tile_plens[base..base + glen],
                            cp_len_u32,
                        );
                        continue;
                    }
                    let mut bits = 0u64;
                    let mut q_start = 0usize;
                    while q_start < glen {
                        let q_len = (glen - q_start).min(DELTA16_GROUP_SIZE);
                        let q_active = u16::try_from((active >> q_start) & ((1u64 << q_len) - 1))
                            .expect("q_len <= DELTA16_GROUP_SIZE (16) fits in u16");
                        let lo = base + q_start;
                        let hi = lo + q_len;
                        let (q_bits, consumed) = eval_delta16_tile_quarter(
                            (q_active, cp, len_range),
                            (
                                &tile_rlens[lo..hi],
                                &tile_plens[lo..hi],
                                &suf_scratch[suf_off..],
                            ),
                            row_buf,
                            pred,
                        );
                        bits |= u64::from(q_bits) << q_start;
                        suf_off += consumed;
                        q_start += DELTA16_GROUP_SIZE;
                    }
                    out[cur_g - g_range_start] = bits;
                }
            },
        );
    }

    /// Dense-scan L2-tiled 2-half SIMD suffix decode + in-place L1 chaining for `Delta16 + Symbol`.
    pub(super) fn filter_delta16_symbol_tiled_in_place_simd<S: fearless_simd::Simd>(
        self,
        simd: S,
        (symbol_table, payload): (SectionSpan, SectionSpan),
        (plens, len_range): (IndexedPackedU32<'_>, LenRange),
        out: &mut [u64],
        pred: &mut RowPred<'_, S>,
    ) -> Result<(), FrseError> {
        let lens = self.fp.row_lens()?;
        let sym_view = self.fp.symbol_view(payload)?;
        let cp = self.fp.const_prefix();
        let cp_len_u32 = self.fp.cp_len();
        let num_rows = self.fp.num_rows() as usize;
        let g_range = self.scope.group_range();
        let row_end = (g_range.end * PACKED_GROUP_SIZE).min(num_rows);
        self.fp.with_symbol_table(symbol_table, |table| {
            let (mut tile_rlens, mut tile_plens) = (Vec::new(), Vec::new());
            let (mut suf_scratch, mut row_buf) = (Vec::new(), Vec::new());
            let mut row = g_range.start * PACKED_GROUP_SIZE;
            while row < row_end {
                let (next_row, tile_suf) = unpack_delta16_tile_meta(
                    lens,
                    plens,
                    cp_len_u32,
                    row..row_end,
                    &mut tile_rlens,
                    &mut tile_plens,
                );
                if tile_suf > 0 {
                    let need = tile_suf + SIMD_SLOP;
                    if suf_scratch.len() < need {
                        suf_scratch.resize(need, 0);
                    }
                    decode_delta16_symbol_tile(
                        simd,
                        table,
                        sym_view,
                        row..next_row,
                        (&tile_rlens, &tile_plens, cp_len_u32),
                        &mut suf_scratch[..need],
                    );
                }
                self.eval_delta16_tile_groups(
                    (simd, row, next_row, g_range.start),
                    (cp, len_range),
                    (&tile_rlens, &tile_plens, &suf_scratch[..tile_suf]),
                    (&mut row_buf, out),
                    pred,
                );
                row = next_row;
            }
        });
        Ok(())
    }

    #[inline(always)]
    fn eval_direct_symbol_body_tile<P: FnMut(&[u8]) -> bool>(
        self,
        (g, g_end, g_range_start): (usize, usize, usize),
        (tile_blens, body_buf, min_body_len): (&[usize], &[u8], usize),
        out: &mut [u64],
        pred: &mut P,
    ) {
        let mut pos = 0usize;
        for cur_g in g..g_end {
            let base = (cur_g - g) * PACKED_GROUP_SIZE;
            let glen = (tile_blens.len() - base).min(PACKED_GROUP_SIZE);
            let active = self.active_word(cur_g);
            if active == 0 {
                pos += tile_blens[base..base + glen].iter().sum::<usize>();
                continue;
            }
            let mut bits = 0u64;
            for (lane, &blen) in tile_blens[base..base + glen].iter().enumerate() {
                if ((active >> lane) & 1) != 0
                    && blen >= min_body_len
                    && pred(&body_buf[pos..pos + blen])
                {
                    bits |= 1u64 << lane;
                }
                pos += blen;
            }
            out[cur_g - g_range_start] = bits;
        }
    }

    /// Plan one L1D byte-budgeted (`<= SYMBOL_SCRATCH_TILE_BYTES_MAX`, `1..=16` groups) body tile.
    #[inline]
    fn plan_direct_symbol_body_tile(
        lens: IndexedPackedU32<'_>,
        cp_len_u32: u32,
        (g, g_cap): (usize, usize),
        tile_blens: &mut Vec<usize>,
    ) -> (usize, usize) {
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut group_blens = [0usize; PACKED_GROUP_SIZE];
        tile_blens.clear();
        let mut total_body = 0usize;
        let mut g_end = g;
        while g_end < g_cap {
            let glen = lens.unpack_group(g_end, &mut rlen_buf);
            let mut group_body = 0usize;
            for (dst_blen, &rlen) in group_blens[..glen].iter_mut().zip(&rlen_buf[..glen]) {
                let blen = if rlen > cp_len_u32 {
                    (rlen - cp_len_u32) as usize
                } else {
                    0
                };
                *dst_blen = blen;
                group_body += blen;
            }
            if g_end > g && total_body + group_body > SYMBOL_SCRATCH_TILE_BYTES_MAX {
                break;
            }
            tile_blens.extend_from_slice(&group_blens[..glen]);
            total_body += group_body;
            g_end += 1;
            if total_body >= SYMBOL_SCRATCH_TILE_BYTES_MAX {
                break;
            }
        }
        (g_end, total_body)
    }

    /// Dense-scan L1D-tiled 2-half SIMD body-only decode for `Direct + Symbol` (skips copying
    /// `const_prefix` when the predicate depends only on the variable body).
    #[inline(always)]
    pub(super) fn filter_direct_symbol_body_tiled<
        S: fearless_simd::Simd,
        P: FnMut(&[u8]) -> bool,
    >(
        self,
        simd: S,
        (symbol_table, payload): (SectionSpan, SectionSpan),
        min_body_len: usize,
        out: &mut [u64],
        mut pred: P,
    ) -> Result<(), FrseError> {
        const TILE_GROUPS_MAX: usize = 16;
        let lens = self.fp.row_lens()?;
        let sym_view = self.fp.symbol_view(payload)?;
        let cp_len_u32 = self.fp.cp_len();
        let num_rows = self.fp.num_rows() as usize;
        let g_range = self.scope.group_range();
        self.fp.with_symbol_table(symbol_table, |table| {
            let mut tile_blens = Vec::with_capacity(TILE_GROUPS_MAX * PACKED_GROUP_SIZE);
            let mut body_buf = Vec::new();
            let mut g = g_range.start;
            while g < g_range.end {
                let g_cap = (g + TILE_GROUPS_MAX).min(g_range.end);
                let tile_row_start = g * PACKED_GROUP_SIZE;
                let (g_end, total_body) = Self::plan_direct_symbol_body_tile(
                    lens,
                    cp_len_u32,
                    (g, g_cap),
                    &mut tile_blens,
                );
                let tile_row_end = (g_end * PACKED_GROUP_SIZE).min(num_rows);
                if total_body > 0 {
                    let need = total_body + SIMD_SLOP;
                    if body_buf.len() < need {
                        body_buf.resize(need, 0);
                    }
                    let n = tile_row_end - tile_row_start;
                    let midpoint = (total_body >= SYMBOL_2H_MIN_BYTES && n >= PACKED_GROUP_SIZE)
                        .then(|| {
                            let mid_row = n / 2;
                            let mid_byte: usize = tile_blens[..mid_row].iter().sum();
                            (mid_byte >= 128 && total_body - mid_byte >= 128)
                                .then_some((mid_row, mid_byte))
                        })
                        .flatten();
                    decode_symbol_2h_or_span(
                        simd,
                        table,
                        sym_view,
                        tile_row_start..tile_row_end,
                        &mut body_buf[..need],
                        midpoint,
                    );
                }
                self.eval_direct_symbol_body_tile(
                    (g, g_end, g_range.start),
                    (&tile_blens, &body_buf, min_body_len),
                    out,
                    &mut pred,
                );
                g = g_end;
            }
        });
        Ok(())
    }

    #[inline]
    pub(super) fn should_use_tiled_symbol_scan(self) -> bool {
        let num_rows = self.fp.num_rows() as usize;
        self.scope.selection_mask.is_none()
            && self.group_count() >= 4
            && num_rows > 0
            && (self.fp.layout.header.total_raw_bytes as usize) <= num_rows.saturating_mul(512)
    }
}

#[inline(always)]
fn eval_probe_bound(
    pref: &[u8],
    full_len: usize,
    bound: Bound<&[u8]>,
    is_lower: bool,
) -> Option<bool> {
    let (b, incl) = match bound {
        Bound::Unbounded => return Some(true),
        Bound::Included(b) => (b, true),
        Bound::Excluded(b) => (b, false),
    };
    let m = pref.len().min(b.len());
    let ord = match pref[..m].cmp(&b[..m]) {
        Ordering::Equal if pref.len() < b.len() && pref.len() < full_len => return None,
        Ordering::Equal => full_len.cmp(&b.len()),
        other => other,
    };
    Some(if is_lower {
        if incl {
            ord != Ordering::Less
        } else {
            ord == Ordering::Greater
        }
    } else if incl {
        ord != Ordering::Greater
    } else {
        ord == Ordering::Less
    })
}

/// Evaluate one 16-row `Delta16` quarter from pre-decoded `suf_scratch` by chaining `row_buf`
/// in-place in L1 cache, returning `(quarter_bits, consumed_suffix_bytes)`.
#[inline]
fn eval_delta16_tile_quarter<P: RowPredicate>(
    (q_active, cp, len_range): (u16, &[u8], LenRange),
    (rlens, plens, suf_bytes): (&[u32], &[u32], &[u8]),
    row_buf: &mut Vec<u8>,
    pred: &mut P,
) -> (u16, usize) {
    let cp_len = cp.len();
    let cp_len_u32 = crate::util::narrow(cp_len);
    let q_cand = if len_range.is_any() || q_active == 0 {
        q_active
    } else {
        let mut mask = q_active;
        let mut cand = 0u16;
        while mask != 0 {
            let off = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if len_range.matches(rlens[off]) {
                cand |= 1u16 << off;
            }
        }
        cand
    };
    if q_cand == 0 {
        return (0, delta16_slice_suffix_bytes(rlens, plens, cp_len_u32));
    }
    let last_off = (u16::BITS - 1 - q_cand.leading_zeros()) as usize;
    if row_buf.len() < cp_len {
        row_buf.resize(cp_len, 0);
    }
    if cp_len > 0 {
        row_buf[..cp_len].copy_from_slice(cp);
    }
    let mut suf_off = 0usize;
    let mut bits = 0u16;
    for off in 0..=last_off {
        let rlen = rlens[off] as usize;
        let is_cand = ((q_cand >> off) & 1) != 0;
        if rlen == 0 {
            if is_cand && pred.matches(b"") {
                bits |= 1u16 << off;
            }
            continue;
        }
        if rlen == cp_len {
            if is_cand && pred.matches(cp) {
                bits |= 1u16 << off;
            }
            continue;
        }
        let keep = cp_len + plens[off] as usize;
        let res_len = rlen - keep;
        if row_buf.len() < rlen {
            row_buf.resize(rlen, 0);
        }
        row_buf[keep..rlen].copy_from_slice(&suf_bytes[suf_off..suf_off + res_len]);
        suf_off += res_len;
        if is_cand && pred.matches(&row_buf[..rlen]) {
            bits |= 1u16 << off;
        }
    }
    if last_off + 1 < rlens.len() {
        suf_off +=
            delta16_slice_suffix_bytes(&rlens[last_off + 1..], &plens[last_off + 1..], cp_len_u32);
    }
    (bits, suf_off)
}
