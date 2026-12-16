use std::cmp::Ordering;
use std::ops::Bound;

use fearless_simd::{Level, dispatch};

use super::super::decode::{
    RadixRegs, RadixRow, decode_delta16_symbol_tile, decode_symbol_4q_or_span,
    delta16_slice_suffix_bytes, unpack_delta16_tile_meta,
};
use super::super::{GroupLens, RadixGroupBuf, decode_radix_row_prefix};
use super::{FramedScan, bytes_eq, filter_active_by_len_range};
use crate::codecs::row_lz::{decode_row_lz, decode_row_lz_prefix};
use crate::codecs::symbol::{PHRASE_LEN_MAX, SymbolTable};
use crate::errors::FrseError;
use crate::page::DELTA16_GROUP_SIZE;
use crate::page::layout::{ResidualLayout, SectionSpan};
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::wire::PACKED_GROUP_SIZE;

// ================================================================================================
// General Framed row scanner (`Direct` and in-place-chaining `Delta16`)
// ================================================================================================

#[derive(Clone, Copy)]
pub(super) struct LenRange {
    pub(super) min: u32,
    pub(super) max_incl: u32,
}

impl LenRange {
    pub(super) const ANY: Self = Self {
        min: 0,
        max_incl: u32::MAX,
    };

    #[inline(always)]
    pub(super) const fn exact(len: u32) -> Self {
        Self {
            min: len,
            max_incl: len,
        }
    }

    #[inline(always)]
    pub(super) fn at_least(min: usize) -> Option<Self> {
        Some(Self {
            min: u32::try_from(min).ok()?,
            max_incl: u32::MAX,
        })
    }

    #[inline(always)]
    pub(super) fn between(min: usize, max_incl: usize) -> Option<Self> {
        let min = u32::try_from(min).ok()?;
        let max_incl = u32::try_from(max_incl).unwrap_or(u32::MAX);
        (min <= max_incl).then_some(Self { min, max_incl })
    }

    #[inline(always)]
    pub(super) const fn is_any(self) -> bool {
        self.min == 0 && self.max_incl == u32::MAX
    }

    #[inline(always)]
    pub(super) const fn matches(self, rlen: u32) -> bool {
        rlen >= self.min && rlen <= self.max_incl
    }
}

pub(super) struct RowMatcher<P> {
    lens: LenRange,
    row_buf: Vec<u8>,
    pred: P,
}

impl<P: FnMut(&[u8]) -> bool> RowMatcher<P> {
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
    /// candidate lane of each active quarter.
    #[inline]
    pub(super) fn scan_delta16_word(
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
            self.row_buf.clear();
            self.row_buf.extend_from_slice(cp);
            for off in 0..=last_off {
                let lane = q_start + off;
                let rlen = gbuf.rlens[lane] as usize;
                if rlen == 0 {
                    if ((q_cand >> off) & 1) != 0 && (self.pred)(b"") {
                        bits |= 1u64 << lane;
                    }
                    continue;
                }
                if rlen == cp_len {
                    if ((q_cand >> off) & 1) != 0 && (self.pred)(cp) {
                        bits |= 1u64 << lane;
                    }
                    continue;
                }
                let keep = cp_len + gbuf.plens[lane] as usize;
                self.row_buf.truncate(keep);
                if rlen > keep {
                    self.row_buf.resize(rlen, 0);
                    decode_suffix(lane, &mut self.row_buf[keep..rlen]);
                }
                if ((q_cand >> off) & 1) != 0 && (self.pred)(self.row_buf.as_slice()) {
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
                (self.pred)(b"")
            } else {
                let pref = row_prefix(lane);
                if rlen == pref.len() {
                    (self.pred)(pref)
                } else {
                    self.row_buf.resize(rlen, 0);
                    if !pref.is_empty() {
                        self.row_buf[..pref.len()].copy_from_slice(pref);
                    }
                    decode_tail(lane, &mut self.row_buf[pref.len()..rlen]);
                    (self.pred)(&self.row_buf[..rlen])
                }
            };
            if matched {
                bits |= 1u64 << lane;
            }
        }
        bits
    }

    /// Fast padded `Direct + Symbol` scan using `decode_random_access_tokens::<false>` (16B
    /// unrolled wild copies with `PHRASE_LEN_MAX` scratch headroom and one-time `cp` copy).
    #[inline]
    fn scan_direct_symbol_word(
        &mut self,
        mut active: u64,
        rlens: &[u32; PACKED_GROUP_SIZE],
        cp: &[u8],
        (table, stream): (&SymbolTable, &[u8]),
        tok_offs: &[usize; PACKED_GROUP_SIZE + 1],
    ) -> u64 {
        let pad = usize::from(PHRASE_LEN_MAX);
        if !cp.is_empty() {
            if self.row_buf.len() < cp.len() + pad {
                self.row_buf.resize(cp.len() + pad, 0);
            }
            self.row_buf[..cp.len()].copy_from_slice(cp);
        }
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
                (self.pred)(b"")
            } else if rlen == cp.len() {
                (self.pred)(cp)
            } else {
                if self.row_buf.len() < rlen + pad {
                    self.row_buf.resize(rlen + pad, 0);
                    if !cp.is_empty() {
                        self.row_buf[..cp.len()].copy_from_slice(cp);
                    }
                }
                let _ = table.decode_random_access_tokens::<false>(
                    stream,
                    tok_offs[lane]..tok_offs[lane + 1],
                    &mut self.row_buf[cp.len()..rlen + pad],
                );
                (self.pred)(&self.row_buf[..rlen])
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
                    if (self.pred)(&raw[offs[lane]..offs[lane + 1]]) {
                        bits |= 1u64 << lane;
                    }
                }
            } else {
                for lane in 0..PACKED_GROUP_SIZE {
                    if self.lens.matches(rlens[lane])
                        && (self.pred)(&raw[offs[lane]..offs[lane + 1]])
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
            if self.lens.matches(rlens[lane]) && (self.pred)(&raw[offs[lane]..offs[lane + 1]]) {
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
        pred: impl FnMut(&[u8]) -> bool,
    ) -> Result<(), FrseError> {
        let lens = self.fp.row_lens()?;
        let plens = self.fp.delta16_prefix_lens()?;
        let mut matcher = RowMatcher::new(len_range, pred);
        match self.fp.layout.residuals {
            ResidualLayout::Empty => {
                if matcher.lens.matches(0) && (matcher.pred)(b"") {
                    self.fill_all_active(out);
                }
                Ok(())
            }
            ResidualLayout::Raw { payload } => {
                self.filter_raw(lens, plens, payload, out, &mut matcher)
            }
            ResidualLayout::Symbol {
                symbol_table,
                payload,
            } => self.filter_symbol(lens, plens, (symbol_table, payload), out, &mut matcher),
            ResidualLayout::Radix { .. } => self.filter_radix(lens, plens, out, &mut matcher),
            ResidualLayout::RowLz { payload } => {
                self.filter_row_lz(lens, plens, payload, out, &mut matcher)
            }
        }
    }

    fn filter_symbol<P: FnMut(&[u8]) -> bool>(
        self,
        lens: IndexedPackedU32<'_>,
        plens: Option<IndexedPackedU32<'_>>,
        (symbol_table, payload): (SectionSpan, SectionSpan),
        out: &mut [u64],
        matcher: &mut RowMatcher<P>,
    ) -> Result<(), FrseError> {
        if let Some(plens) = plens
            && self.should_use_tiled_symbol_scan()
        {
            return self.filter_delta16_symbol_tiled_in_place(
                (symbol_table, payload),
                plens,
                matcher.lens,
                out,
                &mut matcher.pred,
            );
        }
        let sym_view = self.fp.symbol_view(payload)?;
        let cp = self.fp.const_prefix();
        self.fp.with_symbol_table(symbol_table, |table| {
            let mut gbuf = GroupLens::new();
            let mut tok_offs = [0usize; PACKED_GROUP_SIZE + 1];
            for (g, out_word) in self.groups(out) {
                let active = self.active_word(g);
                if active == 0 {
                    continue;
                }
                let glen = gbuf.unpack(g, lens, plens);
                let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offs);
                *out_word = if plens.is_some() {
                    matcher.scan_delta16_word(active, glen, cp, &gbuf, |lane, dst| {
                        let _ = table.decode_random_access_tokens::<true>(
                            sym_view.stream,
                            tok_offs[lane]..tok_offs[lane + 1],
                            dst,
                        );
                    })
                } else {
                    matcher.scan_direct_symbol_word(
                        active,
                        &gbuf.rlens,
                        cp,
                        (table, sym_view.stream),
                        &tok_offs,
                    )
                };
            }
        });
        Ok(())
    }

    fn filter_row_lz<P: FnMut(&[u8]) -> bool>(
        self,
        lens: IndexedPackedU32<'_>,
        plens: Option<IndexedPackedU32<'_>>,
        payload: SectionSpan,
        out: &mut [u64],
        matcher: &mut RowMatcher<P>,
    ) -> Result<(), FrseError> {
        let lz_view = self.fp.row_lz_view(payload)?;
        let cp = self.fp.const_prefix();
        let mut gbuf = GroupLens::new();
        let mut clen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut comp_offs = [0usize; PACKED_GROUP_SIZE + 1];
        for (g, out_word) in self.groups(out) {
            let active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let glen = gbuf.unpack(g, lens, plens);
            let _ = lz_view.comp_lens.unpack_group(g, &mut clen_buf);
            comp_offs[0] = lz_view.comp_lens.group_cum(g) as usize;
            for i in 0..glen {
                comp_offs[i + 1] = comp_offs[i] + clen_buf[i] as usize;
            }
            *out_word = if plens.is_some() {
                matcher.scan_delta16_word(active, glen, cp, &gbuf, |lane, dst| {
                    decode_row_lz(
                        lz_view.dict,
                        &lz_view.stream[comp_offs[lane]..comp_offs[lane + 1]],
                        dst,
                    );
                })
            } else {
                matcher.scan_direct_word(
                    active,
                    &gbuf.rlens,
                    |_| cp,
                    |lane, dst| {
                        decode_row_lz(
                            lz_view.dict,
                            &lz_view.stream[comp_offs[lane]..comp_offs[lane + 1]],
                            dst,
                        );
                    },
                )
            };
        }
        Ok(())
    }

    pub(super) fn scan_direct_row_lz_groups(
        self,
        payload: SectionSpan,
        len_range: LenRange,
        out: &mut [u64],
        mut eval_row: impl FnMut(&[u8], &[u8], u32) -> bool,
    ) -> Result<(), FrseError> {
        let lens = self.fp.row_lens()?;
        let lz_view = self.fp.row_lz_view(payload)?;
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut clen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut comp_offs = [0usize; PACKED_GROUP_SIZE + 1];
        for (g, out_word) in self.groups(out) {
            let active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let glen = lens.unpack_group(g, &mut rlen_buf);
            let mut active = filter_active_by_len_range(active, &rlen_buf, len_range);
            if active == 0 {
                continue;
            }
            let _ = lz_view.comp_lens.unpack_group(g, &mut clen_buf);
            comp_offs[0] = lz_view.comp_lens.group_cum(g) as usize;
            for i in 0..glen {
                comp_offs[i + 1] = comp_offs[i] + clen_buf[i] as usize;
            }
            let mut bits = 0u64;
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                let comp = &lz_view.stream[comp_offs[lane]..comp_offs[lane + 1]];
                if eval_row(lz_view.dict, comp, rlen_buf[lane]) {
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
            |dict, comp, _| {
                let _ = decode_row_lz_prefix(dict, comp, &mut prefix_buf[..probe_len]);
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
                full_buf.resize(body_needle.len(), 0);
                decode_row_lz(dict, comp, &mut full_buf);
                bytes_eq(&full_buf, body_needle, ignore_ascii_case)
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
            |dict, comp, _| {
                let _ = decode_row_lz_prefix(dict, comp, &mut probe_buf[..probe_len]);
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
                full_buf.resize(body_prefix.len(), 0);
                let _ = decode_row_lz_prefix(dict, comp, &mut full_buf);
                bytes_eq(&full_buf, body_prefix, ignore_ascii_case)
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
        self.scan_direct_row_lz_groups(payload, LenRange::ANY, out, |dict, comp, rlen| {
            if rlen == 0 {
                return empty_matches;
            }
            if cp_len > 0 && rlen == cp_len {
                return exact_cp_matches;
            }
            let body_len = (rlen - cp_len) as usize;
            let probe = max_need.min(body_len).min(probe_buf.len());
            let _ = decode_row_lz_prefix(dict, comp, &mut probe_buf[..probe]);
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
            full_buf.resize(want, 0);
            if want == body_len {
                decode_row_lz(dict, comp, &mut full_buf);
            } else {
                let _ = decode_row_lz_prefix(dict, comp, &mut full_buf);
            }
            let lo_ok = lo_res.unwrap_or_else(|| {
                eval_probe_bound(&full_buf, body_len, body_lower, true)
                    .expect("full prefix decides lo")
            });
            lo_ok
                && hi_res.unwrap_or_else(|| {
                    eval_probe_bound(&full_buf, body_len, body_upper, false)
                        .expect("full prefix decides hi")
                })
        })
    }

    fn filter_raw<P: FnMut(&[u8]) -> bool>(
        self,
        lens: IndexedPackedU32<'_>,
        plens: Option<IndexedPackedU32<'_>>,
        payload: SectionSpan,
        out: &mut [u64],
        matcher: &mut RowMatcher<P>,
    ) -> Result<(), FrseError> {
        let raw_view = self.fp.raw_view(payload)?;
        let cp = self.fp.const_prefix();
        if plens.is_none()
            && cp.is_empty()
            && let Some(const_len) = lens.constant_value()
        {
            if !matcher.lens.matches(const_len) {
                return Ok(());
            }
            let step = const_len as usize;
            let data = raw_view.data;
            for (g, out_word) in self.groups(out) {
                let mut active = self.active_word(g);
                if active == 0 {
                    continue;
                }
                let base = g * PACKED_GROUP_SIZE * step;
                let mut bits = 0u64;
                if active == u64::MAX {
                    for lane in 0..PACKED_GROUP_SIZE {
                        let s = base + lane * step;
                        if (matcher.pred)(&data[s..s + step]) {
                            bits |= 1u64 << lane;
                        }
                    }
                } else {
                    while active != 0 {
                        let lane = active.trailing_zeros() as usize;
                        active &= active - 1;
                        let s = base + lane * step;
                        if (matcher.pred)(&data[s..s + step]) {
                            bits |= 1u64 << lane;
                        }
                    }
                }
                *out_word = bits;
            }
            return Ok(());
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
                matcher.scan_delta16_word(active, glen, cp, &gbuf, |lane, dst| {
                    dst.copy_from_slice(&raw_view.data[offs[lane]..offs[lane + 1]]);
                })
            } else if cp.is_empty() {
                matcher.scan_direct_raw_nocp(active, &gbuf.rlens, raw_view.data, &offs)
            } else {
                matcher.scan_direct_word(
                    active,
                    &gbuf.rlens,
                    |_| cp,
                    |lane, dst| dst.copy_from_slice(&raw_view.data[offs[lane]..offs[lane + 1]]),
                )
            };
        }
        Ok(())
    }

    fn filter_radix<P: FnMut(&[u8]) -> bool>(
        self,
        lens: IndexedPackedU32<'_>,
        plens: Option<IndexedPackedU32<'_>>,
        out: &mut [u64],
        matcher: &mut RowMatcher<P>,
    ) -> Result<(), FrseError> {
        self.fp.with_radix_ctx(|ctx| {
            let mut rbuf = RadixGroupBuf::new();
            if plens.is_some() {
                for (g, out_word) in self.groups(out) {
                    let active = self.active_word(g);
                    if active == 0 {
                        continue;
                    }
                    let glen = rbuf.unpack(ctx, g, lens, plens);
                    let base = g * PACKED_GROUP_SIZE;
                    *out_word =
                        matcher.scan_delta16_word(active, glen, ctx.cp, &rbuf.lens, |lane, dst| {
                            decode_radix_row_prefix(ctx, base + lane, rbuf.spans[lane], dst);
                        });
                }
                return;
            }
            dispatch!(Level::new(), simd => {
                let regs = RadixRegs::load(simd, ctx.meta);
                for (g, out_word) in self.groups(out) {
                    let mut active = self.active_word(g);
                    if active == 0 {
                        continue;
                    }
                    let _ = rbuf.unpack(ctx, g, lens, None);
                    let base = g * PACKED_GROUP_SIZE;
                    let mut bits = 0u64;
                    while active != 0 {
                        let lane = active.trailing_zeros() as usize;
                        active &= active - 1;
                        let rlen_u32 = rbuf.lens.rlens[lane];
                        if !matcher.lens.matches(rlen_u32) {
                            continue;
                        }
                        let rlen = rlen_u32 as usize;
                        let matched = if rlen == 0 {
                            (matcher.pred)(b"")
                        } else {
                            let pref = ctx.row_prefix(rbuf.ids[lane] as usize);
                            if rlen == pref.len() {
                                (matcher.pred)(pref)
                            } else {
                                if matcher.row_buf.len() < rlen + 64 {
                                    matcher.row_buf.resize(rlen + 64, 0);
                                }
                                if !pref.is_empty() {
                                    matcher.row_buf[..pref.len()].copy_from_slice(pref);
                                }
                                let row = RadixRow {
                                    id: u32::try_from(base + lane)
                                        .expect("row_id < num_rows fits in u32"),
                                    span: rbuf.spans[lane],
                                    res_len: rlen_u32 - u32::try_from(pref.len())
                                        .expect("prefix len fits in u32"),
                                };
                                regs.decode_row(simd, ctx, row, &mut matcher.row_buf[pref.len()..]);
                                (matcher.pred)(&matcher.row_buf[..rlen])
                            }
                        };
                        if matched {
                            bits |= 1u64 << lane;
                        }
                    }
                    *out_word = bits;
                }
            });
        })
    }

    fn eval_delta16_tile_groups<P: FnMut(&[u8]) -> bool>(
        self,
        (row, next_row, g_range_start): (usize, usize, usize),
        (cp, len_range): (&[u8], LenRange),
        (tile_rlens, tile_plens, suf_scratch): (&[u32], &[u32], &[u8]),
        (row_buf, out): (&mut Vec<u8>, &mut [u64]),
        pred: &mut P,
    ) {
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
    }

    /// Dense-scan L2-tiled 4-quarter SIMD suffix decode + in-place L1 chaining for `Delta16 + Symbol`.
    pub(super) fn filter_delta16_symbol_tiled_in_place<P: FnMut(&[u8]) -> bool>(
        self,
        (symbol_table, payload): (SectionSpan, SectionSpan),
        plens: IndexedPackedU32<'_>,
        len_range: LenRange,
        out: &mut [u64],
        mut pred: P,
    ) -> Result<(), FrseError> {
        let lens = self.fp.row_lens()?;
        let sym_view = self.fp.symbol_view(payload)?;
        let cp = self.fp.const_prefix();
        let cp_len_u32 = self.fp.cp_len();
        let num_rows = self.fp.num_rows() as usize;
        let g_range = self.scope.group_range();
        let row_end = (g_range.end * PACKED_GROUP_SIZE).min(num_rows);
        self.fp.with_symbol_table(symbol_table, |table| {
            dispatch!(Level::new(), simd => {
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
                    if suf_scratch.len() < tile_suf {
                        suf_scratch.resize(tile_suf, 0);
                    }
                    decode_delta16_symbol_tile(
                        simd,
                        table,
                        sym_view,
                        row..next_row,
                        (&tile_rlens, &tile_plens, cp_len_u32),
                        &mut suf_scratch[..tile_suf],
                    );
                    self.eval_delta16_tile_groups(
                        (row, next_row, g_range.start),
                        (cp, len_range),
                        (&tile_rlens, &tile_plens, &suf_scratch[..tile_suf]),
                        (&mut row_buf, out),
                        &mut pred,
                    );
                    row = next_row;
                }
            });
        });
        Ok(())
    }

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

    /// Dense-scan L2-tiled 4-quarter SIMD body-only decode for `Direct + Symbol` (skips copying
    /// `const_prefix` when the predicate depends only on the variable body).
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
        const TILE_GROUPS: usize = 16;
        let lens = self.fp.row_lens()?;
        let sym_view = self.fp.symbol_view(payload)?;
        let cp_len_u32 = self.fp.cp_len();
        let num_rows = self.fp.num_rows() as usize;
        let g_range = self.scope.group_range();
        self.fp.with_symbol_table(symbol_table, |table| {
            let mut tile_blens = Vec::with_capacity(TILE_GROUPS * PACKED_GROUP_SIZE);
            let mut body_buf = Vec::new();
            let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
            let mut g = g_range.start;
            while g < g_range.end {
                let g_end = (g + TILE_GROUPS).min(g_range.end);
                let tile_row_start = g * PACKED_GROUP_SIZE;
                let tile_row_end = (g_end * PACKED_GROUP_SIZE).min(num_rows);
                tile_blens.clear();
                let mut total_body = 0usize;
                for cur_g in g..g_end {
                    let glen = lens.unpack_group(cur_g, &mut rlen_buf);
                    for &rlen in &rlen_buf[..glen] {
                        let blen = if rlen > cp_len_u32 {
                            (rlen - cp_len_u32) as usize
                        } else {
                            0
                        };
                        tile_blens.push(blen);
                        total_body += blen;
                    }
                }
                if body_buf.len() < total_body {
                    body_buf.resize(total_body, 0);
                }
                decode_symbol_4q_or_span(
                    simd,
                    table,
                    sym_view,
                    tile_row_start..tile_row_end,
                    &mut body_buf[..total_body],
                    |n| {
                        (n >= PACKED_GROUP_SIZE).then(|| {
                            let (q1, q2, q3) = (n / 4, n / 2, (n * 3) / 4);
                            let s0: usize = tile_blens[..q1].iter().sum();
                            let s1: usize = tile_blens[q1..q2].iter().sum();
                            let s2: usize = tile_blens[q2..q3].iter().sum();
                            ([q1, q2, q3], [s0, s1, s2])
                        })
                    },
                );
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
fn eval_delta16_tile_quarter<P: FnMut(&[u8]) -> bool>(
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
            if is_cand && pred(b"") {
                bits |= 1u16 << off;
            }
            continue;
        }
        if rlen == cp_len {
            if is_cand && pred(cp) {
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
        if is_cand && pred(&row_buf[..rlen]) {
            bits |= 1u16 << off;
        }
    }
    if last_off + 1 < rlens.len() {
        suf_off +=
            delta16_slice_suffix_bytes(&rlens[last_off + 1..], &plens[last_off + 1..], cp_len_u32);
    }
    (bits, suf_off)
}
