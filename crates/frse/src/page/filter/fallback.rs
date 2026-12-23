use std::cell::Cell;
use std::cmp::Ordering;
use std::ops::{Bound, Range};

use fearless_simd::{Simd, dispatch};

use super::scan::{FramedScan, LenRange, bytes_eq, unpack_group_and_filter_len};
use crate::codecs::row_lz::{ROW_LZ_DECODE_PAD, RowLzPayloadView};
use crate::codecs::symbol::{PHRASE_LEN_MAX, SymbolTable};
use crate::errors::FrseError;
use crate::page::decode::{
    FramedTileScratch, RangeOut, decode_framed_range_with_scratch, decode_indices_framed,
    scan_clean_direct_radix_const_len,
};
use crate::page::layout::{DELTA16_GROUP_SIZE, ResidualLayout, SectionSpan};
use crate::page::repr::{GroupLens, PageValidity, RawPayloadView, SymbolPayloadView};
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::slop::{SIMD_SLOP, simd_level};
use crate::util::wire::PACKED_GROUP_SIZE;
use crate::util::{narrow, shrink_if_oversized};

// ================================================================================================
// Unified decoded-row fallback (`Direct + Raw` zero-copy, `Direct + RowLz` L1d row-wise,
// L1/L2-tiled range + sparse gather)
// ================================================================================================

/// Maximum decoded bytes per dense tile or sparse gather batch (`64 KiB` stays L1d/L2-resident
/// alongside SIMD scanners while halving per-tile dispatch overhead vs 32 KiB).
const FILTER_TILE_BYTES_MAX: usize = 64 * 1024;
const FILTER_TILE_GROUPS_MAX: usize = 8;
const SPARSE_BATCH_ROWS_MAX: usize = 256;
/// Minimum active candidate lanes in a 64-row group to prefer contiguous `decode_framed_range`
/// over sparse `decode_indices_framed` gather (`25%` selectivity break-even).
const DENSE_GROUP_MIN_LANES: u32 = 16;

#[inline(always)]
fn group_decoded_bytes(
    lens: IndexedPackedU32<'_>,
    g: usize,
    group_count: usize,
    total_raw: u32,
) -> usize {
    let next = if g + 1 < group_count {
        lens.group_cum(g + 1)
    } else {
        total_raw
    };
    (next - lens.group_cum(g)) as usize
}

struct FallbackBuffers {
    tile_buf: Vec<u8>,
    tile_offs: Vec<u32>,
    decode_scratch: FramedTileScratch,
    tile_g_start: u32,
    tile_groups: u8,
    tile_bytes: u32,
    tile_cands: [u64; FILTER_TILE_GROUPS_MAX],
    sparse_ids: Vec<u32>,
    sparse_meta: Vec<(u32, u8)>,
    sparse_bytes: u32,
}

impl FallbackBuffers {
    fn new() -> Self {
        Self {
            tile_buf: Vec::new(),
            tile_offs: Vec::new(),
            decode_scratch: FramedTileScratch::default(),
            tile_g_start: 0,
            tile_groups: 0,
            tile_bytes: 0,
            tile_cands: [0u64; FILTER_TILE_GROUPS_MAX],
            sparse_ids: Vec::new(),
            sparse_meta: Vec::new(),
            sparse_bytes: 0,
        }
    }

    fn reset(&mut self) {
        self.tile_g_start = 0;
        self.tile_groups = 0;
        self.tile_bytes = 0;
        self.sparse_ids.clear();
        self.sparse_meta.clear();
        self.sparse_bytes = 0;
    }

    fn shrink_oversized(&mut self) {
        shrink_if_oversized(&mut self.tile_buf);
        shrink_if_oversized(&mut self.tile_offs);
        self.decode_scratch.shrink_oversized();
        shrink_if_oversized(&mut self.sparse_ids);
        shrink_if_oversized(&mut self.sparse_meta);
    }
}

thread_local! {
    /// Reusable per-thread decoded-row fallback buffers (avoids per-query `Vec` allocation and
    /// zero-fill on repeated filter / `probe_contains_decoded` calls).
    static FALLBACK_BUFFERS: Cell<Option<FallbackBuffers>> = const { Cell::new(None) };
}

#[inline]
fn with_fallback_buffers<R>(body: impl FnOnce(&mut FallbackBuffers) -> R) -> R {
    struct Guard(Option<FallbackBuffers>);
    impl Drop for Guard {
        fn drop(&mut self) {
            if let Some(mut bufs) = self.0.take() {
                bufs.reset();
                bufs.shrink_oversized();
                FALLBACK_BUFFERS.set(Some(bufs));
            }
        }
    }
    let mut bufs = FALLBACK_BUFFERS.take().unwrap_or_else(FallbackBuffers::new);
    bufs.reset();
    let mut guard = Guard(Some(bufs));
    body(guard.0.as_mut().expect("guard holds FallbackBuffers"))
}

impl FramedScan<'_> {
    pub(super) fn filter_rows(
        self,
        out: &mut [u64],
        len_range: LenRange,
        pred: impl FnMut(&[u8]) -> bool,
    ) -> Result<(), FrseError> {
        dispatch!(simd_level(), simd => self.filter_rows_simd(simd, out, len_range, pred))
    }

    /// Unified decoded-row fallback reusing an already-dispatched `simd` token.
    ///
    /// Uses zero-copy slicing for plain `Direct + Raw`, L1d-hot single-row decode for
    /// `Direct + RowLz`, contiguous L2-tiled [`decode_framed_range_with_scratch`] for dense
    /// active groups, and `O(|row_i|)` [`decode_indices_framed`] for sparse groups.
    #[inline(never)]
    pub(super) fn filter_rows_simd<S: Simd>(
        self,
        simd: S,
        out: &mut [u64],
        len_range: LenRange,
        pred: impl FnMut(&[u8]) -> bool,
    ) -> Result<(), FrseError> {
        self.filter_rows_simd_inner(simd, out, len_range, false, pred)
    }

    /// `Direct + Symbol` body-only variant skipping `const_prefix` materialization when the caller
    /// already matched/stripped the full `const_prefix`.
    #[inline(never)]
    pub(super) fn filter_rows_body_simd<S: Simd>(
        self,
        simd: S,
        out: &mut [u64],
        len_range: LenRange,
        pred: impl FnMut(&[u8]) -> bool,
    ) -> Result<(), FrseError> {
        self.filter_rows_simd_inner(simd, out, len_range, true, pred)
    }

    fn filter_rows_simd_inner<S: Simd>(
        self,
        simd: S,
        out: &mut [u64],
        len_range: LenRange,
        strip_cp: bool,
        mut pred: impl FnMut(&[u8]) -> bool,
    ) -> Result<(), FrseError> {
        if matches!(self.fp.layout.residuals, ResidualLayout::Empty) {
            if len_range.matches(0)
                && simd.vectorize(
                    #[inline(always)]
                    || pred(b""),
                )
            {
                self.fill_all_active(out);
            }
            return Ok(());
        }
        let lens = self.fp.row_lens()?;
        if let ResidualLayout::Raw { payload } = self.fp.layout.residuals
            && self.fp.delta16_prefix_lens()?.is_none()
            && self.fp.const_prefix().is_empty()
        {
            let raw_view = self.fp.raw_view(payload)?;
            simd.vectorize(
                #[inline(always)]
                || {
                    if let Some(const_len) = lens.constant_value() {
                        if len_range.matches(const_len) {
                            self.scan_raw_const_len(
                                raw_view.data,
                                const_len as usize,
                                out,
                                &mut pred,
                            );
                        }
                    } else {
                        self.scan_raw_var_len_pred(lens, raw_view, len_range, out, &mut pred);
                    }
                },
            );
            return Ok(());
        }
        if let ResidualLayout::RowLz { payload } = self.fp.layout.residuals
            && self.fp.delta16_prefix_lens()?.is_none()
        {
            return self.filter_direct_row_lz_simd(simd, payload, len_range, out, pred);
        }
        if let ResidualLayout::Radix { .. } = self.fp.layout.residuals
            && self.fp.delta16_prefix_lens()?.is_none()
            && let Some(const_len) = lens.constant_value()
        {
            if !len_range.matches(const_len) {
                return Ok(());
            }
            if self.try_filter_clean_radix_const_len(simd, const_len, out, &mut pred)? {
                return Ok(());
            }
        }
        if let ResidualLayout::Symbol { symbol_table, .. } = self.fp.layout.residuals {
            return self.fp.with_symbol_table(symbol_table, |table| {
                self.filter_framed_tiled_simd(
                    simd,
                    (lens, len_range, Some(table), strip_cp),
                    out,
                    pred,
                )
            });
        }
        self.filter_framed_tiled_simd(simd, (lens, len_range, None, false), out, pred)
    }

    fn try_filter_clean_radix_const_len<S: Simd>(
        self,
        simd: S,
        const_len: u32,
        out: &mut [u64],
        pred: &mut impl FnMut(&[u8]) -> bool,
    ) -> Result<bool, FrseError> {
        let rlen = const_len as usize;
        let res_len = rlen.saturating_sub(self.fp.const_prefix().len());
        if rlen == 0 || res_len == 0 {
            return Ok(false);
        }
        self.fp.with_radix_ctx(|ctx| {
            let step = ctx.meta.packed_len_for_clean_row(res_len);
            if ctx.exceptions.is_none()
                && matches!(ctx.validity, PageValidity::AllValid)
                && step <= 96
            {
                with_fallback_buffers(|bufs| {
                    scan_clean_direct_radix_const_len(
                        simd,
                        ctx,
                        (rlen, res_len, step),
                        (self.scope.group_range().start, &mut bufs.tile_buf, out),
                        |g| self.active_word(g),
                        pred,
                    );
                });
                true
            } else {
                false
            }
        })
    }

    fn filter_direct_row_lz_simd<S: Simd>(
        self,
        simd: S,
        payload: SectionSpan,
        len_range: LenRange,
        out: &mut [u64],
        mut pred: impl FnMut(&[u8]) -> bool,
    ) -> Result<(), FrseError> {
        let cp = self.fp.const_prefix();
        let cp_len = cp.len();
        with_fallback_buffers(|bufs| {
            let row_buf = &mut bufs.tile_buf;
            if cp_len > 0 {
                if row_buf.len() < cp_len {
                    row_buf.resize(cp_len, 0);
                }
                row_buf[..cp_len].copy_from_slice(cp);
            }
            simd.vectorize(
                #[inline(always)]
                || {
                    self.scan_direct_row_lz_groups(
                        payload,
                        len_range,
                        out,
                        |lz_view, comp_range, rlen| {
                            let rlen = rlen as usize;
                            if rlen == 0 {
                                return pred(b"");
                            }
                            let need = rlen + ROW_LZ_DECODE_PAD;
                            if row_buf.len() < need {
                                row_buf.resize(need, 0);
                            }
                            let res_len = rlen - cp_len;
                            if res_len > 0 {
                                lz_view.decode_span_padded(
                                    comp_range,
                                    &mut row_buf[cp_len..],
                                    res_len,
                                );
                            }
                            pred(&row_buf[..rlen])
                        },
                    )
                },
            )
        })
    }

    fn flush_dense_tile<S: Simd>(
        self,
        simd: S,
        (sym_table, strip_cp): (Option<&SymbolTable>, bool),
        bufs: &mut FallbackBuffers,
        out: &mut [u64],
        pred: &mut impl FnMut(&[u8]) -> bool,
    ) -> Result<(), FrseError> {
        let tile_groups = usize::from(bufs.tile_groups);
        if tile_groups == 0 {
            return Ok(());
        }
        let tile_g_start = bufs.tile_g_start as usize;
        let num_rows = self.fp.num_rows() as usize;
        let row_start = tile_g_start * PACKED_GROUP_SIZE;
        let row_end = ((tile_g_start + tile_groups) * PACKED_GROUP_SIZE).min(num_rows);
        let tile_rows = row_end - row_start;
        bufs.tile_offs.resize(tile_rows + 1, 0);
        bufs.tile_offs[0] = 0;
        let need = bufs.tile_bytes as usize + SIMD_SLOP;
        if bufs.tile_buf.len() < need {
            bufs.tile_buf.resize(need, 0);
        }
        decode_framed_range_with_scratch(
            self.fp,
            narrow(row_start)..narrow(row_end),
            RangeOut {
                output: &mut bufs.tile_buf,
                row_offsets: &mut bufs.tile_offs,
            },
            &mut bufs.decode_scratch,
            sym_table,
            strip_cp,
        )?;
        let g_base = self.scope.group_range().start;
        let tile_buf = &bufs.tile_buf;
        let tile_offs = &bufs.tile_offs;
        let tile_cands = &bufs.tile_cands[..tile_groups];
        simd.vectorize(
            #[inline(always)]
            || {
                for (ti, &cand_word) in tile_cands.iter().enumerate() {
                    let mut cand = cand_word;
                    if cand == 0 {
                        continue;
                    }
                    let base = ti * PACKED_GROUP_SIZE;
                    let mut bits = 0u64;
                    if cand == u64::MAX {
                        for lane in 0..PACKED_GROUP_SIZE {
                            let s = tile_offs[base + lane] as usize;
                            let e = tile_offs[base + lane + 1] as usize;
                            if pred(&tile_buf[s..e]) {
                                bits |= 1u64 << lane;
                            }
                        }
                    } else {
                        while cand != 0 {
                            let lane = cand.trailing_zeros() as usize;
                            cand &= cand - 1;
                            let s = tile_offs[base + lane] as usize;
                            let e = tile_offs[base + lane + 1] as usize;
                            if pred(&tile_buf[s..e]) {
                                bits |= 1u64 << lane;
                            }
                        }
                    }
                    out[tile_g_start + ti - g_base] = bits;
                }
            },
        );
        bufs.tile_groups = 0;
        bufs.tile_bytes = 0;
        Ok(())
    }

    fn flush_sparse_batch<S: Simd>(
        self,
        simd: S,
        strip_cp: bool,
        bufs: &mut FallbackBuffers,
        out: &mut [u64],
        pred: &mut impl FnMut(&[u8]) -> bool,
    ) -> Result<(), FrseError> {
        if bufs.sparse_ids.is_empty() {
            return Ok(());
        }
        bufs.tile_offs.clear();
        bufs.tile_offs.push(0);
        decode_indices_framed(
            self.fp,
            &bufs.sparse_ids,
            0,
            &mut bufs.tile_buf,
            &mut bufs.tile_offs,
        )?;
        let cp_skip = if strip_cp {
            self.fp.const_prefix().len()
        } else {
            0
        };
        let tile_buf = &bufs.tile_buf;
        let tile_offs = &bufs.tile_offs;
        let sparse_meta = &bufs.sparse_meta;
        simd.vectorize(
            #[inline(always)]
            || {
                for (idx, &(out_idx, lane)) in sparse_meta.iter().enumerate() {
                    let s = tile_offs[idx] as usize;
                    let e = tile_offs[idx + 1] as usize;
                    let slice = if cp_skip > 0 && e > s {
                        &tile_buf[s + cp_skip..e]
                    } else {
                        &tile_buf[s..e]
                    };
                    if pred(slice) {
                        out[out_idx as usize] |= 1u64 << lane;
                    }
                }
            },
        );
        bufs.sparse_ids.clear();
        bufs.sparse_meta.clear();
        bufs.sparse_bytes = 0;
        Ok(())
    }

    fn push_sparse_group<S: Simd>(
        self,
        simd: S,
        (lens, g, out_idx, group_bytes, mut cand, strip_cp): (
            IndexedPackedU32<'_>,
            usize,
            u32,
            usize,
            u64,
            bool,
        ),
        bufs: &mut FallbackBuffers,
        out: &mut [u64],
        pred: &mut impl FnMut(&[u8]) -> bool,
    ) -> Result<(), FrseError> {
        let base_row = g * PACKED_GROUP_SIZE;
        if group_bytes <= FILTER_TILE_BYTES_MAX {
            let add_rows = cand.count_ones() as usize;
            if !bufs.sparse_ids.is_empty()
                && (bufs.sparse_ids.len() + add_rows > SPARSE_BATCH_ROWS_MAX
                    || bufs.sparse_bytes as usize + group_bytes > FILTER_TILE_BYTES_MAX)
            {
                self.flush_sparse_batch(simd, strip_cp, bufs, out, pred)?;
            }
            while cand != 0 {
                let lane = cand.trailing_zeros() as usize;
                cand &= cand - 1;
                bufs.sparse_ids.push(narrow(base_row + lane));
                bufs.sparse_meta.push((out_idx, narrow(lane)));
            }
            bufs.sparse_bytes += narrow::<u32, _>(group_bytes);
            return Ok(());
        }
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let _ = lens.unpack_group(g, &mut rlen_buf);
        while cand != 0 {
            let lane = cand.trailing_zeros() as usize;
            cand &= cand - 1;
            let rlen = rlen_buf[lane];
            if !bufs.sparse_ids.is_empty()
                && (bufs.sparse_ids.len() >= SPARSE_BATCH_ROWS_MAX
                    || (bufs.sparse_bytes as usize).saturating_add(rlen as usize)
                        > FILTER_TILE_BYTES_MAX)
            {
                self.flush_sparse_batch(simd, strip_cp, bufs, out, pred)?;
            }
            bufs.sparse_ids.push(narrow(base_row + lane));
            bufs.sparse_meta.push((out_idx, narrow(lane)));
            bufs.sparse_bytes = bufs.sparse_bytes.saturating_add(rlen);
        }
        Ok(())
    }

    /// Decode a dense group whose total bytes exceed `FILTER_TILE_BYTES_MAX` in 16-row quarters
    /// (`DELTA16_GROUP_SIZE`-aligned) using contiguous `decode_framed_range_with_scratch`.
    fn scan_dense_large_group<S: Simd>(
        self,
        simd: S,
        (sym_table, strip_cp, lens, g, out_idx, cand): (
            Option<&SymbolTable>,
            bool,
            IndexedPackedU32<'_>,
            usize,
            usize,
            u64,
        ),
        bufs: &mut FallbackBuffers,
        out: &mut [u64],
        pred: &mut impl FnMut(&[u8]) -> bool,
    ) -> Result<(), FrseError> {
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let glen = lens.unpack_group(g, &mut rlen_buf);
        let base_row = g * PACKED_GROUP_SIZE;
        let mut bits = 0u64;
        let mut q_start = 0usize;
        while q_start < glen {
            let q_len = (glen - q_start).min(DELTA16_GROUP_SIZE);
            let mut q_cand = (cand >> q_start) & ((1u64 << q_len) - 1);
            if q_cand != 0 {
                let q_bytes: usize = rlen_buf[q_start..q_start + q_len]
                    .iter()
                    .map(|&l| l as usize)
                    .sum();
                bufs.tile_offs.resize(q_len + 1, 0);
                bufs.tile_offs[0] = 0;
                let need = q_bytes + SIMD_SLOP;
                if bufs.tile_buf.len() < need {
                    bufs.tile_buf.resize(need, 0);
                }
                let row_start = base_row + q_start;
                decode_framed_range_with_scratch(
                    self.fp,
                    narrow(row_start)..narrow(row_start + q_len),
                    RangeOut {
                        output: &mut bufs.tile_buf,
                        row_offsets: &mut bufs.tile_offs,
                    },
                    &mut bufs.decode_scratch,
                    sym_table,
                    strip_cp,
                )?;
                let tile_buf = &bufs.tile_buf;
                let tile_offs = &bufs.tile_offs;
                bits |= simd.vectorize(
                    #[inline(always)]
                    || {
                        let mut q_bits = 0u64;
                        while q_cand != 0 {
                            let off = q_cand.trailing_zeros() as usize;
                            q_cand &= q_cand - 1;
                            let s = tile_offs[off] as usize;
                            let e = tile_offs[off + 1] as usize;
                            if pred(&tile_buf[s..e]) {
                                q_bits |= 1u64 << (q_start + off);
                            }
                        }
                        q_bits
                    },
                );
            }
            q_start += DELTA16_GROUP_SIZE;
        }
        out[out_idx] = bits;
        Ok(())
    }

    /// Sparse `Direct + Symbol` group scanner: unpacks `tok_offs` once per group and decodes
    /// only active candidate lanes directly into L1d-hot `bufs.tile_buf` (no `sparse_ids` batching,
    /// no per-row `SymbolTable` / `tok_index` lookups, and zero `const_prefix` copies when
    /// `strip_cp` is set).
    fn scan_sparse_direct_symbol_group<S: Simd>(
        self,
        simd: S,
        (table, sym_view, strip_cp): (&SymbolTable, SymbolPayloadView<'_>, bool),
        (lens, rlen_unpacked, rlen_buf, g, mut cand): (
            IndexedPackedU32<'_>,
            bool,
            &mut [u32; PACKED_GROUP_SIZE],
            usize,
            u64,
        ),
        row_buf: &mut Vec<u8>,
        pred: &mut impl FnMut(&[u8]) -> bool,
    ) -> u64 {
        if !rlen_unpacked {
            let _ = lens.unpack_group(g, rlen_buf);
        }
        let mut tok_offs = [0usize; PACKED_GROUP_SIZE + 1];
        let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offs);
        let cp = self.fp.const_prefix();
        let cp_len = cp.len();
        let write_prefix = if strip_cp { 0 } else { cp_len };
        let pad = SIMD_SLOP.max(PHRASE_LEN_MAX as usize);
        if write_prefix > 0 {
            if row_buf.len() < write_prefix + pad {
                row_buf.resize(write_prefix + pad, 0);
            }
            row_buf[..write_prefix].copy_from_slice(cp);
        }
        let stream = sym_view.stream;
        simd.vectorize(
            #[inline(always)]
            || {
                let mut bits = 0u64;
                while cand != 0 {
                    let lane = cand.trailing_zeros() as usize;
                    cand &= cand - 1;
                    let rlen = rlen_buf[lane] as usize;
                    if rlen == 0 {
                        if pred(b"") {
                            bits |= 1u64 << lane;
                        }
                        continue;
                    }
                    let body_len = rlen - cp_len;
                    let out_len = write_prefix + body_len;
                    let need = out_len + pad;
                    if row_buf.len() < need {
                        row_buf.resize(need, 0);
                    }
                    if body_len > 0 {
                        let _ = table.decode_random_access_tokens(
                            stream,
                            tok_offs[lane]..tok_offs[lane + 1],
                            &mut row_buf[write_prefix..need],
                        );
                    }
                    if pred(&row_buf[..out_len]) {
                        bits |= 1u64 << lane;
                    }
                }
                bits
            },
        )
    }

    fn push_dense_group<S: Simd>(
        self,
        simd: S,
        (sym_table, strip_cp, g, group_bytes, cand): (
            Option<&SymbolTable>,
            bool,
            usize,
            usize,
            u64,
        ),
        bufs: &mut FallbackBuffers,
        out: &mut [u64],
        pred: &mut impl FnMut(&[u8]) -> bool,
    ) -> Result<(), FrseError> {
        self.flush_sparse_batch(simd, strip_cp, bufs, out, pred)?;
        if usize::from(bufs.tile_groups) == FILTER_TILE_GROUPS_MAX
            || bufs.tile_bytes as usize + group_bytes > FILTER_TILE_BYTES_MAX
        {
            self.flush_dense_tile(simd, (sym_table, strip_cp), bufs, out, pred)?;
        }
        if bufs.tile_groups == 0 {
            bufs.tile_g_start = narrow(g);
        }
        bufs.tile_cands[usize::from(bufs.tile_groups)] = cand;
        bufs.tile_groups += 1;
        bufs.tile_bytes += narrow::<u32, _>(group_bytes);
        Ok(())
    }

    fn filter_framed_tiled_simd<S: Simd>(
        self,
        simd: S,
        (lens, len_range, sym_table, strip_cp): (
            IndexedPackedU32<'_>,
            LenRange,
            Option<&SymbolTable>,
            bool,
        ),
        out: &mut [u64],
        mut pred: impl FnMut(&[u8]) -> bool,
    ) -> Result<(), FrseError> {
        let g_range = self.scope.group_range();
        let group_count = lens.group_count();
        let total_raw = self.fp.layout.header.total_raw_bytes;
        let direct_sym = match (sym_table, self.fp.layout.residuals) {
            (Some(t), ResidualLayout::Symbol { payload, .. })
                if self.fp.layout.delta16_prefix_lens().is_none() =>
            {
                Some((t, self.fp.symbol_view(payload)?))
            }
            _ => None,
        };
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let sym_cfg = (sym_table, strip_cp);
        with_fallback_buffers(|bufs| {
            for g in g_range.clone() {
                let active = self.active_word(g);
                let rlen_unpacked = active != 0 && !len_range.is_any();
                let cand = if rlen_unpacked {
                    unpack_group_and_filter_len(lens, len_range, g, active, &mut rlen_buf)
                } else {
                    active
                };
                if cand == 0 {
                    self.flush_dense_tile(simd, sym_cfg, bufs, out, &mut pred)?;
                    continue;
                }
                let group_bytes = group_decoded_bytes(lens, g, group_count, total_raw);
                let is_dense = cand.count_ones() >= DENSE_GROUP_MIN_LANES;
                let out_idx = g - g_range.start;
                if is_dense && group_bytes <= FILTER_TILE_BYTES_MAX {
                    self.push_dense_group(
                        simd,
                        (sym_table, strip_cp, g, group_bytes, cand),
                        bufs,
                        out,
                        &mut pred,
                    )?;
                    continue;
                }
                self.flush_dense_tile(simd, sym_cfg, bufs, out, &mut pred)?;
                if is_dense && group_bytes <= FILTER_TILE_BYTES_MAX * 8 {
                    self.flush_sparse_batch(simd, strip_cp, bufs, out, &mut pred)?;
                    let cfg = (sym_table, strip_cp, lens, g, out_idx, cand);
                    self.scan_dense_large_group(simd, cfg, bufs, out, &mut pred)?;
                } else if let Some((table, sym_view)) = direct_sym {
                    let gcfg = (lens, rlen_unpacked, &mut rlen_buf, g, cand);
                    out[out_idx] = self.scan_sparse_direct_symbol_group(
                        simd,
                        (table, sym_view, strip_cp),
                        gcfg,
                        &mut bufs.tile_buf,
                        &mut pred,
                    );
                } else {
                    let scfg = (lens, g, narrow(out_idx), group_bytes, cand, strip_cp);
                    self.push_sparse_group(simd, scfg, bufs, out, &mut pred)?;
                }
            }
            self.flush_dense_tile(simd, sym_cfg, bufs, out, &mut pred)?;
            self.flush_sparse_batch(simd, strip_cp, bufs, out, &mut pred)
        })
    }

    // ============================================================================================
    // Direct + RowLz prefix-probe filters (`eq`, `starts_with`, `between`)
    // ============================================================================================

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

    pub(super) fn filter_prefix_or_eq_direct_row_lz<const EXACT: bool>(
        self,
        payload: SectionSpan,
        min_or_exact_len: u32,
        body_target: &[u8],
        ignore_ascii_case: bool,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        let len_range = if EXACT {
            LenRange::exact(min_or_exact_len)
        } else {
            LenRange {
                min: min_or_exact_len,
                max_incl: u32::MAX,
            }
        };
        let probe_len = body_target.len().min(64);
        let mut probe_buf = [0u8; 64];
        let mut full_buf = Vec::new();
        self.scan_direct_row_lz_groups(payload, len_range, out, |lz_view, span, _| {
            let _ = lz_view.decode_span_prefix(span.clone(), &mut probe_buf[..probe_len]);
            if !bytes_eq(
                &probe_buf[..probe_len],
                &body_target[..probe_len],
                ignore_ascii_case,
            ) {
                return false;
            }
            if body_target.len() <= probe_len {
                return true;
            }
            let need = body_target.len() + if EXACT { ROW_LZ_DECODE_PAD } else { 0 };
            if full_buf.len() < need {
                full_buf.resize(need, 0);
            }
            if EXACT {
                lz_view.decode_span_padded(span, &mut full_buf, body_target.len());
            } else {
                let _ = lz_view.decode_span_prefix(span, &mut full_buf[..body_target.len()]);
            }
            bytes_eq(
                &full_buf[..body_target.len()],
                body_target,
                ignore_ascii_case,
            )
        })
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

    // ============================================================================================
    // Zero-copy `Direct + Raw` (`cp.is_empty()`) scanners
    // ============================================================================================

    fn scan_raw_const_len(
        self,
        data: &[u8],
        step: usize,
        out: &mut [u64],
        pred: &mut impl FnMut(&[u8]) -> bool,
    ) {
        if step == 0 {
            if pred(b"") {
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
                    if pred(row) {
                        bits |= 1u64 << lane;
                    }
                }
            } else {
                while active != 0 {
                    let lane = active.trailing_zeros() as usize;
                    active &= active - 1;
                    let s = base + lane * step;
                    if pred(&data[s..s + step]) {
                        bits |= 1u64 << lane;
                    }
                }
            }
            *out_word = bits;
        }
    }

    #[inline]
    pub(super) fn scan_raw_const_len_pred(
        self,
        data: &[u8],
        step: usize,
        out: &mut [u64],
        mut pred: impl FnMut(&[u8]) -> bool,
    ) {
        self.scan_raw_const_len(data, step, out, &mut pred);
    }

    pub(super) fn scan_raw_var_len_pred(
        self,
        lens: IndexedPackedU32<'_>,
        raw_view: RawPayloadView<'_>,
        len_range: LenRange,
        out: &mut [u64],
        mut pred: impl FnMut(&[u8]) -> bool,
    ) {
        let mut gbuf = GroupLens::new();
        let mut offs = [0usize; PACKED_GROUP_SIZE + 1];
        for (g, out_word) in self.groups(out) {
            let mut active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let _ = raw_view.unpack_group_offsets(g, lens, None, &mut gbuf, &mut offs);
            let mut bits = 0u64;
            if active == u64::MAX {
                for lane in 0..PACKED_GROUP_SIZE {
                    if len_range.matches(gbuf.rlens[lane])
                        && pred(&raw_view.data[offs[lane]..offs[lane + 1]])
                    {
                        bits |= 1u64 << lane;
                    }
                }
            } else {
                while active != 0 {
                    let lane = active.trailing_zeros() as usize;
                    active &= active - 1;
                    if len_range.matches(gbuf.rlens[lane])
                        && pred(&raw_view.data[offs[lane]..offs[lane + 1]])
                    {
                        bits |= 1u64 << lane;
                    }
                }
            }
            *out_word = bits;
        }
    }

    pub(super) fn try_filter_direct_raw_nocp(
        self,
        len_range: LenRange,
        out: &mut [u64],
        mut pred: impl FnMut(&[u8]) -> bool,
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
                self.scan_raw_const_len(raw_view.data, const_len as usize, out, &mut pred);
            }
            return Ok(true);
        }
        self.scan_raw_var_len_pred(lens, raw_view, len_range, out, pred);
        Ok(true)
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
