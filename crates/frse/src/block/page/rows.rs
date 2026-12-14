//! Zero-copy `O(1)` per-row metadata and predicate view ([`PageRows`]).

use std::ops::{ControlFlow, Range};

use super::{
    FrsePage, ParsedRadixMeta, RadixGroupCtx, RadixMultiPrefixView, RadixPayloadView,
    RawPayloadView, SymbolPayloadView, compute_radix_group_spans, delta16_backward_walk,
    radix_row_starts_with, with_page_radix_exceptions, with_page_symbol_table,
};
use crate::block::layout::{FramedLayout, ResidualLayout, SectionSpan, ValidatedLayout};
use crate::codecs::mini_block::{MINI_BLOCK_ROWS, MiniBlockIdsView};
use crate::codecs::symbol::{symbol_early_exit_eq, symbol_early_exit_starts_with};
use crate::errors::FrseError;
use crate::util::bitmap::{BITMAP_WORD_MASK, BITMAP_WORD_SHIFT};
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::narrow;
use crate::util::wire::PACKED_GROUP_SIZE;

/// Zero-copy scalar per-row metadata and predicate view returned by [`FrsePage::rows`].
#[derive(Debug, Clone, Copy)]
pub struct PageRows<'a> {
    page: FrsePage<'a>,
}

impl<'a> PageRows<'a> {
    #[inline(always)]
    pub(super) const fn new(page: FrsePage<'a>) -> Self {
        Self { page }
    }

    /// Returns `Ok(true)` if `row_id` is non-null, or `Ok(false)` if `row_id` is `NULL` (`O(1)`).
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= page.row_count()`.
    #[inline]
    pub fn is_valid(&self, row_id: u32) -> Result<bool, FrseError> {
        if row_id >= self.page.row_count() {
            return Err(FrseError::id_out_of_bounds(row_id));
        }
        Ok(self.page.is_row_valid(row_id as usize))
    }

    /// Exact uncompressed byte length of `row_id` in `O(1)` (`0` for `NULL` rows).
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= page.row_count()`.
    #[inline]
    pub fn byte_len(&self, row_id: u32) -> Result<u32, FrseError> {
        if row_id >= self.page.row_count() {
            return Err(FrseError::id_out_of_bounds(row_id));
        }
        if !self.page.is_row_valid(row_id as usize) {
            return Ok(0);
        }
        match self.page.layout {
            ValidatedLayout::WholeDictionary {
                header,
                dict_page: dict_span,
                dict_layout,
                ids,
                ..
            } => {
                let ids_view = MiniBlockIdsView::open_trusted(
                    ids.slice(self.page.bytes),
                    header.num_rows,
                    dict_layout.header.num_rows,
                )?;
                let dict_id = ids_view.id_at(row_id as usize);
                let dict_page = self.page.dict_page(dict_span, dict_layout);
                dict_page.rows().byte_len(dict_id)
            }
            ValidatedLayout::Framed(framed) => {
                let lens = IndexedPackedU32::open_trusted(
                    framed.row_lens.slice(self.page.bytes),
                    framed.header.num_rows,
                )?;
                Ok(lens.value_at(row_id as usize))
            }
        }
    }

    /// Write the uncompressed byte length of every row into `output[..row_count]` (`0` for `NULL`).
    ///
    /// # Errors
    /// Returns [`FrseError::BufferTooSmall`] if `output.len() < page.row_count()`.
    #[inline]
    pub fn byte_lengths(&self, output: &mut [u32]) -> Result<(), FrseError> {
        self.byte_lengths_range(0..self.page.row_count(), output)
    }

    /// Write the uncompressed byte length of each row in `range` into `output[..range.len()]`.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn byte_lengths_range(
        &self,
        range: Range<u32>,
        output: &mut [u32],
    ) -> Result<(), FrseError> {
        FrseError::check_range(&range, self.page.row_count())?;
        let len = (range.end - range.start) as usize;
        if output.len() < len {
            return Err(FrseError::buffer_too_small(len as u64));
        }
        if len == 0 {
            return Ok(());
        }
        if self.page.all_null() {
            output[..len].fill(0);
            return Ok(());
        }
        match self.page.layout {
            ValidatedLayout::WholeDictionary {
                header,
                dict_page: dict_span,
                dict_layout,
                ids,
                ..
            } => {
                let dict_count = dict_layout.header.num_rows;
                let ids_view = MiniBlockIdsView::open_trusted(
                    ids.slice(self.page.bytes),
                    header.num_rows,
                    dict_count,
                )?;
                let dict_page = self.page.dict_page(dict_span, dict_layout);
                let dict_lens_view = IndexedPackedU32::open_trusted(
                    dict_layout.row_lens.slice(dict_page.bytes),
                    dict_count,
                )?;
                let mut dict_lens = Vec::new();
                let use_table = len >= (dict_count as usize / 2).max(16);
                if use_table {
                    dict_lens.resize(dict_count as usize, 0);
                    unpack_packed_u32_range(
                        &dict_lens_view,
                        0..dict_count as usize,
                        &mut dict_lens,
                    );
                }
                let (mut row, end, mut out_pos) =
                    (range.start as usize, range.end as usize, 0usize);
                let mut id_buf = [0u32; MINI_BLOCK_ROWS];
                while row < end {
                    let (g, lane) = (row >> 6, row & 63);
                    let take = (ids_view.unpack_group(g, &mut id_buf) - lane).min(end - row);
                    for (dst, &id) in output[out_pos..out_pos + take]
                        .iter_mut()
                        .zip(&id_buf[lane..lane + take])
                    {
                        *dst = if use_table {
                            dict_lens[id as usize]
                        } else {
                            dict_lens_view.value_at(id as usize)
                        };
                    }
                    row += take;
                    out_pos += take;
                }
            }
            ValidatedLayout::Framed(framed) => {
                let lens = IndexedPackedU32::open_trusted(
                    framed.row_lens.slice(self.page.bytes),
                    framed.header.num_rows,
                )?;
                unpack_packed_u32_range(&lens, range.start as usize..range.end as usize, output);
            }
        }
        Ok(())
    }

    /// SQL equality `row[row_id] = needle` (`false` for `NULL` rows) in `O(|row|)` / early-exit time.
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= page.row_count()`.
    #[inline]
    pub fn eq(&self, row_id: u32, needle: &[u8]) -> Result<bool, FrseError> {
        if row_id >= self.page.row_count() {
            return Err(FrseError::id_out_of_bounds(row_id));
        }
        let row_idx = row_id as usize;
        if !self.page.is_row_valid(row_idx) {
            return Ok(false);
        }
        match self.page.layout {
            ValidatedLayout::WholeDictionary {
                header,
                dict_page: dict_span,
                dict_layout,
                ids,
                ..
            } => {
                let ids_view = MiniBlockIdsView::open_trusted(
                    ids.slice(self.page.bytes),
                    header.num_rows,
                    dict_layout.header.num_rows,
                )?;
                let dict_id = ids_view.id_at(row_idx);
                self.page
                    .dict_page(dict_span, dict_layout)
                    .rows()
                    .eq(dict_id, needle)
            }
            ValidatedLayout::Framed(framed) => {
                let lens = IndexedPackedU32::open_trusted(
                    framed.row_lens.slice(self.page.bytes),
                    framed.header.num_rows,
                )?;
                let rlen = lens.value_at(row_idx) as usize;
                if rlen != needle.len() {
                    return Ok(false);
                }
                if rlen == 0 {
                    return Ok(true);
                }
                let cp = framed.const_prefix_slice(self.page.bytes);
                if !cp.is_empty() {
                    if !needle.starts_with(cp) {
                        return Ok(false);
                    }
                    if needle.len() == cp.len() {
                        return Ok(true);
                    }
                }
                let body_needle = &needle[cp.len()..];
                match framed.delta16_prefix_lens() {
                    None => eq_direct_residual(self.page, framed, row_id, lens, body_needle),
                    Some(aux_span) => {
                        eq_delta16(self.page, framed, row_id, lens, aux_span, body_needle)
                    }
                }
            }
        }
    }

    /// SQL inequality `row[row_id] != needle` (`false` for `NULL` rows).
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= page.row_count()`.
    #[inline]
    pub fn ne(&self, row_id: u32, needle: &[u8]) -> Result<bool, FrseError> {
        if row_id >= self.page.row_count() {
            return Err(FrseError::id_out_of_bounds(row_id));
        }
        if !self.page.is_row_valid(row_id as usize) {
            return Ok(false);
        }
        Ok(!self.eq(row_id, needle)?)
    }
}

fn eq_direct_residual(
    page: FrsePage<'_>,
    framed: FramedLayout,
    row_id: u32,
    lens: IndexedPackedU32<'_>,
    needle: &[u8],
) -> Result<bool, FrseError> {
    let row_idx = row_id as usize;
    let num_rows = page.row_count();
    let cp_len = framed.const_prefix.map_or(0u32, |s| s.len);
    match framed.residuals {
        ResidualLayout::Empty => Ok(false),
        ResidualLayout::Raw { payload } => {
            if cp_len == 0 {
                let off = lens.offset_at(row_idx) as usize;
                let raw = payload.slice(page.bytes);
                Ok(&raw[off..off + needle.len()] == needle)
            } else {
                let raw_view = RawPayloadView::open_trusted(framed, page.bytes, payload)?;
                let g = row_idx >> BITMAP_WORD_SHIFT;
                let lane = row_idx & BITMAP_WORD_MASK;
                let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
                let _ = lens.unpack_group(g, &mut rlen_buf);
                let mut off = raw_view.group_offset(g, lens, None);
                for &rl in &rlen_buf[..lane] {
                    off += RawPayloadView::row_res_len(rl, cp_len, 0);
                }
                Ok(&raw_view.data[off..off + needle.len()] == needle)
            }
        }
        ResidualLayout::Symbol {
            symbol_table,
            payload,
        } => {
            let sym_view = SymbolPayloadView::open_trusted(payload.slice(page.bytes), num_rows)?;
            let (tok_start, tok_len) = sym_view.tok_counts.offset_and_len_at(row_idx);
            Ok(with_page_symbol_table(
                symbol_table.slice(page.bytes),
                |table| {
                    symbol_early_exit_eq(
                        table,
                        sym_view.stream,
                        tok_start as usize..(tok_start + tok_len) as usize,
                        needle,
                    )
                },
            ))
        }
        ResidualLayout::Radix {
            mode,
            meta,
            exceptions,
            payload,
        } => eq_direct_radix_residual(
            page, framed, row_idx, lens, cp_len, mode, meta, exceptions, payload, needle,
        ),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal direct-radix single-row equality helper"
)]
fn eq_direct_radix_residual(
    page: FrsePage<'_>,
    framed: FramedLayout,
    row_idx: usize,
    lens: IndexedPackedU32<'_>,
    cp_len: u32,
    mode: crate::block::ResidualMode,
    meta: SectionSpan,
    exceptions: Option<SectionSpan>,
    payload: SectionSpan,
    needle: &[u8],
) -> Result<bool, FrseError> {
    let num_rows = page.row_count();
    let parsed_meta = ParsedRadixMeta::parse(mode, meta.slice(page.bytes))?;
    let radix_view = RadixPayloadView::open_trusted(payload.slice(page.bytes), num_rows)?;
    let rmp = match framed.radix_multi_prefix() {
        Some(span) => Some(RadixMultiPrefixView::open_trusted(
            span.slice(page.bytes),
            num_rows,
        )?),
        None => None,
    };
    with_page_radix_exceptions(exceptions, page.bytes, num_rows as usize, |exc| {
        let ctx = RadixGroupCtx {
            radix_view,
            meta: &parsed_meta,
            exceptions: exc,
            validity: page.page_validity(),
            row_count: num_rows as usize,
        };
        let g = row_idx >> BITMAP_WORD_SHIFT;
        let lane = row_idx & BITMAP_WORD_MASK;
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let glen = lens.unpack_group(g, &mut rlen_buf);
        let mut res_lens = [0u32; PACKED_GROUP_SIZE];
        let mut id_buf = [0u32; PACKED_GROUP_SIZE];
        let tail_needle = if let Some(rmp_view) = rmp {
            let _ = rmp_view.unpack_ids_group(g, &mut id_buf);
            let pref = rmp_view.prefix(id_buf[lane] as usize);
            if !needle.starts_with(pref) {
                return false;
            }
            if needle.len() == pref.len() {
                return true;
            }
            super::fill_rmp_res_lens(rmp_view, &rlen_buf[..glen], &id_buf, &mut res_lens);
            &needle[pref.len()..]
        } else {
            super::fill_cp_res_lens(cp_len, &rlen_buf[..glen], &mut res_lens);
            needle
        };
        let mut spans = [(0usize, 0usize); PACKED_GROUP_SIZE];
        compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
        radix_row_starts_with(ctx, row_idx, spans[lane], tail_needle)
    })
}

fn eq_delta16(
    page: FrsePage<'_>,
    framed: FramedLayout,
    row_id: u32,
    lens: IndexedPackedU32<'_>,
    aux_span: SectionSpan,
    needle: &[u8],
) -> Result<bool, FrseError> {
    let num_rows = page.row_count();
    let cp_len = framed.const_prefix.map_or(0u32, |s| s.len);
    let plens = IndexedPackedU32::open_trusted(aux_span.slice(page.bytes), num_rows)?;
    let row_idx = row_id as usize;
    let g = row_idx >> BITMAP_WORD_SHIFT;
    let lane = row_idx & BITMAP_WORD_MASK;
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
    let glen = lens.unpack_group(g, &mut rlen_buf);
    let _ = plens.unpack_group(g, &mut plen_buf);

    match framed.residuals {
        ResidualLayout::Empty => Ok(false),
        ResidualLayout::Raw { payload } => {
            let raw_view = RawPayloadView::open_trusted(framed, page.bytes, payload)?;
            Ok(eq_delta16_raw(
                raw_view.data,
                raw_view.group_offset(g, lens, Some(plens)),
                cp_len,
                glen,
                &rlen_buf,
                &plen_buf,
                lane,
                needle,
            ))
        }
        ResidualLayout::Symbol {
            symbol_table,
            payload,
        } => eq_delta16_symbol(
            symbol_table.slice(page.bytes),
            SymbolPayloadView::open_trusted(payload.slice(page.bytes), num_rows)?,
            cp_len,
            g,
            glen,
            &rlen_buf,
            &plen_buf,
            lane,
            needle,
        ),
        ResidualLayout::Radix {
            mode,
            meta,
            exceptions,
            payload,
        } => eq_delta16_radix(
            page, cp_len, g, glen, lane, &rlen_buf, &plen_buf, mode, meta, exceptions, payload,
            needle,
        ),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper checking Delta16+Raw single-row equality via backward-skip walk"
)]
fn eq_delta16_raw(
    raw: &[u8],
    group_byte_base: usize,
    cp_len: u32,
    glen: usize,
    rlens: &[u32; PACKED_GROUP_SIZE],
    plens: &[u32; PACKED_GROUP_SIZE],
    lane: usize,
    needle: &[u8],
) -> bool {
    let plen = plens[lane] as usize;
    let mut raw_offs = [0usize; PACKED_GROUP_SIZE + 1];
    raw_offs[0] = group_byte_base;
    for i in 0..glen {
        raw_offs[i + 1] = raw_offs[i] + RawPayloadView::row_res_len(rlens[i], cp_len, plens[i]);
    }
    if raw[raw_offs[lane]..raw_offs[lane + 1]] != needle[plen..] {
        return false;
    }
    delta16_backward_walk(rlens, plens, cp_len, lane, plen, |k, pk, needed| {
        let take = needed - pk;
        if raw[raw_offs[k]..raw_offs[k] + take] == needle[pk..needed] {
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(false)
        }
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper checking Delta16+Symbol single-row equality via backward-skip walk"
)]
fn eq_delta16_symbol(
    symbol_table: &[u8],
    sym_view: SymbolPayloadView<'_>,
    cp_len: u32,
    g: usize,
    glen: usize,
    rlens: &[u32; PACKED_GROUP_SIZE],
    plens: &[u32; PACKED_GROUP_SIZE],
    lane: usize,
    needle: &[u8],
) -> Result<bool, FrseError> {
    let plen = plens[lane] as usize;
    let mut tcnt_buf = [0u32; PACKED_GROUP_SIZE];
    let _ = sym_view.tok_counts.unpack_group(g, &mut tcnt_buf);
    let mut tok_offs = [0usize; PACKED_GROUP_SIZE + 1];
    tok_offs[0] = sym_view.tok_counts.group_cum(g) as usize;
    for i in 0..glen {
        tok_offs[i + 1] = tok_offs[i] + tcnt_buf[i] as usize;
    }
    Ok(with_page_symbol_table(symbol_table, |table| {
        if !symbol_early_exit_eq(
            table,
            sym_view.stream,
            tok_offs[lane]..tok_offs[lane + 1],
            &needle[plen..],
        ) {
            return false;
        }
        delta16_backward_walk(rlens, plens, cp_len, lane, plen, |k, pk, needed| {
            if symbol_early_exit_starts_with(
                table,
                sym_view.stream,
                tok_offs[k]..tok_offs[k + 1],
                &needle[pk..needed],
            ) {
                ControlFlow::Continue(())
            } else {
                ControlFlow::Break(false)
            }
        })
    }))
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Delta16+Radix single-row equality helper"
)]
fn eq_delta16_radix(
    page: FrsePage<'_>,
    cp_len: u32,
    g: usize,
    glen: usize,
    lane: usize,
    rlen_buf: &[u32; PACKED_GROUP_SIZE],
    plen_buf: &[u32; PACKED_GROUP_SIZE],
    mode: crate::block::ResidualMode,
    meta: SectionSpan,
    exceptions: Option<SectionSpan>,
    payload: SectionSpan,
    needle: &[u8],
) -> Result<bool, FrseError> {
    let num_rows = page.row_count();
    let parsed_meta = ParsedRadixMeta::parse(mode, meta.slice(page.bytes))?;
    let radix_view = RadixPayloadView::open_trusted(payload.slice(page.bytes), num_rows)?;
    let mut res_lens = [0u32; PACKED_GROUP_SIZE];
    for i in 0..glen {
        res_lens[i] = narrow(RawPayloadView::row_res_len(
            rlen_buf[i],
            cp_len,
            plen_buf[i],
        ));
    }
    let plen = plen_buf[lane] as usize;
    let base = g * PACKED_GROUP_SIZE;
    with_page_radix_exceptions(exceptions, page.bytes, num_rows as usize, |exc| {
        let ctx = RadixGroupCtx {
            radix_view,
            meta: &parsed_meta,
            exceptions: exc,
            validity: page.page_validity(),
            row_count: num_rows as usize,
        };
        let mut spans = [(0usize, 0usize); PACKED_GROUP_SIZE];
        compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
        if !radix_row_starts_with(ctx, base + lane, spans[lane], &needle[plen..]) {
            return false;
        }
        delta16_backward_walk(rlen_buf, plen_buf, cp_len, lane, plen, |k, pk, needed| {
            if radix_row_starts_with(ctx, base + k, spans[k], &needle[pk..needed]) {
                ControlFlow::Continue(())
            } else {
                ControlFlow::Break(false)
            }
        })
    })
}

fn unpack_packed_u32_range(lens: &IndexedPackedU32<'_>, range: Range<usize>, output: &mut [u32]) {
    let mut row = range.start;
    let end = range.end;
    let mut out_pos = 0usize;
    let mut len_buf = [0u32; PACKED_GROUP_SIZE];
    while row < end {
        let g = row >> 6;
        let lane = row & 63;
        let glen = lens.unpack_group(g, &mut len_buf);
        let take = (glen - lane).min(end - row);
        output[out_pos..out_pos + take].copy_from_slice(&len_buf[lane..lane + take]);
        row += take;
        out_pos += take;
    }
}
