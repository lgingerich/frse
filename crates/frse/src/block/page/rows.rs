//! Zero-copy `O(1)` per-row metadata and predicate view ([`PageRows`]).

use std::ops::{ControlFlow, Range};

use super::{
    FramedPage, FrsePage, GroupLens, PageKind, RadixGroupBuf, delta16_backward_walk,
    for_each_packed_range_chunk, radix_row_starts_with,
};
use crate::block::layout::{ResidualLayout, SectionSpan};
use crate::codecs::row_lz::{decode_row_lz, decode_row_lz_prefix};
use crate::codecs::symbol::{symbol_early_exit_eq, symbol_early_exit_starts_with};
use crate::errors::FrseError;
use crate::util::bitmap::{BITMAP_WORD_MASK, BITMAP_WORD_SHIFT};
use crate::util::indexed_packed::IndexedPackedU32;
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
        match self.page.kind() {
            PageKind::WholeDict(wd) => {
                let dict_id = wd.ids_view()?.id_at(row_id as usize);
                wd.dict_page().rows().byte_len(dict_id)
            }
            PageKind::Framed(fp) => Ok(fp.row_lens()?.value_at(row_id as usize)),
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
        let r = range.start as usize..range.end as usize;
        match self.page.kind() {
            PageKind::WholeDict(wd) => {
                let dict_count = wd.dict_count() as usize;
                let ids_view = wd.ids_view()?;
                let dict_lens_view = wd.dict_row_lens()?;
                let mut dict_lens = Vec::new();
                let use_table = len >= (dict_count / 2).max(16);
                if use_table {
                    dict_lens.reserve(dict_count);
                    for_each_packed_range_chunk(dict_lens_view, 0..dict_count, |chunk| {
                        dict_lens.extend_from_slice(chunk);
                    });
                }
                let mut out_pos = 0usize;
                ids_view.for_each_range_chunk(r, |chunk| {
                    for (dst, &id) in output[out_pos..out_pos + chunk.len()].iter_mut().zip(chunk) {
                        *dst = if use_table {
                            dict_lens[id as usize]
                        } else {
                            dict_lens_view.value_at(id as usize)
                        };
                    }
                    out_pos += chunk.len();
                });
            }
            PageKind::Framed(fp) => {
                let lens = fp.row_lens()?;
                let mut out_pos = 0usize;
                for_each_packed_range_chunk(lens, r, |chunk| {
                    output[out_pos..out_pos + chunk.len()].copy_from_slice(chunk);
                    out_pos += chunk.len();
                });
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
        match self.page.kind() {
            PageKind::WholeDict(wd) => {
                let dict_id = wd.ids_view()?.id_at(row_idx);
                wd.dict_page().rows().eq(dict_id, needle)
            }
            PageKind::Framed(fp) => eq_framed(fp, row_idx, needle),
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

#[inline]
fn eq_framed_lane(
    gbuf: &GroupLens,
    cp_len: u32,
    lane: usize,
    body_needle: &[u8],
    eq_suffix: impl FnOnce(&[u8]) -> bool,
    mut prefix_starts_with: impl FnMut(usize, &[u8]) -> bool,
) -> bool {
    let plen = gbuf.plens[lane] as usize;
    if !eq_suffix(&body_needle[plen..]) {
        return false;
    }
    if plen == 0 {
        return true;
    }
    delta16_backward_walk(
        &gbuf.rlens,
        &gbuf.plens,
        cp_len,
        lane,
        plen,
        |k, pk, needed| {
            if prefix_starts_with(k, &body_needle[pk..needed]) {
                ControlFlow::Continue(())
            } else {
                ControlFlow::Break(false)
            }
        },
    )
}

fn eq_framed(fp: FramedPage<'_>, row_idx: usize, needle: &[u8]) -> Result<bool, FrseError> {
    let lens = fp.row_lens()?;
    let rlen = lens.value_at(row_idx) as usize;
    if rlen != needle.len() {
        return Ok(false);
    }
    if rlen == 0 {
        return Ok(true);
    }
    let cp = fp.const_prefix();
    if !cp.is_empty() {
        if !needle.starts_with(cp) {
            return Ok(false);
        }
        if needle.len() == cp.len() {
            return Ok(true);
        }
    }
    let body_needle = &needle[cp.len()..];
    let cp_len = fp.cp_len();
    let plens = fp.delta16_prefix_lens()?;
    let g = row_idx >> BITMAP_WORD_SHIFT;
    let lane = row_idx & BITMAP_WORD_MASK;

    match fp.layout.residuals {
        ResidualLayout::Empty => Ok(false),
        ResidualLayout::Raw { payload } if plens.is_none() && cp.is_empty() => {
            // Strict O(1) fast path for plain `Direct + Raw`.
            let off = lens.offset_at(row_idx) as usize;
            Ok(&fp.slice(payload)[off..off + body_needle.len()] == body_needle)
        }
        ResidualLayout::Raw { payload } => {
            let raw_view = fp.raw_view(payload)?;
            let mut gbuf = GroupLens::new();
            let mut raw_offs = [0usize; PACKED_GROUP_SIZE + 1];
            let _ = raw_view.unpack_group_offsets(g, lens, plens, &mut gbuf, &mut raw_offs);
            Ok(eq_framed_lane(
                &gbuf,
                cp_len,
                lane,
                body_needle,
                |suf| &raw_view.data[raw_offs[lane]..raw_offs[lane + 1]] == suf,
                |k, pref| &raw_view.data[raw_offs[k]..raw_offs[k] + pref.len()] == pref,
            ))
        }
        ResidualLayout::Symbol {
            symbol_table,
            payload,
        } => eq_framed_symbol(
            fp,
            row_idx,
            lens,
            plens,
            (symbol_table, payload),
            body_needle,
        ),
        ResidualLayout::Radix { .. } => eq_framed_radix(fp, row_idx, lens, plens, body_needle),
        ResidualLayout::RowLz { payload } => {
            eq_framed_row_lz(fp, row_idx, lens, plens, payload, body_needle)
        }
    }
}

fn eq_framed_row_lz(
    fp: FramedPage<'_>,
    row_idx: usize,
    lens: IndexedPackedU32<'_>,
    plens: Option<IndexedPackedU32<'_>>,
    payload: SectionSpan,
    body_needle: &[u8],
) -> Result<bool, FrseError> {
    let lz_view = fp.row_lz_view(payload)?;
    let mut buf = Vec::new();
    if plens.is_none() {
        buf.resize(body_needle.len(), 0);
        decode_row_lz(lz_view.dict, lz_view.row_comp_slice(row_idx), &mut buf);
        return Ok(buf.as_slice() == body_needle);
    }
    let g = row_idx >> BITMAP_WORD_SHIFT;
    let lane = row_idx & BITMAP_WORD_MASK;
    let base = g * PACKED_GROUP_SIZE;
    let mut gbuf = GroupLens::new();
    let _ = gbuf.unpack(g, lens, plens);
    let mut suf_buf = Vec::new();
    let mut pref_buf = Vec::new();
    Ok(eq_framed_lane(
        &gbuf,
        fp.cp_len(),
        lane,
        body_needle,
        |suf| {
            suf_buf.resize(suf.len(), 0);
            decode_row_lz(lz_view.dict, lz_view.row_comp_slice(row_idx), &mut suf_buf);
            suf_buf.as_slice() == suf
        },
        |k, pref| {
            pref_buf.resize(pref.len(), 0);
            decode_row_lz_prefix(
                lz_view.dict,
                lz_view.row_comp_slice(base + k),
                &mut pref_buf,
            ) == pref.len()
                && pref_buf.as_slice() == pref
        },
    ))
}

fn eq_framed_radix(
    fp: FramedPage<'_>,
    row_idx: usize,
    lens: IndexedPackedU32<'_>,
    plens: Option<IndexedPackedU32<'_>>,
    body_needle: &[u8],
) -> Result<bool, FrseError> {
    let g = row_idx >> BITMAP_WORD_SHIFT;
    let lane = row_idx & BITMAP_WORD_MASK;
    fp.with_radix_ctx(|ctx| {
        let mut rbuf = RadixGroupBuf::new();
        let _ = rbuf.unpack(ctx, g, lens, plens);
        if let Some(rmp_view) = ctx.rmp {
            let pref = rmp_view.prefix(rbuf.ids[lane] as usize);
            if !body_needle.starts_with(pref) {
                return false;
            }
            return body_needle.len() == pref.len()
                || radix_row_starts_with(
                    ctx,
                    row_idx,
                    rbuf.spans[lane],
                    &body_needle[pref.len()..],
                );
        }
        let base = g * PACKED_GROUP_SIZE;
        eq_framed_lane(
            &rbuf.lens,
            fp.cp_len(),
            lane,
            body_needle,
            |suf| radix_row_starts_with(ctx, row_idx, rbuf.spans[lane], suf),
            |k, pref| radix_row_starts_with(ctx, base + k, rbuf.spans[k], pref),
        )
    })
}

fn eq_framed_symbol(
    fp: FramedPage<'_>,
    row_idx: usize,
    lens: IndexedPackedU32<'_>,
    plens: Option<IndexedPackedU32<'_>>,
    (symbol_table, payload): (SectionSpan, SectionSpan),
    body_needle: &[u8],
) -> Result<bool, FrseError> {
    let sym_view = fp.symbol_view(payload)?;
    if plens.is_none() {
        // Strict O(1) fast path for `Direct + Symbol`.
        let (tok_start, tok_len) = sym_view.tok_counts.offset_and_len_at(row_idx);
        return Ok(fp.with_symbol_table(symbol_table, |table| {
            symbol_early_exit_eq::<false>(
                table,
                sym_view.stream,
                tok_start as usize..(tok_start + tok_len) as usize,
                body_needle,
            )
        }));
    }
    let g = row_idx >> BITMAP_WORD_SHIFT;
    let lane = row_idx & BITMAP_WORD_MASK;
    let mut gbuf = GroupLens::new();
    let _ = gbuf.unpack(g, lens, plens);
    let mut tok_offs = [0usize; PACKED_GROUP_SIZE + 1];
    let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offs);
    Ok(fp.with_symbol_table(symbol_table, |table| {
        eq_framed_lane(
            &gbuf,
            fp.cp_len(),
            lane,
            body_needle,
            |suf| {
                symbol_early_exit_eq::<false>(
                    table,
                    sym_view.stream,
                    tok_offs[lane]..tok_offs[lane + 1],
                    suf,
                )
            },
            |k, pref| {
                symbol_early_exit_starts_with::<false>(
                    table,
                    sym_view.stream,
                    tok_offs[k]..tok_offs[k + 1],
                    pref,
                )
            },
        )
    }))
}
