//! Zero-copy `O(1)` per-row metadata and predicate view ([`PageRows`]).

use std::ops::{ControlFlow, Range};

use super::layout::{ResidualLayout, SectionSpan};
use super::repr::{
    FramedPage, FrsePage, GroupLens, PageKind, RadixGroupBuf, delta16_backward_walk,
    for_each_packed_range_chunk,
};
use crate::codecs::row_lz::RowLzPayloadView;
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
                PageRows::new(wd.dict_page()).byte_len(dict_id)
            }
            PageKind::Constant(cp) => Ok(cp.value_span.len),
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
            PageKind::Constant(cp) => {
                let vlen = cp.value_span.len;
                let validity = cp.validity();
                match validity {
                    crate::page::repr::PageValidity::AllValid => output[..len].fill(vlen),
                    crate::page::repr::PageValidity::AllNull => output[..len].fill(0),
                    _ => {
                        for (i, dst) in output[..len].iter_mut().enumerate() {
                            *dst = if validity.is_valid(r.start + i) {
                                vlen
                            } else {
                                0
                            };
                        }
                    }
                }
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
                PageRows::new(wd.dict_page()).eq(dict_id, needle)
            }
            PageKind::Constant(cp) => Ok(cp.value() == needle),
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

/// Stack decode buffer threshold for [`eq_framed_row_lz`]: short rows avoid both heap allocation
/// and TLS access; longer rows reuse the per-thread `QUERY_SCRATCH.decode_buf`.
const ROW_LZ_EQ_STACK_BUF_BYTES: usize = 1024;

fn eq_framed_row_lz_with_buf(
    lz_view: RowLzPayloadView<'_>,
    fp: FramedPage<'_>,
    row_idx: usize,
    (lens, plens): (IndexedPackedU32<'_>, Option<IndexedPackedU32<'_>>),
    body_needle: &[u8],
    buf: &mut [u8],
) -> bool {
    if plens.is_none() {
        let dst = &mut buf[..body_needle.len()];
        lz_view.decode_row(row_idx, dst);
        return dst == body_needle;
    }
    let g = row_idx >> BITMAP_WORD_SHIFT;
    let lane = row_idx & BITMAP_WORD_MASK;
    let base = g * PACKED_GROUP_SIZE;
    let mut gbuf = GroupLens::new();
    let _ = gbuf.unpack(g, lens, plens);
    let plen = gbuf.plens[lane] as usize;
    let suf = &body_needle[plen..];
    let suf_dst = &mut buf[..suf.len()];
    lz_view.decode_row(row_idx, suf_dst);
    if suf_dst != suf {
        return false;
    }
    if plen == 0 {
        return true;
    }
    delta16_backward_walk(
        &gbuf.rlens,
        &gbuf.plens,
        fp.cp_len(),
        lane,
        plen,
        |k, pk, needed| {
            let pref = &body_needle[pk..needed];
            let pref_dst = &mut buf[..pref.len()];
            if lz_view.decode_row_prefix(base + k, pref_dst) == pref.len() && pref_dst == pref {
                ControlFlow::Continue(())
            } else {
                ControlFlow::Break(false)
            }
        },
    )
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
    if body_needle.len() <= ROW_LZ_EQ_STACK_BUF_BYTES {
        let mut stack_buf = [0u8; ROW_LZ_EQ_STACK_BUF_BYTES];
        return Ok(eq_framed_row_lz_with_buf(
            lz_view,
            fp,
            row_idx,
            (lens, plens),
            body_needle,
            &mut stack_buf,
        ));
    }
    Ok(super::filter::with_decode_scratch(|buf| {
        if buf.len() < body_needle.len() {
            buf.resize(body_needle.len(), 0);
        }
        eq_framed_row_lz_with_buf(lz_view, fp, row_idx, (lens, plens), body_needle, buf)
    }))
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
        let base = g * PACKED_GROUP_SIZE;
        eq_framed_lane(
            &rbuf.lens,
            fp.cp_len(),
            lane,
            body_needle,
            |suf| ctx.row_starts_with(row_idx, rbuf.spans[lane], suf),
            |k, pref| ctx.row_starts_with(base + k, rbuf.spans[k], pref),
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
            table.early_exit_eq::<false>(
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
                table.early_exit_eq::<false>(
                    sym_view.stream,
                    tok_offs[lane]..tok_offs[lane + 1],
                    suf,
                )
            },
            |k, pref| {
                table.early_exit_starts_with::<false>(
                    sym_view.stream,
                    tok_offs[k]..tok_offs[k + 1],
                    pref,
                )
            },
        )
    }))
}

#[cfg(test)]
mod tests {
    use crate::page::layout::{AnchorMode, ResidualMode};
    use crate::{CodecConfig, DecodeOptions, EncodeInput, FrseCodec, FrsePage};

    fn make_row_lz_dataset(row_count: usize, long_rows: bool, sorted_prefix: bool) -> Vec<Vec<u8>> {
        // Each row repeats a row-unique 48-byte pseudo-random-like token many times so `RowLz`'s
        // intra-row back-references crush it far beyond a 16-byte `Symbol` dictionary.
        let repeat_count = if long_rows { 32 } else { 10 };
        (0..row_count)
            .map(|i| {
                let mut row = Vec::new();
                if sorted_prefix {
                    // Unique 140-byte prefix per 2-row pair (32 distinct prefixes across 64 rows,
                    // too many for LongPrefix but huge adjacent LCP for Delta16).
                    let pair = i / 2;
                    let mut x = (pair as u64).wrapping_mul(0x517C_C1B7_2722_0A95) ^ 0x1357_9BDF;
                    for _ in 0..140 {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        row.push(b'a' + (x.to_le_bytes()[0] % 26));
                    }
                    row.push(b':');
                }
                let mut token = Vec::with_capacity(48);
                let mut x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_1234_5678;
                for _ in 0..48 {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    token.push(b'!' + (x.to_le_bytes()[0] % 90));
                }
                for _ in 0..repeat_count {
                    row.extend_from_slice(&token);
                }
                row.extend_from_slice(format!("|seq={i:05}").as_bytes());
                row
            })
            .collect()
    }

    fn verify_row_lz_eq(rows: &[Vec<u8>], validity: Option<&[u8]>, expected_anchor: AnchorMode) {
        let refs: Vec<&[u8]> = rows.iter().map(Vec::as_slice).collect();
        let input = match validity {
            Some(bm) => EncodeInput::slices(&refs).with_validity(bm),
            None => EncodeInput::slices(&refs),
        };
        let cfg = CodecConfig::default().with_whole_dictionary(false);
        let buf = FrseCodec::with_config(cfg)
            .encode_with(input)
            .expect("encode RowLz page");
        let page = FrsePage::open(buf.as_bytes(), &DecodeOptions::new()).expect("valid page");
        assert_eq!(page.residual_mode(), ResidualMode::RowLz);
        assert_eq!(page.anchor_mode(), expected_anchor);

        let view = page.rows();
        for (i, expected) in rows.iter().enumerate() {
            let row_id = u32::try_from(i).expect("fits");
            let is_valid = validity.is_none_or(|bm| ((bm[i >> 3] >> (i & 7)) & 1) != 0);
            if !is_valid {
                assert!(!view.eq(row_id, expected).expect("eq null"));
                assert!(!view.ne(row_id, expected).expect("ne null"));
                continue;
            }
            assert!(view.eq(row_id, expected).expect("eq exact"), "row {i}");
            assert!(!view.ne(row_id, expected).expect("ne exact"), "row {i}");

            let mut bad_end = expected.clone();
            let last = bad_end.len() - 1;
            bad_end[last] ^= 0x01;
            assert!(!view.eq(row_id, &bad_end).expect("eq bad end"), "row {i}");
            assert!(view.ne(row_id, &bad_end).expect("ne bad end"), "row {i}");

            let mut bad_start = expected.clone();
            bad_start[0] ^= 0x01;
            assert!(
                !view.eq(row_id, &bad_start).expect("eq bad start"),
                "row {i}"
            );
            assert!(
                !view
                    .eq(row_id, &expected[..expected.len() - 1])
                    .expect("eq shorter"),
                "row {i}"
            );
        }
    }

    #[test]
    fn row_lz_eq_reuses_stack_and_tls_scratch_for_direct_and_delta16() {
        let mut validity = vec![0xFFu8; 64usize.div_ceil(8)];
        validity[0] &= !(1u8 << 3);
        validity[2] &= !(1u8 << 5);

        let short_direct = make_row_lz_dataset(64, false, false);
        assert!(short_direct[0].len() <= super::ROW_LZ_EQ_STACK_BUF_BYTES);
        verify_row_lz_eq(&short_direct, Some(&validity), AnchorMode::Direct);

        let long_direct = make_row_lz_dataset(64, true, false);
        assert!(long_direct[0].len() > super::ROW_LZ_EQ_STACK_BUF_BYTES);
        verify_row_lz_eq(&long_direct, Some(&validity), AnchorMode::Direct);

        let short_delta = make_row_lz_dataset(64, false, true);
        assert!(short_delta[0].len() <= super::ROW_LZ_EQ_STACK_BUF_BYTES);
        verify_row_lz_eq(&short_delta, Some(&validity), AnchorMode::Delta16);

        let long_delta = make_row_lz_dataset(64, true, true);
        assert!(long_delta[0].len() > super::ROW_LZ_EQ_STACK_BUF_BYTES);
        verify_row_lz_eq(&long_delta, Some(&validity), AnchorMode::Delta16);
    }
}
