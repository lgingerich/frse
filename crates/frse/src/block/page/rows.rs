//! Zero-copy `O(1)` per-row metadata and predicate view ([`PageRows`]).

use std::ops::Range;

use super::{
    FramedPrefixView, FrsePage, ParsedRadixMeta, PrefixCursor, RadixGroupCtx, RadixPayloadView,
    RawPayloadView, SymbolPayloadView, compute_radix_group_spans, with_page_radix_exceptions,
    with_page_symbol_table,
};
use crate::block::anchor_view::AnchorView;
use crate::block::layout::{ResidualLayout, ValidatedLayout};
use crate::codecs::mini_block::{MINI_BLOCK_ROWS, MiniBlockIdsView};
use crate::codecs::radix::PackedAlphabet;
use crate::codecs::symbol::symbol_early_exit_eq;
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
        match self.page.layout {
            ValidatedLayout::WholeDictionary {
                header,
                symbol_table,
                anchors,
                ids,
                ..
            } => {
                let anchor_view = AnchorView::open_trusted(
                    header.anchor_encoding(),
                    anchors.slice(self.page.bytes),
                    symbol_table.map(|s| s.slice(self.page.bytes)),
                )?;
                let ids_view = MiniBlockIdsView::open_trusted(
                    ids.slice(self.page.bytes),
                    header.num_rows,
                    anchor_view.len(),
                )?;
                Ok(anchor_view.entry_len(ids_view.id_at(row_id as usize)))
            }
            ValidatedLayout::Framed {
                header, row_lens, ..
            } => {
                let lens = IndexedPackedU32::open_trusted(
                    row_lens.slice(self.page.bytes),
                    header.num_rows,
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
                symbol_table,
                anchors,
                ids,
                ..
            } => {
                let anchor_view =
                    self.page
                        .open_anchors(header.anchor_encoding(), symbol_table, anchors)?;
                let ids_view = MiniBlockIdsView::open_trusted(
                    ids.slice(self.page.bytes),
                    header.num_rows,
                    anchor_view.len(),
                )?;
                let mut dict_lens = Vec::new();
                let use_table =
                    anchor_view.as_flat().is_none() && len >= anchor_view.len() as usize;
                if use_table {
                    anchor_view.materialize_lens(&mut dict_lens);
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
                            anchor_view.entry_len(id)
                        };
                    }
                    row += take;
                    out_pos += take;
                }
            }
            ValidatedLayout::Framed {
                header, row_lens, ..
            } => {
                let lens = IndexedPackedU32::open_trusted(
                    row_lens.slice(self.page.bytes),
                    header.num_rows,
                )?;
                unpack_packed_u32_range(&lens, range.start as usize..range.end as usize, output);
            }
        }
        Ok(())
    }

    /// SQL equality `row[row_id] = needle` (`false` for `NULL` rows) in `O(1)` / early-exit time.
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
                symbol_table,
                anchors,
                ids,
                ..
            } => {
                let anchor_view = AnchorView::open_trusted(
                    header.anchor_encoding(),
                    anchors.slice(self.page.bytes),
                    symbol_table.map(|s| s.slice(self.page.bytes)),
                )?;
                let ids_view = MiniBlockIdsView::open_trusted(
                    ids.slice(self.page.bytes),
                    header.num_rows,
                    anchor_view.len(),
                )?;
                Ok(anchor_view.entry_eq(ids_view.id_at(row_idx), needle))
            }
            ValidatedLayout::Framed {
                header,
                prefix,
                row_lens,
                residuals,
                ..
            } => {
                let lens = IndexedPackedU32::open_trusted(
                    row_lens.slice(self.page.bytes),
                    header.num_rows,
                )?;
                let rlen = lens.value_at(row_idx) as usize;
                if rlen != needle.len() {
                    return Ok(false);
                }
                let prefix_view =
                    FramedPrefixView::open_trusted(prefix, self.page.bytes, header.num_rows);
                let plen = prefix_view.row_prefix_len(row_idx);
                let mut pfx_cursor = PrefixCursor::new();
                let pfx = pfx_cursor.row_prefix(prefix_view, row_idx, plen, None);
                if !needle.starts_with(pfx) {
                    return Ok(false);
                }
                let remaining = &needle[plen..];
                if remaining.is_empty() {
                    return Ok(true);
                }
                eq_framed_residual(self.page, row_id, lens, prefix_view, residuals, remaining)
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

fn eq_framed_residual(
    page: FrsePage<'_>,
    row_id: u32,
    lens: IndexedPackedU32<'_>,
    prefix_view: FramedPrefixView<'_>,
    residuals: ResidualLayout,
    remaining: &[u8],
) -> Result<bool, FrseError> {
    let row_idx = row_id as usize;
    let num_rows = page.row_count();
    match residuals {
        ResidualLayout::Empty => Ok(false),
        ResidualLayout::Raw { payload } => {
            let raw_view =
                RawPayloadView::open_trusted(prefix_view, payload.slice(page.bytes), num_rows)?;
            let off = raw_view.row_offset(lens, prefix_view, row_idx);
            Ok(&raw_view.payload[off..off + remaining.len()] == remaining)
        }
        ResidualLayout::Symbol {
            symbol_table,
            payload,
        } => {
            let sym_view = SymbolPayloadView::open_trusted(payload.slice(page.bytes), num_rows)?;
            let tok_start = sym_view.tok_counts.offset_at(row_idx) as usize;
            let tok_len = sym_view.tok_counts.value_at(row_idx) as usize;
            Ok(with_page_symbol_table(
                symbol_table.slice(page.bytes),
                |table| {
                    symbol_early_exit_eq(
                        table,
                        sym_view.stream,
                        tok_start..tok_start + tok_len,
                        remaining,
                    )
                },
            ))
        }
        ResidualLayout::Radix {
            mode,
            meta,
            exceptions,
            payload,
        } => eq_framed_radix(
            page,
            row_id,
            lens,
            prefix_view,
            mode,
            meta,
            exceptions,
            payload,
            remaining,
        ),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal single-row radix equality helper"
)]
fn eq_framed_radix(
    page: FrsePage<'_>,
    row_id: u32,
    lens: IndexedPackedU32<'_>,
    prefix_view: FramedPrefixView<'_>,
    mode: crate::block::ResidualMode,
    meta: crate::block::layout::SectionSpan,
    exceptions: Option<crate::block::layout::SectionSpan>,
    payload: crate::block::layout::SectionSpan,
    remaining: &[u8],
) -> Result<bool, FrseError> {
    let num_rows = page.row_count();
    let row_idx = row_id as usize;
    let parsed_meta = ParsedRadixMeta::parse(mode, meta.slice(page.bytes))?;
    let radix_view = RadixPayloadView::open_trusted(payload.slice(page.bytes), num_rows)?;
    with_page_radix_exceptions(exceptions, page.bytes, num_rows as usize, |exc| {
        if let Some(raw_exc) = exc.and_then(|e| e.get(row_id)) {
            return raw_exc == remaining;
        }
        let group_index = row_idx >> BITMAP_WORD_SHIFT;
        let lane = row_idx & BITMAP_WORD_MASK;
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut res_lens = [0u32; PACKED_GROUP_SIZE];
        let glen = lens.unpack_group(group_index, &mut rlen_buf);
        prefix_view.unpack_group_prefix_lens(group_index, glen, &mut plen_buf);
        for i in 0..glen {
            res_lens[i] = rlen_buf[i] - plen_buf[i];
        }
        let mut spans = [(0usize, 0usize); PACKED_GROUP_SIZE];
        compute_radix_group_spans(
            RadixGroupCtx {
                radix_view,
                meta: &parsed_meta,
                exceptions: exc,
                validity: page.page_validity(),
                row_count: num_rows as usize,
            },
            group_index,
            &res_lens,
            &mut spans,
        );
        let (pstart, pend) = spans[lane];
        let packed = &radix_view.payload[pstart..pend];
        match &parsed_meta {
            ParsedRadixMeta::Nibble16 { alphabet } => remaining
                .iter()
                .enumerate()
                .all(|(i, &b)| alphabet.byte_at_index(packed, i) == b),
            ParsedRadixMeta::Radix64 { alphabet } => remaining
                .iter()
                .enumerate()
                .all(|(i, &b)| alphabet.byte_at_index(packed, i) == b),
            ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
                let mut buf = [0u8; 64];
                let tlen = usize::from(skeleton.total_len());
                skeleton.decode_row_scalar(packed, alphabet, &mut buf[..tlen]);
                &buf[..tlen] == remaining
            }
        }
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
