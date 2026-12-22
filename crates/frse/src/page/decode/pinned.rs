//! Prepared pinned decoder handle ([`FrsePinnedPage`]) that unpacks page-level metadata
//! (`SymbolTable` + compact 16-byte [`InlineSymEntry`] table, `WholeDictionary` views/data, or
//! `Radix` metadata/exceptions) once per page so repeated `all`, `all_views`, `row`, `row_into`,
//! `indices`, and `indices_views` calls bypass per-call TLS lookup and setup overhead.

use std::fmt;
use std::ops::Range;

use super::framed::{
    Delta16SymSrc, decode_delta16_radix_range, decode_delta16_raw_range,
    decode_delta16_row_lz_range, decode_delta16_symbol_range, decode_direct_radix_range,
    decode_direct_raw_range, decode_direct_row_lz_range, decode_direct_symbol_range,
};
use super::gather::{checked_next_offset, gather_whole_dict_ids, precompute_gather_offsets};
use super::single_row::{GatherViewsSink, RowTargets, decode_framed_row_from_group};
use super::views::{
    ViewsOut, build_flat_dict_views, decode_constant_indices_views, decode_constant_range_views,
    decode_delta16_radix_views, decode_delta16_symbol_views, decode_direct_radix_views,
    decode_direct_raw_views, decode_direct_row_lz_views, decode_direct_symbol_views,
    decode_range_views_inline_scratch_with, decode_range_views_tiled, gather_dict_views_indices,
    gather_dict_views_range, is_inline_only_o1, make_german_view_padded, measure_gather_views,
};
use super::whole_dict::{DictBacking, FlatDictSlice, SmallDictTable};
use super::{
    PageDecoder, RangeOut, constant_range_byte_len, decode_constant_indices, decode_constant_range,
    resize_for_overwrite_u32, resize_zeroed_u32, unpack_all_offsets,
};
use crate::codecs::mini_block::{IdRangeRun, MiniBlockIdsView};
use crate::codecs::radix::RadixExceptions;
use crate::codecs::row_lz::RowLzPayloadView;
use crate::codecs::symbol::{InlineSymEntry, SymbolTable};
use crate::errors::FrseError;
use crate::page::layout::ResidualLayout;
use crate::page::repr::{
    ConstantPage, FramedPage, FrsePage, GroupLens, PageKind, PageValidity, ParsedRadixMeta,
    RadixGroupBuf, RadixGroupCtx, RadixPayloadView, RawPayloadView, SymbolPayloadView,
    WholeDictPage,
};
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::narrow;
use crate::util::slop::{SIMD_SLOP, with_slop_vec};
use crate::util::wire::{PACKED_GROUP_SIZE, WireReader};

/// Prepared, reusable decoder handle over a borrowed [`FrsePage`].
///
/// Created via [`FrsePage::into_pinned`], this pre-unpacks the page's symbol dictionary (plus a
/// compact 16-byte L1 inline lookup table for single-row random access and `indices`/`indices_views`
/// gathers), `WholeDictionary` `u128` views, or `Radix` metadata/exceptions once, eliminating
/// per-call TLS lookup and section re-parsing on warm decode, random-access, and `take()` loops.
pub struct FrsePinnedPage<'a> {
    page: FrsePage<'a>,
    state: PinnedState<'a>,
}

impl fmt::Debug for FrsePinnedPage<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = match &self.state {
            PinnedState::Empty => "Empty",
            PinnedState::Constant(_) => "Constant",
            PinnedState::WholeDict(_) => "WholeDict",
            PinnedState::FramedRaw { .. } => "FramedRaw",
            PinnedState::FramedSymbol(_) => "FramedSymbol",
            PinnedState::FramedRadix(_) => "FramedRadix",
            PinnedState::FramedRowLz { .. } => "FramedRowLz",
        };
        f.debug_struct("FrsePinnedPage")
            .field("page", &self.page)
            .field("state", &state)
            .finish()
    }
}

struct PinnedWholeDict<'a> {
    ids: MiniBlockIdsView<'a>,
    validity: PageValidity<'a>,
    backing: DictBacking<'a>,
    offsets: Vec<u32>,
    dict_views: Vec<u128>,
    dict_has_outlined: bool,
    small: SmallDictTable,
}

struct PinnedFramedSymbol<'a> {
    fp: FramedPage<'a>,
    row_lens: IndexedPackedU32<'a>,
    plens: Option<IndexedPackedU32<'a>>,
    sym_view: SymbolPayloadView<'a>,
    table: Box<SymbolTable>,
    inline_entries: Vec<InlineSymEntry>,
    all_inline: bool,
}

struct PinnedFramedRadix<'a> {
    fp: FramedPage<'a>,
    row_lens: IndexedPackedU32<'a>,
    plens: Option<IndexedPackedU32<'a>>,
    meta: Box<ParsedRadixMeta>,
    radix_view: RadixPayloadView<'a>,
    exceptions: Option<Box<RadixExceptions>>,
}

enum PinnedState<'a> {
    Empty,
    Constant(ConstantPage<'a>),
    WholeDict(Box<PinnedWholeDict<'a>>),
    FramedRaw {
        fp: FramedPage<'a>,
        row_lens: IndexedPackedU32<'a>,
        plens: Option<IndexedPackedU32<'a>>,
        raw_view: RawPayloadView<'a>,
    },
    FramedSymbol(Box<PinnedFramedSymbol<'a>>),
    FramedRadix(Box<PinnedFramedRadix<'a>>),
    FramedRowLz {
        fp: FramedPage<'a>,
        row_lens: IndexedPackedU32<'a>,
        plens: Option<IndexedPackedU32<'a>>,
        lz_view: RowLzPayloadView<'a>,
    },
}

impl<'a> PinnedWholeDict<'a> {
    fn prepare(wd: WholeDictPage<'a>) -> Result<Option<Self>, FrseError> {
        let dict_count = wd.dict_count() as usize;
        if dict_count == 0 {
            return Ok(None);
        }
        let ids = wd.ids_view()?;
        let validity = wd.page.page_validity();
        let (backing, offsets, dict_views, dict_has_outlined) = if let (Some(flat_bytes), _) =
            wd.flat_payload()
        {
            let dict_row_lens = wd.dict_row_lens()?;
            let mut dict_views = Vec::new();
            let has_outlined =
                build_flat_dict_views(flat_bytes, dict_row_lens, dict_count, 0, &mut dict_views)?;
            let mut offsets = Vec::new();
            let _ = unpack_all_offsets(&dict_row_lens, dict_count, &mut offsets);
            (
                DictBacking::Borrowed(flat_bytes),
                offsets,
                dict_views,
                has_outlined,
            )
        } else {
            let mut dict_data = Vec::new();
            let mut dict_offsets = Vec::new();
            PageDecoder::new(wd.dict_page()).range(
                0..wd.dict_count(),
                &mut dict_data,
                &mut dict_offsets,
            )?;
            let pow2 = dict_count.next_power_of_two();
            let mut dict_views = Vec::with_capacity(pow2);
            let mut has_outlined = false;
            for i in 0..dict_count {
                let s = dict_offsets[i] as usize;
                let e = dict_offsets[i + 1] as usize;
                if e > dict_data.len() {
                    return Err(FrseError::CorruptBlock {
                        detail: "WholeDictionary entry span exceeds decoded dictionary",
                    });
                }
                let len = e.checked_sub(s).ok_or(FrseError::CorruptBlock {
                    detail: "WholeDictionary offsets are non-monotonic",
                })?;
                let (view, outlined) = make_german_view_padded(&dict_data, s, len, 0, narrow(s));
                has_outlined |= outlined;
                dict_views.push(view);
            }
            dict_views.resize(pow2, 0u128);
            (
                DictBacking::Owned(dict_data),
                dict_offsets,
                dict_views,
                has_outlined,
            )
        };
        let dict = FlatDictSlice {
            data: backing.as_slice(),
            offsets: &offsets,
        };
        let small = SmallDictTable::from_dict(dict);
        Ok(Some(Self {
            ids,
            validity,
            backing,
            offsets,
            dict_views,
            dict_has_outlined,
            small,
        }))
    }

    #[inline]
    fn range_byte_len(&self, range: Range<u32>) -> usize {
        let offsets = &self.offsets;
        let dict_count = offsets.len() - 1;
        let mut total = 0usize;
        self.ids
            .for_each_range_runs(range.start as usize..range.end as usize, |run| match run {
                IdRangeRun::Repeat { id, count } => {
                    let i = (id as usize).min(dict_count.saturating_sub(1));
                    let len = (offsets[i + 1] - offsets[i]) as usize;
                    total += len * count;
                }
                IdRangeRun::Slice(chunk) => {
                    for &id in chunk {
                        let i = (id as usize).min(dict_count.saturating_sub(1));
                        total += (offsets[i + 1] - offsets[i]) as usize;
                    }
                }
            });
        total
    }

    #[inline]
    fn decode_range(&self, range: Range<u32>, out: RangeOut<'_>, exact_bytes: usize) -> u32 {
        let dict = FlatDictSlice {
            data: self.backing.as_slice(),
            offsets: &self.offsets,
        };
        self.small
            .decode_range(dict, self.ids, range, out, exact_bytes)
    }

    #[inline]
    fn entry_slice(&self, dict_id: u32) -> Result<&[u8], FrseError> {
        let i = dict_id as usize;
        if i + 1 >= self.offsets.len() {
            return Err(FrseError::CorruptBlock {
                detail: "WholeDictionary ID out of bounds",
            });
        }
        let s = self.offsets[i] as usize;
        let e = self.offsets[i + 1] as usize;
        self.backing
            .as_slice()
            .get(s..e)
            .ok_or(FrseError::CorruptBlock {
                detail: "WholeDictionary entry span out of bounds",
            })
    }
}

impl<'a> PinnedFramedRadix<'a> {
    #[inline(always)]
    fn ctx(&self) -> RadixGroupCtx<'_> {
        RadixGroupCtx {
            radix_view: self.radix_view,
            meta: &self.meta,
            exceptions: self.exceptions.as_deref(),
            validity: self.fp.validity(),
            cp: self.fp.const_prefix(),
            row_count: self.fp.num_rows(),
        }
    }
}

impl<'a> PinnedState<'a> {
    fn prepare_framed(fp: FramedPage<'a>) -> Result<Self, FrseError> {
        let row_lens = fp.row_lens()?;
        let plens = fp.delta16_prefix_lens()?;
        match fp.layout.residuals {
            ResidualLayout::Empty => Ok(Self::Empty),
            ResidualLayout::Raw { payload } => Ok(Self::FramedRaw {
                fp,
                row_lens,
                plens,
                raw_view: fp.raw_view(payload)?,
            }),
            ResidualLayout::Symbol {
                symbol_table,
                payload,
            } => {
                let sym_view = fp.symbol_view(payload)?;
                let mut reader = WireReader::new(fp.slice(symbol_table));
                let mut table = Box::new(SymbolTable::empty());
                table.reload_from_wire(&mut reader)?;
                let (inline_entries, all_inline) = table.build_inline_entries();
                Ok(Self::FramedSymbol(Box::new(PinnedFramedSymbol {
                    fp,
                    row_lens,
                    plens,
                    sym_view,
                    table,
                    inline_entries,
                    all_inline,
                })))
            }
            ResidualLayout::Radix {
                mode,
                meta,
                exceptions,
                payload,
            } => {
                let parsed_meta = Box::new(ParsedRadixMeta::parse(mode, fp.slice(meta))?);
                let radix_view = RadixPayloadView::open_trusted(fp.slice(payload), fp.num_rows())?;
                let parsed_exc = match exceptions {
                    Some(span) => {
                        let mut reader = WireReader::new(fp.slice(span));
                        let ex = RadixExceptions::read_wire(&mut reader, fp.num_rows() as usize)?;
                        reader.finish()?;
                        Some(Box::new(ex))
                    }
                    None => None,
                };
                Ok(Self::FramedRadix(Box::new(PinnedFramedRadix {
                    fp,
                    row_lens,
                    plens,
                    meta: parsed_meta,
                    radix_view,
                    exceptions: parsed_exc,
                })))
            }
            ResidualLayout::RowLz { payload } => Ok(Self::FramedRowLz {
                fp,
                row_lens,
                plens,
                lz_view: fp.row_lz_view(payload)?,
            }),
        }
    }
}

impl<'a> FrsePinnedPage<'a> {
    /// Prepare a pinned decoder handle from `page`.
    ///
    /// # Errors
    /// Returns [`FrseError`] if an unvalidated (`open_trusted`) page contains corrupt inner
    /// metadata.
    pub(crate) fn new(page: FrsePage<'a>) -> Result<Self, FrseError> {
        if page.row_count() == 0 || page.total_raw_bytes() == 0 {
            return Ok(Self {
                page,
                state: PinnedState::Empty,
            });
        }
        let state = match page.kind() {
            PageKind::WholeDict(wd) => match PinnedWholeDict::prepare(wd)? {
                Some(prepared) => PinnedState::WholeDict(Box::new(prepared)),
                None => PinnedState::Empty,
            },
            PageKind::Constant(c) => PinnedState::Constant(c),
            PageKind::Framed(fp) => PinnedState::prepare_framed(fp)?,
        };
        Ok(Self { page, state })
    }

    /// Borrow the underlying [`FrsePage`].
    #[inline(always)]
    #[must_use]
    pub const fn page(&self) -> FrsePage<'a> {
        self.page
    }

    /// Decode the entire page sequentially into reusable `output` and `row_offsets`.
    ///
    /// # Panics
    /// Panics only if a trusted wire buffer contains corrupt inner payloads.
    pub fn all(&self, output: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        let row_count = self.page.row_count() as usize;
        let total_raw = self.page.total_raw_bytes() as usize;
        if row_count == 0 || total_raw == 0 || matches!(self.state, PinnedState::Empty) {
            output.clear();
            resize_zeroed_u32(row_offsets, row_count + 1);
            return;
        }
        resize_for_overwrite_u32(row_offsets, row_count + 1);
        let written = with_slop_vec(output, 0, total_raw, |buf| {
            self.decode_range_into(0..self.page.row_count(), buf, row_offsets, total_raw)
                .expect("total_raw_bytes and row_count + 1 are exact")
        });
        debug_assert_eq!(written as usize, total_raw);
    }

    /// Decode a contiguous slice `range` of rows into reusable flat `output` and `row_offsets`.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if `range` is inverted or exceeds
    /// `page.row_count()`.
    pub fn range(
        &self,
        range: Range<u32>,
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), FrseError> {
        FrseError::check_range(&range, self.page.row_count())?;
        let count = (range.end - range.start) as usize;
        if count == 0
            || self.page.total_raw_bytes() == 0
            || matches!(self.state, PinnedState::Empty)
        {
            output.clear();
            resize_zeroed_u32(row_offsets, count + 1);
            return Ok(());
        }
        let range_bytes = self.range_byte_len(range.clone())?;
        if range_bytes == 0 {
            output.clear();
            resize_zeroed_u32(row_offsets, count + 1);
            return Ok(());
        }
        range_bytes
            .checked_add(SIMD_SLOP)
            .ok_or(FrseError::LimitExceeded {
                detail: "decoded output length overflow",
            })?;
        resize_for_overwrite_u32(row_offsets, count + 1);
        let result = with_slop_vec(output, 0, range_bytes, |buf| {
            self.decode_range_into(range, buf, row_offsets, range_bytes)
        });
        match result {
            Ok(written) => {
                debug_assert_eq!(written as usize, range_bytes);
                Ok(())
            }
            Err(err) => {
                output.clear();
                Err(err)
            }
        }
    }

    /// Decode the entire page directly into `output` and 16-byte little-endian German-string views
    /// (`out_views`), using `buffer_id` for out-of-line (`len > 12`) entries.
    ///
    /// # Panics
    /// Panics only if a trusted wire buffer contains corrupt inner payloads.
    pub fn all_views(
        &self,
        buffer_id: u32,
        output: &mut Vec<u8>,
        out_views: &mut Vec<u128>,
    ) -> bool {
        self.range_views(0..self.page.row_count(), buffer_id, output, out_views)
            .expect("0..row_count is always in bounds")
    }

    /// Decode a contiguous slice `range` of rows directly into `output` and 16-byte little-endian
    /// German-string views (`out_views`), using `buffer_id` for out-of-line (`len > 12`) entries.
    ///
    /// For `WholeDictionary` pages, emits zero-expansion views directly from precomputed
    /// dictionary views and places only the deduplicated dictionary bytes into `output`.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if `range` is inverted or exceeds
    /// `page.row_count()`.
    pub fn range_views(
        &self,
        range: Range<u32>,
        buffer_id: u32,
        output: &mut Vec<u8>,
        out_views: &mut Vec<u128>,
    ) -> Result<bool, FrseError> {
        FrseError::check_range(&range, self.page.row_count())?;
        out_views.clear();
        let count = (range.end - range.start) as usize;
        if count == 0 {
            output.clear();
            return Ok(false);
        }
        if self.page.total_raw_bytes() == 0 || matches!(self.state, PinnedState::Empty) {
            output.clear();
            out_views.resize(count, 0u128);
            return Ok(false);
        }
        if let PinnedState::Constant(c) = self.state {
            return Ok(decode_constant_range_views(
                c, range, buffer_id, output, out_views,
            ));
        }
        if let PinnedState::WholeDict(wd) = &self.state {
            return Ok(range_views_whole_dict(
                wd, range, buffer_id, output, out_views,
            ));
        }
        let range_bytes = self.range_byte_len(range.clone())?;
        if range_bytes == 0 {
            output.clear();
            out_views.resize(count, 0u128);
            return Ok(false);
        }
        out_views.reserve(count);
        if is_inline_only_o1(self.page, range_bytes)? {
            output.clear();
            decode_range_views_inline_scratch_with(
                buffer_id,
                range_bytes,
                out_views,
                |views_out| self.decode_framed_range_views_into(range, views_out),
            )?;
            debug_assert_eq!(out_views.len(), count);
            return Ok(false);
        }
        let result = with_slop_vec(output, 0, range_bytes, |buf| {
            self.decode_framed_range_views_into(
                range,
                ViewsOut {
                    buffer_id,
                    exact_len: narrow(range_bytes),
                    inline_scratch: false,
                    output: buf,
                    views: out_views,
                },
            )
        });
        let has_outlined = match result {
            Ok(outlined) => outlined,
            Err(err) => {
                output.clear();
                return Err(err);
            }
        };
        debug_assert_eq!(out_views.len(), count);
        if !has_outlined {
            output.clear();
        }
        Ok(has_outlined)
    }

    /// Strict `O(|row_i|)` random-access decode of a single row into a reusable `Vec<u8>`.
    ///
    /// Returns `Ok(true)` if `row_id` is non-null (writing its bytes into `output`), or
    /// `Ok(false)` if `row_id` is `NULL` (clearing `output`).
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= page.row_count()`.
    #[inline]
    pub fn row(&self, row_id: u32, output: &mut Vec<u8>) -> Result<bool, FrseError> {
        if row_id >= self.page.row_count() {
            return Err(FrseError::id_out_of_bounds(row_id));
        }
        output.clear();
        let row_idx = row_id as usize;
        if !self.page.is_row_valid(row_idx) {
            return Ok(false);
        }
        match &self.state {
            PinnedState::Empty => Ok(true),
            PinnedState::Constant(c) => {
                output.extend_from_slice(c.value());
                Ok(true)
            }
            PinnedState::WholeDict(wd) => {
                let did = wd.ids.id_at(row_idx);
                let entry = wd.entry_slice(did)?;
                output.extend_from_slice(entry);
                Ok(true)
            }
            PinnedState::FramedSymbol(sym) if sym.plens.is_none() => {
                decode_row_symbol_direct(sym, row_idx, output);
                Ok(true)
            }
            PinnedState::FramedRaw {
                fp,
                row_lens,
                plens: None,
                raw_view,
            } if fp.const_prefix().is_empty() => {
                let (off, len) = row_lens.offset_and_len_at(row_idx);
                if len > 0 {
                    let s = off as usize;
                    let slice =
                        raw_view
                            .data
                            .get(s..s + len as usize)
                            .ok_or(FrseError::CorruptBlock {
                                detail: "raw row span exceeds payload",
                            })?;
                    output.extend_from_slice(slice);
                }
                Ok(true)
            }
            PinnedState::FramedRowLz {
                fp,
                row_lens,
                plens: None,
                lz_view,
            } => {
                decode_row_lz_direct(fp.const_prefix(), *row_lens, *lz_view, row_idx, output);
                Ok(true)
            }
            _ => {
                let len = self.framed_row_len(row_idx);
                if len == 0 {
                    return Ok(true);
                }
                output.resize(len, 0);
                self.decode_framed_targets_pinned(RowTargets::Single {
                    row_id,
                    target: output,
                });
                Ok(true)
            }
        }
    }

    /// Strict `O(|row_i|)` exact-slice random-access decode directly into `output`.
    ///
    /// Returns `Ok(None)` if `row_id` is `NULL`, or `Ok(Some(len))` with the exact decoded byte
    /// length; bytes past `output[..len]` are never written.
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= page.row_count()`, or
    /// [`FrseError::BufferTooSmall`] if `output.len() < byte_len(row_id)`.
    #[inline]
    pub fn row_into(&self, row_id: u32, output: &mut [u8]) -> Result<Option<u32>, FrseError> {
        if row_id >= self.page.row_count() {
            return Err(FrseError::id_out_of_bounds(row_id));
        }
        let row_idx = row_id as usize;
        if !self.page.is_row_valid(row_idx) {
            return Ok(None);
        }
        match &self.state {
            PinnedState::Empty => Ok(Some(0)),
            PinnedState::Constant(c) => {
                let val = c.value();
                if output.len() < val.len() {
                    return Err(FrseError::buffer_too_small(val.len() as u64));
                }
                output[..val.len()].copy_from_slice(val);
                Ok(Some(narrow(val.len())))
            }
            PinnedState::WholeDict(wd) => {
                let did = wd.ids.id_at(row_idx);
                let entry = wd.entry_slice(did)?;
                if output.len() < entry.len() {
                    return Err(FrseError::buffer_too_small(entry.len() as u64));
                }
                output[..entry.len()].copy_from_slice(entry);
                Ok(Some(narrow(entry.len())))
            }
            PinnedState::FramedSymbol(sym) if sym.plens.is_none() => {
                decode_row_into_symbol_direct(sym, row_idx, output)
            }
            PinnedState::FramedRaw {
                fp,
                row_lens,
                plens: None,
                raw_view,
            } if fp.const_prefix().is_empty() => {
                decode_row_into_raw_direct(*row_lens, *raw_view, row_idx, output)
            }
            PinnedState::FramedRowLz {
                fp,
                row_lens,
                plens: None,
                lz_view,
            } => decode_row_into_lz_direct(fp.const_prefix(), *row_lens, *lz_view, row_idx, output),
            _ => {
                let len = self.framed_row_len(row_idx);
                if output.len() < len {
                    return Err(FrseError::buffer_too_small(len as u64));
                }
                if len > 0 {
                    self.decode_framed_targets_pinned(RowTargets::Single {
                        row_id,
                        target: &mut output[..len],
                    });
                }
                Ok(Some(narrow(len)))
            }
        }
    }

    /// Gather-decode arbitrary `row_ids` into reusable flat `output` and `row_offsets`.
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if any id is `>= page.row_count()`, or
    /// [`FrseError::OffsetOverflow`] if the gathered bytes exceed `u32::MAX`.
    pub fn indices(
        &self,
        row_ids: &[u32],
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), FrseError> {
        let row_count = self.page.row_count();
        for &id in row_ids {
            if id >= row_count {
                return Err(FrseError::id_out_of_bounds(id));
            }
        }
        row_offsets.clear();
        row_offsets.reserve(row_ids.len() + 1);
        row_offsets.push(0);
        if row_ids.is_empty()
            || self.page.total_raw_bytes() == 0
            || matches!(self.state, PinnedState::Empty)
        {
            output.clear();
            row_offsets.resize(row_ids.len() + 1, 0);
            return Ok(());
        }
        match &self.state {
            PinnedState::Empty => Ok(()),
            PinnedState::Constant(c) => decode_constant_indices(*c, row_ids, output, row_offsets),
            PinnedState::WholeDict(wd) => {
                output.clear();
                gather_whole_dict_ids(
                    wd.validity,
                    wd.ids,
                    row_ids,
                    output,
                    row_offsets,
                    |did, out| {
                        let entry = wd.entry_slice(did)?;
                        let next = checked_next_offset(out.len(), entry.len())?;
                        out.extend_from_slice(entry);
                        Ok(next)
                    },
                )
            }
            _ => {
                let lens = self.framed_row_lens();
                let validity = self.page.page_validity();
                let total_bytes =
                    precompute_gather_offsets(validity, lens, row_ids, 0, row_offsets)?;
                if total_bytes == 0 {
                    output.clear();
                    return Ok(());
                }
                with_slop_vec(output, 0, total_bytes, |buf| {
                    self.decode_framed_targets_pinned(RowTargets::Gather {
                        row_ids,
                        offsets: row_offsets,
                        output: buf,
                    });
                });
                Ok(())
            }
        }
    }

    /// Gather-decode arbitrary `row_ids` directly into `output` and 16-byte little-endian
    /// German-string views (`out_views`), using `buffer_id` for out-of-line (`len > 12`) entries.
    ///
    /// For `WholeDictionary` pages, gathers precomputed dictionary views directly and places only
    /// the deduplicated dictionary bytes into `output` when any selected row is out-of-line.
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if any id is `>= page.row_count()`, or
    /// [`FrseError::OffsetOverflow`] if the gathered bytes exceed `u32::MAX`.
    pub fn indices_views(
        &self,
        row_ids: &[u32],
        buffer_id: u32,
        output: &mut Vec<u8>,
        out_views: &mut Vec<u128>,
    ) -> Result<bool, FrseError> {
        let row_count = self.page.row_count();
        for &id in row_ids {
            if id >= row_count {
                return Err(FrseError::id_out_of_bounds(id));
            }
        }
        out_views.clear();
        if row_ids.is_empty() {
            output.clear();
            return Ok(false);
        }
        if self.page.total_raw_bytes() == 0 || matches!(self.state, PinnedState::Empty) {
            output.clear();
            out_views.resize(row_ids.len(), 0u128);
            return Ok(false);
        }
        out_views.reserve(row_ids.len());
        match &self.state {
            PinnedState::Empty => Ok(false),
            PinnedState::Constant(c) => Ok(decode_constant_indices_views(
                *c, row_ids, buffer_id, output, out_views,
            )),
            PinnedState::WholeDict(wd) => {
                let has_outlined = gather_dict_views_indices(
                    wd.validity,
                    wd.ids,
                    &wd.dict_views,
                    row_ids,
                    buffer_id,
                    out_views,
                )?;
                if wd.dict_has_outlined && has_outlined {
                    output.clear();
                    output.extend_from_slice(wd.backing.as_slice());
                    return Ok(true);
                }
                output.clear();
                Ok(false)
            }
            _ => self.indices_views_framed(row_ids, buffer_id, output, out_views),
        }
    }

    fn indices_views_framed(
        &self,
        row_ids: &[u32],
        buffer_id: u32,
        output: &mut Vec<u8>,
        out_views: &mut Vec<u128>,
    ) -> Result<bool, FrseError> {
        let lens = self.framed_row_lens();
        let validity = self.page.page_validity();
        let (total_bytes, has_outlined) = measure_gather_views(validity, lens, row_ids)?;
        if total_bytes == 0 {
            output.clear();
            out_views.resize(row_ids.len(), 0u128);
            return Ok(false);
        }
        if !has_outlined {
            output.clear();
            self.decode_framed_targets_pinned(RowTargets::GatherViews(GatherViewsSink {
                validity,
                lens,
                row_ids,
                buffer_id,
                base_offset: 0,
                output: None,
                out_views,
            }));
            return Ok(false);
        }
        with_slop_vec(output, 0, total_bytes, |buf| {
            self.decode_framed_targets_pinned(RowTargets::GatherViews(GatherViewsSink {
                validity,
                lens,
                row_ids,
                buffer_id,
                base_offset: 0,
                output: Some(buf),
                out_views,
            }));
        });
        Ok(true)
    }

    // ============================================================================================
    // Internal dispatch reusing canonical decode kernels with zero TLS lookup
    // ============================================================================================

    #[inline(always)]
    fn framed_row_lens(&self) -> IndexedPackedU32<'a> {
        match &self.state {
            PinnedState::FramedRaw { row_lens, .. } | PinnedState::FramedRowLz { row_lens, .. } => {
                *row_lens
            }
            PinnedState::FramedSymbol(sym) => sym.row_lens,
            PinnedState::FramedRadix(rad) => rad.row_lens,
            PinnedState::Empty | PinnedState::Constant(_) | PinnedState::WholeDict(_) => {
                unreachable!("framed_row_lens called on non-framed pinned page")
            }
        }
    }

    #[inline(always)]
    fn framed_row_len(&self, row_idx: usize) -> usize {
        self.framed_row_lens().value_at(row_idx) as usize
    }

    fn range_byte_len(&self, range: Range<u32>) -> Result<usize, FrseError> {
        if range.start == 0 && range.end == self.page.row_count() {
            return Ok(self.page.total_raw_bytes() as usize);
        }
        match &self.state {
            PinnedState::Empty => Ok(0),
            PinnedState::Constant(c) => constant_range_byte_len(*c, range),
            PinnedState::WholeDict(wd) => Ok(wd.range_byte_len(range)),
            _ => {
                let row_lens = self.framed_row_lens();
                let start_off = row_lens.offset_at(range.start as usize);
                let end_off = row_lens.offset_at(range.end as usize);
                end_off
                    .checked_sub(start_off)
                    .map(|len| len as usize)
                    .ok_or(FrseError::CorruptBlock {
                        detail: "row_lens range offsets are non-monotonic",
                    })
            }
        }
    }

    fn decode_range_into(
        &self,
        range: Range<u32>,
        output: &mut [u8],
        row_offsets: &mut [u32],
        exact_bytes: usize,
    ) -> Result<u32, FrseError> {
        row_offsets[0] = 0;
        let out = RangeOut {
            output,
            row_offsets,
        };
        let r = (range.start as usize)..(range.end as usize);
        match &self.state {
            PinnedState::Empty => Ok(0),
            PinnedState::Constant(c) => decode_constant_range(*c, range, out),
            PinnedState::WholeDict(wd) => Ok(wd.decode_range(range, out, exact_bytes)),
            PinnedState::FramedRaw {
                fp,
                row_lens,
                plens,
                raw_view,
            } => Ok(match *plens {
                Some(plens) => {
                    decode_delta16_raw_range(*raw_view, *row_lens, plens, fp.const_prefix(), r, out)
                }
                None => decode_direct_raw_range(*raw_view, *row_lens, fp.const_prefix(), r, out),
            }),
            PinnedState::FramedSymbol(sym) => Ok(match sym.plens {
                Some(plens) => decode_delta16_symbol_range(
                    Delta16SymSrc {
                        table: &sym.table,
                        sym_view: sym.sym_view,
                        row_lens: sym.row_lens,
                        plens,
                    },
                    sym.fp.const_prefix(),
                    r,
                    out,
                ),
                None => decode_direct_symbol_range(
                    &sym.table,
                    sym.sym_view,
                    sym.row_lens,
                    sym.fp.const_prefix(),
                    r,
                    out,
                ),
            }),
            PinnedState::FramedRadix(rad) => {
                let ctx = rad.ctx();
                Ok(match rad.plens {
                    None => decode_direct_radix_range(ctx, rad.row_lens, r, out),
                    Some(plens) => decode_delta16_radix_range(ctx, rad.row_lens, plens, r, out),
                })
            }
            PinnedState::FramedRowLz {
                fp,
                row_lens,
                plens,
                lz_view,
            } => Ok(match *plens {
                None => decode_direct_row_lz_range(*lz_view, *row_lens, fp.const_prefix(), r, out),
                Some(plens) => decode_delta16_row_lz_range(
                    *lz_view,
                    *row_lens,
                    plens,
                    fp.const_prefix(),
                    r,
                    out,
                ),
            }),
        }
    }

    fn decode_framed_range_views_into(
        &self,
        range: Range<u32>,
        views_out: ViewsOut<'_>,
    ) -> Result<bool, FrseError> {
        let r = (range.start as usize)..(range.end as usize);
        match &self.state {
            PinnedState::FramedRaw {
                fp,
                row_lens,
                plens: None,
                raw_view,
            } if fp.const_prefix().is_empty() => {
                decode_direct_raw_views(*raw_view, *row_lens, r, views_out)
            }
            PinnedState::FramedRowLz {
                fp,
                row_lens,
                plens: None,
                lz_view,
            } => decode_direct_row_lz_views(*lz_view, *row_lens, fp.const_prefix(), r, views_out),
            PinnedState::FramedSymbol(sym) => match sym.plens {
                None => decode_direct_symbol_views(
                    &sym.table,
                    sym.sym_view,
                    sym.row_lens,
                    sym.fp.const_prefix(),
                    r,
                    views_out,
                ),
                Some(plens) => decode_delta16_symbol_views(
                    Delta16SymSrc {
                        table: &sym.table,
                        sym_view: sym.sym_view,
                        row_lens: sym.row_lens,
                        plens,
                    },
                    sym.fp.const_prefix(),
                    r,
                    views_out,
                ),
            },
            PinnedState::FramedRadix(rad) => {
                let can_trust_cp_all_outlined = self.page.validated
                    && !rad.fp.layout.header.const_prefix_allows_empty()
                    && rad.fp.const_prefix().len() > 12
                    && matches!(rad.fp.validity(), PageValidity::AllValid);
                let ctx = rad.ctx();
                match rad.plens {
                    None => decode_direct_radix_views(
                        ctx,
                        rad.row_lens,
                        r,
                        can_trust_cp_all_outlined,
                        views_out,
                    ),
                    Some(plens) => decode_delta16_radix_views(
                        ctx,
                        (rad.row_lens, plens),
                        r,
                        can_trust_cp_all_outlined,
                        views_out,
                    ),
                }
            }
            _ => decode_range_views_tiled(self.page, range, views_out),
        }
    }

    fn decode_framed_targets_pinned(&self, targets: RowTargets<'_>) {
        match &self.state {
            PinnedState::Empty | PinnedState::Constant(_) | PinnedState::WholeDict(_) => {}
            PinnedState::FramedRaw {
                fp,
                row_lens,
                plens,
                raw_view,
            } => {
                decode_pinned_raw_targets(fp.const_prefix(), *row_lens, *plens, *raw_view, targets)
            }
            PinnedState::FramedSymbol(sym) => decode_pinned_symbol_targets(sym, targets),
            PinnedState::FramedRadix(rad) => decode_pinned_radix_targets(rad, targets),
            PinnedState::FramedRowLz {
                fp,
                row_lens,
                plens,
                lz_view,
            } => decode_pinned_lz_targets(fp.const_prefix(), *row_lens, *plens, *lz_view, targets),
        }
    }
}

#[inline]
fn range_views_whole_dict(
    wd: &PinnedWholeDict<'_>,
    range: Range<u32>,
    buffer_id: u32,
    output: &mut Vec<u8>,
    out_views: &mut Vec<u128>,
) -> bool {
    out_views.reserve((range.end - range.start) as usize);
    gather_dict_views_range(
        wd.ids,
        &wd.dict_views,
        range.start as usize..range.end as usize,
        buffer_id,
        out_views,
    );
    let has_outlined = wd.dict_has_outlined && out_views.iter().any(|&v| (v & 0xFFFF_FFFF) > 12);
    output.clear();
    if has_outlined {
        output.extend_from_slice(wd.backing.as_slice());
    }
    has_outlined
}

#[inline(always)]
fn decode_row_symbol_direct(sym: &PinnedFramedSymbol<'_>, row_idx: usize, output: &mut Vec<u8>) {
    let len = sym.row_lens.value_at(row_idx) as usize;
    if len == 0 {
        return;
    }
    let cp = sym.fp.const_prefix();
    if len <= cp.len() {
        output.extend_from_slice(&cp[..len]);
        return;
    }
    let tok_range = sym.sym_view.tok_span_at(row_idx);
    output.resize(len + 16, 0);
    if !cp.is_empty() {
        output[..cp.len()].copy_from_slice(cp);
    }
    let _ = sym.table.decode_ra_inline(
        &sym.inline_entries,
        sym.all_inline,
        sym.sym_view.stream,
        tok_range,
        &mut output[cp.len()..],
    );
    output.truncate(len);
}

#[inline(always)]
fn decode_row_lz_direct(
    cp: &[u8],
    row_lens: IndexedPackedU32<'_>,
    lz_view: RowLzPayloadView<'_>,
    row_idx: usize,
    output: &mut Vec<u8>,
) {
    let len = row_lens.value_at(row_idx) as usize;
    if len == 0 {
        return;
    }
    if len <= cp.len() {
        output.extend_from_slice(&cp[..len]);
        return;
    }
    output.resize(len, 0);
    if !cp.is_empty() {
        output[..cp.len()].copy_from_slice(cp);
    }
    lz_view.decode_row(row_idx, &mut output[cp.len()..]);
}

#[inline(always)]
fn decode_row_into_symbol_direct(
    sym: &PinnedFramedSymbol<'_>,
    row_idx: usize,
    output: &mut [u8],
) -> Result<Option<u32>, FrseError> {
    let len = sym.row_lens.value_at(row_idx);
    if output.len() < len as usize {
        return Err(FrseError::buffer_too_small(u64::from(len)));
    }
    if len == 0 {
        return Ok(Some(0));
    }
    let cp = sym.fp.const_prefix();
    let target = &mut output[..len as usize];
    if !cp.is_empty() {
        let take = cp.len().min(target.len());
        target[..take].copy_from_slice(&cp[..take]);
        if target.len() <= cp.len() {
            return Ok(Some(len));
        }
    }
    let tok_range = sym.sym_view.tok_span_at(row_idx);
    let _ = sym.table.decode_ra_inline(
        &sym.inline_entries,
        sym.all_inline,
        sym.sym_view.stream,
        tok_range,
        &mut target[cp.len()..],
    );
    Ok(Some(len))
}

#[inline(always)]
fn decode_row_into_raw_direct(
    row_lens: IndexedPackedU32<'_>,
    raw_view: RawPayloadView<'_>,
    row_idx: usize,
    output: &mut [u8],
) -> Result<Option<u32>, FrseError> {
    let (off, len) = row_lens.offset_and_len_at(row_idx);
    if output.len() < len as usize {
        return Err(FrseError::buffer_too_small(u64::from(len)));
    }
    if len > 0 {
        let s = off as usize;
        let slice = raw_view
            .data
            .get(s..s + len as usize)
            .ok_or(FrseError::CorruptBlock {
                detail: "raw row span exceeds payload",
            })?;
        output[..len as usize].copy_from_slice(slice);
    }
    Ok(Some(len))
}

#[inline(always)]
fn decode_row_into_lz_direct(
    cp: &[u8],
    row_lens: IndexedPackedU32<'_>,
    lz_view: RowLzPayloadView<'_>,
    row_idx: usize,
    output: &mut [u8],
) -> Result<Option<u32>, FrseError> {
    let len = row_lens.value_at(row_idx);
    if output.len() < len as usize {
        return Err(FrseError::buffer_too_small(u64::from(len)));
    }
    if len == 0 {
        return Ok(Some(0));
    }
    let target = &mut output[..len as usize];
    if !cp.is_empty() {
        let take = cp.len().min(target.len());
        target[..take].copy_from_slice(&cp[..take]);
        if target.len() <= cp.len() {
            return Ok(Some(len));
        }
    }
    lz_view.decode_row(row_idx, &mut target[cp.len()..]);
    Ok(Some(len))
}

fn decode_pinned_raw_targets(
    cp: &[u8],
    row_lens: IndexedPackedU32<'_>,
    plens: Option<IndexedPackedU32<'_>>,
    raw_view: RawPayloadView<'_>,
    targets: RowTargets<'_>,
) {
    let mut cached_g = usize::MAX;
    let mut gbuf = GroupLens::new();
    let mut raw_offs = [0usize; PACKED_GROUP_SIZE + 1];
    targets.for_each(|row_idx, dst| {
        let g = row_idx >> 6;
        if g != cached_g {
            let _ = raw_view.unpack_group_offsets(g, row_lens, plens, &mut gbuf, &mut raw_offs);
            cached_g = g;
        }
        let lane = row_idx & 63;
        decode_framed_row_from_group(
            cp,
            &gbuf,
            lane,
            dst,
            |k, d| d.copy_from_slice(&raw_view.data[raw_offs[k]..raw_offs[k] + d.len()]),
            |d| d.copy_from_slice(&raw_view.data[raw_offs[lane]..raw_offs[lane + 1]]),
        );
    });
}

fn decode_pinned_symbol_targets(sym: &PinnedFramedSymbol<'_>, targets: RowTargets<'_>) {
    let cp = sym.fp.const_prefix();
    if sym.plens.is_none() {
        // Strict O(1) per-row fast path: `SymbolTokIndexView::tok_span_at` reads only 2 bit-packed
        // cumulative ends per row without unpacking all 64 rows of a group.
        targets.for_each(|row_idx, dst| {
            if dst.is_empty() {
                return;
            }
            if !cp.is_empty() {
                let take = cp.len().min(dst.len());
                dst[..take].copy_from_slice(&cp[..take]);
                if dst.len() <= cp.len() {
                    return;
                }
            }
            let tok_range = sym.sym_view.tok_span_at(row_idx);
            let _ = sym.table.decode_ra_inline(
                &sym.inline_entries,
                sym.all_inline,
                sym.sym_view.stream,
                tok_range,
                &mut dst[cp.len()..],
            );
        });
        return;
    }
    let mut cached_g = usize::MAX;
    let mut gbuf = GroupLens::new();
    let mut tok_offs = [0usize; PACKED_GROUP_SIZE + 1];
    targets.for_each(|row_idx, dst| {
        let g = row_idx >> 6;
        if g != cached_g {
            if let Some(p) = sym.plens {
                let _ = gbuf.unpack(g, sym.row_lens, Some(p));
            }
            let _ = sym.sym_view.unpack_group_tok_offsets(g, &mut tok_offs);
            cached_g = g;
        }
        let lane = row_idx & 63;
        decode_framed_row_from_group(
            cp,
            &gbuf,
            lane,
            dst,
            |k, d| {
                let _ = sym.table.decode_prefix_inline(
                    &sym.inline_entries,
                    sym.all_inline,
                    sym.sym_view.stream,
                    tok_offs[k]..tok_offs[k + 1],
                    d,
                );
            },
            |d| {
                let _ = sym.table.decode_ra_inline(
                    &sym.inline_entries,
                    sym.all_inline,
                    sym.sym_view.stream,
                    tok_offs[lane]..tok_offs[lane + 1],
                    d,
                );
            },
        );
    });
}

fn decode_pinned_radix_targets(rad: &PinnedFramedRadix<'_>, targets: RowTargets<'_>) {
    let ctx = rad.ctx();
    let mut cached_g = usize::MAX;
    let mut rbuf = RadixGroupBuf::new();
    targets.for_each(|row_idx, dst| {
        let g = row_idx >> 6;
        if g != cached_g {
            let _ = rbuf.unpack(ctx, g, rad.row_lens, rad.plens);
            cached_g = g;
        }
        let lane = row_idx & 63;
        let base = g * PACKED_GROUP_SIZE;
        decode_framed_row_from_group(
            ctx.cp,
            &rbuf.lens,
            lane,
            dst,
            |k, d| ctx.decode_row_prefix(base + k, rbuf.spans[k], d),
            |d| ctx.decode_row_prefix(row_idx, rbuf.spans[lane], d),
        );
    });
}

fn decode_pinned_lz_targets(
    cp: &[u8],
    row_lens: IndexedPackedU32<'_>,
    plens: Option<IndexedPackedU32<'_>>,
    lz_view: RowLzPayloadView<'_>,
    targets: RowTargets<'_>,
) {
    let mut cached_g = usize::MAX;
    let mut gbuf = GroupLens::new();
    targets.for_each(|row_idx, dst| {
        let g = row_idx >> 6;
        if g != cached_g {
            if let Some(p) = plens {
                let _ = gbuf.unpack(g, row_lens, Some(p));
            }
            cached_g = g;
        }
        let lane = row_idx & 63;
        let base = g * PACKED_GROUP_SIZE;
        decode_framed_row_from_group(
            cp,
            &gbuf,
            lane,
            dst,
            |k, d| {
                let _ = lz_view.decode_row_prefix(base + k, d);
            },
            |d| lz_view.decode_row(row_idx, d),
        );
    });
}
