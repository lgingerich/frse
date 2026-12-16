//! Hardened `O(wire_bytes)` canonical validation for [`FrsePage::open`].

use super::codec::DELTA16_GROUP_SIZE;
use super::decode::PageDecoder;
use super::layout::{DecodeOptions, ResidualLayout, SectionSpan, ValidatedLayout};
use super::repr::{
    FramedPage, FrsePage, GroupLens, PageKind, ParsedRadixMeta, RadixGroupCtx,
    RadixMultiPrefixView, RadixPayloadView, RawPayloadView, WholeDictPage,
    for_each_packed_range_chunk,
};
use crate::codecs::mini_block::{MINI_BLOCK_ROWS, MiniBlockIdsView};
use crate::codecs::row_lz::RowLzPayloadView;
use crate::codecs::symbol::{SymbolTable, SymbolWidth};
use crate::errors::FrseError;
use crate::util::bitmap::is_valid_bit;
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::narrow;
use crate::util::wire::{PACKED_GROUP_SIZE, WireReader};

pub(super) fn open<'a>(bytes: &'a [u8], opts: &DecodeOptions) -> Result<FrsePage<'a>, FrseError> {
    let layout = ValidatedLayout::parse_verified(bytes, opts.require_checksum)?;
    let header = layout.header();

    if header.num_rows > opts.rows_max {
        return Err(FrseError::LimitExceeded {
            detail: "block row count exceeds limit",
        });
    }
    if header.total_raw_bytes > opts.decoded_bytes_max {
        return Err(FrseError::LimitExceeded {
            detail: "block uncompressed bytes exceed limit",
        });
    }

    let body_len = bytes.len() - header.checksum_bytes();
    let expected_payload_bytes = (body_len - header.header_and_dir_bytes()) as u64;
    if layout.total_section_bytes() != expected_payload_bytes {
        return Err(FrseError::CorruptBlock {
            detail: "section directory does not exactly cover wire body",
        });
    }

    let page = FrsePage { bytes, layout };
    validate_validity_section(page)?;

    match page.kind() {
        PageKind::WholeDict(wd) => validate_whole_dictionary(wd, opts)?,
        PageKind::Framed(fp) => validate_framed(page, fp, opts)?,
    }

    Ok(page)
}

fn validate_validity_section(page: FrsePage<'_>) -> Result<(), FrseError> {
    let Some(bitmap) = page.validity_bitmap() else {
        return Ok(());
    };
    let num_rows = page.row_count() as usize;
    let rem_bits = num_rows & 7;
    if rem_bits != 0 && (bitmap[bitmap.len() - 1] >> rem_bits) != 0 {
        return Err(FrseError::CorruptBlock {
            detail: "validity bitmap has non-zero trailing padding bits",
        });
    }
    let ones: usize = bitmap.iter().map(|&b| b.count_ones() as usize).sum();
    if ones == 0 {
        return Err(FrseError::CorruptBlock {
            detail: "all-null block must set FLAG_ALL_NULL without validity bitmap",
        });
    }
    if ones == num_rows {
        return Err(FrseError::CorruptBlock {
            detail: "non-null block cannot carry validity bitmap",
        });
    }
    Ok(())
}

fn validate_whole_dictionary(wd: WholeDictPage<'_>, opts: &DecodeOptions) -> Result<(), FrseError> {
    let header = wd.page.layout.header();
    if header.all_ascii() && !wd.dict_layout.header.all_ascii() {
        return Err(FrseError::CorruptBlock {
            detail: "all_ascii WholeDictionary requires all_ascii dict_page",
        });
    }
    let dict_page = wd.dict_page();
    let inner_opts = DecodeOptions {
        rows_max: opts.rows_max,
        decoded_bytes_max: opts.decoded_bytes_max,
        require_checksum: false,
    };
    validate_framed(dict_page, wd.dict_framed(), &inner_opts)?;

    let dict_count = wd.dict_count();
    let ids = MiniBlockIdsView::validate(
        wd.ids_span.slice(wd.page.bytes),
        header.num_rows,
        dict_count,
    )?;

    let dict_row_lens = wd.dict_row_lens()?;
    let mut dict_lens = Vec::with_capacity(dict_count as usize);
    for_each_packed_range_chunk(dict_row_lens, 0..dict_count as usize, |chunk| {
        dict_lens.extend_from_slice(chunk);
    });

    let validity = wd.page.validity_bitmap();
    let mut running_bytes = 0u64;
    let mut id_buf = [0u32; MINI_BLOCK_ROWS];
    for group_index in 0..ids.group_count() {
        let group_start = group_index * MINI_BLOCK_ROWS;
        let group_len = ids.unpack_group(group_index, &mut id_buf);
        for (lane, &dict_id) in id_buf[..group_len].iter().enumerate() {
            let entry_len = dict_lens[dict_id as usize];
            if !is_valid_bit(validity, group_start + lane) {
                if entry_len != 0 {
                    return Err(FrseError::CorruptBlock {
                        detail: "NULL row in WholeDictionary must reference empty anchor",
                    });
                }
            } else {
                running_bytes += u64::from(entry_len);
                if running_bytes > u64::from(header.total_raw_bytes) {
                    return Err(FrseError::CorruptBlock {
                        detail: "WholeDictionary decoded byte sum exceeds header total_raw_bytes",
                    });
                }
            }
        }
    }
    if running_bytes != u64::from(header.total_raw_bytes) {
        return Err(FrseError::CorruptBlock {
            detail: "WholeDictionary decoded byte sum does not match header total_raw_bytes",
        });
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct ValidatedFramed<'a> {
    fp: FramedPage<'a>,
    row_lens: IndexedPackedU32<'a>,
    prefix_lens: Option<IndexedPackedU32<'a>>,
    rmp: Option<RadixMultiPrefixView<'a>>,
}

impl<'a> ValidatedFramed<'a> {
    #[inline(always)]
    const fn check_ascii(self) -> bool {
        self.fp.layout.header.all_ascii()
    }

    #[inline(always)]
    const fn cp_len(self) -> u32 {
        self.fp.cp_len()
    }

    fn validate_lengths(self) -> Result<u64, FrseError> {
        let num_rows = self.fp.num_rows() as usize;
        let validity = self.fp.validity();
        let cp_len = self.cp_len();
        let allows_empty = self.fp.layout.header.const_prefix_allows_empty();
        let is_delta16 = self.prefix_lens.is_some();
        let mut total_residual_bytes = 0u64;
        let mut gbuf = GroupLens::new();
        let mut id_buf = [0u32; PACKED_GROUP_SIZE];
        for group_index in 0..self.row_lens.group_count() {
            let group_len = gbuf.unpack(group_index, self.row_lens, self.prefix_lens);
            if let Some(rmp_view) = self.rmp {
                let _ = rmp_view.unpack_ids_group(group_index, &mut id_buf);
            }
            let valid_word = validity.word(group_index, num_rows);
            let mut prev_body_len = 0u32;
            for lane in 0..group_len {
                if (lane & (DELTA16_GROUP_SIZE - 1)) == 0 {
                    prev_body_len = 0;
                }
                let is_valid = ((valid_word >> lane) & 1) != 0;
                let row_len = gbuf.rlens[lane];
                let plen = gbuf.plens[lane];
                let rmp_pref_len = self.rmp.map_or(0, |v| v.prefix_len(id_buf[lane] as usize));
                if !is_valid || row_len == 0 {
                    validate_zero_len_row(
                        is_valid,
                        row_len,
                        plen,
                        cp_len,
                        allows_empty,
                        rmp_pref_len,
                    )?;
                    continue;
                }
                let body_len =
                    compute_framed_body_len(row_len, cp_len, self.rmp.is_some(), rmp_pref_len)?;
                if is_delta16 {
                    if body_len == 0 {
                        if plen != 0 {
                            return Err(FrseError::CorruptBlock {
                                detail: "exact const_prefix row must have zero Delta16 prefix_len",
                            });
                        }
                        continue;
                    }
                    if plen > prev_body_len || plen > body_len {
                        return Err(FrseError::CorruptBlock {
                            detail: "Delta16 prefix length exceeds previous or current row length",
                        });
                    }
                    prev_body_len = body_len;
                }
                total_residual_bytes += u64::from(body_len - plen);
            }
        }
        Ok(total_residual_bytes)
    }

    fn validate_residuals(self, total_residual_bytes: u64) -> Result<(), FrseError> {
        match self.fp.layout.residuals {
            ResidualLayout::Empty => {
                if total_residual_bytes != 0 {
                    return Err(FrseError::CorruptBlock {
                        detail: "Empty residual mode cannot have non-zero residual bytes",
                    });
                }
                Ok(())
            }
            ResidualLayout::Raw { payload } => {
                self.validate_raw_residuals(payload, total_residual_bytes)
            }
            ResidualLayout::Symbol {
                symbol_table,
                payload,
            } => self.validate_symbol_residuals(symbol_table, payload),
            ResidualLayout::Radix { .. } => self.validate_radix_residuals(),
            ResidualLayout::RowLz { payload } => self.validate_row_lz_residuals(payload),
        }
    }

    fn validate_row_lz_residuals(self, payload: SectionSpan) -> Result<(), FrseError> {
        if self.fp.num_rows() == 0 {
            return Ok(());
        }
        let lz_view =
            RowLzPayloadView::validate_header(self.fp.slice(payload), self.fp.num_rows())?;
        let check_ascii = self.check_ascii();
        let dict_non_ascii = lz_view.build_dict_non_ascii_prefix(check_ascii);
        let cp_len = self.cp_len();
        let mut gbuf = GroupLens::new();
        let mut comp_offs = [0usize; PACKED_GROUP_SIZE + 1];
        for group_index in 0..self.row_lens.group_count() {
            let group_len = gbuf.unpack(group_index, self.row_lens, self.prefix_lens);
            let _ = lz_view.unpack_group_offsets(group_index, &mut comp_offs);
            for lane in 0..group_len {
                let res_len =
                    RawPayloadView::row_res_len(gbuf.rlens[lane], cp_len, gbuf.plens[lane]);
                lz_view.validate_span(
                    comp_offs[lane]..comp_offs[lane + 1],
                    res_len,
                    check_ascii,
                    dict_non_ascii.as_deref(),
                )?;
            }
        }
        Ok(())
    }

    fn validate_raw_residuals(
        self,
        payload: SectionSpan,
        total_residual_bytes: u64,
    ) -> Result<(), FrseError> {
        if total_residual_bytes == 0 {
            if !payload.is_empty() {
                return Err(FrseError::CorruptBlock {
                    detail: "zero-byte Raw residual must omit payload section",
                });
            }
            return Ok(());
        }
        let raw = if self.fp.layout.raw_has_group_offsets() {
            let rv = RadixPayloadView::open_trusted(self.fp.slice(payload), self.fp.num_rows())?;
            let cp_len = self.cp_len();
            let mut gbuf = GroupLens::new();
            let mut running = 0usize;
            for group_index in 0..self.row_lens.group_count() {
                if rv.group_packed_offset(group_index) != running {
                    return Err(FrseError::CorruptBlock {
                        detail: "Raw group_offsets mismatch",
                    });
                }
                let group_len = gbuf.unpack(group_index, self.row_lens, self.prefix_lens);
                for lane in 0..group_len {
                    running +=
                        RawPayloadView::row_res_len(gbuf.rlens[lane], cp_len, gbuf.plens[lane]);
                }
            }
            if running as u64 != total_residual_bytes {
                return Err(FrseError::CorruptBlock {
                    detail: "Raw residual payload length does not match total residual bytes",
                });
            }
            rv.payload
        } else {
            self.fp.slice(payload)
        };
        if raw.len() as u64 != total_residual_bytes {
            return Err(FrseError::CorruptBlock {
                detail: "Raw residual payload length does not match total residual bytes",
            });
        }
        if self.check_ascii() && !raw.is_ascii() {
            return Err(FrseError::CorruptBlock {
                detail: "all_ascii flag set with non-ASCII Raw residual bytes",
            });
        }
        Ok(())
    }

    fn validate_symbol_rows(
        self,
        sym_table: &SymbolTable,
        tok_counts: IndexedPackedU32<'_>,
        stream: &[u8],
    ) -> Result<(), FrseError> {
        let non_ascii_bits = if self.check_ascii() && !sym_table.is_ascii() {
            Some(sym_table.non_ascii_symbol_bitset())
        } else {
            None
        };
        const EMPTY_BITS: [u64; 64] = [0u64; 64];
        match (sym_table.width(), non_ascii_bits.as_ref()) {
            (SymbolWidth::U8, None) => self.validate_symbol_rows_inner::<false, false>(
                sym_table,
                tok_counts,
                stream,
                &EMPTY_BITS,
            ),
            (SymbolWidth::U8, Some(bits)) => {
                self.validate_symbol_rows_inner::<false, true>(sym_table, tok_counts, stream, bits)
            }
            (SymbolWidth::U12, None) => self.validate_symbol_rows_inner::<true, false>(
                sym_table,
                tok_counts,
                stream,
                &EMPTY_BITS,
            ),
            (SymbolWidth::U12, Some(bits)) => {
                self.validate_symbol_rows_inner::<true, true>(sym_table, tok_counts, stream, bits)
            }
        }
    }

    fn validate_symbol_rows_inner<const IS_U12: bool, const CHECK_NON_ASCII: bool>(
        self,
        sym_table: &SymbolTable,
        tok_counts: IndexedPackedU32<'_>,
        stream: &[u8],
        non_ascii_bits: &[u64; 64],
    ) -> Result<(), FrseError> {
        let cp_len = self.cp_len();
        let allow_long_prefix = self.prefix_lens.is_none();
        let mut gbuf = GroupLens::new();
        let mut tcnt_buf = [0u32; PACKED_GROUP_SIZE];
        for group_index in 0..self.row_lens.group_count() {
            let group_len = gbuf.unpack(group_index, self.row_lens, self.prefix_lens);
            let _ = tok_counts.unpack_group(group_index, &mut tcnt_buf);
            let mut tok_pos = tok_counts.group_cum(group_index) as usize;
            for lane in 0..group_len {
                let res_len =
                    RawPayloadView::row_res_len(gbuf.rlens[lane], cp_len, gbuf.plens[lane]);
                let row_tokens = tcnt_buf[lane] as usize;
                let tok_end = tok_pos + row_tokens;
                if res_len == 0 {
                    if row_tokens != 0 {
                        return Err(FrseError::CorruptBlock {
                            detail: "non-empty symbol payload for empty residual",
                        });
                    }
                    continue;
                }
                let decoded = if IS_U12 {
                    sym_table.validate_tokens_u12::<CHECK_NON_ASCII>(
                        stream,
                        tok_pos..tok_end,
                        allow_long_prefix,
                        non_ascii_bits,
                    )?
                } else {
                    sym_table.validate_tokens_u8::<CHECK_NON_ASCII>(
                        &stream[tok_pos..tok_end],
                        allow_long_prefix,
                        non_ascii_bits,
                    )?
                };
                if decoded != res_len as u64 {
                    return Err(FrseError::CorruptBlock {
                        detail: "symbol payload decoded length does not match row residual length",
                    });
                }
                tok_pos = tok_end;
            }
        }
        Ok(())
    }

    fn validate_symbol_residuals(
        self,
        symbol_table: SectionSpan,
        payload: SectionSpan,
    ) -> Result<(), FrseError> {
        let sym_section = self.fp.slice(symbol_table);
        let payload_section = self.fp.slice(payload);
        let mut sym_reader = WireReader::new(sym_section);
        let mut sym_table = SymbolTable::empty();
        sym_table.reload_from_wire(&mut sym_reader)?;
        sym_reader.finish()?;
        if sym_table.body_count() == 0 {
            return Err(FrseError::CorruptBlock {
                detail: "Symbol block cannot have an empty symbol dictionary",
            });
        }
        if self.prefix_lens.is_some() && sym_table.has_long_prefixes() {
            return Err(FrseError::CorruptBlock {
                detail: "Delta16 Symbol block cannot contain LongPrefix entries",
            });
        }

        if payload_section.len() < size_of::<u32>() {
            return Err(FrseError::Truncated {
                expected: size_of::<u32>() as u64,
                actual: payload_section.len() as u64,
            });
        }
        let stream_len = u32::from_le_bytes([
            payload_section[0],
            payload_section[1],
            payload_section[2],
            payload_section[3],
        ]) as usize;
        let tok_start =
            size_of::<u32>()
                .checked_add(stream_len)
                .ok_or(FrseError::CorruptBlock {
                    detail: "Symbol stream length overflow",
                })?;
        if payload_section.len() < tok_start {
            return Err(FrseError::Truncated {
                expected: tok_start as u64,
                actual: payload_section.len() as u64,
            });
        }
        let stream = &payload_section[size_of::<u32>()..tok_start];
        let (tok_counts, total_tokens) = IndexedPackedU32::validate(
            &payload_section[tok_start..],
            self.fp.num_rows(),
            u32::MAX,
        )?;
        let expected_stream_bytes = sym_table.checked_payload_byte_len(total_tokens as usize)?;
        if stream.len() != expected_stream_bytes {
            return Err(FrseError::CorruptBlock {
                detail: "Symbol stream byte length does not match total token count",
            });
        }
        if sym_table.width() == SymbolWidth::U12
            && (total_tokens & 1) == 1
            && (stream[stream.len() - 1] >> 4) != 0
        {
            return Err(FrseError::CorruptBlock {
                detail: "non-zero padding nibble after trailing U12 symbol code",
            });
        }
        self.validate_symbol_rows(&sym_table, tok_counts, stream)
    }

    fn validate_radix_residuals(self) -> Result<(), FrseError> {
        let check_ascii = self.check_ascii();
        let cp_len = self.cp_len();
        self.fp.with_radix_ctx(|ctx| -> Result<(), FrseError> {
            let digits = match ctx.meta {
                ParsedRadixMeta::Nibble16 { alphabet }
                | ParsedRadixMeta::SkeletonNibble16 { alphabet, .. } => alphabet.digits(),
                ParsedRadixMeta::Radix64 { alphabet } => alphabet.digits(),
            };
            let mut gbuf = GroupLens::new();
            let mut id_buf = [0u32; PACKED_GROUP_SIZE];
            let mut running_packed = 0usize;
            let mut saw_clean_row = false;
            let mut validated_exceptions = 0usize;

            for group_index in 0..self.row_lens.group_count() {
                if ctx.radix_view.group_packed_offset(group_index) != running_packed {
                    return Err(FrseError::CorruptBlock {
                        detail: "radix group_packed_offsets mismatch",
                    });
                }
                let group_start = group_index * PACKED_GROUP_SIZE;
                let group_len = gbuf.unpack(group_index, self.row_lens, self.prefix_lens);
                if let Some(rmp_view) = self.rmp {
                    let _ = rmp_view.unpack_ids_group(group_index, &mut id_buf);
                }
                let valid_word = ctx.validity.word(group_index, ctx.row_count as usize);

                for lane in 0..group_len {
                    let row_id = group_start + lane;
                    let is_valid = ((valid_word >> lane) & 1) != 0;
                    let res_len = if gbuf.rlens[lane] == 0 {
                        0
                    } else if let Some(rmp_view) = self.rmp {
                        gbuf.rlens[lane] as usize - rmp_view.prefix_len(id_buf[lane] as usize)
                    } else {
                        RawPayloadView::row_res_len(gbuf.rlens[lane], cp_len, gbuf.plens[lane])
                    };
                    if let Some(raw_exc) = ctx.exceptions.and_then(|ex| ex.get(narrow(row_id))) {
                        validate_radix_exception_row(is_valid, raw_exc, res_len, check_ascii)?;
                        validated_exceptions += 1;
                        continue;
                    }
                    if !is_valid || res_len == 0 {
                        continue;
                    }
                    saw_clean_row = true;
                    validate_radix_clean_row(
                        ctx.meta,
                        digits,
                        ctx.radix_view.payload,
                        res_len,
                        &mut running_packed,
                    )?;
                }
            }

            finish_radix_validation(
                ctx,
                running_packed,
                validated_exceptions,
                saw_clean_row,
                check_ascii,
            )
        })?
    }
}

fn validate_zero_len_row(
    is_valid: bool,
    row_len: u32,
    plen: u32,
    cp_len: u32,
    allows_empty: bool,
    rmp_pref_len: usize,
) -> Result<(), FrseError> {
    if !is_valid {
        if row_len != 0 || plen != 0 {
            return Err(FrseError::CorruptBlock {
                detail: "NULL row must have zero row_len and zero prefix_len",
            });
        }
        if rmp_pref_len != 0 {
            return Err(FrseError::CorruptBlock {
                detail: "NULL row in RadixMultiPrefix must select empty prefix",
            });
        }
        return Ok(());
    }
    if cp_len > 0 && !allows_empty {
        return Err(FrseError::CorruptBlock {
            detail: "empty valid row forbidden without FLAG_CONST_PREFIX_ALLOWS_EMPTY",
        });
    }
    if plen != 0 {
        return Err(FrseError::CorruptBlock {
            detail: "empty row must have zero Delta16 prefix_len",
        });
    }
    if rmp_pref_len != 0 {
        return Err(FrseError::CorruptBlock {
            detail: "empty row in RadixMultiPrefix must select empty prefix",
        });
    }
    Ok(())
}

#[inline]
fn compute_framed_body_len(
    row_len: u32,
    cp_len: u32,
    has_rmp: bool,
    rmp_pref_len: usize,
) -> Result<u32, FrseError> {
    if has_rmp {
        if (row_len as usize) < rmp_pref_len {
            return Err(FrseError::CorruptBlock {
                detail: "row_len smaller than selected RadixMultiPrefix length",
            });
        }
        Ok(row_len - narrow::<u32, _>(rmp_pref_len))
    } else {
        if row_len < cp_len {
            return Err(FrseError::CorruptBlock {
                detail: "non-empty row_len smaller than const_prefix length",
            });
        }
        Ok(row_len - cp_len)
    }
}

fn validate_framed_aux<'a>(
    fp: FramedPage<'a>,
    check_ascii: bool,
) -> Result<
    (
        Option<IndexedPackedU32<'a>>,
        Option<RadixMultiPrefixView<'a>>,
    ),
    FrseError,
> {
    let num_rows = fp.num_rows();
    let prefix_lens = match fp.layout.delta16_prefix_lens() {
        Some(span) => Some(
            IndexedPackedU32::validate(fp.slice(span), num_rows, fp.layout.header.total_raw_bytes)?
                .0,
        ),
        None => None,
    };
    let rmp = match fp.layout.radix_multi_prefix() {
        Some(span) => {
            let view = RadixMultiPrefixView::validate(fp.slice(span), num_rows)?;
            if check_ascii && !view.prefix_bytes_all().is_ascii() {
                return Err(FrseError::CorruptBlock {
                    detail: "all_ascii flag set with non-ASCII RadixMultiPrefix bytes",
                });
            }
            Some(view)
        }
        None => None,
    };
    Ok((prefix_lens, rmp))
}

fn validate_framed(
    page: FrsePage<'_>,
    fp: FramedPage<'_>,
    opts: &DecodeOptions,
) -> Result<(), FrseError> {
    let header = fp.layout.header;
    if header.num_rows > opts.rows_max {
        return Err(FrseError::LimitExceeded {
            detail: "block row count exceeds limit",
        });
    }
    if header.total_raw_bytes > opts.decoded_bytes_max {
        return Err(FrseError::LimitExceeded {
            detail: "block uncompressed bytes exceed limit",
        });
    }
    if header.num_rows == 0 {
        if !matches!(fp.layout.residuals, ResidualLayout::Empty) {
            return Err(FrseError::CorruptBlock {
                detail: "empty framed block must use Empty residual mode",
            });
        }
        return Ok(());
    }

    let check_ascii = header.all_ascii();
    if check_ascii && !fp.const_prefix().is_ascii() {
        return Err(FrseError::CorruptBlock {
            detail: "all_ascii flag set with non-ASCII const_prefix",
        });
    }

    let (row_lens, true_sum) = IndexedPackedU32::validate(
        fp.slice(fp.layout.row_lens),
        header.num_rows,
        opts.decoded_bytes_max,
    )?;
    if true_sum != header.total_raw_bytes {
        return Err(FrseError::CorruptBlock {
            detail: "ROW_LENS sum does not match header total_raw_bytes",
        });
    }

    let (prefix_lens, rmp) = validate_framed_aux(fp, check_ascii)?;
    let vf = ValidatedFramed {
        fp,
        row_lens,
        prefix_lens,
        rmp,
    };
    let total_residual_bytes = vf.validate_lengths()?;
    vf.validate_residuals(total_residual_bytes)?;
    if header.sorted_unique() {
        validate_sorted_unique(page, header.has_nulls())?;
    }
    Ok(())
}

fn validate_sorted_unique(page: FrsePage<'_>, has_nulls: bool) -> Result<(), FrseError> {
    if has_nulls {
        return Err(FrseError::CorruptBlock {
            detail: "SORTED_UNIQUE block cannot have NULL rows",
        });
    }
    let count = page.row_count();
    if count <= 1 {
        return Ok(());
    }
    let mut data = Vec::new();
    let mut offsets = Vec::new();
    let mut prev = Vec::new();
    let mut have_prev = false;
    let mut start = 0u32;
    while start < count {
        let end = start.checked_add(64).map_or(count, |e| e.min(count));
        PageDecoder::new(page).range(start..end, &mut data, &mut offsets)?;
        let mut prev_in_chunk: Option<&[u8]> = None;
        for w in offsets.windows(2) {
            let cur = &data[w[0] as usize..w[1] as usize];
            if prev_in_chunk.is_some_and(|p| p >= cur)
                || (prev_in_chunk.is_none() && have_prev && prev.as_slice() >= cur)
            {
                return Err(FrseError::CorruptBlock {
                    detail: "SORTED_UNIQUE entries are not strictly ascending",
                });
            }
            prev_in_chunk = Some(cur);
        }
        if let Some(last) = prev_in_chunk {
            prev.clear();
            prev.extend_from_slice(last);
            have_prev = true;
        }
        start = end;
    }
    Ok(())
}

fn validate_radix_clean_row(
    meta: &ParsedRadixMeta,
    digits: usize,
    payload: &[u8],
    res_len: usize,
    running_packed: &mut usize,
) -> Result<(), FrseError> {
    if let ParsedRadixMeta::SkeletonNibble16 { skeleton, .. } = meta
        && res_len != usize::from(skeleton.total_len())
    {
        return Err(FrseError::CorruptBlock {
            detail: "SkeletonNibble16 clean row length does not match template total_len",
        });
    }
    let plen = meta.packed_len_for_clean_row(res_len);
    let packed_end = running_packed
        .checked_add(plen)
        .ok_or(FrseError::CorruptBlock {
            detail: "radix packed payload offset overflow",
        })?;
    if packed_end > payload.len() {
        return Err(FrseError::Truncated {
            expected: packed_end as u64,
            actual: payload.len() as u64,
        });
    }
    let slice = &payload[*running_packed..packed_end];
    let canonical = match meta {
        ParsedRadixMeta::Nibble16 { alphabet } => alphabet.is_canonical(slice, res_len, digits),
        ParsedRadixMeta::Radix64 { alphabet } => alphabet.is_canonical(slice, res_len, digits),
        ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
            alphabet.is_canonical(slice, usize::from(skeleton.variable_len()), digits)
        }
    };
    if !canonical {
        return Err(FrseError::CorruptBlock {
            detail: "non-canonical radix packed row digits or padding",
        });
    }
    *running_packed = packed_end;
    Ok(())
}

fn validate_radix_exception_row(
    is_valid: bool,
    raw_exc: &[u8],
    res_len: usize,
    check_ascii: bool,
) -> Result<(), FrseError> {
    if !is_valid {
        return Err(FrseError::CorruptBlock {
            detail: "radix exception references a NULL row",
        });
    }
    if res_len == 0 || raw_exc.is_empty() {
        return Err(FrseError::CorruptBlock {
            detail: "radix exception cannot reference an empty residual",
        });
    }
    if raw_exc.len() != res_len {
        return Err(FrseError::CorruptBlock {
            detail: "radix exception byte length does not match row residual length",
        });
    }
    if check_ascii && !raw_exc.is_ascii() {
        return Err(FrseError::CorruptBlock {
            detail: "all_ascii flag set with non-ASCII radix exception",
        });
    }
    Ok(())
}

fn finish_radix_validation(
    ctx: RadixGroupCtx<'_>,
    running_packed: usize,
    validated_exceptions: usize,
    saw_clean_row: bool,
    check_ascii: bool,
) -> Result<(), FrseError> {
    if running_packed != ctx.radix_view.payload.len() {
        return Err(FrseError::CorruptBlock {
            detail: "radix packed payload has unconsumed trailing bytes",
        });
    }
    if let Some(ex) = ctx.exceptions
        && validated_exceptions != ex.len()
    {
        return Err(FrseError::CorruptBlock {
            detail: "radix exception table contains unreferenced entries",
        });
    }
    if check_ascii && saw_clean_row {
        let meta_ascii = match ctx.meta {
            ParsedRadixMeta::Nibble16 { alphabet } => alphabet.is_ascii(),
            ParsedRadixMeta::Radix64 { alphabet } => alphabet.is_ascii(),
            ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
                alphabet.is_ascii() && skeleton.is_ascii()
            }
        };
        if !meta_ascii {
            return Err(FrseError::CorruptBlock {
                detail: "all_ascii flag set with non-ASCII radix alphabet or skeleton",
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codecs::symbol::symbol_table_capacity;
    use crate::page::codec::{AnchorMode, ResidualMode};
    use crate::page::layout::{BlockHeader, FLAG_ALL_ASCII, FramedAuxLayout, FramedLayout};
    use crate::util::indexed_packed::write_indexed_packed_u32_lens;

    fn make_validated_framed(
        row_lens: IndexedPackedU32<'_>,
        check_ascii: bool,
    ) -> ValidatedFramed<'_> {
        let flags = if check_ascii { FLAG_ALL_ASCII } else { 0 };
        let header = BlockHeader::new(AnchorMode::Direct, ResidualMode::Symbol, flags, 3, 8);
        let layout = FramedLayout {
            header,
            validity: None,
            const_prefix: None,
            aux: FramedAuxLayout::None,
            row_lens: SectionSpan::EMPTY,
            residuals: ResidualLayout::Empty,
        };
        ValidatedFramed {
            fp: FramedPage::new(&[], layout),
            row_lens,
            prefix_lens: None,
            rmp: None,
        }
    }

    fn make_table(width: SymbolWidth, phrases: &[&[u8]]) -> SymbolTable {
        let cap = symbol_table_capacity(width, phrases.len());
        let mut lens_pad = vec![0u8; cap];
        let mut table16 = vec![[0u8; 16]; cap];
        let mut len_max = 0u8;
        for (i, &p) in phrases.iter().enumerate() {
            lens_pad[i] = narrow(p.len());
            table16[i][..p.len()].copy_from_slice(p);
            len_max = len_max.max(lens_pad[i]);
        }
        SymbolTable::new(width, lens_pad, table16, narrow(phrases.len()), len_max)
    }

    fn pack_codes(width: SymbolWidth, codes: &[usize]) -> Vec<u8> {
        match width {
            SymbolWidth::U8 => codes.iter().map(|&c| narrow::<u8, _>(c)).collect(),
            SymbolWidth::U12 => {
                let mut out = Vec::new();
                let mut it = codes.iter().copied();
                while let Some(c0) = it.next() {
                    if let Some(c1) = it.next() {
                        out.push(narrow::<u8, _>(c0 & 0xFF));
                        out.push(narrow::<u8, _>(((c0 >> 8) & 0x0F) | ((c1 & 0x0F) << 4)));
                        out.push(narrow::<u8, _>(c1 >> 4));
                    } else {
                        out.push(narrow::<u8, _>(c0 & 0xFF));
                        out.push(narrow::<u8, _>((c0 >> 8) & 0x0F));
                    }
                }
                out
            }
        }
    }

    #[test]
    fn validate_symbol_rows_all_ascii_fast_path_and_unused_non_ascii_phrase() {
        for width in [SymbolWidth::U8, SymbolWidth::U12] {
            let mut row_lens_wire = Vec::new();
            // 3 rows: len 3 ("abc"), len 0 (""), len 5 ("defab")
            write_indexed_packed_u32_lens(&[0, 3, 3, 8], &mut row_lens_wire);
            let (row_lens, _) =
                IndexedPackedU32::validate(&row_lens_wire, 3, u32::MAX).expect("row_lens");

            let mut tok_counts_wire = Vec::new();
            // row 0: 1 token [0], row 1: 0 tokens [], row 2: 2 tokens [1, 0] (odd total = 3)
            write_indexed_packed_u32_lens(&[0, 1, 1, 3], &mut tok_counts_wire);
            let (tok_counts, _) =
                IndexedPackedU32::validate(&tok_counts_wire, 3, u32::MAX).expect("tok_counts");

            // 1. All-ASCII table -> accepted.
            let ascii_table = make_table(width, &[b"abc", b"de"]);
            let mut row_lens_wire_ok = Vec::new();
            write_indexed_packed_u32_lens(&[0, 3, 3, 8], &mut row_lens_wire_ok);
            let (row_lens_ok, _) =
                IndexedPackedU32::validate(&row_lens_wire_ok, 3, u32::MAX).expect("row_lens_ok");
            let vf_ok = make_validated_framed(row_lens_ok, true);
            let vf_ascii = make_validated_framed(row_lens, true);
            let vf_no_ascii = make_validated_framed(row_lens, false);
            let stream_ascii = pack_codes(width, &[0, 1, 0]);
            assert!(ascii_table.is_ascii());
            assert!(
                vf_ok
                    .validate_symbol_rows(&ascii_table, tok_counts, &stream_ascii)
                    .is_ok()
            );

            // 2. Table with UNUSED non-ASCII phrase (code 2) -> still accepted with check_ascii = true!
            let mixed_table = make_table(width, &[b"abc", b"de", &[0xC3, 0xA9]]);
            assert!(!mixed_table.is_ascii());
            assert!(
                vf_ascii
                    .validate_symbol_rows(&mixed_table, tok_counts, &stream_ascii)
                    .is_ok()
            );

            // 3. Table with USED non-ASCII phrase (code 2, len 2) -> rejected with check_ascii = true!
            let stream_non_ascii = pack_codes(width, &[0, 2, 0]);
            assert!(matches!(
                vf_ascii.validate_symbol_rows(&mixed_table, tok_counts, &stream_non_ascii),
                Err(FrseError::CorruptBlock { .. })
            ));
            // Accepted when check_ascii = false.
            assert!(
                vf_no_ascii
                    .validate_symbol_rows(&mixed_table, tok_counts, &stream_non_ascii)
                    .is_ok()
            );
        }
    }
}
