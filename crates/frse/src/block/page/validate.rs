//! Hardened `O(wire_bytes)` canonical validation for [`FrsePage::open`].

use super::{
    FrsePage, ParsedRadixMeta, RadixMultiPrefixView, RadixPayloadView, RawPayloadView,
    parse_radix_exceptions,
};
use crate::block::layout::{
    CHECKSUM_BYTES, FramedLayout, ResidualLayout, SectionSpan, ValidatedLayout,
};
use crate::block::{DELTA16_GROUP_SIZE, DecodeOptions};
use crate::codecs::mini_block::{MINI_BLOCK_ROWS, MiniBlockIdsView};
use crate::codecs::radix::RadixExceptions;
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

    let body_len = if header.has_checksum() {
        bytes.len() - CHECKSUM_BYTES
    } else {
        bytes.len()
    };
    let expected_payload_bytes = (body_len - header.header_and_dir_bytes()) as u64;
    if layout.total_section_bytes() != expected_payload_bytes {
        return Err(FrseError::CorruptBlock {
            detail: "section directory does not exactly cover wire body",
        });
    }

    let page = FrsePage { bytes, layout };
    validate_validity_section(page)?;

    match layout {
        ValidatedLayout::WholeDictionary {
            dict_page,
            dict_layout,
            ids,
            ..
        } => validate_whole_dictionary(page, dict_page, dict_layout, ids, opts)?,
        ValidatedLayout::Framed(framed) => validate_framed(page, framed, opts)?,
    }

    Ok(page)
}

fn validate_validity_section(page: FrsePage<'_>) -> Result<(), FrseError> {
    let Some(bitmap) = page.validity_bitmap() else {
        return Ok(());
    };
    let num_rows = page.row_count() as usize;
    let rem_bits = num_rows & 7;
    if rem_bits != 0 {
        let last = bitmap[bitmap.len() - 1];
        if (last >> rem_bits) != 0 {
            return Err(FrseError::CorruptBlock {
                detail: "validity bitmap has non-zero trailing padding bits",
            });
        }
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

fn validate_whole_dictionary(
    page: FrsePage<'_>,
    dict_span: SectionSpan,
    dict_layout: FramedLayout,
    ids_span: SectionSpan,
    opts: &DecodeOptions,
) -> Result<(), FrseError> {
    let header = page.layout.header();
    if header.all_ascii() && !dict_layout.header.all_ascii() {
        return Err(FrseError::CorruptBlock {
            detail: "all_ascii WholeDictionary requires all_ascii dict_page",
        });
    }
    let dict_page = page.dict_page(dict_span, dict_layout);
    let inner_opts = DecodeOptions {
        rows_max: opts.rows_max,
        decoded_bytes_max: opts.decoded_bytes_max,
        require_checksum: false,
    };
    validate_framed(dict_page, dict_layout, &inner_opts)?;

    let dict_count = dict_layout.header.num_rows;
    let ids = MiniBlockIdsView::validate(ids_span.slice(page.bytes), header.num_rows, dict_count)?;

    let dict_row_lens =
        IndexedPackedU32::open_trusted(dict_layout.row_lens.slice(dict_page.bytes), dict_count)?;
    let mut dict_lens = vec![0u32; dict_count as usize];
    let mut len_buf = [0u32; PACKED_GROUP_SIZE];
    for g in 0..dict_row_lens.group_count() {
        let base = g * PACKED_GROUP_SIZE;
        let glen = dict_row_lens.unpack_group(g, &mut len_buf);
        dict_lens[base..base + glen].copy_from_slice(&len_buf[..glen]);
    }

    let validity = page.validity_bitmap();
    let mut running_bytes = 0u64;
    let mut id_buf = [0u32; MINI_BLOCK_ROWS];
    for group_index in 0..ids.group_count() {
        let group_start = group_index * MINI_BLOCK_ROWS;
        let group_len = ids.unpack_group(group_index, &mut id_buf);
        for (lane, &dict_id) in id_buf[..group_len].iter().enumerate() {
            let row_id = group_start + lane;
            let entry_len = dict_lens[dict_id as usize];
            if !is_valid_bit(validity, row_id) {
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

fn unpack_opt_prefix_lens(
    prefix_lens: Option<IndexedPackedU32<'_>>,
    group_index: usize,
    group_len: usize,
    out: &mut [u32; PACKED_GROUP_SIZE],
) {
    match prefix_lens {
        None => out[..group_len].fill(0),
        Some(plens) => {
            let _ = plens.unpack_group(group_index, out);
        }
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

fn validate_framed_lengths(
    page: FrsePage<'_>,
    row_lens: IndexedPackedU32<'_>,
    prefix_lens: Option<IndexedPackedU32<'_>>,
    cp_len: u32,
    allows_empty: bool,
    rmp: Option<RadixMultiPrefixView<'_>>,
) -> Result<u64, FrseError> {
    let num_rows = page.row_count() as usize;
    let validity = page.page_validity();
    let is_delta16 = prefix_lens.is_some();
    let mut total_residual_bytes = 0u64;
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut id_buf = [0u32; PACKED_GROUP_SIZE];
    for group_index in 0..row_lens.group_count() {
        let group_len = row_lens.unpack_group(group_index, &mut rlen_buf);
        unpack_opt_prefix_lens(prefix_lens, group_index, group_len, &mut plen_buf);
        if let Some(rmp_view) = rmp {
            let _ = rmp_view.unpack_ids_group(group_index, &mut id_buf);
        }
        let valid_word = validity.word(group_index, num_rows);
        let mut prev_body_len = 0u32;
        for lane in 0..group_len {
            if (lane & (DELTA16_GROUP_SIZE - 1)) == 0 {
                prev_body_len = 0;
            }
            let is_valid = ((valid_word >> lane) & 1) != 0;
            let row_len = rlen_buf[lane];
            let plen = plen_buf[lane];
            let rmp_pref_len = rmp.map_or(0, |v| v.prefix_len(id_buf[lane] as usize));
            if !is_valid || row_len == 0 {
                validate_zero_len_row(is_valid, row_len, plen, cp_len, allows_empty, rmp_pref_len)?;
                continue;
            }
            let body_len = compute_framed_body_len(row_len, cp_len, rmp.is_some(), rmp_pref_len)?;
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
    bytes: &'a [u8],
    framed: FramedLayout,
    check_ascii: bool,
) -> Result<
    (
        Option<IndexedPackedU32<'a>>,
        Option<RadixMultiPrefixView<'a>>,
    ),
    FrseError,
> {
    let num_rows = framed.header.num_rows;
    let prefix_lens = match framed.delta16_prefix_lens() {
        Some(span) => Some(
            IndexedPackedU32::validate(span.slice(bytes), num_rows, framed.header.total_raw_bytes)?
                .0,
        ),
        None => None,
    };
    let rmp = match framed.radix_multi_prefix() {
        Some(span) => {
            let view = RadixMultiPrefixView::validate(span.slice(bytes), num_rows)?;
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
    framed: FramedLayout,
    opts: &DecodeOptions,
) -> Result<(), FrseError> {
    let header = framed.header;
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
        if !matches!(framed.residuals, ResidualLayout::Empty) {
            return Err(FrseError::CorruptBlock {
                detail: "empty framed block must use Empty residual mode",
            });
        }
        return Ok(());
    }

    let check_ascii = header.all_ascii();
    let cp = framed.const_prefix_slice(page.bytes);
    if check_ascii && !cp.is_ascii() {
        return Err(FrseError::CorruptBlock {
            detail: "all_ascii flag set with non-ASCII const_prefix",
        });
    }
    let cp_len: u32 = narrow(cp.len());

    let (row_lens, true_sum) = IndexedPackedU32::validate(
        framed.row_lens.slice(page.bytes),
        header.num_rows,
        opts.decoded_bytes_max,
    )?;
    if true_sum != header.total_raw_bytes {
        return Err(FrseError::CorruptBlock {
            detail: "ROW_LENS sum does not match header total_raw_bytes",
        });
    }

    let (prefix_lens, rmp) = validate_framed_aux(page.bytes, framed, check_ascii)?;
    let total_residual_bytes = validate_framed_lengths(
        page,
        row_lens,
        prefix_lens,
        cp_len,
        header.const_prefix_allows_empty(),
        rmp,
    )?;
    validate_framed_residuals(
        page,
        framed,
        row_lens,
        prefix_lens,
        cp_len,
        rmp,
        total_residual_bytes,
        check_ascii,
    )?;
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
        page.decode().range(start..end, &mut data, &mut offsets)?;
        let mut prev_in_chunk: Option<&[u8]> = None;
        for w in offsets.windows(2) {
            let cur = &data[w[0] as usize..w[1] as usize];
            if let Some(prev_slice) = prev_in_chunk {
                if prev_slice >= cur {
                    return Err(FrseError::CorruptBlock {
                        detail: "SORTED_UNIQUE entries are not strictly ascending",
                    });
                }
            } else if have_prev && prev.as_slice() >= cur {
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

#[expect(
    clippy::too_many_arguments,
    reason = "internal residual validation dispatcher carrying validated framed context"
)]
fn validate_framed_residuals(
    page: FrsePage<'_>,
    framed: FramedLayout,
    row_lens: IndexedPackedU32<'_>,
    prefix_lens: Option<IndexedPackedU32<'_>>,
    cp_len: u32,
    rmp: Option<RadixMultiPrefixView<'_>>,
    total_residual_bytes: u64,
    check_ascii: bool,
) -> Result<(), FrseError> {
    let num_rows = page.row_count();
    match framed.residuals {
        ResidualLayout::Empty => {
            if total_residual_bytes != 0 {
                return Err(FrseError::CorruptBlock {
                    detail: "Empty residual mode cannot have non-zero residual bytes",
                });
            }
        }
        ResidualLayout::Raw { payload } => {
            validate_raw_residuals(
                page.bytes,
                framed,
                payload,
                row_lens,
                prefix_lens,
                cp_len,
                total_residual_bytes,
                check_ascii,
            )?;
        }
        ResidualLayout::Symbol {
            symbol_table,
            payload,
        } => {
            let len_spec = RowLengthSpec {
                row_lens,
                prefix_lens,
                cp_len,
            };
            validate_symbol_residuals(
                symbol_table.slice(page.bytes),
                payload.slice(page.bytes),
                num_rows,
                len_spec,
                check_ascii,
            )?;
        }
        ResidualLayout::Radix {
            mode,
            meta,
            exceptions,
            payload,
        } => {
            validate_radix_residuals(
                page,
                mode,
                meta.slice(page.bytes),
                exceptions,
                payload.slice(page.bytes),
                row_lens,
                prefix_lens,
                cp_len,
                rmp,
                check_ascii,
            )?;
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Raw residual validation helper"
)]
fn validate_raw_residuals(
    bytes: &[u8],
    framed: FramedLayout,
    payload: SectionSpan,
    row_lens: IndexedPackedU32<'_>,
    prefix_lens: Option<IndexedPackedU32<'_>>,
    cp_len: u32,
    total_residual_bytes: u64,
    check_ascii: bool,
) -> Result<(), FrseError> {
    if total_residual_bytes == 0 {
        if !payload.is_empty() {
            return Err(FrseError::CorruptBlock {
                detail: "zero-byte Raw residual must omit payload section",
            });
        }
        return Ok(());
    }
    if framed.raw_has_group_offsets() {
        let rv = RadixPayloadView::open_trusted(payload.slice(bytes), framed.header.num_rows)?;
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut running = 0usize;
        for group_index in 0..row_lens.group_count() {
            if rv.group_packed_offset(group_index) != running {
                return Err(FrseError::CorruptBlock {
                    detail: "Raw group_offsets mismatch",
                });
            }
            let group_len = row_lens.unpack_group(group_index, &mut rlen_buf);
            unpack_opt_prefix_lens(prefix_lens, group_index, group_len, &mut plen_buf);
            for lane in 0..group_len {
                running += RawPayloadView::row_res_len(rlen_buf[lane], cp_len, plen_buf[lane]);
            }
        }
        if running as u64 != total_residual_bytes || rv.payload.len() as u64 != total_residual_bytes
        {
            return Err(FrseError::CorruptBlock {
                detail: "Raw residual payload length does not match total residual bytes",
            });
        }
        if check_ascii && !rv.payload.is_ascii() {
            return Err(FrseError::CorruptBlock {
                detail: "all_ascii flag set with non-ASCII Raw residual bytes",
            });
        }
        return Ok(());
    }
    let raw = payload.slice(bytes);
    if raw.len() as u64 != total_residual_bytes {
        return Err(FrseError::CorruptBlock {
            detail: "Raw residual payload length does not match total residual bytes",
        });
    }
    if check_ascii && !raw.is_ascii() {
        return Err(FrseError::CorruptBlock {
            detail: "all_ascii flag set with non-ASCII Raw residual bytes",
        });
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct RowLengthSpec<'a> {
    row_lens: IndexedPackedU32<'a>,
    prefix_lens: Option<IndexedPackedU32<'a>>,
    cp_len: u32,
}

fn validate_symbol_rows(
    sym_table: &SymbolTable,
    tok_counts: IndexedPackedU32<'_>,
    stream: &[u8],
    len_spec: RowLengthSpec<'_>,
    check_ascii: bool,
) -> Result<(), FrseError> {
    let non_ascii_bits = if check_ascii && !sym_table.is_ascii() {
        Some(sym_table.non_ascii_symbol_bitset())
    } else {
        None
    };
    const EMPTY_BITS: [u64; 64] = [0u64; 64];
    match (sym_table.width(), non_ascii_bits.as_ref()) {
        (SymbolWidth::U8, None) => validate_symbol_rows_inner::<false, false>(
            sym_table,
            tok_counts,
            stream,
            len_spec,
            &EMPTY_BITS,
        ),
        (SymbolWidth::U8, Some(bits)) => {
            validate_symbol_rows_inner::<false, true>(sym_table, tok_counts, stream, len_spec, bits)
        }
        (SymbolWidth::U12, None) => validate_symbol_rows_inner::<true, false>(
            sym_table,
            tok_counts,
            stream,
            len_spec,
            &EMPTY_BITS,
        ),
        (SymbolWidth::U12, Some(bits)) => {
            validate_symbol_rows_inner::<true, true>(sym_table, tok_counts, stream, len_spec, bits)
        }
    }
}

fn validate_symbol_rows_inner<const IS_U12: bool, const CHECK_NON_ASCII: bool>(
    sym_table: &SymbolTable,
    tok_counts: IndexedPackedU32<'_>,
    stream: &[u8],
    len_spec: RowLengthSpec<'_>,
    non_ascii_bits: &[u64; 64],
) -> Result<(), FrseError> {
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut tcnt_buf = [0u32; PACKED_GROUP_SIZE];
    for group_index in 0..len_spec.row_lens.group_count() {
        let group_len = len_spec.row_lens.unpack_group(group_index, &mut rlen_buf);
        unpack_opt_prefix_lens(len_spec.prefix_lens, group_index, group_len, &mut plen_buf);
        let _ = tok_counts.unpack_group(group_index, &mut tcnt_buf);
        let mut tok_pos = tok_counts.group_cum(group_index) as usize;
        for lane in 0..group_len {
            let res_len =
                RawPayloadView::row_res_len(rlen_buf[lane], len_spec.cp_len, plen_buf[lane]);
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
                    non_ascii_bits,
                )?
            } else {
                sym_table.validate_tokens_u8::<CHECK_NON_ASCII>(
                    &stream[tok_pos..tok_end],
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
    sym_section: &[u8],
    payload_section: &[u8],
    num_rows: u32,
    len_spec: RowLengthSpec<'_>,
    check_ascii: bool,
) -> Result<(), FrseError> {
    let mut sym_reader = WireReader::new(sym_section);
    let mut sym_table = SymbolTable::empty();
    sym_table.reload_from_wire(&mut sym_reader)?;
    sym_reader.finish()?;
    if sym_table.body_count() == 0 {
        return Err(FrseError::CorruptBlock {
            detail: "Symbol block cannot have an empty symbol dictionary",
        });
    }
    if len_spec.prefix_lens.is_some() && sym_table.has_long_prefixes() {
        return Err(FrseError::CorruptBlock {
            detail: "Delta16 Symbol block cannot contain LongPrefix entries",
        });
    }
    if check_ascii && !sym_table.prefix_bytes_is_ascii() {
        return Err(FrseError::CorruptBlock {
            detail: "all_ascii flag set with non-ASCII symbol long prefix",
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
    let tok_start = size_of::<u32>()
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
    let (tok_counts, total_tokens) =
        IndexedPackedU32::validate(&payload_section[tok_start..], num_rows, u32::MAX)?;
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
    validate_symbol_rows(&sym_table, tok_counts, stream, len_spec, check_ascii)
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

#[expect(
    clippy::too_many_arguments,
    reason = "internal validation helper sharing framed context"
)]
fn validate_radix_residuals(
    page: FrsePage<'_>,
    mode: crate::block::ResidualMode,
    meta_section: &[u8],
    exceptions_span: Option<SectionSpan>,
    payload_section: &[u8],
    row_lens: IndexedPackedU32<'_>,
    prefix_lens: Option<IndexedPackedU32<'_>>,
    cp_len: u32,
    rmp: Option<RadixMultiPrefixView<'_>>,
    check_ascii: bool,
) -> Result<(), FrseError> {
    let num_rows = page.row_count();
    let meta = ParsedRadixMeta::parse(mode, meta_section)?;
    let exceptions = parse_radix_exceptions(exceptions_span, page.bytes, num_rows as usize)?;
    let radix_view = RadixPayloadView::open_trusted(payload_section, num_rows)?;
    let validity = page.page_validity();
    let digits = match &meta {
        ParsedRadixMeta::Nibble16 { alphabet }
        | ParsedRadixMeta::SkeletonNibble16 { alphabet, .. } => alphabet.digits(),
        ParsedRadixMeta::Radix64 { alphabet } => alphabet.digits(),
    };

    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut id_buf = [0u32; PACKED_GROUP_SIZE];
    let mut running_packed = 0usize;
    let mut saw_clean_row = false;
    let mut validated_exceptions = 0usize;

    for group_index in 0..row_lens.group_count() {
        if radix_view.group_packed_offset(group_index) != running_packed {
            return Err(FrseError::CorruptBlock {
                detail: "radix group_packed_offsets mismatch",
            });
        }
        let group_start = group_index * PACKED_GROUP_SIZE;
        let group_len = row_lens.unpack_group(group_index, &mut rlen_buf);
        unpack_opt_prefix_lens(prefix_lens, group_index, group_len, &mut plen_buf);
        if let Some(rmp_view) = rmp {
            let _ = rmp_view.unpack_ids_group(group_index, &mut id_buf);
        }
        let valid_word = validity.word(group_index, num_rows as usize);

        for lane in 0..group_len {
            let row_id = group_start + lane;
            let is_valid = ((valid_word >> lane) & 1) != 0;
            let res_len = if rlen_buf[lane] == 0 {
                0
            } else if let Some(rmp_view) = rmp {
                rlen_buf[lane] as usize - rmp_view.prefix_len(id_buf[lane] as usize)
            } else {
                RawPayloadView::row_res_len(rlen_buf[lane], cp_len, plen_buf[lane])
            };
            if let Some(raw_exc) = exceptions.as_ref().and_then(|ex| ex.get(narrow(row_id))) {
                validate_radix_exception_row(is_valid, raw_exc, res_len, check_ascii)?;
                validated_exceptions += 1;
                continue;
            }
            if !is_valid || res_len == 0 {
                continue;
            }
            saw_clean_row = true;
            validate_radix_clean_row(
                &meta,
                digits,
                radix_view.payload,
                res_len,
                &mut running_packed,
            )?;
        }
    }

    finish_radix_validation(
        &meta,
        exceptions.as_ref(),
        radix_view.payload.len(),
        running_packed,
        validated_exceptions,
        saw_clean_row,
        check_ascii,
    )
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

#[expect(
    clippy::too_many_arguments,
    reason = "internal finalizer checking radix payload totals and ASCII invariant"
)]
fn finish_radix_validation(
    meta: &ParsedRadixMeta,
    exceptions: Option<&RadixExceptions>,
    payload_len: usize,
    running_packed: usize,
    validated_exceptions: usize,
    saw_clean_row: bool,
    check_ascii: bool,
) -> Result<(), FrseError> {
    if running_packed != payload_len {
        return Err(FrseError::CorruptBlock {
            detail: "radix packed payload has unconsumed trailing bytes",
        });
    }
    if let Some(ex) = exceptions
        && validated_exceptions != ex.len()
    {
        return Err(FrseError::CorruptBlock {
            detail: "radix exception table contains unreferenced entries",
        });
    }
    if check_ascii && saw_clean_row {
        let meta_ascii = match meta {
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
    use crate::util::indexed_packed::write_indexed_packed_u32_lens;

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
            let ok_spec = RowLengthSpec {
                row_lens: row_lens_ok,
                prefix_lens: None,
                cp_len: 0,
            };
            let plain_spec = RowLengthSpec {
                row_lens,
                prefix_lens: None,
                cp_len: 0,
            };
            let stream_ascii = pack_codes(width, &[0, 1, 0]);
            assert!(ascii_table.is_ascii());
            assert!(
                validate_symbol_rows(&ascii_table, tok_counts, &stream_ascii, ok_spec, true)
                    .is_ok()
            );

            // 2. Table with UNUSED non-ASCII phrase (code 2) -> still accepted with check_ascii = true!
            let mixed_table = make_table(width, &[b"abc", b"de", &[0xC3, 0xA9]]);
            assert!(!mixed_table.is_ascii());
            assert!(
                validate_symbol_rows(&mixed_table, tok_counts, &stream_ascii, plain_spec, true)
                    .is_ok()
            );

            // 3. Table with USED non-ASCII phrase (code 2, len 2) -> rejected with check_ascii = true!
            let stream_non_ascii = pack_codes(width, &[0, 2, 0]);
            assert!(matches!(
                validate_symbol_rows(
                    &mixed_table,
                    tok_counts,
                    &stream_non_ascii,
                    plain_spec,
                    true,
                ),
                Err(FrseError::CorruptBlock { .. })
            ));
            // Accepted when check_ascii = false.
            assert!(
                validate_symbol_rows(
                    &mixed_table,
                    tok_counts,
                    &stream_non_ascii,
                    plain_spec,
                    false,
                )
                .is_ok()
            );
        }
    }
}
