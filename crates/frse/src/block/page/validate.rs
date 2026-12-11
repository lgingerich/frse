//! Hardened `O(wire_bytes)` canonical validation for [`FrsePage::open`].

use super::{FrsePage, ParsedRadixMeta, RadixPayloadView, parse_radix_exceptions};
use crate::block::DecodeOptions;
use crate::block::anchor_view::{AnchorView, FlatAnchorView};
use crate::block::layout::{
    AnchorEncoding, CHECKSUM_BYTES, HEADER_AND_DIR_BYTES, PrefixLayout, ResidualLayout,
    SectionSpan, ValidatedLayout,
};
use crate::codecs::mini_block::{MINI_BLOCK_ROWS, MiniBlockIdsView};
use crate::codecs::radix::RadixExceptions;
use crate::codecs::symbol::{SymbolTable, SymbolWidth};
use crate::errors::FrseError;
use crate::util::bitmap::is_valid_bit;
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::narrow;
use crate::util::wire::{PACKED_GROUP_SIZE, WireReader};

pub(super) fn open<'a>(bytes: &'a [u8], opts: &DecodeOptions) -> Result<FrsePage<'a>, FrseError> {
    let layout = ValidatedLayout::parse(bytes)?;
    let header = layout.header();
    if header.has_checksum() {
        ValidatedLayout::verify_checksum(bytes)?;
    } else if opts.require_checksum {
        return Err(FrseError::MissingChecksum);
    }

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
    let expected_payload_bytes = (body_len - HEADER_AND_DIR_BYTES) as u64;
    if layout.total_section_bytes() != expected_payload_bytes {
        return Err(FrseError::CorruptBlock {
            detail: "section directory does not exactly cover wire body",
        });
    }

    let page = FrsePage { bytes, layout };
    validate_validity_section(page)?;

    match layout {
        ValidatedLayout::WholeDictionary {
            symbol_table,
            anchors,
            ids,
            ..
        } => validate_whole_dictionary(page, symbol_table, anchors, ids)?,
        ValidatedLayout::Framed {
            prefix,
            row_lens,
            residuals,
            ..
        } => validate_framed(page, prefix, row_lens, residuals, opts)?,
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

fn parse_symbol_table_section(section: &[u8]) -> Result<SymbolTable, FrseError> {
    let mut reader = WireReader::new(section);
    let mut table = SymbolTable::empty();
    table.reload_from_wire(&mut reader)?;
    reader.finish()?;
    Ok(table)
}

fn validate_whole_dictionary(
    page: FrsePage<'_>,
    symbol_table_span: Option<SectionSpan>,
    anchors_span: SectionSpan,
    ids_span: SectionSpan,
) -> Result<(), FrseError> {
    let header = page.layout.header();
    let num_rows = header.num_rows;
    let parsed_sym = match symbol_table_span {
        Some(span) => {
            let wire = span.slice(page.bytes);
            Some((wire, parse_symbol_table_section(wire)?))
        }
        None => None,
    };
    let anchors = AnchorView::validate(
        header.anchor_encoding(),
        anchors_span.slice(page.bytes),
        parsed_sym.as_ref().map(|(wire, table)| (*wire, table)),
        true,
        header.all_ascii(),
    )?;
    let ids = MiniBlockIdsView::validate(ids_span.slice(page.bytes), num_rows, anchors.len())?;

    let mut dict_lens = Vec::new();
    let flat_anchors = anchors.as_flat();
    if flat_anchors.is_none() {
        anchors.materialize_lens(&mut dict_lens);
    }

    let validity = page.validity_bitmap();
    let mut running_bytes = 0u64;
    let mut id_buf = [0u32; MINI_BLOCK_ROWS];
    for group_index in 0..ids.group_count() {
        let group_start = group_index * MINI_BLOCK_ROWS;
        let group_len = ids.unpack_group(group_index, &mut id_buf);
        for (lane, &dict_id) in id_buf[..group_len].iter().enumerate() {
            let row_id = group_start + lane;
            let entry_len = match flat_anchors {
                Some(flat) => flat.entry_len(dict_id),
                None => dict_lens[dict_id as usize],
            };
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

enum ValidatedPrefix<'a> {
    Direct,
    Stride8 {
        anchors: AnchorView<'a>,
        prefix_lens: IndexedPackedU32<'a>,
        symbol_table: Option<SymbolTable>,
    },
    PrefixDict {
        anchors: FlatAnchorView<'a>,
        row_anchors: &'a [u8],
    },
}

impl<'a> ValidatedPrefix<'a> {
    fn unpack_group_lens(
        &self,
        group_index: usize,
        group_len: usize,
        out: &mut [u32; PACKED_GROUP_SIZE],
    ) {
        match self {
            Self::Direct => out[..group_len].fill(0),
            Self::Stride8 { prefix_lens, .. } => {
                let _ = prefix_lens.unpack_group(group_index, out);
            }
            Self::PrefixDict {
                anchors,
                row_anchors,
            } => {
                let base = group_index * PACKED_GROUP_SIZE;
                for lane in 0..group_len {
                    out[lane] = anchors.entry_len(u32::from(row_anchors[base + lane]));
                }
            }
        }
    }
}

fn validate_framed_prefix<'a>(
    bytes: &'a [u8],
    prefix_layout: Option<PrefixLayout>,
    num_rows: u32,
    total_raw_bytes: u32,
) -> Result<ValidatedPrefix<'a>, FrseError> {
    match prefix_layout {
        None => Ok(ValidatedPrefix::Direct),
        Some(PrefixLayout::Stride8Prefix {
            anchors,
            prefix_lens,
            symbol_table,
        }) => {
            let parsed_sym = match symbol_table {
                Some(span) => {
                    let wire = span.slice(bytes);
                    Some((wire, parse_symbol_table_section(wire)?))
                }
                None => None,
            };
            let encoding = if parsed_sym.is_some() {
                AnchorEncoding::SymbolFlat
            } else {
                AnchorEncoding::Flat
            };
            let anchors = AnchorView::validate(
                encoding,
                anchors.slice(bytes),
                parsed_sym.as_ref().map(|(wire, table)| (*wire, table)),
                false,
                false,
            )?;
            let expected_anchors = (num_rows as usize).div_ceil(8);
            if anchors.len() as usize != expected_anchors {
                return Err(FrseError::CorruptBlock {
                    detail: "Stride8Prefix anchor count does not match ceil(num_rows / 8)",
                });
            }
            let (prefix_lens, _) =
                IndexedPackedU32::validate(prefix_lens.slice(bytes), num_rows, total_raw_bytes)?;
            Ok(ValidatedPrefix::Stride8 {
                anchors,
                prefix_lens,
                symbol_table: parsed_sym.map(|(_, table)| table),
            })
        }
        Some(PrefixLayout::PrefixDictionary {
            anchors,
            row_anchors,
        }) => {
            let anchors = FlatAnchorView::validate(anchors.slice(bytes), false, false)?;
            if anchors.len() == 0 || anchors.len() > 256 || !anchors.entry(0).is_empty() {
                return Err(FrseError::CorruptBlock {
                    detail: "PrefixDictionary anchor table must have 1..=256 entries with empty anchor 0",
                });
            }
            let row_anchors = row_anchors.slice(bytes);
            if row_anchors.len() != num_rows as usize {
                return Err(FrseError::CorruptBlock {
                    detail: "PrefixDictionary row_anchors length does not match num_rows",
                });
            }
            if row_anchors
                .iter()
                .any(|&aid| u32::from(aid) >= anchors.len())
            {
                return Err(FrseError::CorruptBlock {
                    detail: "PrefixDictionary row anchor id out of bounds",
                });
            }
            Ok(ValidatedPrefix::PrefixDict {
                anchors,
                row_anchors,
            })
        }
    }
}

fn validate_framed_lengths(
    page: FrsePage<'_>,
    row_lens: IndexedPackedU32<'_>,
    prefix: &ValidatedPrefix<'_>,
    check_ascii: bool,
) -> Result<u64, FrseError> {
    let num_rows = page.row_count() as usize;
    let validity = page.page_validity();
    let mut total_residual_bytes = 0u64;
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut cached_anchor_id = u32::MAX;
    let mut anchor_buf = Vec::new();
    for group_index in 0..row_lens.group_count() {
        let group_start = group_index * PACKED_GROUP_SIZE;
        let group_len = row_lens.unpack_group(group_index, &mut rlen_buf);
        prefix.unpack_group_lens(group_index, group_len, &mut plen_buf);
        let valid_word = validity.word(group_index, num_rows);
        for lane in 0..group_len {
            let row_id = group_start + lane;
            let row_len = rlen_buf[lane];
            let plen = plen_buf[lane];
            if ((valid_word >> lane) & 1) == 0 {
                if row_len != 0 || plen != 0 {
                    return Err(FrseError::CorruptBlock {
                        detail: "NULL row must have zero row_len and zero prefix_len",
                    });
                }
                if let ValidatedPrefix::PrefixDict { row_anchors, .. } = prefix
                    && row_anchors[row_id] != 0
                {
                    return Err(FrseError::CorruptBlock {
                        detail: "NULL row in PrefixDictionary must use anchor 0",
                    });
                }
                continue;
            }
            if plen > row_len {
                return Err(FrseError::CorruptBlock {
                    detail: "prefix length exceeds row length",
                });
            }
            validate_row_prefix_ascii(
                prefix,
                row_id,
                plen,
                check_ascii,
                &mut cached_anchor_id,
                &mut anchor_buf,
            )?;
            total_residual_bytes += u64::from(row_len - plen);
        }
    }
    Ok(total_residual_bytes)
}

fn validate_row_prefix_ascii(
    prefix: &ValidatedPrefix<'_>,
    row_id: usize,
    plen: u32,
    check_ascii: bool,
    cached_anchor_id: &mut u32,
    anchor_buf: &mut Vec<u8>,
) -> Result<(), FrseError> {
    match prefix {
        ValidatedPrefix::Direct => Ok(()),
        ValidatedPrefix::Stride8 {
            anchors,
            symbol_table,
            ..
        } => {
            let anchor_id = narrow::<u32, _>(row_id >> 3);
            let anchor: &[u8] = if let Some(flat) = anchors.as_flat() {
                flat.entry(anchor_id)
            } else {
                if anchor_id != *cached_anchor_id {
                    match symbol_table {
                        Some(table) => anchors.entry_into_with_table(anchor_id, table, anchor_buf),
                        None => anchors.entry_into(anchor_id, anchor_buf),
                    }
                    *cached_anchor_id = anchor_id;
                }
                anchor_buf.as_slice()
            };
            if (plen as usize) > anchor.len() {
                return Err(FrseError::CorruptBlock {
                    detail: "Stride8Prefix length exceeds group anchor length",
                });
            }
            if check_ascii && !anchor[..plen as usize].is_ascii() {
                return Err(FrseError::CorruptBlock {
                    detail: "all_ascii flag set with non-ASCII Stride8Prefix bytes",
                });
            }
            Ok(())
        }
        ValidatedPrefix::PrefixDict {
            anchors,
            row_anchors,
        } => {
            if check_ascii && !anchors.entry(u32::from(row_anchors[row_id])).is_ascii() {
                return Err(FrseError::CorruptBlock {
                    detail: "all_ascii flag set with non-ASCII PrefixDictionary bytes",
                });
            }
            Ok(())
        }
    }
}

fn validate_framed(
    page: FrsePage<'_>,
    prefix_layout: Option<PrefixLayout>,
    row_lens_span: SectionSpan,
    residuals: ResidualLayout,
    opts: &DecodeOptions,
) -> Result<(), FrseError> {
    let header = page.layout.header();
    let num_rows = header.num_rows;
    if num_rows == 0 {
        if !matches!(residuals, ResidualLayout::Empty) {
            return Err(FrseError::CorruptBlock {
                detail: "empty framed block must use Empty residual mode",
            });
        }
        return Ok(());
    }

    let (row_lens, true_sum) = IndexedPackedU32::validate(
        row_lens_span.slice(page.bytes),
        num_rows,
        opts.decoded_bytes_max,
    )?;
    if true_sum != header.total_raw_bytes {
        return Err(FrseError::CorruptBlock {
            detail: "ROW_LENS sum does not match header total_raw_bytes",
        });
    }

    let prefix =
        validate_framed_prefix(page.bytes, prefix_layout, num_rows, header.total_raw_bytes)?;
    let check_ascii = header.all_ascii();
    let total_residual_bytes = validate_framed_lengths(page, row_lens, &prefix, check_ascii)?;

    validate_framed_residuals(
        page,
        row_lens,
        &prefix,
        residuals,
        total_residual_bytes,
        check_ascii,
    )
}

fn validate_framed_residuals(
    page: FrsePage<'_>,
    row_lens: IndexedPackedU32<'_>,
    prefix: &ValidatedPrefix<'_>,
    residuals: ResidualLayout,
    total_residual_bytes: u64,
    check_ascii: bool,
) -> Result<(), FrseError> {
    let num_rows = page.row_count();
    match residuals {
        ResidualLayout::Empty => {
            if total_residual_bytes != 0 {
                return Err(FrseError::CorruptBlock {
                    detail: "Empty residual mode cannot have non-zero residual bytes",
                });
            }
        }
        ResidualLayout::Raw { payload } => {
            validate_raw_residuals(
                payload.slice(page.bytes),
                num_rows,
                row_lens,
                prefix,
                total_residual_bytes,
                check_ascii,
            )?;
        }
        ResidualLayout::Symbol {
            symbol_table,
            payload,
        } => {
            validate_symbol_residuals(
                symbol_table.slice(page.bytes),
                payload.slice(page.bytes),
                num_rows,
                row_lens,
                prefix,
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
                prefix,
                check_ascii,
            )?;
        }
    }
    Ok(())
}

fn validate_raw_residuals(
    section: &[u8],
    num_rows: u32,
    row_lens: IndexedPackedU32<'_>,
    prefix: &ValidatedPrefix<'_>,
    total_residual_bytes: u64,
    check_ascii: bool,
) -> Result<(), FrseError> {
    let raw = if matches!(prefix, ValidatedPrefix::PrefixDict { .. }) {
        let group_count = (num_rows as usize).div_ceil(PACKED_GROUP_SIZE);
        let dir_bytes = group_count * size_of::<u32>();
        if section.len() < dir_bytes {
            return Err(FrseError::Truncated {
                expected: dir_bytes as u64,
                actual: section.len() as u64,
            });
        }
        let offsets_raw = &section[..dir_bytes];
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut running_raw = 0u64;
        for group_index in 0..row_lens.group_count() {
            let off_pos = group_index * size_of::<u32>();
            let stored = u32::from_le_bytes([
                offsets_raw[off_pos],
                offsets_raw[off_pos + 1],
                offsets_raw[off_pos + 2],
                offsets_raw[off_pos + 3],
            ]);
            if u64::from(stored) != running_raw {
                return Err(FrseError::CorruptBlock {
                    detail: "PrefixDictionary Raw group_raw_offsets mismatch",
                });
            }
            let group_len = row_lens.unpack_group(group_index, &mut rlen_buf);
            prefix.unpack_group_lens(group_index, group_len, &mut plen_buf);
            for lane in 0..group_len {
                running_raw += u64::from(rlen_buf[lane] - plen_buf[lane]);
            }
        }
        &section[dir_bytes..]
    } else {
        section
    };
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

fn validate_symbol_rows(
    sym_table: &SymbolTable,
    tok_counts: IndexedPackedU32<'_>,
    stream: &[u8],
    row_lens: IndexedPackedU32<'_>,
    prefix: &ValidatedPrefix<'_>,
    check_ascii: bool,
) -> Result<(), FrseError> {
    let non_ascii_bits = if check_ascii && !sym_table.all_phrases_ascii() {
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
            row_lens,
            prefix,
            &EMPTY_BITS,
        ),
        (SymbolWidth::U8, Some(bits)) => validate_symbol_rows_inner::<false, true>(
            sym_table, tok_counts, stream, row_lens, prefix, bits,
        ),
        (SymbolWidth::U12, None) => validate_symbol_rows_inner::<true, false>(
            sym_table,
            tok_counts,
            stream,
            row_lens,
            prefix,
            &EMPTY_BITS,
        ),
        (SymbolWidth::U12, Some(bits)) => validate_symbol_rows_inner::<true, true>(
            sym_table, tok_counts, stream, row_lens, prefix, bits,
        ),
    }
}

fn validate_symbol_rows_inner<const IS_U12: bool, const CHECK_NON_ASCII: bool>(
    sym_table: &SymbolTable,
    tok_counts: IndexedPackedU32<'_>,
    stream: &[u8],
    row_lens: IndexedPackedU32<'_>,
    prefix: &ValidatedPrefix<'_>,
    non_ascii_bits: &[u64; 64],
) -> Result<(), FrseError> {
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut tcnt_buf = [0u32; PACKED_GROUP_SIZE];
    for group_index in 0..row_lens.group_count() {
        let group_len = row_lens.unpack_group(group_index, &mut rlen_buf);
        prefix.unpack_group_lens(group_index, group_len, &mut plen_buf);
        let _ = tok_counts.unpack_group(group_index, &mut tcnt_buf);
        let mut tok_pos = tok_counts.group_cum(group_index) as usize;
        for lane in 0..group_len {
            let res_len = (rlen_buf[lane] - plen_buf[lane]) as usize;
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
    row_lens: IndexedPackedU32<'_>,
    prefix: &ValidatedPrefix<'_>,
    check_ascii: bool,
) -> Result<(), FrseError> {
    let mut sym_reader = WireReader::new(sym_section);
    let mut sym_table = SymbolTable::empty();
    sym_table.reload_from_wire(&mut sym_reader)?;
    sym_reader.finish()?;

    if payload_section.len() < size_of::<u32>() {
        return Err(FrseError::Truncated {
            expected: size_of::<u32>() as u64,
            actual: payload_section.len() as u64,
        });
    }
    let tok_len = u32::from_le_bytes([
        payload_section[0],
        payload_section[1],
        payload_section[2],
        payload_section[3],
    ]) as usize;
    let stream_start = size_of::<u32>()
        .checked_add(tok_len)
        .ok_or(FrseError::CorruptBlock {
            detail: "Symbol tok_counts length overflow",
        })?;
    if payload_section.len() < stream_start {
        return Err(FrseError::Truncated {
            expected: stream_start as u64,
            actual: payload_section.len() as u64,
        });
    }
    let (tok_counts, total_tokens) =
        IndexedPackedU32::validate(&payload_section[4..stream_start], num_rows, u32::MAX)?;
    let stream = &payload_section[stream_start..];
    let expected_stream_bytes = sym_table.checked_payload_byte_len(total_tokens as usize)?;
    if stream.len() != expected_stream_bytes {
        return Err(FrseError::CorruptBlock {
            detail: "Symbol stream byte length does not match total token count",
        });
    }
    if total_tokens > 0 && sym_table.symbol_count() == 0 {
        return Err(FrseError::CorruptBlock {
            detail: "Symbol residual present with empty symbol dictionary",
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
    validate_symbol_rows(
        &sym_table,
        tok_counts,
        stream,
        row_lens,
        prefix,
        check_ascii,
    )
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
    prefix: &ValidatedPrefix<'_>,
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
        prefix.unpack_group_lens(group_index, group_len, &mut plen_buf);
        let valid_word = validity.word(group_index, num_rows as usize);

        for lane in 0..group_len {
            let row_id = group_start + lane;
            let is_valid = ((valid_word >> lane) & 1) != 0;
            let res_len = (rlen_buf[lane] - plen_buf[lane]) as usize;
            if let Some(raw_exc) = exceptions.as_ref().and_then(|ex| ex.get(narrow(row_id))) {
                validate_radix_exception_row(is_valid, raw_exc, res_len, check_ascii)?;
                validated_exceptions += 1;
                continue;
            }
            if !is_valid
                || (res_len == 0 && !matches!(meta, ParsedRadixMeta::SkeletonNibble16 { .. }))
            {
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
            let stream_ascii = pack_codes(width, &[0, 1, 0]);
            assert!(ascii_table.all_phrases_ascii());
            assert!(
                validate_symbol_rows(
                    &ascii_table,
                    tok_counts,
                    &stream_ascii,
                    row_lens_ok,
                    &ValidatedPrefix::Direct,
                    true,
                )
                .is_ok()
            );

            // 2. Table with UNUSED non-ASCII phrase (code 2) -> still accepted with check_ascii = true!
            let mixed_table = make_table(width, &[b"abc", b"de", &[0xC3, 0xA9]]);
            assert!(!mixed_table.all_phrases_ascii());
            assert!(
                validate_symbol_rows(
                    &mixed_table,
                    tok_counts,
                    &stream_ascii,
                    row_lens,
                    &ValidatedPrefix::Direct,
                    true,
                )
                .is_ok()
            );

            // 3. Table with USED non-ASCII phrase (code 2, len 2) -> rejected with check_ascii = true!
            let stream_non_ascii = pack_codes(width, &[0, 2, 0]);
            assert!(matches!(
                validate_symbol_rows(
                    &mixed_table,
                    tok_counts,
                    &stream_non_ascii,
                    row_lens,
                    &ValidatedPrefix::Direct,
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
                    row_lens,
                    &ValidatedPrefix::Direct,
                    false,
                )
                .is_ok()
            );
        }
    }
}
