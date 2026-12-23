use super::single_row::{RowTargets, decode_framed_targets};
use super::{PageDecoder, unpack_all_offsets};
use crate::codecs::mini_block::{MINI_BLOCK_ROWS, MiniBlockIdsView};
use crate::errors::FrseError;
use crate::page::layout::ResidualLayout;
use crate::page::repr::{FramedPage, PageValidity, WholeDictPage};
use crate::util::bitmap::{BITMAP_WORD_BITS, word_tail_mask};
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::narrow;
use crate::util::slop::with_slop_vec;

// ================================================================================================
// Hoisted gather decoders (`indices` / `mask_range`)
// ================================================================================================

#[inline(always)]
pub(super) fn checked_next_offset(current: usize, add: usize) -> Result<u32, FrseError> {
    current
        .checked_add(add)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or(FrseError::OffsetOverflow {
            detail: "gathered output length exceeds u32::MAX",
        })
}

pub(super) fn gather_whole_dict_ids(
    validity: PageValidity<'_>,
    ids_view: MiniBlockIdsView<'_>,
    row_ids: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
    mut emit_dict_id: impl FnMut(u32, &mut Vec<u8>) -> Result<u32, FrseError>,
) -> Result<(), FrseError> {
    for_each_whole_dict_id(validity, ids_view, row_ids, |did| {
        let next = match did {
            Some(did) => emit_dict_id(did, output)?,
            None => narrow(output.len()),
        };
        row_offsets.push(next);
        Ok(())
    })
}

fn gather_from_dict_table(
    validity: PageValidity<'_>,
    ids_view: MiniBlockIdsView<'_>,
    row_ids: &[u32],
    (dict_data, dict_offsets): (&[u8], &[u32]),
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), FrseError> {
    output.clear();
    gather_whole_dict_ids(
        validity,
        ids_view,
        row_ids,
        output,
        row_offsets,
        |did, out| {
            let i = did as usize;
            let entry = &dict_data[dict_offsets[i] as usize..dict_offsets[i + 1] as usize];
            let next = checked_next_offset(out.len(), entry.len())?;
            out.extend_from_slice(entry);
            Ok(next)
        },
    )
}

pub(super) fn decode_indices_whole_dict(
    wd: WholeDictPage<'_>,
    row_ids: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), FrseError> {
    let validity = wd.page.page_validity();
    let ids_view = wd.ids_view()?;
    let dict_count = wd.dict_count() as usize;

    if let (Some(flat_bytes), _) = wd.flat_payload() {
        let dict_row_lens = wd.dict_row_lens()?;
        if row_ids.len() >= (dict_count / 4).max(16) {
            let mut offsets = Vec::new();
            let _ = unpack_all_offsets(&dict_row_lens, dict_count, &mut offsets);
            return gather_from_dict_table(
                validity,
                ids_view,
                row_ids,
                (flat_bytes, &offsets),
                output,
                row_offsets,
            );
        }
        output.clear();
        return gather_whole_dict_ids(
            validity,
            ids_view,
            row_ids,
            output,
            row_offsets,
            |did, out| {
                let (off, len) = dict_row_lens.offset_and_len_at(did as usize);
                let next = checked_next_offset(out.len(), len as usize)?;
                out.extend_from_slice(&flat_bytes[off as usize..(off + len) as usize]);
                Ok(next)
            },
        );
    }

    let dict_page = wd.dict_page();
    // Bulk-decoding a compressed dictionary in SIMD runs ~5–10 GB/s, whereas random-accessing
    // `dict_count / 8` entries touches >99.9% of 64-entry groups and ~88% of 16-entry Delta16
    // groups. Below that threshold, hoist `decode_framed_targets` once over the gathered dict IDs
    // so `SymbolTable` / section views are opened once instead of per row.
    if row_ids.len() >= (dict_count / 8).max(32) {
        let mut dict_data = Vec::new();
        let mut dict_offsets = Vec::new();
        PageDecoder::new(dict_page).all(&mut dict_data, &mut dict_offsets);
        return gather_from_dict_table(
            validity,
            ids_view,
            row_ids,
            (&dict_data, &dict_offsets),
            output,
            row_offsets,
        );
    }

    decode_indices_whole_dict_sparse_compressed(
        wd,
        validity,
        ids_view,
        row_ids,
        output,
        row_offsets,
    )
}

/// Collect `(dict_ids, cumulative_offsets)` for sparse compressed `WholeDictionary` gathers,
/// returning `(total_bytes, has_outlined)`.
pub(super) fn collect_sparse_dict_ids_and_offsets(
    validity: PageValidity<'_>,
    ids_view: MiniBlockIdsView<'_>,
    dict_row_lens: IndexedPackedU32<'_>,
    row_ids: &[u32],
    dict_ids: &mut Vec<u32>,
    offsets: &mut Vec<u32>,
) -> Result<(usize, bool), FrseError> {
    let mut pos = 0usize;
    let mut has_outlined = false;
    for_each_whole_dict_id(validity, ids_view, row_ids, |did| {
        match did {
            Some(did) => {
                dict_ids.push(did);
                let len = dict_row_lens.value_at(did as usize) as usize;
                has_outlined |= len > 12;
                let next = checked_next_offset(pos, len)?;
                pos = next as usize;
                offsets.push(next);
            }
            None => {
                dict_ids.push(0);
                offsets.push(narrow(pos));
            }
        }
        Ok(())
    })?;
    Ok((pos, has_outlined))
}

fn decode_indices_whole_dict_sparse_compressed(
    wd: WholeDictPage<'_>,
    validity: PageValidity<'_>,
    ids_view: MiniBlockIdsView<'_>,
    row_ids: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), FrseError> {
    let dict_fp = wd.dict_framed();
    let dict_row_lens = wd.dict_row_lens()?;
    let dict_plens = dict_fp.delta16_prefix_lens()?;
    assert!(
        !row_offsets.is_empty(),
        "row_offsets must contain initial 0 sentinel"
    );
    let offsets_start = row_offsets.len() - 1;
    let mut dict_ids = Vec::with_capacity(row_ids.len());
    let (total_bytes, _) = collect_sparse_dict_ids_and_offsets(
        validity,
        ids_view,
        dict_row_lens,
        row_ids,
        &mut dict_ids,
        row_offsets,
    )?;
    if total_bytes == 0 {
        output.clear();
        return Ok(());
    }
    let res = with_slop_vec(output, 0, total_bytes, |buf| {
        decode_framed_targets(
            dict_fp,
            dict_row_lens,
            dict_plens,
            RowTargets::Gather {
                row_ids: &dict_ids,
                offsets: &row_offsets[offsets_start..],
                output: buf,
            },
        )
    });
    if let Err(err) = res {
        output.clear();
        return Err(err);
    }
    Ok(())
}

pub(super) fn precompute_gather_offsets(
    validity: PageValidity<'_>,
    lens: IndexedPackedU32<'_>,
    row_ids: &[u32],
    base_len: usize,
    row_offsets: &mut Vec<u32>,
) -> Result<usize, FrseError> {
    let mut pos = base_len;
    let mut cached_lens = super::single_row::GroupCachedLens::new(lens);
    for &id in row_ids {
        let row_idx = id as usize;
        if !validity.is_valid(row_idx) {
            row_offsets.push(narrow(pos));
            continue;
        }
        let next = checked_next_offset(pos, cached_lens.len_at(row_idx))?;
        pos = next as usize;
        row_offsets.push(next);
    }
    Ok(pos - base_len)
}

#[inline(always)]
pub(super) fn for_each_tile_mask_bit(
    tile_mask: &[u64],
    tile_len: usize,
    mut visit: impl FnMut(usize) -> Result<(), FrseError>,
) -> Result<(), FrseError> {
    assert_eq!(
        tile_mask.len(),
        tile_len.div_ceil(BITMAP_WORD_BITS),
        "tile_mask word count must match tile_len"
    );
    for (w, &word) in tile_mask.iter().enumerate() {
        let word_base = w * BITMAP_WORD_BITS;
        let bits = (tile_len - word_base).min(BITMAP_WORD_BITS);
        let mut m = word & word_tail_mask(bits);
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            m &= m - 1;
            visit(word_base + lane)?;
        }
    }
    Ok(())
}

#[inline]
pub(super) fn count_tile_mask_bits(tile_mask: &[u64], tile_len: usize) -> usize {
    assert_eq!(
        tile_mask.len(),
        tile_len.div_ceil(BITMAP_WORD_BITS),
        "tile_mask word count must match tile_len"
    );
    let mut total = 0usize;
    for (w, &word) in tile_mask.iter().enumerate() {
        let bits = (tile_len - w * BITMAP_WORD_BITS).min(BITMAP_WORD_BITS);
        total += (word & word_tail_mask(bits)).count_ones() as usize;
    }
    total
}

#[inline]
pub(super) fn collect_tile_ids(
    tile_start: u32,
    tile_mask: &[u64],
    tile_len: usize,
    out: &mut Vec<u32>,
) {
    out.clear();
    let _ = for_each_tile_mask_bit(tile_mask, tile_len, |local| {
        out.push(tile_start + narrow::<u32, _>(local));
        Ok(())
    });
}

#[inline]
pub(super) fn compact_masked_tile(
    (tile_data, tile_offs): (&[u8], &[u32]),
    tile_mask: &[u64],
    tile_len: usize,
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), FrseError> {
    for_each_tile_mask_bit(tile_mask, tile_len, |local| {
        let s = tile_offs[local] as usize;
        let e = tile_offs[local + 1] as usize;
        output.extend_from_slice(&tile_data[s..e]);
        row_offsets.push(checked_next_offset(output.len(), 0)?);
        Ok(())
    })
}

pub(in crate::page) fn decode_indices_framed(
    fp: FramedPage<'_>,
    row_ids: &[u32],
    base_len: usize,
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), FrseError> {
    if matches!(fp.layout.residuals, ResidualLayout::Empty) {
        if base_len == 0 {
            output.clear();
        }
        let base_u32: u32 = narrow(base_len);
        row_offsets.resize(row_offsets.len() + row_ids.len(), base_u32);
        return Ok(());
    }
    let lens = fp.row_lens()?;
    assert!(
        !row_offsets.is_empty(),
        "row_offsets must contain initial 0 sentinel"
    );
    let offsets_start = row_offsets.len() - 1;
    let total_bytes =
        precompute_gather_offsets(fp.validity(), lens, row_ids, base_len, row_offsets)?;
    if total_bytes == 0 {
        if base_len == 0 {
            output.clear();
        }
        return Ok(());
    }
    let plens = fp.delta16_prefix_lens()?;
    let res = with_slop_vec(output, base_len, total_bytes, |buf| {
        decode_framed_targets(
            fp,
            lens,
            plens,
            RowTargets::Gather {
                row_ids,
                offsets: &row_offsets[offsets_start..],
                output: buf,
            },
        )
    });
    if let Err(err) = res {
        output.truncate(base_len);
        return Err(err);
    }
    Ok(())
}

#[inline]
pub(super) fn for_each_whole_dict_id(
    validity: PageValidity<'_>,
    ids_view: MiniBlockIdsView<'_>,
    row_ids: &[u32],
    mut visit: impl FnMut(Option<u32>) -> Result<(), FrseError>,
) -> Result<(), FrseError> {
    let mut cached_group = usize::MAX;
    let mut id_buf = [0u32; MINI_BLOCK_ROWS];
    for &id in row_ids {
        let row_idx = id as usize;
        if !validity.is_valid(row_idx) {
            visit(None)?;
            continue;
        }
        let g = row_idx >> 6;
        if g != cached_group {
            let _ = ids_view.unpack_group(g, &mut id_buf);
            cached_group = g;
        }
        visit(Some(id_buf[row_idx & 63]))?;
    }
    Ok(())
}
