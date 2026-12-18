use super::PageDecoder;
use super::single_row::{RowTargets, decode_framed_targets};
use crate::codecs::mini_block::{MINI_BLOCK_ROWS, MiniBlockIdsView};
use crate::errors::FrseError;
use crate::page::layout::ResidualLayout;
use crate::page::repr::{FramedPage, PageValidity, WholeDictPage};
use crate::util::bitmap::{BITMAP_WORD_BITS, word_tail_mask};
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::narrow;
use crate::util::wire::PACKED_GROUP_SIZE;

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
    if row_ids.len() >= (dict_count / 2).max(32) {
        let mut dict_data = Vec::new();
        let mut dict_offsets = Vec::new();
        PageDecoder::new(dict_page).all(&mut dict_data, &mut dict_offsets);
        return gather_whole_dict_ids(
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
        );
    }

    let dict_row_lens = wd.dict_row_lens()?;
    gather_whole_dict_ids(
        validity,
        ids_view,
        row_ids,
        output,
        row_offsets,
        |did, out| {
            let entry_len = dict_row_lens.value_at(did as usize) as usize;
            let next = checked_next_offset(out.len(), entry_len)?;
            if entry_len > 0 {
                let base = out.len();
                out.resize(base + entry_len, 0);
                let _ =
                    PageDecoder::new(dict_page).row_into(did, &mut out[base..base + entry_len])?;
            }
            Ok(next)
        },
    )
}

pub(super) fn precompute_gather_offsets(
    validity: PageValidity<'_>,
    lens: IndexedPackedU32<'_>,
    row_ids: &[u32],
    base_len: usize,
    row_offsets: &mut Vec<u32>,
) -> Result<usize, FrseError> {
    let mut pos = base_len;
    let mut cached_len_group = usize::MAX;
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    for &id in row_ids {
        let row_idx = id as usize;
        if !validity.is_valid(row_idx) {
            row_offsets.push(narrow(pos));
            continue;
        }
        let g = row_idx >> 6;
        if g != cached_len_group {
            let _ = lens.unpack_group(g, &mut rlen_buf);
            cached_len_group = g;
        }
        let next = checked_next_offset(pos, rlen_buf[row_idx & 63] as usize)?;
        pos = next as usize;
        row_offsets.push(next);
    }
    Ok(pos - base_len)
}

#[inline]
pub(super) fn count_tile_mask_bits(tile_mask: &[u64], tile_len: usize) -> usize {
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
    for (w, &word) in tile_mask.iter().enumerate() {
        let word_base = w * BITMAP_WORD_BITS;
        let bits = (tile_len - word_base).min(BITMAP_WORD_BITS);
        let mut m = word & word_tail_mask(bits);
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            m &= m - 1;
            out.push(tile_start + narrow::<u32, _>(word_base + lane));
        }
    }
}

#[inline]
pub(super) fn compact_masked_tile(
    (tile_data, tile_offs): (&[u8], &[u32]),
    tile_mask: &[u64],
    tile_len: usize,
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), FrseError> {
    for (w, &word) in tile_mask.iter().enumerate() {
        let word_base = w * BITMAP_WORD_BITS;
        let bits = (tile_len - word_base).min(BITMAP_WORD_BITS);
        let mut m = word & word_tail_mask(bits);
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            m &= m - 1;
            let local = word_base + lane;
            let s = tile_offs[local] as usize;
            let e = tile_offs[local + 1] as usize;
            output.extend_from_slice(&tile_data[s..e]);
            row_offsets.push(checked_next_offset(output.len(), 0)?);
        }
    }
    Ok(())
}

pub(super) fn decode_indices_framed(
    fp: FramedPage<'_>,
    row_ids: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), FrseError> {
    if matches!(fp.layout.residuals, ResidualLayout::Empty) {
        row_offsets.resize(row_ids.len() + 1, 0);
        return Ok(());
    }
    let lens = fp.row_lens()?;
    let base_len = output.len();
    let offsets_start = row_offsets.len() - 1;
    let total_bytes =
        precompute_gather_offsets(fp.validity(), lens, row_ids, base_len, row_offsets)?;
    if total_bytes == 0 {
        return Ok(());
    }
    output.resize(base_len + total_bytes, 0);
    let plens = fp.delta16_prefix_lens()?;
    decode_framed_targets(
        fp,
        lens,
        plens,
        RowTargets::Gather {
            row_ids,
            offsets: &row_offsets[offsets_start..],
            output,
        },
    )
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
