use super::single_row::{GroupCachedLens, RowTargets, decode_framed_targets};
use super::{for_each_mask_bit, try_with_materialized_dict};
use crate::codecs::mini_block::{MINI_BLOCK_ROWS, MiniBlockIdsView};
use crate::errors::FrseError;
use crate::page::layout::ResidualLayout;
use crate::page::repr::{FramedPage, PageValidity, WholeDictPage};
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

fn gather_from_dict_table(
    validity: PageValidity<'_>,
    ids_view: MiniBlockIdsView<'_>,
    row_ids: &[u32],
    (dict_data, dict_offsets): (&[u8], &[u32]),
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), FrseError> {
    output.clear();
    for_each_whole_dict_id(validity, ids_view, row_ids, |did| {
        let next = match did {
            Some(did) => {
                let i = did as usize;
                let entry = &dict_data[dict_offsets[i] as usize..dict_offsets[i + 1] as usize];
                let next = checked_next_offset(output.len(), entry.len())?;
                output.extend_from_slice(entry);
                next
            }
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
    if let Some(res) = try_with_materialized_dict(wd, row_ids.len(), (4, 8), (16, 32), |dict| {
        gather_from_dict_table(
            validity,
            ids_view,
            row_ids,
            (dict.data, dict.offsets),
            output,
            row_offsets,
        )
    })? {
        return res;
    }
    let dict_fp = wd.dict_framed();
    let dict_row_lens = wd.dict_row_lens()?;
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
    decode_framed_gather_into(
        dict_fp,
        dict_row_lens,
        (&dict_ids, &row_offsets[offsets_start..]),
        (0, total_bytes),
        output,
    )
}

fn decode_framed_gather_into(
    fp: FramedPage<'_>,
    lens: IndexedPackedU32<'_>,
    (row_ids, offsets): (&[u32], &[u32]),
    (base_len, total_bytes): (usize, usize),
    output: &mut Vec<u8>,
) -> Result<(), FrseError> {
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
                offsets,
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

/// Collect `(dict_ids, cumulative_offsets)` for sparse `WholeDictionary` gathers,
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

/// Precompute cumulative gather offsets starting from `base_len`, returning
/// `(total_added_bytes, has_outlined)`.
pub(super) fn precompute_gather_offsets(
    validity: PageValidity<'_>,
    lens: IndexedPackedU32<'_>,
    row_ids: &[u32],
    base_len: usize,
    row_offsets: &mut Vec<u32>,
) -> Result<(usize, bool), FrseError> {
    let mut pos = base_len;
    let mut has_outlined = false;
    let mut cached_lens = GroupCachedLens::new(lens);
    for &id in row_ids {
        let row_idx = id as usize;
        if !validity.is_valid(row_idx) {
            row_offsets.push(narrow(pos));
            continue;
        }
        let rlen = cached_lens.len_at(row_idx);
        has_outlined |= rlen > 12;
        let next = checked_next_offset(pos, rlen)?;
        pos = next as usize;
        row_offsets.push(next);
    }
    Ok((pos - base_len, has_outlined))
}

#[inline]
pub(super) fn collect_tile_ids(
    tile_start: u32,
    tile_mask: &[u64],
    tile_len: usize,
    out: &mut Vec<u32>,
) {
    out.clear();
    let _ = for_each_mask_bit(tile_mask, tile_len, |local| {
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
    for_each_mask_bit(tile_mask, tile_len, |local| {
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
    let (total_bytes, _) =
        precompute_gather_offsets(fp.validity(), lens, row_ids, base_len, row_offsets)?;
    decode_framed_gather_into(
        fp,
        lens,
        (row_ids, &row_offsets[offsets_start..]),
        (base_len, total_bytes),
        output,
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
