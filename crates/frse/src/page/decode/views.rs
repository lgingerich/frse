use std::ops::Range;

use fearless_simd::{Level, Simd, dispatch};

use super::framed::{
    Delta16Chain, Delta16SymSrc, RadixRegs, decode_delta16_radix_tile, decode_delta16_symbol_lanes,
    decode_delta16_symbol_tile, decode_direct_radix_const_len, decode_direct_radix_general_tile,
    decode_direct_symbol_plain, decode_direct_symbol_prefixed,
};
use super::gather::{checked_next_offset, for_each_whole_dict_id};
use super::single_row::{GatherViewsSink, RowTargets, decode_framed_targets};
use super::whole_dict::copy_flat_entry;
use super::{PageDecoder, RangeOut};
use crate::codecs::mini_block::{IdRangeRun, MiniBlockIdsView};
use crate::codecs::row_lz::RowLzPayloadView;
use crate::codecs::symbol::{SymbolTable, SymbolWidth};
use crate::errors::FrseError;
use crate::page::layout::{DELTA16_GROUP_SIZE, ResidualLayout};
use crate::page::repr::{
    ConstantPage, FramedPage, FrsePage, GroupLens, PageKind, PageValidity, RadixGroupBuf,
    RadixGroupCtx, RawPayloadView, SymbolPayloadView, WholeDictPage, for_each_packed_range_chunk,
};
use crate::util::bitmap::{BITMAP_WORD_BITS, BITMAP_WORD_SHIFT, word_tail_mask};
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::narrow;
use crate::util::slop::{SIMD_SLOP, with_slop_vec};
use crate::util::wire::PACKED_GROUP_SIZE;

// ================================================================================================
// Single-pass / L1-tiled German-string view decoding (`all_views`, `range_views`, `indices_views`)
// ================================================================================================

/// Tile row cap for `range_views`: multiple of both `PACKED_GROUP_SIZE` (64) and
/// `DELTA16_GROUP_SIZE` (16) so every tile aligns cleanly with packed groups and `Delta16` reset
/// boundaries while keeping stack offsets tiny (`1025 * 4 B = 4 KiB`).
pub(super) const VIEW_TILE_ROWS: usize = 1024;

/// Default L1d working-set ceiling for view tiles (`16 KiB` for `WholeDictionary`/`Raw`/`Radix`/
/// `U8` Symbol where lookup tables are `<= 4 KiB`).
const VIEW_TILE_MAX_BYTES: usize = 16 * 1024;

/// Tighter L1d view-tile ceiling for `U12` Symbol tables (`8 KiB`), keeping
/// `u12_meta (16K) + active u12_bytes (~24K) + tile_out (8K) + tile_offs (4K) + out_views (8K) <= 60 KiB`
/// inside Graviton4's 64 KiB L1d.
const U12_VIEW_TILE_MAX_BYTES: usize = 8 * 1024;

// Inline-only pages (`len <= 12` for every row) always fit a full `VIEW_TILE_ROWS` tile inside
// a reusable stack scratch buffer of size `VIEW_TILE_MAX_BYTES + SIMD_SLOP`.
const _: () = assert!(VIEW_TILE_ROWS * 12 <= VIEW_TILE_MAX_BYTES);

/// Bitmasks selecting the `len` inline payload bytes (bits `32..32 + 8 * len`) of a little-endian
/// 16-byte German-string view after shifting a 16-byte load left by 32 bits.
const INLINE_VIEW_MASKS: [u128; 13] = [
    0x0000_0000_0000_0000_0000_0000_0000_0000,
    0x0000_0000_0000_0000_0000_00FF_0000_0000,
    0x0000_0000_0000_0000_0000_FFFF_0000_0000,
    0x0000_0000_0000_0000_00FF_FFFF_0000_0000,
    0x0000_0000_0000_0000_FFFF_FFFF_0000_0000,
    0x0000_0000_0000_00FF_FFFF_FFFF_0000_0000,
    0x0000_0000_0000_FFFF_FFFF_FFFF_0000_0000,
    0x0000_0000_00FF_FFFF_FFFF_FFFF_0000_0000,
    0x0000_0000_FFFF_FFFF_FFFF_FFFF_0000_0000,
    0x0000_00FF_FFFF_FFFF_FFFF_FFFF_0000_0000,
    0x0000_FFFF_FFFF_FFFF_FFFF_FFFF_0000_0000,
    0x00FF_FFFF_FFFF_FFFF_FFFF_FFFF_0000_0000,
    0xFFFF_FFFF_FFFF_FFFF_FFFF_FFFF_0000_0000,
];

/// Build an inline (`len <= 12`) 16-byte little-endian German-string view without variable-length
/// `memcpy` calls, using overlapping fixed-width loads.
#[inline(always)]
pub(super) fn make_inline_view_scalar(bytes: &[u8]) -> u128 {
    let len = bytes.len();
    if len == 0 {
        return 0u128;
    }
    let len_u128 = u128::from(narrow::<u32, _>(len));
    if len >= 8 {
        let lo = u64::from_le_bytes(
            *bytes
                .first_chunk::<8>()
                .expect("len >= 8 has an 8-byte head"),
        );
        let hi = u64::from_le_bytes(
            *bytes[len - 8..]
                .first_chunk::<8>()
                .expect("len >= 8 has an 8-byte tail"),
        );
        let payload = u128::from(lo) | (u128::from(hi) << ((len - 8) * 8));
        len_u128 | (payload << 32)
    } else if len >= 4 {
        let lo = u32::from_le_bytes(
            *bytes
                .first_chunk::<4>()
                .expect("len >= 4 has a 4-byte head"),
        );
        let hi = u32::from_le_bytes(
            *bytes[len - 4..]
                .first_chunk::<4>()
                .expect("len >= 4 has a 4-byte tail"),
        );
        let payload = u64::from(lo) | (u64::from(hi) << ((len - 4) * 8));
        len_u128 | (u128::from(payload) << 32)
    } else {
        let mid = len >> 1;
        let payload = u32::from(bytes[0])
            | (u32::from(bytes[mid]) << (mid * 8))
            | (u32::from(bytes[len - 1]) << ((len - 1) * 8));
        len_u128 | (u128::from(payload) << 32)
    }
}

/// Build an inline (`len <= 12`) 16-byte little-endian German-string view from `buf[start..start +
/// len]` without branches on `len` or `memcpy` whenever `buf` has `>= 16 B` available from `start`
/// (always true on `SIMD_SLOP`-padded decode buffers), falling back cleanly on an unpadded tail.
#[inline(always)]
pub(super) fn make_inline_view_padded(buf: &[u8], start: usize, len: usize) -> u128 {
    if let Some(chunk16) = buf.get(start..).and_then(|s| s.first_chunk::<16>()) {
        let word = u128::from_le_bytes(*chunk16);
        u128::from(narrow::<u32, _>(len)) | ((word << 32) & INLINE_VIEW_MASKS[len])
    } else {
        make_inline_view_scalar(&buf[start..start + len])
    }
}

#[inline(always)]
pub(super) fn make_german_view_padded(
    buf: &[u8],
    start: usize,
    len: usize,
    buffer_id: u32,
    offset: u32,
) -> (u128, bool) {
    if len <= 12 {
        (make_inline_view_padded(buf, start, len), false)
    } else {
        let len_u32: u32 = narrow(len);
        let prefix = u32::from_le_bytes(
            *buf[start..]
                .first_chunk::<4>()
                .expect("outlined German-string row has len > 12 >= 4"),
        );
        let view = u128::from(len_u32)
            | (u128::from(prefix) << 32)
            | (u128::from(buffer_id) << 64)
            | (u128::from(offset) << 96);
        (view, true)
    }
}

/// Return `true` in strict `O(1)` time when every row in the decoded range is guaranteed to fit
/// inline (`len <= 12`), allowing `range_views` to reuse an L1-hot stack scratch tile instead of
/// allocating and discarding a full-range `output` buffer.
#[inline]
pub(super) fn is_inline_only_o1(page: FrsePage<'_>, range_bytes: usize) -> Result<bool, FrseError> {
    if range_bytes <= 12 {
        return Ok(true);
    }
    let const_len = match page.kind() {
        PageKind::Framed(fp) => fp.row_lens()?.constant_value(),
        PageKind::WholeDict(wd) => wd.dict_row_lens()?.constant_value(),
        PageKind::Constant(c) => Some(narrow(c.value().len())),
    };
    Ok(const_len.is_some_and(|v| v <= 12))
}

#[inline]
pub(super) fn push_views_from_tile(
    tile_bytes: &[u8],
    tile_offsets: &[u32],
    cp: &[u8],
    (base_offset, buffer_id): (u32, u32),
    all_outlined: bool,
    out_views: &mut Vec<u128>,
) -> bool {
    let row_ends = &tile_offsets[1..];
    if row_ends.is_empty() {
        return false;
    }
    if all_outlined {
        let mut start = tile_offsets[0];
        if cp.len() >= 4 {
            // Every row in the tile is guaranteed `> 12 B` and shares `cp[..4]`: pure register
            // arithmetic with zero `tile_bytes` loads, zero length branches, and zero `narrow`.
            let cp_prefix = u32::from_le_bytes([cp[0], cp[1], cp[2], cp[3]]);
            let buf_shifted = (u128::from(cp_prefix) << 32) | (u128::from(buffer_id) << 64);
            out_views.extend(row_ends.iter().map(|&end| {
                let len = end - start;
                let off = base_offset + start;
                start = end;
                u128::from(len) | buf_shifted | (u128::from(off) << 96)
            }));
        } else {
            let buf_shifted = u128::from(buffer_id) << 64;
            out_views.extend(row_ends.iter().map(|&end| {
                let len = end - start;
                let row_start = start as usize;
                let off = base_offset + start;
                start = end;
                let prefix = u32::from_le_bytes(
                    *tile_bytes[row_start..]
                        .first_chunk::<4>()
                        .expect("all_outlined tile rows have len > 12 >= 4"),
                );
                u128::from(len) | (u128::from(prefix) << 32) | buf_shifted | (u128::from(off) << 96)
            }));
        }
        return true;
    }
    let mut has_outlined = false;
    let mut start = tile_offsets[0];
    if cp.len() >= 4 {
        // Every outlined row (`len > 12`) shares the exact same loop-invariant 4-byte German
        // string prefix from `const_prefix`, eliminating per-row loads from `tile_bytes`.
        let cp_prefix = u32::from_le_bytes([cp[0], cp[1], cp[2], cp[3]]);
        let buf_shifted = (u128::from(cp_prefix) << 32) | (u128::from(buffer_id) << 64);
        out_views.extend(row_ends.iter().map(|&end| {
            let len = end - start;
            let row_start = start;
            start = end;
            if len <= 12 {
                make_inline_view_padded(tile_bytes, row_start as usize, len as usize)
            } else {
                has_outlined = true;
                u128::from(len) | buf_shifted | (u128::from(base_offset + row_start) << 96)
            }
        }));
    } else {
        out_views.extend(row_ends.iter().map(|&end| {
            let len = end - start;
            let row_start = start;
            start = end;
            let (view, outlined) = make_german_view_padded(
                tile_bytes,
                row_start as usize,
                len as usize,
                buffer_id,
                base_offset + row_start,
            );
            has_outlined |= outlined;
            view
        }));
    }
    has_outlined
}

#[inline]
pub(super) fn compact_masked_tile_views(
    (tile_data, tile_offs): (&[u8], &[u32]),
    (tile_mask, tile_len): (&[u64], usize),
    (buffer_id, inline_only): (u32, bool),
    output: &mut Vec<u8>,
    out_views: &mut Vec<u128>,
) -> Result<bool, FrseError> {
    let mut has_outlined = false;
    let buf_shifted = u128::from(buffer_id) << 64;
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
            let len = e - s;
            if len == 0 {
                out_views.push(0u128);
                continue;
            }
            if inline_only {
                if len > 12 {
                    return Err(FrseError::CorruptBlock {
                        detail: "inline-only masked tile row exceeds 12 bytes",
                    });
                }
                out_views.push(make_inline_view_padded(tile_data, s, len));
                continue;
            }
            let dst_off = narrow::<u32, _>(output.len());
            let _ = checked_next_offset(output.len(), len)?;
            output.extend_from_slice(&tile_data[s..e]);
            let view = if len <= 12 {
                make_inline_view_padded(tile_data, s, len)
            } else {
                has_outlined = true;
                let prefix = u32::from_le_bytes(
                    *tile_data[s..]
                        .first_chunk::<4>()
                        .expect("outlined German-string row has len > 12 >= 4"),
                );
                u128::from(narrow::<u32, _>(len))
                    | (u128::from(prefix) << 32)
                    | buf_shifted
                    | (u128::from(dst_off) << 96)
            };
            out_views.push(view);
        }
    }
    Ok(has_outlined)
}

pub(super) struct ViewsOut<'a> {
    pub(super) buffer_id: u32,
    pub(super) exact_len: u32,
    pub(super) inline_scratch: bool,
    pub(super) output: &'a mut [u8],
    pub(super) views: &'a mut Vec<u128>,
}

impl ViewsOut<'_> {
    #[inline(always)]
    fn check_tile_capacity(&self, write_off: usize, tile_bytes: usize) -> Result<usize, FrseError> {
        let dst_off = if self.inline_scratch { 0 } else { write_off };
        if tile_bytes > self.exact_len as usize - write_off
            || dst_off + tile_bytes + SIMD_SLOP > self.output.len()
        {
            return Err(FrseError::CorruptBlock {
                detail: "decoded view tile length exceeds output buffer",
            });
        }
        Ok(dst_off)
    }

    /// Validate tile capacity before decoding, run `decode` against the bounded tile output slice
    /// (`tile_bytes + SIMD_SLOP`), verify the returned byte count equals `tile_bytes`, and push
    /// German-string views for the tile while its bytes are L1d-hot.
    #[inline(always)]
    fn decode_tile(
        &mut self,
        write_off: &mut usize,
        tile_bytes: usize,
        tile_offsets: &mut [u32],
        (cp, all_outlined): (&[u8], bool),
        decode: impl FnOnce(&mut [u8], &mut [u32]) -> Result<usize, FrseError>,
    ) -> Result<bool, FrseError> {
        let dst_off = self.check_tile_capacity(*write_off, tile_bytes)?;
        let written = decode(
            &mut self.output[dst_off..dst_off + tile_bytes + SIMD_SLOP],
            tile_offsets,
        )?;
        if written != tile_bytes {
            return Err(FrseError::CorruptBlock {
                detail: "decoded view tile byte length does not match planned tile length",
            });
        }
        let outlined = push_views_from_tile(
            &self.output[dst_off..dst_off + written + SIMD_SLOP],
            tile_offsets,
            cp,
            (narrow(*write_off), self.buffer_id),
            all_outlined,
            self.views,
        );
        *write_off += written;
        Ok(outlined)
    }

    #[inline(always)]
    fn check_exact(&self, write_off: usize) -> Result<(), FrseError> {
        if write_off != self.exact_len as usize {
            return Err(FrseError::CorruptBlock {
                detail: "decoded view byte length does not match range byte length",
            });
        }
        Ok(())
    }
}

/// Plan one L1d-bounded view tile over a `Framed` page's `row_lens` starting at `cur`, returning
/// `(tile_end, tile_bytes)` via O(1) 64-row group cumulative offset loads.
#[inline]
fn plan_framed_view_tile(
    row_lens: IndexedPackedU32<'_>,
    cur: usize,
    range_end: usize,
) -> Result<(usize, usize), FrseError> {
    let limit = cur.saturating_add(VIEW_TILE_ROWS).min(range_end);
    let start_off = row_lens.offset_at(cur);
    let mut pos = cur;
    let mut tile_bytes = 0usize;
    while pos < limit {
        let next = (((pos >> 6) + 1) << 6).min(limit);
        let end_off = row_lens.offset_at(next);
        tile_bytes = end_off
            .checked_sub(start_off)
            .ok_or(FrseError::CorruptBlock {
                detail: "row_lens range offsets are non-monotonic",
            })? as usize;
        pos = next;
        if tile_bytes >= VIEW_TILE_MAX_BYTES {
            break;
        }
    }
    Ok((pos, tile_bytes))
}

#[inline]
fn checked_range_row_bytes(
    row_lens: IndexedPackedU32<'_>,
    rows: Range<usize>,
) -> Result<usize, FrseError> {
    let mut total = 0u32;
    let mut overflow = false;
    for_each_packed_range_chunk(row_lens, rows, |chunk| {
        for &rlen in chunk {
            if let Some(next) = total.checked_add(rlen) {
                total = next;
            } else {
                overflow = true;
            }
        }
    });
    if overflow {
        return Err(FrseError::CorruptBlock {
            detail: "decoded view tile length overflows u32",
        });
    }
    Ok(total as usize)
}

#[inline(never)]
pub(super) fn decode_range_views_inline_scratch_with(
    buffer_id: u32,
    range_bytes: usize,
    out_views: &mut Vec<u128>,
    decode: impl FnOnce(ViewsOut<'_>) -> Result<bool, FrseError>,
) -> Result<(), FrseError> {
    let mut scratch = [0u8; VIEW_TILE_MAX_BYTES + SIMD_SLOP];
    let has_outlined = decode(ViewsOut {
        buffer_id,
        exact_len: narrow(range_bytes),
        inline_scratch: true,
        output: &mut scratch,
        views: out_views,
    })?;
    if has_outlined {
        return Err(FrseError::CorruptBlock {
            detail: "inline-only view range contained out-of-line row",
        });
    }
    Ok(())
}

#[inline(never)]
pub(super) fn decode_range_views_inline_scratch(
    page: FrsePage<'_>,
    range: Range<u32>,
    buffer_id: u32,
    range_bytes: usize,
    out_views: &mut Vec<u128>,
) -> Result<(), FrseError> {
    decode_range_views_inline_scratch_with(buffer_id, range_bytes, out_views, |views_out| {
        decode_range_views_into(page, range, views_out)
    })
}

pub(super) struct IndicesViewsOut<'a> {
    pub(super) row_ids: &'a [u32],
    pub(super) buffer_id: u32,
    pub(super) output: &'a mut Vec<u8>,
    pub(super) views: &'a mut Vec<u128>,
}

fn emit_sparse_flat_whole_dict_views(
    validity: PageValidity<'_>,
    ids_view: MiniBlockIdsView<'_>,
    flat_bytes: &[u8],
    dict_row_lens: IndexedPackedU32<'_>,
    out: IndicesViewsOut<'_>,
) -> Result<bool, FrseError> {
    let mut total_bytes = 0usize;
    let mut has_outlined = false;
    for_each_whole_dict_id(validity, ids_view, out.row_ids, |did| {
        if let Some(did) = did {
            let len = dict_row_lens.value_at(did as usize) as usize;
            has_outlined |= len > 12;
            total_bytes = checked_next_offset(total_bytes, len)? as usize;
        }
        Ok(())
    })?;
    if total_bytes == 0 {
        out.views.resize(out.row_ids.len(), 0u128);
        return Ok(false);
    }
    if !has_outlined {
        for_each_whole_dict_id(validity, ids_view, out.row_ids, |did| {
            let view = match did {
                Some(did) => {
                    let (off, len) = dict_row_lens.offset_and_len_at(did as usize);
                    if len == 0 {
                        0u128
                    } else {
                        make_inline_view_padded(flat_bytes, off as usize, len as usize)
                    }
                }
                None => 0u128,
            };
            out.views.push(view);
            Ok(())
        })?;
        return Ok(false);
    }
    with_slop_vec(out.output, 0, total_bytes, |buf| {
        let mut write_off = 0usize;
        for_each_whole_dict_id(validity, ids_view, out.row_ids, |did| {
            let view = match did {
                Some(did) => {
                    let (off, len) = dict_row_lens.offset_and_len_at(did as usize);
                    let len = len as usize;
                    if len == 0 {
                        0u128
                    } else {
                        let _ =
                            copy_flat_entry(flat_bytes, off as usize, len, buf, narrow(write_off));
                        let (v, _) = make_german_view_padded(
                            buf,
                            write_off,
                            len,
                            out.buffer_id,
                            narrow(write_off),
                        );
                        write_off += len;
                        v
                    }
                }
                None => 0u128,
            };
            out.views.push(view);
            Ok(())
        })
    })?;
    Ok(true)
}

/// Build power-of-two-padded German-string views (`u128`) for every entry in a flat (`Direct +
/// Raw`) `WholeDictionary` `DICT_PAGE`, returning `Ok(true)` iff at least one entry has `len > 12`.
pub(super) fn build_flat_dict_views(
    flat_bytes: &[u8],
    dict_row_lens: IndexedPackedU32<'_>,
    dict_count: usize,
    buffer_id: u32,
    out_dict_views: &mut Vec<u128>,
) -> Result<bool, FrseError> {
    out_dict_views.clear();
    if dict_count == 0 {
        return Ok(false);
    }
    let pow2 = dict_count.next_power_of_two();
    out_dict_views.reserve(pow2);
    let mut off = 0u32;
    let mut has_outlined = false;
    let mut corrupt = false;
    let total = flat_bytes.len();
    for_each_packed_range_chunk(dict_row_lens, 0..dict_count, |chunk| {
        if corrupt {
            return;
        }
        for &rlen in chunk {
            let start = off as usize;
            let len = rlen as usize;
            if start.checked_add(len).is_none_or(|e| e > total) {
                corrupt = true;
                return;
            }
            let (view, outlined) = make_german_view_padded(flat_bytes, start, len, buffer_id, off);
            has_outlined |= outlined;
            out_dict_views.push(view);
            off = off.wrapping_add(rlen);
        }
    });
    if corrupt {
        out_dict_views.clear();
        return Err(FrseError::CorruptBlock {
            detail: "WholeDictionary flat entry length exceeds dictionary payload",
        });
    }
    out_dict_views.resize(pow2, 0u128);
    Ok(has_outlined)
}

/// Gather German-string views for `range` from power-of-two-padded `dict_views` using
/// run-aware `MiniBlockIdsView::for_each_range_runs`.
///
/// If `buffer_id_patch != 0`, out-of-line views (`(view as u32) > 12`) have `buffer_id_patch`
/// OR'd into bits `64..96`.
#[inline]
pub(super) fn gather_dict_views_range(
    ids: MiniBlockIdsView<'_>,
    dict_views: &[u128],
    range: Range<usize>,
    buffer_id_patch: u32,
    out_views: &mut Vec<u128>,
) {
    debug_assert!(dict_views.len().is_power_of_two());
    let mask = dict_views.len() - 1;
    let buf_patch = u128::from(buffer_id_patch) << 64;
    ids.for_each_range_runs(range, |run| match run {
        IdRangeRun::Repeat { id, count } => {
            let mut v = dict_views[(id as usize) & mask];
            if buffer_id_patch != 0 && (v & 0xFFFF_FFFF) > 12 {
                v |= buf_patch;
            }
            out_views.resize(out_views.len() + count, v);
        }
        IdRangeRun::Slice(chunk) => {
            if buffer_id_patch == 0 {
                out_views.extend(chunk.iter().map(|&id| dict_views[(id as usize) & mask]));
            } else {
                out_views.extend(chunk.iter().map(|&id| {
                    let v = dict_views[(id as usize) & mask];
                    if (v & 0xFFFF_FFFF) > 12 {
                        v | buf_patch
                    } else {
                        v
                    }
                }));
            }
        }
    });
}

/// Gather German-string views for arbitrary `row_ids` from power-of-two-padded `dict_views`,
/// returning `true` iff any emitted view is out-of-line (`len > 12`).
#[inline]
pub(super) fn gather_dict_views_indices(
    validity: PageValidity<'_>,
    ids: MiniBlockIdsView<'_>,
    dict_views: &[u128],
    row_ids: &[u32],
    buffer_id_patch: u32,
    out_views: &mut Vec<u128>,
) -> Result<bool, FrseError> {
    debug_assert!(dict_views.len().is_power_of_two());
    let mask = dict_views.len() - 1;
    let buf_patch = u128::from(buffer_id_patch) << 64;
    let mut has_outlined = false;
    for_each_whole_dict_id(validity, ids, row_ids, |did| {
        let view = match did {
            Some(did) => {
                let mut v = dict_views[(did as usize) & mask];
                if (v & 0xFFFF_FFFF) > 12 {
                    has_outlined = true;
                    if buffer_id_patch != 0 {
                        v |= buf_patch;
                    }
                }
                v
            }
            None => 0u128,
        };
        out_views.push(view);
        Ok(())
    })?;
    Ok(has_outlined)
}

fn decode_compressed_dict_views(
    wd: WholeDictPage<'_>,
    buffer_id: u32,
    output: &mut Vec<u8>,
    dict_views: &mut Vec<u128>,
) -> Result<(bool, Option<Vec<u8>>), FrseError> {
    let (dict_has_outlined, temp_buf) = if output.capacity() > 0 {
        let outlined = PageDecoder::new(wd.dict_page()).range_views(
            0..wd.dict_count(),
            buffer_id,
            output,
            dict_views,
        )?;
        (outlined, None)
    } else {
        let mut buf = Vec::new();
        let outlined = PageDecoder::new(wd.dict_page()).range_views(
            0..wd.dict_count(),
            buffer_id,
            &mut buf,
            dict_views,
        )?;
        (outlined, Some(buf))
    };
    let pow2 = (wd.dict_count() as usize).next_power_of_two();
    dict_views.resize(pow2, 0u128);
    Ok((dict_has_outlined, temp_buf))
}

/// Zero-expansion `WholeDictionary` `range_views` / `all_views` decoder: builds `O(D)` dictionary
/// views once and gathers them directly into `out_views`, placing only the deduplicated dictionary
/// bytes (`O(D)`) into `output` when any emitted row is out-of-line (`len > 12`).
///
/// Returns `Ok(Some(has_outlined))` when handled by the zero-expansion path, or `Ok(None)` when
/// the requested sub-range is too small relative to `dict_count` to amortize dictionary setup.
pub(super) fn try_decode_range_views_whole_dict_zero_exp(
    wd: WholeDictPage<'_>,
    range: Range<u32>,
    buffer_id: u32,
    output: &mut Vec<u8>,
    out_views: &mut Vec<u128>,
) -> Result<Option<bool>, FrseError> {
    let range_len = (range.end - range.start) as usize;
    let dict_count = wd.dict_count() as usize;
    if dict_count == 0 {
        output.clear();
        out_views.resize(range_len, 0u128);
        return Ok(Some(false));
    }
    if range_len < (dict_count / 4).max(16) && dict_count > 256 {
        return Ok(None);
    }
    let ids = wd.ids_view()?;
    let mut dict_views = Vec::new();
    let r = range.start as usize..range.end as usize;
    if let (Some(flat_bytes), _) = wd.flat_payload() {
        let dict_has_outlined = build_flat_dict_views(
            flat_bytes,
            wd.dict_row_lens()?,
            dict_count,
            buffer_id,
            &mut dict_views,
        )?;
        out_views.reserve(range_len);
        gather_dict_views_range(ids, &dict_views, r, 0, out_views);
        let has_outlined = dict_has_outlined && out_views.iter().any(|&v| (v & 0xFFFF_FFFF) > 12);
        output.clear();
        if has_outlined {
            output.extend_from_slice(flat_bytes);
        }
        return Ok(Some(has_outlined));
    }

    let (dict_has_outlined, temp_buf) =
        decode_compressed_dict_views(wd, buffer_id, output, &mut dict_views)?;
    out_views.reserve(range_len);
    gather_dict_views_range(ids, &dict_views, r, 0, out_views);
    let has_outlined = dict_has_outlined && out_views.iter().any(|&v| (v & 0xFFFF_FFFF) > 12);
    if has_outlined {
        if let Some(buf) = temp_buf {
            *output = buf;
        }
    } else {
        output.clear();
    }
    Ok(Some(has_outlined))
}

pub(super) fn decode_indices_views_whole_dict(
    wd: WholeDictPage<'_>,
    out: IndicesViewsOut<'_>,
) -> Result<bool, FrseError> {
    let validity = wd.page.page_validity();
    let ids_view = wd.ids_view()?;
    let dict_count = wd.dict_count() as usize;
    if dict_count == 0 {
        out.output.clear();
        out.views.resize(out.row_ids.len(), 0u128);
        return Ok(false);
    }

    if let (Some(flat_bytes), _) = wd.flat_payload() {
        let dict_row_lens = wd.dict_row_lens()?;
        if out.row_ids.len() >= (dict_count / 4).max(16) || dict_count <= 256 {
            let mut dict_views = Vec::new();
            let dict_has_outlined = build_flat_dict_views(
                flat_bytes,
                dict_row_lens,
                dict_count,
                out.buffer_id,
                &mut dict_views,
            )?;
            let has_outlined = gather_dict_views_indices(
                validity,
                ids_view,
                &dict_views,
                out.row_ids,
                0,
                out.views,
            )?;
            out.output.clear();
            if dict_has_outlined && has_outlined {
                out.output.extend_from_slice(flat_bytes);
                return Ok(true);
            }
            return Ok(false);
        }
        return emit_sparse_flat_whole_dict_views(
            validity,
            ids_view,
            flat_bytes,
            dict_row_lens,
            out,
        );
    }

    if out.row_ids.len() >= (dict_count / 8).max(32) {
        let mut dict_views = Vec::new();
        let (dict_has_outlined, temp_buf) =
            decode_compressed_dict_views(wd, out.buffer_id, out.output, &mut dict_views)?;
        let has_outlined =
            gather_dict_views_indices(validity, ids_view, &dict_views, out.row_ids, 0, out.views)?;
        if dict_has_outlined && has_outlined {
            if let Some(buf) = temp_buf {
                *out.output = buf;
            }
            return Ok(true);
        }
        out.output.clear();
        return Ok(false);
    }

    decode_indices_views_whole_dict_sparse_compressed(wd, validity, ids_view, out)
}

fn decode_indices_views_whole_dict_sparse_compressed(
    wd: WholeDictPage<'_>,
    validity: PageValidity<'_>,
    ids_view: MiniBlockIdsView<'_>,
    out: IndicesViewsOut<'_>,
) -> Result<bool, FrseError> {
    // Sparse compressed dictionary: hoist `decode_framed_targets` once over gathered dict IDs
    // instead of re-opening `SymbolTable` / section views per row.
    let dict_fp = wd.dict_framed();
    let dict_row_lens = wd.dict_row_lens()?;
    let dict_plens = dict_fp.delta16_prefix_lens()?;
    let mut dict_ids = Vec::with_capacity(out.row_ids.len());
    let mut offsets = Vec::with_capacity(out.row_ids.len() + 1);
    offsets.push(0u32);
    let mut pos = 0usize;
    let mut has_outlined = false;
    for_each_whole_dict_id(validity, ids_view, out.row_ids, |did| {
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
    if pos == 0 {
        out.views.resize(out.row_ids.len(), 0u128);
        return Ok(false);
    }
    if !has_outlined {
        let mut scratch = vec![0u8; pos + SIMD_SLOP];
        decode_framed_targets(
            dict_fp,
            dict_row_lens,
            dict_plens,
            RowTargets::Gather {
                row_ids: &dict_ids,
                offsets: &offsets,
                output: &mut scratch[..pos],
            },
        )?;
        let _ = push_views_from_tile(
            &scratch,
            &offsets,
            &[],
            (0, out.buffer_id),
            false,
            out.views,
        );
        return Ok(false);
    }
    with_slop_vec(out.output, 0, pos, |buf| {
        decode_framed_targets(
            dict_fp,
            dict_row_lens,
            dict_plens,
            RowTargets::Gather {
                row_ids: &dict_ids,
                offsets: &offsets,
                output: &mut buf[..pos],
            },
        )?;
        let _ = push_views_from_tile(buf, &offsets, &[], (0, out.buffer_id), false, out.views);
        Ok::<(), FrseError>(())
    })?;
    Ok(true)
}

pub(super) fn measure_gather_views(
    validity: PageValidity<'_>,
    lens: IndexedPackedU32<'_>,
    row_ids: &[u32],
) -> Result<(usize, bool), FrseError> {
    if matches!(validity, PageValidity::AllValid)
        && let Some(c) = lens.constant_value()
    {
        let total_u64 =
            (row_ids.len() as u64)
                .checked_mul(u64::from(c))
                .ok_or(FrseError::OffsetOverflow {
                    detail: "gathered output length exceeds u32::MAX",
                })?;
        let total = u32::try_from(total_u64).map_err(|_| FrseError::OffsetOverflow {
            detail: "gathered output length exceeds u32::MAX",
        })? as usize;
        return Ok((total, c > 12));
    }
    let mut total = 0usize;
    let mut has_outlined = false;
    let mut cached_len_group = usize::MAX;
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    for &id in row_ids {
        let row_idx = id as usize;
        if !validity.is_valid(row_idx) {
            continue;
        }
        let g = row_idx >> 6;
        if g != cached_len_group {
            let _ = lens.unpack_group(g, &mut rlen_buf);
            cached_len_group = g;
        }
        let rlen = rlen_buf[row_idx & 63] as usize;
        has_outlined |= rlen > 12;
        total = checked_next_offset(total, rlen)? as usize;
    }
    Ok((total, has_outlined))
}

#[derive(Clone, Copy)]
enum FramedGatherViewsMode {
    Replace,
    Append { inline_only: bool },
}

fn decode_indices_views_framed_impl(
    fp: FramedPage<'_>,
    out: IndicesViewsOut<'_>,
    mode: FramedGatherViewsMode,
) -> Result<bool, FrseError> {
    if out.row_ids.is_empty() {
        return Ok(false);
    }
    if matches!(fp.layout.residuals, ResidualLayout::Empty) {
        out.views.resize(out.views.len() + out.row_ids.len(), 0u128);
        return Ok(false);
    }
    let lens = fp.row_lens()?;
    let validity = fp.validity();
    let (total_bytes, has_outlined) = measure_gather_views(validity, lens, out.row_ids)?;
    if total_bytes == 0 {
        out.views.resize(out.views.len() + out.row_ids.len(), 0u128);
        return Ok(false);
    }
    let use_inline_only = match mode {
        FramedGatherViewsMode::Replace => !has_outlined,
        FramedGatherViewsMode::Append { inline_only: true } => {
            if has_outlined {
                return Err(FrseError::CorruptBlock {
                    detail: "inline-only gather tile contained out-of-line row",
                });
            }
            true
        }
        FramedGatherViewsMode::Append { inline_only: false } => false,
    };
    let plens = fp.delta16_prefix_lens()?;
    if use_inline_only {
        decode_framed_targets(
            fp,
            lens,
            plens,
            RowTargets::GatherViews(GatherViewsSink {
                validity,
                lens,
                row_ids: out.row_ids,
                buffer_id: out.buffer_id,
                base_offset: 0,
                output: None,
                out_views: out.views,
            }),
        )?;
        return Ok(false);
    }
    let base = match mode {
        FramedGatherViewsMode::Replace => 0,
        FramedGatherViewsMode::Append { .. } => {
            let base = out.output.len();
            let _ = checked_next_offset(base, total_bytes)?;
            base
        }
    };
    with_slop_vec(out.output, base, total_bytes, |buf| {
        decode_framed_targets(
            fp,
            lens,
            plens,
            RowTargets::GatherViews(GatherViewsSink {
                validity,
                lens,
                row_ids: out.row_ids,
                buffer_id: out.buffer_id,
                base_offset: narrow(base),
                output: Some(buf),
                out_views: out.views,
            }),
        )
    })?;
    Ok(has_outlined)
}

pub(super) fn decode_indices_views_framed(
    fp: FramedPage<'_>,
    out: IndicesViewsOut<'_>,
) -> Result<bool, FrseError> {
    decode_indices_views_framed_impl(fp, out, FramedGatherViewsMode::Replace)
}

/// Append gather-decoded views for `out.row_ids` onto existing `(out.output, out.views)`
/// (preserving existing bytes in `out.output` when `!inline_only`, so `out.output` stays the exact
/// concatenation of all emitted rows across tiles in `mask_range_views_tiled`).
pub(super) fn decode_indices_views_framed_append(
    fp: FramedPage<'_>,
    out: IndicesViewsOut<'_>,
    inline_only: bool,
) -> Result<bool, FrseError> {
    decode_indices_views_framed_impl(fp, out, FramedGatherViewsMode::Append { inline_only })
}

pub(super) fn decode_direct_raw_views(
    raw_view: RawPayloadView<'_>,
    row_lens: IndexedPackedU32<'_>,
    range: Range<usize>,
    out: ViewsOut<'_>,
) -> Result<bool, FrseError> {
    let raw_start = row_lens.offset_at(range.start) as usize;
    let raw_end = row_lens.offset_at(range.end) as usize;
    let total = raw_end
        .checked_sub(raw_start)
        .ok_or(FrseError::CorruptBlock {
            detail: "raw view row_lens range offsets are non-monotonic",
        })?;
    if total != out.exact_len as usize || raw_end > raw_view.data.len() {
        return Err(FrseError::CorruptBlock {
            detail: "raw view payload length mismatch",
        });
    }
    if out.inline_scratch {
        return push_direct_raw_inline_views(
            raw_view.data,
            raw_start,
            total,
            row_lens,
            range,
            out.views,
        );
    }
    out.output[..total].copy_from_slice(&raw_view.data[raw_start..raw_end]);
    if let Some(const_len) = row_lens.constant_value()
        && const_len > 12
    {
        return push_const_outlined_raw_views(
            out.output,
            total,
            range.end - range.start,
            const_len,
            out.buffer_id,
            out.views,
        );
    }
    let mut has_outlined = false;
    let mut off = 0u32;
    let mut corrupt = false;
    for_each_packed_range_chunk(row_lens, range, |chunk| {
        if corrupt {
            return;
        }
        for &rlen in chunk {
            let start = off as usize;
            if start.checked_add(rlen as usize).is_none_or(|e| e > total) {
                corrupt = true;
                return;
            }
            let (view, outlined) =
                make_german_view_padded(out.output, start, rlen as usize, out.buffer_id, off);
            has_outlined |= outlined;
            out.views.push(view);
            off += rlen;
        }
    });
    if corrupt || off as usize != total {
        return Err(FrseError::CorruptBlock {
            detail: "raw view row lengths do not match range byte length",
        });
    }
    Ok(has_outlined)
}

fn push_direct_raw_inline_views(
    data: &[u8],
    raw_start: usize,
    total: usize,
    row_lens: IndexedPackedU32<'_>,
    range: Range<usize>,
    out_views: &mut Vec<u128>,
) -> Result<bool, FrseError> {
    // Inline-only zero-copy fast path: emit views directly from `data` without copying into
    // `output`. `make_inline_view_padded` safely handles the final <= 15 B tail.
    let mut off = 0u32;
    let mut corrupt = false;
    for_each_packed_range_chunk(row_lens, range, |chunk| {
        if corrupt {
            return;
        }
        for &rlen in chunk {
            let start = off as usize;
            if rlen > 12 || start.checked_add(rlen as usize).is_none_or(|e| e > total) {
                corrupt = true;
                return;
            }
            out_views.push(make_inline_view_padded(
                data,
                raw_start + start,
                rlen as usize,
            ));
            off += rlen;
        }
    });
    if corrupt || off as usize != total {
        return Err(FrseError::CorruptBlock {
            detail: "raw view row lengths do not match range byte length",
        });
    }
    Ok(false)
}

fn push_const_outlined_raw_views(
    output: &[u8],
    total: usize,
    row_count: usize,
    const_len: u32,
    buffer_id: u32,
    out_views: &mut Vec<u128>,
) -> Result<bool, FrseError> {
    if (row_count as u64).checked_mul(u64::from(const_len)) != Some(total as u64) {
        return Err(FrseError::CorruptBlock {
            detail: "raw view row lengths do not match range byte length",
        });
    }
    let buf_shifted = u128::from(buffer_id) << 64;
    let len_u128 = u128::from(const_len);
    let mut off = 0u32;
    out_views.extend((0..row_count).map(|_| {
        let prefix = u32::from_le_bytes(
            *output[off as usize..]
                .first_chunk::<4>()
                .expect("const_len > 12 >= 4"),
        );
        let view = len_u128 | (u128::from(prefix) << 32) | buf_shifted | (u128::from(off) << 96);
        off += const_len;
        view
    }));
    Ok(row_count > 0)
}

pub(super) fn decode_direct_row_lz_views(
    lz_view: RowLzPayloadView<'_>,
    row_lens: IndexedPackedU32<'_>,
    cp: &[u8],
    range: Range<usize>,
    out: ViewsOut<'_>,
) -> Result<bool, FrseError> {
    let cp_len = cp.len();
    let mut write_off = 0usize;
    let mut has_outlined = false;
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut comp_offs = [0usize; PACKED_GROUP_SIZE + 1];
    let mut cur = range.start;
    while cur < range.end {
        let g = cur >> 6;
        let lane = cur & 63;
        let glen = row_lens.unpack_group(g, &mut rlen_buf);
        let _ = lz_view.unpack_group_offsets(g, &mut comp_offs);
        let take = (glen - lane).min(range.end - cur);
        for idx in lane..lane + take {
            let rlen = rlen_buf[idx] as usize;
            let span = comp_offs[idx]..comp_offs[idx + 1];
            if rlen > 0 {
                let dst_off = if out.inline_scratch { 0 } else { write_off };
                if rlen < cp_len
                    || write_off
                        .checked_add(rlen)
                        .is_none_or(|end| end > out.exact_len as usize)
                    || dst_off
                        .checked_add(rlen)
                        .and_then(|end| end.checked_add(SIMD_SLOP))
                        .is_none_or(|end| end > out.output.len())
                    || span.end > lz_view.stream_len()
                {
                    return Err(FrseError::CorruptBlock {
                        detail: "row_lz view row lengths exceed output or stream bounds",
                    });
                }
                if cp_len > 0 {
                    out.output[dst_off..dst_off + cp_len].copy_from_slice(cp);
                }
                let res_len = rlen - cp_len;
                if res_len > 0 {
                    lz_view.decode_span_padded(span, &mut out.output[dst_off + cp_len..], res_len);
                }
                let (view, outlined) = make_german_view_padded(
                    out.output,
                    dst_off,
                    rlen,
                    out.buffer_id,
                    narrow(write_off),
                );
                has_outlined |= outlined;
                out.views.push(view);
                write_off += rlen;
            } else {
                out.views.push(0u128);
            }
        }
        cur += take;
    }
    if write_off != out.exact_len as usize {
        return Err(FrseError::CorruptBlock {
            detail: "row_lz view decoded byte length does not match range byte length",
        });
    }
    Ok(has_outlined)
}

#[inline(always)]
fn fill_symbol_view_tile_offsets(
    row_lens: IndexedPackedU32<'_>,
    cur: &mut usize,
    range_end: usize,
    tile_max_bytes: usize,
    tile_offsets: &mut [u32; VIEW_TILE_ROWS + 1],
) -> Result<(usize, u32, u32), FrseError> {
    let mut tile_rows = 0usize;
    let mut tile_bytes = 0u32;
    let mut min_rlen = u32::MAX;
    tile_offsets[0] = 0;
    while *cur < range_end && tile_rows < VIEW_TILE_ROWS {
        let g = *cur >> 6;
        let lane = *cur & 63;
        let max_take = (VIEW_TILE_ROWS - tile_rows).min(range_end - *cur);
        let mut gbuf = [0u32; PACKED_GROUP_SIZE];
        let glen = row_lens.unpack_group(g, &mut gbuf);
        let take = (glen - lane).min(max_take);
        for &rlen in &gbuf[lane..lane + take] {
            min_rlen = min_rlen.min(rlen);
            tile_bytes = tile_bytes
                .checked_add(rlen)
                .ok_or(FrseError::CorruptBlock {
                    detail: "decoded view tile length overflows u32",
                })?;
            tile_rows += 1;
            tile_offsets[tile_rows] = tile_bytes;
        }
        *cur += take;
        if tile_bytes as usize >= tile_max_bytes {
            break;
        }
    }
    Ok((tile_rows, tile_bytes, min_rlen))
}

#[inline(never)]
pub(super) fn decode_direct_symbol_views(
    table: &SymbolTable,
    sym_view: SymbolPayloadView<'_>,
    row_lens: IndexedPackedU32<'_>,
    cp: &[u8],
    range: Range<usize>,
    mut views_out: ViewsOut<'_>,
) -> Result<bool, FrseError> {
    let tile_max_bytes = if table.width() == SymbolWidth::U12 {
        U12_VIEW_TILE_MAX_BYTES
    } else {
        VIEW_TILE_MAX_BYTES
    };
    let mut tile_offsets = [0u32; VIEW_TILE_ROWS + 1];
    let mut has_outlined = false;
    let mut write_off = 0usize;
    let mut cur = range.start;
    let mut body_scratch = Vec::new();
    dispatch!(Level::new(), simd => {
        while cur < range.end {
            let tile_start = cur;
            let (tile_rows, tile_bytes, min_rlen) = fill_symbol_view_tile_offsets(
                row_lens,
                &mut cur,
                range.end,
                tile_max_bytes,
                &mut tile_offsets,
            )?;
            let all_outlined = tile_rows > 0 && min_rlen > 12;
            let no_empty = tile_rows > 0 && min_rlen as usize >= cp.len();
            let written = tile_bytes as usize;
            has_outlined |= views_out.decode_tile(
                &mut write_off,
                written,
                &mut tile_offsets[..=tile_rows],
                (cp, all_outlined),
                |tile_out, offs| {
                    if written > 0 {
                        if cp.is_empty() {
                            decode_direct_symbol_plain(
                                simd,
                                table,
                                sym_view,
                                tile_start..cur,
                                tile_out,
                                offs,
                            );
                        } else {
                            decode_direct_symbol_prefixed(
                                simd,
                                (table, sym_view),
                                (cp, no_empty),
                                tile_start..cur,
                                RangeOut {
                                    output: tile_out,
                                    row_offsets: offs,
                                },
                                &mut body_scratch,
                            );
                        }
                    }
                    Ok(written)
                },
            )?;
        }
        Ok::<(), FrseError>(())
    })?;
    views_out.check_exact(write_off)?;
    Ok(has_outlined)
}

pub(super) fn unpack_delta16_view_tile_meta(
    row_lens: IndexedPackedU32<'_>,
    plens: IndexedPackedU32<'_>,
    cp_len: u32,
    rows: Range<usize>,
    tile_rlens: &mut [u32; VIEW_TILE_ROWS],
    tile_plens: &mut [u32; VIEW_TILE_ROWS],
) -> Result<(usize, usize, usize, bool), FrseError> {
    let mut gbuf = GroupLens::new();
    let mut cur = rows.start;
    let mut tile_rows = 0usize;
    let mut tile_bytes = 0u32;
    let mut tile_suf = 0usize;
    let mut min_rlen = u32::MAX;
    while cur < rows.end && tile_rows < VIEW_TILE_ROWS {
        let g = cur >> 6;
        let lane = cur & 63;
        let glen = gbuf.unpack(g, row_lens, Some(plens));
        let take = (glen - lane)
            .min(rows.end - cur)
            .min(VIEW_TILE_ROWS - tile_rows);
        let rslice = &gbuf.rlens[lane..lane + take];
        let pslice = &gbuf.plens[lane..lane + take];
        tile_rlens[tile_rows..tile_rows + take].copy_from_slice(rslice);
        tile_plens[tile_rows..tile_rows + take].copy_from_slice(pslice);
        for (&rl, &pl) in rslice.iter().zip(pslice) {
            min_rlen = min_rlen.min(rl);
            tile_bytes = tile_bytes.checked_add(rl).ok_or(FrseError::CorruptBlock {
                detail: "decoded view tile length overflows u32",
            })?;
            if rl > 0 {
                let res_len = rl
                    .checked_sub(cp_len)
                    .and_then(|b| b.checked_sub(pl))
                    .ok_or(FrseError::CorruptBlock {
                        detail: "delta16 prefix length exceeds row body length",
                    })?;
                tile_suf =
                    tile_suf
                        .checked_add(res_len as usize)
                        .ok_or(FrseError::CorruptBlock {
                            detail: "delta16 view tile suffix length overflow",
                        })?;
            }
        }
        tile_rows += take;
        cur += take;
        if tile_bytes as usize >= VIEW_TILE_MAX_BYTES {
            break;
        }
    }
    Ok((
        tile_rows,
        tile_bytes as usize,
        tile_suf,
        tile_rows > 0 && min_rlen > 12,
    ))
}

fn decode_delta16_symbol_lanes_views<S: Simd>(
    simd: S,
    src: Delta16SymSrc<'_>,
    cp: &[u8],
    rows: Range<usize>,
    (write_off, tile_offsets): (&mut usize, &mut [u32; VIEW_TILE_ROWS + 1]),
    views_out: &mut ViewsOut<'_>,
) -> Result<bool, FrseError> {
    let tile_rows = rows.end - rows.start;
    let tile_bytes = checked_range_row_bytes(src.row_lens, rows.clone())?;
    views_out.decode_tile(
        write_off,
        tile_bytes,
        &mut tile_offsets[..=tile_rows],
        (cp, false),
        |tile_out, offs| {
            offs[0] = 0;
            let mut chain = Delta16Chain::new(
                cp,
                RangeOut {
                    output: tile_out,
                    row_offsets: offs,
                },
            );
            decode_delta16_symbol_lanes(simd, src, rows, &mut chain);
            Ok(chain.written_u32() as usize)
        },
    )
}

fn decode_delta16_symbol_views_tiles<S: Simd>(
    simd: S,
    src: Delta16SymSrc<'_>,
    cp: &[u8],
    range: Range<usize>,
    (write_off, tile_offsets): (&mut usize, &mut [u32; VIEW_TILE_ROWS + 1]),
    views_out: &mut ViewsOut<'_>,
) -> Result<bool, FrseError> {
    let cp_len: u32 = narrow(cp.len());
    let mut tile_rlens = [0u32; VIEW_TILE_ROWS];
    let mut tile_plens = [0u32; VIEW_TILE_ROWS];
    let mut suf_scratch = Vec::new();
    let mut has_outlined = false;
    let mut cur = range.start;
    while cur < range.end {
        if range.end - cur < PACKED_GROUP_SIZE {
            has_outlined |= decode_delta16_symbol_lanes_views(
                simd,
                src,
                cp,
                cur..range.end,
                (write_off, tile_offsets),
                views_out,
            )?;
            break;
        }
        let (tile_rows, tile_bytes, tile_suf, all_outlined) = unpack_delta16_view_tile_meta(
            src.row_lens,
            src.plens,
            cp_len,
            cur..range.end,
            &mut tile_rlens,
            &mut tile_plens,
        )?;
        let next_row = cur + tile_rows;
        has_outlined |= views_out.decode_tile(
            write_off,
            tile_bytes,
            &mut tile_offsets[..=tile_rows],
            (cp, all_outlined),
            |tile_out, offs| {
                let suf_buf = if tile_suf > 0 {
                    let needed = tile_suf + SIMD_SLOP;
                    if suf_scratch.len() < needed {
                        suf_scratch.resize(needed, 0);
                    }
                    decode_delta16_symbol_tile(
                        simd,
                        src.table,
                        src.sym_view,
                        cur..next_row,
                        (&tile_rlens[..tile_rows], &tile_plens[..tile_rows], cp_len),
                        &mut suf_scratch[..needed],
                    );
                    &suf_scratch[..needed]
                } else {
                    &[]
                };
                offs[0] = 0;
                let mut chain = Delta16Chain::new(
                    cp,
                    RangeOut {
                        output: tile_out,
                        row_offsets: offs,
                    },
                );
                chain.assemble_tile(
                    simd,
                    cur,
                    (&tile_rlens[..tile_rows], &tile_plens[..tile_rows]),
                    (suf_buf, tile_suf),
                );
                Ok(chain.written_u32() as usize)
            },
        )?;
        cur = next_row;
    }
    Ok(has_outlined)
}

#[inline(never)]
pub(super) fn decode_delta16_symbol_views(
    src: Delta16SymSrc<'_>,
    cp: &[u8],
    range: Range<usize>,
    mut views_out: ViewsOut<'_>,
) -> Result<bool, FrseError> {
    let mut tile_offsets = [0u32; VIEW_TILE_ROWS + 1];
    let mut has_outlined = false;
    let mut write_off = 0usize;
    dispatch!(Level::new(), simd => {
        if range.end - range.start < PACKED_GROUP_SIZE {
            has_outlined |= decode_delta16_symbol_lanes_views(
                simd,
                src,
                cp,
                range,
                (&mut write_off, &mut tile_offsets),
                &mut views_out,
            )?;
            return Ok::<(), FrseError>(());
        }
        let aligned_start = range.start.next_multiple_of(DELTA16_GROUP_SIZE).min(range.end);
        if aligned_start > range.start {
            has_outlined |= decode_delta16_symbol_lanes_views(
                simd,
                src,
                cp,
                range.start..aligned_start,
                (&mut write_off, &mut tile_offsets),
                &mut views_out,
            )?;
        }
        has_outlined |= decode_delta16_symbol_views_tiles(
            simd,
            src,
            cp,
            aligned_start..range.end,
            (&mut write_off, &mut tile_offsets),
            &mut views_out,
        )?;
        Ok::<(), FrseError>(())
    })?;
    views_out.check_exact(write_off)?;
    Ok(has_outlined)
}

#[inline(always)]
fn const_radix_view_tile_rows(const_len: u32) -> usize {
    if const_len == 0 {
        return VIEW_TILE_ROWS;
    }
    let max_rows =
        (VIEW_TILE_MAX_BYTES / const_len as usize).clamp(PACKED_GROUP_SIZE, VIEW_TILE_ROWS);
    (max_rows & !(PACKED_GROUP_SIZE - 1)).max(PACKED_GROUP_SIZE)
}

#[inline(never)]
pub(super) fn decode_direct_radix_views(
    ctx: RadixGroupCtx<'_>,
    row_lens: IndexedPackedU32<'_>,
    range: Range<usize>,
    can_trust_cp_all_outlined: bool,
    mut views_out: ViewsOut<'_>,
) -> Result<bool, FrseError> {
    let mut tile_offsets = [0u32; VIEW_TILE_ROWS + 1];
    let mut has_outlined = false;
    let mut write_off = 0usize;
    let mut cur = range.start;
    let const_clean = (ctx.exceptions.is_none() && matches!(ctx.validity, PageValidity::AllValid))
        .then(|| row_lens.constant_value())
        .flatten();
    let const_step = const_clean.map_or(VIEW_TILE_ROWS, const_radix_view_tile_rows);
    let all_outlined = const_clean.is_some_and(|c| c > 12) || can_trust_cp_all_outlined;
    dispatch!(Level::new(), simd => {
        let regs = RadixRegs::load(simd, ctx.meta);
        let mut rbuf = RadixGroupBuf::new();
        while cur < range.end {
            let (tile_end, tile_bytes) = if let Some(const_len) = const_clean {
                let end = (cur + const_step).min(range.end);
                let bytes = (end - cur)
                    .checked_mul(const_len as usize)
                    .ok_or(FrseError::CorruptBlock {
                        detail: "decoded view tile length overflow",
                    })?;
                (end, bytes)
            } else {
                plan_framed_view_tile(row_lens, cur, range.end)?
            };
            let tile_rows = tile_end - cur;
            has_outlined |= views_out.decode_tile(
                &mut write_off,
                tile_bytes,
                &mut tile_offsets[..=tile_rows],
                (ctx.cp, all_outlined),
                |tile_out, offs| {
                    offs[0] = 0;
                    let out = RangeOut {
                        output: tile_out,
                        row_offsets: offs,
                    };
                    let written = if let Some(const_len) = const_clean {
                        decode_direct_radix_const_len(
                            simd,
                            &regs,
                            ctx,
                            const_len,
                            cur..tile_end,
                            out,
                        )
                    } else {
                        decode_direct_radix_general_tile(
                            simd,
                            &regs,
                            ctx,
                            (row_lens, &mut rbuf, cur..tile_end),
                            out,
                        )
                    };
                    Ok(written as usize)
                },
            )?;
            cur = tile_end;
        }
        Ok::<(), FrseError>(())
    })?;
    views_out.check_exact(write_off)?;
    Ok(has_outlined)
}

#[inline(never)]
pub(super) fn decode_delta16_radix_views(
    ctx: RadixGroupCtx<'_>,
    (row_lens, plens): (IndexedPackedU32<'_>, IndexedPackedU32<'_>),
    range: Range<usize>,
    can_trust_cp_all_outlined: bool,
    mut views_out: ViewsOut<'_>,
) -> Result<bool, FrseError> {
    let mut tile_offsets = [0u32; VIEW_TILE_ROWS + 1];
    let mut has_outlined = false;
    let mut write_off = 0usize;
    let mut cur = range.start;
    let all_outlined = can_trust_cp_all_outlined;
    dispatch!(Level::new(), simd => {
        let regs = RadixRegs::load(simd, ctx.meta);
        let mut rbuf = RadixGroupBuf::new();
        while cur < range.end {
            let (tile_end, tile_bytes) = plan_framed_view_tile(row_lens, cur, range.end)?;
            let tile_rows = tile_end - cur;
            has_outlined |= views_out.decode_tile(
                &mut write_off,
                tile_bytes,
                &mut tile_offsets[..=tile_rows],
                (ctx.cp, all_outlined),
                |tile_out, offs| {
                    offs[0] = 0;
                    let written = decode_delta16_radix_tile(
                        simd,
                        &regs,
                        ctx,
                        (row_lens, plens, &mut rbuf, cur..tile_end),
                        RangeOut {
                            output: tile_out,
                            row_offsets: offs,
                        },
                    );
                    Ok(written as usize)
                },
            )?;
            cur = tile_end;
        }
        Ok::<(), FrseError>(())
    })?;
    views_out.check_exact(write_off)?;
    Ok(has_outlined)
}

fn decode_framed_range_views(
    page: FrsePage<'_>,
    fp: FramedPage<'_>,
    range: Range<u32>,
    views_out: ViewsOut<'_>,
) -> Result<bool, FrseError> {
    let plens = fp.delta16_prefix_lens()?;
    let row_lens = fp.row_lens()?;
    let cp = fp.const_prefix();
    let can_trust_cp_all_outlined = page.validated
        && !fp.layout.header.const_prefix_allows_empty()
        && cp.len() > 12
        && matches!(fp.validity(), PageValidity::AllValid);
    let r = (range.start as usize)..(range.end as usize);
    match (plens, fp.layout.residuals) {
        (None, ResidualLayout::Raw { payload }) if cp.is_empty() => {
            decode_direct_raw_views(fp.raw_view(payload)?, row_lens, r, views_out)
        }
        (None, ResidualLayout::RowLz { payload }) => {
            decode_direct_row_lz_views(fp.row_lz_view(payload)?, row_lens, cp, r, views_out)
        }
        (
            None,
            ResidualLayout::Symbol {
                symbol_table,
                payload,
            },
        ) => {
            let sym_view = fp.symbol_view(payload)?;
            fp.with_symbol_table(symbol_table, |table| {
                decode_direct_symbol_views(table, sym_view, row_lens, cp, r, views_out)
            })
        }
        (None, ResidualLayout::Radix { .. }) => fp.with_radix_ctx(|ctx| {
            decode_direct_radix_views(ctx, row_lens, r, can_trust_cp_all_outlined, views_out)
        })?,
        (
            Some(plens),
            ResidualLayout::Symbol {
                symbol_table,
                payload,
            },
        ) => {
            let sym_view = fp.symbol_view(payload)?;
            fp.with_symbol_table(symbol_table, |table| {
                decode_delta16_symbol_views(
                    Delta16SymSrc {
                        table,
                        sym_view,
                        row_lens,
                        plens,
                    },
                    cp,
                    r,
                    views_out,
                )
            })
        }
        (Some(plens), ResidualLayout::Radix { .. }) => fp.with_radix_ctx(|ctx| {
            decode_delta16_radix_views(
                ctx,
                (row_lens, plens),
                r,
                can_trust_cp_all_outlined,
                views_out,
            )
        })?,
        _ => decode_range_views_tiled(page, range, views_out),
    }
}

#[inline(never)]
pub(super) fn decode_range_views_into(
    page: FrsePage<'_>,
    range: Range<u32>,
    views_out: ViewsOut<'_>,
) -> Result<bool, FrseError> {
    match page.kind() {
        PageKind::Framed(fp) => decode_framed_range_views(page, fp, range, views_out),
        PageKind::WholeDict(_) | PageKind::Constant(_) => {
            decode_range_views_tiled(page, range, views_out)
        }
    }
}

pub(super) fn decode_constant_range_views(
    c: ConstantPage<'_>,
    range: Range<u32>,
    buffer_id: u32,
    output: &mut Vec<u8>,
    out_views: &mut Vec<u128>,
) -> bool {
    let val = c.value();
    let count = (range.end - range.start) as usize;
    let (val_view, outlined) = make_german_view_padded(val, 0, val.len(), buffer_id, 0);
    let validity = c.validity();
    let any_valid = if matches!(validity, PageValidity::AllValid) {
        out_views.resize(count, val_view);
        count > 0
    } else {
        out_views.reserve(count);
        let num_rows = c.page.row_count() as usize;
        let mut any = false;
        let mut pos = range.start as usize;
        let end = range.end as usize;
        while pos < end {
            let g = pos >> BITMAP_WORD_SHIFT;
            let lane = pos & (BITMAP_WORD_BITS - 1);
            let take = (BITMAP_WORD_BITS - lane).min(end - pos);
            let mask = word_tail_mask(take);
            let w = (validity.word(g, num_rows) >> lane) & mask;
            if w == 0 {
                out_views.resize(out_views.len() + take, 0u128);
            } else if w == mask {
                any = true;
                out_views.resize(out_views.len() + take, val_view);
            } else {
                any = true;
                let mut bits = w;
                for _ in 0..take {
                    out_views.push(if (bits & 1) != 0 { val_view } else { 0u128 });
                    bits >>= 1;
                }
            }
            pos += take;
        }
        any
    };
    output.clear();
    if outlined && any_valid {
        output.extend_from_slice(val);
        true
    } else {
        false
    }
}

pub(super) fn decode_constant_indices_views(
    c: ConstantPage<'_>,
    row_ids: &[u32],
    buffer_id: u32,
    output: &mut Vec<u8>,
    out_views: &mut Vec<u128>,
) -> bool {
    let val = c.value();
    let (val_view, outlined) = make_german_view_padded(val, 0, val.len(), buffer_id, 0);
    let validity = c.validity();
    let any_valid = if matches!(validity, PageValidity::AllValid) {
        out_views.resize(row_ids.len(), val_view);
        !row_ids.is_empty()
    } else {
        out_views.reserve(row_ids.len());
        let mut any = false;
        for &id in row_ids {
            if validity.is_valid(id as usize) {
                any = true;
                out_views.push(val_view);
            } else {
                out_views.push(0u128);
            }
        }
        any
    };
    output.clear();
    if outlined && any_valid {
        output.extend_from_slice(val);
        true
    } else {
        false
    }
}

pub(super) fn decode_range_views_tiled(
    page: FrsePage<'_>,
    range: Range<u32>,
    mut views_out: ViewsOut<'_>,
) -> Result<bool, FrseError> {
    let decoder = PageDecoder::new(page);
    let cp = match page.kind() {
        PageKind::Framed(fp) => fp.const_prefix(),
        PageKind::WholeDict(_) | PageKind::Constant(_) => &[],
    };
    let mut tile_offsets = [0u32; VIEW_TILE_ROWS + 1];
    let mut has_outlined = false;
    let mut write_off = 0usize;
    let mut cur = range.start;
    while cur < range.end {
        let tile_end = cur
            .saturating_add(narrow::<u32, _>(VIEW_TILE_ROWS))
            .min(range.end);
        let tile_len = (tile_end - cur) as usize;
        let tile_bytes = decoder.range_byte_len(cur..tile_end)?;
        has_outlined |= views_out.decode_tile(
            &mut write_off,
            tile_bytes,
            &mut tile_offsets[..=tile_len],
            (cp, false),
            |tile_out, offs| {
                Ok(decoder.decode_range_into(cur..tile_end, tile_out, offs, tile_bytes)? as usize)
            },
        )?;
        cur = tile_end;
    }
    views_out.check_exact(write_off)?;
    Ok(has_outlined)
}
