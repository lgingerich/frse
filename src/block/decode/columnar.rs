//! Vectorized batch range decode (`decode_range`) and hoisted-SIMD late materialization
//! (`decode_indices` / `take`) plus range/selection validity-bitmap extraction.

use std::ops::Range;

use fearless_simd::{Level, Simd, dispatch};

use super::super::{
    AnchorTable, BlockData, FrseBlock, PrefixFrame, PrefixIndex, ResidualData, raw_row_span,
    row_len, skel_row_span,
};
use super::copy_padded_slice;
use super::framed::{
    DictCursor32, DictCursorGeneral, PrefixCursor, Stride8Cursor32, Stride8CursorGeneral,
    decode_sym_tokens, dispatch_prefix_cursor,
};
use crate::codecs::mini_block::{GroupKind, MiniBlockIds};
use crate::codecs::radix::{
    NibbleSimdRegs, Radix64SimdRegs, SkeletonSimdRegs, decode_nibble16_simd, decode_radix64_simd,
};
use crate::errors::CodecError;
use crate::util::bitmap::{copy_validity_indices, copy_validity_range};

/// Decode a `WholeDict` row range into `out` and 0-based `row_offsets`.
fn decode_whole_dict_range(
    anchors: &AnchorTable,
    ids: &MiniBlockIds,
    group_out_offsets: &[u32],
    num_rows: usize,
    range: Range<usize>,
    out: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> usize {
    let n = range.len();
    row_offsets.clear();
    row_offsets.reserve(n + 1);

    // Pass 1: exact total bytes for `range` (uses O(1) `group_out_offsets` for full groups).
    let mut total = 0usize;
    let mut grp_ids = [0u32; 64];
    let mut pos = range.start;
    while pos < range.end {
        let g = pos >> 6;
        let lane = pos & 63;
        let grp_total = (num_rows - (g << 6)).min(64);
        let take = (grp_total - lane).min(range.end - pos);
        if lane == 0 && take == grp_total {
            total += (group_out_offsets[g + 1] - group_out_offsets[g]) as usize;
        } else {
            match ids.group_kind(g) {
                GroupKind::Constant(c) => {
                    total += anchors.len_of(c as usize) * take;
                }
                GroupKind::Packed => {
                    ids.unpack_group(g, grp_total, &mut grp_ids);
                    for &id in &grp_ids[lane..lane + take] {
                        total += anchors.len_of(id as usize);
                    }
                }
            }
        }
        pos += take;
    }

    let Some(needed) = total.checked_add(64) else {
        panic!("decoded range buffer length overflow");
    };
    if out.len() < needed {
        out.resize(needed, 0);
    }

    // Pass 2: materialize bytes + 0-based offsets.
    let mut write_pos = 0usize;
    let mut pos = range.start;
    while pos < range.end {
        let g = pos >> 6;
        let lane = pos & 63;
        let grp_total = (num_rows - (g << 6)).min(64);
        let take = (grp_total - lane).min(range.end - pos);
        match ids.group_kind(g) {
            GroupKind::Constant(c) => {
                let slice = anchors.slice(c as usize);
                let len = slice.len();
                for _ in 0..take {
                    row_offsets.push(write_pos as u32);
                    if len > 0 {
                        out[write_pos..write_pos + len].copy_from_slice(slice);
                        write_pos += len;
                    }
                }
            }
            GroupKind::Packed => {
                ids.unpack_group(g, grp_total, &mut grp_ids);
                for &id in &grp_ids[lane..lane + take] {
                    row_offsets.push(write_pos as u32);
                    let s = anchors.offsets[id as usize] as usize;
                    let len = anchors.offsets[id as usize + 1] as usize - s;
                    if len > 0 {
                        copy_padded_slice(&anchors.data[s..], len, &mut out[write_pos..]);
                        write_pos += len;
                    }
                }
            }
        }
        pos += take;
    }
    row_offsets.push(write_pos as u32);
    out.truncate(write_pos);
    write_pos
}

/// Decode a single framed residual row using preloaded SIMD registers (no per-row dispatch!).
///
/// Caller guarantees `rdst.len() >= rlen + 64`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn decode_framed_residual_hoisted<S: Simd>(
    simd: S,
    residuals: &ResidualData,
    row_out_offsets: &[u32],
    nib_regs: Option<NibbleSimdRegs<S>>,
    skel_regs: Option<SkeletonSimdRegs<S>>,
    r64_regs: Option<Radix64SimdRegs<S>>,
    skel_plen: usize,
    r: usize,
    rlen: usize,
    rdst: &mut [u8],
) {
    match residuals {
        ResidualData::Empty => {}
        ResidualData::Raw { offsets, payload } => {
            let (ps, pe) = raw_row_span(offsets.as_deref(), row_out_offsets, r);
            rdst[..rlen].copy_from_slice(&payload[ps..pe]);
        }
        ResidualData::Sym {
            dict,
            offsets,
            payload,
        } => {
            let (ts, te) = (offsets[r] as usize, offsets[r + 1] as usize);
            if ts != te {
                decode_sym_tokens(simd, dict, payload, ts, te, rdst, rlen);
            }
        }
        ResidualData::Nibble16 {
            alpha,
            offsets,
            payload,
            exceptions,
        } => {
            let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
            if ps < pe {
                let Some(regs) = nib_regs else { unreachable!() };
                decode_nibble16_simd(simd, &payload[ps..], rlen, regs, alpha, rdst);
            } else if let Some(raw) = exceptions.as_deref().and_then(|e| e.get(r)) {
                rdst[..raw.len()].copy_from_slice(raw);
            }
        }
        ResidualData::SkeletonNibble16 {
            alpha,
            skeleton,
            offsets,
            payload,
            exceptions,
        } => {
            let (ps, pe) = skel_row_span(offsets.as_deref(), skel_plen, r);
            if ps < pe {
                let (Some(regs), Some(sregs)) = (nib_regs, skel_regs) else {
                    unreachable!()
                };
                skeleton.decode_row_simd(simd, &payload[ps..], regs, sregs, alpha, rdst);
            } else if let Some(raw) = exceptions.as_deref().and_then(|e| e.get(r)) {
                rdst[..raw.len()].copy_from_slice(raw);
            } else if skel_plen == 0 && rlen == usize::from(skeleton.total_len) {
                let tlen = usize::from(skeleton.total_len);
                rdst[..tlen].copy_from_slice(&skeleton.template_bytes[..tlen]);
            }
        }
        ResidualData::Radix64 {
            alpha,
            offsets,
            payload,
            exceptions,
        } => {
            let (ps, pe) = (offsets[r] as usize, offsets[r + 1] as usize);
            if ps < pe {
                let Some(regs) = r64_regs else { unreachable!() };
                decode_radix64_simd(simd, &payload[ps..], pe - ps, rlen, regs, alpha, rdst);
            } else if let Some(raw) = exceptions.as_deref().and_then(|e| e.get(r)) {
                rdst[..raw.len()].copy_from_slice(raw);
            }
        }
    }
}

type PreloadedResidualRegs<S> = (
    Option<NibbleSimdRegs<S>>,
    Option<SkeletonSimdRegs<S>>,
    Option<Radix64SimdRegs<S>>,
    usize,
);

/// Preload residual SIMD registers once for a range or index-take pass.
#[inline(always)]
fn preload_residual_regs<S: Simd>(simd: S, residuals: &ResidualData) -> PreloadedResidualRegs<S> {
    let nib = match residuals {
        ResidualData::Nibble16 { alpha, .. } | ResidualData::SkeletonNibble16 { alpha, .. } => {
            Some(NibbleSimdRegs::load(simd, alpha))
        }
        _ => None,
    };
    let skel = match residuals {
        ResidualData::SkeletonNibble16 { skeleton, .. } => {
            Some(SkeletonSimdRegs::load(simd, skeleton))
        }
        _ => None,
    };
    let r64 = match residuals {
        ResidualData::Radix64 { alpha, .. } => Some(Radix64SimdRegs::load(simd, alpha)),
        _ => None,
    };
    let skel_plen = match residuals {
        ResidualData::SkeletonNibble16 { skeleton, .. } => {
            usize::from(skeleton.var_len).div_ceil(2)
        }
        _ => 0,
    };
    (nib, skel, r64, skel_plen)
}

/// Decode a contiguous row range of a `Framed` block into `out` (exact length `total`, pre-padded
/// `+64B`).
fn decode_framed_range_bytes(
    prefix: Option<&PrefixFrame>,
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    range: Range<usize>,
    out: &mut [u8],
) {
    let base = row_out_offsets[range.start] as usize;
    let total = row_out_offsets[range.end] as usize - base;
    if total == 0 {
        return;
    }

    // Fast contiguous range paths for Direct+Raw and Direct+Sym.
    if prefix.is_none() {
        match residuals {
            ResidualData::Empty => return,
            ResidualData::Raw { payload, .. } => {
                out[..total].copy_from_slice(&payload[base..base + total]);
                return;
            }
            ResidualData::Sym {
                dict,
                offsets,
                payload,
            } => {
                let ts = offsets[range.start] as usize;
                let te = offsets[range.end] as usize;
                if ts != te {
                    dispatch!(Level::new(), simd => {
                        decode_sym_tokens(simd, dict, payload, ts, te, out, total);
                    });
                }
                return;
            }
            _ => {}
        }
    }

    dispatch!(Level::new(), simd => {
        let (nib_regs, skel_regs, r64_regs, skel_plen) = preload_residual_regs(simd, residuals);
        if let Some(p) = prefix {
            dispatch_prefix_cursor!(simd, p, |cursor| {
                let mut cur = cursor;
                let mut dst_pos = 0usize;
                for r in range.clone() {
                    let tot = row_len(row_out_offsets, r);
                    if tot == 0 {
                        continue;
                    }
                    let plen = cur.write_prefix_fast(simd, r, &mut out[dst_pos..]);
                    let rlen = tot - plen;
                    if rlen > 0 {
                        decode_framed_residual_hoisted(
                            simd,
                            residuals,
                            row_out_offsets,
                            nib_regs,
                            skel_regs,
                            r64_regs,
                            skel_plen,
                            r,
                            rlen,
                            &mut out[dst_pos + plen..],
                        );
                    }
                    dst_pos += tot;
                }
            });
        } else {
            let mut dst_pos = 0usize;
            for r in range {
                let tot = row_len(row_out_offsets, r);
                if tot == 0 {
                    continue;
                }
                decode_framed_residual_hoisted(
                    simd,
                    residuals,
                    row_out_offsets,
                    nib_regs,
                    skel_regs,
                    r64_regs,
                    skel_plen,
                    r,
                    tot,
                    &mut out[dst_pos..],
                );
                dst_pos += tot;
            }
        }
    });
}

/// Hoisted-SIMD late materialization (`take`) for a `Framed` block into `out` (pre-sized to
/// `total + 64`) using precomputed output byte offsets.
fn decode_framed_indices_bytes<F: Fn(usize) -> usize>(
    prefix: Option<&PrefixFrame>,
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    indices: &[u32],
    out_pos_at: F,
    out: &mut [u8],
) {
    dispatch!(Level::new(), simd => {
        let (nib_regs, skel_regs, r64_regs, skel_plen) = preload_residual_regs(simd, residuals);
        if let Some(p) = prefix {
            dispatch_prefix_cursor!(simd, p, |cursor| {
                let mut cur = cursor;
                for (i, &row_u32) in indices.iter().enumerate() {
                    let r = row_u32 as usize;
                    let tot = row_len(row_out_offsets, r);
                    if tot == 0 {
                        continue;
                    }
                    let dst_pos = out_pos_at(i);
                    let plen = cur.write_prefix_fast(simd, r, &mut out[dst_pos..]);
                    let rlen = tot - plen;
                    if rlen > 0 {
                        decode_framed_residual_hoisted(
                            simd,
                            residuals,
                            row_out_offsets,
                            nib_regs,
                            skel_regs,
                            r64_regs,
                            skel_plen,
                            r,
                            rlen,
                            &mut out[dst_pos + plen..],
                        );
                    }
                }
            });
        } else {
            for (i, &row_u32) in indices.iter().enumerate() {
                let r = row_u32 as usize;
                let tot = row_len(row_out_offsets, r);
                if tot == 0 {
                    continue;
                }
                let dst_pos = out_pos_at(i);
                // Use `copy_prefix_simd` is unused here; decode residual directly.
                decode_framed_residual_hoisted(
                    simd,
                    residuals,
                    row_out_offsets,
                    nib_regs,
                    skel_regs,
                    r64_regs,
                    skel_plen,
                    r,
                    tot,
                    &mut out[dst_pos..],
                );
            }
        }
    });
}

impl FrseBlock {
    // ============================================================================================
    // VECTORIZED RANGE / BATCH DECODE (`decode_range*`)
    // ============================================================================================

    /// Decode a contiguous row slice `range` (e.g. a 1024- or 2048-row engine batch) into `out`
    /// and 0-based `row_offsets` without decompressing the rest of the block.
    ///
    /// # Errors
    /// Returns [`CodecError::IndexOutOfBounds`] if `range.start > range.end` or
    /// `range.end > self.num_rows()`.
    pub fn decode_range(
        &self,
        range: Range<usize>,
        out: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), CodecError> {
        if range.start > range.end || range.end > self.num_rows {
            return Err(CodecError::IndexOutOfBounds {
                index: u32::try_from(range.end.max(range.start)).unwrap_or(u32::MAX),
                num_rows: self.num_rows,
            });
        }
        if range.is_empty() {
            out.clear();
            row_offsets.clear();
            row_offsets.push(0);
            return Ok(());
        }
        if range.start == 0 && range.end == self.num_rows {
            self.decode_all(out, row_offsets);
            return Ok(());
        }

        match &self.data {
            BlockData::WholeDict {
                anchors,
                ids,
                group_out_offsets,
            } => {
                decode_whole_dict_range(
                    anchors,
                    ids,
                    group_out_offsets,
                    self.num_rows,
                    range,
                    out,
                    row_offsets,
                );
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                let base = row_out_offsets[range.start];
                let total = (row_out_offsets[range.end] - base) as usize;
                row_offsets.clear();
                row_offsets.reserve(range.len() + 1);
                for &o in &row_out_offsets[range.start..=range.end] {
                    row_offsets.push(o - base);
                }
                let Some(needed) = total.checked_add(64) else {
                    return Err(CodecError::OffsetOverflow {
                        detail: "decoded byte length exceeds u32::MAX",
                    });
                };
                if out.len() < needed {
                    out.resize(needed, 0);
                }
                decode_framed_range_bytes(prefix.as_ref(), row_out_offsets, residuals, range, out);
                out.truncate(total);
            }
        }
        Ok(())
    }

    /// Extract the LSB-first validity bitmap for `range` into `out`.
    ///
    /// Returns `Ok(true)` if the slice contains at least one `NULL` (writing `ceil(range.len()/8)`
    /// bytes to `out`), or `Ok(false)` if all rows in `range` are non-null (clearing `out`).
    ///
    /// # Errors
    /// Returns [`CodecError::IndexOutOfBounds`] if `range` is out of bounds.
    pub fn copy_validity_range(
        &self,
        range: Range<usize>,
        out: &mut Vec<u8>,
    ) -> Result<bool, CodecError> {
        if range.start > range.end || range.end > self.num_rows {
            return Err(CodecError::IndexOutOfBounds {
                index: u32::try_from(range.end.max(range.start)).unwrap_or(u32::MAX),
                num_rows: self.num_rows,
            });
        }
        Ok(copy_validity_range(self.validity.as_deref(), range, out))
    }

    // ============================================================================================
    // VECTORIZED LATE MATERIALIZATION (`decode_indices*` / `take`)
    // ============================================================================================

    /// Vectorized late materialization (`take`): decode an arbitrary selection vector `indices`
    /// (sorted, unsorted, or containing duplicates) into `out` and 0-based `row_offsets`,
    /// hoisting SIMD dispatch, LUT registers, and prefix cursors **once** across the entire batch.
    ///
    /// # Errors
    /// Returns [`CodecError::IndexOutOfBounds`] if any index `>= self.num_rows()`, or
    /// [`CodecError::OffsetOverflow`] if the materialized output exceeds `u32::MAX` bytes.
    pub fn decode_indices(
        &self,
        indices: &[u32],
        out: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), CodecError> {
        row_offsets.clear();
        row_offsets.reserve(indices.len() + 1);
        row_offsets.push(0);
        if indices.is_empty() {
            out.clear();
            return Ok(());
        }

        let mut total_u64 = 0u64;
        for &idx in indices {
            let r = idx as usize;
            if r >= self.num_rows {
                return Err(CodecError::IndexOutOfBounds {
                    index: u32::try_from(r).unwrap_or(u32::MAX),
                    num_rows: self.num_rows,
                });
            }
            let len = self.row_byte_len(r) as u64;
            total_u64 = total_u64
                .checked_add(len)
                .ok_or(CodecError::OffsetOverflow {
                    detail: "decoded byte length exceeds u32::MAX",
                })?;
            if total_u64 > u32::MAX as u64 {
                return Err(CodecError::OffsetOverflow {
                    detail: "decoded byte length exceeds u32::MAX",
                });
            }
            row_offsets.push(total_u64 as u32);
        }

        let total = total_u64 as usize;
        if total == 0 {
            out.clear();
            return Ok(());
        }
        let Some(needed) = total.checked_add(64) else {
            return Err(CodecError::OffsetOverflow {
                detail: "decoded byte length exceeds u32::MAX",
            });
        };
        if out.len() < needed {
            out.resize(needed, 0);
        }

        match &self.data {
            BlockData::WholeDict { anchors, ids, .. } => {
                for (i, &idx) in indices.iter().enumerate() {
                    let id = ids.get(idx as usize) as usize;
                    let s = anchors.offsets[id] as usize;
                    let len = anchors.offsets[id + 1] as usize - s;
                    if len > 0 {
                        let dst_pos = row_offsets[i] as usize;
                        copy_padded_slice(&anchors.data[s..], len, &mut out[dst_pos..]);
                    }
                }
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                decode_framed_indices_bytes(
                    prefix.as_ref(),
                    row_out_offsets,
                    residuals,
                    indices,
                    |i| row_offsets[i] as usize,
                    out,
                );
            }
        }
        out.truncate(total);
        Ok(())
    }

    /// Extract the LSB-first validity bitmap for a selection vector `indices` into `out`.
    ///
    /// Returns `Ok(true)` if any selected row is `NULL`, or `Ok(false)` if all selected rows are
    /// valid (clearing `out`).
    ///
    /// # Errors
    /// Returns [`CodecError::IndexOutOfBounds`] if any index `>= self.num_rows()`.
    pub fn copy_validity_indices(
        &self,
        indices: &[u32],
        out: &mut Vec<u8>,
    ) -> Result<bool, CodecError> {
        for &idx in indices {
            let r = idx as usize;
            if r >= self.num_rows {
                return Err(CodecError::IndexOutOfBounds {
                    index: u32::try_from(r).unwrap_or(u32::MAX),
                    num_rows: self.num_rows,
                });
            }
        }
        Ok(copy_validity_indices(
            self.validity.as_deref(),
            indices,
            out,
        ))
    }
}
