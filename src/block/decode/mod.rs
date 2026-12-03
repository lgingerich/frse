//! Block-level sequential batch decoding, Arrow columnar targets, range/take late materialization,
//! and strict `O(1)` (`<= 1` hop) random access.
//!
//! Submodules:
//! - [`whole_dict`]: 4-quarter SIMD `WholeDict` decoder (writes output bytes and row offsets in
//!   one pass).
//! - [`framed`]: 4-quarter ILP decoders for `Direct`, `Stride8Prefix`, and `PrefixDict` blocks
//!   across all residual codecs, including L1-batched two-pass `Prefix + Sym`.
//! - [`columnar`]: Vectorized range/batch decode (`decode_range`) and hoisted-SIMD late
//!   materialization (`decode_indices`).

mod columnar;
mod framed;
mod whole_dict;

use fearless_simd::{Level, dispatch};

pub(super) use framed::{PrefixDecodeScratchSlot, release_decode_thread_scratch};

use super::{
    BlockData, CodecScratch, FrseBlock, PrefixFrame, ResidualData, raw_row_span, row_len,
    skel_row_span,
};
use crate::codecs::radix::{
    NibbleSimdRegs, Radix64SimdRegs, SkeletonSimdRegs, decode_nibble16_simd, decode_radix64_simd,
};
use crate::config::DECODE_BUFFER_PADDING;
use crate::errors::{CodecError, RowError};
use crate::util::bitmap::is_valid_bit;

#[inline(always)]
pub(super) fn split_quarters<T>(
    slice: &mut [T],
    o1: usize,
    o2: usize,
    o3: usize,
) -> (&mut [T], &mut [T], &mut [T], &mut [T]) {
    let (left, right) = slice.split_at_mut(o2);
    let (q0, q1) = left.split_at_mut(o1);
    let (q2, q3) = right.split_at_mut(o3 - o2);
    (q0, q1, q2, q3)
}

impl FrseBlock {
    // ============================================================================================
    // SEQUENTIAL DECODE (4-QUARTER ILP + PURE `fearless_simd` FAST PATHS)
    // ============================================================================================

    /// Minimum byte length required for the `out` slice passed to [`Self::decode_all_into`]
    /// (`0` for empty blocks, otherwise `self.total_raw_bytes() + DECODE_BUFFER_PADDING`).
    ///
    /// Callers enforcing a memory budget can inspect this size before allocating or reuse a
    /// fixed-capacity arena across pages.
    #[inline]
    #[must_use]
    pub const fn decoded_buffer_len(&self) -> usize {
        if self.num_rows == 0 {
            0
        } else {
            self.total_raw_bytes.saturating_add(DECODE_BUFFER_PADDING)
        }
    }

    /// Decode the entire block sequentially into caller-sized buffers without growing or
    /// allocating output memory.
    ///
    /// Requires `out.len() >= self.decoded_buffer_len()` and
    /// `row_offsets.len() >= self.num_rows() + 1`. Returns `Ok(self.total_raw_bytes())`; the
    /// exact decoded bytes live in `&out[..n]` (bytes past `n` are SIMD tail scratch space).
    ///
    /// For nullable blocks, `NULL` rows emit zero bytes (`row_offsets[r + 1] == row_offsets[r]`).
    /// Inspect [`Self::validity_bitmap`] or [`Self::is_valid`] to distinguish `NULL` from `""`.
    ///
    /// # Errors
    /// Returns [`CodecError::BufferTooSmall`] if `out` or `row_offsets` is smaller than required,
    /// or [`CodecError::LimitExceeded`] on length arithmetic overflow.
    pub fn decode_all_into(
        &self,
        out: &mut [u8],
        row_offsets: &mut [u32],
    ) -> Result<usize, CodecError> {
        self.decode_all_into_impl(out, row_offsets, None)
    }

    /// Decode the entire block sequentially into caller-sized buffers using a caller-owned
    /// reusable [`CodecScratch`] (touching zero thread-local storage).
    ///
    /// # Errors
    /// Returns [`CodecError::BufferTooSmall`] if `out` or `row_offsets` is smaller than required,
    /// or [`CodecError::LimitExceeded`] on length arithmetic overflow.
    pub fn decode_all_into_with_scratch(
        &self,
        out: &mut [u8],
        row_offsets: &mut [u32],
        scratch: &mut CodecScratch,
    ) -> Result<usize, CodecError> {
        self.decode_all_into_impl(out, row_offsets, Some(&mut scratch.prefix_decode))
    }

    /// Decode the entire block sequentially into reusable `out` and `row_offsets`.
    ///
    /// For nullable blocks, `NULL` rows emit zero bytes (`row_offsets[r + 1] == row_offsets[r]`).
    /// Inspect [`Self::validity_bitmap`] or [`Self::is_valid`] to distinguish `NULL` from `""`.
    pub fn decode_all(&self, out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        self.decode_all_impl(out, row_offsets, None);
    }

    /// Decode the entire block sequentially using a caller-owned reusable [`CodecScratch`]
    /// (touching zero thread-local storage).
    pub fn decode_all_with_scratch(
        &self,
        out: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
        scratch: &mut CodecScratch,
    ) {
        self.decode_all_impl(out, row_offsets, Some(&mut scratch.prefix_decode));
    }

    fn decode_all_into_impl(
        &self,
        out: &mut [u8],
        row_offsets: &mut [u32],
        prefix_scratch: Option<&mut PrefixDecodeScratchSlot>,
    ) -> Result<usize, CodecError> {
        let need_offsets = self
            .num_rows
            .checked_add(1)
            .ok_or(CodecError::LimitExceeded {
                detail: "decoded row_offsets length overflow",
            })?;
        if row_offsets.len() < need_offsets {
            return Err(CodecError::BufferTooSmall {
                required: need_offsets,
                provided: row_offsets.len(),
            });
        }
        if self.num_rows == 0 {
            row_offsets[0] = 0;
            return Ok(0);
        }
        let need_bytes = self
            .total_raw_bytes
            .checked_add(DECODE_BUFFER_PADDING)
            .ok_or(CodecError::LimitExceeded {
                detail: "decoded output buffer length overflow",
            })?;
        if out.len() < need_bytes {
            return Err(CodecError::BufferTooSmall {
                required: need_bytes,
                provided: out.len(),
            });
        }

        let out_slice = &mut out[..need_bytes];
        let off_slice = &mut row_offsets[..need_offsets];
        match &self.data {
            BlockData::WholeDict {
                anchors,
                ids,
                group_out_offsets,
            } => {
                off_slice[self.num_rows] = self.total_raw_bytes as u32;
                dispatch!(Level::new(), simd => {
                    whole_dict::decode_whole_dict_simd(
                        simd,
                        anchors,
                        ids,
                        group_out_offsets,
                        self.num_rows,
                        out_slice,
                        &mut off_slice[..self.num_rows],
                    );
                });
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                off_slice.copy_from_slice(row_out_offsets);
                framed::decode_framed(
                    prefix.as_ref(),
                    row_out_offsets,
                    residuals,
                    self.num_rows,
                    self.total_raw_bytes,
                    out_slice,
                    prefix_scratch,
                );
            }
        }
        Ok(self.total_raw_bytes)
    }

    fn decode_all_impl(
        &self,
        out: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
        prefix_scratch: Option<&mut PrefixDecodeScratchSlot>,
    ) {
        if self.num_rows == 0 {
            out.clear();
            row_offsets.clear();
            row_offsets.push(0);
            return;
        }
        let Some(needed) = self.total_raw_bytes.checked_add(DECODE_BUFFER_PADDING) else {
            panic!("decoded output buffer length overflow");
        };
        let Some(off_len) = self.num_rows.checked_add(1) else {
            panic!("decoded row_offsets length overflow");
        };
        if out.len() < needed {
            out.resize(needed, 0);
        }
        row_offsets.resize(off_len, 0);
        if let Err(err) = self.decode_all_into_impl(out, row_offsets, prefix_scratch) {
            panic!("internal decode_all buffer sizing invariant violated: {err}");
        }
        out.truncate(self.total_raw_bytes);
    }

    // ============================================================================================
    // STRICT O(1) RANDOM ACCESS (`<= 1 HOP`)
    // ============================================================================================

    /// Strict `O(|row_i|)` zero-allocation random-access decode directly into pre-allocated `dst`.
    ///
    /// Returns `None` if `row_id` is `NULL`, or `Some(len)` with the exact decoded byte length
    /// (bytes of `dst` past `len` are scratch space for fixed-width SIMD stores).
    ///
    /// # Errors
    ///
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.num_rows()`, and
    /// [`RowError::BufferTooSmall`] if `row_id` is valid and
    /// `dst.len() < self.byte_len(row_id) + DECODE_BUFFER_PADDING`.
    #[inline(always)]
    pub fn decode_row_into_slice(
        &self,
        row_id: usize,
        dst: &mut [u8],
    ) -> Result<Option<usize>, RowError> {
        if !self.is_valid(row_id)? {
            return Ok(None);
        }
        self.decode_valid_row_impl::<true>(row_id, dst).map(Some)
    }

    /// Inner helper for `decode_row_into_slice`: the caller guarantees `row_id` is in bounds and
    /// non-null and that `dst` holds the row plus `DECODE_BUFFER_PADDING` bytes.
    #[inline(always)]
    pub(super) fn decode_valid_row_into_slice(&self, row_id: usize, dst: &mut [u8]) -> usize {
        match self.decode_valid_row_impl::<false>(row_id, dst) {
            Ok(len) => len,
            Err(_) => unreachable!("the unchecked decode never reports a short buffer"),
        }
    }

    /// Decode in-bounds, non-null `row_id` into `dst`.
    ///
    /// With `CHECK_BUFFER`, a `dst` shorter than the row plus `DECODE_BUFFER_PADDING` is rejected
    /// before anything is written. Without it the caller guarantees the size and no length is
    /// loaded just for the check. Each arm checks where it already knows the row length, so the
    /// check never repeats a dictionary or offset lookup.
    #[inline(always)]
    fn decode_valid_row_impl<const CHECK_BUFFER: bool>(
        &self,
        row_id: usize,
        dst: &mut [u8],
    ) -> Result<usize, RowError> {
        let dst_len = dst.len();
        let check_fits = |len: usize| {
            let required = len.saturating_add(DECODE_BUFFER_PADDING);
            if dst_len >= required {
                Ok(())
            } else {
                Err(RowError::buffer_too_small(required))
            }
        };
        match &self.data {
            BlockData::WholeDict { anchors, ids, .. } => {
                let id = ids.get(row_id) as usize;
                let s = anchors.offsets[id] as usize;
                let len = anchors.offsets[id + 1] as usize - s;
                if CHECK_BUFFER {
                    check_fits(len)?;
                }
                copy_padded_slice(&anchors.data[s..], len, dst);
                Ok(len)
            }
            BlockData::Framed {
                prefix: None,
                row_out_offsets,
                residuals:
                    ResidualData::Sym {
                        dict,
                        offsets,
                        payload,
                    },
            } => {
                if CHECK_BUFFER {
                    check_fits(row_len(row_out_offsets, row_id))?;
                }
                // Ultra-fast 1-hop Direct+Sym path: zero `row_out_offsets` load when unchecked.
                let ts = offsets[row_id] as usize;
                let te = offsets[row_id + 1] as usize;
                Ok(dict.decode_ra_tokens(payload, ts, te, dst))
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                let total_len = row_len(row_out_offsets, row_id);
                if CHECK_BUFFER {
                    check_fits(total_len)?;
                }
                if total_len == 0 {
                    return Ok(0);
                }
                let plen = prefix
                    .as_ref()
                    .map_or(0, |p| copy_prefix_fast(p, row_id, dst));
                let rlen = total_len - plen;
                if rlen > 0 {
                    decode_residual_row::<false>(
                        residuals,
                        row_out_offsets,
                        row_id,
                        rlen,
                        &mut dst[plen..],
                    );
                }
                Ok(total_len)
            }
        }
    }

    /// Strict `O(|row_i|)` zero-allocation random-access decode into an **exact-sized** caller
    /// buffer (`dst.len() >= self.byte_len(row_id)` — **no `+64B` tail padding required**).
    ///
    /// Returns:
    /// - `Ok(None)` if `row_id` is `NULL` (`dst` is untouched).
    /// - `Ok(Some(len))` with the exact decoded byte length written into `dst[..len]`.
    /// - `Err(CodecError::IndexOutOfBounds)` if `row_id >= self.num_rows()`.
    /// - `Err(CodecError::BufferTooSmall)` if `dst.len() < self.byte_len(row_id)`.
    #[inline]
    pub fn decode_row_exact(
        &self,
        row_id: usize,
        dst: &mut [u8],
    ) -> Result<Option<usize>, CodecError> {
        if row_id >= self.num_rows {
            return Err(CodecError::IndexOutOfBounds {
                index: u32::try_from(row_id).unwrap_or(u32::MAX),
                num_rows: self.num_rows,
            });
        }
        if !is_valid_bit(self.validity.as_deref(), row_id) {
            return Ok(None);
        }
        let total_len = self.row_byte_len(row_id);
        if dst.len() < total_len {
            return Err(CodecError::BufferTooSmall {
                required: total_len,
                provided: dst.len(),
            });
        }
        if total_len == 0 {
            return Ok(Some(0));
        }

        match &self.data {
            BlockData::WholeDict { anchors, ids, .. } => {
                let s = anchors.slice(ids.get(row_id) as usize);
                dst[..total_len].copy_from_slice(s);
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                let plen = prefix.as_ref().map_or(0, |p| {
                    let s = p.prefix_slice(row_id);
                    dst[..s.len()].copy_from_slice(s);
                    s.len()
                });
                let rlen = total_len - plen;
                if rlen > 0 {
                    decode_residual_row::<true>(
                        residuals,
                        row_out_offsets,
                        row_id,
                        rlen,
                        &mut dst[plen..total_len],
                    );
                }
            }
        }
        Ok(Some(total_len))
    }

    /// Strict `O(|row_i|)` random-access decode of a single row into a reusable `Vec<u8>`.
    ///
    /// Returns `true` if `row_id` is non-null (writing its bytes into `out`), or `false` if
    /// `row_id` is `NULL` (clearing `out`).
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.num_rows()`.
    #[inline]
    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) -> Result<bool, RowError> {
        if !self.is_valid(row_id)? {
            out.clear();
            return Ok(false);
        }
        self.decode_valid_row(row_id, out);
        Ok(true)
    }

    /// Decode `row_id` into `out`; the caller guarantees it is in bounds and non-null.
    #[inline]
    pub(super) fn decode_valid_row(&self, row_id: usize, out: &mut Vec<u8>) {
        if let BlockData::WholeDict { anchors, ids, .. } = &self.data {
            out.clear();
            out.extend_from_slice(anchors.slice(ids.get(row_id) as usize));
            return;
        }
        let total_len = self.row_byte_len(row_id);
        if total_len == 0 {
            out.clear();
            return;
        }
        let Some(needed) = total_len.checked_add(DECODE_BUFFER_PADDING) else {
            panic!("decoded row buffer length overflow");
        };
        if out.len() < needed {
            out.resize(needed, 0);
        }
        let len = self.decode_valid_row_into_slice(row_id, out);
        out.truncate(len);
    }
}

/// Decode a single non-empty residual row into `rdst`.
///
/// When `EXACT` is `true`, `rdst.len() == rlen` (no tail scratch padding required); when `false`,
/// `rdst` has at least `+64B` tail padding for fixed-width SIMD stores.
#[inline(always)]
fn decode_residual_row<const EXACT: bool>(
    residuals: &ResidualData,
    row_out_offsets: &[u32],
    row_id: usize,
    rlen: usize,
    rdst: &mut [u8],
) {
    match residuals {
        ResidualData::Empty => {}
        ResidualData::Sym {
            dict,
            offsets,
            payload,
        } => {
            let ts = offsets[row_id] as usize;
            let te = offsets[row_id + 1] as usize;
            if EXACT {
                let written = dict.decode_ra_tokens_exact(payload, ts, te, rdst);
                debug_assert_eq!(written, rlen);
            } else {
                dict.decode_ra_tokens(payload, ts, te, rdst);
            }
        }
        ResidualData::Raw { offsets, payload } => {
            let (ps, pe) = raw_row_span(offsets.as_deref(), row_out_offsets, row_id);
            rdst[..rlen].copy_from_slice(&payload[ps..pe]);
        }
        ResidualData::Nibble16 {
            alpha,
            offsets,
            payload,
            exceptions,
        } => {
            let (ps, pe) = (offsets[row_id] as usize, offsets[row_id + 1] as usize);
            if ps == pe
                && let Some(raw) = exceptions.as_deref().and_then(|e| e.get(row_id))
            {
                rdst[..raw.len()].copy_from_slice(raw);
            } else {
                dispatch!(Level::new(), simd => {
                    let regs = NibbleSimdRegs::load(simd, alpha);
                    decode_nibble16_simd(simd, &payload[ps..], rlen, regs, alpha, rdst);
                });
            }
        }
        ResidualData::SkeletonNibble16 {
            alpha,
            skeleton,
            offsets,
            payload,
            exceptions,
        } => {
            let skel_plen = usize::from(skeleton.var_len).div_ceil(2);
            let (ps, pe) = skel_row_span(offsets.as_deref(), skel_plen, row_id);
            if ps == pe
                && let Some(raw) = exceptions.as_deref().and_then(|e| e.get(row_id))
            {
                rdst[..raw.len()].copy_from_slice(raw);
            } else if skel_plen == 0 {
                let tlen = usize::from(skeleton.total_len);
                rdst[..tlen].copy_from_slice(&skeleton.template_bytes[..tlen]);
            } else {
                dispatch!(Level::new(), simd => {
                    let regs = NibbleSimdRegs::load(simd, alpha);
                    let skel_regs = SkeletonSimdRegs::load(simd, skeleton);
                    skeleton.decode_row_simd(simd, &payload[ps..], regs, skel_regs, alpha, rdst);
                });
            }
        }
        ResidualData::Radix64 {
            alpha,
            offsets,
            payload,
            exceptions,
        } => {
            let (ps, pe) = (offsets[row_id] as usize, offsets[row_id + 1] as usize);
            if ps == pe
                && let Some(raw) = exceptions.as_deref().and_then(|e| e.get(row_id))
            {
                rdst[..raw.len()].copy_from_slice(raw);
            } else {
                dispatch!(Level::new(), simd => {
                    let regs = Radix64SimdRegs::load(simd, alpha);
                    decode_radix64_simd(simd, &payload[ps..], pe - ps, rlen, regs, alpha, rdst);
                });
            }
        }
    }
}

#[inline(always)]
fn copy_prefix_fast(prefix: &PrefixFrame, r: usize, dst: &mut [u8]) -> usize {
    let (a_off, plen) = prefix.anchor_off_and_len(r);
    if plen == 0 {
        return 0;
    }
    copy_padded_slice(&prefix.anchors.data[a_off..], plen, dst);
    plen
}

/// Fixed-width copy helper when both `src` and `dst` have at least `+64B` tail padding.
#[inline(always)]
pub(super) fn copy_padded_slice(src: &[u8], len: usize, dst: &mut [u8]) {
    if len <= 16 {
        dst[..16].copy_from_slice(&src[..16]);
    } else if len <= 32 {
        dst[..32].copy_from_slice(&src[..32]);
    } else if len <= 64 {
        dst[..64].copy_from_slice(&src[..64]);
    } else {
        dst[..len].copy_from_slice(&src[..len]);
    }
}
