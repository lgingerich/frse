//! Block-level sequential batch decoding, Arrow columnar targets, range/take late materialization,
//! and strict `O(1)` (`<= 1` hop) random access.
//!
//! Submodules:
//! - [`whole_dictionary`]: 4-quarter SIMD `WholeDictionary` decoder (writes output bytes and row offsets in
//!   one pass).
//! - [`framed`]: 4-quarter ILP decoders for `Direct`, `Stride8Prefix`, and `PrefixDictionary` blocks
//!   across all residual codecs, including L1-batched two-pass `Prefix + Sym`.
//! - [`columnar`]: Vectorized range/batch decode (`decode_range`) and hoisted-SIMD late
//!   materialization (`decode_indices`).

mod columnar;
mod framed;
mod whole_dictionary;

use fearless_simd::{Level, dispatch};

pub(super) use framed::{PrefixDecodeScratchSlot, release_decode_thread_scratch};

use super::{
    BlockData, CodecScratch, FrseBlock, PrefixFrame, ResidualData, raw_row_span, row_len,
    skeleton_row_span,
};
use crate::codecs::radix::{
    NibbleSimdRegisters, Radix64SimdRegisters, SkeletonSimdRegisters, decode_nibble16_simd,
    decode_radix64_simd,
};
use crate::config::DECODE_BUFFER_PADDING;
use crate::errors::{CodecError, RowError};

#[inline(always)]
pub(super) fn split_quarters<T>(
    slice: &mut [T],
    split1: usize,
    split2: usize,
    split3: usize,
) -> (&mut [T], &mut [T], &mut [T], &mut [T]) {
    let (left, right) = slice.split_at_mut(split2);
    let (quarter0, quarter1) = left.split_at_mut(split1);
    let (quarter2, quarter3) = right.split_at_mut(split3 - split2);
    (quarter0, quarter1, quarter2, quarter3)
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
    /// Requires `output.len() >= self.decoded_buffer_len()` and
    /// `row_offsets.len() >= self.row_count() + 1`. Returns `Ok(self.total_raw_bytes())`; the
    /// exact decoded bytes live in `&output[..n]` (bytes past `n` are SIMD tail scratch space).
    ///
    /// For nullable blocks, `NULL` rows emit zero bytes (`row_offsets[r + 1] == row_offsets[r]`).
    /// Inspect [`Self::validity_bitmap`] or [`Self::is_valid`] to distinguish `NULL` from `""`.
    ///
    /// # Errors
    /// Returns [`CodecError::Row`] wrapping [`RowError::BufferTooSmall`] if `output` or `row_offsets`
    /// is smaller than required,
    /// or [`CodecError::LimitExceeded`] on length arithmetic overflow.
    pub fn decode_all_into(
        &self,
        output: &mut [u8],
        row_offsets: &mut [u32],
    ) -> Result<usize, CodecError> {
        self.decode_all_into_impl(output, row_offsets, None)
    }

    /// Decode the entire block sequentially into caller-sized buffers using a caller-owned
    /// reusable [`CodecScratch`] (touching zero thread-local storage).
    ///
    /// # Errors
    /// Returns [`CodecError::Row`] wrapping [`RowError::BufferTooSmall`] if `output` or `row_offsets`
    /// is smaller than required,
    /// or [`CodecError::LimitExceeded`] on length arithmetic overflow.
    pub fn decode_all_into_with_scratch(
        &self,
        output: &mut [u8],
        row_offsets: &mut [u32],
        scratch: &mut CodecScratch,
    ) -> Result<usize, CodecError> {
        self.decode_all_into_impl(output, row_offsets, Some(&mut scratch.prefix_decode))
    }

    /// Decode the entire block sequentially into reusable `output` and `row_offsets`.
    ///
    /// For nullable blocks, `NULL` rows emit zero bytes (`row_offsets[r + 1] == row_offsets[r]`).
    /// Inspect [`Self::validity_bitmap`] or [`Self::is_valid`] to distinguish `NULL` from `""`.
    pub fn decode_all(&self, output: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        self.decode_all_impl(output, row_offsets, None);
    }

    /// Decode the entire block sequentially using a caller-owned reusable [`CodecScratch`]
    /// (touching zero thread-local storage).
    pub fn decode_all_with_scratch(
        &self,
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
        scratch: &mut CodecScratch,
    ) {
        self.decode_all_impl(output, row_offsets, Some(&mut scratch.prefix_decode));
    }

    fn decode_all_into_impl(
        &self,
        output: &mut [u8],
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
            return Err(RowError::buffer_too_small(need_offsets).into());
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
        if output.len() < need_bytes {
            return Err(RowError::buffer_too_small(need_bytes).into());
        }

        let out_slice = &mut output[..need_bytes];
        let offsets_slice = &mut row_offsets[..need_offsets];
        match &self.data {
            BlockData::WholeDictionary {
                anchors,
                ids,
                group_out_offsets,
            } => {
                offsets_slice[self.num_rows] = self.total_raw_bytes as u32;
                dispatch!(Level::new(), simd => {
                    whole_dictionary::decode_whole_dictionary_simd(
                        simd,
                        anchors,
                        ids,
                        group_out_offsets,
                        self.num_rows,
                        out_slice,
                        &mut offsets_slice[..self.num_rows],
                    );
                });
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                offsets_slice.copy_from_slice(row_out_offsets);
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
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
        prefix_scratch: Option<&mut PrefixDecodeScratchSlot>,
    ) {
        if self.num_rows == 0 {
            output.clear();
            row_offsets.clear();
            row_offsets.push(0);
            return;
        }
        let Some(needed_bytes) = self.total_raw_bytes.checked_add(DECODE_BUFFER_PADDING) else {
            panic!("decoded output buffer length overflow");
        };
        let Some(needed_offsets) = self.num_rows.checked_add(1) else {
            panic!("decoded row_offsets length overflow");
        };
        if output.len() < needed_bytes {
            output.resize(needed_bytes, 0);
        }
        row_offsets.resize(needed_offsets, 0);
        if let Err(err) = self.decode_all_into_impl(output, row_offsets, prefix_scratch) {
            panic!("internal decode_all buffer sizing invariant violated: {err}");
        }
        output.truncate(self.total_raw_bytes);
    }

    // ============================================================================================
    // STRICT O(1) RANDOM ACCESS (`<= 1 HOP`)
    // ============================================================================================

    /// Strict `O(|row_i|)` zero-allocation random-access decode directly into pre-allocated `dst`.
    ///
    /// Returns `None` if `row_id` is `NULL`, or `Some(len)` with the exact decoded byte length
    /// (bytes of `output` past `len` are scratch space for fixed-width SIMD stores).
    ///
    /// # Errors
    ///
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.row_count()`, and
    /// [`RowError::BufferTooSmall`] if `row_id` is valid and
    /// `output.len() < self.byte_len(row_id) + DECODE_BUFFER_PADDING`.
    #[inline(always)]
    pub fn decode_row_into_slice(
        &self,
        row_id: usize,
        output: &mut [u8],
    ) -> Result<Option<usize>, RowError> {
        if !self.is_valid(row_id)? {
            return Ok(None);
        }
        self.decode_valid_row_impl::<true>(row_id, output).map(Some)
    }

    /// Inner helper for `decode_row_into_slice`: the caller guarantees `row_id` is in bounds and
    /// non-null and that `output` holds the row plus `DECODE_BUFFER_PADDING` bytes.
    #[inline(always)]
    pub(super) fn decode_valid_row_into_slice(&self, row_id: usize, output: &mut [u8]) -> usize {
        match self.decode_valid_row_impl::<false>(row_id, output) {
            Ok(len) => len,
            Err(_) => unreachable!("the unchecked decode never reports a short buffer"),
        }
    }

    /// Decode in-bounds, non-null `row_id` into `output`.
    ///
    /// With `CHECK_BUFFER`, a `output` shorter than the row plus `DECODE_BUFFER_PADDING` is rejected
    /// before anything is written. Without it the caller guarantees the size and no length is
    /// loaded just for the check. Each arm checks where it already knows the row length, so the
    /// check never repeats a dictionary or offset lookup.
    #[inline(always)]
    fn decode_valid_row_impl<const CHECK_BUFFER: bool>(
        &self,
        row_id: usize,
        output: &mut [u8],
    ) -> Result<usize, RowError> {
        let dst_len = output.len();
        let check_fits = |len: usize| {
            let required = len.saturating_add(DECODE_BUFFER_PADDING);
            if dst_len >= required {
                Ok(())
            } else {
                Err(RowError::buffer_too_small(required))
            }
        };
        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                let anchor_id = ids.get(row_id) as usize;
                let anchor_start = anchors.offsets[anchor_id] as usize;
                let len = anchors.offsets[anchor_id + 1] as usize - anchor_start;
                if CHECK_BUFFER {
                    check_fits(len)?;
                }
                copy_padded_slice(&anchors.data[anchor_start..], len, output);
                Ok(len)
            }
            BlockData::Framed {
                prefix: None,
                row_out_offsets,
                residuals:
                    ResidualData::Symbol {
                        dict,
                        offsets,
                        payload,
                    },
            } => {
                if CHECK_BUFFER {
                    check_fits(row_len(row_out_offsets, row_id))?;
                }
                // Ultra-fast 1-hop Direct+Sym path: zero `row_out_offsets` load when unchecked.
                let token_start = offsets[row_id] as usize;
                let token_end = offsets[row_id + 1] as usize;
                Ok(dict.decode_random_access_tokens(payload, token_start, token_end, output))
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
                let prefix_len = prefix
                    .as_ref()
                    .map_or(0, |frame| copy_prefix_fast(frame, row_id, output));
                let residual_len = total_len - prefix_len;
                if residual_len > 0 {
                    decode_residual_row::<false>(
                        residuals,
                        row_out_offsets,
                        row_id,
                        residual_len,
                        &mut output[prefix_len..],
                    );
                }
                Ok(total_len)
            }
        }
    }

    /// Strict `O(|row_i|)` zero-allocation random-access decode into an **exact-sized** caller
    /// buffer (`output.len() >= self.byte_len(row_id)` — **no `+64B` tail padding required**).
    ///
    /// Returns `Ok(None)` if `row_id` is `NULL` (`output` is untouched), or `Ok(Some(len))` with the
    /// exact decoded byte length written into `output[..len]`.
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.row_count()`, and
    /// [`RowError::BufferTooSmall`] if `output.len() < self.byte_len(row_id)`.
    #[inline]
    pub fn decode_row_exact(
        &self,
        row_id: usize,
        output: &mut [u8],
    ) -> Result<Option<usize>, RowError> {
        if !self.is_valid(row_id)? {
            return Ok(None);
        }
        let total_len = self.row_byte_len(row_id);
        if output.len() < total_len {
            return Err(RowError::buffer_too_small(total_len));
        }
        if total_len == 0 {
            return Ok(Some(0));
        }

        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                let anchor_bytes = anchors.slice(ids.get(row_id) as usize);
                output[..total_len].copy_from_slice(anchor_bytes);
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                let prefix_len = prefix.as_ref().map_or(0, |frame| {
                    let prefix_bytes = frame.prefix_slice(row_id);
                    output[..prefix_bytes.len()].copy_from_slice(prefix_bytes);
                    prefix_bytes.len()
                });
                let residual_len = total_len - prefix_len;
                if residual_len > 0 {
                    decode_residual_row::<true>(
                        residuals,
                        row_out_offsets,
                        row_id,
                        residual_len,
                        &mut output[prefix_len..total_len],
                    );
                }
            }
        }
        Ok(Some(total_len))
    }

    /// Strict `O(|row_i|)` random-access decode of a single row into a reusable `Vec<u8>`.
    ///
    /// Returns `true` if `row_id` is non-null (writing its bytes into `output`), or `false` if
    /// `row_id` is `NULL` (clearing `output`).
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub fn decode_row(&self, row_id: usize, output: &mut Vec<u8>) -> Result<bool, RowError> {
        if !self.is_valid(row_id)? {
            output.clear();
            return Ok(false);
        }
        self.decode_valid_row(row_id, output);
        Ok(true)
    }

    /// Decode `row_id` into `output`; the caller guarantees it is in bounds and non-null.
    #[inline]
    pub(super) fn decode_valid_row(&self, row_id: usize, output: &mut Vec<u8>) {
        if let BlockData::WholeDictionary { anchors, ids, .. } = &self.data {
            output.clear();
            output.extend_from_slice(anchors.slice(ids.get(row_id) as usize));
            return;
        }
        let total_len = self.row_byte_len(row_id);
        if total_len == 0 {
            output.clear();
            return;
        }
        let Some(needed) = total_len.checked_add(DECODE_BUFFER_PADDING) else {
            panic!("decoded row buffer length overflow");
        };
        if output.len() < needed {
            output.resize(needed, 0);
        }
        let len = self.decode_valid_row_into_slice(row_id, output);
        output.truncate(len);
    }
}

/// Decode a single non-empty residual row into `residual_dst`.
///
/// When `EXACT` is `true`, `residual_dst.len() == residual_len` (no tail scratch padding
/// required); when `false`, `residual_dst` has at least `+64B` tail padding for fixed-width SIMD
/// stores.
#[inline(always)]
fn decode_residual_row<const EXACT: bool>(
    residuals: &ResidualData,
    row_out_offsets: &[u32],
    row_id: usize,
    residual_len: usize,
    residual_dst: &mut [u8],
) {
    match residuals {
        ResidualData::Empty => {}
        ResidualData::Symbol {
            dict,
            offsets,
            payload,
        } => {
            let token_start = offsets[row_id] as usize;
            let token_end = offsets[row_id + 1] as usize;
            if EXACT {
                let written = dict.decode_random_access_tokens_exact(
                    payload,
                    token_start,
                    token_end,
                    residual_dst,
                );
                debug_assert_eq!(written, residual_len);
            } else {
                dict.decode_random_access_tokens(payload, token_start, token_end, residual_dst);
            }
        }
        ResidualData::Raw { offsets, payload } => {
            let (packed_start, packed_end) =
                raw_row_span(offsets.as_deref(), row_out_offsets, row_id);
            residual_dst[..residual_len].copy_from_slice(&payload[packed_start..packed_end]);
        }
        ResidualData::Nibble16 {
            alphabet,
            offsets,
            payload,
            exceptions,
        } => {
            let (packed_start, packed_end) =
                (offsets[row_id] as usize, offsets[row_id + 1] as usize);
            if packed_start == packed_end
                && let Some(raw) = exceptions.as_deref().and_then(|exc| exc.get(row_id))
            {
                residual_dst[..raw.len()].copy_from_slice(raw);
            } else {
                dispatch!(Level::new(), simd => {
                    let nibble_regs = NibbleSimdRegisters::load(simd, alphabet);
                    decode_nibble16_simd(
                        simd,
                        &payload[packed_start..],
                        residual_len,
                        nibble_regs,
                        alphabet,
                        residual_dst,
                    );
                });
            }
        }
        ResidualData::SkeletonNibble16 {
            alphabet,
            skeleton,
            offsets,
            payload,
            exceptions,
        } => {
            let skeleton_packed_len = usize::from(skeleton.var_len).div_ceil(2);
            let (packed_start, packed_end) =
                skeleton_row_span(offsets.as_deref(), skeleton_packed_len, row_id);
            if packed_start == packed_end
                && let Some(raw) = exceptions.as_deref().and_then(|exc| exc.get(row_id))
            {
                residual_dst[..raw.len()].copy_from_slice(raw);
            } else if skeleton_packed_len == 0 {
                let total_len = usize::from(skeleton.total_len);
                residual_dst[..total_len].copy_from_slice(&skeleton.template_bytes[..total_len]);
            } else {
                dispatch!(Level::new(), simd => {
                    let nibble_regs = NibbleSimdRegisters::load(simd, alphabet);
                    let skeleton_regs = SkeletonSimdRegisters::load(simd, skeleton);
                    skeleton.decode_row_simd(
                        simd,
                        &payload[packed_start..],
                        nibble_regs,
                        skeleton_regs,
                        alphabet,
                        residual_dst,
                    );
                });
            }
        }
        ResidualData::Radix64 {
            alphabet,
            offsets,
            payload,
            exceptions,
        } => {
            let (packed_start, packed_end) =
                (offsets[row_id] as usize, offsets[row_id + 1] as usize);
            if packed_start == packed_end
                && let Some(raw) = exceptions.as_deref().and_then(|exc| exc.get(row_id))
            {
                residual_dst[..raw.len()].copy_from_slice(raw);
            } else {
                dispatch!(Level::new(), simd => {
                    let radix64_regs = Radix64SimdRegisters::load(simd, alphabet);
                    decode_radix64_simd(
                        simd,
                        &payload[packed_start..],
                        packed_end - packed_start,
                        residual_len,
                        radix64_regs,
                        alphabet,
                        residual_dst,
                    );
                });
            }
        }
    }
}

#[inline(always)]
fn copy_prefix_fast(prefix: &PrefixFrame, row_id: usize, dst: &mut [u8]) -> usize {
    let (anchor_offset, prefix_len) = prefix.anchor_offset_and_len(row_id);
    if prefix_len == 0 {
        return 0;
    }
    copy_padded_slice(&prefix.anchors.data[anchor_offset..], prefix_len, dst);
    prefix_len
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
