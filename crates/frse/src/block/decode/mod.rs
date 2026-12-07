//! Block-level sequential batch decoding, Arrow columnar targets, range/take late materialization,
//! and strict `O(1)` (`<= 1` hop) random access.
//!
//! Submodules:
//! - [`whole_dictionary`]: 4-quarter SIMD `WholeDictionary` decoder (writes output bytes and row
//!   offsets in one pass).
//! - [`framed`]: 4-quarter ILP decoders for `Direct`, `Stride8Prefix`, and `PrefixDictionary`
//!   blocks across all residual codecs, including L1-batched two-pass `Prefix + Symbol`.
//! - [`columnar`]: Vectorized range/batch decode (`decode_range`) and hoisted-SIMD late
//!   materialization (`decode_indices`).

mod columnar;
mod framed;
mod whole_dictionary;

use fearless_simd::{Level, dispatch};

pub(super) use framed::{PrefixDecodeScratchSlot, release_decode_thread_scratch};

use super::{
    AnchorTable, BlockData, CodecScratch, FrseBlock, PrefixFrame, ResidualData, Sorted,
    raw_row_span, row_len,
};
use crate::codecs::mini_block::MiniBlockIds;
use crate::config::DECODE_BUFFER_PADDING;
use crate::errors::{CodecError, RowError};
use crate::util::narrow;

/// Split `slice` at the ascending indices `[split1, split2, split3]` into four quarters.
#[inline(always)]
pub(super) fn split_quarters<T>(
    slice: &mut [T],
    [split1, split2, split3]: [usize; 3],
) -> (&mut [T], &mut [T], &mut [T], &mut [T]) {
    assert!(split1 <= split2, "quarter split points ascend");
    assert!(split2 <= split3, "quarter split points ascend");
    let (left, right) = slice.split_at_mut(split2);
    let (quarter0, quarter1) = left.split_at_mut(split1);
    let (quarter2, quarter3) = right.split_at_mut(split3 - split2);
    (quarter0, quarter1, quarter2, quarter3)
}

/// The borrowed parts of a `BlockData::WholeDictionary` block plus its row count, passed as one
/// value to the `WholeDictionary` decoders.
#[derive(Clone, Copy)]
struct WholeDictionaryRows<'a> {
    anchors: &'a AnchorTable<Sorted>,
    ids: &'a MiniBlockIds,
    /// Byte offset at the start of each 64-row group (`group_count + 1` entries).
    group_out_offsets: &'a [u32],
    row_count: u32,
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
    pub const fn decoded_buffer_len(&self) -> u64 {
        if self.row_count == 0 {
            0
        } else {
            self.total_raw_bytes as u64 + DECODE_BUFFER_PADDING as u64
        }
    }

    /// Decode the entire block sequentially into caller-sized buffers without growing or
    /// allocating output memory.
    ///
    /// Requires `output.len() >= self.decoded_buffer_len()` and
    /// `row_offsets.len() >= self.row_count() + 1`. Returns `Ok(n)` with the number of bytes
    /// written (`self.total_raw_bytes()`); the exact decoded bytes live in `&output[..n]`, and
    /// `output[n..n + DECODE_BUFFER_PADDING]` is zeroed (SIMD tail stores land there, so it never
    /// holds stale bytes from scratch or earlier blocks). Bytes past that are untouched.
    ///
    /// For nullable blocks, `NULL` rows emit zero bytes (`row_offsets[r + 1] == row_offsets[r]`).
    /// Inspect [`Self::validity_bitmap`] or [`Self::is_valid`] to distinguish `NULL` from `""`.
    ///
    /// # Errors
    /// Returns [`CodecError::Row`] wrapping [`RowError::BufferTooSmall`] if `output` or
    /// `row_offsets` is smaller than required, or [`CodecError::LimitExceeded`] on length
    /// arithmetic overflow.
    pub fn decode_all_into(
        &self,
        output: &mut [u8],
        row_offsets: &mut [u32],
    ) -> Result<u32, CodecError> {
        self.decode_all_into_impl(output, row_offsets, None)
    }

    /// Decode the entire block sequentially into caller-sized buffers using a caller-owned
    /// reusable [`CodecScratch`] (touching zero thread-local storage).
    ///
    /// Same output contract as [`Self::decode_all_into`], including the zeroed padding.
    ///
    /// # Errors
    /// Returns [`CodecError::Row`] wrapping [`RowError::BufferTooSmall`] if `output` or
    /// `row_offsets` is smaller than required, or [`CodecError::LimitExceeded`] on length
    /// arithmetic overflow.
    pub fn decode_all_into_with_scratch(
        &self,
        output: &mut [u8],
        row_offsets: &mut [u32],
        scratch: &mut CodecScratch,
    ) -> Result<u32, CodecError> {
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
    ) -> Result<u32, CodecError> {
        let row_count = self.row_count as usize;
        let need_offsets = row_count.checked_add(1).ok_or(CodecError::LimitExceeded {
            detail: "decoded row_offsets length overflow",
        })?;
        if row_offsets.len() < need_offsets {
            return Err(RowError::buffer_too_small(need_offsets as u64).into());
        }
        if row_count == 0 {
            row_offsets[0] = 0;
            return Ok(0);
        }
        let need_bytes = (self.total_raw_bytes as usize)
            .checked_add(DECODE_BUFFER_PADDING as usize)
            .ok_or(CodecError::LimitExceeded {
                detail: "decoded output buffer length overflow",
            })?;
        if output.len() < need_bytes {
            return Err(RowError::buffer_too_small(need_bytes as u64).into());
        }

        let out_slice = &mut output[..need_bytes];
        let offsets_slice = &mut row_offsets[..need_offsets];
        match &self.data {
            BlockData::WholeDictionary {
                anchors,
                ids,
                group_out_offsets,
            } => {
                offsets_slice[row_count] = self.total_raw_bytes;
                let rows = WholeDictionaryRows {
                    anchors,
                    ids,
                    group_out_offsets,
                    row_count: self.row_count,
                };
                let written = dispatch!(Level::new(), simd => {
                    whole_dictionary::decode_whole_dictionary_simd(
                        simd,
                        rows,
                        out_slice,
                        &mut offsets_slice[..row_count],
                    )
                });
                assert_eq!(
                    written, self.total_raw_bytes as usize,
                    "WholeDictionary rows decode to the block's raw byte total"
                );
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                offsets_slice.copy_from_slice(row_out_offsets);
                assert_eq!(
                    row_out_offsets[row_count], self.total_raw_bytes,
                    "encode and parse both take the raw byte total from the last row offset"
                );
                framed::decode_framed(
                    prefix.as_ref(),
                    row_out_offsets,
                    residuals,
                    row_count,
                    out_slice,
                    prefix_scratch,
                );
            }
        }
        // Padding contract: SIMD tail stores may leave neighbour-row, anchor-table, or stale
        // scratch bytes past the decoded length; one fixed-size fill makes the tail deterministic.
        out_slice[self.total_raw_bytes as usize..].fill(0);
        Ok(self.total_raw_bytes)
    }

    fn decode_all_impl(
        &self,
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
        prefix_scratch: Option<&mut PrefixDecodeScratchSlot>,
    ) {
        if self.row_count == 0 {
            output.clear();
            row_offsets.clear();
            row_offsets.push(0);
            return;
        }
        // Cannot overflow: `u32` totals plus padding fit in a 64-bit `usize` (`config.rs`).
        let needed_bytes = self.total_raw_bytes as usize + DECODE_BUFFER_PADDING as usize;
        let needed_offsets = self.row_count as usize + 1;
        if output.len() < needed_bytes {
            output.resize(needed_bytes, 0);
        }
        row_offsets.resize(needed_offsets, 0);
        self.decode_all_into_impl(output, row_offsets, prefix_scratch)
            .expect("decode_all sizes both buffers to what decode_all_into requires");
        output.truncate(self.total_raw_bytes as usize);
    }

    // ============================================================================================
    // STRICT O(1) RANDOM ACCESS (`<= 1 HOP`)
    // ============================================================================================

    /// Strict `O(|row_i|)` zero-allocation random-access decode directly into pre-allocated
    /// `target`.
    ///
    /// Returns `None` if `row_id` is `NULL`, or `Some(len)` with the exact decoded byte length.
    /// `output[len..len + DECODE_BUFFER_PADDING]` is undefined SIMD scratch space: fixed-width
    /// stores may leave arbitrary bytes there (unlike [`Self::decode_all_into`], it is not
    /// zeroed, to keep short-row random access free of a per-row fill). Bytes past that are
    /// untouched.
    ///
    /// # Errors
    ///
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= self.row_count()`, and
    /// [`RowError::BufferTooSmall`] if `row_id` is valid and
    /// `output.len() < self.byte_len(row_id) + DECODE_BUFFER_PADDING`.
    #[inline(always)]
    pub fn decode_row_into_slice(
        &self,
        row_id: u32,
        output: &mut [u8],
    ) -> Result<Option<u32>, RowError> {
        if !self.is_valid(row_id)? {
            return Ok(None);
        }
        self.decode_valid_row_impl::<true>(row_id as usize, output)
            .map(|len| Some(narrow(len)))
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
    /// With `CHECK_BUFFER`, a `output` shorter than the row plus `DECODE_BUFFER_PADDING` is
    /// rejected before anything is written. Without it the caller guarantees the size and no length
    /// is loaded just for the check. Each arm checks where it already knows the row length, so the
    /// check never repeats a dictionary or offset lookup.
    #[inline(always)]
    fn decode_valid_row_impl<const CHECK_BUFFER: bool>(
        &self,
        row_id: usize,
        output: &mut [u8],
    ) -> Result<usize, RowError> {
        let target_len = output.len();
        let check_fits = |len: usize| {
            let required = len as u64 + u64::from(DECODE_BUFFER_PADDING);
            if target_len as u64 >= required {
                Ok(())
            } else {
                Err(RowError::buffer_too_small(required))
            }
        };
        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                let anchor_id = ids.get(row_id) as usize;
                let anchor_start = anchors.byte_offsets[anchor_id] as usize;
                let len = anchors.byte_offsets[anchor_id + 1] as usize - anchor_start;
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
                        symbol_table,
                        token_offsets,
                        payload,
                    },
            } => {
                if CHECK_BUFFER {
                    check_fits(row_len(row_out_offsets, row_id))?;
                }
                // Ultra-fast 1-hop Direct+Symbol path: zero `row_out_offsets` load when unchecked.
                let token_start = token_offsets[row_id] as usize;
                let token_end = token_offsets[row_id + 1] as usize;
                Ok(symbol_table.decode_random_access_tokens(
                    payload,
                    token_start..token_end,
                    output,
                ))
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
    /// Returns `Ok(None)` if `row_id` is `NULL` (`output` is untouched), or `Ok(Some(len))` with
    /// the exact decoded byte length written into `output[..len]`.
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= self.row_count()`, and
    /// [`RowError::BufferTooSmall`] if `output.len() < self.byte_len(row_id)`.
    ///
    /// # Panics
    /// Panics only if an internal invariant is broken, which is a bug in this crate; never on
    /// caller input (a bad row id or buffer returns an error).
    #[inline]
    pub fn decode_row_exact(
        &self,
        row_id: u32,
        output: &mut [u8],
    ) -> Result<Option<u32>, RowError> {
        if !self.is_valid(row_id)? {
            return Ok(None);
        }
        let row_index = row_id as usize;
        let total_len = self.row_byte_len(row_index);
        if output.len() < total_len {
            return Err(RowError::buffer_too_small(total_len as u64));
        }
        if total_len == 0 {
            return Ok(Some(0));
        }

        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                let anchor_bytes = anchors.slice(ids.get(row_index) as usize);
                output[..total_len].copy_from_slice(anchor_bytes);
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                let prefix_len = prefix.as_ref().map_or(0, |frame| {
                    let (prefix_bytes, prefix_len) = frame.prefix_and_len(row_index);
                    output[..prefix_len].copy_from_slice(prefix_bytes);
                    prefix_len
                });
                assert!(
                    prefix_len <= total_len,
                    "encode strips prefixes from their rows and parse rejects longer ones"
                );
                let residual_len = total_len - prefix_len;
                if residual_len > 0 {
                    decode_residual_row::<true>(
                        residuals,
                        row_out_offsets,
                        row_index,
                        residual_len,
                        &mut output[prefix_len..total_len],
                    );
                }
            }
        }
        Ok(Some(narrow(total_len)))
    }

    /// Strict `O(|row_i|)` random-access decode of a single row into a reusable `Vec<u8>`.
    ///
    /// Returns `true` if `row_id` is non-null (writing its bytes into `output`), or `false` if
    /// `row_id` is `NULL` (clearing `output`).
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub fn decode_row(&self, row_id: u32, output: &mut Vec<u8>) -> Result<bool, RowError> {
        if !self.is_valid(row_id)? {
            output.clear();
            return Ok(false);
        }
        self.decode_valid_row(row_id as usize, output);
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
        // Cannot overflow: a row is at most `u32::MAX` bytes (`config.rs`).
        let needed = total_len + DECODE_BUFFER_PADDING as usize;
        if output.len() < needed {
            output.resize(needed, 0);
        }
        let len = self.decode_valid_row_into_slice(row_id, output);
        output.truncate(len);
    }
}

/// Decode a single non-empty residual row into `residual_target`.
///
/// When `EXACT` is `true`, `residual_target.len() == residual_len` (no tail scratch padding
/// required); when `false`, `residual_target` has at least `+64B` tail padding for fixed-width SIMD
/// stores.
#[inline(always)]
fn decode_residual_row<const EXACT: bool>(
    residuals: &ResidualData,
    row_out_offsets: &[u32],
    row_id: usize,
    residual_len: usize,
    residual_target: &mut [u8],
) {
    match residuals {
        ResidualData::Empty => {}
        ResidualData::Symbol {
            symbol_table,
            token_offsets,
            payload,
        } => {
            let token_start = token_offsets[row_id] as usize;
            let token_end = token_offsets[row_id + 1] as usize;
            if EXACT {
                let written = symbol_table.decode_random_access_tokens_exact(
                    payload,
                    token_start..token_end,
                    residual_target,
                );
                assert_eq!(
                    written, residual_len,
                    "a row's symbol tokens decode to its residual length"
                );
            } else {
                symbol_table.decode_random_access_tokens(
                    payload,
                    token_start..token_end,
                    residual_target,
                );
            }
        }
        ResidualData::Raw {
            byte_offsets,
            payload,
        } => {
            let (packed_start, packed_end) =
                raw_row_span(byte_offsets.as_deref(), row_out_offsets, row_id);
            residual_target[..residual_len].copy_from_slice(&payload[packed_start..packed_end]);
        }
        ResidualData::Radix(radix) => {
            radix.decode_single_row(row_id, residual_len, residual_target)
        }
    }
}

#[inline(always)]
fn copy_prefix_fast(prefix: &PrefixFrame, row_id: usize, target: &mut [u8]) -> usize {
    let (anchor_offset, prefix_len) = prefix.anchor_offset_and_len(row_id);
    if prefix_len == 0 {
        return 0;
    }
    copy_padded_slice(&prefix.anchors.data[anchor_offset..], prefix_len, target);
    prefix_len
}

/// Fixed-width copy helper when both `source` and `target` have at least `+64B` tail padding.
#[inline(always)]
pub(super) fn copy_padded_slice(source: &[u8], len: usize, target: &mut [u8]) {
    if len <= 16 {
        target[..16].copy_from_slice(&source[..16]);
    } else if len <= 32 {
        target[..32].copy_from_slice(&source[..32]);
    } else if len <= 64 {
        target[..64].copy_from_slice(&source[..64]);
    } else {
        target[..len].copy_from_slice(&source[..len]);
    }
}
