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

pub(super) use framed::decode_framed;

use super::{
    AnchorTable, BlockData, FrseBlock, PrefixFrame, ResidualData, Sorted, raw_row_span, row_len,
};
use crate::codecs::mini_block::MiniBlockIds;
use crate::config::DECODE_BUFFER_PADDING;
use crate::errors::FrseError;
use crate::util::narrow;

/// Ensure `buf` has at least `needed` elements, replacing an under-capacity buffer via
/// `vec![T::default(); needed]` (`Global::allocate_zeroed` / `calloc`) so fresh large decode
/// buffers avoid an eager userspace `memset(0)` and stale-byte `realloc` copy.
#[inline]
pub(super) fn ensure_decode_buf<T: Copy + Default>(buf: &mut Vec<T>, needed: usize) {
    if buf.capacity() < needed {
        *buf = Vec::new();
        *buf = vec![T::default(); needed];
    } else if buf.len() < needed {
        buf.resize(needed, T::default());
    }
}

/// Ensure `buf` has at least `base + needed` bytes, preserving `buf[..base]`.
///
/// When `base == 0`, delegates to [`ensure_decode_buf`] so fresh large decode buffers allocate via
/// `vec![0; needed]` (`calloc`) instead of an eager userspace `memset(0)` and stale-byte copy.
/// When `base > 0`, grows `buf` in place so the existing prefix `buf[..base]` stays intact.
#[inline]
pub(super) fn ensure_append_decode_buf(
    buf: &mut Vec<u8>,
    base: usize,
    needed: usize,
) -> Result<(), FrseError> {
    if base == 0 {
        ensure_decode_buf(buf, needed);
        return Ok(());
    }
    let target_len = base.checked_add(needed).ok_or(FrseError::LimitExceeded {
        detail: "decoded output buffer length overflow",
    })?;
    if buf.len() < target_len {
        buf.resize(target_len, 0);
    }
    Ok(())
}

/// Fill `row_offsets` with `len` zeros, using `vec![0u32; len]` (`calloc`) on under-capacity
/// buffers to avoid eager page faults and reusing existing capacity when already large enough.
#[inline]
pub(super) fn fill_zero_offsets(row_offsets: &mut Vec<u32>, len: usize) {
    if row_offsets.capacity() < len {
        *row_offsets = Vec::new();
        *row_offsets = vec![0u32; len];
    } else {
        row_offsets.clear();
        row_offsets.resize(len, 0);
    }
}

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

    pub(super) fn decode_all_into_impl(
        &self,
        output: &mut [u8],
        row_offsets: &mut [u32],
    ) -> Result<u32, FrseError> {
        let row_count = self.row_count as usize;
        let need_offsets = row_count.checked_add(1).ok_or(FrseError::LimitExceeded {
            detail: "decoded row_offsets length overflow",
        })?;
        if row_offsets.len() < need_offsets {
            return Err(FrseError::buffer_too_small(need_offsets as u64));
        }
        if row_count == 0 {
            row_offsets[0] = 0;
            return Ok(0);
        }
        let total_raw_bytes = self.total_raw_bytes();
        let total_raw = total_raw_bytes as usize;
        if output.len() < total_raw {
            return Err(FrseError::buffer_too_small(total_raw as u64));
        }
        let offsets_slice = &mut row_offsets[..need_offsets];
        if total_raw == 0 {
            offsets_slice.fill(0);
            return Ok(0);
        }
        if let Some((row_out_offsets, payload)) = self.direct_raw_parts() {
            offsets_slice.copy_from_slice(row_out_offsets);
            output[..total_raw].copy_from_slice(&payload[..total_raw]);
            return Ok(total_raw_bytes);
        }
        if let Some(need_padded) = total_raw.checked_add(DECODE_BUFFER_PADDING as usize)
            && output.len() >= need_padded
        {
            let mut saved_tail = [0u8; DECODE_BUFFER_PADDING as usize];
            saved_tail.copy_from_slice(&output[total_raw..need_padded]);
            self.decode_all_into_slice(&mut output[..need_padded], offsets_slice);
            output[total_raw..need_padded].copy_from_slice(&saved_tail);
        } else {
            self.decode_all_into_slice(&mut output[..total_raw], offsets_slice);
        }
        Ok(total_raw_bytes)
    }

    fn decode_all_into_slice(&self, out_slice: &mut [u8], offsets_slice: &mut [u32]) {
        let row_count = self.row_count as usize;
        match &self.data {
            BlockData::WholeDictionary {
                anchors,
                ids,
                group_out_offsets,
            } => {
                let anchors = anchors.get();
                let group_out_offsets =
                    Self::whole_dict_group_out_offsets(anchors, ids, group_out_offsets, row_count);
                self.decode_whole_dictionary_into(
                    anchors,
                    ids,
                    group_out_offsets,
                    out_slice,
                    offsets_slice,
                );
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
                    0..row_count,
                    out_slice,
                );
            }
        }
    }

    fn decode_whole_dictionary_into(
        &self,
        anchors: &AnchorTable<Sorted>,
        ids: &MiniBlockIds,
        group_out_offsets: &[u32],
        out_slice: &mut [u8],
        offsets_slice: &mut [u32],
    ) {
        let row_count = self.row_count as usize;
        let total_raw_bytes = *group_out_offsets
            .last()
            .expect("group_out_offsets always starts with a leading 0");
        offsets_slice[row_count] = total_raw_bytes;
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
                0..ids.group_count(),
                0,
                out_slice,
                &mut offsets_slice[..row_count],
            )
        });
        assert_eq!(
            written, total_raw_bytes as usize,
            "WholeDictionary rows decode to the block's raw byte total"
        );
    }

    /// Returns `(row_out_offsets, payload)` when this block is `Direct + Raw`, asserting its
    /// contiguous layout invariants once.
    #[inline(always)]
    pub(super) fn direct_raw_parts(&self) -> Option<(&[u32], &[u8])> {
        let BlockData::Framed {
            prefix: None,
            row_out_offsets,
            residuals:
                ResidualData::Raw {
                    byte_offsets,
                    payload,
                },
        } = &self.data
        else {
            return None;
        };
        assert!(
            byte_offsets.is_none(),
            "Direct Raw rows are stored back to back, so row_out_offsets index the payload"
        );
        Some((row_out_offsets, payload))
    }

    pub(super) fn decode_all_impl(&self, output: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        if self.row_count == 0 {
            output.clear();
            row_offsets.clear();
            row_offsets.push(0);
            return;
        }
        let total_raw = self.total_raw_bytes() as usize;
        if total_raw == 0 {
            output.clear();
            fill_zero_offsets(row_offsets, self.row_count as usize + 1);
            return;
        }
        if let Some((row_out_offsets, payload)) = self.direct_raw_parts() {
            output.clear();
            output.extend_from_slice(&payload[..total_raw]);
            row_offsets.clear();
            row_offsets.extend_from_slice(row_out_offsets);
            return;
        }
        // Cannot overflow: `u32` totals plus padding fit in a 64-bit `usize` (`config.rs`).
        let needed_bytes = total_raw + DECODE_BUFFER_PADDING as usize;
        ensure_decode_buf(output, needed_bytes);
        ensure_decode_buf(row_offsets, self.row_count as usize + 1);
        row_offsets.truncate(self.row_count as usize + 1);
        self.decode_all_into_slice(&mut output[..needed_bytes], row_offsets);
        output.truncate(total_raw);
    }

    // ============================================================================================
    // STRICT O(1) RANDOM ACCESS (`<= 1 HOP`)
    // ============================================================================================

    /// Inner helper for internal query scratch paths: the caller guarantees `row_id` is in bounds
    /// and non-null and that `output` holds the row plus `DECODE_BUFFER_PADDING` bytes.
    #[inline(always)]
    pub(super) fn decode_valid_row_into_slice(&self, row_id: usize, output: &mut [u8]) -> usize {
        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                let anchors = anchors.get();
                let anchor_id = ids.get(row_id) as usize;
                let anchor_start = anchors.byte_offsets[anchor_id] as usize;
                let len = anchors.byte_offsets[anchor_id + 1] as usize - anchor_start;
                copy_padded_slice(&anchors.data[anchor_start..], len, output);
                len
            }
            BlockData::Framed {
                prefix: None,
                residuals:
                    ResidualData::Symbol {
                        symbol_table,
                        token_offsets,
                        payload,
                    },
                ..
            } => {
                // Ultra-fast 1-hop Direct+Symbol path: zero `row_out_offsets` load.
                let token_start = token_offsets[row_id] as usize;
                let token_end = token_offsets[row_id + 1] as usize;
                symbol_table.decode_random_access_tokens::<false>(
                    payload,
                    token_start..token_end,
                    output,
                )
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                let total_len = row_len(row_out_offsets, row_id);
                if total_len > 0 {
                    decode_framed_padded_row(
                        prefix.as_ref(),
                        row_out_offsets,
                        residuals,
                        row_id,
                        total_len,
                        output,
                    );
                }
                total_len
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
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= self.row_count()`, and
    /// [`FrseError::BufferTooSmall`] if `output.len() < self.byte_len(row_id)`.
    ///
    /// # Panics
    /// Panics only if an internal invariant is broken, which is a bug in this crate; never on
    /// caller input (a bad row id or buffer returns an error).
    #[inline]
    pub(super) fn decode_row_exact_impl(
        &self,
        row_id: u32,
        output: &mut [u8],
    ) -> Result<Option<u32>, FrseError> {
        if !self.is_valid(row_id)? {
            return Ok(None);
        }
        let row_index = row_id as usize;
        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                let anchor_bytes = anchors.get().slice(ids.get(row_index) as usize);
                let total_len = anchor_bytes.len();
                if output.len() < total_len {
                    return Err(FrseError::buffer_too_small(total_len as u64));
                }
                if total_len > 0 {
                    output[..total_len].copy_from_slice(anchor_bytes);
                }
                Ok(Some(narrow(total_len)))
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                let total_len = row_len(row_out_offsets, row_index);
                if output.len() < total_len {
                    return Err(FrseError::buffer_too_small(total_len as u64));
                }
                if total_len == 0 {
                    return Ok(Some(0));
                }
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
                Ok(Some(narrow(total_len)))
            }
        }
    }

    /// Strict `O(|row_i|)` random-access decode of a single row into a reusable `Vec<u8>`.
    ///
    /// Returns `true` if `row_id` is non-null (writing its bytes into `output`), or `false` if
    /// `row_id` is `NULL` (clearing `output`).
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub(super) fn decode_row_impl(
        &self,
        row_id: u32,
        output: &mut Vec<u8>,
    ) -> Result<bool, FrseError> {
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
        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                output.clear();
                output.extend_from_slice(anchors.get().slice(ids.get(row_id) as usize));
            }
            BlockData::Framed {
                prefix: None,
                row_out_offsets,
                residuals:
                    ResidualData::Raw {
                        byte_offsets: None,
                        payload,
                    },
            } => {
                let start = row_out_offsets[row_id] as usize;
                let end = row_out_offsets[row_id + 1] as usize;
                output.clear();
                output.extend_from_slice(&payload[start..end]);
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                let total_len = row_len(row_out_offsets, row_id);
                if total_len == 0 {
                    output.clear();
                    return;
                }
                // Cannot overflow: a row is at most `u32::MAX` bytes (`config.rs`).
                let needed = total_len + DECODE_BUFFER_PADDING as usize;
                if output.len() < needed {
                    output.resize(needed, 0);
                }
                decode_framed_padded_row(
                    prefix.as_ref(),
                    row_out_offsets,
                    residuals,
                    row_id,
                    total_len,
                    output,
                );
                output.truncate(total_len);
            }
        }
    }
}

/// Decode one non-empty framed row into `output` (caller guarantees `+64B` tail padding).
#[inline(always)]
fn decode_framed_padded_row(
    prefix: Option<&PrefixFrame>,
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    row_id: usize,
    total_len: usize,
    output: &mut [u8],
) {
    let prefix_len = prefix.map_or(0, |frame| copy_prefix_fast(frame, row_id, output));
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
            let written = symbol_table.decode_random_access_tokens::<EXACT>(
                payload,
                token_start..token_end,
                residual_target,
            );
            if EXACT {
                assert_eq!(
                    written, residual_len,
                    "a row's symbol tokens decode to its residual length"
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

/// Copy `slice` `count` times consecutively into the front of `out` using doubling `copy_within`,
/// returning the number of bytes written (`slice.len() * count`).
#[inline(always)]
pub(super) fn copy_repeated_slice(slice: &[u8], count: usize, out: &mut [u8]) -> usize {
    let len = slice.len();
    if len == 0 || count == 0 {
        return 0;
    }
    let total = len * count;
    out[..len].copy_from_slice(slice);
    let mut filled = len;
    while filled < total {
        let step = filled.min(total - filled);
        out.copy_within(..step, filled);
        filled += step;
    }
    total
}

#[cfg(test)]
mod tests {
    use crate::{AnchorMode, DecodeOptions, FrseBlock, FrseCodec, ResidualMode};

    const SENTINEL: u8 = 0x5A;
    const OFF_SENTINEL: u32 = 0xDEAD_BEEF;

    fn check_all_into(block: &FrseBlock, expected: &[Vec<u8>], label: &str) {
        let total = block.total_raw_bytes() as usize;
        let n = block.row_count() as usize;
        let (mut all_out, mut all_off) = (Vec::new(), Vec::new());
        block.decode().all(&mut all_out, &mut all_off);
        for (i, exp) in expected.iter().enumerate() {
            assert_eq!(
                &all_out[all_off[i] as usize..all_off[i + 1] as usize],
                exp.as_slice(),
                "{label}:{i}"
            );
        }
        // Exact-fit, unpadded slack, and >=64B padded save/restore `all_into` + `with_scratch`.
        for extra in [0usize, 1, 64] {
            let mut buf = vec![SENTINEL; total + extra];
            let mut off = vec![OFF_SENTINEL; n + 1 + (extra % 2)];
            let w = block
                .decode()
                .all_into(&mut buf, &mut off)
                .expect("all_into");
            assert_eq!(
                (w as usize, &buf[..total], &off[..=n]),
                (total, &all_out[..], &all_off[..]),
                "{label}:extra={extra}"
            );
            assert!(buf[total..].iter().all(|&b| b == SENTINEL));
            assert!(off[n + 1..].iter().all(|&o| o == OFF_SENTINEL));
        }
    }

    #[test]
    fn all_into_exact_tiny_empty_and_skewed_prefix_symbol_tail() {
        let codec = FrseCodec::default();
        let enc = |rows: &[Vec<u8>]| {
            let refs: Vec<&[u8]> = rows.iter().map(Vec::as_slice).collect();
            codec.encode(&refs).expect("encode")
        };

        // Direct + Empty
        let empty = vec![Vec::new(); 64];
        let eb = enc(&empty);
        assert_eq!(
            (eb.anchor_mode(), eb.residual_mode()),
            (AnchorMode::Direct, ResidualMode::Empty)
        );
        check_all_into(&eb, &empty, "direct_empty");

        // Tiny blocks (< 64B total raw) where unpadded `all_into` cannot use 64B tail padding.
        for rows in [
            vec![b"x".to_vec()],
            vec![b"0123456789abcde".to_vec()],
            vec![b"0123456789abcdef".to_vec(), b"fedcba987654321".to_vec()],
            vec![b"a".repeat(21), b"b".repeat(21), b"c".repeat(21)],
            vec![b"hi".to_vec(); 20],
        ] {
            let b = enc(&rows);
            assert!((b.total_raw_bytes() as usize) < 64);
            check_all_into(&b, &rows, "tiny");
        }

        // Skewed quarter lengths in Prefix+Symbol: quarter 0 > SCRATCH_LIMIT, quarters 1..3 short,
        // exercising `decode_prefix_symbol_batched_tail`.
        let rows: Vec<Vec<u8>> = (0..1024usize)
            .map(|i| {
                let mut r = format!(
                    "https://cdn.example.internal/v2/assets/bucket-{:04}/",
                    i / 8
                )
                .into_bytes();
                if i < 256 {
                    for k in 0..(if i == 100 { 400 } else { 14 }) {
                        r.extend_from_slice(
                            format!("seg_{:02}_pay_{:04}_", k % 17, (i + k) % 97).as_bytes(),
                        );
                    }
                } else {
                    r.extend_from_slice(
                        format!("item_{i:04}_tok_{:03}_end", (i * 13) % 251).as_bytes(),
                    );
                }
                r
            })
            .collect();
        let b = enc(&rows);
        assert!(matches!(
            b.anchor_mode(),
            AnchorMode::Stride8Prefix | AnchorMode::PrefixDictionary
        ));
        assert_eq!(b.residual_mode(), ResidualMode::Symbol);
        let reloaded =
            FrseBlock::from_bytes(&b.to_bytes(), &DecodeOptions::default()).expect("wire");
        check_all_into(&reloaded, &rows, "skewed_prefix_sym");
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "test verifies append_range prefix preservation across framed and whole-dictionary layouts"
    )]
    fn append_range_preserves_prefix_across_framed_and_whole_dictionary() {
        let codec = FrseCodec::default();
        let enc = |rows: &[Vec<u8>]| {
            let refs: Vec<&[u8]> = rows.iter().map(Vec::as_slice).collect();
            codec.encode(&refs).expect("encode")
        };

        // 1. WholeDictionary spanning > 4 groups (exercises single-group, cold multi-group, and
        //    warm SIMD paths) plus a constant group.
        let wd_rows: Vec<Vec<u8>> = (0..640usize)
            .map(|i| {
                if i < 64 {
                    b"constant-group-value".to_vec()
                } else {
                    match i % 4 {
                        0 => b"alpha".to_vec(),
                        1 => b"beta-longer-string".to_vec(),
                        2 => Vec::new(),
                        _ => b"gamma-entry".to_vec(),
                    }
                }
            })
            .collect();
        let wd_block = enc(&wd_rows);
        assert_eq!(wd_block.anchor_mode(), AnchorMode::WholeDictionary);

        // 2. Framed (Prefix + Symbol).
        let framed_rows: Vec<Vec<u8>> = (0..200usize)
            .map(|i| {
                format!(
                    "https://cdn.example.internal/v2/assets/bucket-{:03}/item-{i:04}",
                    i / 8
                )
                .into_bytes()
            })
            .collect();
        let framed_block = enc(&framed_rows);
        assert!(matches!(
            framed_block.anchor_mode(),
            AnchorMode::Stride8Prefix | AnchorMode::PrefixDictionary | AnchorMode::Direct
        ));

        // 3. Framed (Direct + Empty).
        let empty_rows = vec![Vec::new(); 32];
        let empty_block = enc(&empty_rows);
        assert_eq!(
            (empty_block.anchor_mode(), empty_block.residual_mode()),
            (AnchorMode::Direct, ResidualMode::Empty)
        );

        let prefix = b"EXISTING_PREFIX_BYTES_1234567890";
        for (label, block, rows) in [
            ("whole_dict", &wd_block, &wd_rows),
            ("framed", &framed_block, &framed_rows),
            ("empty", &empty_block, &empty_rows),
        ] {
            let n = u32::try_from(rows.len()).expect("row count fits in u32");

            // Empty range preserves prefix and emits `[0]`.
            let mut out = prefix.to_vec();
            let mut offsets = vec![99, 100];
            block
                .decode()
                .append_range(0..0, &mut out, &mut offsets)
                .expect("empty append_range");
            assert_eq!(out, prefix, "{label}: empty range prefix");
            assert_eq!(offsets, [0], "{label}: empty range offsets");

            // Out-of-bounds range returns RangeOutOfBounds and preserves prefix.
            let err = block
                .decode()
                .append_range(0..n + 1, &mut out, &mut offsets)
                .expect_err("oob range");
            assert!(
                matches!(err, crate::FrseError::RangeOutOfBounds { .. }),
                "{label}: expected RangeOutOfBounds, got {err:?}"
            );
            assert_eq!(out, prefix, "{label}: oob prefix");

            // Multi-range appends covering the entire block (tiny, single-group, multi-group).
            let mut chunked_out = prefix.to_vec();
            let mut cursor = 0u32;
            let step_sizes = [1u32, 3, 17, 64, 300];
            let mut step_idx = 0usize;
            while cursor < n {
                let end = (cursor + step_sizes[step_idx % step_sizes.len()]).min(n);
                step_idx += 1;
                let base = chunked_out.len();
                block
                    .decode()
                    .append_range(cursor..end, &mut chunked_out, &mut offsets)
                    .expect("chunk append_range");
                assert_eq!(&chunked_out[..prefix.len()], prefix, "{label}: prefix");
                assert_eq!(
                    offsets.len(),
                    (end - cursor) as usize + 1,
                    "{label}: offset count"
                );
                assert_eq!(offsets[0], 0, "{label}: relative start offset");
                for (i, row_idx) in (cursor..end).enumerate() {
                    let s = base + offsets[i] as usize;
                    let e = base + offsets[i + 1] as usize;
                    assert_eq!(
                        &chunked_out[s..e],
                        rows[row_idx as usize].as_slice(),
                        "{label}: row {row_idx}"
                    );
                }
                cursor = end;
            }

            // Full-block append_range onto non-empty buffer (`base > 0`, `range == 0..n`).
            let mut full_out = prefix.to_vec();
            block
                .decode()
                .append_range(0..n, &mut full_out, &mut offsets)
                .expect("full append_range");
            assert_eq!(full_out, chunked_out, "{label}: full vs chunked");
        }
    }
}
