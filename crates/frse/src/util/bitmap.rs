//! 64-bit word-packed selection bitmap helpers and Arrow-compatible LSB-first validity bitmaps.

#[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
use fearless_simd::SimdMask;
use fearless_simd::{Simd, mask8x16};
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
use fearless_simd::{prelude::*, u8x16, u64x2};

use crate::errors::FrseError;
use crate::util::narrow;

/// Number of row bits packed into each `u64` selection/filter bitmap word.
pub(crate) const BITMAP_WORD_BITS: usize = u64::BITS as usize;
/// Base-2 logarithm of [`BITMAP_WORD_BITS`] (`row_id >> BITMAP_WORD_SHIFT` gives `word_index`).
pub(crate) const BITMAP_WORD_SHIFT: usize = 6;
/// Bitmask for a row's bit position inside its `u64` bitmap word (`BITMAP_WORD_BITS - 1`).
pub(crate) const BITMAP_WORD_MASK: usize = BITMAP_WORD_BITS - 1;

/// Base-2 logarithm of `u8::BITS` (`bit_index >> BYTE_SHIFT` gives the byte holding the bit).
pub(crate) const BYTE_SHIFT: usize = 3;
/// Bitmask for a bit's position inside its byte (`u8::BITS - 1`).
pub(crate) const BYTE_BIT_MASK: usize = 7;

const _: () = assert!(BITMAP_WORD_BITS == (1usize << BITMAP_WORD_SHIFT));
const _: () =
    assert!(u8::BITS as usize == 1 << BYTE_SHIFT && BYTE_BIT_MASK == (1 << BYTE_SHIFT) - 1);
const _: () = assert!(BITMAP_WORD_MASK == BITMAP_WORD_BITS - 1);

/// Set the bit corresponding to `row_id`.
#[inline(always)]
pub(crate) fn set_bit(bitmap: &mut [u64], row_id: usize) {
    bitmap[row_id >> BITMAP_WORD_SHIFT] |= 1u64 << (row_id & BITMAP_WORD_MASK);
}

/// Bitmask with the low `count` (`0..=64`) bits set to `1`.
#[inline(always)]
pub(crate) const fn word_tail_mask(count: usize) -> u64 {
    assert!(
        count <= BITMAP_WORD_BITS,
        "a word tail covers at most one word"
    );
    if count == BITMAP_WORD_BITS {
        u64::MAX
    } else if count == 0 {
        0
    } else {
        (1u64 << count) - 1
    }
}

/// True iff row `row_id` is valid (non-null) under an optional Arrow LSB-first validity bitmap.
#[inline(always)]
pub(crate) fn is_valid_bit(validity: Option<&[u8]>, row_id: usize) -> bool {
    match validity {
        None => true,
        Some(validity_bytes) => {
            ((validity_bytes[row_id >> BYTE_SHIFT] >> (row_id & BYTE_BIT_MASK)) & 1) != 0
        }
    }
}

/// Pack 64 `u32` predicate results into a 64-bit LSB-first mask in four 16-lane quarters.
///
/// Accumulating four contiguous 4-lane `u32` masks per quarter keeps all comparisons and
/// bit-weight reductions in 32-bit lanes before combining the four 16-bit quarters into `u64`,
/// preventing LLVM from emitting `ld4` deinterleaves and SVE `z`-register stack spills on
/// ARMv9/Neoverse-V2.
#[inline(always)]
pub(crate) fn pack_mask64_u32(
    buf: &[u32; BITMAP_WORD_BITS],
    mut pred: impl FnMut(u32) -> bool,
) -> u64 {
    #[inline(always)]
    fn pack16(chunk: &[u32; 16], pred: &mut impl FnMut(u32) -> bool) -> u32 {
        const WEIGHTS: [[u32; 4]; 4] = [
            [1, 2, 4, 8],
            [16, 32, 64, 128],
            [256, 512, 1024, 2048],
            [4096, 8192, 16384, 32768],
        ];
        let mut acc = [0u32; 4];
        for (quad, weights) in chunk.as_chunks::<4>().0.iter().zip(WEIGHTS.iter()) {
            for lane in 0..4 {
                let mask = 0u32.wrapping_sub(u32::from(pred(quad[lane])));
                acc[lane] |= mask & weights[lane];
            }
        }
        acc[0] | acc[1] | acc[2] | acc[3]
    }
    let chunks = buf.as_chunks::<16>().0;
    u64::from(pack16(&chunks[0], &mut pred))
        | (u64::from(pack16(&chunks[1], &mut pred)) << 16)
        | (u64::from(pack16(&chunks[2], &mut pred)) << 32)
        | (u64::from(pack16(&chunks[3], &mut pred)) << 48)
}

/// Pack four 16-lane `mask8x16` vectors into a single 64-bit LSB-first bitmask (`m0` -> bits
/// `0..16`, `m1` -> `16..32`, `m2` -> `32..48`, `m3` -> `48..64`).
///
/// On little-endian AArch64 NEON, folds all 64 lanes simultaneously with 4 `and` + 3 pairwise
/// `addp` (`unzip_low + unzip_high`) + 1 `fmov` (~8 instructions instead of ~24 for four separate
/// `to_bitmask()` calls). On x86-64 / other targets, uses `to_bitmask()` (`pmovmskb`).
#[inline(always)]
pub(crate) fn pack_mask64_u8x16<S: Simd>(
    simd: S,
    m0: mask8x16<S>,
    m1: mask8x16<S>,
    m2: mask8x16<S>,
    m3: mask8x16<S>,
) -> u64 {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        const WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let w = u8x16::from_slice(simd, &WEIGHTS);
        let p0 = m0.to_vector().bitcast::<u8x16<S>>() & w;
        let p1 = m1.to_vector().bitcast::<u8x16<S>>() & w;
        let p2 = m2.to_vector().bitcast::<u8x16<S>>() & w;
        let p3 = m3.to_vector().bitcast::<u8x16<S>>() & w;
        let t01 = p0.unzip_low(p1) + p0.unzip_high(p1);
        let t23 = p2.unzip_low(p3) + p2.unzip_high(p3);
        let t0123 = t01.unzip_low(t23) + t01.unzip_high(t23);
        let packed = t0123.unzip_low(t0123) + t0123.unzip_high(t0123);
        packed.bitcast::<u64x2<S>>()[0]
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    {
        let _ = simd;
        (m0.to_bitmask() & 0xFFFF)
            | ((m1.to_bitmask() & 0xFFFF) << 16)
            | ((m2.to_bitmask() & 0xFFFF) << 32)
            | ((m3.to_bitmask() & 0xFFFF) << 48)
    }
}

/// Load the `word_index`-th 64-bit little-endian word from a validity byte slice, zero-padding
/// trailing bytes on a partial final word (`word_index * 8 < validity_bytes.len()`).
///
/// Bits past `row_count` are NOT masked off; callers that intersect with a `start..end` range
/// mask (`end <= row_count`) do not need a separate `row_count` tail mask.
#[inline(always)]
pub(crate) fn validity_word_raw(validity_bytes: &[u8], word_index: usize) -> u64 {
    let byte_offset = word_index * 8;
    if let Some(chunk) = validity_bytes
        .get(byte_offset..)
        .and_then(|s| s.first_chunk::<8>())
    {
        u64::from_le_bytes(*chunk)
    } else {
        let mut tail_bytes = [0u8; 8];
        // Every block stores `ceil(row_count / 8)` validity bytes (`normalize_validity_at`,
        // `ValidatedLayout::parse`), so `byte_offset < validity_bytes.len()` for any in-range word.
        assert!(
            byte_offset < validity_bytes.len(),
            "validity_word_raw called with out-of-range word_index"
        );
        let available = (validity_bytes.len() - byte_offset).min(8);
        tail_bytes[..available]
            .copy_from_slice(&validity_bytes[byte_offset..byte_offset + available]);
        u64::from_le_bytes(tail_bytes)
    }
}

/// Return the `word_index`-th 64-bit validity word (`1` = valid, `0` = NULL or past `row_count`).
#[inline(always)]
pub(crate) fn validity_word(validity: Option<&[u8]>, word_index: usize, row_count: usize) -> u64 {
    let base_row = word_index * BITMAP_WORD_BITS;
    if base_row >= row_count {
        return 0;
    }
    let remaining = row_count - base_row;
    let mask = if remaining >= BITMAP_WORD_BITS {
        u64::MAX
    } else {
        word_tail_mask(remaining)
    };
    match validity {
        None => mask,
        Some(validity_bytes) => validity_word_raw(validity_bytes, word_index) & mask,
    }
}

/// Zero-copy `O(1)` view over a per-64-row block-folded validity section (`FLAG_FOLDED_VALIDITY`).
///
/// Wire layout for `num_rows > 0`, `G = ceil(num_rows / 64)` blocks, `SB = ceil(G / 32)` superblocks:
/// - `tags: [u8; ceil(G / 4)]` — 2-bit tag per 64-row block:
///   `0 = all_valid`, `1 = all_null`, `2 = mixed` (8B `u64` bitmap in `mixed_words`), `3 = forbidden`.
/// - `sb_ranks: [u32 LE; SB]` (omitted when `G <= 32`) — cumulative count of `mixed` blocks before
///   each 32-block superblock.
/// - `mixed_words: [u64 LE; M]` — one 64-bit LSB-first validity word per `mixed` block.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FoldedValidityView<'a> {
    tags: &'a [u8],
    sb_ranks: &'a [u8],
    mixed_words: &'a [u8],
    num_blocks: u32,
}

impl<'a> FoldedValidityView<'a> {
    /// Open in strict `O(1)` time, checking section framing and alignment without scanning blocks.
    #[inline]
    pub(crate) fn open_trusted(section: &'a [u8], num_rows: u32) -> Result<Self, FrseError> {
        if num_rows == 0 {
            return Err(FrseError::CorruptBlock {
                detail: "folded validity section forbidden for empty block",
            });
        }
        let num_blocks = (num_rows as usize).div_ceil(BITMAP_WORD_BITS);
        let tags_bytes = num_blocks.div_ceil(4);
        let sb_bytes = if num_blocks > 32 {
            num_blocks.div_ceil(32) * size_of::<u32>()
        } else {
            0
        };
        let header_len = tags_bytes + sb_bytes;
        if section.len() < header_len || !(section.len() - header_len).is_multiple_of(8) {
            return Err(FrseError::CorruptBlock {
                detail: "folded validity section length is invalid",
            });
        }
        Ok(Self {
            tags: &section[..tags_bytes],
            sb_ranks: &section[tags_bytes..header_len],
            mixed_words: &section[header_len..],
            num_blocks: narrow(num_blocks),
        })
    }

    /// Canonical `O(G)` validation for untrusted [`crate::FrsePage::open`].
    pub(crate) fn validate(section: &'a [u8], num_rows: u32) -> Result<Self, FrseError> {
        let view = Self::open_trusted(section, num_rows)?;
        let num_blocks = view.num_blocks as usize;
        let rem_tags = num_blocks & 3;
        if rem_tags != 0 && (view.tags[view.tags.len() - 1] >> (rem_tags * 2)) != 0 {
            return Err(FrseError::CorruptBlock {
                detail: "folded validity tags have non-zero trailing padding bits",
            });
        }
        let expected_mixed = view.mixed_words.len() / 8;
        let mut mixed_seen = 0usize;
        let mut total_valid = 0usize;
        let n = num_rows as usize;
        for g in 0..num_blocks {
            if num_blocks > 32 && (g & 31) == 0 {
                let sb = g >> 5;
                let rank = view.sb_rank(sb);
                if rank != mixed_seen {
                    return Err(FrseError::CorruptBlock {
                        detail: "folded validity superblock rank mismatch",
                    });
                }
            }
            let block_len = (n - g * BITMAP_WORD_BITS).min(BITMAP_WORD_BITS);
            let full_mask = word_tail_mask(block_len);
            let tag = view.block_tag(g);
            match tag {
                0 => total_valid += block_len,
                1 => {}
                2 => {
                    if mixed_seen >= expected_mixed {
                        return Err(FrseError::CorruptBlock {
                            detail: "folded validity mixed block count exceeds word array",
                        });
                    }
                    let word = view.mixed_word(mixed_seen);
                    mixed_seen += 1;
                    if (word & !full_mask) != 0 {
                        return Err(FrseError::CorruptBlock {
                            detail: "folded validity mixed word has non-zero trailing bits",
                        });
                    }
                    if word == 0 || word == full_mask {
                        return Err(FrseError::CorruptBlock {
                            detail: "folded validity mixed block must not be all-valid or all-null",
                        });
                    }
                    total_valid += word.count_ones() as usize;
                }
                _ => {
                    return Err(FrseError::CorruptBlock {
                        detail: "folded validity contains reserved tag 3",
                    });
                }
            }
        }
        if mixed_seen != expected_mixed {
            return Err(FrseError::CorruptBlock {
                detail: "folded validity mixed word array has trailing unused entries",
            });
        }
        if total_valid == 0 || total_valid == n {
            return Err(FrseError::CorruptBlock {
                detail: "folded validity must contain both valid and NULL rows",
            });
        }
        Ok(view)
    }

    #[inline(always)]
    fn block_tag(self, g: usize) -> u8 {
        (self.tags[g >> 2] >> ((g & 3) * 2)) & 3
    }

    #[inline(always)]
    fn sb_rank(self, sb: usize) -> usize {
        if self.sb_ranks.is_empty() {
            return 0;
        }
        let off = sb * 4;
        u32::from_le_bytes([
            self.sb_ranks[off],
            self.sb_ranks[off + 1],
            self.sb_ranks[off + 2],
            self.sb_ranks[off + 3],
        ]) as usize
    }

    #[inline(always)]
    fn mixed_word(self, rank: usize) -> u64 {
        let off = rank * 8;
        u64::from_le_bytes([
            self.mixed_words[off],
            self.mixed_words[off + 1],
            self.mixed_words[off + 2],
            self.mixed_words[off + 3],
            self.mixed_words[off + 4],
            self.mixed_words[off + 5],
            self.mixed_words[off + 6],
            self.mixed_words[off + 7],
        ])
    }

    /// Strict `O(1)` 64-bit validity word for an in-range block `word_index < num_blocks`.
    ///
    /// Bits past `row_count` on the final block may be `1` when `tag == 0`; callers intersect
    /// with a `start..end` range mask or use [`Self::word`].
    #[inline(always)]
    pub(crate) fn word_in_range(self, word_index: usize) -> u64 {
        match self.block_tag(word_index) {
            0 => u64::MAX,
            1 => 0,
            2 => {
                let sb = word_index >> 5;
                let lane = word_index & 31;
                let base = self.sb_rank(sb);
                let local_rank = if lane == 0 {
                    0
                } else {
                    let byte_off = sb * 8;
                    let tag_word = if let Some(chunk) =
                        self.tags.get(byte_off..).and_then(|s| s.first_chunk::<8>())
                    {
                        u64::from_le_bytes(*chunk)
                    } else {
                        let mut tmp = [0u8; 8];
                        let avail = self.tags.len() - byte_off;
                        tmp[..avail].copy_from_slice(&self.tags[byte_off..byte_off + avail]);
                        u64::from_le_bytes(tmp)
                    };
                    let lane_mask = (1u64 << (lane * 2)) - 1;
                    // Bit 1 of each 2-bit tag (`0xAAAA...`) is set iff `tag == 2` (`0b10`),
                    // since tag `3` is forbidden.
                    (tag_word & 0xAAAA_AAAA_AAAA_AAAA & lane_mask).count_ones() as usize
                };
                let rank = base + local_rank;
                // Validated pages guarantee `rank` is in bounds; debug-only on hot per-word
                // lookup, with a defensive `0` fallback for unvalidated `open_trusted` buffers.
                debug_assert!(
                    (rank + 1) * 8 <= self.mixed_words.len(),
                    "folded validity mixed_word rank out of bounds"
                );
                if (rank + 1) * 8 <= self.mixed_words.len() {
                    self.mixed_word(rank)
                } else {
                    0
                }
            }
            // Tag `3` is forbidden by validation; return 0 defensively on unvalidated buffers.
            _ => {
                debug_assert!(false, "folded validity tag 3 is reserved");
                0
            }
        }
    }

    #[inline(always)]
    pub(crate) fn word(self, word_index: usize, row_count: usize) -> u64 {
        let base_row = word_index * BITMAP_WORD_BITS;
        if base_row >= row_count {
            return 0;
        }
        let remaining = row_count - base_row;
        let mask = if remaining >= BITMAP_WORD_BITS {
            u64::MAX
        } else {
            word_tail_mask(remaining)
        };
        self.word_in_range(word_index) & mask
    }

    #[inline(always)]
    pub(crate) fn is_valid(self, row_idx: usize) -> bool {
        ((self.word_in_range(row_idx >> BITMAP_WORD_SHIFT) >> (row_idx & BITMAP_WORD_MASK)) & 1)
            != 0
    }

    /// Extract `count` LSB-first validity bits starting at `start_row` into `out` (clearing `out`
    /// first), returning the exact count of valid (`1`) bits.
    pub(crate) fn extract_range(self, start_row: usize, count: usize, out: &mut Vec<u8>) -> u64 {
        out.clear();
        if count == 0 {
            return 0;
        }
        let out_bytes = count.div_ceil(8);
        out.resize(out_bytes, 0);
        let bit_shift = start_row & BITMAP_WORD_MASK;
        let first_word = start_row >> BITMAP_WORD_SHIFT;
        let out_words = count.div_ceil(BITMAP_WORD_BITS);
        let mut valid_count = 0u64;
        let mut cur_word = self.word_in_range(first_word);
        for w in 0..out_words {
            let bits = (count - w * BITMAP_WORD_BITS).min(BITMAP_WORD_BITS);
            let mask = word_tail_mask(bits);
            let src_w = first_word + w;
            let next_word = if src_w + 1 < self.num_blocks as usize {
                self.word_in_range(src_w + 1)
            } else {
                0
            };
            let lo = cur_word >> bit_shift;
            let hi = if bit_shift != 0 {
                next_word << (BITMAP_WORD_BITS - bit_shift)
            } else {
                0
            };
            cur_word = next_word;
            let word = (lo | hi) & mask;
            valid_count += u64::from(word.count_ones());
            let bytes = word.to_le_bytes();
            let dst_off = w * 8;
            let take = (out_bytes - dst_off).min(8);
            out[dst_off..dst_off + take].copy_from_slice(&bytes[..take]);
        }
        valid_count
    }
}

/// Compute `(num_blocks, tags_bytes, sb_count, folded_len)` for a partial-NULL `bitmap`, returning
/// `None` if folded validity is not strictly smaller than `bitmap.len()`.
fn folded_validity_dims(bitmap: &[u8], num_rows: usize) -> Option<(usize, usize, usize, usize)> {
    if num_rows == 0 {
        return None;
    }
    let num_blocks = num_rows.div_ceil(BITMAP_WORD_BITS);
    let tags_bytes = num_blocks.div_ceil(4);
    let sb_count = if num_blocks > 32 {
        num_blocks.div_ceil(32)
    } else {
        0
    };
    let header_len = tags_bytes + sb_count * size_of::<u32>();
    if header_len >= bitmap.len() {
        return None;
    }
    let mut mixed_count = 0usize;
    for g in 0..num_blocks {
        let base_row = g * BITMAP_WORD_BITS;
        let bits = (num_rows - base_row).min(BITMAP_WORD_BITS);
        let mask = word_tail_mask(bits);
        let w = validity_word_raw(bitmap, g) & mask;
        if w != 0 && w != mask {
            mixed_count += 1;
        }
    }
    let folded_len = header_len + mixed_count * size_of::<u64>();
    (folded_len < bitmap.len()).then_some((num_blocks, tags_bytes, sb_count, folded_len))
}

/// Exact wire length of `[0] VALIDITY` for a partial-NULL `bitmap` of `num_rows`, accounting for
/// per-64-row block folding (`FLAG_FOLDED_VALIDITY`) when strictly smaller than `bitmap.len()`.
#[must_use]
pub(crate) fn encoded_validity_wire_len(bitmap: &[u8], num_rows: usize) -> usize {
    folded_validity_dims(bitmap, num_rows).map_or(bitmap.len(), |(_, _, _, len)| len)
}

/// Append a per-64-row block-folded validity buffer for `bitmap` onto `out` if and only if the
/// folded representation is strictly smaller than `bitmap.len()`.
///
/// Returns `true` iff folded validity was appended to `out`.
pub(crate) fn try_write_folded_validity(bitmap: &[u8], num_rows: usize, out: &mut Vec<u8>) -> bool {
    let Some((num_blocks, tags_bytes, sb_count, folded_len)) =
        folded_validity_dims(bitmap, num_rows)
    else {
        return false;
    };
    let base = out.len();
    out.resize(base + folded_len, 0);
    let sb_off = base + tags_bytes;
    let mut mixed_off = sb_off + sb_count * size_of::<u32>();
    let mut mixed_idx = 0u32;
    for g in 0..num_blocks {
        if sb_count > 0 && (g & 31) == 0 {
            let p = sb_off + (g >> 5) * size_of::<u32>();
            out[p..p + 4].copy_from_slice(&mixed_idx.to_le_bytes());
        }
        let base_row = g * BITMAP_WORD_BITS;
        let bits = (num_rows - base_row).min(BITMAP_WORD_BITS);
        let mask = word_tail_mask(bits);
        let w = validity_word_raw(bitmap, g) & mask;
        let tag = if w == mask {
            0u8
        } else if w == 0 {
            1u8
        } else {
            out[mixed_off..mixed_off + 8].copy_from_slice(&w.to_le_bytes());
            mixed_off += 8;
            mixed_idx += 1;
            2u8
        };
        out[base + (g >> 2)] |= tag << ((g & 3) * 2);
    }
    assert_eq!(
        mixed_off,
        base + folded_len,
        "folded validity mixed-word write offset must match folded_len"
    );
    true
}

/// Borrowed validity source shared across page views, decoders, and [`ActiveRows`].
#[derive(Debug, Clone, Copy)]
pub(crate) enum ValidityBits<'a> {
    AllValid,
    AllNull,
    Bitmap(&'a [u8]),
    Folded(FoldedValidityView<'a>),
}

impl ValidityBits<'_> {
    #[inline(always)]
    pub(crate) fn is_valid(self, row_idx: usize) -> bool {
        match self {
            Self::AllValid => true,
            Self::AllNull => false,
            Self::Bitmap(bitmap) => is_valid_bit(Some(bitmap), row_idx),
            Self::Folded(fv) => fv.is_valid(row_idx),
        }
    }

    #[inline(always)]
    pub(crate) fn word(self, word_index: usize, row_count: usize) -> u64 {
        match self {
            Self::AllValid => validity_word(None, word_index, row_count),
            Self::AllNull => 0,
            Self::Bitmap(bitmap) => validity_word(Some(bitmap), word_index, row_count),
            Self::Folded(fv) => fv.word(word_index, row_count),
        }
    }

    /// 64-bit validity word for an in-range group `word_index` (`word_index * 64 < end <= row_count`).
    ///
    /// Bits past `row_count` are NOT masked off; callers intersect with a `start..end` range mask.
    #[inline(always)]
    pub(crate) fn word_in_range(self, word_index: usize) -> u64 {
        match self {
            Self::AllValid => u64::MAX,
            Self::AllNull => 0,
            Self::Bitmap(bitmap) => validity_word_raw(bitmap, word_index),
            Self::Folded(fv) => fv.word_in_range(word_index),
        }
    }
}

/// Rows a filter may emit: enabled in an optional `selection_mask` (aligned to `0..(end - start)`),
/// inside `start..end`, and valid (non-null) under a [`ValidityBits`] source.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ActiveRows<'a> {
    selection_mask: Option<&'a [u64]>,
    validity: ValidityBits<'a>,
    row_count: u32,
    start: u32,
    end: u32,
}

/// 64-bit mask of rows in group `word_index` enabled by `start..end` and an optional
/// `0..(end - start)`-aligned `selection_mask` (ignoring NULL validity).
#[inline(always)]
pub(crate) fn selected_range_word(
    selection_mask: Option<&[u64]>,
    start: u32,
    end: u32,
    word_index: usize,
) -> u64 {
    let start_word = (start as usize) >> BITMAP_WORD_SHIFT;
    let end_word = (end as usize).div_ceil(BITMAP_WORD_BITS);
    let lo_mask = if word_index == start_word {
        u64::MAX << (start & (u64::BITS - 1))
    } else {
        u64::MAX
    };
    let end_rem = (end as usize) & BITMAP_WORD_MASK;
    let hi_mask = if word_index + 1 == end_word && end_rem != 0 {
        word_tail_mask(end_rem)
    } else {
        u64::MAX
    };
    let range_bits = lo_mask & hi_mask;
    let Some(mask_words) = selection_mask else {
        return range_bits;
    };
    let rel = word_index - start_word;
    let bit_shift = (start as usize) & BITMAP_WORD_MASK;
    if bit_shift == 0 {
        return range_bits & mask_words[rel];
    }
    let range_words = ((end - start) as usize).div_ceil(BITMAP_WORD_BITS);
    let lo = if rel < range_words {
        mask_words[rel] << bit_shift
    } else {
        0
    };
    let hi = if rel > 0 {
        mask_words[rel - 1] >> (BITMAP_WORD_BITS - bit_shift)
    } else {
        0
    };
    range_bits & (lo | hi)
}

impl<'a> ActiveRows<'a> {
    /// Validate a caller-supplied `selection_mask` against `range.len()` once, at the public
    /// filter boundary, so [`Self::word`] can index it directly.
    ///
    /// # Errors
    ///
    /// [`FrseError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(range.len() / 64)`
    /// words. Longer masks are accepted; words past `range.len()` are ignored.
    #[inline(always)]
    pub(crate) fn new(
        selection_mask: Option<&'a [u64]>,
        validity: ValidityBits<'a>,
        row_count: u32,
        range: std::ops::Range<u32>,
    ) -> Result<Self, FrseError> {
        debug_assert!(
            range.start <= range.end && range.end <= row_count,
            "ActiveRows range must already be validated against row_count"
        );
        let range_len = (range.end - range.start) as usize;
        let required_words = range_len.div_ceil(BITMAP_WORD_BITS);
        if selection_mask.is_some_and(|mask_words| mask_words.len() < required_words) {
            return Err(FrseError::BufferTooSmall {
                required: required_words as u64,
            });
        }
        Ok(Self {
            selection_mask,
            validity,
            row_count,
            start: range.start,
            end: range.end,
        })
    }

    /// 64-row group index range overlapping `start..end`.
    #[inline(always)]
    pub(crate) const fn group_range(self) -> std::ops::Range<usize> {
        let start_word = (self.start as usize) >> BITMAP_WORD_SHIFT;
        let end_word = (self.end as usize).div_ceil(BITMAP_WORD_BITS);
        start_word..end_word
    }

    /// The `word_index`-th 64-bit active mask word (`selection_mask & range & validity`) for any
    /// `word_index` in [`Self::group_range`].
    #[inline(always)]
    pub(crate) fn word(self, word_index: usize) -> u64 {
        let sel = selected_range_word(self.selection_mask, self.start, self.end, word_index);
        sel & self.validity.word_in_range(word_index)
    }

    /// True iff a selection mask, row range, or validity bitmap may exclude rows inside the
    /// scanned groups (otherwise every row in each group is active).
    #[inline(always)]
    pub(crate) const fn is_masked(self) -> bool {
        self.selection_mask.is_some()
            || !matches!(self.validity, ValidityBits::AllValid)
            || self.start != 0
            || self.end != self.row_count
    }
}

/// Validate and canonicalize a caller-supplied Arrow LSB-first validity bitmap starting at
/// `bit_offset` bits into `validity` for `row_count`.
///
/// Masks off any trailing bits past `row_count` and normalizes all-valid bitmaps
/// (`null_count == 0`) to `(None, 0)` so non-nullable and zero-null blocks pay zero wire or runtime
/// overhead.
pub(super) fn normalize_validity_at(
    validity: Option<&[u8]>,
    bit_offset: u64,
    row_count: u32,
) -> Result<(Option<Vec<u8>>, u32), FrseError> {
    let Some(raw) = validity else {
        return Ok((None, 0));
    };
    if row_count == 0 {
        return Ok((None, 0));
    }
    let byte_offset: usize = narrow(bit_offset >> BYTE_SHIFT);
    let bit_shift: usize = narrow(bit_offset & BYTE_BIT_MASK as u64);
    if bit_shift == 0 {
        let Some(aligned) = raw.get(byte_offset..) else {
            return Err(FrseError::InvalidInput {
                detail: "validity bitmap shorter than bit_offset + ceil(num_rows / 8)",
            });
        };
        return normalize_validity(Some(aligned), row_count);
    }
    let Some(end_bit) = bit_offset.checked_add(u64::from(row_count)) else {
        return Err(FrseError::InvalidInput {
            detail: "validity bitmap bit_offset overflow",
        });
    };
    let required_raw_bytes: usize = narrow(end_bit.div_ceil(8));
    if raw.len() < required_raw_bytes {
        return Err(FrseError::InvalidInput {
            detail: "validity bitmap shorter than bit_offset + ceil(num_rows / 8)",
        });
    }
    let mut out = Vec::new();
    let valid_count = extract_validity_range(raw, narrow(bit_offset), row_count as usize, &mut out);
    let null_count = row_count - narrow::<u32, _>(valid_count);
    if null_count == 0 {
        return Ok((None, 0));
    }
    Ok((Some(out), null_count))
}

fn popcount_bytes(bytes: &[u8]) -> u64 {
    let mut ones = 0u64;
    let (words, remainder) = bytes.as_chunks::<8>();
    for &word in words {
        ones += u64::from(u64::from_le_bytes(word).count_ones());
    }
    for &byte in remainder {
        ones += u64::from(byte.count_ones());
    }
    ones
}

/// Extract `count` LSB-first validity bits from `src` starting at `bit_offset` into `out`
/// (clearing `out` first and masking trailing bits past `count`), returning the exact count of
/// set (`1`) bits in a single pass.
///
/// Caller must guarantee `bit_offset + count <= src.len() * 8`.
pub(crate) fn extract_validity_range(
    src: &[u8],
    bit_offset: usize,
    count: usize,
    out: &mut Vec<u8>,
) -> u64 {
    out.clear();
    if count == 0 {
        return 0;
    }
    assert!(
        bit_offset
            .checked_add(count)
            .is_some_and(|end_bit| end_bit.div_ceil(8) <= src.len()),
        "extract_validity_range out of bounds: bit_offset={bit_offset}, count={count}, src_bytes={}",
        src.len()
    );
    let out_bytes_len = count.div_ceil(8);
    let byte_offset = bit_offset >> BYTE_SHIFT;
    let bit_shift = bit_offset & BYTE_BIT_MASK;
    let tail_bits = count & BYTE_BIT_MASK;
    let tail_mask = if tail_bits != 0 {
        (1u8 << tail_bits) - 1
    } else {
        u8::MAX
    };
    let full_bytes = out_bytes_len - 1;
    out.resize(out_bytes_len, 0);
    if bit_shift == 0 {
        out.copy_from_slice(&src[byte_offset..byte_offset + out_bytes_len]);
        out[full_bytes] &= tail_mask;
        return popcount_bytes(out);
    }
    let mut valid_count = 0u64;
    let word_hi_shift = BITMAP_WORD_BITS - bit_shift;
    let byte_hi_shift = 8 - bit_shift;
    let mut dst_byte_offset = 0usize;
    while dst_byte_offset + 8 <= full_bytes && byte_offset + dst_byte_offset + 9 <= src.len() {
        let src_byte_offset = byte_offset + dst_byte_offset;
        let lo = u64::from_le_bytes(
            *src[src_byte_offset..]
                .first_chunk::<8>()
                .expect("src_byte_offset + 9 <= src.len() guarantees an 8-byte chunk"),
        );
        let hi = u64::from(src[src_byte_offset + 8]);
        let word = (lo >> bit_shift) | (hi << word_hi_shift);
        valid_count += u64::from(word.count_ones());
        out[dst_byte_offset..dst_byte_offset + 8].copy_from_slice(&word.to_le_bytes());
        dst_byte_offset += 8;
    }
    while dst_byte_offset < full_bytes {
        let src_byte_offset = byte_offset + dst_byte_offset;
        let lo = src[src_byte_offset] >> bit_shift;
        // Final source byte may have no successor when all remaining bits sit within `src[src_byte_offset]`.
        let hi = src
            .get(src_byte_offset + 1)
            .map_or(0, |&b| b << byte_hi_shift);
        let byte = lo | hi;
        valid_count += u64::from(byte.count_ones());
        out[dst_byte_offset] = byte;
        dst_byte_offset += 1;
    }
    let last_src_byte_offset = byte_offset + full_bytes;
    let last_lo = src[last_src_byte_offset] >> bit_shift;
    // The final partial byte may sit wholly within `src[last_src_byte_offset]` with no successor byte in `src`.
    let last_hi = src
        .get(last_src_byte_offset + 1)
        .map_or(0, |&b| b << byte_hi_shift);
    let last_byte = (last_lo | last_hi) & tail_mask;
    valid_count += u64::from(last_byte.count_ones());
    out[full_bytes] = last_byte;
    valid_count
}

/// Count `NULL` (`0`) bits in a validity bitmap of at least `ceil(row_count / 8)` bytes,
/// masking off any trailing padding bits past `row_count`, using word-wise `u64` popcount.
#[inline]
fn count_null_bits(validity: &[u8], row_count: u32) -> u32 {
    if row_count == 0 {
        return 0;
    }
    let required_bytes = (row_count as usize).div_ceil(8);
    assert!(
        validity.len() >= required_bytes,
        "count_null_bits requires at least ceil(row_count / 8) bytes"
    );
    let tail_bits = (row_count as usize) & BYTE_BIT_MASK;
    let tail_mask = if tail_bits != 0 {
        (1u8 << tail_bits) - 1
    } else {
        u8::MAX
    };
    let slice = &validity[..required_bytes];
    let (full_bytes, last_byte) = (
        &slice[..required_bytes - 1],
        slice[required_bytes - 1] & tail_mask,
    );
    let (words, remainder) = full_bytes.as_chunks::<8>();
    let mut valid_count = 0u64;
    for &word in words {
        valid_count += u64::from(u64::from_le_bytes(word).count_ones());
    }
    for &byte in remainder {
        valid_count += u64::from(byte.count_ones());
    }
    valid_count += u64::from(last_byte.count_ones());
    assert!(
        valid_count <= u64::from(row_count),
        "bits past row_count were masked off above"
    );
    row_count - narrow::<u32, _>(valid_count)
}

/// Validate and canonicalize a caller-supplied Arrow LSB-first validity bitmap for `row_count`.
///
/// Masks off any trailing bits past `row_count` and normalizes all-valid bitmaps
/// (`null_count == 0`) to `(None, 0)` so non-nullable and zero-null blocks pay zero wire or runtime
/// overhead.
fn normalize_validity(
    validity: Option<&[u8]>,
    row_count: u32,
) -> Result<(Option<Vec<u8>>, u32), FrseError> {
    let Some(raw) = validity else {
        return Ok((None, 0));
    };
    if row_count == 0 {
        return Ok((None, 0));
    }
    let required_bytes = (row_count as usize).div_ceil(8);
    if raw.len() < required_bytes {
        return Err(FrseError::InvalidInput {
            detail: "validity bitmap shorter than ceil(num_rows / 8)",
        });
    }
    let tail_bits = (row_count as usize) & BYTE_BIT_MASK;
    let tail_mask = if tail_bits != 0 {
        (1u8 << tail_bits) - 1
    } else {
        u8::MAX
    };
    let slice = &raw[..required_bytes];
    // Popcount word-wise before allocating so all-valid bitmaps return `(None, 0)` with zero heap
    // allocation.
    let null_count = count_null_bits(slice, row_count);
    if null_count == 0 {
        return Ok((None, 0));
    }
    let mut bytes = slice.to_vec();
    bytes[required_bytes - 1] &= tail_mask;
    Ok((Some(bytes), null_count))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_bitmap(bits: &[bool]) -> Vec<u8> {
        let mut out = vec![0u8; bits.len().div_ceil(8)];
        for (i, &v) in bits.iter().enumerate() {
            if v {
                out[i >> 3] |= 1u8 << (i & 7);
            }
        }
        out
    }

    #[test]
    fn normalize_validity_at_handles_aligned_unaligned_and_short_buffers() {
        let mut bits = vec![true; 96];
        for i in [0, 3, 11, 45, 79, 95] {
            bits[i] = false;
        }
        let raw = build_bitmap(&bits);

        // Unaligned mixed slices match expected shifted bitmaps and null counts.
        for (bit_offset, row_count) in [(0u64, 96u32), (3, 1), (3, 8), (3, 9), (5, 75), (8, 88)] {
            let start = usize::try_from(bit_offset).expect("fits");
            let exp = &bits[start..start + row_count as usize];
            let exp_nulls = u32::try_from(exp.iter().filter(|&&b| !b).count()).expect("fits");
            let (norm, nulls) =
                normalize_validity_at(Some(&raw), bit_offset, row_count).expect("valid slice");
            assert_eq!(nulls, exp_nulls);
            if exp_nulls == 0 {
                assert!(norm.is_none());
            } else {
                assert_eq!(norm.expect("has nulls"), build_bitmap(exp));
            }
        }

        // Unaligned all-valid slice normalizes to `(None, 0)` even with nulls outside the window.
        assert_eq!(
            normalize_validity_at(Some(&raw), 12, 33).expect("all valid"),
            (None, 0)
        );

        // Short buffer and offset overflow return `InvalidInput`.
        assert!(matches!(
            normalize_validity_at(Some(&raw[..2]), 3, 14),
            Err(FrseError::InvalidInput { .. })
        ));
        assert!(matches!(
            normalize_validity_at(Some(&raw), u64::MAX, 1),
            Err(FrseError::InvalidInput { .. })
        ));
    }

    #[test]
    fn normalize_validity_at_u64_word_shifts_all_bit_offsets_and_boundaries() {
        let total_bits = 300usize;
        let bits: Vec<bool> = (0..total_bits)
            .map(|i| !(i % 7 == 0 || i % 29 == 3 || i == 1 || i == 299))
            .collect();
        let raw = build_bitmap(&bits);

        let lengths = [
            1u32, 2, 7, 8, 9, 15, 16, 17, 63, 64, 65, 71, 72, 73, 127, 128, 129, 192, 256, 260,
        ];
        for bit_offset in 0u64..16 {
            for &row_count in &lengths {
                let start = usize::try_from(bit_offset).expect("fits");
                let end = start + row_count as usize;
                let exp = &bits[start..end];
                let exp_nulls = u32::try_from(exp.iter().filter(|&&b| !b).count()).expect("fits");
                // Pass the exact minimal prefix of `raw` required for `[bit_offset..end]` to test
                // tight buffer boundaries (no slack trailing bytes).
                let req_bytes = end.div_ceil(8);
                let (norm, nulls) =
                    normalize_validity_at(Some(&raw[..req_bytes]), bit_offset, row_count)
                        .expect("minimal valid slice");
                assert_eq!(nulls, exp_nulls, "bit_offset={bit_offset}, len={row_count}");
                if exp_nulls == 0 {
                    assert!(norm.is_none());
                } else {
                    assert_eq!(
                        norm.expect("has nulls"),
                        build_bitmap(exp),
                        "bit_offset={bit_offset}, len={row_count}"
                    );
                }
                // One byte shorter must be rejected with `InvalidInput`.
                assert!(matches!(
                    normalize_validity_at(Some(&raw[..req_bytes - 1]), bit_offset, row_count),
                    Err(FrseError::InvalidInput { .. })
                ));
            }
        }

        // All-valid across multiple u64 words with unaligned offsets normalizes to `(None, 0)`.
        let all_true = vec![0xFFu8; 32];
        for bit_offset in 1u64..8 {
            for row_count in [1u32, 64, 65, 128, 129, 200] {
                assert_eq!(
                    normalize_validity_at(Some(&all_true), bit_offset, row_count).expect("valid"),
                    (None, 0)
                );
            }
        }
    }

    #[test]
    fn pack_mask64_u8x16_matches_scalar_bits() {
        use fearless_simd::{Level, dispatch, prelude::*, u8x16};

        let check = |expected: u64| {
            let mut bytes = [0u8; 64];
            for (i, b) in bytes.iter_mut().enumerate() {
                *b = u8::from(((expected >> i) & 1) != 0);
            }
            let got = dispatch!(Level::new(), simd => {
                let one = u8x16::splat(simd, 1);
                let m0 = u8x16::from_slice(simd, &bytes[0..16]).simd_eq(one);
                let m1 = u8x16::from_slice(simd, &bytes[16..32]).simd_eq(one);
                let m2 = u8x16::from_slice(simd, &bytes[32..48]).simd_eq(one);
                let m3 = u8x16::from_slice(simd, &bytes[48..64]).simd_eq(one);
                pack_mask64_u8x16(simd, m0, m1, m2, m3)
            });
            assert_eq!(got, expected, "expected={expected:#018x}, got={got:#018x}");
        };

        check(0);
        check(u64::MAX);
        check(0x5555_5555_5555_5555);
        check(0xAAAA_AAAA_AAAA_AAAA);
        check(0x0123_4567_89AB_CDEF);
        check(0xFEDC_BA98_7654_3210);
        for bit in 0..64u32 {
            check(1u64 << bit);
            check(!(1u64 << bit));
        }
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..256 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            check(x);
        }
    }

    #[test]
    fn folded_validity_rejects_u32_max_row_count_without_overflow_or_alloc() {
        assert!(FoldedValidityView::validate(&[], u32::MAX).is_err());
        assert!(FoldedValidityView::validate(&[0u8; 32], u32::MAX).is_err());
        assert!(FoldedValidityView::open_trusted(&[0u8; 32], u32::MAX).is_err());
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(10)]
    fn folded_validity_validate_never_panics_and_word_safe() {
        let bytes: [u8; 16] = kani::any();
        let len: usize = kani::any();
        let num_rows: u32 = kani::any();
        kani::assume(len <= bytes.len());
        kani::assume(num_rows <= 64);
        if let Ok(view) = FoldedValidityView::validate(&bytes[..len], num_rows) {
            let w = view.word(0, num_rows as usize);
            let r: usize = kani::any();
            kani::assume(r < num_rows as usize);
            assert_eq!(view.is_valid(r), ((w >> r) & 1) != 0);
        }
    }
}
