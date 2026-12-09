//! Stage 1 `WholeDictionary` vectorized bitmap filters (64-row mini-block ID matching and hit
//! broadcasting).

use std::ops::Range;

use crate::block::{AnchorTable, LazyAnchorTable, Sorted};
use fearless_simd::{Level, Simd, dispatch, prelude::*, u8x16};

use crate::codecs::mini_block::{
    GroupKind, MINI_BLOCK_ROWS, MiniBlockIds, dispatch_u8_width, group_row_count,
};
use crate::util::bitmap::{ActiveRows, word_tail_mask};
use crate::util::bytes::SimdSubstringScanner;
use crate::util::narrow;
use crate::util::scratch::with_query_scratch;

/// Maximum active lanes in a `GroupKind::Packed` 64-row group to probe via direct lane reads
/// instead of unpacking all 64 IDs.
const PACKED_GROUP_SPARSE_LANES_MAX: u32 = 8;

/// True when `active_rows` is masked and sparse enough (`active_count <= anchor_count / 2`) that
/// evaluating the predicate directly on active rows beats scanning all `anchor_count` dictionary
/// entries and broadcasting.
#[inline]
fn use_sparse_whole_dictionary_rows(active_rows: ActiveRows<'_>, anchor_count: usize) -> bool {
    active_rows.is_masked() && active_rows.count_ones_up_to(anchor_count / 2).is_some()
}

/// Active-row lanes of 64-row group `group_index`, which holds `count` rows: every row when no
/// selection mask or validity bitmap applies, else the mask word, with `None` for a group that has
/// no active row (so the caller skips it).
#[inline(always)]
fn group_active_bits(active_rows: ActiveRows<'_>, group_index: usize, count: usize) -> Option<u64> {
    if !active_rows.is_masked() {
        return Some(word_tail_mask(count));
    }
    let active = active_rows.word(group_index);
    (active != 0).then_some(active)
}

/// Per-group ID matcher shared by equality, range, and broadcast `WholeDictionary` filters.
trait WholeDictionaryMatcher {
    /// When `true` (single-ID equality), a matching `Sparse::base_id` guarantees no exception can
    /// match (by the canonical sparse invariant), so exception lanes are not scanned.
    const BASE_MATCH_EXCLUDES_EXCEPTIONS: bool = false;

    /// When `true`, masked `GroupKind::Packed` groups with at most
    /// [`PACKED_GROUP_SPARSE_LANES_MAX`] active lanes probe individual lanes instead of unpacking
    /// the group. Disabled for `bit_width == 1`, where a single 64-bit load beats probing.
    const USE_SPARSE_LANE_PROBE: bool = true;

    fn matches_id(&self, id: u32) -> bool;

    /// Match a `GroupKind::Packed` group of `count` rows, returning a 64-bit lane mask (need not
    /// be pre-masked by `active_bits`).
    fn match_packed(
        &self,
        ids: &MiniBlockIds,
        group_index: usize,
        count: usize,
        group_ids: &mut [u32; MINI_BLOCK_ROWS],
    ) -> u64;

    /// Match the `exception_mask` lanes of a `GroupKind::Sparse` group. Only called when
    /// `(active_bits & exception_mask) != 0` (and for `BASE_MATCH_EXCLUDES_EXCEPTIONS`, only when
    /// `base_id` did not match).
    fn match_sparse_exceptions(
        &self,
        ids: &MiniBlockIds,
        group_index: usize,
        exception_mask: u64,
        group_ids: &mut [u32; MINI_BLOCK_ROWS],
    ) -> u64;
}

/// Unified 64-row mini-block scanner shared by equality, range, and broadcast filters.
#[inline(always)]
fn scan_whole_dictionary_groups<M: WholeDictionaryMatcher>(
    ids: &MiniBlockIds,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
    matcher: &M,
) {
    let row_count = active_rows.row_count();
    let is_masked = active_rows.is_masked();
    let mut group_ids = [0u32; MINI_BLOCK_ROWS];
    for (group_index, out_word) in output_bitmap.iter_mut().enumerate().take(ids.group_count()) {
        let count = group_row_count(row_count, group_index);
        let Some(active_bits) = group_active_bits(active_rows, group_index, count) else {
            continue;
        };
        match ids.group_kind(group_index) {
            GroupKind::Constant(constant_id) => {
                if matcher.matches_id(constant_id) {
                    *out_word = active_bits;
                }
            }
            GroupKind::Sparse {
                base_id,
                exception_mask,
            } => {
                let base_matches = matcher.matches_id(base_id);
                if base_matches && M::BASE_MATCH_EXCLUDES_EXCEPTIONS {
                    // Canonical invariant guarantees no exception equals `base_id`.
                    *out_word = active_bits & !exception_mask;
                    continue;
                }
                let mut bits = if base_matches { !exception_mask } else { 0 };
                if (active_bits & exception_mask) != 0 {
                    bits |= matcher.match_sparse_exceptions(
                        ids,
                        group_index,
                        exception_mask,
                        &mut group_ids,
                    );
                }
                *out_word = bits & active_bits;
            }
            GroupKind::Packed => {
                if M::USE_SPARSE_LANE_PROBE
                    && is_masked
                    && active_bits.count_ones() <= PACKED_GROUP_SPARSE_LANES_MAX
                {
                    let mut mask = active_bits;
                    let mut bits = 0u64;
                    while mask != 0 {
                        let lane = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        if matcher.matches_id(ids.read_packed_lane(group_index, lane)) {
                            bits |= 1u64 << lane;
                        }
                    }
                    *out_word = bits;
                } else {
                    *out_word =
                        matcher.match_packed(ids, group_index, count, &mut group_ids) & active_bits;
                }
            }
        }
    }
}

/// Evaluate a 16-lane SIMD predicate across all four 16-byte chunks of a full 64-row packed `u8`
/// group, combining the four 16-bit bitmasks into a single 64-bit mask.
#[inline(always)]
fn packed_u8_group_simd_mask<S: Simd>(
    simd: S,
    group_bytes: &[u8],
    chunk_mask: impl Fn(u8x16<S>) -> u64,
) -> u64 {
    let mask0 = chunk_mask(u8x16::from_slice(simd, &group_bytes[0..16])) & 0xFFFF;
    let mask1 = chunk_mask(u8x16::from_slice(simd, &group_bytes[16..32])) & 0xFFFF;
    let mask2 = chunk_mask(u8x16::from_slice(simd, &group_bytes[32..48])) & 0xFFFF;
    let mask3 = chunk_mask(u8x16::from_slice(simd, &group_bytes[48..64])) & 0xFFFF;
    mask0 | (mask1 << 16) | (mask2 << 32) | (mask3 << 48)
}

#[inline(always)]
fn match_u8_packed_scalar<const WIDTH: usize>(
    ids: &MiniBlockIds,
    group_index: usize,
    count: usize,
    pred: impl Fn(u8) -> bool,
) -> u64 {
    let mut buf = [0u8; MINI_BLOCK_ROWS];
    let group_bytes: &[u8] = if WIDTH == 8 {
        ids.packed_u8_group(group_index, count)
    } else {
        ids.unpack_group_u8_const::<WIDTH>(group_index, count, &mut buf);
        &buf[..count]
    };
    let mut bits = 0u64;
    for (lane, &byte) in group_bytes.iter().enumerate() {
        if pred(byte) {
            bits |= 1u64 << lane;
        }
    }
    bits
}

#[inline(always)]
fn match_u8_exceptions<const WIDTH: usize>(
    ids: &MiniBlockIds,
    group_index: usize,
    exception_mask: u64,
    pred: impl Fn(u8) -> bool,
) -> u64 {
    let exception_count = exception_mask.count_ones() as usize;
    let mut buf = [0u8; MINI_BLOCK_ROWS];
    let exception_bytes: &[u8] = if WIDTH == 8 {
        ids.packed_u8_group(group_index, exception_count)
    } else {
        ids.unpack_group_u8_const::<WIDTH>(group_index, exception_count, &mut buf);
        &buf[..exception_count]
    };
    let mut bits = 0u64;
    let mut mask = exception_mask;
    let mut exception_index = 0usize;
    while mask != 0 {
        let lane = mask.trailing_zeros() as usize;
        if pred(exception_bytes[exception_index]) {
            bits |= 1u64 << lane;
        }
        exception_index += 1;
        mask &= mask - 1;
    }
    bits
}

#[inline(always)]
fn match_wide_packed(
    ids: &MiniBlockIds,
    group_index: usize,
    count: usize,
    group_ids: &mut [u32; MINI_BLOCK_ROWS],
    pred: impl Fn(u32) -> bool,
) -> u64 {
    ids.unpack_group(group_index, count, group_ids);
    let mut bits = 0u64;
    for (lane, &anchor_id) in group_ids.iter().take(count).enumerate() {
        if pred(anchor_id) {
            bits |= 1u64 << lane;
        }
    }
    bits
}

#[inline(always)]
fn match_wide_exceptions(
    ids: &MiniBlockIds,
    group_index: usize,
    exception_mask: u64,
    group_ids: &mut [u32; MINI_BLOCK_ROWS],
    pred: impl Fn(u32) -> bool,
) -> u64 {
    let exception_count = exception_mask.count_ones() as usize;
    ids.unpack_sparse_exceptions(group_index, exception_count, group_ids);
    let mut bits = 0u64;
    let mut mask = exception_mask;
    let mut exception_index = 0usize;
    while mask != 0 {
        let lane = mask.trailing_zeros() as usize;
        if pred(group_ids[exception_index]) {
            bits |= 1u64 << lane;
        }
        exception_index += 1;
        mask &= mask - 1;
    }
    bits
}

/// 1-bit `WholeDictionary` matcher: each 64-row packed group is one `u64` word (`!word` for id 0,
/// `word` for id 1), with zero unpacking.
struct Bit1Matcher {
    target_id: u32,
    match_one: bool,
}

impl WholeDictionaryMatcher for Bit1Matcher {
    const BASE_MATCH_EXCLUDES_EXCEPTIONS: bool = true;
    const USE_SPARSE_LANE_PROBE: bool = false;

    #[inline(always)]
    fn matches_id(&self, id: u32) -> bool {
        id == self.target_id
    }

    #[inline(always)]
    fn match_packed(
        &self,
        ids: &MiniBlockIds,
        group_index: usize,
        _count: usize,
        _group_ids: &mut [u32; MINI_BLOCK_ROWS],
    ) -> u64 {
        let word = ids.packed_u1_word(group_index);
        if self.match_one { word } else { !word }
    }

    #[inline(always)]
    fn match_sparse_exceptions(
        &self,
        ids: &MiniBlockIds,
        group_index: usize,
        exception_mask: u64,
        group_ids: &mut [u32; MINI_BLOCK_ROWS],
    ) -> u64 {
        match_wide_exceptions(ids, group_index, exception_mask, group_ids, |id| {
            id == self.target_id
        })
    }
}

#[inline]
fn scan_bit1_whole_dictionary(
    ids: &MiniBlockIds,
    match_zero: bool,
    match_one: bool,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    match (match_zero, match_one) {
        (false, false) => {}
        (true, true) => active_rows.fill(output_bitmap),
        (false, true) => scan_whole_dictionary_groups(
            ids,
            active_rows,
            output_bitmap,
            &Bit1Matcher {
                target_id: 1,
                match_one: true,
            },
        ),
        (true, false) => scan_whole_dictionary_groups(
            ids,
            active_rows,
            output_bitmap,
            &Bit1Matcher {
                target_id: 0,
                match_one: false,
            },
        ),
    }
}

struct EqU8Matcher<S: Simd, const WIDTH: usize> {
    simd: S,
    target_id: u32,
    target_u8: u8,
    target_vec: u8x16<S>,
}

impl<S: Simd, const WIDTH: usize> WholeDictionaryMatcher for EqU8Matcher<S, WIDTH> {
    const BASE_MATCH_EXCLUDES_EXCEPTIONS: bool = true;

    #[inline(always)]
    fn matches_id(&self, id: u32) -> bool {
        id == self.target_id
    }

    #[inline(always)]
    fn match_packed(
        &self,
        ids: &MiniBlockIds,
        group_index: usize,
        count: usize,
        _group_ids: &mut [u32; MINI_BLOCK_ROWS],
    ) -> u64 {
        if WIDTH == 8 {
            if count == MINI_BLOCK_ROWS {
                let group_bytes = ids.packed_u8_group(group_index, MINI_BLOCK_ROWS);
                packed_u8_group_simd_mask(self.simd, group_bytes, |chunk| {
                    chunk.simd_eq(self.target_vec).to_bitmask()
                })
            } else {
                match_u8_packed_scalar::<8>(ids, group_index, count, |byte| byte == self.target_u8)
            }
        } else {
            let mut buf = [0u8; MINI_BLOCK_ROWS];
            ids.unpack_group_u8_const::<WIDTH>(group_index, count, &mut buf);
            packed_u8_group_simd_mask(self.simd, &buf, |chunk| {
                chunk.simd_eq(self.target_vec).to_bitmask()
            })
        }
    }

    #[inline(always)]
    fn match_sparse_exceptions(
        &self,
        ids: &MiniBlockIds,
        group_index: usize,
        exception_mask: u64,
        _group_ids: &mut [u32; MINI_BLOCK_ROWS],
    ) -> u64 {
        match_u8_exceptions::<WIDTH>(ids, group_index, exception_mask, |byte| {
            byte == self.target_u8
        })
    }
}

struct EqWideMatcher {
    target_id: u32,
}

impl WholeDictionaryMatcher for EqWideMatcher {
    const BASE_MATCH_EXCLUDES_EXCEPTIONS: bool = true;

    #[inline(always)]
    fn matches_id(&self, id: u32) -> bool {
        id == self.target_id
    }

    #[inline(always)]
    fn match_packed(
        &self,
        ids: &MiniBlockIds,
        group_index: usize,
        count: usize,
        group_ids: &mut [u32; MINI_BLOCK_ROWS],
    ) -> u64 {
        match_wide_packed(ids, group_index, count, group_ids, |id| {
            id == self.target_id
        })
    }

    #[inline(always)]
    fn match_sparse_exceptions(
        &self,
        ids: &MiniBlockIds,
        group_index: usize,
        exception_mask: u64,
        group_ids: &mut [u32; MINI_BLOCK_ROWS],
    ) -> u64 {
        match_wide_exceptions(ids, group_index, exception_mask, group_ids, |id| {
            id == self.target_id
        })
    }
}

struct RangeU8Matcher<S: Simd, const WIDTH: usize> {
    simd: S,
    low: u32,
    high: u32,
    low_u8: u8,
    high_inclusive_u8: u8,
    low_vec: u8x16<S>,
    span_vec: u8x16<S>,
}

impl<S: Simd, const WIDTH: usize> WholeDictionaryMatcher for RangeU8Matcher<S, WIDTH> {
    #[inline(always)]
    fn matches_id(&self, id: u32) -> bool {
        id >= self.low && id < self.high
    }

    #[inline(always)]
    fn match_packed(
        &self,
        ids: &MiniBlockIds,
        group_index: usize,
        count: usize,
        _group_ids: &mut [u32; MINI_BLOCK_ROWS],
    ) -> u64 {
        if WIDTH == 8 {
            if count == MINI_BLOCK_ROWS {
                let group_bytes = ids.packed_u8_group(group_index, MINI_BLOCK_ROWS);
                packed_u8_group_simd_mask(self.simd, group_bytes, |chunk| {
                    (chunk - self.low_vec).simd_le(self.span_vec).to_bitmask()
                })
            } else {
                match_u8_packed_scalar::<8>(ids, group_index, count, |byte| {
                    byte >= self.low_u8 && byte <= self.high_inclusive_u8
                })
            }
        } else {
            let mut buf = [0u8; MINI_BLOCK_ROWS];
            ids.unpack_group_u8_const::<WIDTH>(group_index, count, &mut buf);
            packed_u8_group_simd_mask(self.simd, &buf, |chunk| {
                (chunk - self.low_vec).simd_le(self.span_vec).to_bitmask()
            })
        }
    }

    #[inline(always)]
    fn match_sparse_exceptions(
        &self,
        ids: &MiniBlockIds,
        group_index: usize,
        exception_mask: u64,
        _group_ids: &mut [u32; MINI_BLOCK_ROWS],
    ) -> u64 {
        match_u8_exceptions::<WIDTH>(ids, group_index, exception_mask, |byte| {
            byte >= self.low_u8 && byte <= self.high_inclusive_u8
        })
    }
}

struct RangeWideMatcher {
    low: u32,
    high: u32,
}

impl WholeDictionaryMatcher for RangeWideMatcher {
    #[inline(always)]
    fn matches_id(&self, id: u32) -> bool {
        id >= self.low && id < self.high
    }

    #[inline(always)]
    fn match_packed(
        &self,
        ids: &MiniBlockIds,
        group_index: usize,
        count: usize,
        group_ids: &mut [u32; MINI_BLOCK_ROWS],
    ) -> u64 {
        match_wide_packed(ids, group_index, count, group_ids, |id| {
            id >= self.low && id < self.high
        })
    }

    #[inline(always)]
    fn match_sparse_exceptions(
        &self,
        ids: &MiniBlockIds,
        group_index: usize,
        exception_mask: u64,
        group_ids: &mut [u32; MINI_BLOCK_ROWS],
    ) -> u64 {
        match_wide_exceptions(ids, group_index, exception_mask, group_ids, |id| {
            id >= self.low && id < self.high
        })
    }
}

/// SIMD `u8x16::swizzle_dyn` LUT broadcast matcher for `bit_width` in `2..=8`:
/// - `WIDTH <= 4` (<= 16 anchors): direct 16-byte `0xFF`/`0x00` table lookup (1 `swizzle_dyn`).
/// - `WIDTH in 5..=7` (<= 128 anchors): 128-bit bitmap in `lut_lo` (2 `swizzle_dyn`).
/// - `WIDTH == 8` (<= 256 anchors): 256-bit bitmap in `(lut_lo, lut_hi)` (3 `swizzle_dyn` + select).
struct BroadcastU8Matcher<'a, S: Simd, const WIDTH: usize> {
    simd: S,
    anchor_matches: &'a [bool],
    lut_lo: u8x16<S>,
    lut_hi: u8x16<S>,
    bit_lut: u8x16<S>,
    mask_7: u8x16<S>,
    mask_7f: u8x16<S>,
    hi_bit: u8x16<S>,
    zero: u8x16<S>,
}

impl<'a, S: Simd, const WIDTH: usize> BroadcastU8Matcher<'a, S, WIDTH> {
    #[inline]
    fn new(simd: S, anchor_matches: &'a [bool]) -> Self {
        let mut lut_lo_bytes = [0u8; 16];
        let mut lut_hi_bytes = [0u8; 16];
        if WIDTH <= 4 {
            for (slot, &matched) in lut_lo_bytes.iter_mut().zip(anchor_matches.iter()) {
                *slot = if matched { 0xFF } else { 0x00 };
            }
        } else {
            for (id, &matched) in anchor_matches.iter().enumerate() {
                if matched {
                    let byte_idx = (id >> 3) & 0x0F;
                    let bit = 1u8 << (id & 7);
                    if id < 128 {
                        lut_lo_bytes[byte_idx] |= bit;
                    } else {
                        lut_hi_bytes[byte_idx] |= bit;
                    }
                }
            }
        }
        let bit_lut_bytes: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 0, 0, 0, 0, 0, 0, 0, 0];
        Self {
            simd,
            anchor_matches,
            lut_lo: u8x16::from_slice(simd, &lut_lo_bytes),
            lut_hi: u8x16::from_slice(simd, &lut_hi_bytes),
            bit_lut: u8x16::from_slice(simd, &bit_lut_bytes),
            mask_7: u8x16::splat(simd, 7),
            mask_7f: u8x16::splat(simd, 0x7F),
            hi_bit: u8x16::splat(simd, 0x80),
            zero: u8x16::splat(simd, 0),
        }
    }

    #[inline(always)]
    fn match_chunk(&self, chunk: u8x16<S>) -> u64 {
        if WIDTH <= 4 {
            self.lut_lo
                .swizzle_dyn(chunk)
                .simd_ne(self.zero)
                .to_bitmask()
        } else if WIDTH <= 7 {
            let byte = self.lut_lo.swizzle_dyn(chunk >> 3);
            let bit = self.bit_lut.swizzle_dyn(chunk & self.mask_7);
            (byte & bit).simd_ne(self.zero).to_bitmask()
        } else {
            let byte_idx = (chunk & self.mask_7f) >> 3;
            let lo = self.lut_lo.swizzle_dyn(byte_idx);
            let hi = self.lut_hi.swizzle_dyn(byte_idx);
            let is_hi = (chunk & self.hi_bit).simd_ne(self.zero);
            let byte = is_hi.select(hi, lo);
            let bit = self.bit_lut.swizzle_dyn(chunk & self.mask_7);
            (byte & bit).simd_ne(self.zero).to_bitmask()
        }
    }
}

impl<S: Simd, const WIDTH: usize> WholeDictionaryMatcher for BroadcastU8Matcher<'_, S, WIDTH> {
    #[inline(always)]
    fn matches_id(&self, id: u32) -> bool {
        self.anchor_matches[id as usize]
    }

    #[inline(always)]
    fn match_packed(
        &self,
        ids: &MiniBlockIds,
        group_index: usize,
        count: usize,
        _group_ids: &mut [u32; MINI_BLOCK_ROWS],
    ) -> u64 {
        if WIDTH == 8 {
            if count == MINI_BLOCK_ROWS {
                let group_bytes = ids.packed_u8_group(group_index, MINI_BLOCK_ROWS);
                packed_u8_group_simd_mask(self.simd, group_bytes, |chunk| self.match_chunk(chunk))
            } else {
                match_u8_packed_scalar::<8>(ids, group_index, count, |byte| {
                    self.anchor_matches[usize::from(byte)]
                })
            }
        } else {
            let mut buf = [0u8; MINI_BLOCK_ROWS];
            ids.unpack_group_u8_const::<WIDTH>(group_index, count, &mut buf);
            packed_u8_group_simd_mask(self.simd, &buf, |chunk| self.match_chunk(chunk))
        }
    }

    #[inline(always)]
    fn match_sparse_exceptions(
        &self,
        ids: &MiniBlockIds,
        group_index: usize,
        exception_mask: u64,
        _group_ids: &mut [u32; MINI_BLOCK_ROWS],
    ) -> u64 {
        match_u8_exceptions::<WIDTH>(ids, group_index, exception_mask, |byte| {
            self.anchor_matches[usize::from(byte)]
        })
    }
}

struct BroadcastWideMatcher<'a> {
    anchor_matches: &'a [bool],
}

impl WholeDictionaryMatcher for BroadcastWideMatcher<'_> {
    #[inline(always)]
    fn matches_id(&self, id: u32) -> bool {
        self.anchor_matches[id as usize]
    }

    #[inline(always)]
    fn match_packed(
        &self,
        ids: &MiniBlockIds,
        group_index: usize,
        count: usize,
        group_ids: &mut [u32; MINI_BLOCK_ROWS],
    ) -> u64 {
        match_wide_packed(ids, group_index, count, group_ids, |id| {
            self.anchor_matches[id as usize]
        })
    }

    #[inline(always)]
    fn match_sparse_exceptions(
        &self,
        ids: &MiniBlockIds,
        group_index: usize,
        exception_mask: u64,
        group_ids: &mut [u32; MINI_BLOCK_ROWS],
    ) -> u64 {
        match_wide_exceptions(ids, group_index, exception_mask, group_ids, |id| {
            self.anchor_matches[id as usize]
        })
    }
}

pub(super) fn filter_eq_whole_dictionary(
    anchors: &LazyAnchorTable,
    ids: &MiniBlockIds,
    needle: &[u8],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    if needle.is_empty() {
        if anchors.first_anchor_is_empty() {
            filter_id_eq_whole_dictionary(ids, 0, active_rows, output_bitmap);
        }
        return;
    }
    let Ok(target_index) = anchors.get().binary_search(needle) else {
        return;
    };
    filter_id_eq_whole_dictionary(ids, narrow(target_index), active_rows, output_bitmap);
}

/// Match every active `WholeDictionary` row whose dictionary ID is `target_id`.
pub(super) fn filter_id_eq_whole_dictionary(
    ids: &MiniBlockIds,
    target_id: u32,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    match ids.bit_width() {
        1 => scan_bit1_whole_dictionary(
            ids,
            target_id == 0,
            target_id == 1,
            active_rows,
            output_bitmap,
        ),
        bw @ 2..=8 => {
            if target_id >= (1u32 << bw) {
                return;
            }
            let target_u8 = narrow::<u8, u32>(target_id);
            dispatch!(Level::new(), simd => {
                let target_vec = u8x16::splat(simd, target_u8);
                dispatch_u8_width!(bw, WIDTH => {
                    let matcher = EqU8Matcher::<_, WIDTH> {
                        simd,
                        target_id,
                        target_u8,
                        target_vec,
                    };
                    scan_whole_dictionary_groups(ids, active_rows, output_bitmap, &matcher);
                });
            });
        }
        _ => {
            scan_whole_dictionary_groups(
                ids,
                active_rows,
                output_bitmap,
                &EqWideMatcher { target_id },
            );
        }
    }
}

/// Match every active `WholeDictionary` row whose dictionary ID falls in `anchor_ids`.
pub(super) fn filter_id_range_whole_dictionary(
    ids: &MiniBlockIds,
    anchor_count: usize,
    anchor_ids: Range<usize>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    if anchor_ids.is_empty() {
        return;
    }
    // Anchor-table partition points: both are at most `anchor_count`, a `u32` id count.
    let (low, high): (u32, u32) = (narrow(anchor_ids.start), narrow(anchor_ids.end));
    if low == 0 && (high as usize) == anchor_count {
        active_rows.fill(output_bitmap);
        return;
    }
    if high - low == 1 {
        filter_id_eq_whole_dictionary(ids, low, active_rows, output_bitmap);
        return;
    }
    match ids.bit_width() {
        1 => scan_bit1_whole_dictionary(
            ids,
            low == 0 && high > 0,
            low <= 1 && high > 1,
            active_rows,
            output_bitmap,
        ),
        bw @ 2..=8 => {
            let max_end = 1u32 << bw;
            if low >= max_end {
                return;
            }
            let clamped_high = high.min(max_end);
            filter_id_range_whole_dictionary_u8(ids, low..clamped_high, active_rows, output_bitmap);
        }
        _ => {
            scan_whole_dictionary_groups(
                ids,
                active_rows,
                output_bitmap,
                &RangeWideMatcher { low, high },
            );
        }
    }
}

/// [`filter_id_range_whole_dictionary`] for `2..=8`-bit ids, compared 16 lanes at a time in SIMD.
fn filter_id_range_whole_dictionary_u8(
    ids: &MiniBlockIds,
    id_range: Range<u32>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let (low, high) = (id_range.start, id_range.end);
    let low_u8 = u8::try_from(low)
        .expect("bit_width() <= 8 means at most 256 anchors, so every id fits in u8");
    let high_inclusive_u8 = u8::try_from(high - 1)
        .expect("bit_width() <= 8 means at most 256 anchors, so every id fits in u8");
    let span_u8 = high_inclusive_u8 - low_u8;
    let bw = ids.bit_width();
    dispatch!(Level::new(), simd => {
        let low_vec = u8x16::splat(simd, low_u8);
        let span_vec = u8x16::splat(simd, span_u8);
        dispatch_u8_width!(bw, WIDTH => {
            let matcher = RangeU8Matcher::<_, WIDTH> {
                simd,
                low,
                high,
                low_u8,
                high_inclusive_u8,
                low_vec,
                span_vec,
            };
            scan_whole_dictionary_groups(ids, active_rows, output_bitmap, &matcher);
        });
    });
}

/// `O(K log D)` `WholeDictionary` `IN` filter: binary-searches each needle in `AnchorTable<Sorted>`
/// instead of scanning all `D` anchors, dispatching 0/1/all-match fast paths directly.
pub(super) fn filter_in_whole_dictionary_binary_search(
    anchors: &AnchorTable<Sorted>,
    ids: &MiniBlockIds,
    needles: &[&[u8]],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let anchor_count = anchors.count();
    if needles.len() > 64 {
        filter_in_whole_dictionary_binary_search_wide(
            anchors,
            ids,
            needles,
            active_rows,
            output_bitmap,
        );
        return;
    }
    let mut matched_ids = [0u32; 64];
    let mut match_count = 0usize;
    for &needle in needles {
        if let Ok(anchor_index) = anchors.binary_search(needle) {
            let id: u32 = narrow(anchor_index);
            if !matched_ids[..match_count].contains(&id) {
                matched_ids[match_count] = id;
                match_count += 1;
            }
        }
    }
    if match_count == 0 {
        return;
    }
    if match_count == anchor_count {
        active_rows.fill(output_bitmap);
        return;
    }
    if match_count == 1 {
        filter_id_eq_whole_dictionary(ids, matched_ids[0], active_rows, output_bitmap);
        return;
    }
    with_query_scratch(
        |scratch| &scratch.anchor_flag,
        |anchor_matches| {
            anchor_matches.clear();
            anchor_matches.resize(anchor_count, false);
            for &id in &matched_ids[..match_count] {
                anchor_matches[id as usize] = true;
            }
            scan_whole_dictionary_anchor_matches(ids, anchor_matches, active_rows, output_bitmap);
        },
    );
}

fn filter_in_whole_dictionary_binary_search_wide(
    anchors: &AnchorTable<Sorted>,
    ids: &MiniBlockIds,
    needles: &[&[u8]],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let anchor_count = anchors.count();
    with_query_scratch(
        |scratch| &scratch.anchor_flag,
        |anchor_matches| {
            anchor_matches.clear();
            anchor_matches.resize(anchor_count, false);
            let mut match_count = 0usize;
            let mut last_match_id = 0u32;
            for &needle in needles {
                if let Ok(anchor_index) = anchors.binary_search(needle)
                    && !anchor_matches[anchor_index]
                {
                    anchor_matches[anchor_index] = true;
                    last_match_id = narrow(anchor_index);
                    match_count += 1;
                }
            }
            dispatch_whole_dictionary_matches(
                ids,
                anchor_matches,
                match_count,
                last_match_id,
                active_rows,
                output_bitmap,
            );
        },
    );
}

#[inline]
fn dispatch_whole_dictionary_matches(
    ids: &MiniBlockIds,
    anchor_matches: &[bool],
    match_count: usize,
    last_match_id: u32,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    if match_count == 0 {
        return;
    }
    if match_count == anchor_matches.len() {
        active_rows.fill(output_bitmap);
        return;
    }
    if match_count == 1 {
        filter_id_eq_whole_dictionary(ids, last_match_id, active_rows, output_bitmap);
        return;
    }
    scan_whole_dictionary_anchor_matches(ids, anchor_matches, active_rows, output_bitmap);
}

#[inline]
fn scan_whole_dictionary_anchor_matches(
    ids: &MiniBlockIds,
    anchor_matches: &[bool],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    match ids.bit_width() {
        1 => scan_bit1_whole_dictionary(
            ids,
            anchor_matches.first().copied().unwrap_or(false),
            anchor_matches.get(1).copied().unwrap_or(false),
            active_rows,
            output_bitmap,
        ),
        bw @ 2..=8 => {
            dispatch!(Level::new(), simd => {
                dispatch_u8_width!(bw, WIDTH => {
                    let matcher = BroadcastU8Matcher::<_, WIDTH>::new(simd, anchor_matches);
                    scan_whole_dictionary_groups(ids, active_rows, output_bitmap, &matcher);
                });
            });
        }
        _ => {
            scan_whole_dictionary_groups(
                ids,
                active_rows,
                output_bitmap,
                &BroadcastWideMatcher { anchor_matches },
            );
        }
    }
}

/// Evaluate `predicate` over a `WholeDictionary` block: directly on active rows when `active_rows`
/// is sparse (`<= anchor_count / 2`), otherwise once per distinct anchor and broadcast to all
/// 64-row groups.
pub(super) fn broadcast_whole_dictionary_hits(
    anchors: &AnchorTable<Sorted>,
    ids: &MiniBlockIds,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
    mut predicate: impl FnMut(&[u8]) -> bool,
) {
    let anchor_count = anchors.count();
    if use_sparse_whole_dictionary_rows(active_rows, anchor_count) {
        active_rows.filter_into(output_bitmap, |row_index| {
            predicate(anchors.slice(ids.get(row_index) as usize))
        });
        return;
    }
    with_query_scratch(
        |scratch| &scratch.anchor_flag,
        |anchor_matches| {
            anchor_matches.clear();
            anchor_matches.reserve(anchor_count);
            let mut match_count = 0usize;
            let mut last_match_id = 0u32;
            for anchor_index in 0..anchor_count {
                let matched = predicate(anchors.slice(anchor_index));
                anchor_matches.push(matched);
                if matched {
                    match_count += 1;
                    last_match_id = narrow(anchor_index);
                }
            }
            dispatch_whole_dictionary_matches(
                ids,
                anchor_matches,
                match_count,
                last_match_id,
                active_rows,
                output_bitmap,
            );
        },
    );
}

/// Contiguous SIMD `contains` filter over `WholeDictionary` anchors: scans `anchors.data` as one
/// flat buffer, maps each in-bounds hit back to its anchor via monotonic binary search on
/// `byte_offsets`, and broadcasts the matching anchor IDs to all 64-row mini-block groups.
pub(super) fn filter_contains_whole_dictionary<const IGNORE_ASCII_CASE: bool>(
    anchors: &AnchorTable<Sorted>,
    ids: &MiniBlockIds,
    needle: &[u8],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    if needle.is_empty() {
        active_rows.fill(output_bitmap);
        return;
    }
    let anchor_count = anchors.count();
    let needle_len = needle.len();
    if anchor_count == 0 || needle_len > anchors.len_max as usize {
        return;
    }
    dispatch!(Level::new(), simd => {
        let scanner = SimdSubstringScanner::<_, IGNORE_ASCII_CASE>::prepare(simd, needle);
        if use_sparse_whole_dictionary_rows(active_rows, anchor_count) {
            active_rows.filter_into(output_bitmap, |row_index| {
                scanner.find(anchors.slice(ids.get(row_index) as usize)).is_some()
            });
            return;
        }
        let byte_offsets = anchors.byte_offsets.as_slice();
        let total_bytes = byte_offsets[anchor_count] as usize;
        let haystack = &anchors.data[..total_bytes];
        let Some(first_hit) = scanner.find(haystack) else {
            return;
        };
        with_query_scratch(
            |scratch| &scratch.anchor_flag,
            |anchor_matches| {
                anchor_matches.clear();
                anchor_matches.resize(anchor_count, false);
                let mut match_count = 0usize;
                let mut last_match_id = 0u32;
                let mut next_anchor = 0usize;
                let mut hit_pos = first_hit;
                loop {
                    let rel_anchor = byte_offsets[next_anchor..]
                        .partition_point(|&offset| (offset as usize) <= hit_pos);
                    let anchor_id = next_anchor + rel_anchor - 1;
                    let anchor_end = byte_offsets[anchor_id + 1] as usize;
                    if hit_pos + needle_len <= anchor_end {
                        anchor_matches[anchor_id] = true;
                        match_count += 1;
                        last_match_id = narrow(anchor_id);
                    }
                    // Whether `hit_pos` matched or spanned past `anchor_end`, no start in
                    // `hit_pos..anchor_end` can fit inside `anchor_id`, so jump directly to
                    // `anchor_end` (the start of `anchor_id + 1`).
                    let scan_pos = anchor_end;
                    next_anchor = anchor_id + 1;
                    if scan_pos + needle_len > total_bytes {
                        break;
                    }
                    let Some(rel) = scanner.find(&haystack[scan_pos..]) else {
                        break;
                    };
                    hit_pos = scan_pos + rel;
                }
                dispatch_whole_dictionary_matches(
                    ids,
                    anchor_matches,
                    match_count,
                    last_match_id,
                    active_rows,
                    output_bitmap,
                );
            },
        );
    });
}

#[cfg(test)]
mod tests {
    use crate::config::DECODE_BUFFER_PADDING;
    use crate::util::bitmap::init_bitmap;

    use super::*;

    fn build_anchor_table(count: usize) -> AnchorTable<Sorted> {
        let mut data = Vec::with_capacity(count * 8 + DECODE_BUFFER_PADDING as usize);
        let mut byte_offsets = Vec::with_capacity(count + 1);
        byte_offsets.push(0);
        let mut len_max = 0usize;
        for anchor_index in 0..count {
            let entry = format!("v{anchor_index:05}");
            len_max = len_max.max(entry.len());
            data.extend_from_slice(entry.as_bytes());
            byte_offsets.push(narrow(data.len()));
        }
        data.resize(data.len() + DECODE_BUFFER_PADDING as usize, 0);
        AnchorTable::new_sorted(
            data,
            byte_offsets,
            crate::block::AnchorWireState::Raw,
            narrow(len_max),
        )
    }

    #[test]
    fn filter_eq_whole_dictionary_covers_bit_widths_0_through_16() {
        for bit_width in 0u8..=16 {
            let distinct = if bit_width == 0 {
                1usize
            } else {
                (1usize << (bit_width - 1)) + 1
            };
            let anchors = build_anchor_table(distinct);
            let last_id: u32 = narrow(distinct - 1);
            let mid_id: u32 = narrow(distinct / 2);

            // 165 rows: group 0 constant (64 rows), group 1 packed (64 rows), group 2 partial (37
            // rows).
            let mut row_ids = Vec::with_capacity(165);
            row_ids.extend(std::iter::repeat_n(0u32, 64));
            for row_offset in 0..101usize {
                let anchor_id = match row_offset % 5 {
                    0 => 0,
                    1 => last_id,
                    2 => mid_id,
                    _ => narrow::<u32, _>(row_offset % distinct),
                };
                row_ids.push(anchor_id);
            }
            let ids = MiniBlockIds::encode(&row_ids, distinct).unwrap();
            assert_eq!(
                ids.bit_width(),
                bit_width,
                "unexpected bit_width for distinct={distinct}"
            );
            let lazy_anchors = LazyAnchorTable::from_eager(anchors);

            let mut bitmap = Vec::new();
            for probe in [
                b"v00000".to_vec(),
                format!("v{mid_id:05}").into_bytes(),
                format!("v{last_id:05}").into_bytes(),
                b"__absent__".to_vec(),
            ] {
                init_bitmap(&mut bitmap, row_ids.len());
                filter_eq_whole_dictionary(
                    &lazy_anchors,
                    &ids,
                    &probe,
                    ActiveRows::new(
                        None,
                        None,
                        u32::try_from(row_ids.len()).expect("test sizes fit u32"),
                    )
                    .expect("no mask to reject"),
                    &mut bitmap,
                );
                for (row_index, &anchor_id) in row_ids.iter().enumerate() {
                    let expected = lazy_anchors.get().slice(anchor_id as usize) == probe.as_slice();
                    let actual = ((bitmap[row_index / 64] >> (row_index % 64)) & 1) != 0;
                    assert_eq!(
                        actual, expected,
                        "bit_width={bit_width} row={row_index} probe={probe:?}"
                    );
                }
                let used_tail_bits = row_ids.len() % 64;
                if used_tail_bits != 0 {
                    assert_eq!(
                        bitmap[bitmap.len() - 1] >> used_tail_bits,
                        0,
                        "bit_width={bit_width} dirty tail bits"
                    );
                }
            }
        }
    }

    fn check_bitmap(
        row_ids: &[u32],
        active: ActiveRows<'_>,
        bm: &[u64],
        pred: impl Fn(u32) -> bool,
    ) {
        for (i, &id) in row_ids.iter().enumerate() {
            assert_eq!(
                ((bm[i / 64] >> (i % 64)) & 1) != 0,
                active.contains(i) && pred(id)
            );
        }
        let rem = row_ids.len() % 64;
        if rem != 0 {
            assert_eq!(bm[bm.len() - 1] >> rem, 0, "dirty tail bits");
        }
    }

    #[test]
    fn broadcast_and_u8_id_range_whole_dictionary_groups_masks_and_tail() {
        let mut validity = vec![0u8; 293usize.div_ceil(8)];
        for r in 0..293usize {
            if r % 5 != 0 {
                validity[r / 8] |= 1u8 << (r % 8);
            }
        }
        let sel = [
            0xAAAA_5555_FFFF_00FFu64,
            0xFFFF_0000_FFFF_0001u64,
            0x0F0F_F0F0_3333_CCCCu64,
            0u64,
            0x0000_001F_FFFF_5555u64,
        ];
        let mut bm = Vec::new();

        // 1. broadcast_whole_dictionary_hits for bit_width 8 (200) and 9 (300) across Constant, Sparse, Packed, partial tail.
        for (distinct, bw) in [(200usize, 8u8), (300usize, 9u8)] {
            let anchors = build_anchor_table(distinct);
            let (base, exc, mid) = (
                7u32,
                narrow::<u32, _>(distinct - 1),
                narrow::<u32, _>(distinct / 2),
            );
            let mut row_ids = vec![0u32; 64];
            row_ids.extend((0..64).map(|l| match l {
                3 => exc,
                19 => mid,
                62 => 1,
                _ => base,
            }));
            row_ids.extend((0..165).map(|o| narrow::<u32, _>((o * 7 + 3) % distinct)));
            let ids = MiniBlockIds::encode(&row_ids, distinct).expect("encode");
            assert_eq!(ids.bit_width(), bw);
            assert!(matches!(ids.group_kind(0), GroupKind::Constant(0)));
            assert!(
                matches!(ids.group_kind(1), GroupKind::Sparse { base_id, .. } if base_id == base)
            );
            assert!(matches!(ids.group_kind(2), GroupKind::Packed));

            let targets = [
                format!("v{base:05}").into_bytes(),
                format!("v{exc:05}").into_bytes(),
                b"v00000".to_vec(),
                format!("v{mid:05}").into_bytes(),
            ];
            for s in [None, Some(sel.as_slice())] {
                for v in [None, Some(validity.as_slice())] {
                    let active = ActiveRows::new(s, v, 293).expect("mask");
                    for pred in [(|_: &[u8]| false) as fn(&[u8]) -> bool, |_| true] {
                        init_bitmap(&mut bm, 293);
                        broadcast_whole_dictionary_hits(&anchors, &ids, active, &mut bm, |x| {
                            pred(x)
                        });
                        check_bitmap(&row_ids, active, &bm, |id| pred(anchors.slice(id as usize)));
                    }
                    for set in [&targets[0..1], &targets[1..2], &targets[1..4]] {
                        init_bitmap(&mut bm, 293);
                        broadcast_whole_dictionary_hits(&anchors, &ids, active, &mut bm, |x| {
                            set.iter().any(|t| t.as_slice() == x)
                        });
                        check_bitmap(&row_ids, active, &bm, |id| {
                            set.iter()
                                .any(|t| t.as_slice() == anchors.slice(id as usize))
                        });
                    }
                }
            }
        }

        // 2. filter_id_range_whole_dictionary for bit_width == 8 (256 anchors, full 0..=255 u8 wraparound).
        check_u8_id_range_wraparound(&sel, &validity, &mut bm);
    }

    fn check_u8_id_range_wraparound(sel: &[u64; 5], validity: &[u8], bm: &mut Vec<u64>) {
        let mut r256 = vec![128u32; 64];
        r256.extend((0..64).map(|l| match l {
            0 => 0,
            17 => 127,
            63 => 255,
            _ => 10,
        }));
        r256.extend((0..64).map(|l| match l {
            60 => 127,
            61 => 128,
            62 => 254,
            63 => 255,
            _ => narrow::<u32, _>(l),
        }));
        r256.extend((0..64).map(|l| narrow::<u32, _>(192 + l)));
        r256.extend((0..37).map(|l| narrow::<u32, _>((l * 7) % 256)));
        let ids256 = MiniBlockIds::encode(&r256, 256).expect("encode 256");
        assert_eq!(ids256.bit_width(), 8);
        for s in [None, Some(sel.as_slice())] {
            for v in [None, Some(validity)] {
                let active = ActiveRows::new(s, v, 293).expect("mask");
                for range in [
                    0..0usize,
                    0..1,
                    255..256,
                    0..11,
                    10..128,
                    128..256,
                    1..255,
                    0..256,
                ] {
                    init_bitmap(bm, 293);
                    filter_id_range_whole_dictionary(&ids256, 256, range.clone(), active, bm);
                    check_bitmap(&r256, active, bm, |id| range.contains(&(id as usize)));
                }
            }
        }
    }

    fn build_custom_anchor_table(entries: &[&[u8]]) -> AnchorTable<Sorted> {
        let mut sorted: Vec<&[u8]> = entries.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        let mut data = Vec::new();
        let mut byte_offsets = Vec::with_capacity(sorted.len() + 1);
        byte_offsets.push(0);
        let mut len_max = 0usize;
        for entry in sorted {
            len_max = len_max.max(entry.len());
            data.extend_from_slice(entry);
            byte_offsets.push(narrow(data.len()));
        }
        data.resize(data.len() + DECODE_BUFFER_PADDING as usize, 0);
        AnchorTable::new_sorted(
            data,
            byte_offsets,
            crate::block::AnchorWireState::Raw,
            narrow(len_max),
        )
    }

    #[test]
    fn filter_contains_whole_dictionary_boundary_and_edge_cases() {
        // Includes: empty anchor "", cross-boundary "foo"+"bar" (Wait: sorted order puts "bar"
        // before "foo", so use "ab" + "abab" and "bar" + "foo" -> "arfo" spans boundary!),
        // multiple hits inside one anchor ("abaaba"), uppercase/lowercase ASCII, and >64B total
        // anchor payload so the 64B SIMD loop, 16B SIMD loop, and scalar tail are all exercised.
        let anchors = build_custom_anchor_table(&[
            b"",
            b"AB",
            b"ab",
            b"abaaba",
            b"abab",
            b"bar",
            b"foo",
            b"https://www.GoOgLe.com/search?q=1",
            b"https://www.example.com/padding/0123456789abcdef0123456789abcdef",
            b"https://www.google.com/maps",
            b"zz_tail_google_zz",
        ]);
        let distinct = anchors.count();
        let row_ids: Vec<u32> = (0..133).map(|i| narrow::<u32, _>(i % distinct)).collect();
        let ids = MiniBlockIds::encode(&row_ids, distinct).expect("encode");
        let active = ActiveRows::new(None, None, narrow(row_ids.len())).expect("active");
        let mut bm = Vec::new();

        let needles: &[&[u8]] = &[
            b"",
            b"a",
            b"A",
            b"z",
            // Cross-anchor boundary false positive: "bar" immediately precedes "foo" in sorted
            // order ("barfoo"), so "arfo" appears in `anchors.data` but in NO single anchor.
            b"arfo",
            // Boundary false positive ("ab" + "abaaba" starts with "ababa") followed immediately
            // by real matches inside "abaaba" and "abab", plus multiple matches inside "abaaba".
            b"aba",
            b"ABA",
            // Longer than every anchor.
            &[b'x'; 200],
            // Multi-anchor exact vs case-insensitive.
            b"google",
            b"GOOGLE",
            b"www.example.com",
            // Zero matches.
            b"not_present_anywhere",
        ];

        for &needle in needles {
            init_bitmap(&mut bm, row_ids.len());
            filter_contains_whole_dictionary::<false>(&anchors, &ids, needle, active, &mut bm);
            check_bitmap(&row_ids, active, &bm, |id| {
                let s = anchors.slice(id as usize);
                needle.is_empty() || s.windows(needle.len()).any(|w| w == needle)
            });

            init_bitmap(&mut bm, row_ids.len());
            filter_contains_whole_dictionary::<true>(&anchors, &ids, needle, active, &mut bm);
            check_bitmap(&row_ids, active, &bm, |id| {
                let s = anchors.slice(id as usize);
                needle.is_empty()
                    || s.windows(needle.len())
                        .any(|w| w.eq_ignore_ascii_case(needle))
            });
        }

        // All-match block (every non-empty anchor contains "a", no empty anchor).
        let all_match_anchors = build_custom_anchor_table(&[b"aa", b"ba", b"ca", b"da"]);
        let all_ids: Vec<u32> = (0..70).map(|i| narrow::<u32, _>(i % 4)).collect();
        let all_mb = MiniBlockIds::encode(&all_ids, 4).expect("encode");
        let all_active = ActiveRows::new(None, None, narrow(all_ids.len())).expect("active");
        init_bitmap(&mut bm, all_ids.len());
        filter_contains_whole_dictionary::<false>(
            &all_match_anchors,
            &all_mb,
            b"a",
            all_active,
            &mut bm,
        );
        check_bitmap(&all_ids, all_active, &bm, |_| true);
    }

    fn make_mixed_row_ids(bw: u8, total: usize) -> (usize, Vec<u32>) {
        let distinct = 1usize << bw;
        let max_id = narrow::<u32, _>(distinct - 1);
        let mut row_ids = Vec::with_capacity(total);
        for row in 0..total {
            let group = row / MINI_BLOCK_ROWS;
            let lane = row % MINI_BLOCK_ROWS;
            let id = match group {
                // Group 0: Packed (varied values across every lane)
                0 => narrow::<u32, _>((lane * 7 + 1) % distinct),
                // Group 1: Constant (if total > 64)
                1 => max_id,
                // Group 2: Sparse candidate (mostly 0, 2 exceptions) when bw >= 2
                2 => match lane {
                    5 => max_id,
                    41 => 1.min(max_id),
                    _ => 0,
                },
                // Remaining groups (including partial tail): Packed
                _ => narrow::<u32, _>((row * 13 + 3) % distinct),
            };
            row_ids.push(id);
        }
        (distinct, row_ids)
    }

    #[test]
    fn id_eq_range_and_broadcast_parity_across_bit_widths_1_to_16() {
        let mut bm = Vec::new();
        for bw in 1u8..=16 {
            let (distinct, row_ids) = make_mixed_row_ids(bw, 229); // 3 full + 37 partial
            let max_id = narrow::<u32, _>(distinct - 1);
            let ids = MiniBlockIds::encode(&row_ids, distinct).expect("encode");
            assert_eq!(ids.bit_width(), bw);

            let mut validity = vec![0u8; row_ids.len().div_ceil(8)];
            for r in 0..row_ids.len() {
                if r % 6 != 0 {
                    validity[r / 8] |= 1u8 << (r % 8);
                }
            }
            // Sparse mask (<= 4 active bits per word) and dense mask.
            let sparse_sel = [0x0001_0010_0000_0101u64; 4];
            let dense_sel = [0xAAAA_5555_FFFF_0F0Fu64; 4];
            let masks = [
                (None, None),
                (Some(sparse_sel.as_slice()), Some(validity.as_slice())),
                (Some(dense_sel.as_slice()), Some(validity.as_slice())),
            ];

            for (sel, val) in masks {
                let active = ActiveRows::new(sel, val, narrow(row_ids.len())).expect("active");
                // Target IDs: 0, 1, max_id, and out-of-range (> max_in_group, e.g. 300 on bw=3).
                for target in [0u32, 1, max_id / 2, max_id, max_id + 1, 300] {
                    init_bitmap(&mut bm, row_ids.len());
                    filter_id_eq_whole_dictionary(&ids, target, active, &mut bm);
                    check_bitmap(&row_ids, active, &bm, |id| id == target);
                }
                // Ranges: empty, single, lower half, upper half, interior, full, out-of-bounds.
                let mid = distinct / 2;
                for range in [
                    0..0usize,
                    0..1,
                    1..2.min(distinct),
                    0..mid.max(1),
                    mid..distinct,
                    1..distinct.max(2) - 1,
                    0..distinct,
                    distinct..distinct + 10,
                ] {
                    init_bitmap(&mut bm, row_ids.len());
                    filter_id_range_whole_dictionary(
                        &ids,
                        distinct,
                        range.clone(),
                        active,
                        &mut bm,
                    );
                    check_bitmap(&row_ids, active, &bm, |id| range.contains(&(id as usize)));
                }
                // Broadcast anchor matches (multi-match and partial).
                let anchor_matches: Vec<bool> = (0..distinct).map(|i| i % 3 == 1).collect();
                init_bitmap(&mut bm, row_ids.len());
                scan_whole_dictionary_anchor_matches(&ids, &anchor_matches, active, &mut bm);
                check_bitmap(&row_ids, active, &bm, |id| anchor_matches[id as usize]);
            }
        }
    }

    #[test]
    fn partial_group_counts_parity_across_narrow_bit_widths() {
        let mut bm = Vec::new();
        for bw in 1u8..=8 {
            for total in [1usize, 7, 15, 31, 63, 64, 65, 129] {
                let (distinct, row_ids) = make_mixed_row_ids(bw, total);
                let max_id = narrow::<u32, _>(distinct - 1);
                let ids = MiniBlockIds::encode(&row_ids, distinct).expect("encode");
                assert_eq!(ids.bit_width(), bw);
                let active = ActiveRows::new(None, None, narrow(total)).expect("active");
                for target in [0u32, 1, max_id, max_id + 1, 300] {
                    init_bitmap(&mut bm, total);
                    filter_id_eq_whole_dictionary(&ids, target, active, &mut bm);
                    check_bitmap(&row_ids, active, &bm, |id| id == target);
                }
                let range = 0..(distinct / 2).max(1);
                init_bitmap(&mut bm, total);
                filter_id_range_whole_dictionary(&ids, distinct, range.clone(), active, &mut bm);
                check_bitmap(&row_ids, active, &bm, |id| range.contains(&(id as usize)));
            }
        }
    }

    fn check_block_filter_ops(
        block: &crate::FrseBlock,
        rows: &[Option<&[u8]>],
        sel: Option<&[u64]>,
        dict: &[Vec<u8>],
    ) {
        use std::ops::Bound;

        let mut bm = Vec::new();
        let active_at = |i: usize| {
            rows[i].is_some() && sel.is_none_or(|mask| ((mask[i / 64] >> (i % 64)) & 1) != 0)
        };
        let verify = |bits: &[u64], pred: &dyn Fn(&[u8]) -> bool| {
            for (i, row) in rows.iter().enumerate() {
                let got = ((bits[i / 64] >> (i % 64)) & 1) != 0;
                let want = active_at(i) && row.is_some_and(pred);
                assert_eq!(got, want, "row={i}");
            }
        };
        let make_filter = || match sel {
            Some(mask) => block.filter().with_selection_mask(mask),
            None => block.filter(),
        };

        let first = dict[0].as_slice();
        let mid = dict[dict.len() / 2].as_slice();
        let last = dict[dict.len() - 1].as_slice();

        make_filter().eq(mid, &mut bm).expect("eq");
        verify(&bm, &|s| s == mid);
        make_filter().ne(mid, &mut bm).expect("ne");
        verify(&bm, &|s| s != mid);
        make_filter().lt(mid, &mut bm).expect("lt");
        verify(&bm, &|s| s < mid);
        make_filter().le(mid, &mut bm).expect("le");
        verify(&bm, &|s| s <= mid);
        make_filter().gt(mid, &mut bm).expect("gt");
        verify(&bm, &|s| s > mid);
        make_filter().ge(mid, &mut bm).expect("ge");
        verify(&bm, &|s| s >= mid);
        make_filter()
            .between(Bound::Included(first), Bound::Excluded(last), &mut bm)
            .expect("between");
        verify(&bm, &|s| s >= first && s < last);
        make_filter()
            .starts_with(b"p0_", &mut bm)
            .expect("starts_with");
        verify(&bm, &|s| s.starts_with(b"p0_"));
        make_filter()
            .ends_with(b"_end", &mut bm)
            .expect("ends_with");
        verify(&bm, &|s| s.ends_with(b"_end"));
        make_filter().contains(b"00", &mut bm).expect("contains");
        verify(&bm, &|s| s.windows(2).any(|w| w == b"00"));
        let needles = [first, mid, last, b"__absent__"];
        let set = crate::InSet::new(&needles);
        make_filter().in_set(&set, &mut bm).expect("in_set");
        verify(&bm, &|s| s == first || s == mid || s == last);
    }

    #[test]
    fn end_to_end_whole_dictionary_filter_parity_widths_1_to_10() {
        let codec = crate::FrseCodec::default();
        for (bw, distinct) in [
            (1u8, 2usize),
            (2, 4),
            (3, 8),
            (4, 16),
            (5, 32),
            (6, 64),
            (7, 128),
            (8, 256),
            (9, 300),
            (10, 600),
        ] {
            let dict: Vec<Vec<u8>> = (0..distinct)
                .map(|i| {
                    let prefix = if i % 2 == 0 { "p0" } else { "p1" };
                    let suffix = if i % 3 == 0 { "_end" } else { "_mid" };
                    format!("{prefix}_{i:04}{suffix}").into_bytes()
                })
                .collect();
            let num_rows = (distinct * 2).max(195);
            let mut raw_rows = Vec::with_capacity(num_rows);
            let mut rows = Vec::with_capacity(num_rows);
            let mut validity = vec![0u8; num_rows.div_ceil(8)];
            for r in 0..num_rows {
                if r % 11 == 0 {
                    raw_rows.push(b"".as_slice());
                    rows.push(None);
                } else {
                    let s = dict[(r * 7 + 1) % distinct].as_slice();
                    raw_rows.push(s);
                    rows.push(Some(s));
                    validity[r / 8] |= 1u8 << (r % 8);
                }
            }
            let input = crate::EncodeInput::slices(&raw_rows).with_validity(&validity);
            let block = codec
                .encode_with(input, crate::EncodeOptions::default())
                .expect("encode_with");
            let words = num_rows.div_ceil(64);
            let sparse_sel = vec![0x0001_0000_0010_0005u64; words];
            let dense_sel = vec![0x55AA_F0F0_CCCC_3333u64; words];
            for sel in [
                None,
                Some(sparse_sel.as_slice()),
                Some(dense_sel.as_slice()),
            ] {
                check_block_filter_ops(&block, &rows, sel, &dict);
            }
            let _ = bw;
        }
    }
}
