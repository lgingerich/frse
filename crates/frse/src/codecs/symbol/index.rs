//! Shared O(1) lossless 4-way cache-line `PhraseIndex` (+ overflow) and 2-byte LUT phrase matcher.
//!
//! Used by both the multi-round trainer ([`super::train`]) and the production greedy encoder
//! ([`super::encode`]) so phrase lookup logic exists in exactly one place.

use std::cmp::{Ordering, Reverse};
use std::ops::Range;

use super::{LEN_MASK, PHRASE_LEN_MAX, SYMBOLS_MAX};
use crate::util::bytes::FIBONACCI_HASH_MULTIPLIER;
use crate::util::narrow;

/// Number of distinct phrase lengths stored in [`PhraseIndex`] (`3..=PHRASE_LEN_MAX`).
const LONG_LEN_BUCKETS: usize = (PHRASE_LEN_MAX as usize) - 2;
const _: () = assert!(LONG_LEN_BUCKETS == 14);

/// Minimum overflow run length before [`PhraseIndex`] switches from a linear scan to per-length
/// binary search (`O(log S)` instead of `O(S)` on shared 3-byte prefixes).
const OVERFLOW_BINARY_SEARCH_MIN: usize = 16;

/// Number of `u64` words in the inline bucket-occupancy bitset (`SYMBOLS_MAX / 64 = 64`, 512 B).
const BUCKET_BITMAP_WORDS: usize = SYMBOLS_MAX >> 6;
const _: () =
    assert!(BUCKET_BITMAP_WORDS.is_power_of_two() && (BUCKET_BITMAP_WORDS << 6) == SYMBOLS_MAX);

/// Lossless 4-way cache-line hash-of-3-bytes (+ overflow) index for phrases of length `3..=16`.
#[derive(Debug, Clone)]
pub(super) struct PhraseIndex {
    /// Fixed inline L1d occupancy bitmap (`1 bit/bucket`, 512 B) to skip empty buckets in 1 cycle
    /// without pointer indirection or dynamic bounds checks.
    bucket_nonempty: [u64; BUCKET_BITMAP_WORDS],
    /// 4-way cache-line direct hash table keyed by first 3 bytes (sorted longest-first).
    hash3: Vec<[HashSlot; 4]>,
    /// Each bucket's run of lossless `overflow` slots (touched only if `slots[3].has_overflow`).
    overflow_span: Vec<OverflowSpan>,
    /// Flat overflow slots sorted longest-first within each bucket span.
    overflow: Vec<HashSlot>,
    hash_shift: u32,
}

impl PhraseIndex {
    pub(super) fn with_buckets(bucket_count: usize) -> Self {
        assert!(
            bucket_count.is_power_of_two(),
            "PhraseIndex bucket_count must be a power of two"
        );
        assert!(
            (64..=SYMBOLS_MAX).contains(&bucket_count),
            "bucket_count must fit inside the fixed 64..=SYMBOLS_MAX bucket_nonempty bitmap"
        );
        Self {
            bucket_nonempty: [0u64; BUCKET_BITMAP_WORDS],
            hash3: vec![[HashSlot::default(); 4]; bucket_count],
            overflow_span: vec![OverflowSpan::default(); bucket_count],
            overflow: Vec::with_capacity(64),
            hash_shift: 32 - bucket_count.trailing_zeros(),
        }
    }

    /// Sparse-clear every bucket touched since the last build, leaving `self` empty.
    pub(super) fn clear(&mut self, scratch: &mut IndexBuildScratch) {
        for &bucket_u16 in &scratch.used3 {
            let bucket = usize::from(bucket_u16);
            self.hash3[bucket] = [HashSlot::default(); 4];
            self.overflow_span[bucket] = OverflowSpan::default();
            self.bucket_nonempty[bucket >> 6] &= !(1u64 << (bucket & 63));
        }
        scratch.used3.clear();
        self.overflow.clear();
    }

    /// Remap every occupied `HashSlot::code` in-place via `old_to_new` without re-hashing,
    /// re-sorting, or reallocating.
    ///
    /// Valid because symbol reordering is a bijection on phrase IDs that preserves phrase bytes,
    /// lengths, 3-byte hash buckets, and `overflow` sort order.
    pub(super) fn remap_codes(&mut self, scratch: &IndexBuildScratch, old_to_new: &[u16]) {
        for &bucket_u16 in &scratch.used3 {
            for slot in &mut self.hash3[usize::from(bucket_u16)] {
                if slot.len == 0 {
                    break;
                }
                slot.code = old_to_new[usize::from(slot.code)];
            }
        }
        for slot in &mut self.overflow {
            slot.code = old_to_new[usize::from(slot.code)];
        }
    }

    /// Resize the active hash table to `target_buckets` (a power of two in `64..=SYMBOLS_MAX`)
    /// after `self.clear(scratch)`. Shrinking truncates `len` without freeing capacity so switching
    /// between `U8` (`256` buckets = 16 KiB, L1d-resident) and `U12` (`512..=4096` buckets) never
    /// reallocates after warmup.
    fn set_bucket_count(&mut self, target_buckets: usize) {
        if self.hash3.len() == target_buckets {
            return;
        }
        assert!(
            target_buckets.is_power_of_two() && (64..=SYMBOLS_MAX).contains(&target_buckets),
            "PhraseIndex bucket_count must be a power of two in 64..=SYMBOLS_MAX"
        );
        self.hash3.resize(target_buckets, [HashSlot::default(); 4]);
        self.overflow_span
            .resize(target_buckets, OverflowSpan::default());
        self.hash_shift = 32 - target_buckets.trailing_zeros();
    }

    /// Sparse-clear and rebuild `self` (and optionally `short2`) from an iterator of
    /// `(code, offset_in_tails, phrase_bytes)` entries in `O(N)` time using 14 length buckets
    /// (`3..=16` bytes) instead of comparison sorting.
    pub(super) fn rebuild_from_phrases<'a, T: PhraseTail + ?Sized>(
        &mut self,
        scratch: &mut IndexBuildScratch,
        mut short2: Option<&mut Short2Scratch>,
        phrases: impl ExactSizeIterator<Item = (u16, u32, &'a [u8])>,
        tails: &T,
    ) {
        let phrase_count = phrases.len();
        assert!(
            phrase_count <= SYMBOLS_MAX,
            "a symbol dictionary holds at most SYMBOLS_MAX phrases, so ids fit a 12-bit code"
        );
        if let Some(s2) = short2.as_deref_mut() {
            s2.clear();
        }
        self.clear(scratch);
        let target_buckets = phrase_count.next_power_of_two().clamp(256, SYMBOLS_MAX);
        self.set_bucket_count(target_buckets);
        for bucket in &mut scratch.by_len {
            bucket.clear();
        }
        let mut long_count = 0usize;
        for (code, offset, phrase) in phrases {
            match phrase.len() {
                // Single-byte phrases resolve through the direct byte table instead.
                0 | 1 => {}
                2 => {
                    if let Some(s2) = short2.as_deref_mut() {
                        let key = u16::from(phrase[0]) | (u16::from(phrase[1]) << 8);
                        s2.insert(key, code);
                    }
                }
                len => {
                    let word = read_le_prefix8(phrase);
                    scratch.by_len[len - 3].push(HashSlot {
                        word,
                        offset,
                        code,
                        len: narrow(len),
                        has_overflow: false,
                    });
                    long_count += 1;
                }
            }
        }
        let mut builder = self.begin_build(&mut scratch.overflow_pending);
        for len_bucket in scratch.by_len.iter().rev() {
            for &slot in len_bucket {
                builder.insert_slot(slot, Some(&mut scratch.used3));
            }
        }
        builder.finish(tails);
        if let Some(s2) = short2 {
            assert!(
                s2.used2.len() <= phrase_count,
                "each 2-byte phrase marks at most one short2 key"
            );
        }
        assert!(
            scratch.used3.len() <= long_count,
            "each long phrase occupies at most one new hash3 bucket"
        );
    }

    /// Enter the build phase, clearing `overflow` and `overflow_pending` so every spilled slot is
    /// finalized exactly once via [`PhraseIndexBuilder::finish`].
    fn begin_build<'a>(
        &'a mut self,
        overflow_pending: &'a mut Vec<(u16, HashSlot)>,
    ) -> PhraseIndexBuilder<'a> {
        self.overflow.clear();
        overflow_pending.clear();
        PhraseIndexBuilder {
            index: self,
            overflow_pending,
        }
    }

    /// Binary-search `span` (sorted by `(Reverse(len), word)`) for a phrase of length
    /// `target_len <= 8` matching `word & LEN_MASK[target_len]`.
    #[inline(always)]
    fn binary_search_overflow_short(
        span: &[HashSlot],
        target_len: usize,
        word: u64,
    ) -> Option<(usize, u16)> {
        let target_len_u8: u8 = narrow(target_len);
        let key_word = word & LEN_MASK[target_len];
        let idx =
            span.partition_point(|s| (Reverse(s.len), s.word) < (Reverse(target_len_u8), key_word));
        if let Some(slot) = span.get(idx)
            && slot.len == target_len_u8
            && slot.word == key_word
        {
            return Some((target_len, slot.code));
        }
        None
    }

    #[inline(never)]
    fn match_overflow_fast8<T: PhraseTail + ?Sized>(
        &self,
        bucket: usize,
        word: u64,
        source: &[u8],
        position: usize,
        tails: &T,
    ) -> Option<(usize, u16)> {
        let remaining = source.len() - position;
        let span = &self.overflow[self.overflow_span[bucket].range()];
        if span.len() <= OVERFLOW_BINARY_SEARCH_MIN {
            for slot in span {
                let phrase_len = usize::from(slot.len);
                let matched = if phrase_len <= 8 {
                    ((word ^ slot.word) & LEN_MASK[phrase_len]) == 0
                } else {
                    // Deliberate short-circuit: the length check guards the tail slice, and the
                    // first-word compare rejects most slots before the tail compare.
                    phrase_len <= remaining
                        && word == slot.word
                        && tails.tail_eq(slot, &source[position + 8..position + phrase_len])
                };
                if matched {
                    return Some((phrase_len, slot.code));
                }
            }
            return None;
        }
        let max_len = remaining.min(usize::from(span[0].len));
        let min_len = usize::from(span[span.len() - 1].len);
        for target_len in (min_len..=max_len).rev() {
            if target_len <= 8 {
                if let Some(hit) = Self::binary_search_overflow_short(span, target_len, word) {
                    return Some(hit);
                }
            } else {
                let target_len_u8: u8 = narrow(target_len);
                let target_tail = &source[position + 8..position + target_len];
                let idx = span.partition_point(|s| {
                    match Reverse(s.len)
                        .cmp(&Reverse(target_len_u8))
                        .then_with(|| s.word.cmp(&word))
                    {
                        Ordering::Less => true,
                        Ordering::Greater => false,
                        Ordering::Equal => tails.tail_slice(s) < target_tail,
                    }
                });
                if let Some(slot) = span.get(idx)
                    && slot.len == target_len_u8
                    && slot.word == word
                    && tails.tail_eq(slot, target_tail)
                {
                    return Some((target_len, slot.code));
                }
            }
        }
        None
    }

    #[inline(never)]
    fn match_overflow_tail(
        &self,
        bucket: usize,
        word: u64,
        remaining: usize,
    ) -> Option<(usize, u16)> {
        let span = &self.overflow[self.overflow_span[bucket].range()];
        if span.len() <= OVERFLOW_BINARY_SEARCH_MIN {
            for slot in span {
                let phrase_len = usize::from(slot.len);
                if phrase_len <= remaining && ((word ^ slot.word) & LEN_MASK[phrase_len]) == 0 {
                    return Some((phrase_len, slot.code));
                }
            }
            return None;
        }
        let max_len = remaining.min(usize::from(span[0].len)).min(7);
        let min_len = usize::from(span[span.len() - 1].len);
        for target_len in (min_len..=max_len).rev() {
            if let Some(hit) = Self::binary_search_overflow_short(span, target_len, word) {
                return Some(hit);
            }
        }
        None
    }

    /// Match a `len >= 3` phrase at `source[position..]` where `source.len() - position >= 8` and
    /// `word` holds `source[position..position+8]`.
    #[inline(always)]
    fn match_fast8<T: PhraseTail + ?Sized>(
        &self,
        word: u64,
        source: &[u8],
        position: usize,
        tails: &T,
    ) -> Option<(usize, u16)> {
        let hash_mask = self.hash3.len().checked_sub(1)?;
        let bucket = hash3_bucket((word & 0x00FF_FFFF) as u32, self.hash_shift, hash_mask);
        if ((self.bucket_nonempty[(bucket >> 6) & (BUCKET_BITMAP_WORDS - 1)] >> (bucket & 63)) & 1)
            == 0
        {
            return None;
        }
        let remaining = source.len() - position;
        let slots = &self.hash3[bucket];
        for slot in slots {
            let phrase_len = usize::from(slot.len);
            if phrase_len == 0 {
                break;
            }
            let matched = if phrase_len <= 8 {
                ((word ^ slot.word) & LEN_MASK[phrase_len]) == 0
            } else {
                // Deliberate short-circuit: the length check guards the tail slice, and the
                // first-word compare rejects most slots before the tail compare.
                phrase_len <= remaining
                    && word == slot.word
                    && tails.tail_eq(slot, &source[position + 8..position + phrase_len])
            };
            if matched {
                return Some((phrase_len, slot.code));
            }
        }
        if slots[3].has_overflow {
            return self.match_overflow_fast8(bucket, word, source, position, tails);
        }
        None
    }

    /// Match a `len >= 3` phrase in the `< 8`-byte tail where `remaining >= 3` and
    /// `word = read_le_prefix8(&source[position..])`.
    #[inline(always)]
    fn match_tail(&self, word: u64, remaining: usize) -> Option<(usize, u16)> {
        let hash_mask = self.hash3.len().checked_sub(1)?;
        let bucket = hash3_bucket((word & 0x00FF_FFFF) as u32, self.hash_shift, hash_mask);
        if ((self.bucket_nonempty[(bucket >> 6) & (BUCKET_BITMAP_WORDS - 1)] >> (bucket & 63)) & 1)
            == 0
        {
            return None;
        }
        let slots = &self.hash3[bucket];
        for slot in slots {
            let phrase_len = usize::from(slot.len);
            if phrase_len == 0 {
                break;
            }
            if phrase_len <= remaining && ((word ^ slot.word) & LEN_MASK[phrase_len]) == 0 {
                return Some((phrase_len, slot.code));
            }
        }
        if slots[3].has_overflow {
            return self.match_overflow_tail(bucket, word, remaining);
        }
        None
    }

    /// Longest-match greedy lookup using a 64K direct 2-byte LUT (`source.len() - position >= 8`).
    #[inline(always)]
    pub(super) fn match_fast8_lut<T: PhraseTail + ?Sized>(
        &self,
        source: &[u8],
        position: usize,
        tails: &T,
        single: &[u16; 256],
        short2_lut: Short2Lut<'_>,
    ) -> (usize, u16) {
        let word = u64::from_le_bytes([
            source[position],
            source[position + 1],
            source[position + 2],
            source[position + 3],
            source[position + 4],
            source[position + 5],
            source[position + 6],
            source[position + 7],
        ]);
        if let Some(hit) = self.match_fast8(word, source, position, tails) {
            return hit;
        }
        let pair_code = short2_lut.get((word & 0xFFFF) as usize);
        if pair_code != u16::MAX {
            return (2, pair_code);
        }
        (1, single[(word & 0xFF) as usize])
    }

    /// Longest-match greedy lookup in the `< 8`-byte tail using a 64K direct 2-byte LUT.
    #[inline(always)]
    pub(super) fn match_tail_lut(
        &self,
        source: &[u8],
        position: usize,
        single: &[u16; 256],
        short2_lut: Short2Lut<'_>,
    ) -> (usize, u16) {
        let remaining = source.len() - position;
        if remaining >= 3 {
            let word = read_le_prefix8(&source[position..]);
            if let Some(hit) = self.match_tail(word, remaining) {
                return hit;
            }
            let pair_code = short2_lut.get((word & 0xFFFF) as usize);
            if pair_code != u16::MAX {
                return (2, pair_code);
            }
        } else if remaining == 2 {
            let key = usize::from(source[position]) | (usize::from(source[position + 1]) << 8);
            let pair_code = short2_lut.get(key);
            if pair_code != u16::MAX {
                return (2, pair_code);
            }
        } else {
            // One byte left: only a single-byte code fits.
        }
        (1, single[usize::from(source[position])])
    }

    /// Stream every greedy longest-match `(phrase_len, code)` pair in `source` through `on_match`,
    /// using the 8-byte fast path while `>= 8` bytes remain and the tail matcher for the final
    /// `< 8` bytes.
    #[inline(always)]
    pub(super) fn for_each_match_with_len<T: PhraseTail + ?Sized>(
        &self,
        source: &[u8],
        tails: &T,
        single: &[u16; 256],
        short2_lut: Short2Lut<'_>,
        mut on_match: impl FnMut(usize, u16),
    ) {
        let mut position = 0usize;
        while position + 8 <= source.len() {
            let (len, code) = self.match_fast8_lut(source, position, tails, single, short2_lut);
            on_match(len, code);
            position += len;
        }
        while position < source.len() {
            let (len, code) = self.match_tail_lut(source, position, single, short2_lut);
            on_match(len, code);
            position += len;
        }
    }

    /// Stream every greedy longest-match code in `source` through `on_code`, using the 8-byte
    /// fast path while `>= 8` bytes remain and the tail matcher for the final `< 8` bytes.
    #[inline(always)]
    pub(super) fn for_each_match<T: PhraseTail + ?Sized>(
        &self,
        source: &[u8],
        tails: &T,
        single: &[u16; 256],
        short2_lut: Short2Lut<'_>,
        mut on_code: impl FnMut(u16),
    ) {
        self.for_each_match_with_len(source, tails, single, short2_lut, |_, code| on_code(code));
    }
}

/// Scoped build handle for [`PhraseIndex`] that prevents querying before overflow spans are
/// finalized and prevents double-finalization by consuming `self` in [`Self::finish`].
#[must_use = "call finish() to finalize overflow spans before querying PhraseIndex"]
struct PhraseIndexBuilder<'a> {
    index: &'a mut PhraseIndex,
    overflow_pending: &'a mut Vec<(u16, HashSlot)>,
}

impl PhraseIndexBuilder<'_> {
    #[inline]
    fn insert_slot(&mut self, entry: HashSlot, used3: Option<&mut Vec<u16>>) {
        let bucket = hash3_bucket(
            (entry.word & 0x00FF_FFFF) as u32,
            self.index.hash_shift,
            self.index.hash3.len() - 1,
        );
        let slots = &mut self.index.hash3[bucket];
        if slots[0].len == 0 {
            if let Some(used_buckets) = used3 {
                used_buckets.push(narrow(bucket));
            }
            self.index.bucket_nonempty[bucket >> 6] |= 1u64 << (bucket & 63);
        }
        for slot in slots.iter_mut() {
            if slot.len == 0 {
                *slot = entry;
                return;
            }
        }
        self.overflow_pending.push((narrow(bucket), entry));
    }

    fn finish<T: PhraseTail + ?Sized>(self, tails: &T) {
        finalize_overflow(
            &mut self.index.overflow,
            &mut self.index.overflow_span,
            &mut self.index.hash3,
            self.overflow_pending,
            tails,
        );
    }
}

fn finalize_overflow<T: PhraseTail + ?Sized>(
    overflow: &mut Vec<HashSlot>,
    overflow_span: &mut [OverflowSpan],
    hash3: &mut [[HashSlot; 4]],
    overflow_pending: &mut [(u16, HashSlot)],
    tails: &T,
) {
    if overflow_pending.is_empty() {
        return;
    }
    overflow_pending.sort_unstable_by(|left, right| {
        left.0
            .cmp(&right.0)
            .then_with(|| right.1.len.cmp(&left.1.len))
            .then_with(|| left.1.word.cmp(&right.1.word))
            .then_with(|| {
                if left.1.len > 8 {
                    tails.tail_slice(&left.1).cmp(tails.tail_slice(&right.1))
                } else {
                    Ordering::Equal
                }
            })
    });
    let mut index = 0usize;
    while index < overflow_pending.len() {
        let bucket = overflow_pending[index].0 as usize;
        let start = overflow.len();
        while index < overflow_pending.len() && overflow_pending[index].0 as usize == bucket {
            overflow.push(overflow_pending[index].1);
            index += 1;
        }
        let count = overflow.len() - start;
        overflow_span[bucket] = OverflowSpan {
            start: narrow(start),
            count: narrow(count),
        };
        hash3[bucket][3].has_overflow = true;
    }
    assert_eq!(
        overflow.len(),
        overflow_pending.len(),
        "every pending overflow slot lands in exactly one bucket span"
    );
}

/// One 16-byte hash slot inside a 64-byte 4-way cache-line bucket (`[HashSlot; 4]`).
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct HashSlot {
    /// Leading `min(len, 8)` bytes of the symbol (little-endian, high bytes zero).
    word: u64,
    /// Offset in `table_bytes` (only read by trainer when `len > 8`; unused by
    /// `SymbolTable::table16`).
    offset: u32,
    code: u16,
    /// Exact phrase length (`0` = empty slot; `3..=16` = occupied).
    len: u8,
    /// On `slots[3]`: whether this bucket has lossless overflow entries in `overflow_span[bucket]`
    /// (a `bool` is one byte, so the slot stays 16 bytes).
    has_overflow: bool,
}

/// One bucket's run of slots in [`PhraseIndex::overflow`]: `count` slots from `start`.
#[derive(Debug, Clone, Copy, Default)]
struct OverflowSpan {
    start: u16,
    count: u16,
}

impl OverflowSpan {
    /// The span as an index range into [`PhraseIndex::overflow`].
    #[inline(always)]
    fn range(self) -> Range<usize> {
        let start = usize::from(self.start);
        start..start + usize::from(self.count)
    }
}

/// Zero-cost abstraction for comparing phrase tail bytes (`8..len`) against either a flat
/// training buffer (`[u8]`) or a finalized dictionary's padded table (`[[u8; 16]]`).
pub(super) trait PhraseTail {
    fn tail_slice(&self, slot: &HashSlot) -> &[u8];

    #[inline(always)]
    fn tail_eq(&self, slot: &HashSlot, source_tail: &[u8]) -> bool {
        self.tail_slice(slot) == source_tail
    }
}

impl PhraseTail for [u8] {
    #[inline(always)]
    fn tail_slice(&self, slot: &HashSlot) -> &[u8] {
        let offset = slot.offset as usize;
        &self[offset + 8..offset + usize::from(slot.len)]
    }
}

impl PhraseTail for [[u8; 16]] {
    #[inline(always)]
    fn tail_slice(&self, slot: &HashSlot) -> &[u8] {
        &self[usize::from(slot.code)][8..usize::from(slot.len)]
    }
}

impl PhraseTail for super::SymbolTable {
    #[inline(always)]
    fn tail_slice(&self, slot: &HashSlot) -> &[u8] {
        &self.phrase(usize::from(slot.code))[8..usize::from(slot.len)]
    }
}

#[inline(always)]
fn hash3_bucket(prefix3: u32, shift: u32, mask: usize) -> usize {
    ((prefix3.wrapping_mul(FIBONACCI_HASH_MULTIPLIER) >> shift) as usize) & mask
}

#[inline(always)]
fn read_le_prefix8(slice: &[u8]) -> u64 {
    if slice.len() >= 8 {
        u64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ])
    } else {
        let mut buffer = [0u8; 8];
        buffer[..slice.len()].copy_from_slice(slice);
        u64::from_le_bytes(buffer)
    }
}

/// One trainer phrase: `len` bytes at `offset` in the trainer's flat phrase bytes.
#[derive(Debug, Clone, Copy)]
pub(super) struct PhraseSpan {
    offset: u32,
    len: u8,
}

impl PhraseSpan {
    /// Panics if `len` exceeds a `u8` or `offset` a `u32`: phrases are at most `PHRASE_LEN_MAX`
    /// bytes, and the flat phrase bytes hold at most `SYMBOLS_MAX` phrases.
    #[inline]
    pub(super) fn new(offset: usize, len: usize) -> Self {
        Self {
            offset: narrow(offset),
            len: narrow(len),
        }
    }

    #[inline(always)]
    pub(super) fn offset(self) -> usize {
        self.offset as usize
    }

    #[inline(always)]
    pub(super) fn len(self) -> usize {
        usize::from(self.len)
    }

    /// The phrase's bytes inside `table_bytes`.
    #[inline(always)]
    pub(super) fn bytes(self, table_bytes: &[u8]) -> &[u8] {
        &table_bytes[self.offset()..self.offset() + self.len()]
    }
}

/// Copyable read-only view of the 64K 2-byte LUT paired with an 8 KiB L1D-resident occupancy
/// bitset (`1024 × u64` = 1 bit per 2-byte key).
///
/// Probing the 8 KiB `present` bitset before indexing the 128 KiB `lut` avoids L1D cache-line
/// fetches on bigram misses during `scan_lpm` and `SymbolEncoder`.
#[derive(Clone, Copy)]
pub(super) struct Short2Lut<'a> {
    lut: &'a [u16; 65_536],
    present: &'a [u64; 1024],
}

impl Short2Lut<'_> {
    /// Look up 2-byte key `key` (`0..65_536`), returning its symbol code or `u16::MAX` on miss.
    #[inline(always)]
    pub(super) fn get(self, key: usize) -> u16 {
        let key = key & 0xFFFF;
        if ((self.present[key >> 6] >> (key & 63)) & 1) == 0 {
            return u16::MAX;
        }
        self.lut[key]
    }
}

/// RAII guard returned by [`Short2Scratch::load_short2`] that clears every loaded occupancy bit
/// on drop, even on unwind, so the shared 64K 2-byte LUT stays clean between uses.
pub(super) struct Short2LutGuard<'a> {
    lut: &'a mut [u16; 65_536],
    present: &'a mut [u64; 1024],
    entries: &'a [(u16, u16)],
}

impl Short2LutGuard<'_> {
    #[inline(always)]
    pub(super) fn lut(&self) -> Short2Lut<'_> {
        Short2Lut {
            lut: self.lut,
            present: self.present,
        }
    }
}

impl Drop for Short2LutGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        for &(key, _) in self.entries {
            let idx = usize::from(key);
            self.present[idx >> 6] &= !(1u64 << (idx & 63));
        }
    }
}

/// Reusable 64K direct 2-byte lookup table (`[u16; 65536]`, 128 KiB) guarded by an 8 KiB
/// L1D-resident occupancy bitset (`[u64; 1024]`), shared between symbol training and batch row
/// encoding with `O(used2)` sparse setup/teardown.
#[derive(Debug)]
pub(crate) struct Short2Scratch {
    short2: Box<[u16; 65_536]>,
    present: Box<[u64; 1024]>,
    used2: Vec<u16>,
}

impl Short2Scratch {
    #[must_use]
    pub(crate) fn new() -> Self {
        // `Short2Lut::get` always gates reads on `self.present`, so OS zero-pages suffice without
        // eagerly faulting or memsetting 128 KiB on cold small-page encodes.
        let short2: Box<[u16; 65_536]> = vec![0u16; 65_536]
            .into_boxed_slice()
            .try_into()
            .expect("Short2Scratch::short2 always has exactly 65_536 entries");
        let present: Box<[u64; 1024]> = vec![0u64; 1024]
            .into_boxed_slice()
            .try_into()
            .expect("Short2Scratch::present always has exactly 1024 u64 words");
        Self {
            short2,
            present,
            used2: Vec::with_capacity(1024),
        }
    }

    /// Borrow the 64K 2-byte lookup table and its 8 KiB occupancy bitset for read-only matching.
    #[inline(always)]
    pub(super) fn lut(&self) -> Short2Lut<'_> {
        Short2Lut {
            lut: &self.short2,
            present: &self.present,
        }
    }

    /// Insert one `(key, code)` entry during trainer `PhraseIndex` rebuilds, recording `key` for
    /// sparse teardown.
    #[inline(always)]
    pub(super) fn insert(&mut self, key: u16, code: u16) {
        let idx = usize::from(key);
        let word = &mut self.present[idx >> 6];
        let bit = 1u64 << (idx & 63);
        if (*word & bit) == 0 {
            *word |= bit;
            self.used2.push(key);
        }
        self.short2[idx] = code;
    }

    /// Populate `short2` and its occupancy bitset with `entries`, returning an RAII guard that
    /// clears every loaded bit when dropped.
    #[inline]
    pub(super) fn load_short2<'a>(&'a mut self, entries: &'a [(u16, u16)]) -> Short2LutGuard<'a> {
        assert!(
            self.used2.is_empty(),
            "trainer sparse entries must be cleared before SymbolEncoder loads short2"
        );
        // O(1024) scan is debug-only to keep per-page `load_short2` strictly O(entries.len()).
        debug_assert!(
            self.present.iter().all(|&w| w == 0),
            "Short2Scratch occupancy bitset must be empty before load_short2"
        );
        let lut = &mut *self.short2;
        let present = &mut *self.present;
        for &(key, code) in entries {
            let idx = usize::from(key);
            lut[idx] = code;
            present[idx >> 6] |= 1u64 << (idx & 63);
        }
        Short2LutGuard {
            lut,
            present,
            entries,
        }
    }

    /// Sparse-reset `present` back to all zeros so batch encoding can safely reuse `self`.
    #[inline]
    pub(super) fn clear(&mut self) {
        for &key in &self.used2 {
            let idx = usize::from(key);
            self.present[idx >> 6] &= !(1u64 << (idx & 63));
        }
        self.used2.clear();
    }
}

/// Reusable scratch buffers for sparse-clearing and rebuilding [`PhraseIndex`].
#[derive(Debug)]
pub(super) struct IndexBuildScratch {
    used3: Vec<u16>,
    /// Length-partitioned buckets (`index = len - 3` for `len in 3..=PHRASE_LEN_MAX`) eliminating
    /// `O(N log N)` comparison sorting during [`PhraseIndex::rebuild_from_phrases`].
    by_len: [Vec<HashSlot>; LONG_LEN_BUCKETS],
    overflow_pending: Vec<(u16, HashSlot)>,
}

impl IndexBuildScratch {
    pub(super) fn new() -> Self {
        Self {
            used3: Vec::with_capacity(256),
            by_len: std::array::from_fn(|_| Vec::new()),
            overflow_pending: Vec::with_capacity(64),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phrase_index_large_overflow_binary_search_matches_longest_phrase() {
        // Put > 100 phrases into one 3-byte bucket (`"aaa"`), covering lengths 3..=16 and
        // shared 8-byte prefixes (`"aaaaaaaa"`), so both `match_overflow_fast8` and
        // `match_overflow_tail` exercise the binary-search path.
        let mut table_bytes = Vec::new();
        let mut slices = Vec::new();
        let mut push_phrase = |bytes: &[u8]| {
            let offset = table_bytes.len();
            table_bytes.extend_from_slice(bytes);
            slices.push(PhraseSpan::new(offset, bytes.len()));
        };
        push_phrase(b"aaa");
        for i in 0u8..40 {
            let p4 = [b'a', b'a', b'a', b'0' + (i % 40)];
            push_phrase(&p4);
        }
        for i in 0u8..40 {
            let p8 = [b'a', b'a', b'a', b'a', b'a', b'a', b'a', b'0' + i];
            push_phrase(&p8);
        }
        for i in 0u8..40 {
            let mut p16 = [b'a'; 16];
            p16[8] = b'0' + (i / 10);
            p16[15] = b'0' + (i % 10);
            push_phrase(&p16);
        }

        let mut index = PhraseIndex::with_buckets(64);
        let mut scratch = IndexBuildScratch::new();
        let mut short2 = Short2Scratch::new();
        index.rebuild_from_phrases(
            &mut scratch,
            Some(&mut short2),
            slices
                .iter()
                .enumerate()
                .map(|(id, span)| (narrow(id), narrow(span.offset()), span.bytes(&table_bytes))),
            table_bytes.as_slice(),
        );

        // Exact 16-byte hit with shared 8-byte prefix.
        let src16 = b"aaaaaaaa2aaaaaa7zzzz";
        let w16 = read_le_prefix8(src16);
        let (len16, code16) = index
            .match_fast8(w16, src16, 0, table_bytes.as_slice())
            .expect("16-byte match");
        assert_eq!(len16, 16);
        assert_eq!(
            slices[usize::from(code16)].bytes(&table_bytes),
            &src16[..16]
        );

        // Miss on 16-byte and 8-byte, falls back to 3-byte `"aaa"`.
        let src_miss = b"aaaaaaaa99999999zzzz";
        let w_miss = read_le_prefix8(src_miss);
        let (len3, code3) = index
            .match_fast8(w_miss, src_miss, 0, table_bytes.as_slice())
            .expect("3-byte fallback");
        assert_eq!(len3, 3);
        assert_eq!(slices[usize::from(code3)].bytes(&table_bytes), b"aaa");

        // Tail path (`remaining < 8`): 4-byte hit and 3-byte fallback.
        let tail_hit = b"aaa5xx";
        let (tlen4, tcode4) = index
            .match_tail(read_le_prefix8(tail_hit), tail_hit.len())
            .expect("tail 4-byte match");
        assert_eq!(tlen4, 4);
        assert_eq!(slices[usize::from(tcode4)].bytes(&table_bytes), b"aaa5");

        let tail_miss = b"aaa~xx";
        let (tlen3, tcode3) = index
            .match_tail(read_le_prefix8(tail_miss), tail_miss.len())
            .expect("tail 3-byte fallback");
        assert_eq!(tlen3, 3);
        assert_eq!(slices[usize::from(tcode3)].bytes(&table_bytes), b"aaa");
    }

    fn overflow_parity_fixture() -> (Vec<u8>, Vec<PhraseSpan>, [u16; 256]) {
        let mut table_bytes = Vec::new();
        let mut slices = Vec::new();
        let mut push_phrase = |bytes: &[u8]| {
            let offset = table_bytes.len();
            table_bytes.extend_from_slice(bytes);
            slices.push(PhraseSpan::new(offset, bytes.len()));
        };
        // Mix 2B, 3B, 4B, 8B, and 16B phrases sharing 3-byte and 8-byte prefixes, added in
        // ascending length order so incremental insertion must evict shorter slots into overflow.
        push_phrase(b"ab");
        push_phrase(b"aaa");
        for i in 0u8..8 {
            push_phrase(&[b'a', b'a', b'a', b'0' + i]);
        }
        for i in 0u8..8 {
            push_phrase(&[b'a', b'a', b'a', b'a', b'a', b'a', b'a', b'0' + i]);
        }
        for i in 0u8..20 {
            let mut p16 = [b'a'; 16];
            p16[8] = b'0' + (i / 10);
            p16[15] = b'0' + (i % 10);
            push_phrase(&p16);
        }
        push_phrase(b"xyz123456");

        let mut single = [0u16; 256];
        for (b, slot) in single.iter_mut().enumerate() {
            *slot = narrow(b);
        }
        (table_bytes, slices, single)
    }

    const PARITY_PROBES: &[&[u8]] = &[
        b"ab_tail",
        b"aaa3_extra_bytes",
        b"aaaaaaa5_more_bytes",
        b"aaaaaaaa1aaaaaa7zzzz",
        b"aaaaaaaa99999999zzzz",
        b"xyz123456_end",
        b"aaa4xx",
    ];

    #[test]
    fn remap_codes_matches_table16_rebuild() {
        let (table_bytes, slices, single) = overflow_parity_fixture();
        let n = slices.len();
        let old_to_new: Vec<u16> = (0..n).map(|i| narrow(n - 1 - i)).collect();
        let mut table16 = vec![[0u8; 16]; n];
        for (old_id, span) in slices.iter().enumerate() {
            let new_id = usize::from(old_to_new[old_id]);
            table16[new_id][..span.len()].copy_from_slice(span.bytes(&table_bytes));
        }

        let mut ref_index = PhraseIndex::with_buckets(64);
        let mut ref_scratch = IndexBuildScratch::new();
        let mut ref_short2 = Short2Scratch::new();
        ref_index.rebuild_from_phrases(
            &mut ref_scratch,
            Some(&mut ref_short2),
            slices
                .iter()
                .enumerate()
                .map(|(id, span)| (narrow(id), narrow(span.offset()), span.bytes(&table_bytes))),
            table_bytes.as_slice(),
        );

        let mut remapped = ref_index.clone();
        remapped.remap_codes(&ref_scratch, &old_to_new);
        for &probe in PARITY_PROBES {
            let (mut ref_out, mut remap_out) = (Vec::new(), Vec::new());
            ref_index.for_each_match_with_len(
                probe,
                table_bytes.as_slice(),
                &single,
                ref_short2.lut(),
                |len, code| {
                    let mapped = if len >= 3 {
                        old_to_new[usize::from(code)]
                    } else {
                        code
                    };
                    ref_out.push((len, mapped));
                },
            );
            remapped.for_each_match_with_len(
                probe,
                table16.as_slice(),
                &single,
                ref_short2.lut(),
                |len, code| remap_out.push((len, code)),
            );
            assert_eq!(remap_out, ref_out, "remap_codes parity failed on {probe:?}");
        }
    }

    #[test]
    fn short2_scratch_occupancy_bitset_insert_clear_and_guard_drop() {
        let mut s2 = Short2Scratch::new();
        assert_eq!(s2.lut().get(0), u16::MAX);
        assert_eq!(s2.lut().get(0xFFFF), u16::MAX);

        // Trainer insert + overwrite + sparse clear.
        s2.insert(0, 10);
        s2.insert(63, 11);
        s2.insert(64, 12);
        s2.insert(0xFFFF, 13);
        s2.insert(63, 99); // overwrite existing key
        assert_eq!(s2.used2.len(), 4);
        assert_eq!(s2.lut().get(0), 10);
        assert_eq!(s2.lut().get(63), 99);
        assert_eq!(s2.lut().get(64), 12);
        assert_eq!(s2.lut().get(0xFFFF), 13);
        assert_eq!(s2.lut().get(1), u16::MAX);
        assert_eq!(s2.lut().get(62), u16::MAX);

        s2.clear();
        assert!(s2.used2.is_empty());
        for k in [0usize, 1, 63, 64, 0xFFFF] {
            assert_eq!(s2.lut().get(k), u16::MAX);
        }

        // RAII guard load + drop leaves bitset completely clean.
        let entries = [(0x0102u16, 42u16), (0x8001, 77), (0xFFFF, 300)];
        {
            let guard = s2.load_short2(&entries);
            let lut = guard.lut();
            assert_eq!(lut.get(0x0102), 42);
            assert_eq!(lut.get(0x8001), 77);
            assert_eq!(lut.get(0xFFFF), 300);
            assert_eq!(lut.get(0x0103), u16::MAX);
        }
        for k in [0x0102usize, 0x8001, 0xFFFF] {
            assert_eq!(s2.lut().get(k), u16::MAX);
        }
    }
}
