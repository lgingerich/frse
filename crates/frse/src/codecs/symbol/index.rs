//! Shared O(1) lossless 4-way cache-line `PhraseIndex` (+ overflow) + `Short2Map` phrase matcher.
//!
//! Used by both the multi-round trainer ([`super::train`]) and the production greedy encoder
//! ([`super::encode`]) so phrase lookup logic exists in exactly one place.

use std::cmp::Reverse;
use std::ops::Range;

use super::{LEN_MASK, SYMBOLS_MAX, SymbolTable};
use crate::util::bytes::FIBONACCI_HASH_MULTIPLIER;
use crate::util::narrow;

/// Lossless 4-way cache-line hash-of-3-bytes (+ overflow) index for phrases of length `3..=16`.
#[derive(Debug, Clone)]
pub(super) struct PhraseIndex {
    /// L1d occupancy bitmap (`1 bit/bucket`, 64B-512B) to skip empty buckets in 1 cycle.
    bucket_nonempty: Vec<u64>,
    /// 4-way cache-line direct hash table keyed by first 3 bytes (sorted longest-first).
    hash3: Vec<[HashSlot; 4]>,
    /// Each bucket's run of lossless `overflow` slots (touched only if `slots[3].has_overflow`).
    overflow_span: Vec<OverflowSpan>,
    /// Flat overflow slots sorted longest-first within each bucket span.
    overflow: Vec<HashSlot>,
    /// `bucket_count - 1` (a power of two minus one).
    hash_mask: u32,
    hash_shift: u32,
}

impl PhraseIndex {
    pub(super) fn empty() -> Self {
        Self {
            bucket_nonempty: vec![0u64; 1],
            hash3: vec![[HashSlot::default(); 4]; 1],
            overflow_span: vec![OverflowSpan::default(); 1],
            overflow: Vec::new(),
            hash_mask: 0,
            hash_shift: 24,
        }
    }

    pub(super) fn with_buckets(bucket_count: usize) -> Self {
        assert!(
            bucket_count.is_power_of_two(),
            "hash_mask = bucket_count - 1 needs a power of two"
        );
        assert!(
            bucket_count >= 64,
            "bucket_nonempty holds one u64 word per 64 buckets"
        );
        Self {
            bucket_nonempty: vec![0u64; bucket_count >> 6],
            hash3: vec![[HashSlot::default(); 4]; bucket_count],
            overflow_span: vec![OverflowSpan::default(); bucket_count],
            overflow: Vec::with_capacity(512),
            hash_mask: narrow(bucket_count - 1),
            hash_shift: 32 - bucket_count.trailing_zeros(),
        }
    }

    /// Build a fresh `PhraseIndex` directly from a finalized [`SymbolTable`]'s `table16` entries.
    pub(super) fn build_from_symbol_table(
        symbol_table: &SymbolTable,
        long_symbols: &mut [(u8, u16)],
    ) -> Self {
        assert!(
            symbol_table.symbol_count > 0,
            "SymbolEncoder::from_symbol_table returns early for an empty table"
        );
        assert!(
            long_symbols.len() <= usize::from(symbol_table.symbol_count),
            "long symbols are a subset of the table's symbols"
        );
        // About two 4-way buckets per phrase for small and medium tables and one for the largest,
        // which keeps most phrases in their home bucket. Lookups stay lossless at any size
        // (full buckets spill to `overflow`), so this only trades memory for probe length.
        let bucket_count: usize = if symbol_table.symbol_count <= 256 {
            512
        } else if symbol_table.symbol_count <= 1024 {
            2048
        } else {
            SYMBOLS_MAX
        };
        let mut index = Self::with_buckets(bucket_count);
        let mut overflow_pending = Vec::new();
        long_symbols.sort_unstable_by_key(|entry| Reverse(entry.0));
        let mut builder = index.begin_build(&mut overflow_pending);
        for &(len_u8, code) in long_symbols.iter() {
            let phrase = symbol_table.phrase(usize::from(code));
            let word = read_le_prefix8(phrase);
            builder.insert_slot(
                HashSlot {
                    word,
                    offset: 0,
                    code,
                    len: len_u8,
                    has_overflow: false,
                },
                None,
            );
        }
        builder.finish();
        index
    }

    /// Sparse-clear and rebuild both `self` and `scratch.short2` from
    /// `(table_bytes, symbol_slices)`.
    pub(super) fn rebuild_sparse(
        &mut self,
        scratch: &mut IndexScratch,
        table_bytes: &[u8],
        symbol_slices: &[PhraseSpan],
    ) {
        assert!(
            symbol_slices.len() <= SYMBOLS_MAX,
            "the trainer holds at most SYMBOLS_MAX phrases, so ids fit a 12-bit code"
        );
        scratch.clear_short2();
        for &bucket_u16 in &scratch.used3 {
            let bucket = usize::from(bucket_u16);
            self.hash3[bucket] = [HashSlot::default(); 4];
            self.overflow_span[bucket] = OverflowSpan::default();
            self.bucket_nonempty[bucket >> 6] &= !(1u64 << (bucket & 63));
        }
        scratch.used3.clear();
        scratch.long_symbols.clear();

        for (id, span) in symbol_slices.iter().enumerate() {
            // The trainer holds at most `SYMBOLS_MAX` phrases, so ids fit a `u16` code.
            let code: u16 = narrow(id);
            match span.len {
                // Single-byte phrases resolve through the direct byte table instead.
                0 | 1 => {}
                2 => {
                    let phrase = span.bytes(table_bytes);
                    let key = u16::from(phrase[0]) | (u16::from(phrase[1]) << 8);
                    if scratch.short2[usize::from(key)] == u16::MAX {
                        scratch.used2.push(key);
                    }
                    scratch.short2[usize::from(key)] = code;
                }
                3.. => scratch.long_symbols.push((span.len, code, span.offset)),
            }
        }
        scratch
            .long_symbols
            .sort_unstable_by_key(|entry| Reverse(entry.0));
        let mut builder = self.begin_build(&mut scratch.overflow_pending);
        for &(len_u8, code, offset_u32) in &scratch.long_symbols {
            let offset = offset_u32 as usize;
            let len = usize::from(len_u8);
            let word = read_le_prefix8(&table_bytes[offset..offset + len]);
            builder.insert_slot(
                HashSlot {
                    word,
                    offset: offset_u32,
                    code,
                    len: len_u8,
                    has_overflow: false,
                },
                Some(&mut scratch.used3),
            );
        }
        builder.finish();
        assert!(
            scratch.used2.len() <= symbol_slices.len(),
            "each 2-byte phrase marks at most one short2 key"
        );
        assert!(
            scratch.used3.len() <= scratch.long_symbols.len(),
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
        for slot in &self.overflow[self.overflow_span[bucket].range()] {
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
        None
    }

    #[inline(never)]
    fn match_overflow_tail(
        &self,
        bucket: usize,
        word: u64,
        remaining: usize,
    ) -> Option<(usize, u16)> {
        for slot in &self.overflow[self.overflow_span[bucket].range()] {
            let phrase_len = usize::from(slot.len);
            if phrase_len <= remaining && ((word ^ slot.word) & LEN_MASK[phrase_len]) == 0 {
                return Some((phrase_len, slot.code));
            }
        }
        None
    }

    /// Match a `len >= 3` phrase at `source[position..]` where `source.len() - position >= 8` and
    /// `word` holds `source[position..position+8]`.
    #[inline(always)]
    pub(super) fn match_fast8<T: PhraseTail + ?Sized>(
        &self,
        word: u64,
        source: &[u8],
        position: usize,
        tails: &T,
    ) -> Option<(usize, u16)> {
        let bucket = hash3_bucket((word & 0x00FF_FFFF) as u32, self.hash_shift, self.hash_mask);
        if ((self.bucket_nonempty[bucket >> 6] >> (bucket & 63)) & 1) == 0 {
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
    pub(super) fn match_tail(&self, word: u64, remaining: usize) -> Option<(usize, u16)> {
        let bucket = hash3_bucket((word & 0x00FF_FFFF) as u32, self.hash_shift, self.hash_mask);
        if ((self.bucket_nonempty[bucket >> 6] >> (bucket & 63)) & 1) == 0 {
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
    pub(super) fn match_fast8_lut(
        &self,
        source: &[u8],
        position: usize,
        table_bytes: &[u8],
        single: &[u16; 256],
        short2_lut: &[u16],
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
        if let Some(hit) = self.match_fast8(word, source, position, table_bytes) {
            return hit;
        }
        let pair_code = short2_lut[(word & 0xFFFF) as usize];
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
        short2_lut: &[u16],
    ) -> (usize, u16) {
        let remaining = source.len() - position;
        if remaining >= 3 {
            let word = read_le_prefix8(&source[position..]);
            if let Some(hit) = self.match_tail(word, remaining) {
                return hit;
            }
            let pair_code = short2_lut[(word & 0xFFFF) as usize];
            if pair_code != u16::MAX {
                return (2, pair_code);
            }
        } else if remaining == 2 {
            let key = usize::from(source[position]) | (usize::from(source[position + 1]) << 8);
            let pair_code = short2_lut[key];
            if pair_code != u16::MAX {
                return (2, pair_code);
            }
        } else {
            // One byte left: only a single-byte code fits.
        }
        (1, single[usize::from(source[position])])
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
            self.index.hash_mask,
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

    fn finish(self) {
        if self.overflow_pending.is_empty() {
            return;
        }
        self.overflow_pending.sort_unstable_by(|left, right| {
            left.0
                .cmp(&right.0)
                .then_with(|| right.1.len.cmp(&left.1.len))
        });
        let mut index = 0usize;
        while index < self.overflow_pending.len() {
            let bucket = self.overflow_pending[index].0 as usize;
            let start = self.index.overflow.len();
            while index < self.overflow_pending.len()
                && self.overflow_pending[index].0 as usize == bucket
            {
                self.index.overflow.push(self.overflow_pending[index].1);
                index += 1;
            }
            let count = self.index.overflow.len() - start;
            self.index.overflow_span[bucket] = OverflowSpan {
                start: narrow(start),
                count: narrow(count),
            };
            self.index.hash3[bucket][3].has_overflow = true;
        }
        assert_eq!(
            self.index.overflow.len(),
            self.overflow_pending.len(),
            "every pending overflow slot lands in exactly one bucket span"
        );
    }
}

/// One 16-byte hash slot inside a 64-byte 4-way cache-line bucket (`[HashSlot; 4]`).
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct HashSlot {
    /// Leading `min(len, 8)` bytes of the symbol (little-endian, high bytes zero).
    pub(super) word: u64,
    /// Offset in `table_bytes` (only read by trainer when `len > 8`; unused by
    /// `SymbolTable::table16`).
    pub(super) offset: u32,
    pub(super) code: u16,
    /// Exact phrase length (`0` = empty slot; `3..=16` = occupied).
    pub(super) len: u8,
    /// On `slots[3]`: whether this bucket has lossless overflow entries in `overflow_span[bucket]`
    /// (a `bool` is one byte, so the slot stays 16 bytes).
    pub(super) has_overflow: bool,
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
    fn tail_eq(&self, slot: &HashSlot, source_tail: &[u8]) -> bool;
}

impl PhraseTail for [u8] {
    #[inline(always)]
    fn tail_eq(&self, slot: &HashSlot, source_tail: &[u8]) -> bool {
        let offset = slot.offset as usize;
        self[offset + 8..offset + usize::from(slot.len)] == *source_tail
    }
}

impl PhraseTail for [[u8; 16]] {
    #[inline(always)]
    fn tail_eq(&self, slot: &HashSlot, source_tail: &[u8]) -> bool {
        self[usize::from(slot.code)][8..usize::from(slot.len)] == *source_tail
    }
}

#[inline(always)]
pub(super) fn hash3_bucket(prefix3: u32, shift: u32, mask: u32) -> usize {
    ((prefix3.wrapping_mul(FIBONACCI_HASH_MULTIPLIER) >> shift) & mask) as usize
}

#[inline(always)]
pub(super) fn read_le_prefix8(slice: &[u8]) -> u64 {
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

/// Compact L1d-resident open-addressed 2-byte LUT (`(key16 << 16) | code16`, `u32::MAX` = empty).
#[derive(Debug, Clone)]
pub(super) struct Short2Map {
    slots: Vec<u32>,
    /// `capacity - 1`; the capacity is a power of two of at most 8192.
    mask: u32,
    shift: u32,
}

impl Short2Map {
    pub(super) fn empty() -> Self {
        Self {
            slots: vec![u32::MAX],
            mask: 0,
            shift: 0,
        }
    }

    pub(super) fn build(entries: &[(u16, u16)]) -> Self {
        if entries.is_empty() {
            return Self::empty();
        }
        let capacity = (entries.len() * 4).next_power_of_two().clamp(64, 8192);
        // At most `SYMBOLS_MAX` entries against a capacity of at least `min(4 * entries, 8192)`
        // leaves an empty slot, which bounds every probe sequence in `build` and `get`.
        assert!(
            entries.len() < capacity,
            "at most SYMBOLS_MAX 2-byte symbols always leave an empty Short2Map slot"
        );
        let mask: u32 = narrow(capacity - 1);
        let shift = 32 - capacity.trailing_zeros();
        let mut slots = vec![u32::MAX; capacity];
        'entries: for &(key16, code) in entries {
            let key = u32::from(key16);
            let mut slot_index =
                ((key.wrapping_mul(FIBONACCI_HASH_MULTIPLIER) >> shift) & mask) as usize;
            for _ in 0..capacity {
                let current = slots[slot_index];
                if current == u32::MAX || (current >> 16) == key {
                    slots[slot_index] = (key << 16) | u32::from(code);
                    continue 'entries;
                }
                slot_index = (slot_index + 1) & mask as usize;
            }
            unreachable!("Short2Map always has an empty slot (asserted above)");
        }
        Self { slots, mask, shift }
    }

    #[inline(always)]
    pub(super) fn get(&self, key16: u32) -> u16 {
        let mut slot_index =
            ((key16.wrapping_mul(FIBONACCI_HASH_MULTIPLIER) >> self.shift) & self.mask) as usize;
        for _ in 0..self.slots.len() {
            let entry = self.slots[slot_index];
            if entry == u32::MAX {
                return u16::MAX;
            }
            if (entry >> 16) == key16 {
                return (entry & 0xFFFF) as u16;
            }
            slot_index = (slot_index + 1) & self.mask as usize;
        }
        unreachable!("Short2Map::build leaves at least one empty slot")
    }
}

/// RAII guard returned by [`IndexScratch::load_short2`] that restores every loaded key back to
/// `u16::MAX` on drop, even on unwind, so the shared 64K 2-byte LUT stays clean between uses.
pub(super) struct Short2LutGuard<'a> {
    lut: &'a mut [u16],
    entries: &'a [(u16, u16)],
}

impl Short2LutGuard<'_> {
    #[inline(always)]
    pub(super) fn lut(&self) -> &[u16] {
        self.lut
    }
}

impl Drop for Short2LutGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        for &(key, _) in self.entries {
            self.lut[usize::from(key)] = u16::MAX;
        }
    }
}

/// Reusable scratch buffers for sparse-clearing [`PhraseIndex`] across training rounds
/// and sharing the 64K direct 2-byte LUT with batch row encoding.
pub(super) struct IndexScratch {
    short2: Vec<u16>,
    used2: Vec<u16>,
    used3: Vec<u16>,
    long_symbols: Vec<(u8, u16, u32)>,
    overflow_pending: Vec<(u16, HashSlot)>,
}

impl IndexScratch {
    pub(super) fn new() -> Self {
        Self {
            short2: vec![u16::MAX; 65_536],
            used2: Vec::with_capacity(1024),
            used3: Vec::with_capacity(2048),
            long_symbols: Vec::with_capacity(SYMBOLS_MAX),
            overflow_pending: Vec::with_capacity(512),
        }
    }

    /// Borrow the 64K 2-byte lookup table for read-only matching during training.
    #[inline(always)]
    pub(super) fn short2_lut(&self) -> &[u16] {
        &self.short2
    }

    /// Populate `short2` with `entries` and return an RAII guard that resets them to `u16::MAX`
    /// when dropped.
    #[inline]
    pub(super) fn load_short2<'a>(&'a mut self, entries: &'a [(u16, u16)]) -> Short2LutGuard<'a> {
        let lut = &mut self.short2[..];
        for &(key, code) in entries {
            lut[usize::from(key)] = code;
        }
        Short2LutGuard { lut, entries }
    }

    /// Sparse-reset `short2` back to all `u16::MAX` so batch encoding can safely reuse it.
    #[inline]
    pub(super) fn clear_short2(&mut self) {
        for &key in &self.used2 {
            self.short2[usize::from(key)] = u16::MAX;
        }
        self.used2.clear();
    }
}
