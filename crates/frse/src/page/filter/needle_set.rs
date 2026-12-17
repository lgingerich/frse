//! Fast `O(1)` `IN`-list membership sets and 16-byte prefix indices for compressed-domain filter
//! pushdown (`Direct + Symbol`, `Direct + Radix`, `Direct + RowLz`, and decoded fallback).

use crate::util::bytes::{ascii_lower_word, mask_popcount, slices_eq_case};
use crate::util::{narrow, u64_to_usize};

/// Break-even needle count above which [`NeedleSet`] switches from linear scan to open-addressed
/// hashing. At `<= 4` needles, expected `<= 2` length-guarded comparisons beat table build + hash;
/// at `>= 5` needles (especially fixed-length codes/UUIDs), `O(1)` probing wins decisively.
pub(super) const NEEDLE_HASH_SET_MIN: usize = 5;

const EMPTY_SLOT_INDEX: u32 = u32::MAX;

/// Fast 8-byte word-wise 64-bit hash with Murmur3 `fmix64` avalanche for `IN`-list hash sets
/// (`~0.4 cycles/byte` vs `~3 cycles/byte` for byte-wise FNV-1a).
#[inline]
#[must_use]
fn fast_hash_bytes<const IGNORE_ASCII_CASE: bool>(bytes: &[u8]) -> u64 {
    const HASH_K: u64 = 0x517C_C1B7_2722_0A95;
    let mut h = (bytes.len() as u64).wrapping_mul(HASH_K);
    let (chunks, tail) = bytes.as_chunks::<8>();
    for chunk in chunks {
        let mut w = u64::from_le_bytes(*chunk);
        if IGNORE_ASCII_CASE {
            w = ascii_lower_word(w);
        }
        h = (h.rotate_left(5) ^ w).wrapping_mul(HASH_K);
    }
    if !tail.is_empty() {
        let mut buf = [0u8; 8];
        buf[..tail.len()].copy_from_slice(tail);
        let mut w = u64::from_le_bytes(buf);
        if IGNORE_ASCII_CASE {
            w = ascii_lower_word(w);
        }
        h = (h.rotate_left(5) ^ w).wrapping_mul(HASH_K);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    h
}

/// Fast 64-bit integer mixer (single full-avalanche Murmur3 `fmix64` round) for 1-word Bloom
/// prefiltering.
#[inline(always)]
const fn mix64(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^ (x >> 33)
}

#[inline(always)]
fn read_window_word_checked<const IGNORE_ASCII_CASE: bool>(
    bytes: &[u8],
    width: u8,
    from_end: bool,
    offset: usize,
) -> Option<u64> {
    let w = if width == 8 {
        let off = if from_end {
            bytes.len().checked_sub(8 + offset)?
        } else {
            offset
        };
        u64::from_le_bytes(*bytes.get(off..)?.first_chunk::<8>()?)
    } else {
        let off = if from_end {
            bytes.len().checked_sub(4 + offset)?
        } else {
            offset
        };
        u64::from(u32::from_le_bytes(*bytes.get(off..)?.first_chunk::<4>()?))
    };
    Some(if IGNORE_ASCII_CASE {
        ascii_lower_word(w)
    } else {
        w
    })
}

/// Select the highest-diversity 4- or 8-byte anchor `(width, from_end, offset)` among head, tail,
/// pre-tail, and middle positions across `count` needles of length `>= min_len`.
fn choose_window_anchor<'a, const IGNORE_ASCII_CASE: bool>(
    count: usize,
    min_len: usize,
    mut get: impl FnMut(usize) -> &'a [u8],
) -> (u8, bool, u32) {
    let width: u8 = if min_len >= 8 { 8 } else { 4 };
    if count <= 1 {
        return (width, false, 0);
    }
    let w_usize = usize::from(width);
    let mut cands = [(false, 0usize); 4];
    let mut n_cands = 2usize;
    cands[0] = (false, 0);
    cands[1] = (true, 0);
    if min_len >= w_usize * 2 {
        cands[n_cands] = (true, w_usize);
        n_cands += 1;
    }
    if min_len > w_usize * 2 {
        let mid = (min_len - w_usize) / 2;
        if let Ok(mid_u32) = u32::try_from(mid) {
            cands[n_cands] = (false, mid_u32 as usize);
            n_cands += 1;
        }
    }
    let mut sketches = [[0u64; 4]; 4];
    for i in 0..count {
        let s = get(i);
        for c in 0..n_cands {
            let (fe, off) = cands[c];
            let w = read_window_word_checked::<IGNORE_ASCII_CASE>(s, width, fe, off)
                .expect("needle length >= anchor width + offset");
            let h = mix64(w);
            sketches[c][(h & 3) as usize] |= 1u64 << ((h >> 2) & 63);
        }
    }
    let mut best_idx = 0usize;
    let mut best_pop = mask_popcount(sketches[0]);
    for (c, &sk) in sketches.iter().enumerate().take(n_cands).skip(1) {
        let pop = mask_popcount(sk);
        if pop > best_pop {
            best_pop = pop;
            best_idx = c;
        }
    }
    let (from_end, offset) = cands[best_idx];
    (
        width,
        from_end,
        u32::try_from(offset).expect("WordBloom anchor offset fits in u32"),
    )
}

/// L1-resident register-blocked Bloom filter (2 bits inside one `u64` word, capped at 4 KiB) over
/// the highest-diversity 4- or 8-byte window among head, tail, pre-tail, and middle anchors.
///
/// Rejects >99% of non-matching rows with a single unaligned word load + L1 bit test before
/// hashing the full row slice, even when rows share both a common prefix and a common suffix
/// (e.g., URLs ending in `.json` or paths ending in `.log.gz`).
struct WordBloom {
    words: Vec<u64>,
    mask: u64,
    /// `4` = 4-byte window, `8` = 8-byte window.
    width: u8,
    from_end: bool,
    /// Byte offset from the chosen anchor (`0..=min_len - width`).
    offset: u32,
}

impl WordBloom {
    #[inline(always)]
    fn insert_word(words: &mut [u64], mask: u64, word: u64) {
        let h = mix64(word);
        let idx = u64_to_usize(h & mask);
        let bits = (1u64 << ((h >> 24) & 63)) | (1u64 << ((h >> 32) & 63));
        words[idx] |= bits;
    }

    fn build<'a, const IGNORE_ASCII_CASE: bool>(
        count: usize,
        min_len: usize,
        mut get: impl FnMut(usize) -> &'a [u8],
    ) -> Self {
        let (width, from_end, offset) =
            choose_window_anchor::<IGNORE_ASCII_CASE>(count, min_len, &mut get);
        // Capped at 512 u64s (4 KiB) to stay L1d-resident; at K=200 gives ~0.015% FP rate.
        let num_words = (count.saturating_mul(2)).next_power_of_two().clamp(16, 512);
        let mask = (num_words - 1) as u64;
        let mut words = vec![0u64; num_words];
        for i in 0..count {
            let w = read_window_word_checked::<IGNORE_ASCII_CASE>(
                get(i),
                width,
                from_end,
                offset as usize,
            )
            .expect("needle length >= anchor width + offset");
            Self::insert_word(&mut words, mask, w);
        }
        Self {
            words,
            mask,
            width,
            from_end,
            offset,
        }
    }

    #[inline(always)]
    fn may_contain<const IGNORE_ASCII_CASE: bool>(&self, bytes: &[u8]) -> bool {
        let Some(w) = read_window_word_checked::<IGNORE_ASCII_CASE>(
            bytes,
            self.width,
            self.from_end,
            self.offset as usize,
        ) else {
            return false;
        };
        bloom_word_may_hit(&self.words, self.mask, w)
    }
}

/// Fast single-word prefilter for `IN` membership sets:
/// - `Small` (`1..=4` needles, `min_len >= 4`): compares 1 loaded word against 4 register-resident
///   anchor words with zero heap allocation, zero hashing, and zero `memcmp` on misses.
/// - `Bloom` (`>= 5` needles, `min_len >= 4`): L1-resident register-blocked [`WordBloom`].
/// - `Disabled` (`count == 0` or `min_len < 4`).
enum WordPrefilter {
    Disabled,
    Small {
        anchors: [u64; 4],
        width: u8,
        from_end: bool,
        offset: u32,
    },
    Bloom(WordBloom),
}

impl WordPrefilter {
    fn build<'a, const IGNORE_ASCII_CASE: bool>(
        count: usize,
        min_len: usize,
        mut get: impl FnMut(usize) -> &'a [u8],
    ) -> Self {
        if count == 0 || min_len < 4 {
            return Self::Disabled;
        }
        if count < NEEDLE_HASH_SET_MIN {
            let (width, from_end, offset) =
                choose_window_anchor::<IGNORE_ASCII_CASE>(count, min_len, &mut get);
            let mut anchors = [0u64; 4];
            let first = read_window_word_checked::<IGNORE_ASCII_CASE>(
                get(0),
                width,
                from_end,
                offset as usize,
            )
            .expect("needle length >= anchor width + offset");
            anchors.fill(first);
            for (i, slot) in anchors.iter_mut().enumerate().take(count).skip(1) {
                *slot = read_window_word_checked::<IGNORE_ASCII_CASE>(
                    get(i),
                    width,
                    from_end,
                    offset as usize,
                )
                .expect("needle length >= anchor width + offset");
            }
            return Self::Small {
                anchors,
                width,
                from_end,
                offset,
            };
        }
        Self::Bloom(WordBloom::build::<IGNORE_ASCII_CASE>(count, min_len, get))
    }

    #[inline(always)]
    fn may_contain<const IGNORE_ASCII_CASE: bool>(&self, bytes: &[u8]) -> bool {
        match self {
            Self::Disabled => true,
            Self::Small {
                anchors,
                width,
                from_end,
                offset,
            } => {
                let Some(w) = read_window_word_checked::<IGNORE_ASCII_CASE>(
                    bytes,
                    *width,
                    *from_end,
                    *offset as usize,
                ) else {
                    return false;
                };
                (w == anchors[0]) | (w == anchors[1]) | (w == anchors[2]) | (w == anchors[3])
            }
            Self::Bloom(bloom) => bloom.may_contain::<IGNORE_ASCII_CASE>(bytes),
        }
    }
}

#[derive(Clone, Copy)]
struct NeedleSlot {
    hash: u64,
    index: u32,
    len: u32,
}

impl NeedleSlot {
    const EMPTY: Self = Self {
        hash: 0,
        index: EMPTY_SLOT_INDEX,
        len: 0,
    };
}

#[derive(Clone, Copy)]
struct LenFilter {
    mask: u64,
    min: u64,
    max: u64,
}

impl LenFilter {
    const EMPTY: Self = Self {
        mask: 0,
        min: u64::MAX,
        max: 0,
    };

    #[inline(always)]
    fn record(&mut self, len: usize) {
        self.mask |= 1u64 << len.min(63);
        let len_u64 = len as u64;
        if len_u64 < self.min {
            self.min = len_u64;
        }
        if len_u64 > self.max {
            self.max = len_u64;
        }
    }

    #[inline(always)]
    const fn may_match(self, len: usize) -> bool {
        let len_u64 = len as u64;
        let bit = if len < 63 { len } else { 63 };
        len_u64 >= self.min && len_u64 <= self.max && ((self.mask >> bit) & 1) != 0
    }
}

/// Fast `O(1)` membership set over borrowed byte slices for `IN (v1, ..., vK)` pushdown,
/// supporting both exact and ASCII case-insensitive matching with a 64-bit length prefilter mask.
pub(super) struct NeedleSet<'a, const IGNORE_ASCII_CASE: bool> {
    needles: &'a [&'a [u8]],
    slots: Vec<NeedleSlot>,
    prefilter: WordPrefilter,
    mask: u64,
    lens: LenFilter,
}

impl<'a, const IGNORE_ASCII_CASE: bool> NeedleSet<'a, IGNORE_ASCII_CASE> {
    /// Build a membership set over `needles`. Uses zero-allocation register-resident anchor
    /// prefiltering + linear verification for `< NEEDLE_HASH_SET_MIN` needles and a `<= 50%`
    /// load-factor open-addressed hash table with a [`WordBloom`] prefilter above.
    #[must_use]
    pub(super) fn new(needles: &'a [&'a [u8]]) -> Self {
        if needles.is_empty() {
            return Self {
                needles,
                slots: Vec::new(),
                prefilter: WordPrefilter::Disabled,
                mask: 0,
                lens: LenFilter::EMPTY,
            };
        }
        let mut lens = LenFilter::EMPTY;
        for &n in needles {
            lens.record(n.len());
        }
        let prefilter =
            WordPrefilter::build::<IGNORE_ASCII_CASE>(needles.len(), u64_to_usize(lens.min), |i| {
                needles[i]
            });
        if needles.len() < NEEDLE_HASH_SET_MIN || needles.len() >= EMPTY_SLOT_INDEX as usize {
            return Self {
                needles,
                slots: Vec::new(),
                prefilter,
                mask: 0,
                lens,
            };
        }
        let cap = (needles.len().saturating_mul(2))
            .next_power_of_two()
            .max(16);
        let mask = (cap - 1) as u64;
        let mut slots = vec![NeedleSlot::EMPTY; cap];
        for (idx, &needle) in needles.iter().enumerate() {
            let hash = fast_hash_bytes::<IGNORE_ASCII_CASE>(needle);
            let nlen = u32::try_from(needle.len()).unwrap_or(u32::MAX);
            let mut pos = u64_to_usize(hash & mask);
            loop {
                let slot = slots[pos];
                if slot.index == EMPTY_SLOT_INDEX {
                    slots[pos] = NeedleSlot {
                        hash,
                        index: narrow(idx),
                        len: nlen,
                    };
                    break;
                }
                if slot.hash == hash
                    && slot.len == nlen
                    && slices_eq_case::<IGNORE_ASCII_CASE>(needles[slot.index as usize], needle)
                {
                    break;
                }
                pos = (pos + 1) & u64_to_usize(mask);
            }
        }
        Self {
            needles,
            slots,
            prefilter,
            mask,
            lens,
        }
    }

    #[inline(always)]
    #[must_use]
    pub(super) fn min_len(&self) -> usize {
        u64_to_usize(self.lens.min)
    }

    #[inline(always)]
    #[must_use]
    pub(super) fn max_len(&self) -> usize {
        u64_to_usize(self.lens.max)
    }

    /// O(1) length-bitmask prefilter (`false` proves no needle in this set has length `len`).
    #[inline(always)]
    #[must_use]
    pub(super) const fn may_match_len(&self, len: usize) -> bool {
        self.lens.may_match(len)
    }

    /// True iff `candidate` equals at least one needle in this set (under `IGNORE_ASCII_CASE`).
    #[inline(always)]
    #[must_use]
    pub(super) fn contains(&self, candidate: &[u8]) -> bool {
        if !self.may_match_len(candidate.len()) {
            return false;
        }
        if !self.prefilter.may_contain::<IGNORE_ASCII_CASE>(candidate) {
            return false;
        }
        self.contains_after_prefilter(candidate)
    }

    #[inline(never)]
    pub(super) fn contains_after_prefilter(&self, candidate: &[u8]) -> bool {
        if self.slots.is_empty() {
            return self.needles.iter().any(|&n| {
                n.len() == candidate.len() && slices_eq_case::<IGNORE_ASCII_CASE>(candidate, n)
            });
        }
        let hash = fast_hash_bytes::<IGNORE_ASCII_CASE>(candidate);
        let clen = u32::try_from(candidate.len()).unwrap_or(u32::MAX);
        let mask = u64_to_usize(self.mask);
        let mut pos = u64_to_usize(hash) & mask;
        loop {
            let slot = self.slots[pos];
            if slot.index == EMPTY_SLOT_INDEX {
                return false;
            }
            if slot.hash == hash
                && slot.len == clen
                && slices_eq_case::<IGNORE_ASCII_CASE>(self.needles[slot.index as usize], candidate)
            {
                return true;
            }
            pos = (pos + 1) & mask;
        }
    }

    /// Expose the 8-byte prefilter state for static specialization in hot row loops (`filter_rows`).
    #[inline(always)]
    pub(super) fn fast8_prefilter(&self) -> Fast8Prefilter<'_> {
        match &self.prefilter {
            WordPrefilter::Small {
                anchors,
                width: 8,
                from_end,
                offset,
            } => Fast8Prefilter::Small {
                anchors: *anchors,
                from_end: *from_end,
                offset: *offset,
            },
            WordPrefilter::Bloom(bloom) if bloom.width == 8 => Fast8Prefilter::Bloom {
                words: &bloom.words,
                mask: bloom.mask,
                from_end: bloom.from_end,
                offset: bloom.offset,
            },
            _ => Fast8Prefilter::General,
        }
    }
}

/// Hoisted 8-byte prefilter view for static specialization of row-scanning loops.
pub(super) enum Fast8Prefilter<'a> {
    Small {
        anchors: [u64; 4],
        from_end: bool,
        offset: u32,
    },
    Bloom {
        words: &'a [u64],
        mask: u64,
        from_end: bool,
        offset: u32,
    },
    General,
}

/// Mix a single 8-byte window word for [`Fast8Prefilter::Bloom`] lookup.
#[inline(always)]
pub(super) fn bloom_word_may_hit(words: &[u64], mask: u64, word: u64) -> bool {
    let h = mix64(word);
    let idx = u64_to_usize(h & mask);
    let bits = (1u64 << ((h >> 24) & 63)) | (1u64 << ((h >> 32) & 63));
    (words[idx] & bits) == bits
}

#[derive(Clone, Copy)]
struct PrefixSlot {
    head: (u64, u64),
    index: u32,
    len: u32,
}

impl PrefixSlot {
    const EMPTY: Self = Self {
        head: (0, 0),
        index: EMPTY_SLOT_INDEX,
        len: 0,
    };
}

/// Pack up to the first 16 bytes of `bytes` into a zero-padded `(u64, u64)`, optionally
/// ASCII-lowercased.
#[inline(always)]
#[must_use]
pub(super) fn pack_head16<const IGNORE_ASCII_CASE: bool>(bytes: &[u8]) -> (u64, u64) {
    let (mut lo, mut hi) = if let Some(chunk) = bytes.first_chunk::<16>() {
        let (lo_b, hi_b) = chunk.split_at(8);
        (
            u64::from_le_bytes(*lo_b.first_chunk::<8>().expect("split_at(8) yields 8 bytes")),
            u64::from_le_bytes(*hi_b.first_chunk::<8>().expect("split_at(8) yields 8 bytes")),
        )
    } else {
        let mut buf = [0u8; 16];
        buf[..bytes.len()].copy_from_slice(bytes);
        (
            u64::from_le_bytes(*buf[..8].first_chunk::<8>().expect("8-byte prefix")),
            u64::from_le_bytes(*buf[8..].first_chunk::<8>().expect("8-byte suffix")),
        )
    };
    if IGNORE_ASCII_CASE {
        lo = ascii_lower_word(lo);
        hi = ascii_lower_word(hi);
    }
    (lo, hi)
}

#[inline(always)]
fn hash_head16_len((lo, hi): (u64, u64), len: u32) -> u64 {
    const HASH_K: u64 = 0x517C_C1B7_2722_0A95;
    let mut h = (u64::from(len).wrapping_mul(HASH_K) ^ lo).wrapping_mul(HASH_K);
    h = (h.rotate_left(5) ^ hi).wrapping_mul(HASH_K);
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^ (h >> 33)
}

/// Open-addressed `(head16, len)` table built when `PrefixNeedleIndex` is in its hashed mode.
pub(super) struct HashedPrefixTable<'a> {
    needles: &'a [&'a [u8]],
    slots: Vec<PrefixSlot>,
    mask: u64,
}

impl HashedPrefixTable<'_> {
    /// Probe by `(head16, full_len)` (where `head16` was packed from `row[..full_len.min(16)]`).
    /// For `full_len > 16`, invokes `verify_tail(needle)` only on bucket hits sharing both
    /// `head16` and `full_len`.
    #[inline]
    pub(super) fn probe_head16(
        &self,
        head16: (u64, u64),
        full_len: u32,
        mut verify_tail: impl FnMut(&[u8]) -> bool,
    ) -> bool {
        let mask = u64_to_usize(self.mask);
        let mut pos = u64_to_usize(hash_head16_len(head16, full_len)) & mask;
        loop {
            let slot = self.slots[pos];
            if slot.index == EMPTY_SLOT_INDEX {
                return false;
            }
            if slot.head == head16
                && slot.len == full_len
                && (full_len <= 16 || verify_tail(self.needles[slot.index as usize]))
            {
                return true;
            }
            pos = (pos + 1) & mask;
        }
    }
}

/// Explicit mode of [`PrefixNeedleIndex`]:
/// - `Linear`: too few needles to justify hashing (or `>= EMPTY_SLOT_INDEX`); scan linearly.
/// - `Hashed`: `O(1)` `(head16, len)` probe with at most 2 distinct needles per bucket.
/// - `Colliding`: `> 2` distinct needles share `(head16, len)`; full-row decode + `NeedleSet` wins.
pub(super) enum PrefixIndexMode<'a> {
    Linear,
    Hashed(HashedPrefixTable<'a>),
    Colliding,
}

/// 16-byte prefix-bucketed `O(1)` index over `IN` needles for `Direct + Symbol` and `Direct + RowLz`
/// pushdown.
///
/// Decodes at most 16 bytes (1–3 tokens) per `Undecided` row: misses reject immediately without
/// decoding the remaining row bytes; `len <= 16` hits accept immediately; `len > 16` hits invoke
/// `verify_tail(needle)` only for needles sharing the exact same 16-byte prefix and total length.
pub(super) struct PrefixNeedleIndex<'a, const IGNORE_ASCII_CASE: bool> {
    mode: PrefixIndexMode<'a>,
    lens: LenFilter,
}

impl<'a, const IGNORE_ASCII_CASE: bool> PrefixNeedleIndex<'a, IGNORE_ASCII_CASE> {
    fn build_slots(needles: &[&[u8]]) -> Option<(Vec<PrefixSlot>, u64)> {
        let cap = (needles.len().saturating_mul(2))
            .next_power_of_two()
            .max(16);
        let mask = (cap - 1) as u64;
        let mut slots = vec![PrefixSlot::EMPTY; cap];
        for (idx, &needle) in needles.iter().enumerate() {
            let Ok(nlen) = u32::try_from(needle.len()) else {
                continue;
            };
            let head = pack_head16::<IGNORE_ASCII_CASE>(needle);
            let mut pos = u64_to_usize(hash_head16_len(head, nlen) & mask);
            let mut same_head_count = 0u32;
            loop {
                let slot = slots[pos];
                if slot.index == EMPTY_SLOT_INDEX {
                    // Each colliding needle after a 16B prefix match re-decodes the head tokens in
                    // `SymbolTable::early_exit_eq`; once > 2 distinct needles share `(head16, len)`
                    // (e.g. shared URL hosts or JSON prefixes), one full-row decode + O(1)
                    // `NeedleSet` probe beats linear tail probing.
                    if same_head_count >= 2 {
                        return None;
                    }
                    slots[pos] = PrefixSlot {
                        head,
                        index: narrow(idx),
                        len: nlen,
                    };
                    break;
                }
                if slot.head == head && slot.len == nlen {
                    if slices_eq_case::<IGNORE_ASCII_CASE>(needles[slot.index as usize], needle) {
                        break;
                    }
                    same_head_count += 1;
                }
                pos = (pos + 1) & u64_to_usize(mask);
            }
        }
        Some((slots, mask))
    }

    #[must_use]
    pub(super) fn new(needles: &'a [&'a [u8]]) -> Self {
        let mut lens = LenFilter::EMPTY;
        for &n in needles {
            lens.record(n.len());
        }
        let mode =
            if needles.len() < NEEDLE_HASH_SET_MIN || needles.len() >= EMPTY_SLOT_INDEX as usize {
                PrefixIndexMode::Linear
            } else if let Some((slots, mask)) = Self::build_slots(needles) {
                PrefixIndexMode::Hashed(HashedPrefixTable {
                    needles,
                    slots,
                    mask,
                })
            } else {
                PrefixIndexMode::Colliding
            };
        Self { mode, lens }
    }

    #[inline(always)]
    #[must_use]
    pub(super) const fn mode(&self) -> &PrefixIndexMode<'a> {
        &self.mode
    }

    #[inline(always)]
    #[must_use]
    pub(super) const fn may_match_len(&self, len: usize) -> bool {
        self.lens.may_match(len)
    }
}

/// Owned `O(1)` membership set for compressed `Direct + Radix` `IN` needles, keying by
/// `(decoded_row_len, packed_bytes)` so odd/even `Nibble16` lengths with zero-padded trailing
/// nibbles never collide.
pub(super) struct PackedNeedleSet {
    buf: Vec<u8>,
    /// `(start, end, decoded_rlen)` per entry.
    entries: Vec<(u32, u32, u32)>,
    slots: Vec<NeedleSlot>,
    prefilter: WordPrefilter,
    mask: u64,
    lens: LenFilter,
}

impl PackedNeedleSet {
    fn build_slots(buf: &[u8], entries: &[(u32, u32, u32)]) -> (Vec<NeedleSlot>, u64) {
        let cap = (entries.len().saturating_mul(2))
            .next_power_of_two()
            .max(16);
        let mask = (cap - 1) as u64;
        let mut slots = vec![NeedleSlot::EMPTY; cap];
        for (idx, &(s, e, rlen)) in entries.iter().enumerate() {
            let slice = &buf[s as usize..e as usize];
            let hash = fast_hash_bytes::<false>(slice)
                ^ u64::from(rlen).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut pos = u64_to_usize(hash & mask);
            loop {
                let slot = slots[pos];
                if slot.index == EMPTY_SLOT_INDEX {
                    slots[pos] = NeedleSlot {
                        hash,
                        index: narrow(idx),
                        len: rlen,
                    };
                    break;
                }
                if slot.hash == hash && slot.len == rlen {
                    let (es, ee, _) = entries[slot.index as usize];
                    if &buf[es as usize..ee as usize] == slice {
                        break;
                    }
                }
                pos = (pos + 1) & u64_to_usize(mask);
            }
        }
        (slots, mask)
    }

    /// Build a membership set from `(packed_buf, entries)` where each entry is
    /// `(start, end, decoded_rlen)`.
    #[must_use]
    pub(super) fn new(buf: Vec<u8>, entries: Vec<(u32, u32, u32)>) -> Self {
        if entries.is_empty() {
            return Self {
                buf,
                entries,
                slots: Vec::new(),
                prefilter: WordPrefilter::Disabled,
                mask: 0,
                lens: LenFilter::EMPTY,
            };
        }
        let mut lens = LenFilter::EMPTY;
        let mut min_packed_len = usize::MAX;
        for &(s, e, rlen) in &entries {
            lens.record(rlen as usize);
            min_packed_len = min_packed_len.min((e - s) as usize);
        }
        let prefilter = WordPrefilter::build::<false>(entries.len(), min_packed_len, |i| {
            let (s, e, _) = entries[i];
            &buf[s as usize..e as usize]
        });
        if entries.len() < NEEDLE_HASH_SET_MIN || entries.len() >= EMPTY_SLOT_INDEX as usize {
            return Self {
                buf,
                entries,
                slots: Vec::new(),
                prefilter,
                mask: 0,
                lens,
            };
        }
        let (slots, mask) = Self::build_slots(&buf, &entries);
        Self {
            buf,
            entries,
            slots,
            prefilter,
            mask,
            lens,
        }
    }

    #[inline(always)]
    #[must_use]
    pub(super) const fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline(always)]
    #[must_use]
    pub(super) fn min_rlen(&self) -> usize {
        u64_to_usize(self.lens.min)
    }

    #[inline(always)]
    #[must_use]
    pub(super) fn max_rlen(&self) -> usize {
        u64_to_usize(self.lens.max)
    }

    #[inline(always)]
    #[must_use]
    pub(super) const fn may_match_rlen(&self, rlen: u32) -> bool {
        self.lens.may_match(rlen as usize)
    }

    #[inline(always)]
    #[must_use]
    pub(super) fn contains(&self, rlen: u32, packed: &[u8]) -> bool {
        self.may_match_rlen(rlen) && self.contains_known_len(rlen, packed)
    }

    /// Variant of [`Self::contains`] when the caller already verified `self.may_match_rlen(rlen)`
    /// (e.g. constant-length radix pages).
    #[inline(always)]
    #[must_use]
    pub(super) fn contains_known_len(&self, rlen: u32, packed: &[u8]) -> bool {
        if !self.prefilter.may_contain::<false>(packed) {
            return false;
        }
        self.contains_after_prefilter(rlen, packed)
    }

    /// Scan a contiguous 64-row constant-stride packed slice (`64 * step` bytes) and return its
    /// 64-bit match mask, hoisting prefilter kind, anchor width, and byte offset out of the loop.
    #[inline]
    #[must_use]
    pub(super) fn scan_const_stride_64(
        &self,
        const_len: u32,
        group_bytes: &[u8],
        step: usize,
    ) -> u64 {
        let mut bits = 0u64;
        match &self.prefilter {
            WordPrefilter::Small {
                anchors,
                width: 8,
                from_end,
                offset,
            } => {
                let off = *offset as usize;
                let Some(byte_off) = (if *from_end {
                    step.checked_sub(8 + off)
                } else {
                    (off + 8 <= step).then_some(off)
                }) else {
                    return 0;
                };
                let [a0, a1, a2, a3] = *anchors;
                for (lane, chunk) in group_bytes.chunks_exact(step).enumerate() {
                    let w = u64::from_le_bytes(
                        *chunk[byte_off..]
                            .first_chunk::<8>()
                            .expect("byte_off + 8 <= step"),
                    );
                    if ((w == a0) | (w == a1) | (w == a2) | (w == a3))
                        && self.contains_after_prefilter(const_len, chunk)
                    {
                        bits |= 1u64 << lane;
                    }
                }
            }
            WordPrefilter::Bloom(bloom) if bloom.width == 8 => {
                let off = bloom.offset as usize;
                let Some(byte_off) = (if bloom.from_end {
                    step.checked_sub(8 + off)
                } else {
                    (off + 8 <= step).then_some(off)
                }) else {
                    return 0;
                };
                let words = bloom.words.as_slice();
                let mask = bloom.mask;
                for (lane, chunk) in group_bytes.chunks_exact(step).enumerate() {
                    let w = u64::from_le_bytes(
                        *chunk[byte_off..]
                            .first_chunk::<8>()
                            .expect("byte_off + 8 <= step"),
                    );
                    if bloom_word_may_hit(words, mask, w)
                        && self.contains_after_prefilter(const_len, chunk)
                    {
                        bits |= 1u64 << lane;
                    }
                }
            }
            _ => {
                for (lane, chunk) in group_bytes.chunks_exact(step).enumerate() {
                    if self.contains_known_len(const_len, chunk) {
                        bits |= 1u64 << lane;
                    }
                }
            }
        }
        bits
    }

    #[inline(never)]
    fn contains_after_prefilter(&self, rlen: u32, packed: &[u8]) -> bool {
        if self.slots.is_empty() {
            return self.entries.iter().any(|&(s, e, erlen)| {
                erlen == rlen && &self.buf[s as usize..e as usize] == packed
            });
        }
        let hash =
            fast_hash_bytes::<false>(packed) ^ u64::from(rlen).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mask = u64_to_usize(self.mask);
        let mut pos = u64_to_usize(hash) & mask;
        loop {
            let slot = self.slots[pos];
            if slot.index == EMPTY_SLOT_INDEX {
                return false;
            }
            if slot.hash == hash && slot.len == rlen {
                let (s, e, _) = self.entries[slot.index as usize];
                if &self.buf[s as usize..e as usize] == packed {
                    return true;
                }
            }
            pos = (pos + 1) & mask;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn needle_set_exact_and_ci_match_linear_across_sizes() {
        let pool: Vec<Vec<u8>> = (0..260usize)
            .map(|i| {
                if i == 0 {
                    Vec::new()
                } else if i % 7 == 0 {
                    format!("CAF\u{00C9}_{i:04}_AbC").into_bytes()
                } else {
                    format!("Key-{i:04}-Value-{}", i % 13).into_bytes()
                }
            })
            .collect();
        for count in [0, 1, 4, 5, 16, 200] {
            let mut refs: Vec<&[u8]> = pool[..count].iter().map(Vec::as_slice).collect();
            if count >= 2 {
                refs.push(refs[0]);
            }
            let exact = NeedleSet::<false>::new(&refs);
            let ci = NeedleSet::<true>::new(&refs);
            for item in &pool {
                let want_exact = refs.contains(&item.as_slice());
                assert_eq!(exact.contains(item), want_exact);
                let upper = item.to_ascii_uppercase();
                let want_ci = refs.iter().any(|&r| r.eq_ignore_ascii_case(&upper));
                assert_eq!(ci.contains(&upper), want_ci);
            }
        }
    }
}
