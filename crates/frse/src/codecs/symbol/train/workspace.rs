//! Reusable [`BpeWorkspace`], [`CandidateTable`], [`PairTable`], and shared symbol pruning
//! primitives for unified `Geo-LPM-BPE` training.

use super::super::index::{IndexBuildScratch, PhraseIndex, PhraseSpan, Short2Lut, Short2Scratch};
use super::super::{PHRASE_LEN_MAX, SymbolWidth};
use crate::util::bytes::{FIBONACCI_HASH_MULTIPLIER, PrefixHashMatcher, fnv64_parts};
use crate::util::{f64_to_usize, narrow, u64_to_usize};

/// Empty-slot sentinel for [`PairSlot::key`].
const PAIR_EMPTY: u32 = u32::MAX;
/// Pair-table slot count for small `U8` stages (`<= 128` live symbols, 64 KiB L1/L2-resident).
const PAIR_TABLE_SIZE_SMALL: usize = 8_192;
/// Pair-table slot count for `U8` training (`32_768` slots, L2-friendly).
const PAIR_TABLE_SIZE_U8: usize = 32_768;
/// Pair-table slot count for `U12` training (`131_072` slots).
const PAIR_TABLE_SIZE_U12: usize = 131_072;
/// Linear-probe steps before a pair is left uncounted for this round. Pair counts only rank
/// merge candidates, so a dropped pair costs at most one missed merge, never correctness.
const PAIR_TABLE_PROBES_MAX: usize = 12;
const _: () = assert!(PAIR_TABLE_SIZE_SMALL.is_power_of_two());
const _: () = assert!(PAIR_TABLE_SIZE_U8.is_power_of_two());
const _: () = assert!(PAIR_TABLE_SIZE_U12.is_power_of_two());
const _: () = assert!(PAIR_TABLE_SIZE_SMALL <= PAIR_TABLE_SIZE_U8);
const _: () = assert!(PAIR_TABLE_SIZE_U8 <= PAIR_TABLE_SIZE_U12);

/// Maximum cumulative symbols (including reclaimed dead stepping stones) materialized across BPE
/// rounds before final pruning down to `<= final_cap <= SYMBOLS_MAX`.
pub(super) const POOL_CAP: usize = 16_384;
/// Initial capacity of `FlatPhraseSet` (`512` slots, ~5 KiB); grows lazily up to `2 * POOL_CAP`.
const DEDUP_INIT_CAPACITY: usize = 512;
/// Maximum capacity of `FlatPhraseSet` (`2 * POOL_CAP`), keeping load factor strictly `< 50%`.
const DEDUP_CAPACITY: usize = 2 * POOL_CAP;
/// Sentinel symbol ID representing "no previous token" during adjacent-pair scanning (disjoint
/// from all symbol IDs `< POOL_CAP`).
pub(super) const TOKEN_SENTINEL: u16 = u16::MAX;
const _: () = assert!(POOL_CAP < TOKEN_SENTINEL as usize);
const _: () = assert!(DEDUP_INIT_CAPACITY.is_power_of_two());
const _: () = assert!(DEDUP_CAPACITY.is_power_of_two());

/// Training sample bytes budgeted per target dictionary slot (`64 * K`: `16 KiB` for `U8`, up to
/// `256 KiB` for `U12`).
pub(super) const BYTES_PER_SLOT: usize = 64;
/// Maximum bounded refill rounds after the scheduled `stage.rounds` to reclaim dictionary slots
/// vacated by dead stepping stones or overlapping merges in the final round.
pub(super) const REFILL_ROUNDS_MAX: usize = 4;

/// Good-Turing-style discount on each training hit before scaling it to the block: phrases were
/// merged because they were frequent in the training sample, which overstates their true rate.
const TRAIN_HIT_DISCOUNT: f64 = 0.75;

/// Which phrase table slot inside [`BpeWorkspace`] holds a candidate dictionary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TableSlot {
    /// `U8`-native table stashed in `bpe.u8_stash`.
    U8Stash,
    /// Active working table in `bpe.active` (`U12`, or `<= 256`-symbol `U8` promoted from `U12`).
    Active,
}

/// Selected candidate pairing the [`TableSlot`] holding its phrases with the [`SymbolWidth`] used
/// to encode them, allowing a `<= 256`-symbol `Active` table to win as `SymbolWidth::U8` without
/// copying into `u8_stash` or rebuilding [`PhraseIndex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SelectedTable {
    pub(super) slot: TableSlot,
    pub(super) width: SymbolWidth,
}

impl SelectedTable {
    pub(super) const U8_STASH: Self = Self {
        slot: TableSlot::U8Stash,
        width: SymbolWidth::U8,
    };
    pub(super) const ACTIVE_U8: Self = Self {
        slot: TableSlot::Active,
        width: SymbolWidth::U8,
    };
    pub(super) const ACTIVE_U12: Self = Self {
        slot: TableSlot::Active,
        width: SymbolWidth::U12,
    };
}

/// Self-contained candidate phrase dictionary stored as a flat byte arena, phrase spans,
/// per-phrase training usage counts, and optional surviving token-0 `LongPrefix` phrases.
#[derive(Debug)]
pub(super) struct CandidateTable {
    pub(super) bytes: Vec<u8>,
    pub(super) spans: Vec<PhraseSpan>,
    pub(super) usage: Vec<u64>,
    /// Monotonic byte offsets (`len == prefix_count + 1` when non-empty, empty when 0) into
    /// `lp_bytes`.
    pub(super) lp_offsets: Vec<u32>,
    /// Contiguous bytes of surviving token-0 `LongPrefix` phrases (`17..=272 B`).
    pub(super) lp_bytes: Vec<u8>,
}

impl CandidateTable {
    pub(super) fn with_capacity(byte_cap: usize, span_cap: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(byte_cap),
            spans: Vec::with_capacity(span_cap),
            usage: Vec::with_capacity(span_cap),
            lp_offsets: Vec::new(),
            lp_bytes: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        self.bytes.clear();
        self.spans.clear();
        self.usage.clear();
        self.lp_offsets.clear();
        self.lp_bytes.clear();
    }

    #[inline]
    pub(super) fn prefix_count(&self) -> usize {
        self.lp_offsets.len().saturating_sub(1)
    }

    #[inline]
    pub(super) fn total_symbol_count(&self) -> usize {
        self.spans.len() + self.prefix_count()
    }

    /// Replace surviving token-0 `LongPrefix`es on this candidate table.
    pub(super) fn set_long_prefixes(&mut self, prefixes: &[&[u8]]) {
        self.lp_offsets.clear();
        self.lp_bytes.clear();
        if prefixes.is_empty() {
            return;
        }
        self.lp_offsets.reserve(prefixes.len() + 1);
        let mut off = 0u32;
        self.lp_offsets.push(0);
        for &p in prefixes {
            self.lp_bytes.extend_from_slice(p);
            off += narrow::<u32, _>(p.len());
            self.lp_offsets.push(off);
        }
    }

    /// Exact `SymbolTable::write_wire` byte length (`4B` header + optional `LongPrefix` tier +
    /// `1B` len/body-symbol + body phrase bytes).
    #[inline]
    pub(super) fn wire_len(&self) -> usize {
        if self.spans.is_empty() {
            return size_of::<u16>();
        }
        let lp_wire = if self.lp_offsets.is_empty() {
            0
        } else {
            size_of::<u16>() + self.prefix_count() + self.lp_bytes.len()
        };
        let flat_body = self.spans.len() + self.bytes.len();
        let body_wire =
            super::super::wire::packed_body_wire_len(self.spans.len(), flat_body, |i| {
                self.spans[i].bytes(&self.bytes)
            });
        4 + lp_wire + body_wire
    }

    /// `true` when every phrase in `self` is a 1-byte fallback and no `LongPrefix`es exist.
    #[inline]
    pub(super) fn all_single_byte(&self) -> bool {
        self.bytes.len() == self.spans.len() && self.lp_offsets.is_empty()
    }

    /// Copy the phrases indexed by `selected` from `src` into `self` (replacing `self`).
    fn copy_selected_from(&mut self, src: &Self, selected: &[usize]) {
        self.clear();
        for &old_index in selected {
            let span = src.spans[old_index];
            let target_offset = self.bytes.len();
            self.bytes.extend_from_slice(span.bytes(&src.bytes));
            self.spans.push(PhraseSpan::new(target_offset, span.len()));
            self.usage.push(src.usage[old_index]);
        }
    }

    /// Compact `self` in-place to only the phrases at strictly ascending `sorted_indices`.
    ///
    /// Because phrases are appended monotonically to `bytes`, `write_offset <= old_offset` holds
    /// at every step, so `copy_within` never overwrites unread bytes.
    fn compact_sorted(&mut self, sorted_indices: &[usize]) {
        let mut write_offset = 0usize;
        for (new_id, &old_index) in sorted_indices.iter().enumerate() {
            let span = self.spans[old_index];
            let old_offset = span.offset();
            let len = span.len();
            assert!(
                write_offset <= old_offset,
                "ascending phrase indices compact monotonically in place"
            );
            if write_offset != old_offset {
                self.bytes
                    .copy_within(old_offset..old_offset + len, write_offset);
            }
            self.spans[new_id] = PhraseSpan::new(write_offset, len);
            self.usage[new_id] = self.usage[old_index];
            write_offset += len;
        }
        self.bytes.truncate(write_offset);
        self.spans.truncate(sorted_indices.len());
        self.usage.truncate(sorted_indices.len());
    }

    /// Populate `single` (`byte -> code`) for every 1-byte phrase in `self`.
    fn populate_single(&self, single: &mut [u16; 256]) {
        single.fill(u16::MAX);
        for (id, span) in self.spans.iter().enumerate() {
            if span.len() == 1 {
                let byte = self.bytes[span.offset()];
                single[usize::from(byte)] = narrow(id);
            }
        }
    }
}

/// Open-addressed deduplication set of byte slices stored inside a [`CandidateTable`].
#[derive(Debug)]
struct FlatPhraseSet {
    hashes: Vec<u64>,
    ids: Vec<u16>,
    /// `capacity - 1` for a power-of-two capacity.
    mask: u32,
    /// Occupied slot indices, so `clear` touches only those.
    touched: Vec<u32>,
}

impl FlatPhraseSet {
    fn new(capacity_pow2: usize) -> Self {
        assert!(
            capacity_pow2.is_power_of_two(),
            "mask = capacity - 1 needs a power of two"
        );
        Self {
            hashes: vec![0u64; capacity_pow2],
            ids: vec![0u16; capacity_pow2],
            mask: narrow(capacity_pow2 - 1),
            touched: Vec::with_capacity(512),
        }
    }

    #[cold]
    fn grow(&mut self) {
        let new_cap = (self.hashes.len() * 2).min(DEDUP_CAPACITY);
        assert!(
            new_cap > self.hashes.len(),
            "FlatPhraseSet cannot grow beyond DEDUP_CAPACITY"
        );
        let new_mask = new_cap - 1;
        let mut new_hashes = vec![0u64; new_cap];
        let mut new_ids = vec![0u16; new_cap];
        for slot_ref in &mut self.touched {
            let old_slot = *slot_ref as usize;
            let h = self.hashes[old_slot];
            let id = self.ids[old_slot];
            let mut idx = u64_to_usize((h >> 1) & (new_mask as u64));
            while new_hashes[idx] != 0 {
                idx = (idx + 1) & new_mask;
            }
            new_hashes[idx] = h;
            new_ids[idx] = id;
            *slot_ref = narrow(idx);
        }
        self.hashes = new_hashes;
        self.ids = new_ids;
        self.mask = narrow(new_mask);
    }

    fn clear(&mut self) {
        for &slot in &self.touched {
            self.hashes[slot as usize] = 0;
        }
        self.touched.clear();
    }

    #[inline]
    fn insert_or_get(
        &mut self,
        hash: u64,
        parts: &[&[u8]],
        total_len: usize,
        table: &mut CandidateTable,
    ) -> (u16, bool) {
        if self.touched.len() * 2 + 1 >= self.hashes.len() {
            self.grow();
        }
        // Hash `0` marks an empty slot, so a phrase that hashes to `0` is stored as `1`;
        // colliding phrases are still told apart by the byte comparison below.
        let hash = if hash == 0 { 1 } else { hash };
        assert!(
            self.touched.len() * 2 < self.hashes.len(),
            "POOL_CAP < DEDUP_CAPACITY / 2 keeps the phrase set under half full"
        );
        // `fnv64_parts` sets bit 0 to 1, so shift right by 1 to use every bucket instead of only
        // odd slots.
        let mut slot_index = u64_to_usize((hash >> 1) & u64::from(self.mask));
        for _ in 0..self.hashes.len() {
            let existing_hash = self.hashes[slot_index];
            if existing_hash == 0 {
                let id: u16 = narrow(table.spans.len());
                let offset = table.bytes.len();
                for part in parts {
                    table.bytes.extend_from_slice(part);
                }
                table.spans.push(PhraseSpan::new(offset, total_len));
                self.hashes[slot_index] = hash;
                self.ids[slot_index] = id;
                self.touched.push(narrow(slot_index));
                return (id, true);
            }
            if existing_hash == hash {
                let id = self.ids[slot_index];
                let span = table.spans[usize::from(id)];
                if span.len() == total_len {
                    let existing = span.bytes(&table.bytes);
                    let mut matches = true;
                    let mut position = 0usize;
                    for part in parts {
                        if &existing[position..position + part.len()] != *part {
                            matches = false;
                            break;
                        }
                        position += part.len();
                    }
                    if matches {
                        return (id, false);
                    }
                }
            }
            slot_index = (slot_index + 1) & self.mask as usize;
        }
        unreachable!("the phrase set is under half full (asserted above), so a slot is empty")
    }
}

/// Packed AoS pair-frequency hash slot (`8` bytes).
#[derive(Debug, Clone, Copy)]
struct PairSlot {
    key: u32,
    count: u32,
}

impl PairSlot {
    const EMPTY: Self = Self {
        key: PAIR_EMPTY,
        count: 0,
    };
}

const _: () = assert!(size_of::<PairSlot>() == 8);

/// Reusable open-addressed adjacent-pair frequency table for `Geo-LPM-BPE`.
#[derive(Debug)]
pub(super) struct PairTable {
    slots: Vec<PairSlot>,
    /// Occupied `slots` indices while sparse (`!dense`), so `clear` and candidate collection touch
    /// only occupied slots.
    touched: Vec<u32>,
    /// Switches `clear` and candidate collection to sequential scan/fill once occupancy reaches
    /// `25%` of the active pair table.
    dense: bool,
    /// Reusable per-round merge candidate list `(count, pair_key)`.
    cands: Vec<(u32, u32)>,
    mask: u32,
    hash_shift: u32,
}

impl PairTable {
    fn new_u8() -> Self {
        Self {
            slots: vec![PairSlot::EMPTY; PAIR_TABLE_SIZE_SMALL],
            touched: Vec::with_capacity(512),
            dense: false,
            cands: Vec::with_capacity(512),
            mask: narrow(PAIR_TABLE_SIZE_SMALL - 1),
            hash_shift: u32::BITS - PAIR_TABLE_SIZE_SMALL.trailing_zeros(),
        }
    }

    pub(super) fn clear(&mut self) {
        if self.dense {
            let table_len = self.mask as usize + 1;
            self.slots[..table_len].fill(PairSlot::EMPTY);
            self.touched.clear();
            self.dense = false;
        } else {
            for &slot in &self.touched {
                self.slots[slot as usize] = PairSlot::EMPTY;
            }
            self.touched.clear();
        }
    }

    /// Clear the previously active region and size the active hash window for `live_count` live
    /// symbols: `32_768` slots (256 KiB, L2-resident) while `live_count <= 256` (all `U8` rounds
    /// and early `U12` rounds), growing lazily to `131_072` slots once `live_count > 256`.
    pub(super) fn prepare_for_live(&mut self, live_count: usize) {
        self.clear();
        let target_size = if live_count <= 128 {
            PAIR_TABLE_SIZE_SMALL
        } else if live_count <= 256 {
            PAIR_TABLE_SIZE_U8
        } else {
            PAIR_TABLE_SIZE_U12
        };
        if self.slots.len() < target_size {
            self.slots.resize(target_size, PairSlot::EMPTY);
        }
        self.mask = narrow(target_size - 1);
        self.hash_shift = u32::BITS - target_size.trailing_zeros();
    }

    #[inline(always)]
    pub(super) fn inc(&mut self, first: u16, second: u16) {
        let pair_key = (u32::from(first) << 16) | u32::from(second);
        let mask = self.mask as usize;
        let mut slot_index =
            (pair_key.wrapping_mul(FIBONACCI_HASH_MULTIPLIER) >> self.hash_shift) as usize & mask;
        for _ in 0..PAIR_TABLE_PROBES_MAX {
            let slot = &mut self.slots[slot_index];
            if slot.key == pair_key {
                slot.count += 1;
                return;
            }
            if slot.key == PAIR_EMPTY {
                slot.key = pair_key;
                slot.count = 1;
                if !self.dense {
                    self.touched.push(narrow(slot_index));
                    if self.touched.len() >= (mask + 1) / 4 {
                        self.dense = true;
                    }
                }
                return;
            }
            slot_index = (slot_index + 1) & mask;
        }
    }

    #[inline]
    pub(super) fn cands(&self) -> &[(u32, u32)] {
        &self.cands
    }

    /// Gate adjacent pairs by `count >= 2` and continuous Good-Turing wire cost, rank by frequency
    /// (deterministic tie-break by pair key), and keep up to `2 * add_budget` candidates.
    pub(super) fn collect_candidates(
        &mut self,
        active_lens: &[u8],
        add_budget: usize,
        code_bytes: f64,
        train_scale: f64,
    ) -> usize {
        let scale_extra = (train_scale - 1.0).max(0.0);
        // Precompute exact integer count threshold `min_cnt[merged_len]` for each merged phrase
        // length `2..=PHRASE_LEN_MAX` so the hot slot loop performs zero floating-point math.
        // Because `code_bytes >= 1.0` and `scale_extra >= 0.0`, `cnt = 18` always satisfies
        // `expected * code_bytes > 1 + 16 = 17.0`.
        let mut min_cnt = [u32::MAX; PHRASE_LEN_MAX as usize + 1];
        let mut cur_min: u32 = 2;
        for (len, slot_min) in min_cnt.iter_mut().enumerate().skip(2) {
            let wire_cost = (1 + len) as f64;
            while cur_min < 18 {
                let c = f64::from(cur_min);
                let expected = c + (c - TRAIN_HIT_DISCOUNT) * scale_extra;
                if expected * code_bytes <= wire_cost {
                    cur_min += 1;
                } else {
                    break;
                }
            }
            *slot_min = cur_min;
        }
        let min_cnt_len2 = min_cnt[2];

        self.cands.clear();
        let cands = &mut self.cands;
        let mut consider = |slot: PairSlot| {
            let cnt = slot.count;
            if cnt < min_cnt_len2 {
                return;
            }
            let key = slot.key;
            let first = (key >> 16) as usize;
            let second = (key & 0xFFFF) as usize;
            let merged_len = usize::from(active_lens[first]) + usize::from(active_lens[second]);
            if cnt < min_cnt[merged_len] {
                return;
            }
            cands.push((cnt, key));
        };
        if self.dense {
            let table_len = self.mask as usize + 1;
            for &slot in &self.slots[..table_len] {
                // `PairSlot::EMPTY` has `count == 0 < min_cnt_len2`, so `consider` skips it in one check.
                consider(slot);
            }
        } else {
            for &slot_idx in &self.touched {
                consider(self.slots[slot_idx as usize]);
            }
        }
        if self.cands.is_empty() {
            return 0;
        }

        let cmp_cands = |a: &(u32, u32), b: &(u32, u32)| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1));
        let select_cap = add_budget.saturating_mul(2);
        if self.cands.len() > select_cap {
            self.cands.select_nth_unstable_by(select_cap, cmp_cands);
            self.cands.truncate(select_cap);
        }
        self.cands.sort_unstable_by(cmp_cands);
        self.cands.len()
    }
}

/// Borrowed handle proving that `index`, `single`, and `short2_lut` currently hold `table`'s
/// phrases, eliminating implicit `bpe.loaded == Some(slot)` call-order assumptions.
pub(super) struct LoadedCandidate<'a> {
    table: &'a mut CandidateTable,
    index: &'a PhraseIndex,
    single: &'a [u16; 256],
    short2_lut: Short2Lut<'a>,
}

impl LoadedCandidate<'_> {
    #[inline]
    pub(super) fn table(&self) -> &CandidateTable {
        self.table
    }

    /// Count greedy longest-match body tokens for `source` (without `LongPrefix` matching).
    #[inline(always)]
    pub(super) fn count_body_tokens(&self, source: &[u8]) -> usize {
        let mut tokens = 0usize;
        self.index.for_each_match(
            source,
            self.table.bytes.as_slice(),
            self.single,
            self.short2_lut,
            |code| {
                assert_ne!(
                    code,
                    u16::MAX,
                    "every byte in probed input has a single-byte fallback"
                );
                tokens += 1;
            },
        );
        tokens
    }

    /// Count greedy tokens for `source`, stripping any matching token-0 `LongPrefix` on row heads.
    #[inline(always)]
    pub(super) fn count_row_tokens(
        &self,
        source: &[u8],
        is_head: bool,
        lp_matcher: &PrefixHashMatcher,
    ) -> usize {
        let (lp_tok, body) = if is_head
            && !lp_matcher.is_empty()
            && let Some((plen, _)) =
                lp_matcher.match_table(source, &self.table.lp_offsets, &self.table.lp_bytes)
        {
            (1usize, &source[plen..])
        } else {
            (0usize, source)
        };
        lp_tok + self.count_body_tokens(body)
    }

    /// Count greedy tokens across `(samples, is_head)` using the table's attached `LongPrefix`es,
    /// optionally recording per-phrase body hit counts into `self.table.usage` so
    /// `materialize_winner` packs hot phrases into the first cache lines of `table16`/`lens_pad`.
    pub(super) fn count_samples(
        &mut self,
        samples: &[&[u8]],
        is_head: &[bool],
        record_usage: bool,
    ) -> usize {
        if samples.is_empty() {
            return 0;
        }
        let lp_matcher =
            PrefixHashMatcher::from_table(&self.table.lp_offsets, &self.table.lp_bytes);
        if !record_usage {
            return samples
                .iter()
                .zip(is_head)
                .map(|(&row, &head)| self.count_row_tokens(row, head, &lp_matcher))
                .sum();
        }
        self.table.usage.fill(0);
        let mut tokens = 0usize;
        for (&row, &head) in samples.iter().zip(is_head) {
            let body = if head
                && !lp_matcher.is_empty()
                && let Some((plen, _)) =
                    lp_matcher.match_table(row, &self.table.lp_offsets, &self.table.lp_bytes)
            {
                tokens += 1;
                &row[plen..]
            } else {
                row
            };
            self.index.for_each_match(
                body,
                self.table.bytes.as_slice(),
                self.single,
                self.short2_lut,
                |code| {
                    assert_ne!(
                        code,
                        u16::MAX,
                        "every byte in probed input has a single-byte fallback"
                    );
                    self.table.usage[usize::from(code)] += 1;
                    tokens += 1;
                },
            );
        }
        tokens
    }
}
/// Reusable `Geo-LPM-BPE` training workspace owned by [`super::EncodeScratch`].
#[derive(Debug)]
pub(super) struct BpeWorkspace {
    pub(super) index: PhraseIndex,
    index_build: IndexBuildScratch,
    loaded: Option<TableSlot>,
    pub(super) loaded_single: [u16; 256],
    pub(super) pairs: PairTable,
    dedup: FlatPhraseSet,
    pub(super) active: CandidateTable,
    /// Compact per-symbol byte lengths mirroring `active.spans` during training.
    pub(super) active_lens: Vec<u8>,
    pub(super) u8_stash: CandidateTable,
    /// Per-symbol active token counts during each training round.
    pub(super) symbol_counts: Vec<u32>,
}

impl BpeWorkspace {
    /// Allocate the workspace starting at `U8` pair-table size (`32_768` slots); grows lazily to
    /// `131_072` slots only if a `U12` stage runs.
    #[must_use]
    pub(super) fn new() -> Self {
        Self {
            index: PhraseIndex::with_buckets(256),
            index_build: IndexBuildScratch::new(),
            loaded: None,
            loaded_single: [u16::MAX; 256],
            pairs: PairTable::new_u8(),
            dedup: FlatPhraseSet::new(DEDUP_INIT_CAPACITY),
            active: CandidateTable::with_capacity(2048, 512),
            active_lens: Vec::with_capacity(512),
            u8_stash: CandidateTable::with_capacity(2048, 256),
            symbol_counts: Vec::with_capacity(512),
        }
    }

    /// True iff `self.index` and `short2` currently hold `slot`'s finalized candidate table.
    #[inline]
    pub(super) fn is_loaded(&self, slot: TableSlot) -> bool {
        self.loaded == Some(slot)
    }

    /// Mark `self.index` / `short2` as not holding any finalized candidate slot.
    #[inline]
    pub(super) fn invalidate_loaded(&mut self) {
        self.loaded = None;
    }

    /// Sparse-clear `self.index` (used when a finalized `SymbolTable` has no `>= 3`-byte phrases).
    pub(super) fn clear_index(&mut self) {
        self.loaded = None;
        self.index.clear(&mut self.index_build);
    }

    /// Remap every occupied `HashSlot::code` in `self.index` from `CandidateTable` indices to
    /// usage-sorted `SymbolTable` codes in place (zero allocation, zero rehash, zero resort).
    pub(super) fn remap_loaded_index(&mut self, old_to_new: &[u16]) {
        self.loaded = None;
        self.index.remap_codes(&self.index_build, old_to_new);
    }

    /// Rebuild `self.index` in place directly from a finalized `SymbolTable` (zero `PhraseIndex`
    /// or `IndexBuildScratch` heap allocation).
    pub(super) fn rebuild_index_for_table(&mut self, symbol_table: &super::super::SymbolTable) {
        self.loaded = None;
        let body_count_u16 = symbol_table.body_count();
        self.index.rebuild_from_phrases(
            &mut self.index_build,
            None,
            (0..body_count_u16).map(|code| (code, 0u32, symbol_table.phrase(usize::from(code)))),
            symbol_table,
        );
    }

    /// Borrow the candidate table stored in `slot`.
    #[inline]
    pub(super) fn candidate_table(&self, slot: TableSlot) -> &CandidateTable {
        match slot {
            TableSlot::U8Stash => &self.u8_stash,
            TableSlot::Active => &self.active,
        }
    }

    /// Ensure `self.index`, `self.loaded_single`, and `short2` hold `slot` (skipping the rebuild
    /// when `self.loaded == Some(slot)`), returning a [`LoadedCandidate`] handle that enforces the
    /// loaded invariant at compile time.
    pub(super) fn load<'a>(
        &'a mut self,
        slot: TableSlot,
        short2: &'a mut Short2Scratch,
    ) -> LoadedCandidate<'a> {
        if self.loaded != Some(slot) {
            let table = match slot {
                TableSlot::U8Stash => &self.u8_stash,
                TableSlot::Active => &self.active,
            };
            table.populate_single(&mut self.loaded_single);
            self.index.rebuild_from_phrases(
                &mut self.index_build,
                Some(short2),
                table.spans.iter().enumerate().map(|(id, span)| {
                    (narrow(id), narrow(span.offset()), span.bytes(&table.bytes))
                }),
                table.bytes.as_slice(),
            );
            self.loaded = Some(slot);
        }
        let table = match slot {
            TableSlot::U8Stash => &mut self.u8_stash,
            TableSlot::Active => &mut self.active,
        };
        LoadedCandidate {
            table,
            index: &self.index,
            single: &self.loaded_single,
            short2_lut: short2.lut(),
        }
    }

    /// Copy `selected` phrases from `self.active` into `self.u8_stash`, invalidating `loaded` if
    /// `U8Stash` was cached.
    pub(super) fn stash_u8_selected(&mut self, selected: &[usize]) {
        if self.loaded == Some(TableSlot::U8Stash) {
            self.loaded = None;
        }
        self.u8_stash.copy_selected_from(&self.active, selected);
    }

    /// Compact `self.active` in place to strictly ascending `sorted_indices`, invalidating
    /// `loaded` if `Active` was cached.
    pub(super) fn compact_active_sorted(&mut self, sorted_indices: &[usize]) {
        if self.loaded == Some(TableSlot::Active) {
            self.loaded = None;
        }
        self.active.compact_sorted(sorted_indices);
    }

    /// Seed `self.u8_stash` with one single-byte symbol per present byte in ascending byte order.
    pub(super) fn seed_u8_stash_singles(&mut self, present: [u64; 4]) {
        if self.loaded == Some(TableSlot::U8Stash) {
            self.loaded = None;
        }
        self.u8_stash.clear();
        for byte in 0u8..=u8::MAX {
            if ((present[usize::from(byte >> 6)] >> (byte & 63)) & 1) != 0 {
                let offset = self.u8_stash.bytes.len();
                self.u8_stash.bytes.push(byte);
                self.u8_stash.spans.push(PhraseSpan::new(offset, 1));
                self.u8_stash.usage.push(1);
            }
        }
        let present_count: u32 = present.iter().map(|word| word.count_ones()).sum();
        assert_eq!(
            self.u8_stash.spans.len(),
            present_count as usize,
            "one single-byte phrase per present byte"
        );
    }

    /// Reset `active`, `active_lens`, `dedup`, and `loaded_single`, seeding one mandatory
    /// single-byte fallback phrase per set bit in `present` in ascending byte order
    /// (`0..distinct_bytes`).
    pub(super) fn seed_active_singles(&mut self, present: [u64; 4], distinct_bytes: usize) {
        self.loaded = None;
        self.active.clear();
        self.active_lens.clear();
        self.dedup.clear();
        self.loaded_single.fill(TOKEN_SENTINEL);
        for byte in 0u8..=u8::MAX {
            if ((present[usize::from(byte >> 6)] >> (byte & 63)) & 1) != 0 {
                let hash = fnv64_parts(&[&[byte]]);
                let (id, is_new) = self
                    .dedup
                    .insert_or_get(hash, &[&[byte]], 1, &mut self.active);
                assert!(
                    is_new,
                    "single bytes are inserted once in ascending byte order"
                );
                self.active.usage.push(1);
                self.active_lens.push(1);
                self.loaded_single[usize::from(byte)] = id;
            }
        }
        assert_eq!(
            self.active.spans.len(),
            distinct_bytes,
            "one single-byte phrase per present byte"
        );
    }

    /// Populate `short2` with every 2-byte phrase in `live_ids` (invalidating `loaded` because
    /// `short2` holds a transient training subset).
    pub(super) fn load_live_short2(&mut self, short2: &mut Short2Scratch, live_ids: &[u16]) {
        self.loaded = None;
        short2.clear();
        for &id in live_ids {
            let span = self.active.spans[usize::from(id)];
            if span.len() == 2 {
                let phrase = span.bytes(&self.active.bytes);
                let key = u16::from(phrase[0]) | (u16::from(phrase[1]) << 8);
                short2.insert(key, id);
            }
        }
    }

    /// Rebuild `self.index` + `short2` from transient `live_ids` (`live_ids.len() <= SYMBOLS_MAX`),
    /// invalidating `loaded`.
    pub(super) fn rebuild_live_index(&mut self, short2: &mut Short2Scratch, live_ids: &[u16]) {
        self.loaded = None;
        self.index.rebuild_from_phrases(
            &mut self.index_build,
            Some(short2),
            live_ids.iter().map(|&id| {
                let span = self.active.spans[usize::from(id)];
                (id, narrow(span.offset()), span.bytes(&self.active.bytes))
            }),
            self.active.bytes.as_slice(),
        );
    }

    /// Concatenate active symbols `(first, second)` encoded in `pair_key`, deduplicate via
    /// `self.dedup`, and append to `self.active` / `self.active_lens` if new.
    ///
    /// Returns `(symbol_id, merged_len, is_new)`.
    #[inline]
    pub(super) fn materialize_pair(&mut self, pair_key: u32) -> (u16, usize, bool) {
        let first = (pair_key >> 16) as usize;
        let second = (pair_key & 0xFFFF) as usize;
        let first_span = self.active.spans[first];
        let second_span = self.active.spans[second];
        let first_len = first_span.len();
        let merged_len = first_len + second_span.len();
        let mut tmp = [0u8; PHRASE_LEN_MAX as usize];
        tmp[..first_len].copy_from_slice(first_span.bytes(&self.active.bytes));
        tmp[first_len..merged_len].copy_from_slice(second_span.bytes(&self.active.bytes));
        let phrase = &tmp[..merged_len];
        let hash = fnv64_parts(&[phrase]);
        let (new_id, is_new) =
            self.dedup
                .insert_or_get(hash, &[phrase], merged_len, &mut self.active);
        if is_new {
            self.active_lens.push(narrow(merged_len));
        }
        (new_id, merged_len, is_new)
    }

    pub(super) fn reset_round_tables(&mut self, symbol_count: usize, live_count: usize) {
        assert!(
            symbol_count <= POOL_CAP,
            "the BPE symbol pool holds at most POOL_CAP phrases"
        );
        self.symbol_counts.clear();
        self.symbol_counts.resize(symbol_count, 0);
        self.pairs.prepare_for_live(live_count);
    }
}

/// Expected net wire bytes saved over raw bytes by keeping a multi-byte phrase of length
/// `phrase_len` that occurred `hits` times in the training token stream, or `None` if it fails
/// the minimum-hit or positive-net-gain gate.
///
/// Comparing against raw bytes (`phrase_len - code_bytes`, i.e., `L - 1` for `U8`, `L - 1.5` for
/// `U12`) prevents noisy 2-byte `U12` pairs (which only save 0.5 B/hit over raw) from flooding
/// `active_syms` and crowding out 8–16 byte phrases in bimodal/high-vocab blocks.
/// Expected block hits use the continuous Good-Turing projection
/// `hits + (hits - 0.75).max(0.0) * (train_scale - 1.0).max(0.0)`, with `hits >= 2` required when
/// `train_scale <= 1.0` to reject 1-hit stray phrases in unsubsampled blocks.
#[inline]
pub(super) fn multi_byte_net_gain(
    hits: u64,
    phrase_len: usize,
    train_scale: f64,
    width: SymbolWidth,
) -> Option<f64> {
    let hits_min = if train_scale <= 1.0 { 2 } else { 1 };
    if hits < hits_min {
        return None;
    }
    let scale_extra = (train_scale - 1.0).max(0.0);
    let expected = (hits as f64) + ((hits as f64) - TRAIN_HIT_DISCOUNT).max(0.0) * scale_extra;
    let saving_per_hit = (phrase_len as f64) - width.code_bytes();
    let wire_cost = (1 + phrase_len) as f64;
    let net_gain = expected * saving_per_hit - wire_cost;
    (net_gain > 0.0).then_some(net_gain)
}

/// Select all single-byte fallbacks plus the top profitable multi-byte symbols (by net wire
/// gain, deterministic tie-break by index) fitting within `final_cap`.
///
/// Returns `(selected, pruned_hits)` where `pruned_hits` is `true` iff any multi-byte phrase
/// with `usage > 0` was dropped (either by [`multi_byte_net_gain`] or by `final_cap` truncation),
/// invalidating the pre-prune token count for the finalized table.
pub(super) fn prune_selected_symbols(
    active: &CandidateTable,
    distinct_bytes: usize,
    final_cap: usize,
    train_scale: f64,
    width: SymbolWidth,
) -> (Vec<usize>, bool) {
    let mut singles = Vec::with_capacity(distinct_bytes);
    let mut multis: Vec<(usize, usize)> = Vec::with_capacity(active.spans.len());
    let mut pruned_hits = false;
    for (id, span) in active.spans.iter().enumerate() {
        let phrase_len = span.len();
        if phrase_len == 1 {
            singles.push(id);
            continue;
        }
        let hits = active.usage[id];
        if let Some(net_gain) = multi_byte_net_gain(hits, phrase_len, train_scale, width) {
            multis.push((f64_to_usize(net_gain * 100.0), id));
        } else if hits > 0 {
            pruned_hits = true;
        }
    }
    assert_eq!(
        singles.len(),
        distinct_bytes,
        "every present byte keeps its single-byte fallback"
    );
    if singles.len() + multis.len() > final_cap {
        multis.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        multis.truncate(final_cap - singles.len());
        // Every entry in `multis` passed `multi_byte_net_gain`, which requires `hits >= 1`,
        // so truncating `multis` always drops at least one hit phrase.
        pruned_hits = true;
    }

    let mut selected = Vec::with_capacity(singles.len() + multis.len());
    selected.extend_from_slice(&singles);
    for &(_, id) in &multis {
        selected.push(id);
    }
    assert!(
        selected.len() <= final_cap,
        "pruned selection fits within final_cap"
    );
    (selected, pruned_hits)
}
