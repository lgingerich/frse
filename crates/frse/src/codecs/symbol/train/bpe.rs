//! Flat in-place token-stream BPE trainer (`TokBPE`), reusable [`BpeWorkspace`], and
//! [`CandidateTable`] value type.

use super::super::index::{IndexBuildScratch, PhraseIndex, PhraseSpan, Short2Scratch};
use super::super::{PHRASE_LEN_MAX, SYMBOLS_MAX, SymbolWidth};
use crate::util::bytes::{FIBONACCI_HASH_MULTIPLIER, fnv64_parts};
use crate::util::{f64_to_usize, narrow, u64_to_usize};

/// Empty-slot sentinel for [`PairSlot::key`] and [`MergeSlot::key`].
const PAIR_EMPTY: u32 = u32::MAX;
/// Initial L1d-resident merge-table slot count (`2048` slots = `16 KiB`).
const MERGE_TABLE_INIT_SIZE: usize = 2_048;
/// Pair-table slot count for `U8` training (`32_768` slots, L2-friendly).
const PAIR_TABLE_SIZE_U8: usize = 32_768;
/// Pair-table slot count for `U12` training (`131_072` slots).
const PAIR_TABLE_SIZE_U12: usize = 131_072;
/// Linear-probe steps before a pair is left uncounted for this round. Pair counts only rank
/// merge candidates, so a dropped pair costs at most one missed merge, never correctness.
const PAIR_TABLE_PROBES_MAX: usize = 12;
const _: () = assert!(MERGE_TABLE_INIT_SIZE.is_power_of_two());
const _: () = assert!(PAIR_TABLE_SIZE_U8.is_power_of_two());
const _: () = assert!(PAIR_TABLE_SIZE_U12.is_power_of_two());
const _: () = assert!(PAIR_TABLE_SIZE_U8 <= PAIR_TABLE_SIZE_U12);

/// Maximum cumulative symbols (including reclaimed dead stepping stones) materialized across BPE
/// rounds before final pruning down to `<= final_cap <= SYMBOLS_MAX`.
pub(super) const POOL_CAP: usize = 16_384;
/// Capacity of `FlatPhraseSet` (`2 * POOL_CAP`), keeping load factor strictly `< 50%`.
const DEDUP_CAPACITY: usize = 2 * POOL_CAP;
/// Row separator in the flat in-place token stream (disjoint from all symbol IDs `< POOL_CAP`).
pub(super) const TOKEN_SENTINEL: u16 = u16::MAX;
const _: () = assert!(POOL_CAP < TOKEN_SENTINEL as usize);
const _: () = assert!(POOL_CAP.is_multiple_of(64));
const _: () = assert!(DEDUP_CAPACITY.is_power_of_two());

/// Training sample bytes budgeted per target dictionary slot (`64 * K`: `16 KiB` for `U8`, up to
/// `256 KiB` for `U12`).
pub(super) const BYTES_PER_SLOT: usize = 64;
/// Maximum bounded refill rounds after the scheduled `stage.rounds` to reclaim dictionary slots
/// vacated by dead stepping stones or overlapping merges in the final round.
pub(super) const REFILL_ROUNDS_MAX: usize = 4;

/// Wide-candidate (`U12`) code width in bytes (`12` bits = `1.5` bytes/token).
pub(super) const U12_CODE_BYTES: f64 = 1.5;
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
        let lp_wire = if self.lp_offsets.is_empty() {
            0
        } else {
            size_of::<u16>() + self.prefix_count() + self.lp_bytes.len()
        };
        4 + lp_wire + self.spans.len() + self.bytes.len()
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

/// Immutable per-stage parameters for `U8` [`run_token_bpe`].
pub(super) struct BpeStageParams<'a> {
    pub(super) train_samples: &'a [&'a [u8]],
    pub(super) present: [u64; 4],
    pub(super) distinct_bytes: u16,
    pub(super) final_cap: u16,
    pub(super) rounds: u8,
    pub(super) train_scale: f64,
}

/// Open-addressed deduplication set of byte slices stored inside a [`CandidateTable`].
#[derive(Debug)]
pub(super) struct FlatPhraseSet {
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
            touched: Vec::with_capacity(SYMBOLS_MAX),
        }
    }

    pub(super) fn clear(&mut self) {
        for &slot in &self.touched {
            self.hashes[slot as usize] = 0;
        }
        self.touched.clear();
    }

    #[inline]
    pub(super) fn insert_or_get(
        &mut self,
        hash: u64,
        parts: &[&[u8]],
        total_len: usize,
        table: &mut CandidateTable,
    ) -> (u16, bool) {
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

/// Packed L1d-resident merge-lookup hash slot (`8` bytes).
#[derive(Debug, Clone, Copy)]
struct MergeSlot {
    key: u32,
    id: u16,
}

impl MergeSlot {
    const EMPTY: Self = Self {
        key: PAIR_EMPTY,
        id: TOKEN_SENTINEL,
    };
}

const _: () = assert!(size_of::<PairSlot>() == 8);
const _: () = assert!(size_of::<MergeSlot>() == 8);

/// Reusable open-addressed adjacent-pair frequency table shared by `U8` (`TokBPE`) and `U12`
/// (`Geo-LPM-BPE`).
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
            slots: vec![PairSlot::EMPTY; PAIR_TABLE_SIZE_U8],
            touched: Vec::with_capacity(POOL_CAP),
            dense: false,
            cands: Vec::with_capacity(POOL_CAP),
            mask: narrow(PAIR_TABLE_SIZE_U8 - 1),
            hash_shift: u32::BITS - PAIR_TABLE_SIZE_U8.trailing_zeros(),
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

    pub(super) fn prepare(&mut self, is_u12: bool) {
        self.clear();
        let target_size = if is_u12 {
            PAIR_TABLE_SIZE_U12
        } else {
            PAIR_TABLE_SIZE_U8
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
        // Exact integer lower bound on `cnt` required to pass `expected * code_bytes > 1 + 2 = 3.0`
        // (the minimum possible merged length `2`). Because `code_bytes >= 1.0` and `scale_extra >= 0`,
        // `cnt = 4` always passes (`expected >= 4.0 > 3.0`), so `min_cnt_len2` is in `2..=4`.
        let mut min_cnt_len2: u32 = 2;
        while min_cnt_len2 < 4 {
            let c = f64::from(min_cnt_len2);
            let expected = c + (c - TRAIN_HIT_DISCOUNT) * scale_extra;
            if expected * code_bytes <= 3.0 {
                min_cnt_len2 += 1;
            } else {
                break;
            }
        }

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
            let expected =
                f64::from(cnt) + (f64::from(cnt) - TRAIN_HIT_DISCOUNT).max(0.0) * scale_extra;
            if expected * code_bytes <= (1 + merged_len) as f64 {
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

/// Reusable BPE / LPM-BPE training workspace owned by [`super::EncodeScratch`].
#[derive(Debug)]
pub(super) struct BpeWorkspace {
    pub(super) index: PhraseIndex,
    index_build: IndexBuildScratch,
    loaded: Option<TableSlot>,
    pub(super) loaded_single: [u16; 256],
    pub(super) pairs: PairTable,
    /// Dedicated L1d-resident open-addressed merge lookup table for `U8` `TokBPE`.
    merge_slots: Vec<MergeSlot>,
    /// Occupied `merge_slots` indices, so `clear_merge_table` touches only those.
    merge_touched: Vec<u32>,
    /// Bitset (`POOL_CAP / 64` words = `2 KiB`) marking `first` symbols that participate in at
    /// least one merge this round, letting `rewrite_token_stream_in_place` skip non-merging
    /// tokens without touching `merge_slots`.
    merge_first_bits: Vec<u64>,
    merge_mask: u32,
    merge_hash_shift: u32,
    dedup: FlatPhraseSet,
    pub(super) active: CandidateTable,
    /// Compact per-symbol byte lengths mirroring `active.spans` during training.
    pub(super) active_lens: Vec<u8>,
    pub(super) u8_stash: CandidateTable,
    /// Flat in-place token stream with [`TOKEN_SENTINEL`] row separators (`U8` stage only).
    token_buffer: Vec<u16>,
    /// Per-symbol active token counts during each training round.
    pub(super) symbol_counts: Vec<u32>,
}

impl BpeWorkspace {
    /// Allocate the workspace starting at `U8` pair-table size (`32_768` slots); grows lazily to
    /// `131_072` slots only if a `U12` stage runs.
    #[must_use]
    pub(super) fn new() -> Self {
        Self {
            index: PhraseIndex::with_buckets(SYMBOLS_MAX),
            index_build: IndexBuildScratch::new(),
            loaded: None,
            loaded_single: [u16::MAX; 256],
            pairs: PairTable::new_u8(),
            merge_slots: vec![MergeSlot::EMPTY; MERGE_TABLE_INIT_SIZE],
            merge_touched: Vec::with_capacity(512),
            merge_first_bits: vec![0u64; POOL_CAP / 64],
            merge_mask: narrow(MERGE_TABLE_INIT_SIZE - 1),
            merge_hash_shift: u32::BITS - MERGE_TABLE_INIT_SIZE.trailing_zeros(),
            dedup: FlatPhraseSet::new(DEDUP_CAPACITY),
            active: CandidateTable::with_capacity(POOL_CAP * 8, POOL_CAP),
            active_lens: Vec::with_capacity(POOL_CAP),
            u8_stash: CandidateTable::with_capacity(256 * usize::from(PHRASE_LEN_MAX), 256),
            token_buffer: Vec::with_capacity(BYTES_PER_SLOT * 256),
            symbol_counts: Vec::with_capacity(POOL_CAP),
        }
    }

    /// Mark `self.index` / `short2` as not holding any finalized candidate slot.
    #[inline]
    pub(super) fn invalidate_loaded(&mut self) {
        self.loaded = None;
    }

    /// Borrow the candidate table stored in `slot`.
    #[inline]
    pub(super) fn candidate_table(&self, slot: TableSlot) -> &CandidateTable {
        match slot {
            TableSlot::U8Stash => &self.u8_stash,
            TableSlot::Active => &self.active,
        }
    }

    /// Ensure `self.index`, `self.loaded_single`, and `short2` hold `slot`, skipping the rebuild
    /// when `self.loaded == Some(slot)`.
    pub(super) fn ensure_loaded(&mut self, slot: TableSlot, short2: &mut Short2Scratch) {
        if self.loaded == Some(slot) {
            return;
        }
        let table = match slot {
            TableSlot::U8Stash => &self.u8_stash,
            TableSlot::Active => &self.active,
        };
        table.populate_single(&mut self.loaded_single);
        self.index.rebuild_from_phrases(
            &mut self.index_build,
            Some(short2),
            table
                .spans
                .iter()
                .enumerate()
                .map(|(id, span)| (narrow(id), narrow(span.offset()), span.bytes(&table.bytes))),
            table.bytes.as_slice(),
        );
        self.loaded = Some(slot);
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

    fn clear_merge_table(&mut self) {
        for &slot in &self.merge_touched {
            let entry = &mut self.merge_slots[slot as usize];
            let first = (entry.key >> 16) as usize;
            self.merge_first_bits[first >> 6] = 0;
            *entry = MergeSlot::EMPTY;
        }
        self.merge_touched.clear();
    }

    fn prepare_merge_table(&mut self, add_budget: usize, cand_count: usize) {
        self.clear_merge_table();
        // Size to >= 4x `add_budget` and >= 2x `cand_count` (power of two, min 64) so load factor
        // stays <= 50% (typically <= 25%) and linear probing always terminates cleanly.
        let target_size = add_budget
            .saturating_mul(4)
            .max(cand_count.saturating_mul(2))
            .max(64)
            .next_power_of_two();
        if self.merge_slots.len() < target_size {
            self.merge_slots.resize(target_size, MergeSlot::EMPTY);
        }
        self.merge_mask = narrow(target_size - 1);
        self.merge_hash_shift = u32::BITS - target_size.trailing_zeros();
    }

    pub(super) fn reset_round_tables(&mut self, symbol_count: usize) {
        assert!(
            symbol_count <= POOL_CAP,
            "the BPE symbol pool holds at most POOL_CAP phrases"
        );
        self.symbol_counts.clear();
        self.symbol_counts.resize(symbol_count, 0);
        self.pairs.clear();
    }

    #[inline(always)]
    fn insert_pair_merge(&mut self, pair_key: u32, new_id: u16) {
        let first = (pair_key >> 16) as usize;
        self.merge_first_bits[first >> 6] |= 1u64 << (first & 63);
        let mask = self.merge_mask as usize;
        let mut slot_index = (pair_key.wrapping_mul(FIBONACCI_HASH_MULTIPLIER)
            >> self.merge_hash_shift) as usize
            & mask;
        loop {
            let slot = &mut self.merge_slots[slot_index];
            if slot.key == PAIR_EMPTY {
                slot.key = pair_key;
                slot.id = new_id;
                self.merge_touched.push(narrow(slot_index));
                return;
            }
            assert_ne!(
                slot.key, pair_key,
                "each selected pair key is materialized at most once per round"
            );
            slot_index = (slot_index + 1) & mask;
        }
    }

    #[inline(always)]
    fn lookup_pair_merge(&self, first: u16, second: u16) -> u16 {
        let pair_key = (u32::from(first) << 16) | u32::from(second);
        let mask = self.merge_mask as usize;
        let mut slot_index = (pair_key.wrapping_mul(FIBONACCI_HASH_MULTIPLIER)
            >> self.merge_hash_shift) as usize
            & mask;
        loop {
            let slot = self.merge_slots[slot_index];
            if slot.key == pair_key {
                return slot.id;
            }
            if slot.key == PAIR_EMPTY {
                return TOKEN_SENTINEL;
            }
            slot_index = (slot_index + 1) & mask;
        }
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
    is_u12: bool,
) -> Option<f64> {
    let hits_min = if train_scale <= 1.0 { 2 } else { 1 };
    if hits < hits_min {
        return None;
    }
    let scale_extra = (train_scale - 1.0).max(0.0);
    let expected = (hits as f64) + ((hits as f64) - TRAIN_HIT_DISCOUNT).max(0.0) * scale_extra;
    let code_bytes = if is_u12 { U12_CODE_BYTES } else { 1.0 };
    let saving_per_hit = (phrase_len as f64) - code_bytes;
    let wire_cost = (1 + phrase_len) as f64;
    let net_gain = expected * saving_per_hit - wire_cost;
    (net_gain > 0.0).then_some(net_gain)
}

/// Deterministic in-place token-BPE trainer (`TokBPE`) for `U8` (`final_cap <= 256`).
///
/// Populates `bpe.active` and returns `(selected_symbol_indices, final_token_count)` where
/// `selected_symbol_indices.len() <= final_cap`.
pub(super) fn run_token_bpe(
    bpe: &mut BpeWorkspace,
    stage: &BpeStageParams<'_>,
) -> (Vec<usize>, usize) {
    let final_cap = usize::from(stage.final_cap);
    let distinct_bytes = usize::from(stage.distinct_bytes);
    assert!(
        final_cap <= 256,
        "run_token_bpe trains U8 tables (U12 uses Geo-LPM-BPE)"
    );
    assert!(
        final_cap >= distinct_bytes,
        "all mandatory single-byte fallback phrases fit in final_cap"
    );

    bpe.pairs.prepare(false);
    seed_token_stream(bpe, stage.train_samples, stage.present, distinct_bytes);

    let rounds = usize::from(stage.rounds);
    let max_rounds = if rounds == 0 {
        0
    } else {
        rounds + REFILL_ROUNDS_MAX
    };
    for round in 0..max_rounds {
        if bpe.token_buffer.len() < 2 || bpe.active.spans.len() >= POOL_CAP {
            break;
        }
        let active_syms = count_active_and_pairs(bpe, stage);
        let rem_slots = final_cap.saturating_sub(active_syms);
        if rem_slots == 0 {
            break;
        }
        let add_budget = if round < rounds {
            rem_slots.div_ceil(rounds - round)
        } else {
            rem_slots
        };
        if bpe
            .pairs
            .collect_candidates(&bpe.active_lens, add_budget, 1.0, stage.train_scale)
            == 0
        {
            break;
        }
        let added = materialize_pair_merges(bpe, add_budget);
        if added == 0 {
            break;
        }
        rewrite_token_stream_in_place(bpe);
    }

    prune_token_bpe_symbols(bpe, stage)
}

/// Seed mandatory single-byte symbols into `bpe.active` and build the flat token stream with
/// [`TOKEN_SENTINEL`] row separators.
fn seed_token_stream(
    bpe: &mut BpeWorkspace,
    train_samples: &[&[u8]],
    present: [u64; 4],
    distinct_bytes: usize,
) {
    bpe.seed_active_singles(present, distinct_bytes);
    bpe.token_buffer.clear();
    for &row in train_samples {
        if row.is_empty() {
            continue;
        }
        for &byte in row {
            let code = bpe.loaded_single[usize::from(byte)];
            assert_ne!(
                code, TOKEN_SENTINEL,
                "every byte in training samples was scanned into present"
            );
            bpe.token_buffer.push(code);
        }
        bpe.token_buffer.push(TOKEN_SENTINEL);
    }
}

/// Count profitable active symbols and adjacent pair frequencies (`len(a) + len(b) <= PHRASE_LEN_MAX`)
/// in a single linear pass over `bpe.token_buffer`, returning `active_syms`.
fn count_active_and_pairs(bpe: &mut BpeWorkspace, stage: &BpeStageParams<'_>) -> usize {
    let token_len = bpe.token_buffer.len();
    let cur_syms = bpe.active.spans.len();
    assert_eq!(
        bpe.active_lens.len(),
        cur_syms,
        "active_lens stays in sync with active.spans"
    );
    bpe.reset_round_tables(cur_syms);

    let phrase_len_max = u16::from(PHRASE_LEN_MAX);
    let mut prev = TOKEN_SENTINEL;
    let mut prev_len = 0u8;
    for i in 0..token_len {
        let tok = bpe.token_buffer[i];
        if tok == TOKEN_SENTINEL {
            prev = TOKEN_SENTINEL;
            continue;
        }
        let tok_idx = usize::from(tok);
        bpe.symbol_counts[tok_idx] += 1;
        let tok_len = bpe.active_lens[tok_idx];
        if prev != TOKEN_SENTINEL && u16::from(prev_len) + u16::from(tok_len) <= phrase_len_max {
            bpe.pairs.inc(prev, tok);
        }
        prev = tok;
        prev_len = tok_len;
    }

    let distinct_bytes = usize::from(stage.distinct_bytes);
    let mut active_syms = distinct_bytes;
    for id in distinct_bytes..cur_syms {
        let count = u64::from(bpe.symbol_counts[id]);
        if count > 0
            && multi_byte_net_gain(
                count,
                usize::from(bpe.active_lens[id]),
                stage.train_scale,
                false,
            )
            .is_some()
        {
            active_syms += 1;
        }
    }
    active_syms
}

fn materialize_pair_merges(bpe: &mut BpeWorkspace, add_budget: usize) -> usize {
    let cand_count = bpe.pairs.cands().len();
    bpe.prepare_merge_table(add_budget, cand_count);
    let mut added = 0usize;
    for cand_idx in 0..cand_count {
        if added >= add_budget || bpe.active.spans.len() >= POOL_CAP {
            break;
        }
        let key = bpe.pairs.cands()[cand_idx].1;
        let (new_id, _, is_new) = bpe.materialize_pair(key);
        bpe.insert_pair_merge(key, new_id);
        if is_new {
            added += 1;
        }
    }
    added
}

/// Linear in-place rewrite of `bpe.token_buffer`, replacing adjacent pairs selected in the
/// current round with their merged symbol IDs.
fn rewrite_token_stream_in_place(bpe: &mut BpeWorkspace) {
    let token_len = bpe.token_buffer.len();
    let mut read = 0usize;
    let mut write = 0usize;
    while read < token_len {
        let first = bpe.token_buffer[read];
        if first != TOKEN_SENTINEL
            && read + 1 < token_len
            && ((bpe.merge_first_bits[usize::from(first >> 6)] >> (first & 63)) & 1) != 0
        {
            let second = bpe.token_buffer[read + 1];
            if second != TOKEN_SENTINEL {
                let merged_id = bpe.lookup_pair_merge(first, second);
                if merged_id != TOKEN_SENTINEL {
                    bpe.token_buffer[write] = merged_id;
                    write += 1;
                    read += 2;
                    continue;
                }
            }
        }
        bpe.token_buffer[write] = first;
        write += 1;
        read += 1;
    }
    bpe.token_buffer.truncate(write);
}

/// Select all single-byte fallbacks plus the top profitable multi-byte symbols (by net wire
/// gain, deterministic tie-break by index) fitting within `final_cap`.
pub(super) fn prune_selected_symbols(
    active: &CandidateTable,
    distinct_bytes: usize,
    final_cap: usize,
    train_scale: f64,
    is_u12: bool,
) -> Vec<usize> {
    let mut singles = Vec::with_capacity(distinct_bytes);
    let mut multis: Vec<(usize, usize)> = Vec::with_capacity(active.spans.len());
    for (id, span) in active.spans.iter().enumerate() {
        let phrase_len = span.len();
        if phrase_len == 1 {
            singles.push(id);
            continue;
        }
        let hits = active.usage[id];
        if let Some(net_gain) = multi_byte_net_gain(hits, phrase_len, train_scale, is_u12) {
            multis.push((f64_to_usize(net_gain * 100.0), id));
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
    selected
}

/// Count final token usage from `bpe.token_buffer` and prune active multi-byte symbols to
/// `<= stage.final_cap` by net wire gain.
fn prune_token_bpe_symbols(
    bpe: &mut BpeWorkspace,
    stage: &BpeStageParams<'_>,
) -> (Vec<usize>, usize) {
    let distinct_bytes = usize::from(stage.distinct_bytes);
    let final_cap = usize::from(stage.final_cap);
    bpe.active.usage.clear();
    bpe.active.usage.resize(bpe.active.spans.len(), 0);
    let mut final_tokens = 0usize;
    for &token in &bpe.token_buffer {
        if token != TOKEN_SENTINEL {
            bpe.active.usage[usize::from(token)] += 1;
            final_tokens += 1;
        }
    }
    let selected = prune_selected_symbols(
        &bpe.active,
        distinct_bytes,
        final_cap,
        stage.train_scale,
        false,
    );
    (selected, final_tokens)
}
