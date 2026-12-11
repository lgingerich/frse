//! Flat in-place token-stream BPE trainer (`TokBPE`), reusable [`BpeWorkspace`], and
//! [`CandidateTable`] value type.

use super::super::index::{IndexBuildScratch, PhraseIndex, PhraseSpan, Short2Scratch};
use super::super::{PHRASE_LEN_MAX, SYMBOLS_MAX};
use crate::util::bytes::{FIBONACCI_HASH_MULTIPLIER, fnv64_parts};
use crate::util::{f64_to_usize, narrow, u64_to_usize};

/// Pair-table slot count for `U8` training (`32_768` slots, L2-friendly).
const PAIR_TABLE_SIZE_U8: usize = 32_768;
/// Pair-table slot count for `U12` training (`131_072` slots).
const PAIR_TABLE_SIZE_U12: usize = 131_072;
/// Linear-probe steps before a pair is left uncounted for this round. Pair counts only rank
/// merge candidates, so a dropped pair costs at most one missed merge, never correctness.
const PAIR_TABLE_PROBES_MAX: usize = 12;
const _: () = assert!(PAIR_TABLE_SIZE_U8.is_power_of_two());
const _: () = assert!(PAIR_TABLE_SIZE_U12.is_power_of_two());
const _: () = assert!(PAIR_TABLE_SIZE_U8 <= PAIR_TABLE_SIZE_U12);

/// Maximum cumulative symbols (including reclaimed dead stepping stones) materialized across BPE
/// rounds before final pruning down to `<= final_cap <= SYMBOLS_MAX`.
const POOL_CAP: usize = 16_384;
/// Capacity of `FlatPhraseSet` (`2 * POOL_CAP`), keeping load factor strictly `< 50%`.
const DEDUP_CAPACITY: usize = 2 * POOL_CAP;
/// Row separator in the flat in-place token stream (disjoint from all symbol IDs `< POOL_CAP`).
const TOKEN_SENTINEL: u16 = u16::MAX;
const _: () = assert!(POOL_CAP < TOKEN_SENTINEL as usize);
const _: () = assert!(DEDUP_CAPACITY.is_power_of_two());

/// Training sample bytes budgeted per target dictionary slot (`64 * K`: `16 KiB` for `U8`, up to
/// `256 KiB` for `U12`).
pub(super) const BYTES_PER_SLOT: usize = 64;
/// Retained `token_buffer` token capacity cap after a `U12` training stage (`64 KiB` in `u16`s),
/// preventing a single large `U12` block from pinning `~512 KiB` in a long-lived `FrseEncoder`.
const TOKEN_BUFFER_RETAIN_CAP: usize = BYTES_PER_SLOT * 256 * 2;
/// Maximum bounded refill rounds after the scheduled `stage.rounds` to reclaim dictionary slots
/// vacated by dead stepping stones or overlapping merges in the final round.
const REFILL_ROUNDS_MAX: usize = 4;

/// Wide-candidate (`U12`) code width in bytes (`12` bits = `1.5` bytes/token).
const U12_CODE_BYTES: f64 = 1.5;
/// Good-Turing-style discount on each training hit before scaling it to the block: phrases were
/// merged because they were frequent in the training sample, which overstates their true rate.
const TRAIN_HIT_DISCOUNT: f64 = 0.75;

/// Which candidate dictionary is currently loaded in [`BpeWorkspace::index`] and `Short2Scratch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LoadedCandidate {
    None,
    U8,
    U12,
}

/// Self-contained candidate phrase dictionary stored as a flat byte arena, phrase spans, and
/// per-phrase training usage counts.
#[derive(Debug)]
pub(super) struct CandidateTable {
    pub(super) bytes: Vec<u8>,
    pub(super) spans: Vec<PhraseSpan>,
    pub(super) usage: Vec<u64>,
}

impl CandidateTable {
    pub(super) fn with_capacity(byte_cap: usize, span_cap: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(byte_cap),
            spans: Vec::with_capacity(span_cap),
            usage: Vec::with_capacity(span_cap),
        }
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        self.bytes.clear();
        self.spans.clear();
        self.usage.clear();
    }

    /// Exact `SymbolTable::write_wire` byte length (`4B` header + `1B` len/symbol + phrase bytes).
    #[inline]
    pub(super) fn wire_len(&self) -> usize {
        4 + self.spans.len() + self.bytes.len()
    }

    /// `true` when every phrase in `self` is a 1-byte fallback (zero multi-byte phrases).
    #[inline]
    pub(super) fn all_single_byte(&self) -> bool {
        self.bytes.len() == self.spans.len()
    }

    /// Copy the phrases indexed by `selected` from `src` into `self` (replacing `self`).
    pub(super) fn copy_selected_from(&mut self, src: &Self, selected: &[usize]) {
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
    pub(super) fn compact_sorted(&mut self, sorted_indices: &[usize]) {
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
    pub(super) fn populate_single(&self, single: &mut [u16; 256]) {
        single.fill(u16::MAX);
        for (id, span) in self.spans.iter().enumerate() {
            if span.len() == 1 {
                let byte = self.bytes[span.offset()];
                single[usize::from(byte)] = narrow(id);
            }
        }
    }
}

/// Immutable per-stage parameters for [`run_token_bpe`].
pub(super) struct BpeStageParams<'a> {
    pub(super) train_samples: &'a [&'a [u8]],
    pub(super) present: [u64; 4],
    pub(super) distinct_bytes: u16,
    pub(super) final_cap: u16,
    pub(super) rounds: u8,
    pub(super) train_scale: f64,
    pub(super) is_u12: bool,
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
            touched: Vec::with_capacity(SYMBOLS_MAX),
        }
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

/// Reusable BPE training workspace owned by [`super::EncodeScratch`].
#[derive(Debug)]
pub(crate) struct BpeWorkspace {
    pub(super) index: PhraseIndex,
    index_build: IndexBuildScratch,
    pub(super) loaded: LoadedCandidate,
    pub(super) loaded_single: [u16; 256],
    pair_keys: Vec<u32>,
    pair_counts: Vec<u32>,
    /// Merged symbol ID for pairs selected in the current BPE round (`TOKEN_SENTINEL` otherwise).
    pair_merge_id: Vec<u16>,
    /// Occupied `pair_keys` slot indices, so `clear_pair_table` touches only those.
    pair_touched: Vec<u32>,
    /// Reusable per-round merge candidate list `(count, pair_slot)`.
    pair_cands: Vec<(u64, u32)>,
    pair_mask: u32,
    pair_hash_shift: u32,
    dedup: FlatPhraseSet,
    pub(super) active: CandidateTable,
    pub(super) u8_stash: CandidateTable,
    /// Flat in-place token stream with [`TOKEN_SENTINEL`] row separators.
    token_buffer: Vec<u16>,
    /// Per-symbol active token counts during each BPE round.
    symbol_counts: Vec<u32>,
}

impl BpeWorkspace {
    /// Allocate the workspace starting at `U8` pair-table size (`32_768` slots); grows lazily to
    /// `131_072` slots only if a `U12` stage runs.
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            index: PhraseIndex::with_buckets(2048),
            index_build: IndexBuildScratch::new(),
            loaded: LoadedCandidate::None,
            loaded_single: [u16::MAX; 256],
            pair_keys: vec![u32::MAX; PAIR_TABLE_SIZE_U8],
            pair_counts: vec![0u32; PAIR_TABLE_SIZE_U8],
            pair_merge_id: vec![TOKEN_SENTINEL; PAIR_TABLE_SIZE_U8],
            pair_touched: Vec::with_capacity(POOL_CAP),
            pair_cands: Vec::with_capacity(POOL_CAP),
            pair_mask: narrow(PAIR_TABLE_SIZE_U8 - 1),
            pair_hash_shift: u32::BITS - PAIR_TABLE_SIZE_U8.trailing_zeros(),
            dedup: FlatPhraseSet::new(DEDUP_CAPACITY),
            active: CandidateTable::with_capacity(POOL_CAP * 8, POOL_CAP),
            u8_stash: CandidateTable::with_capacity(256 * usize::from(PHRASE_LEN_MAX), 256),
            token_buffer: Vec::with_capacity(BYTES_PER_SLOT * 256),
            symbol_counts: Vec::with_capacity(POOL_CAP),
        }
    }

    /// Ensure `self.index`, `self.loaded_single`, and `short2` hold `candidate`, skipping the
    /// rebuild when `self.loaded == candidate`.
    pub(super) fn ensure_loaded(&mut self, candidate: LoadedCandidate, short2: &mut Short2Scratch) {
        assert_ne!(
            candidate,
            LoadedCandidate::None,
            "ensure_loaded requires U8 or U12"
        );
        if self.loaded == candidate {
            return;
        }
        let table = match candidate {
            LoadedCandidate::U8 => &self.u8_stash,
            LoadedCandidate::U12 => &self.active,
            LoadedCandidate::None => unreachable!(),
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
        self.loaded = candidate;
    }

    /// Seed `self.active` with one single-byte symbol per present byte in ascending byte order.
    pub(super) fn seed_single_byte_symbols(&mut self, present: [u64; 4]) {
        self.active.clear();
        for byte in 0u8..=u8::MAX {
            if ((present[usize::from(byte >> 6)] >> (byte & 63)) & 1) != 0 {
                let offset = self.active.bytes.len();
                self.active.bytes.push(byte);
                self.active.spans.push(PhraseSpan::new(offset, 1));
                self.active.usage.push(1);
            }
        }
        let present_count: u32 = present.iter().map(|word| word.count_ones()).sum();
        assert_eq!(
            self.active.spans.len(),
            present_count as usize,
            "one single-byte phrase per present byte"
        );
    }

    fn clear_pair_table(&mut self) {
        for &slot in &self.pair_touched {
            let slot_index = slot as usize;
            self.pair_keys[slot_index] = u32::MAX;
            self.pair_counts[slot_index] = 0;
            self.pair_merge_id[slot_index] = TOKEN_SENTINEL;
        }
        self.pair_touched.clear();
    }

    fn prepare_pair_table(&mut self, is_u12: bool) {
        self.clear_pair_table();
        let target_size = if is_u12 {
            PAIR_TABLE_SIZE_U12
        } else {
            PAIR_TABLE_SIZE_U8
        };
        if self.pair_keys.len() < target_size {
            self.pair_keys.resize(target_size, u32::MAX);
            self.pair_counts.resize(target_size, 0);
            self.pair_merge_id.resize(target_size, TOKEN_SENTINEL);
        }
        self.pair_mask = narrow(target_size - 1);
        self.pair_hash_shift = u32::BITS - target_size.trailing_zeros();
    }

    fn reset_round_tables(&mut self, symbol_count: usize) {
        assert!(
            symbol_count <= POOL_CAP,
            "the BPE symbol pool holds at most POOL_CAP phrases"
        );
        self.symbol_counts.clear();
        self.symbol_counts.resize(symbol_count, 0);
        self.clear_pair_table();
    }

    fn cap_token_buffer_capacity(&mut self) {
        self.token_buffer.clear();
        if self.token_buffer.capacity() > TOKEN_BUFFER_RETAIN_CAP {
            self.token_buffer.shrink_to(TOKEN_BUFFER_RETAIN_CAP);
        }
    }

    #[inline(always)]
    fn inc_pair(&mut self, first: u16, second: u16) {
        let pair_key = (u32::from(first) << 16) | u32::from(second);
        let mask = self.pair_mask as usize;
        let mut slot_index = (pair_key.wrapping_mul(FIBONACCI_HASH_MULTIPLIER)
            >> self.pair_hash_shift) as usize
            & mask;
        for _ in 0..PAIR_TABLE_PROBES_MAX {
            let existing_key = self.pair_keys[slot_index];
            if existing_key == pair_key {
                self.pair_counts[slot_index] += 1;
                return;
            }
            if existing_key == u32::MAX {
                self.pair_keys[slot_index] = pair_key;
                self.pair_counts[slot_index] = 1;
                self.pair_touched.push(narrow(slot_index));
                return;
            }
            slot_index = (slot_index + 1) & mask;
        }
    }

    #[inline(always)]
    fn lookup_pair_merge(&self, first: u16, second: u16) -> u16 {
        let pair_key = (u32::from(first) << 16) | u32::from(second);
        let mask = self.pair_mask as usize;
        let mut slot_index = (pair_key.wrapping_mul(FIBONACCI_HASH_MULTIPLIER)
            >> self.pair_hash_shift) as usize
            & mask;
        for _ in 0..PAIR_TABLE_PROBES_MAX {
            let existing_key = self.pair_keys[slot_index];
            if existing_key == pair_key {
                return self.pair_merge_id[slot_index];
            }
            if existing_key == u32::MAX {
                return TOKEN_SENTINEL;
            }
            slot_index = (slot_index + 1) & mask;
        }
        TOKEN_SENTINEL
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

/// Unified deterministic in-place token-BPE trainer (`TokBPE-64B-10r-reclaim`) shared by both
/// `U8` (`final_cap = 256`) and `U12` (`final_cap <= SYMBOLS_MAX`).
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
        final_cap <= SYMBOLS_MAX,
        "final dictionary capacity fits within SYMBOLS_MAX"
    );
    assert!(
        final_cap >= distinct_bytes,
        "all mandatory single-byte fallback phrases fit in final_cap"
    );

    bpe.prepare_pair_table(stage.is_u12);
    seed_token_stream(bpe, stage.train_samples, stage.present, distinct_bytes);

    let code_bytes = if stage.is_u12 { U12_CODE_BYTES } else { 1.0 };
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
        let added = select_and_materialize_merges(bpe, add_budget, code_bytes, stage.train_scale);
        if added == 0 {
            break;
        }
        rewrite_token_stream_in_place(bpe);
    }

    let result = prune_token_bpe_symbols(bpe, stage);
    if stage.is_u12 {
        bpe.cap_token_buffer_capacity();
    }
    result
}

/// Seed mandatory single-byte symbols into `bpe.active` and build the flat token stream with
/// [`TOKEN_SENTINEL`] row separators.
fn seed_token_stream(
    bpe: &mut BpeWorkspace,
    train_samples: &[&[u8]],
    present: [u64; 4],
    distinct_bytes: usize,
) {
    bpe.active.clear();
    bpe.dedup.clear();
    let mut single_code = [TOKEN_SENTINEL; 256];
    for byte in 0u8..=u8::MAX {
        if ((present[usize::from(byte >> 6)] >> (byte & 63)) & 1) != 0 {
            let hash = fnv64_parts(&[&[byte]]);
            let (id, is_new) = bpe
                .dedup
                .insert_or_get(hash, &[&[byte]], 1, &mut bpe.active);
            assert!(
                is_new,
                "single bytes are inserted once in ascending byte order"
            );
            single_code[usize::from(byte)] = id;
        }
    }
    assert_eq!(
        bpe.active.spans.len(),
        distinct_bytes,
        "one single-byte phrase per present byte"
    );

    bpe.token_buffer.clear();
    for &row in train_samples {
        if row.is_empty() {
            continue;
        }
        for &byte in row {
            let code = single_code[usize::from(byte)];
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
    bpe.reset_round_tables(cur_syms);

    let phrase_len_max = usize::from(PHRASE_LEN_MAX);
    let mut i = 0usize;
    while i + 1 < token_len {
        let first = bpe.token_buffer[i];
        if first == TOKEN_SENTINEL {
            i += 1;
            continue;
        }
        bpe.symbol_counts[usize::from(first)] += 1;
        let second = bpe.token_buffer[i + 1];
        if second == TOKEN_SENTINEL {
            i += 2;
            continue;
        }
        let merged_len = bpe.active.spans[usize::from(first)].len()
            + bpe.active.spans[usize::from(second)].len();
        if merged_len <= phrase_len_max {
            bpe.inc_pair(first, second);
        }
        i += 1;
    }
    if bpe.token_buffer[token_len - 1] != TOKEN_SENTINEL {
        let last = bpe.token_buffer[token_len - 1];
        bpe.symbol_counts[usize::from(last)] += 1;
    }

    let distinct_bytes = usize::from(stage.distinct_bytes);
    let mut active_syms = distinct_bytes;
    for id in distinct_bytes..cur_syms {
        let count = u64::from(bpe.symbol_counts[id]);
        if count > 0
            && multi_byte_net_gain(
                count,
                bpe.active.spans[id].len(),
                stage.train_scale,
                stage.is_u12,
            )
            .is_some()
        {
            active_syms += 1;
        }
    }
    active_syms
}

/// Gate adjacent pairs by `count >= 2` and continuous Good-Turing wire cost, rank by frequency
/// (deterministic tie-break by pair key), and materialize up to `add_budget` new phrases.
fn select_and_materialize_merges(
    bpe: &mut BpeWorkspace,
    add_budget: usize,
    code_bytes: f64,
    train_scale: f64,
) -> usize {
    let scale_extra = (train_scale - 1.0).max(0.0);
    bpe.pair_cands.clear();
    for &slot in &bpe.pair_touched {
        let cnt = bpe.pair_counts[slot as usize];
        if cnt < 2 {
            continue;
        }
        let key = bpe.pair_keys[slot as usize];
        let first = (key >> 16) as usize;
        let second = (key & 0xFFFF) as usize;
        let merged_len = bpe.active.spans[first].len() + bpe.active.spans[second].len();
        let expected =
            f64::from(cnt) + (f64::from(cnt) - TRAIN_HIT_DISCOUNT).max(0.0) * scale_extra;
        if expected * code_bytes <= (1 + merged_len) as f64 {
            continue;
        }
        bpe.pair_cands.push((u64::from(cnt), slot));
    }
    if bpe.pair_cands.is_empty() {
        return 0;
    }

    let pair_keys = &bpe.pair_keys;
    let cmp_cands = |a: &(u64, u32), b: &(u64, u32)| {
        b.0.cmp(&a.0)
            .then_with(|| pair_keys[a.1 as usize].cmp(&pair_keys[b.1 as usize]))
    };
    let select_cap = add_budget.saturating_mul(2);
    if bpe.pair_cands.len() > select_cap {
        bpe.pair_cands.select_nth_unstable_by(select_cap, cmp_cands);
        bpe.pair_cands.truncate(select_cap);
    }
    bpe.pair_cands.sort_unstable_by(cmp_cands);

    materialize_pair_merges(bpe, add_budget)
}

fn materialize_pair_merges(bpe: &mut BpeWorkspace, add_budget: usize) -> usize {
    let mut added = 0usize;
    let mut tmp = [0u8; PHRASE_LEN_MAX as usize];
    for cand_idx in 0..bpe.pair_cands.len() {
        if added >= add_budget || bpe.active.spans.len() >= POOL_CAP {
            break;
        }
        let slot = bpe.pair_cands[cand_idx].1 as usize;
        let key = bpe.pair_keys[slot];
        let first = (key >> 16) as usize;
        let second = (key & 0xFFFF) as usize;
        let first_span = bpe.active.spans[first];
        let second_span = bpe.active.spans[second];
        let first_len = first_span.len();
        let merged_len = first_len + second_span.len();
        tmp[..first_len].copy_from_slice(first_span.bytes(&bpe.active.bytes));
        tmp[first_len..merged_len].copy_from_slice(second_span.bytes(&bpe.active.bytes));
        let phrase = &tmp[..merged_len];
        let hash = fnv64_parts(&[phrase]);
        let (new_id, is_new) =
            bpe.dedup
                .insert_or_get(hash, &[phrase], merged_len, &mut bpe.active);
        bpe.pair_merge_id[slot] = new_id;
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
        if first != TOKEN_SENTINEL && read + 1 < token_len {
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

    let mut singles = Vec::with_capacity(distinct_bytes);
    let mut multis: Vec<(usize, usize)> = Vec::with_capacity(bpe.active.spans.len());
    for (id, span) in bpe.active.spans.iter().enumerate() {
        let phrase_len = span.len();
        if phrase_len == 1 {
            singles.push(id);
            continue;
        }
        let hits = bpe.active.usage[id];
        if let Some(net_gain) =
            multi_byte_net_gain(hits, phrase_len, stage.train_scale, stage.is_u12)
        {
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
    (selected, final_tokens)
}
