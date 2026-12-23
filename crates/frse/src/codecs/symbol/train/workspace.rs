//! Reusable [`BpeWorkspace`], [`CandidateTable`], [`PairTable`], and shared symbol pruning
//! primitives for unified `Geo-LPM-BPE` training.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use super::super::index::{IndexBuildScratch, PhraseIndex, PhraseSpan, Short2Lut, Short2Scratch};
use super::super::{PHRASE_LEN_MAX, SymbolWidth};
use crate::util::bytes::{FIBONACCI_HASH_MULTIPLIER, FastBytesBuildHasher, PrefixHashMatcher};
use crate::util::{f64_to_usize, narrow};

const PAIR_EMPTY: u32 = u32::MAX;
const PAIR_TABLE_SIZE_SMALL: usize = 8_192;
const PAIR_TABLE_SIZE_U8: usize = 32_768;
const PAIR_TABLE_SIZE_U12: usize = 131_072;
/// Linear-probe steps before a pair is left uncounted for this round (ranking-only).
const PAIR_TABLE_PROBES_MAX: usize = 12;
const _: () = assert!(PAIR_TABLE_SIZE_SMALL.is_power_of_two());
const _: () = assert!(PAIR_TABLE_SIZE_U8.is_power_of_two());
const _: () = assert!(PAIR_TABLE_SIZE_U12.is_power_of_two());

/// Maximum cumulative symbols (including reclaimed dead stepping stones) materialized across BPE
/// rounds before final pruning down to `<= final_cap <= SYMBOLS_MAX`.
pub(super) const POOL_CAP: usize = 16_384;
/// Sentinel symbol ID representing "no previous token" during adjacent-pair scanning.
pub(super) const TOKEN_SENTINEL: u16 = u16::MAX;
const _: () = assert!(POOL_CAP < TOKEN_SENTINEL as usize);

/// Training sample bytes budgeted per target dictionary slot (`64 * K`).
pub(super) const BYTES_PER_SLOT: usize = 64;
/// Maximum bounded refill rounds after the scheduled `stage.rounds`.
pub(super) const REFILL_ROUNDS_MAX: usize = 4;
/// Good-Turing-style discount on training hits before scaling to the block.
const TRAIN_HIT_DISCOUNT: f64 = 0.75;

/// Self-contained candidate phrase dictionary stored as a flat byte arena, phrase spans,
/// and optional surviving token-0 `LongPrefix` phrases.
#[derive(Debug)]
pub(super) struct CandidateTable {
    pub(super) bytes: Vec<u8>,
    pub(super) spans: Vec<PhraseSpan>,
    pub(super) lp_offsets: Vec<u32>,
    pub(super) lp_bytes: Vec<u8>,
}

impl CandidateTable {
    pub(super) fn with_capacity(byte_cap: usize, span_cap: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(byte_cap),
            spans: Vec::with_capacity(span_cap),
            lp_offsets: Vec::new(),
            lp_bytes: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        self.bytes.clear();
        self.spans.clear();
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
        4 + lp_wire + self.spans.len() + self.bytes.len()
    }

    pub(super) fn copy_selected_from(&mut self, src: &Self, selected: &[usize]) {
        self.clear();
        for &old_index in selected {
            let span = src.spans[old_index];
            let target_offset = self.bytes.len();
            self.bytes.extend_from_slice(span.bytes(&src.bytes));
            self.spans.push(PhraseSpan::new(target_offset, span.len()));
        }
    }

    /// Compact `self` in-place to strictly ascending `sorted_indices`.
    /// Monotonic phrase offsets guarantee `write_offset <= old_offset`.
    pub(super) fn compact_sorted(&mut self, sorted_indices: &[usize]) {
        let mut write_offset = 0usize;
        for (new_id, &old_index) in sorted_indices.iter().enumerate() {
            let span = self.spans[old_index];
            let (old_offset, len) = (span.offset(), span.len());
            assert!(
                write_offset <= old_offset,
                "ascending phrase indices compact monotonically in place"
            );
            if write_offset != old_offset {
                self.bytes
                    .copy_within(old_offset..old_offset + len, write_offset);
            }
            self.spans[new_id] = PhraseSpan::new(write_offset, len);
            write_offset += len;
        }
        self.bytes.truncate(write_offset);
        self.spans.truncate(sorted_indices.len());
    }

    fn populate_single(&self, single: &mut [u16; 256]) {
        single.fill(u16::MAX);
        for (id, span) in self.spans.iter().enumerate() {
            if span.len() == 1 {
                single[usize::from(self.bytes[span.offset()])] = narrow(id);
            }
        }
    }

    pub(super) fn seed_singles(&mut self, present: [u64; 4]) {
        self.clear();
        for byte in 0u8..=u8::MAX {
            if ((present[usize::from(byte >> 6)] >> (byte & 63)) & 1) != 0 {
                let offset = self.bytes.len();
                self.bytes.push(byte);
                self.spans.push(PhraseSpan::new(offset, 1));
            }
        }
    }
}

type PhraseKey = ([u8; PHRASE_LEN_MAX as usize], u8);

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
    touched: Vec<u32>,
    dense: bool,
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
            self.slots[..self.mask as usize + 1].fill(PairSlot::EMPTY);
            self.dense = false;
        } else {
            for &slot in &self.touched {
                self.slots[slot as usize] = PairSlot::EMPTY;
            }
        }
        self.touched.clear();
    }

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

    /// Gate adjacent pairs by `count >= 2` and continuous Good-Turing wire cost, rank by frequency,
    /// and keep up to `2 * add_budget` candidates.
    pub(super) fn collect_candidates(
        &mut self,
        active_lens: &[u8],
        add_budget: usize,
        code_bytes: f64,
        train_scale: f64,
    ) -> usize {
        let scale_extra = (train_scale - 1.0).max(0.0);
        let mut min_cnt = [u32::MAX; PHRASE_LEN_MAX as usize + 1];
        let mut cur_min: u32 = 2;
        for (len, slot_min) in min_cnt.iter_mut().enumerate().skip(2) {
            let wire_cost = (1 + len) as f64;
            while cur_min < 18 {
                let c = f64::from(cur_min);
                if (c + (c - TRAIN_HIT_DISCOUNT) * scale_extra) * code_bytes <= wire_cost {
                    cur_min += 1;
                } else {
                    break;
                }
            }
            *slot_min = cur_min;
        }
        self.cands.clear();
        let cands = &mut self.cands;
        let mut consider = |slot: PairSlot| {
            if slot.count < min_cnt[2] {
                return;
            }
            let merged_len = usize::from(active_lens[(slot.key >> 16) as usize])
                + usize::from(active_lens[(slot.key & 0xFFFF) as usize]);
            if slot.count >= min_cnt[merged_len] {
                cands.push((slot.count, slot.key));
            }
        };
        if self.dense {
            for &slot in &self.slots[..self.mask as usize + 1] {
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
        let cmp = |a: &(u32, u32), b: &(u32, u32)| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1));
        let select_cap = add_budget.saturating_mul(2);
        if self.cands.len() > select_cap {
            self.cands.select_nth_unstable_by(select_cap, cmp);
            self.cands.truncate(select_cap);
        }
        self.cands.sort_unstable_by(cmp);
        self.cands.len()
    }
}

/// Reusable `Geo-LPM-BPE` training workspace owned by [`super::EncodeScratch`].
#[derive(Debug)]
pub(super) struct BpeWorkspace {
    pub(super) index: PhraseIndex,
    index_build: IndexBuildScratch,
    pub(super) loaded_single: [u16; 256],
    pub(super) pairs: PairTable,
    dedup: HashMap<PhraseKey, u16, FastBytesBuildHasher>,
    pub(super) active: CandidateTable,
    pub(super) active_lens: Vec<u8>,
    pub(super) u8_stash: CandidateTable,
    pub(super) symbol_counts: Vec<u32>,
}

impl BpeWorkspace {
    #[must_use]
    pub(super) fn new() -> Self {
        Self {
            index: PhraseIndex::with_buckets(256),
            index_build: IndexBuildScratch::new(),
            loaded_single: [u16::MAX; 256],
            pairs: PairTable::new_u8(),
            dedup: HashMap::with_capacity_and_hasher(512, FastBytesBuildHasher),
            active: CandidateTable::with_capacity(2048, 512),
            active_lens: Vec::with_capacity(512),
            u8_stash: CandidateTable::with_capacity(2048, 256),
            symbol_counts: Vec::with_capacity(512),
        }
    }

    #[inline]
    pub(super) fn table(&self, use_u8_stash: bool) -> &CandidateTable {
        if use_u8_stash {
            &self.u8_stash
        } else {
            &self.active
        }
    }

    #[inline]
    pub(super) fn table_mut(&mut self, use_u8_stash: bool) -> &mut CandidateTable {
        if use_u8_stash {
            &mut self.u8_stash
        } else {
            &mut self.active
        }
    }

    pub(super) fn clear_index(&mut self) {
        self.index.clear(&mut self.index_build);
    }

    pub(super) fn rebuild_index_for_table(&mut self, symbol_table: &super::super::SymbolTable) {
        let body_count_u16 = symbol_table.body_count();
        self.index.rebuild_from_phrases(
            &mut self.index_build,
            None,
            (0..body_count_u16).map(|code| (code, 0u32, symbol_table.phrase(usize::from(code)))),
            symbol_table,
        );
    }

    /// Rebuild `self.index`, `self.loaded_single`, and `short2` from `self.table(use_u8_stash)`.
    pub(super) fn load_table(&mut self, use_u8_stash: bool, short2: &mut Short2Scratch) {
        let table = if use_u8_stash {
            &self.u8_stash
        } else {
            &self.active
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
    }

    /// Count greedy longest-match body tokens using the currently loaded `self.index`/`short2`.
    #[inline(always)]
    pub(super) fn count_body_tokens(
        &self,
        use_u8_stash: bool,
        short2: Short2Lut<'_>,
        source: &[u8],
    ) -> usize {
        let mut tokens = 0usize;
        self.index.for_each_match(
            source,
            self.table(use_u8_stash).bytes.as_slice(),
            &self.loaded_single,
            short2,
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

    /// Load `self.table(use_u8_stash)` and count greedy tokens across `(samples, is_head)`.
    pub(super) fn count_samples(
        &mut self,
        use_u8_stash: bool,
        short2: &mut Short2Scratch,
        samples: &[&[u8]],
        is_head: &[bool],
    ) -> usize {
        if samples.is_empty() {
            return 0;
        }
        self.load_table(use_u8_stash, short2);
        let table = self.table(use_u8_stash);
        let lp = PrefixHashMatcher::from_table(&table.lp_offsets, &table.lp_bytes);
        let lut = short2.lut();
        samples
            .iter()
            .zip(is_head)
            .map(|(&row, &head)| {
                let (lp_tok, body) = if head
                    && !lp.is_empty()
                    && let Some((plen, _)) = lp.match_table(row, &table.lp_offsets, &table.lp_bytes)
                {
                    (1usize, &row[plen..])
                } else {
                    (0usize, row)
                };
                lp_tok + self.count_body_tokens(use_u8_stash, lut, body)
            })
            .sum()
    }

    /// Reset `active`, `active_lens`, `dedup`, and `loaded_single` with one single-byte phrase per
    /// set bit in `present`.
    pub(super) fn seed_active_singles(&mut self, present: [u64; 4], distinct_bytes: usize) {
        self.active.seed_singles(present);
        self.active_lens.clear();
        self.active_lens.resize(self.active.spans.len(), 1);
        self.dedup.clear();
        self.loaded_single.fill(TOKEN_SENTINEL);
        for (id, &byte) in self.active.bytes.iter().enumerate() {
            let id_u16: u16 = narrow(id);
            let mut key = [0u8; PHRASE_LEN_MAX as usize];
            key[0] = byte;
            self.dedup.insert((key, 1), id_u16);
            self.loaded_single[usize::from(byte)] = id_u16;
        }
        assert_eq!(
            self.active.spans.len(),
            distinct_bytes,
            "one single-byte phrase per present byte"
        );
    }

    pub(super) fn rebuild_live_index(&mut self, short2: &mut Short2Scratch, live_ids: &[u16]) {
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

    #[inline]
    pub(super) fn materialize_pair(&mut self, pair_key: u32) -> (u16, usize, bool) {
        let first = self.active.spans[(pair_key >> 16) as usize];
        let second = self.active.spans[(pair_key & 0xFFFF) as usize];
        let first_len = first.len();
        let merged_len = first_len + second.len();
        let mut tmp = [0u8; PHRASE_LEN_MAX as usize];
        tmp[..first_len].copy_from_slice(first.bytes(&self.active.bytes));
        tmp[first_len..merged_len].copy_from_slice(second.bytes(&self.active.bytes));
        match self.dedup.entry((tmp, narrow(merged_len))) {
            Entry::Occupied(slot) => (*slot.get(), merged_len, false),
            Entry::Vacant(slot) => {
                let new_id: u16 = narrow(self.active.spans.len());
                let offset = self.active.bytes.len();
                self.active.bytes.extend_from_slice(&tmp[..merged_len]);
                self.active.spans.push(PhraseSpan::new(offset, merged_len));
                self.active_lens.push(narrow(merged_len));
                slot.insert(new_id);
                (new_id, merged_len, true)
            }
        }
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
/// `phrase_len` that occurred `hits` times in the training token stream.
#[inline]
pub(super) fn multi_byte_net_gain(
    hits: u64,
    phrase_len: usize,
    train_scale: f64,
    width: SymbolWidth,
) -> Option<f64> {
    if hits < if train_scale <= 1.0 { 2 } else { 1 } {
        return None;
    }
    let scale_extra = (train_scale - 1.0).max(0.0);
    let expected = (hits as f64) + ((hits as f64) - TRAIN_HIT_DISCOUNT).max(0.0) * scale_extra;
    let net_gain = expected * ((phrase_len as f64) - width.code_bytes()) - (1 + phrase_len) as f64;
    (net_gain > 0.0).then_some(net_gain)
}

/// Select all single-byte fallbacks plus the top profitable multi-byte symbols fitting within
/// `final_cap`. Returns `(selected, pruned_hits)`.
pub(super) fn prune_selected_symbols(
    active: &CandidateTable,
    counts: &[u32],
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
        let hits = u64::from(counts[id]);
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
        pruned_hits = true;
    }
    singles.extend(multis.iter().map(|&(_, id)| id));
    assert!(
        singles.len() <= final_cap,
        "pruned selection fits within final_cap"
    );
    (singles, pruned_hits)
}
