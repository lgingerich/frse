//! Reusable per-encoder heap workspaces shared across Stage 1 (`WholeDictionary` deduplication),
//! Stage 2 (`Symbol` / `RowLz` residual encoding), and size estimation.

use crate::codecs::row_lz::RowLzScratch;
use crate::codecs::symbol::EncodeScratch;
use crate::util::{narrow, u64_to_usize};

/// Maximum retained element capacity for `PageEncodeScratch::{token_offsets, comp_offsets}`
/// (`128K * 4 B = 512 KiB`, matching [`WHOLE_DICT_SCRATCH_RETAIN_SLOTS_MAX`] while covering
/// 122K-row DuckDB row groups without per-page reallocation).
pub(super) const SCRATCH_OFFSETS_RETAIN_MAX: usize = 128 * 1024;
/// Maximum retained byte capacity for `PageEncodeScratch::row_lz_payload` (`1 MiB`, covering
/// standard 1 MiB pages while releasing multi-hundred-MiB transient spikes on exit).
pub(super) const SCRATCH_ROW_LZ_PAYLOAD_RETAIN_MAX: usize = 1024 * 1024;

/// Empty-slot sentinel for [`WholeDictDedupSlot::id_plus_one`].
const DEDUP_SLOT_EMPTY: u32 = 0;

/// Maximum retained open-addressing slots in [`WholeDictScratch`] between pages (`64K * 8 B =
/// 512 KiB`) so one high-cardinality page does not permanently pin multi-MiB scratch memory.
const WHOLE_DICT_SCRATCH_RETAIN_SLOTS_MAX: usize = 64 * 1024;

#[derive(Debug, Clone, Copy, Default)]
struct WholeDictDedupSlot {
    /// Upper 32 bits of the 64-bit row hash; filters bucket collisions without touching row data.
    fp: u32,
    /// `0` when empty; otherwise `unique_id + 1`.
    id_plus_one: u32,
}

/// Reusable flat open-addressing hash table for `WholeDictionary` deduplication (8 B per slot,
/// zero per-page table allocation in steady state, L1d-resident for `<= 512` distinct rows).
#[derive(Debug, Default)]
pub(super) struct WholeDictScratch {
    slots: Vec<WholeDictDedupSlot>,
    hashes: Vec<u64>,
}

impl WholeDictScratch {
    pub(super) fn reset(&mut self, row_count: usize) {
        let initial = row_count.next_power_of_two().clamp(64, 1024);
        self.slots.clear();
        self.slots.resize(initial, WholeDictDedupSlot::default());
        self.hashes.clear();
    }

    #[inline(always)]
    pub(super) fn find(&self, row: &[u8], hash: u64, unique_rows: &[&[u8]]) -> Result<u32, usize> {
        // Hot open-addressing probe: debug-only guard against infinite loop on full/non-pow2 table.
        debug_assert!(
            self.slots.len().is_power_of_two() && self.hashes.len() < self.slots.len(),
            "WholeDictScratch table must be power-of-two with at least one empty slot"
        );
        let fp = (hash >> 32) as u32;
        let mask = self.slots.len() - 1;
        let mut idx = u64_to_usize(hash) & mask;
        loop {
            let slot = self.slots[idx];
            if slot.id_plus_one == DEDUP_SLOT_EMPTY {
                return Err(idx);
            }
            let id = slot.id_plus_one - 1;
            if slot.fp == fp && unique_rows[id as usize] == row {
                return Ok(id);
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline(always)]
    pub(super) fn insert_at(&mut self, slot_idx: usize, hash: u64, new_id: u32) {
        // Hot open-addressing insert: debug-only check that slot is empty and IDs stay dense
        // (required by `grow()` re-indexing `self.hashes` via `enumerate()`).
        debug_assert!(
            self.slots[slot_idx].id_plus_one == DEDUP_SLOT_EMPTY
                && new_id as usize == self.hashes.len(),
            "insert_at requires empty slot and dense sequential new_id"
        );
        self.slots[slot_idx] = WholeDictDedupSlot {
            fp: (hash >> 32) as u32,
            id_plus_one: new_id + 1,
        };
        self.hashes.push(hash);
        if self.hashes.len() * 2 >= self.slots.len() {
            self.grow();
        }
    }

    pub(super) fn insert_absent(&mut self, hash: u64, new_id: u32) {
        // Hot open-addressing insert: debug-only guard against infinite loop on full/non-pow2 table.
        debug_assert!(
            self.slots.len().is_power_of_two() && self.hashes.len() < self.slots.len(),
            "WholeDictScratch table must be power-of-two with at least one empty slot"
        );
        let mask = self.slots.len() - 1;
        let mut idx = u64_to_usize(hash) & mask;
        while self.slots[idx].id_plus_one != DEDUP_SLOT_EMPTY {
            idx = (idx + 1) & mask;
        }
        self.insert_at(idx, hash, new_id);
    }

    #[cold]
    fn grow(&mut self) {
        let new_len = self.slots.len() * 2;
        assert!(
            self.slots.len().is_power_of_two() && self.hashes.len() < new_len,
            "WholeDictScratch grow requires power-of-two capacity larger than entry count"
        );
        self.slots.clear();
        self.slots.resize(new_len, WholeDictDedupSlot::default());
        let mask = new_len - 1;
        for (id, &hash) in self.hashes.iter().enumerate() {
            let mut idx = u64_to_usize(hash) & mask;
            while self.slots[idx].id_plus_one != DEDUP_SLOT_EMPTY {
                idx = (idx + 1) & mask;
            }
            self.slots[idx] = WholeDictDedupSlot {
                fp: (hash >> 32) as u32,
                id_plus_one: narrow::<u32, _>(id + 1),
            };
        }
    }

    pub(super) fn trim_excess(&mut self) {
        if self.slots.capacity() > WHOLE_DICT_SCRATCH_RETAIN_SLOTS_MAX {
            self.slots.clear();
            self.slots.shrink_to(WHOLE_DICT_SCRATCH_RETAIN_SLOTS_MAX);
        }
        if self.hashes.capacity() > WHOLE_DICT_SCRATCH_RETAIN_SLOTS_MAX / 2 {
            self.hashes.clear();
            self.hashes
                .shrink_to(WHOLE_DICT_SCRATCH_RETAIN_SLOTS_MAX / 2);
        }
    }
}

/// Reusable per-encoder heap workspaces across Stage 1 (`WholeDictionary` deduplication) and
/// Stage 2 (`Symbol` training/encoding, transient offset/payload buffers, and `RowLz`
/// preset-dictionary/hash tables).
///
/// Sub-workspaces allocate lazily on first use so stateless `FrseCodec::encode` calls on `Radix` /
/// `Empty` / `Raw` blocks pay zero scratch allocation.
#[derive(Debug, Default)]
pub(super) struct PageEncodeScratch {
    pub(super) symbol: EncodeScratch,
    pub(super) token_offsets: Vec<u32>,
    pub(super) comp_offsets: Vec<u32>,
    pub(super) row_lz_payload: Vec<u8>,
    row_lz: Option<Box<RowLzScratch>>,
    whole_dict: Option<Box<WholeDictScratch>>,
}

impl PageEncodeScratch {
    #[inline]
    pub(super) fn row_lz_mut(&mut self) -> &mut RowLzScratch {
        self.row_lz
            .get_or_insert_with(|| Box::new(RowLzScratch::new()))
    }

    #[inline]
    pub(super) fn row_lz_parts_mut(&mut self) -> (&mut RowLzScratch, &mut Vec<u32>, &mut Vec<u8>) {
        let row_lz = self
            .row_lz
            .get_or_insert_with(|| Box::new(RowLzScratch::new()));
        (row_lz, &mut self.comp_offsets, &mut self.row_lz_payload)
    }

    #[inline]
    pub(super) fn whole_dict_mut(&mut self) -> &mut WholeDictScratch {
        self.whole_dict
            .get_or_insert_with(|| Box::new(WholeDictScratch::default()))
    }

    #[inline]
    pub(super) fn trim_offsets(buf: &mut Vec<u32>) {
        buf.clear();
        if buf.capacity() > SCRATCH_OFFSETS_RETAIN_MAX {
            buf.shrink_to(SCRATCH_OFFSETS_RETAIN_MAX);
        }
    }

    #[inline]
    pub(super) fn trim_row_lz_payload(buf: &mut Vec<u8>) {
        buf.clear();
        if buf.capacity() > SCRATCH_ROW_LZ_PAYLOAD_RETAIN_MAX {
            buf.shrink_to(SCRATCH_ROW_LZ_PAYLOAD_RETAIN_MAX);
        }
    }
}
