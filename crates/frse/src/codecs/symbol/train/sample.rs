//! Single-pass byte scanning and unbiased strided/tiled sampling for symbol dictionary training.

use super::super::{LONG_PREFIX_LEN_MAX, SYMBOLS_MAX};
use crate::config::TRAINING_SAMPLE_CHUNK_BYTES_MAX;
use crate::util::bytes::coprime_stride;
use crate::util::input::{RowSource, for_each_row_batch};
use crate::util::sample::{
    LongRowTiler, MIN_LONG_ROWS_PER_BUDGET, RowTilePlan, for_each_coprime_phase,
    golden_coprime_step, visit_strided_rows,
};
use crate::util::{narrow, u64_to_usize};

/// Maximum true row heads retained per split (`train.heads` / `val.heads`) for `O(M log M)`
/// `LongPrefix` mining and validation pruning.
pub(super) const LONG_PREFIX_HEADS_MAX: usize = 4_096;
/// Minimum non-empty rows required for strictly row-disjoint train/validation splitting.
pub(super) const ROW_DISJOINT_MIN_ROWS: usize = MIN_LONG_ROWS_PER_BUDGET;
/// Maximum byte budget allocated to the disjoint out-of-sample validation holdout.
pub(super) const VALIDATION_BUDGET_MAX: usize = 16 * 1024;

/// What one pass over the training input (`rows`) found.
#[derive(Clone, Copy)]
pub(super) struct ByteScan {
    pub(super) rows_raw: u64,
    pub(super) rows_valid_nonempty: u64,
    pub(super) rows_valid_nonempty_heads: u64,
    pub(super) present: [u64; 4],
}

#[inline(always)]
fn accumulate_present(row: &[u8], present: &mut [u64; 4]) {
    let mut p = *present;
    let (chunks, remainder) = row.as_chunks::<4>();
    for &[b0, b1, b2, b3] in chunks {
        p[usize::from(b0 >> 6)] |= 1u64 << (b0 & 63);
        p[usize::from(b1 >> 6)] |= 1u64 << (b1 & 63);
        p[usize::from(b2 >> 6)] |= 1u64 << (b2 & 63);
        p[usize::from(b3 >> 6)] |= 1u64 << (b3 & 63);
    }
    for &byte in remainder {
        p[usize::from(byte >> 6)] |= 1u64 << (byte & 63);
    }
    *present = p;
}

/// Single fused pass computing total raw bytes, non-empty valid row count, and a 256-bit
/// byte-presence bitmap (guaranteeing zero escapes for every byte occurring in the block).
pub(super) fn scan_present_bytes<'a>(rows: &dyn RowSource<'a>) -> ByteScan {
    let (mut rows_raw, mut rows_valid_nonempty, mut rows_valid_nonempty_heads) = (0usize, 0, 0);
    let mut present = [0u64; 4];
    let all_heads = rows.all_rows_are_heads();
    for_each_row_batch(rows, |start, batch| {
        for (i, &row_opt) in batch.iter().enumerate() {
            if let Some(row) = row_opt
                && !row.is_empty()
            {
                rows_valid_nonempty += 1;
                if !all_heads && rows.row_is_head(start + i) {
                    rows_valid_nonempty_heads += 1;
                }
                rows_raw += row.len();
                accumulate_present(row, &mut present);
            }
        }
    });
    if all_heads {
        rows_valid_nonempty_heads = rows_valid_nonempty;
    }
    assert!(
        rows_valid_nonempty <= rows_raw && rows_valid_nonempty_heads <= rows_valid_nonempty,
        "non-empty heads <= non-empty rows <= raw bytes"
    );
    assert_eq!(
        rows_raw == 0,
        present == [0u64; 4],
        "a byte is marked present exactly when it is scanned"
    );
    ByteScan {
        rows_raw: narrow(rows_raw),
        rows_valid_nonempty: narrow(rows_valid_nonempty),
        rows_valid_nonempty_heads: narrow(rows_valid_nonempty_heads),
        present,
    }
}

/// One half (training or validation) of a [`TrainingSplit`].
pub(super) struct SamplePart<'a> {
    pub(super) slices: Vec<&'a [u8]>,
    pub(super) is_head: Vec<bool>,
    pub(super) bytes: u32,
    pub(super) heads: Vec<(&'a [u8], u32)>,
}

impl<'a> SamplePart<'a> {
    fn with_capacity(cap: usize) -> Self {
        Self {
            slices: Vec::with_capacity(cap),
            is_head: Vec::with_capacity(cap),
            bytes: 0,
            heads: Vec::new(),
        }
    }

    #[inline]
    fn push_slice(&mut self, slice: &'a [u8], is_head: bool) {
        self.slices.push(slice);
        self.is_head.push(is_head);
        self.bytes += narrow::<u32, _>(slice.len());
    }

    #[inline]
    fn push_head(&mut self, row: &'a [u8], row_idx: u32) {
        if self.heads.len() < LONG_PREFIX_HEADS_MAX {
            self.heads
                .push((&row[..row.len().min(LONG_PREFIX_LEN_MAX)], row_idx));
        }
    }
}

/// Disjoint training and out-of-sample validation slices collected for symbol dictionary training.
pub(super) struct TrainingSplit<'a> {
    pub(super) train: SamplePart<'a>,
    pub(super) val: SamplePart<'a>,
    pub(super) source_row_count: u32,
}

impl<'a> TrainingSplit<'a> {
    /// The samples that judge candidate tables, their row-head flags, their raw-byte scale up to
    /// `total_raw`, and whether they are a disjoint holdout.
    pub(super) fn eval_samples(&self, total_raw: usize) -> (&[&'a [u8]], &[bool], f64, bool) {
        let is_holdout = self.val.bytes > 0;
        let part = if is_holdout { &self.val } else { &self.train };
        assert!(
            part.bytes > 0,
            "sampling always takes training bytes, so the scale is finite"
        );
        (
            &part.slices,
            &part.is_head,
            (total_raw as f64) / f64::from(part.bytes),
            is_holdout,
        )
    }

    pub(super) fn total_bytes(&self) -> usize {
        self.train.bytes as usize + self.val.bytes as usize
    }

    #[inline]
    fn part_mut(&mut self, to_val: bool) -> &mut SamplePart<'a> {
        if to_val {
            &mut self.val
        } else {
            &mut self.train
        }
    }

    /// Build a sub-budget training slice by sub-striding `self.train` (never `self.val`)
    /// with zero spatial bias, preserving `is_head` per slice.
    pub(super) fn sub_stride_train(&self, budget: usize) -> (Vec<&'a [u8]>, Vec<bool>, u32) {
        if (self.train.bytes as usize) <= budget {
            return (
                self.train.slices.clone(),
                self.train.is_head.clone(),
                self.train.bytes,
            );
        }
        let src = &self.train.slices;
        let cap = src.len().min(budget / 8 + 16);
        let (mut out, mut out_heads) = (Vec::with_capacity(cap), Vec::with_capacity(cap));
        let avg_len = ((self.train.bytes as usize) / src.len()).max(1);
        let target_items = budget.div_ceil(avg_len).max(1);
        let mut taken = 0usize;
        for_each_coprime_phase(src.len(), target_items, |_, idx| {
            let slice = src[idx];
            out.push(slice);
            out_heads.push(self.train.is_head[idx]);
            taken += slice.len();
            taken >= budget
        });
        assert!(
            taken > 0,
            "sub-striding a non-empty training split always yields at least one byte"
        );
        (out, out_heads, narrow(taken))
    }
}

/// Visit a spatially-unbiased subset of `src` (whose byte total is `total_bytes`) totaling at
/// least `budget` bytes (or all of `src` if `budget >= total_bytes`), striding with a
/// golden-ratio coprime step and zero heap allocations.
#[inline]
pub(super) fn for_each_strided_budget(
    src: &[&[u8]],
    total_bytes: usize,
    budget: usize,
    mut visit: impl FnMut(&[u8]),
) -> (usize, bool) {
    if budget >= total_bytes {
        for &row in src {
            visit(row);
        }
        return (total_bytes, true);
    }
    if src.is_empty() || budget == 0 {
        return (0, total_bytes == 0);
    }
    let n = src.len();
    let step = golden_coprime_step(n);
    let (mut idx, mut visited) = (0usize, 0usize);
    for _ in 0..n {
        let row = src[idx];
        visit(row);
        visited += row.len();
        if visited >= budget {
            break;
        }
        idx += step;
        if idx >= n {
            idx -= n;
        }
    }
    assert!(
        visited > 0,
        "a non-empty training slice with positive budget always visits at least one byte"
    );
    (visited, visited >= total_bytes)
}

#[inline]
fn is_validation_tile(val_stride: u32, tile_index: usize) -> bool {
    let stride = val_stride as usize;
    stride > 0 && (tile_index % stride == stride - 1)
}

/// Accumulator building the disjoint train/validation split while tracking long rows for
/// byte-proportional initial tiling and duplicate-free round-robin top-up.
struct SampleCollector<'a> {
    split: TrainingSplit<'a>,
    tiler: LongRowTiler<'a, (bool, bool)>,
    taken: u32,
    val_stride: u32,
    train_budget: u32,
    validation_budget: u32,
    row_disjoint: bool,
}

impl<'a> SampleCollector<'a> {
    #[inline]
    fn take_initial_row_tile(
        &mut self,
        row: &'a [u8],
        row_idx: u32,
        source_is_head: bool,
        plan: RowTilePlan,
    ) {
        let (val_stride, row_disjoint) = (self.val_stride, self.row_disjoint);
        let seed = self.taken as usize;
        let row_to_val = if row_disjoint {
            self.taken += 1;
            is_validation_tile(val_stride, seed)
        } else {
            false
        };
        if source_is_head {
            self.split.part_mut(row_to_val).push_head(row, row_idx);
        }
        // Split a single giant outlier row emitting `>= val_stride` initial tiles across both
        // splits so neither `train` nor `val` is starved before `top_up_long_row_tiles`.
        let split_outlier = row_disjoint
            && val_stride > 0
            && plan.initial_tiles_for(row.len()) >= (val_stride as usize);
        let mut tile_seq = 0usize;
        let (split, taken) = (&mut self.split, &mut self.taken);
        self.tiler.push_row(
            row,
            seed,
            plan,
            (row_to_val, source_is_head),
            |tile, (to_val, src_head), tile_is_head| {
                let slice_to_val = if !row_disjoint {
                    let v = is_validation_tile(val_stride, *taken as usize);
                    *taken += 1;
                    v
                } else if split_outlier {
                    let v = is_validation_tile(val_stride, tile_seq);
                    tile_seq += 1;
                    v
                } else {
                    to_val
                };
                split
                    .part_mut(slice_to_val)
                    .push_slice(tile, src_head && tile_is_head);
            },
        );
    }

    fn top_up_long_row_tiles(&mut self, target_budget: usize) {
        let bytes_needed = target_budget.saturating_sub(self.split.total_bytes());
        if bytes_needed == 0 || self.tiler.is_empty() {
            return;
        }
        let (val_stride, row_disjoint) = (self.val_stride, self.row_disjoint);
        let keep_row_disjoint = if !row_disjoint || val_stride == 0 {
            row_disjoint
        } else {
            let val_entries = self.tiler.count_tags(|(to_val, _)| to_val);
            self.tiler.len() >= ROW_DISJOINT_MIN_ROWS
                && val_entries > 0
                && val_entries < self.tiler.len()
        };
        let (train_b, val_b) = (
            u64::from(self.train_budget),
            u64::from(self.validation_budget),
        );
        let (split, taken) = (&mut self.split, &mut self.taken);
        self.tiler.top_up(
            bytes_needed,
            |tile, (row_to_val, src_head), tile_is_head| {
                let to_val = if keep_row_disjoint {
                    row_to_val
                } else if row_disjoint {
                    u64::from(split.val.bytes) * train_b < u64::from(split.train.bytes) * val_b
                } else {
                    let v = is_validation_tile(val_stride, *taken as usize);
                    *taken += 1;
                    v
                };
                split
                    .part_mut(to_val)
                    .push_slice(tile, src_head && tile_is_head);
            },
        );
    }
}

/// Compute `(validation_budget, val_stride, row_disjoint)` for a training/validation split.
fn validation_split_plan(
    scanned_raw: usize,
    valid_nonempty: usize,
    projected_raw: usize,
    train_budget: usize,
    allow_validation: bool,
) -> (usize, usize, bool) {
    let row_disjoint = valid_nonempty >= ROW_DISJOINT_MIN_ROWS;
    let needs_gen = projected_raw > scanned_raw || scanned_raw > train_budget;
    if !allow_validation || !needs_gen || (valid_nonempty < 6 && scanned_raw < 4 * 1024) {
        return (0, 0, row_disjoint);
    }
    let val_budget = if scanned_raw <= train_budget {
        (scanned_raw / 12).clamp(2 * 1024, VALIDATION_BUDGET_MAX)
    } else {
        (train_budget / 4).clamp(4 * 1024, VALIDATION_BUDGET_MAX)
    };
    let stride = coprime_stride(((train_budget + val_budget) / val_budget).max(4));
    let val_stride = if row_disjoint {
        stride.min(valid_nonempty)
    } else {
        stride
    };
    (val_budget, val_stride, row_disjoint)
}

/// Collect a chunk-aware coprime-strided training sample of `train_budget` bytes, plus a strictly
/// disjoint out-of-sample validation split whenever `allow_validation` is true and training
/// subsamples the target block.
pub(super) fn collect_training_and_validation_samples<'a>(
    rows: &dyn RowSource<'a>,
    scan: &ByteScan,
    projected_raw: usize,
    train_budget: usize,
    allow_validation: bool,
) -> TrainingSplit<'a> {
    let scanned_raw = u64_to_usize(scan.rows_raw);
    let valid_nonempty = u64_to_usize(scan.rows_valid_nonempty);
    assert!(
        valid_nonempty > 0,
        "train_impl returns early when no row has bytes"
    );
    let (val_budget, val_stride, row_disjoint) = validation_split_plan(
        scanned_raw,
        valid_nonempty,
        projected_raw,
        train_budget,
        allow_validation,
    );
    let combined_budget = train_budget + val_budget;
    let mean_len = scanned_raw / valid_nonempty;
    let target_items = combined_budget
        .div_ceil(mean_len.clamp(1, TRAINING_SAMPLE_CHUNK_BYTES_MAX))
        .max(1);
    let hard_cap = combined_budget + 4096;
    let train_cap = target_items.min(SYMBOLS_MAX) + 16;
    let val_cap = target_items
        .checked_div(val_stride)
        .map_or(0, |n| n.min(SYMBOLS_MAX) + 16);
    let mut collector = SampleCollector {
        split: TrainingSplit {
            train: SamplePart::with_capacity(train_cap),
            val: SamplePart::with_capacity(val_cap),
            source_row_count: narrow(rows.len()),
        },
        tiler: LongRowTiler::default(),
        taken: 0,
        val_stride: narrow(val_stride),
        train_budget: narrow(train_budget),
        validation_budget: narrow(val_budget),
        row_disjoint,
    };
    let base_plan = RowTilePlan::for_budget(mean_len, combined_budget);
    visit_strided_rows(
        rows,
        valid_nonempty,
        target_items,
        true,
        |pass, idx, row| {
            let pass_cap = if pass == 0 { hard_cap } else { combined_budget };
            if pass > 0 && collector.split.total_bytes() >= combined_budget {
                return true;
            }
            let rem = pass_cap.saturating_sub(collector.split.total_bytes());
            collector.take_initial_row_tile(
                row,
                narrow(idx),
                rows.row_is_head(idx),
                base_plan.capped_to_remaining(rem),
            );
            collector.split.total_bytes() >= pass_cap
        },
    );
    collector.top_up_long_row_tiles(combined_budget);
    let mut split = collector.split;
    if split.train.slices.is_empty() && !split.val.slices.is_empty() {
        std::mem::swap(&mut split.train, &mut split.val);
    }
    assert!(
        split.train.bytes > 0,
        "some row has bytes (valid_nonempty > 0), and sampling takes rows until its budget is met"
    );
    split
}
