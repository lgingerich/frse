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

/// Maximum true row heads retained per split (`train_heads` / `val_heads`) for `O(M log M)`
/// `LongPrefix` mining and validation pruning.
pub(super) const LONG_PREFIX_HEADS_MAX: usize = 4_096;

/// Minimum non-empty rows required for strictly row-disjoint train/validation splitting.
/// Below this count (e.g. a few multi-kilobyte blobs), we fall back to tile-disjoint splitting so
/// validation still receives slices.
pub(super) const ROW_DISJOINT_MIN_ROWS: usize = MIN_LONG_ROWS_PER_BUDGET;
/// Maximum byte budget allocated to the disjoint out-of-sample validation holdout.
pub(super) const VALIDATION_BUDGET_MAX: usize = 16 * 1024;

/// What one pass over the training input (`rows`) found.
#[derive(Clone, Copy)]
pub(super) struct ByteScan {
    /// Raw bytes in valid `rows`.
    pub(super) rows_raw: u64,
    /// Valid non-empty `rows` (including mid-row tiles from tiled probe sources).
    pub(super) rows_valid_nonempty: u64,
    /// Valid non-empty true row heads (`rows.row_is_head(idx) == true`).
    pub(super) rows_valid_nonempty_heads: u64,
    /// 256-bit byte-presence bitmap across `rows`.
    pub(super) present: [u64; 4],
}

impl ByteScan {
    #[inline]
    pub(super) const fn scanned_raw(&self) -> u64 {
        self.rows_raw
    }

    #[inline]
    pub(super) const fn valid_nonempty(&self) -> u64 {
        self.rows_valid_nonempty
    }

    #[inline]
    pub(super) const fn valid_nonempty_heads(&self) -> u64 {
        self.rows_valid_nonempty_heads
    }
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
    let mut rows_raw = 0usize;
    let mut rows_valid_nonempty = 0usize;
    let mut rows_valid_nonempty_heads = 0usize;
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
        rows_valid_nonempty <= rows_raw,
        "each counted row holds at least one byte"
    );
    assert!(
        rows_valid_nonempty_heads <= rows_valid_nonempty,
        "every non-empty row head is a non-empty row"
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

/// Disjoint training and out-of-sample validation slices collected for symbol dictionary training.
pub(super) struct TrainingSplit<'a> {
    pub(super) train: Vec<&'a [u8]>,
    /// True iff `train[i]` starts at byte offset `0` of an original input row (never a mid-row
    /// `LongRowTiler` tile).
    pub(super) train_is_head: Vec<bool>,
    pub(super) train_bytes: u32,
    pub(super) validation: Vec<&'a [u8]>,
    /// True iff `validation[i]` starts at byte offset `0` of an original input row.
    pub(super) validation_is_head: Vec<bool>,
    pub(super) validation_bytes: u32,
    /// Up to [`LONG_PREFIX_HEADS_MAX`] true row heads `(head_slice <= 272 B, source_row_idx)` from
    /// the training half for `LongPrefix` mining. Never contains mid-row tiles.
    pub(super) train_heads: Vec<(&'a [u8], u32)>,
    /// Up to [`LONG_PREFIX_HEADS_MAX`] true row heads from the disjoint validation holdout for
    /// `LongPrefix` validation pruning. Never contains mid-row tiles.
    pub(super) val_heads: Vec<(&'a [u8], u32)>,
    /// Total row count (`rows.len()`) of the source passed to sampling, used to compute true
    /// spatial row-index spans for `LongPrefix` chunk-extrapolation gating.
    pub(super) source_row_count: u32,
}

impl<'a> TrainingSplit<'a> {
    /// Strictly unseen validation slices drawn from `rows`, their row-head flags, and their raw
    /// byte total.
    #[inline]
    pub(super) fn validation_rows(&self) -> (&[&'a [u8]], &[bool], usize) {
        (
            self.validation.as_slice(),
            self.validation_is_head.as_slice(),
            self.validation_bytes as usize,
        )
    }

    /// The samples that judge candidate tables, their row-head flags, their raw-byte scale up to
    /// `total_raw`, and whether they are a disjoint holdout (else the training samples judge
    /// themselves).
    pub(super) fn eval_samples(&self, total_raw: usize) -> (&[&'a [u8]], &[bool], f64, bool) {
        if self.validation_bytes > 0 {
            (
                self.validation.as_slice(),
                self.validation_is_head.as_slice(),
                (total_raw as f64) / f64::from(self.validation_bytes),
                true,
            )
        } else {
            assert!(
                self.train_bytes > 0,
                "sampling always takes training bytes, so the scale is finite"
            );
            (
                self.train.as_slice(),
                self.train_is_head.as_slice(),
                (total_raw as f64) / f64::from(self.train_bytes),
                false,
            )
        }
    }

    pub(super) fn total_bytes(&self) -> usize {
        self.train_bytes as usize + self.validation_bytes as usize
    }

    #[inline]
    fn push_slice(&mut self, slice: &'a [u8], to_val: bool, is_head: bool) {
        let slice_bytes: u32 = narrow(slice.len());
        if to_val {
            self.validation.push(slice);
            self.validation_is_head.push(is_head);
            self.validation_bytes += slice_bytes;
        } else {
            self.train.push(slice);
            self.train_is_head.push(is_head);
            self.train_bytes += slice_bytes;
        }
    }

    #[inline]
    fn push_head(&mut self, row: &'a [u8], row_idx: u32, to_val: bool) {
        let head = &row[..row.len().min(LONG_PREFIX_LEN_MAX)];
        if to_val {
            if self.val_heads.len() < LONG_PREFIX_HEADS_MAX {
                self.val_heads.push((head, row_idx));
            }
        } else if self.train_heads.len() < LONG_PREFIX_HEADS_MAX {
            self.train_heads.push((head, row_idx));
        }
    }

    /// Build a sub-budget training slice by sub-striding `self.train` (never `self.validation`)
    /// with zero spatial bias, preserving `is_head` per slice.
    pub(super) fn sub_stride_train(&self, budget: usize) -> (Vec<&'a [u8]>, Vec<bool>, u32) {
        if (self.train_bytes as usize) <= budget {
            return (
                self.train.clone(),
                self.train_is_head.clone(),
                self.train_bytes,
            );
        }
        let cap = self.train.len().min(budget / 8 + 16);
        let mut out = Vec::with_capacity(cap);
        let mut out_heads = Vec::with_capacity(cap);
        let taken = sub_stride_slices(
            &self.train,
            &self.train_is_head,
            self.train_bytes as usize,
            budget,
            &mut out,
            &mut out_heads,
        );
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
///
/// Returns `(bytes_visited, visited_all)`.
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
    let visited = visit_strided_budget(src, budget, &mut visit);
    assert!(
        visited > 0,
        "a non-empty training slice with positive budget always visits at least one byte"
    );
    (visited, visited >= total_bytes)
}

/// Visit slices from `src` in golden-ratio coprime order until at least `budget` bytes are seen.
#[inline]
fn visit_strided_budget(src: &[&[u8]], budget: usize, visit: &mut impl FnMut(&[u8])) -> usize {
    if src.is_empty() || budget == 0 {
        return 0;
    }
    let n = src.len();
    let step = golden_coprime_step(n);
    let mut idx = 0usize;
    let mut taken = 0usize;
    for _ in 0..n {
        let row = src[idx];
        visit(row);
        taken += row.len();
        if taken >= budget {
            break;
        }
        idx += step;
        if idx >= n {
            idx -= n;
        }
    }
    taken
}

/// Uniformly sub-stride `src` (with known byte total `src_bytes`) into `out` up to `budget` bytes
/// using disjoint coprime phases so slices are drawn evenly across the entire range.
fn sub_stride_slices<'a>(
    src: &[&'a [u8]],
    src_is_head: &[bool],
    src_bytes: usize,
    budget: usize,
    out: &mut Vec<&'a [u8]>,
    out_is_head: &mut Vec<bool>,
) -> usize {
    if src.is_empty() || budget == 0 {
        return 0;
    }
    if src_bytes <= budget {
        out.extend_from_slice(src);
        out_is_head.extend_from_slice(src_is_head);
        return src_bytes;
    }
    let avg_len = (src_bytes / src.len()).max(1);
    let target_items = budget.div_ceil(avg_len).max(1);
    let mut taken = 0usize;
    for_each_coprime_phase(src.len(), target_items, |_, idx| {
        let slice = src[idx];
        out.push(slice);
        out_is_head.push(src_is_head[idx]);
        taken += slice.len();
        taken >= budget
    });
    taken
}

/// Accumulator building the disjoint train/validation split while tracking long rows for
/// byte-proportional initial tiling and duplicate-free round-robin top-up.
struct SampleCollector<'a> {
    split: TrainingSplit<'a>,
    /// Long rows (`> 512 B`) remembered with their `(row_to_val, row_is_head)` assignment.
    tiler: LongRowTiler<'a, (bool, bool)>,
    /// Rows (when `row_disjoint`) or tiles (when `!row_disjoint`) taken so far.
    taken: u32,
    /// Send every `val_stride`-th row/tile to `validation` (`0` disables validation splitting).
    val_stride: u32,
    /// Target byte budget for `train` (used to rebalance top-up tiles on bimodal outlier blocks).
    train_budget: u32,
    /// Target byte budget for `validation` (`0` when validation splitting is disabled).
    validation_budget: u32,
    /// When true, every row is assigned wholly to `train` or wholly to `validation` so
    /// row-internal repeated patterns never leak across the split.
    row_disjoint: bool,
}

impl<'a> SampleCollector<'a> {
    fn new(
        target_items: usize,
        train_budget: usize,
        validation_budget: usize,
        val_stride: usize,
        row_disjoint: bool,
        source_row_count: u32,
    ) -> Self {
        let train_cap = target_items.min(SYMBOLS_MAX) + 16;
        let val_cap = target_items
            .checked_div(val_stride)
            .map_or(0, |n| n.min(SYMBOLS_MAX) + 16);
        Self {
            split: TrainingSplit {
                train: Vec::with_capacity(train_cap),
                train_is_head: Vec::with_capacity(train_cap),
                train_bytes: 0,
                validation: Vec::with_capacity(val_cap),
                validation_is_head: Vec::with_capacity(val_cap),
                validation_bytes: 0,
                train_heads: Vec::new(),
                val_heads: Vec::new(),
                source_row_count,
            },
            tiler: LongRowTiler::default(),
            taken: 0,
            val_stride: narrow(val_stride),
            train_budget: narrow(train_budget),
            validation_budget: narrow(validation_budget),
            row_disjoint,
        }
    }

    #[inline]
    fn total_bytes(&self) -> usize {
        self.split.total_bytes()
    }

    #[inline]
    fn is_validation_tile(val_stride: u32, tile_index: usize) -> bool {
        let stride = val_stride as usize;
        stride > 0 && (tile_index % stride == stride - 1)
    }

    /// Record one row's initial byte-proportional tile(s) into `split`, remembering remaining
    /// tiles of long rows (and their train/validation assignment) for evenly-strided top-up.
    #[inline]
    fn take_initial_row_tile(
        &mut self,
        row: &'a [u8],
        row_idx: u32,
        source_is_head: bool,
        plan: RowTilePlan,
    ) {
        let val_stride = self.val_stride;
        let row_disjoint = self.row_disjoint;
        let split = &mut self.split;
        let taken = &mut self.taken;
        let seed = *taken as usize;
        if row_disjoint {
            *taken += 1;
            let row_to_val = Self::is_validation_tile(val_stride, seed);
            if source_is_head {
                split.push_head(row, row_idx, row_to_val);
            }
            // A single bimodal outlier row emitting `>= val_stride` initial tiles already spans at
            // least one full validation-stride period on its own (`row.len() >= val_stride * unit`).
            // Split its initial tiles tile-disjointly so neither `train` nor `validation` is
            // starved even if short rows fill the remaining budget before `top_up_long_row_tiles`.
            // Homogeneous long-row blocks emit `1` initial tile per row and stay strictly
            // row-disjoint.
            let split_outlier_tiles =
                val_stride > 0 && plan.initial_tiles_for(row.len()) >= (val_stride as usize);
            let mut tile_seq = 0usize;
            self.tiler.push_row(
                row,
                seed,
                plan,
                (row_to_val, source_is_head),
                |tile, (to_val, src_head), tile_is_head| {
                    let slice_to_val = if split_outlier_tiles {
                        let v = Self::is_validation_tile(val_stride, tile_seq);
                        tile_seq += 1;
                        v
                    } else {
                        to_val
                    };
                    split.push_slice(tile, slice_to_val, src_head && tile_is_head);
                },
            );
        } else {
            if source_is_head {
                split.push_head(row, row_idx, false);
            }
            self.tiler.push_row(
                row,
                seed,
                plan,
                (false, source_is_head),
                |tile, (_, src_head), tile_is_head| {
                    let to_val = Self::is_validation_tile(val_stride, *taken as usize);
                    *taken += 1;
                    split.push_slice(tile, to_val, src_head && tile_is_head);
                },
            );
        }
    }

    /// Top up long rows up to `target_budget` by stepping each long row with a stride coprime to
    /// `tile_count` (including its trailing partial tail tile) so 1-row multi-MiB blobs are
    /// sampled end-to-end with zero tile repeats.
    fn top_up_long_row_tiles(&mut self, target_budget: usize) {
        let bytes_needed = target_budget.saturating_sub(self.split.total_bytes());
        if bytes_needed == 0 || self.tiler.is_empty() {
            return;
        }
        let val_stride = self.val_stride;
        let row_disjoint = self.row_disjoint;
        // Preserve strict row-disjointness during top-up only when at least `ROW_DISJOINT_MIN_ROWS`
        // tiled rows exist and both `train` and `validation` own at least one tiled row. Otherwise
        // (e.g., 1..7 giant bimodal outlier blobs dominating a block of short rows), routing all
        // top-up tiles of each giant row to one side starves the other; balance extra tiles
        // proportionally to `(train_budget, validation_budget)` instead.
        let keep_row_disjoint = if !row_disjoint || val_stride == 0 {
            row_disjoint
        } else {
            let val_entries = self.tiler.count_tags(|(to_val, _)| to_val);
            let train_entries = self.tiler.len() - val_entries;
            self.tiler.len() >= ROW_DISJOINT_MIN_ROWS && val_entries > 0 && train_entries > 0
        };
        let train_budget = u64::from(self.train_budget);
        let validation_budget = u64::from(self.validation_budget);
        let split = &mut self.split;
        let taken = &mut self.taken;
        self.tiler.top_up(
            bytes_needed,
            |tile, (row_to_val, src_head), tile_is_head| {
                let to_val = if keep_row_disjoint {
                    row_to_val
                } else if row_disjoint {
                    // Route to whichever split has filled a smaller fraction of its target budget.
                    u64::from(split.validation_bytes) * train_budget
                        < u64::from(split.train_bytes) * validation_budget
                } else {
                    let tile_to_val = Self::is_validation_tile(val_stride, *taken as usize);
                    *taken += 1;
                    tile_to_val
                };
                split.push_slice(tile, to_val, src_head && tile_is_head);
            },
        );
    }
}

fn sample_source_into<'a>(
    source: &dyn RowSource<'a>,
    source_raw: usize,
    source_valid_nonempty: usize,
    target_budget: usize,
    hard_capacity: usize,
    collector: &mut SampleCollector<'a>,
) {
    assert!(
        target_budget <= hard_capacity,
        "the first pass may overshoot the budget up to hard_capacity"
    );
    if source_valid_nonempty == 0 || target_budget <= collector.total_bytes() {
        return;
    }
    let remaining_budget = target_budget - collector.total_bytes();
    let mean_len = source_raw / source_valid_nonempty;
    let chunk_average = mean_len.clamp(1, TRAINING_SAMPLE_CHUNK_BYTES_MAX);
    let target_items = remaining_budget.div_ceil(chunk_average).max(1);
    let base_plan = RowTilePlan::for_budget(mean_len, remaining_budget);
    visit_strided_rows(
        source,
        source_valid_nonempty,
        target_items,
        true,
        |pass, row_idx, row| {
            let pass_capacity = if pass == 0 {
                hard_capacity
            } else {
                target_budget
            };
            if pass > 0 && collector.total_bytes() >= target_budget {
                return true;
            }
            let remaining_cap = pass_capacity.saturating_sub(collector.total_bytes());
            collector.take_initial_row_tile(
                row,
                narrow(row_idx),
                source.row_is_head(row_idx),
                base_plan.capped_to_remaining(remaining_cap),
            );
            collector.total_bytes() >= pass_capacity
        },
    );
}

/// Compute `(validation_budget, val_stride, row_disjoint)` for a training/validation split.
fn validation_split_plan(
    scanned_raw: usize,
    valid_nonempty: usize,
    projected_raw: usize,
    train_budget: usize,
    allow_validation: bool,
) -> (usize, usize, bool) {
    let needs_generalization = projected_raw > scanned_raw || scanned_raw > train_budget;
    let want_val = allow_validation
        && needs_generalization
        && (valid_nonempty >= 6 || scanned_raw >= 4 * 1024);
    let row_disjoint = valid_nonempty >= ROW_DISJOINT_MIN_ROWS;
    if !want_val {
        return (0, 0, row_disjoint);
    }
    let validation_budget = if scanned_raw <= train_budget {
        // Input is already smaller than the training budget: keep validation compact (~1/12) so
        // `U12` is not starved of training vocabulary while still gating overfitting on a
        // row-disjoint holdout.
        (scanned_raw / 12).clamp(2 * 1024, VALIDATION_BUDGET_MAX)
    } else {
        (train_budget / 4).clamp(4 * 1024, VALIDATION_BUDGET_MAX)
    };
    let combined_budget = train_budget + validation_budget;
    let stride = coprime_stride((combined_budget / validation_budget).max(4));
    let val_stride = if row_disjoint && stride > valid_nonempty {
        valid_nonempty
    } else {
        stride
    };
    (validation_budget, val_stride, row_disjoint)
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
    let scanned_raw = u64_to_usize(scan.scanned_raw());
    let valid_nonempty = u64_to_usize(scan.valid_nonempty());
    let (validation_budget, val_stride, row_disjoint) = validation_split_plan(
        scanned_raw,
        valid_nonempty,
        projected_raw,
        train_budget,
        allow_validation,
    );
    let combined_budget = train_budget + validation_budget;
    assert!(
        valid_nonempty > 0,
        "train_impl returns early when no row has bytes"
    );
    let chunk_average = (scanned_raw / valid_nonempty).clamp(1, TRAINING_SAMPLE_CHUNK_BYTES_MAX);
    let target_items = combined_budget.div_ceil(chunk_average).max(1);
    let hard_cap = combined_budget + 4096;

    let mut collector = SampleCollector::new(
        target_items,
        train_budget,
        validation_budget,
        val_stride,
        row_disjoint,
        narrow(rows.len()),
    );
    sample_source_into(
        rows,
        scanned_raw,
        valid_nonempty,
        combined_budget,
        hard_cap,
        &mut collector,
    );
    if collector.total_bytes() < combined_budget && !collector.tiler.is_empty() {
        collector.top_up_long_row_tiles(combined_budget);
    }

    finalize_split(collector.split)
}

fn finalize_split(mut split: TrainingSplit<'_>) -> TrainingSplit<'_> {
    if split.train.is_empty() && !split.validation.is_empty() {
        std::mem::swap(&mut split.train, &mut split.validation);
        std::mem::swap(&mut split.train_is_head, &mut split.validation_is_head);
        std::mem::swap(&mut split.train_bytes, &mut split.validation_bytes);
        std::mem::swap(&mut split.train_heads, &mut split.val_heads);
    }
    assert!(
        split.train_bytes > 0,
        "some row has bytes (valid_nonempty > 0), and sampling takes rows until its budget is met"
    );
    split
}
