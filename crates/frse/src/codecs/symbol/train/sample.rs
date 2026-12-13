//! Single-pass byte scanning and unbiased strided/tiled sampling for symbol dictionary training.

use super::super::SYMBOLS_MAX;
use crate::config::TRAINING_SAMPLE_CHUNK_BYTES_MAX;
use crate::util::bytes::coprime_stride;
use crate::util::input::RowSource;
use crate::util::sample::{
    LongRowTiler, MIN_LONG_ROWS_PER_BUDGET, RowTilePlan, for_each_coprime_phase,
    golden_coprime_step, visit_strided_rows,
};
use crate::util::{narrow, u64_to_usize};

/// Minimum non-empty rows required for strictly row-disjoint train/validation splitting.
/// Below this count (e.g. a few multi-kilobyte blobs), we fall back to tile-disjoint splitting so
/// validation still receives slices.
pub(super) const ROW_DISJOINT_MIN_ROWS: usize = MIN_LONG_ROWS_PER_BUDGET;
/// Maximum byte budget allocated to the disjoint out-of-sample validation holdout.
pub(super) const VALIDATION_BUDGET_MAX: usize = 16 * 1024;

/// What one pass over the training input (`rows` + `extra`) found.
#[derive(Clone, Copy)]
pub(super) struct ByteScan {
    /// Raw bytes in valid `rows`.
    pub(super) rows_raw: u64,
    /// Valid non-empty `rows`.
    pub(super) rows_valid_nonempty: u64,
    /// Raw bytes in valid `extra` slices.
    pub(super) extra_raw: u64,
    /// Valid non-empty `extra` slices.
    pub(super) extra_valid_nonempty: u64,
    /// 256-bit byte-presence bitmap across both `rows` and `extra`.
    pub(super) present: [u64; 4],
}

impl ByteScan {
    #[inline]
    pub(super) const fn scanned_raw(&self) -> u64 {
        self.rows_raw + self.extra_raw
    }

    #[inline]
    pub(super) const fn valid_nonempty(&self) -> u64 {
        self.rows_valid_nonempty + self.extra_valid_nonempty
    }
}

#[inline(always)]
fn accumulate_present(row: &[u8], total_raw: &mut usize, present: &mut [u64; 4]) {
    *total_raw += row.len();
    let (chunks, remainder) = row.as_chunks::<8>();
    for chunk in chunks {
        for &byte in chunk {
            present[usize::from(byte >> 6)] |= 1u64 << (byte & 63);
        }
    }
    for &byte in remainder {
        present[usize::from(byte >> 6)] |= 1u64 << (byte & 63);
    }
}

/// Single fused pass computing total raw bytes, non-empty valid item counts (separately for
/// `rows` and `extra`), and a 256-bit byte-presence bitmap (guaranteeing zero escapes for every
/// byte occurring in the block).
pub(super) fn scan_present_bytes<'a, R: RowSource<'a>, E: RowSource<'a>>(
    rows: &R,
    extra: &E,
) -> ByteScan {
    let mut rows_raw = 0usize;
    let mut rows_valid_nonempty = 0usize;
    let mut present = [0u64; 4];
    for row_index in 0..rows.len() {
        if let Some(row) = rows.row_opt(row_index)
            && !row.is_empty()
        {
            rows_valid_nonempty += 1;
            accumulate_present(row, &mut rows_raw, &mut present);
        }
    }
    let mut extra_raw = 0usize;
    let mut extra_valid_nonempty = 0usize;
    for row_index in 0..extra.len() {
        if let Some(slice) = extra.row_opt(row_index)
            && !slice.is_empty()
        {
            extra_valid_nonempty += 1;
            accumulate_present(slice, &mut extra_raw, &mut present);
        }
    }
    let total_raw = rows_raw + extra_raw;
    let valid_nonempty = rows_valid_nonempty + extra_valid_nonempty;
    assert!(
        valid_nonempty <= total_raw,
        "each counted row or slice holds at least one byte"
    );
    assert_eq!(
        total_raw == 0,
        present == [0u64; 4],
        "a byte is marked present exactly when it is scanned"
    );
    ByteScan {
        rows_raw: narrow(rows_raw),
        rows_valid_nonempty: narrow(rows_valid_nonempty),
        extra_raw: narrow(extra_raw),
        extra_valid_nonempty: narrow(extra_valid_nonempty),
        present,
    }
}

/// Disjoint training and out-of-sample validation slices collected for symbol dictionary training.
///
/// `train[..extra_train_start]` holds slices from `rows`, and `train[extra_train_start..]` holds
/// slices from `extra`, allowing independent U8 sub-striding without starving `extra`.
pub(super) struct TrainingSplit<'a> {
    pub(super) train: Vec<&'a [u8]>,
    pub(super) train_bytes: u32,
    pub(super) validation: Vec<&'a [u8]>,
    pub(super) validation_bytes: u32,
    pub(super) extra_train_start: u32,
    pub(super) extra_train_bytes: u32,
    pub(super) extra_val_start: u32,
    pub(super) extra_val_bytes: u32,
}

impl<'a> TrainingSplit<'a> {
    /// Strictly unseen validation slices drawn from `rows` and their raw byte total.
    #[inline]
    pub(super) fn validation_rows(&self) -> (&[&'a [u8]], usize) {
        let end = self.extra_val_start as usize;
        (
            &self.validation[..end],
            (self.validation_bytes - self.extra_val_bytes) as usize,
        )
    }

    /// Strictly unseen validation slices drawn from `extra` and their raw byte total.
    #[inline]
    pub(super) fn validation_extra(&self) -> (&[&'a [u8]], usize) {
        let start = self.extra_val_start as usize;
        (&self.validation[start..], self.extra_val_bytes as usize)
    }
    /// The samples that judge candidate tables, their raw-byte scale up to `total_raw`, and
    /// whether they are a disjoint holdout (else the training samples judge themselves).
    pub(super) fn eval_samples(&self, total_raw: usize) -> (&[&'a [u8]], f64, bool) {
        if self.validation_bytes > 0 {
            (
                self.validation.as_slice(),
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
                (total_raw as f64) / f64::from(self.train_bytes),
                false,
            )
        }
    }

    pub(super) fn total_bytes(&self) -> usize {
        self.train_bytes as usize + self.validation_bytes as usize
    }

    #[inline]
    fn push_slice(&mut self, slice: &'a [u8], to_val: bool) {
        let slice_bytes: u32 = narrow(slice.len());
        if to_val {
            self.validation.push(slice);
            self.validation_bytes += slice_bytes;
        } else {
            self.train.push(slice);
            self.train_bytes += slice_bytes;
        }
    }

    /// Build a sub-budget training slice by sub-striding `rows` and `extra` **independently**
    /// from `self.train` (never `self.validation`), preserving proportional representation of
    /// `extra` with zero spatial bias.
    pub(super) fn sub_stride_train(&self, budget: usize) -> (Vec<&'a [u8]>, u32) {
        if (self.train_bytes as usize) <= budget {
            return (self.train.clone(), self.train_bytes);
        }
        let split_at = self.extra_train_start as usize;
        let rows_part = &self.train[..split_at];
        let extra_part = &self.train[split_at..];
        let extra_bytes = self.extra_train_bytes as usize;
        let rows_bytes = (self.train_bytes - self.extra_train_bytes) as usize;
        let (rows_budget, extra_budget) =
            proportional_split(budget, rows_bytes as u64, extra_bytes as u64);

        let mut out = Vec::with_capacity(self.train.len().min(budget / 8 + 16));
        let mut taken = sub_stride_slices(rows_part, rows_bytes, rows_budget, &mut out);
        taken += sub_stride_slices(extra_part, extra_bytes, extra_budget, &mut out);
        assert!(
            taken > 0,
            "sub-striding a non-empty training split always yields at least one byte"
        );
        (out, narrow(taken))
    }

    /// Visit a spatially-unbiased subset of `self.train` totaling at least `budget` bytes (or all
    /// of `self.train` if `budget >= self.train_bytes`), striding `rows` and `extra` independently
    /// with a golden-ratio coprime step and zero heap allocations.
    ///
    /// Returns `(bytes_visited, visited_all)`.
    #[inline]
    pub(super) fn for_each_train_budget(
        &self,
        budget: usize,
        mut visit: impl FnMut(&[u8]),
    ) -> (usize, bool) {
        let total = self.train_bytes as usize;
        if budget >= total {
            for &row in &self.train {
                visit(row);
            }
            return (total, true);
        }
        let split_at = self.extra_train_start as usize;
        let rows_part = &self.train[..split_at];
        let extra_part = &self.train[split_at..];
        let extra_bytes = u64::from(self.extra_train_bytes);
        let rows_bytes = u64::from(self.train_bytes - self.extra_train_bytes);
        let (rows_budget, extra_budget) = proportional_split(budget, rows_bytes, extra_bytes);

        let mut visited = visit_strided_budget(rows_part, rows_budget, &mut visit);
        visited += visit_strided_budget(extra_part, extra_budget, &mut visit);
        assert!(
            visited > 0,
            "a non-empty training split with positive budget always visits at least one byte"
        );
        (visited, visited >= total)
    }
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

/// Split `total_budget` proportionally between `rows_raw` and `extra_raw`, guaranteeing neither
/// non-empty side is starved to 0 bytes when `total_budget >= 2`.
fn proportional_split(total_budget: usize, rows_raw: u64, extra_raw: u64) -> (usize, usize) {
    if extra_raw == 0 {
        return (total_budget, 0);
    }
    if rows_raw == 0 {
        return (0, total_budget);
    }
    let total_raw = u128::from(rows_raw) + u128::from(extra_raw);
    let raw_extra: usize =
        narrow((u128::from(total_budget as u64) * u128::from(extra_raw)) / total_raw);
    let extra_budget = if total_budget >= 2 {
        raw_extra.clamp(1, total_budget - 1)
    } else {
        raw_extra.min(total_budget)
    };
    (total_budget - extra_budget, extra_budget)
}

/// Uniformly sub-stride `src` (with known byte total `src_bytes`) into `out` up to `budget` bytes
/// using disjoint coprime phases so slices are drawn evenly across the entire range.
fn sub_stride_slices<'a>(
    src: &[&'a [u8]],
    src_bytes: usize,
    budget: usize,
    out: &mut Vec<&'a [u8]>,
) -> usize {
    if src.is_empty() || budget == 0 {
        return 0;
    }
    if src_bytes <= budget {
        out.extend_from_slice(src);
        return src_bytes;
    }
    let avg_len = (src_bytes / src.len()).max(1);
    let target_items = budget.div_ceil(avg_len).max(1);
    let mut taken = 0usize;
    for_each_coprime_phase(src.len(), target_items, |_, idx| {
        let slice = src[idx];
        out.push(slice);
        taken += slice.len();
        taken >= budget
    });
    taken
}

/// Accumulator building the disjoint train/validation split while tracking long rows for
/// byte-proportional initial tiling and duplicate-free round-robin top-up.
struct SampleCollector<'a> {
    split: TrainingSplit<'a>,
    /// Long rows (`> 512 B`) remembered with their row-disjoint `to_val` assignment.
    tiler: LongRowTiler<'a, bool>,
    /// Rows (when `row_disjoint`) or tiles (when `!row_disjoint`) taken so far.
    taken: u32,
    /// Send every `val_stride`-th row/tile to `validation` (`0` disables validation splitting).
    val_stride: u32,
    /// When true, every row is assigned wholly to `train` or wholly to `validation` so
    /// row-internal repeated patterns never leak across the split.
    row_disjoint: bool,
}

impl<'a> SampleCollector<'a> {
    fn new(target_items: usize, val_stride: usize, row_disjoint: bool) -> Self {
        Self {
            split: TrainingSplit {
                train: Vec::with_capacity(target_items.min(SYMBOLS_MAX) + 16),
                train_bytes: 0,
                validation: Vec::with_capacity(
                    target_items
                        .checked_div(val_stride)
                        .map_or(0, |n| n.min(SYMBOLS_MAX) + 16),
                ),
                validation_bytes: 0,
                extra_train_start: 0,
                extra_train_bytes: 0,
                extra_val_start: 0,
                extra_val_bytes: 0,
            },
            tiler: LongRowTiler::default(),
            taken: 0,
            val_stride: narrow(val_stride),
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
    fn take_initial_row_tile(&mut self, row: &'a [u8], plan: RowTilePlan) {
        let val_stride = self.val_stride;
        let row_disjoint = self.row_disjoint;
        let split = &mut self.split;
        let taken = &mut self.taken;
        let seed = *taken as usize;
        if row_disjoint {
            *taken += 1;
            let row_to_val = Self::is_validation_tile(val_stride, seed);
            self.tiler
                .push_row(row, seed, plan, row_to_val, |tile, to_val| {
                    split.push_slice(tile, to_val);
                });
        } else {
            self.tiler.push_row(row, seed, plan, false, |tile, _| {
                let to_val = Self::is_validation_tile(val_stride, *taken as usize);
                *taken += 1;
                split.push_slice(tile, to_val);
            });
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
        let split = &mut self.split;
        let taken = &mut self.taken;
        self.tiler.top_up(bytes_needed, |tile, row_to_val| {
            let to_val = if row_disjoint {
                row_to_val
            } else {
                let tile_to_val = Self::is_validation_tile(val_stride, *taken as usize);
                *taken += 1;
                tile_to_val
            };
            split.push_slice(tile, to_val);
        });
    }
}

fn sample_source_into<'a, R: RowSource<'a>>(
    source: &R,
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
        |pass, _, row| {
            let pass_capacity = if pass == 0 {
                hard_capacity
            } else {
                target_budget
            };
            if pass > 0 && collector.total_bytes() >= target_budget {
                return true;
            }
            let remaining_cap = pass_capacity.saturating_sub(collector.total_bytes());
            collector.take_initial_row_tile(row, base_plan.capped_to_remaining(remaining_cap));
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
///
/// Allocates `extra` (e.g. Stride8 anchors) a proportional slice of `combined_budget` before
/// sampling `rows` so `extra` is never starved to 0 bytes.
pub(super) fn collect_training_and_validation_samples<'a, R: RowSource<'a>, E: RowSource<'a>>(
    rows: &R,
    extra: &E,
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

    let (rows_budget, extra_budget) =
        proportional_split(combined_budget, scan.rows_raw, scan.extra_raw);
    let rows_hard_cap = if extra_budget == 0 {
        rows_budget + 4096
    } else {
        rows_budget + TRAINING_SAMPLE_CHUNK_BYTES_MAX
    };

    let mut collector = SampleCollector::new(target_items, val_stride, row_disjoint);

    // 1. Sample `rows` up to its proportional `rows_budget`.
    sample_source_into(
        rows,
        u64_to_usize(scan.rows_raw),
        u64_to_usize(scan.rows_valid_nonempty),
        rows_budget,
        rows_hard_cap,
        &mut collector,
    );
    if collector.total_bytes() < rows_budget && !collector.tiler.is_empty() {
        collector.top_up_long_row_tiles(rows_budget);
    }

    // 2. Sample `extra` up to its proportional `extra_budget` (plus any unused `rows_budget`).
    collector.split.extra_train_start = narrow(collector.split.train.len());
    let rows_train_bytes = collector.split.train_bytes;
    collector.split.extra_val_start = narrow(collector.split.validation.len());
    let rows_val_bytes = collector.split.validation_bytes;
    collector.tiler.clear();
    if extra_budget > 0 {
        let extra_target = (collector.total_bytes() + extra_budget).max(combined_budget);
        sample_source_into(
            extra,
            u64_to_usize(scan.extra_raw),
            u64_to_usize(scan.extra_valid_nonempty),
            extra_target,
            extra_target + 4096,
            &mut collector,
        );
        if collector.total_bytes() < extra_target && !collector.tiler.is_empty() {
            collector.top_up_long_row_tiles(extra_target);
        }
    }
    collector.split.extra_train_bytes = collector.split.train_bytes - rows_train_bytes;
    collector.split.extra_val_bytes = collector.split.validation_bytes - rows_val_bytes;

    finalize_split(collector.split)
}

fn finalize_split(mut split: TrainingSplit<'_>) -> TrainingSplit<'_> {
    if split.train.is_empty() && !split.validation.is_empty() {
        std::mem::swap(&mut split.train, &mut split.validation);
        std::mem::swap(&mut split.train_bytes, &mut split.validation_bytes);
        split.extra_train_start = narrow(split.train.len());
        split.extra_train_bytes = 0;
        split.extra_val_start = 0;
        split.extra_val_bytes = 0;
    }
    assert!(
        split.train_bytes > 0,
        "some row has bytes (valid_nonempty > 0), and sampling takes rows until its budget is met"
    );
    split
}
