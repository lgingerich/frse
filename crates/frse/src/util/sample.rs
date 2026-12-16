//! Tier-0 deterministic strided sampling and byte-proportional long-row tiling primitives shared
//! by symbol dictionary training (`codecs::symbol::train`) and block-wide mode estimation
//! (`block::encode::select`).

use crate::config::TRAINING_SAMPLE_CHUNK_BYTES_MAX;
use crate::util::bitmap::{BITMAP_WORD_BITS, validity_word};
use crate::util::bytes::{FIBONACCI_HASH_MULTIPLIER, coprime_stride};
use crate::util::input::RowSource;
use crate::util::narrow;

/// Minimum distinct long rows guaranteed to fit in a byte budget during initial byte-proportional
/// tiling (matches `ROW_DISJOINT_MIN_ROWS` so row-disjoint train/validation splitting stays active
/// even on all-long-row blocks).
pub(crate) const MIN_LONG_ROWS_PER_BUDGET: usize = 8;

/// Maximum strided bitmap passes over sparse-NULL blocks before falling back to one final sweep
/// over unvisited valid bits.
const MAX_SPARSE_BITMAP_PASSES: usize = 8;

/// 32-bit golden-ratio multiplier derived from [`FIBONACCI_HASH_MULTIPLIER`] (`floor(2^32 / phi)`).
const GOLDEN_RATIO_32: u64 = FIBONACCI_HASH_MULTIPLIER as u64;

/// Greatest common divisor of `a` and `b`.
#[inline]
#[must_use]
pub(crate) const fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Golden-ratio step coprime to `n` (`n >= 1`) so visiting `(k * step) % n` covers `0..n`
/// uniformly across start, middle, and end.
#[inline]
#[must_use]
pub(crate) const fn golden_coprime_step(n: usize) -> usize {
    assert!(n >= 1, "golden_coprime_step requires non-empty range");
    let mut step = ((n as u64).wrapping_mul(GOLDEN_RATIO_32) >> 32) as usize;
    if step == 0 {
        step = 1;
    }
    while gcd(step, n) != 1 {
        step = (step + 1) % n;
        if step == 0 {
            step = 1;
        }
    }
    step
}

/// Return a stride across `0..tile_count` derived from [`coprime_stride`] that is guaranteed
/// coprime to `tile_count` so `(init + k * step) % tile_count` visits every tile without repeats.
#[inline]
#[must_use]
pub(crate) fn tile_coprime_step(tile_count: usize, raw_stride: usize) -> usize {
    assert!(tile_count >= 2, "multi-tile rows have at least 2 tiles");
    let mut step = coprime_stride(raw_stride) % tile_count;
    while step == 0 || gcd(step, tile_count) != 1 {
        step += 1;
        if step >= tile_count {
            step = 1;
        }
    }
    step
}

/// Borrow `tile_index`-th [`TRAINING_SAMPLE_CHUNK_BYTES_MAX`]-byte tile of `row`.
#[inline]
#[must_use]
pub(crate) fn row_tile(row: &[u8], tile_index: usize) -> &[u8] {
    let start = tile_index * TRAINING_SAMPLE_CHUNK_BYTES_MAX;
    let end = (start + TRAINING_SAMPLE_CHUNK_BYTES_MAX).min(row.len());
    &row[start..end]
}

/// Visit indices `0..len` in disjoint coprime phases (`phase = (pass * (stride / 2).max(1)) % stride`)
/// targeting `target_items` indices per pass. Calls `visit(pass, idx)`; stops immediately and
/// returns `false` when `visit` returns `true`, or returns `true` iff every index was visited.
#[inline]
pub(crate) fn for_each_coprime_phase(
    len: usize,
    target_items: usize,
    mut visit: impl FnMut(usize, usize) -> bool,
) -> bool {
    if len == 0 {
        return true;
    }
    let stride = if target_items == 0 || len <= target_items {
        1
    } else {
        coprime_stride((len / target_items).max(1))
    };
    let phase_step = (stride / 2).max(1);
    for pass in 0..stride {
        let phase = (pass * phase_step) % stride;
        let mut idx = phase;
        while idx < len {
            if visit(pass, idx) {
                return false;
            }
            idx += stride;
        }
    }
    true
}

/// Visit valid rows of `rows` in deterministic strided order:
/// - When `population_count * 2 >= rows.len()`, walks `0..rows.len()` in disjoint coprime phases
///   (O(sample) even on large blocks with scattered NULLs).
/// - Otherwise, if `rows.validity_bitmap()` is present and `valid_count * 2 < rows.len()`, walks
///   set bits via `count_ones()` whole-word skipping across up to [`MAX_SPARSE_BITMAP_PASSES`]
///   strided phases followed by one fallback sweep over any unvisited valid bits.
/// - Otherwise (custom `RowSource` without a bitmap or dense valid rows with `>= 50%` empty
///   strings), runs a deterministic Bresenham pass plus one fallback pass over skipped rows.
///
/// Calls `visit(pass, row_index, row)` (`pass == 0` on the primary pass, `pass >= 1` on secondary
/// passes); stops immediately and returns `false` if `visit` returns `true`, or returns `true` iff
/// every matching row was visited without early stop.
pub(crate) fn visit_strided_rows<'a, R: RowSource<'a>>(
    rows: &R,
    population_count: usize,
    target_items: usize,
    skip_empty: bool,
    mut visit: impl FnMut(usize, usize, &'a [u8]) -> bool,
) -> bool {
    let row_count = rows.len();
    if population_count == 0 || row_count == 0 {
        return true;
    }
    if population_count * 2 >= row_count {
        let target_slots = if population_count <= target_items {
            row_count
        } else {
            target_items.max(1)
        };
        return for_each_coprime_phase(row_count, target_slots, |pass, idx| {
            let Some(row) = rows.row_opt(idx) else {
                return false;
            };
            if skip_empty && row.is_empty() {
                return false;
            }
            visit(pass, idx, row)
        });
    }
    let valid_count = row_count - rows.null_count();
    if let Some(bm) = rows.validity_bitmap()
        && valid_count * 2 < row_count
    {
        let target_valid = if skip_empty && population_count < valid_count {
            target_items
                .saturating_mul(valid_count)
                .div_ceil(population_count)
                .clamp(1, valid_count)
        } else {
            target_items.clamp(1, valid_count)
        };
        return visit_sparse_bitmap_rows(rows, bm, valid_count, target_valid, skip_empty, visit);
    }
    visit_sparse_scan_rows(rows, population_count, target_items, skip_empty, visit)
}

fn visit_sparse_bitmap_rows<'a, R: RowSource<'a>>(
    rows: &R,
    bm: &[u8],
    valid_count: usize,
    target_valid: usize,
    skip_empty: bool,
    mut visit: impl FnMut(usize, usize, &'a [u8]) -> bool,
) -> bool {
    let row_count = rows.len();
    let stride = if valid_count <= target_valid {
        1
    } else {
        coprime_stride((valid_count / target_valid).max(1))
    };
    let phase_step = (stride / 2).max(1);
    let groups = row_count.div_ceil(BITMAP_WORD_BITS);
    let strided_passes = stride.min(MAX_SPARSE_BITMAP_PASSES);
    let mut visited_phases = [0usize; MAX_SPARSE_BITMAP_PASSES];
    for (pass, phase_slot) in visited_phases.iter_mut().enumerate().take(strided_passes) {
        let phase = (pass * phase_step) % stride;
        *phase_slot = phase;
        let mut next_pick = phase;
        let mut valid_idx = 0usize;
        for g in 0..groups {
            let mut word = validity_word(Some(bm), g, row_count);
            let pop = word.count_ones() as usize;
            if valid_idx + pop <= next_pick {
                valid_idx += pop;
                continue;
            }
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                word &= word - 1;
                if valid_idx == next_pick {
                    next_pick += stride;
                    let idx = g * BITMAP_WORD_BITS + bit;
                    if let Some(row) = rows.row_opt(idx)
                        && (!skip_empty || !row.is_empty())
                        && visit(pass, idx, row)
                    {
                        return false;
                    }
                }
                valid_idx += 1;
            }
        }
    }
    if stride <= MAX_SPARSE_BITMAP_PASSES {
        return true;
    }
    let used_phases = &visited_phases[..strided_passes];
    let mut valid_idx = 0usize;
    for g in 0..groups {
        let mut word = validity_word(Some(bm), g, row_count);
        while word != 0 {
            let bit = word.trailing_zeros() as usize;
            word &= word - 1;
            if !used_phases.contains(&(valid_idx % stride)) {
                let idx = g * BITMAP_WORD_BITS + bit;
                if let Some(row) = rows.row_opt(idx)
                    && (!skip_empty || !row.is_empty())
                    && visit(strided_passes, idx, row)
                {
                    return false;
                }
            }
            valid_idx += 1;
        }
    }
    true
}

fn visit_sparse_scan_rows<'a, R: RowSource<'a>>(
    rows: &R,
    population_count: usize,
    target_items: usize,
    skip_empty: bool,
    mut visit: impl FnMut(usize, usize, &'a [u8]) -> bool,
) -> bool {
    let row_count = rows.len();
    let step = target_items.clamp(1, population_count);
    let mut acc = population_count - step;
    let mut skipped_any = false;
    for idx in 0..row_count {
        let Some(row) = rows.row_opt(idx) else {
            continue;
        };
        if skip_empty && row.is_empty() {
            continue;
        }
        acc += step;
        if acc >= population_count {
            acc -= population_count;
            if visit(0, idx, row) {
                return false;
            }
        } else {
            skipped_any = true;
        }
    }
    if !skipped_any {
        return true;
    }
    acc = population_count - step;
    for idx in 0..row_count {
        let Some(row) = rows.row_opt(idx) else {
            continue;
        };
        if skip_empty && row.is_empty() {
            continue;
        }
        acc += step;
        if acc >= population_count {
            acc -= population_count;
        } else if visit(1, idx, row) {
            return false;
        }
    }
    true
}

/// One long row (`len > TRAINING_SAMPLE_CHUNK_BYTES_MAX`) remembered for duplicate-free
/// evenly-strided round-robin top-up.
struct LongRowEntry<'a, T> {
    row: &'a [u8],
    init_tile: u32,
    tile_count: u32,
    /// Coprime tile step (`0` until lazily computed on first top-up).
    step: u32,
    next_k: u32,
    tag: T,
}

/// Byte-proportional long-row tiler and duplicate-free round-robin top-up buffer.
///
/// Short rows (`<= 512 B`) emit verbatim. Long rows (`> 512 B`) emit
/// `clamp(ceil(row.len() / unit_bytes), 1, max_initial_tiles)` evenly-strided `512 B` tiles on
/// initial visit:
/// - Homogeneous long-row blocks (`row.len() ≈ unit_bytes`) take 1 tile per row, preserving high
///   cross-row diversity.
/// - Bimodal blocks (`row.len() >> unit_bytes`, e.g. 99% 8 B + 1% 1 MiB blobs) scale up to
///   `max_initial_tiles` (`budget / 8` bytes) per outlier row, restoring byte-proportional coverage
///   while ensuring at least [`MIN_LONG_ROWS_PER_BUDGET`] distinct long rows remain represented.
pub(crate) struct LongRowTiler<'a, T: Copy = ()> {
    entries: Vec<LongRowEntry<'a, T>>,
}

impl<'a, T: Copy> Default for LongRowTiler<'a, T> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
        }
    }
}

/// Byte-proportional tiling parameters for [`LongRowTiler::push_row`].
#[derive(Clone, Copy)]
pub(crate) struct RowTilePlan {
    unit_bytes: u32,
    max_initial_tiles: u32,
}

impl RowTilePlan {
    /// Build a byte-proportional tiling plan from `mean_len` (`raw / count`) and a byte `budget`
    /// so homogeneous long rows take 1 tile per row while bimodal outlier rows scale up to
    /// `budget / MIN_LONG_ROWS_PER_BUDGET` bytes.
    #[inline]
    #[must_use]
    pub(crate) fn for_budget(mean_len: usize, budget: usize) -> Self {
        let per_row_bytes = budget / MIN_LONG_ROWS_PER_BUDGET;
        let max_tiles = per_row_bytes
            .div_ceil(TRAINING_SAMPLE_CHUNK_BYTES_MAX)
            .max(1);
        Self {
            unit_bytes: narrow(mean_len.max(TRAINING_SAMPLE_CHUNK_BYTES_MAX)),
            max_initial_tiles: narrow(max_tiles),
        }
    }

    /// Number of initial `512 B` tiles emitted for a row of `row_len` bytes.
    #[inline]
    #[must_use]
    pub(crate) fn initial_tiles_for(self, row_len: usize) -> usize {
        if row_len <= TRAINING_SAMPLE_CHUNK_BYTES_MAX {
            return 1;
        }
        let tile_count = row_len.div_ceil(TRAINING_SAMPLE_CHUNK_BYTES_MAX);
        let unit = (self.unit_bytes as usize).max(TRAINING_SAMPLE_CHUNK_BYTES_MAX);
        let max_tiles = (self.max_initial_tiles as usize).max(1);
        // Integer floor (`row_len / unit`) keeps homogeneous long-row blocks with normal length
        // variance (`1x..2x` of mean) at 1 tile per row for maximum cross-row diversity, while
        // bimodal outliers (`>= 2x` of mean) scale proportionally up to `max_tiles`.
        (row_len / unit).clamp(1, max_tiles.min(tile_count))
    }

    /// Cap `max_initial_tiles` so a single outlier row does not overshoot `remaining_cap` bytes.
    #[inline]
    #[must_use]
    pub(crate) fn capped_to_remaining(self, remaining_cap: usize) -> Self {
        let cap_tiles = remaining_cap
            .div_ceil(TRAINING_SAMPLE_CHUNK_BYTES_MAX)
            .max(1);
        Self {
            unit_bytes: self.unit_bytes,
            max_initial_tiles: narrow((self.max_initial_tiles as usize).min(cap_tiles)),
        }
    }
}

impl<'a, T: Copy> LongRowTiler<'a, T> {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub(crate) fn count_tags(&self, pred: impl Fn(T) -> bool) -> usize {
        self.entries.iter().filter(|e| pred(e.tag)).count()
    }

    /// Emit `row` verbatim when `<= TRAINING_SAMPLE_CHUNK_BYTES_MAX`, or emit `initial_tiles`
    /// evenly-strided `512 B` tiles according to `plan` and record any remaining tiles for
    /// [`Self::top_up`]. The third callback argument is `true` iff the emitted slice begins at
    /// byte offset `0` of `row` (a true row head). Returns total bytes emitted.
    #[inline]
    pub(crate) fn push_row(
        &mut self,
        row: &'a [u8],
        seed: usize,
        plan: RowTilePlan,
        tag: T,
        mut emit: impl FnMut(&'a [u8], T, bool),
    ) -> usize {
        if row.len() <= TRAINING_SAMPLE_CHUNK_BYTES_MAX {
            emit(row, tag, true);
            return row.len();
        }
        let tile_count = row.len().div_ceil(TRAINING_SAMPLE_CHUNK_BYTES_MAX);
        let init_tile = seed.wrapping_mul(7) % tile_count;
        let initial_tiles = plan.initial_tiles_for(row.len());
        if initial_tiles == 1 {
            let tile = row_tile(row, init_tile);
            emit(tile, tag, init_tile == 0);
            self.entries.push(LongRowEntry {
                row,
                init_tile: narrow(init_tile),
                tile_count: narrow(tile_count),
                step: 0,
                next_k: 1,
                tag,
            });
            return tile.len();
        }
        let step = tile_coprime_step(tile_count, (tile_count / initial_tiles).max(1));
        let mut added = 0usize;
        for k in 0..initial_tiles {
            let tile_idx = (init_tile + k * step) % tile_count;
            let tile = row_tile(row, tile_idx);
            emit(tile, tag, tile_idx == 0);
            added += tile.len();
        }
        if initial_tiles < tile_count {
            self.entries.push(LongRowEntry {
                row,
                init_tile: narrow(init_tile),
                tile_count: narrow(tile_count),
                step: narrow(step),
                next_k: narrow(initial_tiles),
                tag,
            });
        }
        added
    }

    /// Emit `row` directly if `<= max_bytes`, otherwise emit `floor(max_bytes / 512)` evenly-strided
    /// `512 B` tiles and record remaining tiles for [`Self::top_up`]. The third callback argument
    /// is `true` iff the emitted slice begins at byte offset `0` of `row`.
    pub(crate) fn push_capped(
        &mut self,
        row: &'a [u8],
        seed: usize,
        max_bytes: usize,
        tag: T,
        mut emit: impl FnMut(&'a [u8], T, bool),
    ) -> usize {
        if row.len() <= max_bytes {
            emit(row, tag, true);
            return row.len();
        }
        let tile_count = row.len().div_ceil(TRAINING_SAMPLE_CHUNK_BYTES_MAX);
        let initial_tiles = (max_bytes / TRAINING_SAMPLE_CHUNK_BYTES_MAX).clamp(1, tile_count);
        let init_tile = seed.wrapping_mul(7) % tile_count;
        let step = if tile_count <= 1 {
            1
        } else {
            tile_coprime_step(tile_count, (tile_count / initial_tiles).max(1))
        };
        let mut added = 0usize;
        for k in 0..initial_tiles {
            let tile_idx = (init_tile + k * step) % tile_count;
            let tile = row_tile(row, tile_idx);
            emit(tile, tag, tile_idx == 0);
            added += tile.len();
        }
        if initial_tiles < tile_count {
            self.entries.push(LongRowEntry {
                row,
                init_tile: narrow(init_tile),
                tile_count: narrow(tile_count),
                step: narrow(step),
                next_k: narrow(initial_tiles),
                tag,
            });
        }
        added
    }

    /// Round-robin emit remaining unseen `512 B` tiles across recorded long rows until at least
    /// `bytes_needed` bytes are emitted or every tile is exhausted. The third callback argument is
    /// `true` iff the emitted slice begins at byte offset `0` of `entry.row`. Returns total bytes
    /// emitted.
    pub(crate) fn top_up(
        &mut self,
        bytes_needed: usize,
        mut emit: impl FnMut(&'a [u8], T, bool),
    ) -> usize {
        if bytes_needed == 0 || self.entries.is_empty() {
            return 0;
        }
        let total_tiles_needed = bytes_needed
            .div_ceil(TRAINING_SAMPLE_CHUNK_BYTES_MAX)
            .max(1);
        let tiles_per_row = total_tiles_needed.div_ceil(self.entries.len()).max(1);
        for entry in &mut self.entries {
            if entry.step == 0 {
                let tile_count = entry.tile_count as usize;
                let step = if tile_count <= 1 {
                    1
                } else {
                    tile_coprime_step(tile_count, (tile_count / tiles_per_row).max(1))
                };
                entry.step = narrow(step);
            }
        }
        let mut added = 0usize;
        while added < bytes_needed {
            let mut added_any = false;
            for entry in &mut self.entries {
                if entry.next_k >= entry.tile_count {
                    continue;
                }
                let tile_idx = ((entry.init_tile as usize)
                    + (entry.next_k as usize) * (entry.step as usize))
                    % (entry.tile_count as usize);
                entry.next_k += 1;
                let tile = row_tile(entry.row, tile_idx);
                emit(tile, entry.tag, tile_idx == 0);
                added += tile.len();
                added_any = true;
                if added >= bytes_needed {
                    break;
                }
            }
            if !added_any {
                break;
            }
        }
        added
    }
}
