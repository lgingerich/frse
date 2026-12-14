//! Fast `O(M log M)` row-head `LongPrefix` (`17..=272 B`) miner, in-place training stripper,
//! and post-BPE validation pruner.
//!
//! Candidates are mined **strictly from true row heads** (byte offset 0 of non-empty sampled rows,
//! never mid-row `LongRowTiler` tiles), stripped before body BPE so body slots are not diluted by
//! prefix fragments, and validation-pruned after body BPE using exact body-token counts (zero
//! retraining).

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use super::super::{LONG_PREFIX_LEN_MAX, LONG_PREFIX_LEN_MIN};
use crate::util::bytes::lcp_len;
use crate::util::{f64_to_usize, narrow};

/// Maximum `LongPrefix`es reserved for `U8` (`<= 48` leaves `>= 208` slots for singles + body).
pub(crate) const LONG_PREFIX_CAP_U8: usize = 48;
/// Maximum `LongPrefix`es reserved for `U12` (`<= 512` leaves `>= 3584` slots for singles + body).
pub(crate) const LONG_PREFIX_CAP_U12: usize = 512;
/// Minimum sampled row-head occurrences for a `LongPrefix` candidate (`1 + len >= 18 B` wire cost).
const MIN_PREFIX_HITS: usize = 3;
/// Conservative pre-BPE body density (bytes per token) used only to rank candidates before body
/// BPE runs; post-BPE validation pruning replaces this with exact body-token counts.
const PRE_BPE_BYTES_PER_TOKEN: f64 = 5.0;

#[inline(always)]
const fn mix_head8(head8: u64) -> u32 {
    let bytes = head8.to_le_bytes();
    let head4 = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    head4.wrapping_mul(0x9E37_79B1) >> 16
}

#[derive(Debug, Clone, Copy)]
struct BranchInterval {
    start: u32,
    end: u32,
    height: u16,
    /// True source row-index span (`max_row_idx - min_row_idx`) across all rows in this interval;
    /// separates single-chunk localized `Delta16` runs from block-wide prefixes during chunked
    /// tournament probing.
    span: u32,
}

/// Lex-sorted surviving row heads and maximal right-branching intervals (`height >= 17`,
/// `count >= 3`) produced once per training call by [`mine_branch_intervals`].
pub(super) struct MinedCandidates<'a> {
    slices: Vec<&'a [u8]>,
    intervals: Vec<BranchInterval>,
    source_row_count: u32,
}

impl<'a> MinedCandidates<'a> {
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.intervals.is_empty()
    }

    /// Greedily select up to `max_prefixes` candidates by marginal net wire byte gain, accounting
    /// for nested prefixes via lazy heap re-evaluation.
    ///
    /// When `is_subsampled_probe` is true (`projected_raw > scanned_raw`, i.e., `rows` is a
    /// chunked subsample whose payload savings will be scaled up to the full block), single-chunk
    /// localized runs (`span < min_global_span`) are skipped so `Delta16` local runs never
    /// fabricate `eval_scale ×` global savings in tournament probes. Full-block training passes
    /// `is_subsampled_probe = false`, keeping every unbiased cluster.
    pub(super) fn select(
        &self,
        max_prefixes: usize,
        row_scale: f64,
        is_subsampled_probe: bool,
        token_bytes: f64,
    ) -> Vec<&'a [u8]> {
        let min_span = if is_subsampled_probe && self.source_row_count >= 32 {
            narrow((self.source_row_count as usize / 4).clamp(16, 48))
        } else {
            0
        };
        self.select_with_coverage(max_prefixes, row_scale, min_span, token_bytes)
            .0
    }

    /// Select up to `max_prefixes` candidates with `iv.span >= min_span`, returning
    /// `(selected_prefixes, sample_saved_bytes, sample_matched_rows)`.
    fn select_with_coverage(
        &self,
        max_prefixes: usize,
        row_scale: f64,
        min_span: u32,
        token_bytes: f64,
    ) -> (Vec<&'a [u8]>, usize, usize) {
        if max_prefixes == 0 || self.intervals.is_empty() {
            return (Vec::new(), 0, 0);
        }
        let mut covered_len = vec![0u16; self.slices.len()];
        let mut heap: BinaryHeap<(usize, Reverse<u32>)> =
            BinaryHeap::with_capacity(self.intervals.len());
        for (ci, iv) in self.intervals.iter().enumerate() {
            if iv.span < min_span {
                continue;
            }
            let count = (iv.end - iv.start) as f64;
            let tokens_saved = (est_body_tokens(iv.height) - 1.0).max(1.0);
            let gain =
                count * row_scale * tokens_saved * token_bytes - (1.0 + f64::from(iv.height));
            if gain > 0.0 {
                let q = f64_to_usize(gain * 1024.0);
                if q > 0 {
                    heap.push((q, Reverse(narrow(ci))));
                }
            }
        }
        let mut selected = Vec::with_capacity(max_prefixes.min(heap.len()));
        while selected.len() < max_prefixes
            && let Some((cached_q, Reverse(ci_u32))) = heap.pop()
        {
            let iv = self.intervals[ci_u32 as usize];
            let gain = marginal_gain(iv, &covered_len, row_scale, token_bytes);
            if gain <= 0.0 {
                continue;
            }
            let cur_q = f64_to_usize(gain * 1024.0);
            if cur_q == 0 {
                continue;
            }
            if cur_q < cached_q {
                heap.push((cur_q, Reverse(ci_u32)));
                continue;
            }
            let prefix = &self.slices[iv.start as usize][..usize::from(iv.height)];
            selected.push(prefix);
            for slot in &mut covered_len[iv.start as usize..iv.end as usize] {
                if iv.height > *slot {
                    *slot = iv.height;
                }
            }
        }
        let mut sample_saved_bytes = 0usize;
        let mut sample_matched_rows = 0usize;
        for &len in &covered_len {
            if len > 0 {
                sample_saved_bytes += usize::from(len);
                sample_matched_rows += 1;
            }
        }
        (selected, sample_saved_bytes, sample_matched_rows)
    }
}

/// Fast zero-BPE algebraic estimate of `Direct + Symbol(LongPrefix)` wire overhead and stripped
/// bytes across a full block, produced by [`estimate_sample_savings`].
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct LongPrefixSavingsEstimate {
    /// Estimated `LongPrefix` table bytes plus emitted token-0 bytes across the full block.
    pub(crate) wire_bytes: u64,
    /// Estimated raw body bytes stripped by matched `LongPrefix`es across the full block.
    pub(crate) saved_bytes: u64,
}

/// Estimate `Direct + Symbol(LongPrefix)` wire cost and bytes stripped on `sample_heads` (zero
/// BPE, `< 50 µs` via 4-byte head frequency prefilter + lexicographic sort + monotone LCP stack).
///
/// Each element of `sample_heads` pairs a non-empty post-`const_prefix` body slice with its
/// sampled chunk index. When `require_multi_chunk` is true (subsampled multi-chunk blocks),
/// prefixes confined to a single 64-row chunk (`span == 0`) are excluded so localized `Delta16`
/// runs do not fabricate block-wide `LongPrefix` savings.
#[must_use]
pub(crate) fn estimate_sample_savings(
    sample_heads: &[(&[u8], u32)],
    require_multi_chunk: bool,
    full_nonempty_rows: usize,
    max_prefixes: usize,
    token_bytes: f64,
) -> LongPrefixSavingsEstimate {
    if sample_heads.len() < MIN_PREFIX_HITS || max_prefixes == 0 || full_nonempty_rows == 0 {
        return LongPrefixSavingsEstimate::default();
    }
    let mined = mine_branch_intervals(sample_heads, 0);
    if mined.is_empty() {
        return LongPrefixSavingsEstimate::default();
    }
    let row_scale = ((full_nonempty_rows as f64) / (sample_heads.len() as f64)).max(1.0);
    let min_span = u32::from(require_multi_chunk);
    let (selected, sample_saved_bytes, sample_matched_rows) =
        mined.select_with_coverage(max_prefixes, row_scale, min_span, token_bytes);
    if selected.is_empty() || sample_saved_bytes == 0 {
        return LongPrefixSavingsEstimate::default();
    }
    let table_wire: usize = size_of::<u16>() + selected.iter().map(|p| 1 + p.len()).sum::<usize>();
    let token_wire = f64_to_usize(((sample_matched_rows as f64) * row_scale * token_bytes).round());
    let saved_bytes = f64_to_usize(((sample_saved_bytes as f64) * row_scale).round());
    LongPrefixSavingsEstimate {
        wire_bytes: (table_wire + token_wire) as u64,
        saved_bytes: saved_bytes as u64,
    }
}

#[inline]
fn est_body_tokens(len: u16) -> f64 {
    if len == 0 {
        0.0
    } else {
        (f64::from(len) / PRE_BPE_BYTES_PER_TOKEN).max(1.0)
    }
}

fn marginal_gain(iv: BranchInterval, covered_len: &[u16], row_scale: f64, token_bytes: f64) -> f64 {
    let h = iv.height;
    let est_h = est_body_tokens(h);
    let mut saved_tokens = 0.0f64;
    for &cov in &covered_len[iv.start as usize..iv.end as usize] {
        if cov == 0 {
            saved_tokens += (est_h - 1.0).max(1.0);
        } else if cov < h {
            saved_tokens += (est_h - est_body_tokens(cov)).max(0.0);
        }
    }
    saved_tokens * row_scale * token_bytes - (1.0 + f64::from(h))
}

fn filter_frequent_head4<'a>(train_heads: &[(&'a [u8], u32)]) -> Vec<(&'a [u8], u32)> {
    let mut heads4: Vec<(u32, u32)> = Vec::new();
    for (pos, &(row, _)) in train_heads.iter().enumerate() {
        if let Some(chunk) = row.first_chunk::<4>()
            && row.len() >= LONG_PREFIX_LEN_MIN
        {
            heads4.push((u32::from_le_bytes(*chunk), narrow(pos)));
        }
    }
    if heads4.len() < MIN_PREFIX_HITS {
        return Vec::new();
    }
    heads4.sort_unstable_by_key(|&(h4, _)| h4);

    let mut tagged: Vec<(&'a [u8], u32)> = Vec::new();
    let mut run_start = 0usize;
    while run_start < heads4.len() {
        let key = heads4[run_start].0;
        let mut run_end = run_start + 1;
        while run_end < heads4.len() && heads4[run_end].0 == key {
            run_end += 1;
        }
        if run_end - run_start >= MIN_PREFIX_HITS {
            for &(_, pos) in &heads4[run_start..run_end] {
                let (row, row_idx) = train_heads[pos as usize];
                tagged.push((&row[..row.len().min(LONG_PREFIX_LEN_MAX)], row_idx));
            }
        }
        run_start = run_end;
    }
    tagged
}

/// Run the 4-byte head frequency prefilter, lexicographic sort, and monotone-stack maximal LCP
/// extraction over `train_heads` (`<= 4,096` true row heads tagged with true `source_row_idx`).
/// Exits in `< 20 µs` with an empty result when fewer than 3 rows share a 4-byte head and length
/// `>= 17`.
pub(super) fn mine_branch_intervals<'a>(
    train_heads: &[(&'a [u8], u32)],
    source_row_count: u32,
) -> MinedCandidates<'a> {
    let mut tagged = filter_frequent_head4(train_heads);
    if tagged.len() < MIN_PREFIX_HITS {
        return MinedCandidates {
            slices: Vec::new(),
            intervals: Vec::new(),
            source_row_count,
        };
    }

    tagged.sort_unstable();
    let n = tagged.len();
    let mut stack: Vec<(u32, u16)> = Vec::with_capacity(64);
    let mut intervals = Vec::new();
    for i in 0..n {
        let cur_lcp: u16 = if i + 1 < n {
            narrow(lcp_len(tagged[i].0, tagged[i + 1].0))
        } else {
            0
        };
        let mut left: u32 = narrow(i);
        while let Some(&(s_left, s_h)) = stack.last() {
            if s_h <= cur_lcp {
                break;
            }
            stack.pop();
            let end: u32 = narrow(i + 1);
            if usize::from(s_h) >= LONG_PREFIX_LEN_MIN && (end - s_left) as usize >= MIN_PREFIX_HITS
            {
                let mut min_idx = u32::MAX;
                let mut max_idx = 0u32;
                for &(_, row_idx) in &tagged[s_left as usize..end as usize] {
                    min_idx = min_idx.min(row_idx);
                    max_idx = max_idx.max(row_idx);
                }
                intervals.push(BranchInterval {
                    start: s_left,
                    end,
                    height: s_h,
                    span: max_idx - min_idx,
                });
            }
            left = s_left;
        }
        if usize::from(cur_lcp) >= LONG_PREFIX_LEN_MIN
            && stack.last().is_none_or(|&(_, s_h)| s_h < cur_lcp)
        {
            stack.push((left, cur_lcp));
        }
    }
    let slices: Vec<&'a [u8]> = tagged.into_iter().map(|(s, _)| s).collect();
    MinedCandidates {
        slices,
        intervals,
        source_row_count,
    }
}

/// Lightweight longest-prefix matcher over a slice or contiguous offset table of `LongPrefix`es
/// (`17..=272 B`), used during training stripping, validation pruning, candidate scoring, and
/// wire-size probing.
pub(super) struct SliceLongPrefixMatcher<'a> {
    prefixes: Vec<&'a [u8]>,
    buckets: Vec<u16>,
    mask: u32,
    next: Vec<u16>,
    head8: Vec<u64>,
}

impl<'a> SliceLongPrefixMatcher<'a> {
    pub(super) fn from_slices(prefixes: &[&'a [u8]]) -> Self {
        if prefixes.is_empty() {
            return Self {
                prefixes: Vec::new(),
                buckets: Vec::new(),
                mask: 0,
                next: Vec::new(),
                head8: Vec::new(),
            };
        }
        let count = prefixes.len();
        let num_buckets = (count * 4).next_power_of_two().max(64);
        let mask: u32 = narrow(num_buckets - 1);
        let mut buckets = vec![u16::MAX; num_buckets];
        let mut next = vec![u16::MAX; count];
        let mut head8 = Vec::with_capacity(count);
        for &p in prefixes {
            head8.push(u64::from_le_bytes(
                *p.first_chunk::<8>()
                    .expect("long prefix length is at least 17 bytes"),
            ));
        }
        // Insert shortest first so prepending puts longest prefixes at bucket heads.
        let mut order: Vec<usize> = (0..count).collect();
        order.sort_unstable_by_key(|&pi| prefixes[pi].len());
        for pi in order {
            let slot = (mix_head8(head8[pi]) & mask) as usize;
            next[pi] = buckets[slot];
            buckets[slot] = narrow(pi);
        }
        Self {
            prefixes: prefixes.to_vec(),
            buckets,
            mask,
            next,
            head8,
        }
    }

    pub(super) fn from_table(offsets: &[u32], bytes: &'a [u8]) -> Self {
        if offsets.len() < 2 {
            return Self::from_slices(&[]);
        }
        let count = offsets.len() - 1;
        let mut slices = Vec::with_capacity(count);
        for i in 0..count {
            slices.push(&bytes[offsets[i] as usize..offsets[i + 1] as usize]);
        }
        Self::from_slices(&slices)
    }

    #[inline(always)]
    pub(super) fn is_empty(&self) -> bool {
        self.buckets.is_empty()
    }

    /// Return `Some((prefix_len, prefix_idx))` for the longest matching `LongPrefix` at byte 0.
    #[inline(always)]
    pub(super) fn match_row(&self, row: &[u8]) -> Option<(usize, usize)> {
        if self.buckets.is_empty() || row.len() < LONG_PREFIX_LEN_MIN {
            return None;
        }
        let h8 = u64::from_le_bytes(
            *row.first_chunk::<8>()
                .expect("row.len() >= LONG_PREFIX_LEN_MIN >= 8"),
        );
        let slot = (mix_head8(h8) & self.mask) as usize;
        let mut idx = self.buckets[slot];
        while idx != u16::MAX {
            let pi = usize::from(idx);
            if self.head8[pi] == h8 {
                let p = self.prefixes[pi];
                if row.len() >= p.len() && row[8..p.len()] == p[8..] {
                    return Some((p.len(), pi));
                }
            }
            idx = self.next[pi];
        }
        None
    }
}

/// Strip matched `LongPrefix`es from true row heads in `samples` before body BPE runs.
/// Non-head tiles (`!is_head[i]`) are never stripped. Returns `(stripped_slices, stripped_bytes)`.
pub(super) fn strip_train_samples<'a>(
    samples: &[&'a [u8]],
    is_head: &[bool],
    prefixes: &[&[u8]],
) -> (Vec<&'a [u8]>, usize) {
    let matcher = SliceLongPrefixMatcher::from_slices(prefixes);
    let mut out = Vec::with_capacity(samples.len());
    let mut total_bytes = 0usize;
    for (&slice, &head) in samples.iter().zip(is_head) {
        let stripped = if head && let Some((plen, _)) = matcher.match_row(slice) {
            &slice[plen..]
        } else {
            slice
        };
        if !stripped.is_empty() {
            total_bytes += stripped.len();
            out.push(stripped);
        }
    }
    (out, total_bytes)
}

/// Drop every failing prefix that has no failing strictly longer descendant, so a failing ancestor
/// gets re-evaluated in the next iteration after absorbing dropped children's hits.
fn drop_failing_leaves(
    candidates: &[&[u8]],
    alive_map: &[usize],
    failing: &[bool],
    alive: &mut [bool],
) {
    let mut dropped_any = false;
    for &i in alive_map {
        if !failing[i] {
            continue;
        }
        let p = candidates[i];
        let has_failing_child = alive_map
            .iter()
            .any(|&c| failing[c] && candidates[c].len() > p.len() && candidates[c].starts_with(p));
        if !has_failing_child {
            alive[i] = false;
            dropped_any = true;
        }
    }
    assert!(
        dropped_any,
        "a finite poset of failing prefixes always has at least one maximal failing leaf"
    );
}

/// Post-BPE validation pruner (zero retraining): computes exact body-token counts for every
/// candidate `LongPrefix`, iteratively drops failing leaves so their hits re-attribute to shorter
/// surviving ancestors before those ancestors are judged, and finally checks whole-tier wire
/// break-even (including the 2-byte `prefix_count` header).
pub(super) fn validation_prune<'a>(
    candidates: &[&'a [u8]],
    eval_heads: &[(&[u8], u32)],
    row_scale: f64,
    token_bytes: f64,
    mut count_body_tokens: impl FnMut(&[u8]) -> usize,
) -> Vec<&'a [u8]> {
    if candidates.is_empty() || eval_heads.is_empty() {
        return Vec::new();
    }
    let m = candidates.len();
    let body_tokens: Vec<usize> = candidates.iter().map(|&p| count_body_tokens(p)).collect();
    let mut alive = vec![true; m];
    let mut alive_slices: Vec<&[u8]> = Vec::with_capacity(m);
    let mut alive_map: Vec<usize> = Vec::with_capacity(m);
    let mut hits = vec![0u32; m];
    let mut failing = vec![false; m];

    loop {
        alive_slices.clear();
        alive_map.clear();
        for (i, &is_alive) in alive.iter().enumerate() {
            if is_alive {
                alive_slices.push(candidates[i]);
                alive_map.push(i);
            }
        }
        if alive_slices.is_empty() {
            return Vec::new();
        }
        let matcher = SliceLongPrefixMatcher::from_slices(&alive_slices);
        hits.fill(0);
        for &(head, _) in eval_heads {
            if let Some((_, local_pi)) = matcher.match_row(head) {
                hits[alive_map[local_pi]] += 1;
            }
        }

        failing.fill(false);
        let mut any_failing = false;
        for &i in &alive_map {
            let p = candidates[i];
            let best_parent = alive_map
                .iter()
                .copied()
                .filter(|&j| candidates[j].len() < p.len() && p.starts_with(candidates[j]))
                .max_by_key(|&j| candidates[j].len());
            let extra_tokens = match best_parent {
                Some(parent) => count_body_tokens(&p[candidates[parent].len()..]),
                None => body_tokens[i].saturating_sub(1),
            };
            let scaled_savings =
                f64::from(hits[i]) * row_scale * (extra_tokens as f64) * token_bytes;
            if scaled_savings <= 1.0 + (p.len() as f64) {
                failing[i] = true;
                any_failing = true;
            }
        }
        if !any_failing {
            break;
        }
        drop_failing_leaves(candidates, &alive_map, &failing, &mut alive);
    }

    // Whole-tier wire break-even check (accounting for the 2-byte `prefix_count` header).
    let mut total_savings = 0.0f64;
    let mut total_wire = size_of::<u16>() as f64;
    let mut surviving = Vec::with_capacity(alive_map.len());
    for &i in &alive_map {
        let p = candidates[i];
        let extra = body_tokens[i].saturating_sub(1);
        total_savings += f64::from(hits[i]) * row_scale * (extra as f64) * token_bytes;
        total_wire += 1.0 + (p.len() as f64);
        surviving.push(p);
    }
    if total_savings <= total_wire {
        return Vec::new();
    }
    surviving
}
