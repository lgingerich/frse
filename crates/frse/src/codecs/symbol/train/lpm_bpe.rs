//! Deterministic geometric Longest-Prefix-Match BPE (`Geo-LPM-BPE`) trainer unified across
//! both `U8` (`<= 256` phrases) and `U12` (`257..=SYMBOLS_MAX` phrases) symbol dictionaries.
//!
//! Each round re-parses the training sample with the exact [`PhraseIndex`] + [`Short2Scratch`]
//! greedy matcher used at encode time (with Round-0 direct byte-map and Round-1 `short2`-only
//! fast paths). A geometric per-round admission ramp (`64, 128, 256, ...`) prevents Round-0
//! bigrams from flooding cross-word or cross-UTF-8 boundaries before longer `3..=16`-byte phrases
//! form.

use super::super::index::Short2Scratch;
use super::super::{PHRASE_LEN_MAX, SYMBOLS_MAX, SymbolWidth};
use super::sample::for_each_strided_budget;
use super::workspace::{
    BYTES_PER_SLOT, BpeWorkspace, POOL_CAP, REFILL_ROUNDS_MAX, TOKEN_SENTINEL, multi_byte_net_gain,
    prune_selected_symbols,
};
use crate::util::narrow;

/// Minimum progressive sample budget for early geometric rounds (`64 KiB`, `1/4` of the `256 KiB`
/// `U12` training cap so even flat 1,000-token binary vocabularies have `>= 4` expected hits per
/// token in Round 0; `U8` samples are `<= 16 KiB` so they always visit the full sample).
const PROGRESSIVE_MIN_BYTES: usize = 64 * 1024;

/// Immutable per-stage parameters for [`run_lpm_bpe`].
pub(super) struct LpmBpeStage<'a> {
    pub(super) train_samples: &'a [&'a [u8]],
    pub(super) train_bytes: u32,
    pub(super) present: [u64; 4],
    pub(super) distinct_bytes: u16,
    pub(super) final_cap: u16,
    pub(super) rounds: u8,
    pub(super) projected_raw: u64,
    pub(super) width: SymbolWidth,
}

/// Active greedy matcher tier determined by the maximum live phrase length.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LpmMatcherTier {
    /// Round 0 (`max_live_len == 1`): direct 256-entry byte map.
    Singles,
    /// Round 1 (`max_live_len == 2`): 64K `short2` LUT + byte fallback.
    UpToPairs,
    /// Rounds 2+ (`max_live_len >= 3`): full `PhraseIndex` + `short2` LUT.
    FullIndex,
}

impl LpmMatcherTier {
    #[inline]
    const fn advance(self, max_added_len: usize) -> Self {
        match (self, max_added_len) {
            (Self::FullIndex, _) | (_, 3..) => Self::FullIndex,
            (Self::UpToPairs, _) | (_, 2) => Self::UpToPairs,
            _ => Self::Singles,
        }
    }
}

/// Coupled matcher and sampling state carried across `Geo-LPM-BPE` rounds.
struct LpmLoopState {
    tier: LpmMatcherTier,
    /// Once a progressive subsample round hits zero remaining slots or zero profitable merges,
    /// switch all subsequent rounds to the full training split.
    force_full: bool,
    /// True iff `bpe.symbol_counts` already holds exact full-sample usage for the current
    /// `live_ids`, allowing the final usage pass to be skipped.
    counts_fresh: bool,
}

impl LpmLoopState {
    /// Apply one round's outcome, returning `true` iff training has converged with fresh counts.
    #[inline]
    fn apply(&mut self, outcome: RoundOutcome) -> bool {
        match outcome {
            RoundOutcome::Added { max_added_len } => {
                self.tier = self.tier.advance(max_added_len);
                self.counts_fresh = false;
                false
            }
            RoundOutcome::NeedFullSample => {
                self.force_full = true;
                false
            }
            RoundOutcome::DoneFresh => {
                self.counts_fresh = true;
                true
            }
        }
    }
}

/// Outcome of one geometric LPM-BPE round.
enum RoundOutcome {
    /// Materialized at least one new phrase (`max_added_len` is the longest newly added phrase).
    Added { max_added_len: usize },
    /// A progressive subsample round hit zero remaining slots or zero profitable merges; retry
    /// with the full training split before stopping.
    NeedFullSample,
    /// Full-sample round converged (`rem_slots == 0` or `added == 0`) with fresh `symbol_counts`.
    DoneFresh,
}

/// Train a `U8` or `U12` symbol dictionary into `bpe.active` using geometric LPM-aligned BPE,
/// returning `(selected_symbol_indices, exact_final_tokens)` where
/// `selected_symbol_indices.len() <= stage.final_cap` and `exact_final_tokens` is `Some(toks)`
/// iff pruning dropped zero hit phrases (so the pre-prune token count matches the pruned table).
pub(super) fn run_lpm_bpe(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    stage: &LpmBpeStage<'_>,
) -> (Vec<usize>, Option<usize>) {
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

    bpe.pairs.prepare(stage.width);
    bpe.seed_active_singles(stage.present, distinct_bytes);
    let mut live_ids: Vec<u16> = Vec::with_capacity(final_cap.clamp(256, SYMBOLS_MAX));
    live_ids.extend(0..narrow::<u16, _>(distinct_bytes));
    let mut state = LpmLoopState {
        tier: LpmMatcherTier::Singles,
        force_full: false,
        counts_fresh: false,
    };

    let full_scale = (stage.projected_raw as f64) / f64::from(stage.train_bytes);
    let rounds = usize::from(stage.rounds);
    let max_rounds = if rounds == 0 {
        0
    } else {
        rounds + REFILL_ROUNDS_MAX
    };

    for round in 0..max_rounds {
        if bpe.active.spans.len() >= POOL_CAP {
            break;
        }
        let ctx = RoundCtx {
            round: narrow(round),
            rounds: narrow(rounds),
            force_full: state.force_full,
            full_scale,
        };
        let outcome = run_lpm_round(bpe, short2, &mut live_ids, state.tier, stage, ctx);
        if state.apply(outcome) {
            break;
        }
    }

    if !state.counts_fresh {
        scan_lpm::<false>(
            bpe,
            short2,
            &live_ids,
            state.tier,
            LpmSampleSource::Full(stage.train_samples),
        );
    }
    finalize_lpm_usage_and_prune(bpe, stage, full_scale)
}

fn finalize_lpm_usage_and_prune(
    bpe: &mut BpeWorkspace,
    stage: &LpmBpeStage<'_>,
    full_scale: f64,
) -> (Vec<usize>, Option<usize>) {
    assert_eq!(
        bpe.symbol_counts.len(),
        bpe.active.spans.len(),
        "final LPM pass populates one count per active phrase"
    );
    bpe.active.usage.clear();
    let mut final_tokens = 0usize;
    for &count in &bpe.symbol_counts {
        bpe.active.usage.push(u64::from(count));
        final_tokens += count as usize;
    }
    let (selected, pruned_hits) = prune_selected_symbols(
        &bpe.active,
        usize::from(stage.distinct_bytes),
        usize::from(stage.final_cap),
        full_scale,
        stage.width,
    );
    (selected, (!pruned_hits).then_some(final_tokens))
}

#[derive(Clone, Copy)]
struct RoundCtx {
    round: u8,
    rounds: u8,
    force_full: bool,
    full_scale: f64,
}

#[inline]
fn round_stop_outcome(visited_all: bool) -> RoundOutcome {
    if visited_all {
        RoundOutcome::DoneFresh
    } else {
        RoundOutcome::NeedFullSample
    }
}

fn run_lpm_round(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    live_ids: &mut Vec<u16>,
    tier: LpmMatcherTier,
    stage: &LpmBpeStage<'_>,
    ctx: RoundCtx,
) -> RoundOutcome {
    let final_cap = usize::from(stage.final_cap);
    let train_bytes = stage.train_bytes as usize;
    let round = usize::from(ctx.round);
    let rounds = usize::from(ctx.rounds);
    let geo_cap = if round < rounds {
        // `2x` geometric ramp (`64, 128, 256, 512, ...`): Round 0 only merges 1B+1B pairs, so
        // capping early rounds prevents cross-word / cross-UTF-8 boundary bigrams from fragmenting
        // multi-byte UTF-8 characters and natural-language words before 3..=16B phrases form.
        64usize << round.min(10)
    } else {
        final_cap
    };
    let round_budget = if ctx.force_full || round + 1 >= rounds {
        train_bytes
    } else {
        let k_round = (live_ids.len() + geo_cap).min(final_cap);
        (BYTES_PER_SLOT * k_round)
            .max(PROGRESSIVE_MIN_BYTES)
            .min(train_bytes)
    };
    let (visited_bytes, visited_all) = scan_lpm::<true>(
        bpe,
        short2,
        live_ids,
        tier,
        LpmSampleSource::Budget(stage.train_samples, train_bytes, round_budget),
    );
    let round_scale = if visited_all {
        ctx.full_scale
    } else {
        (stage.projected_raw as f64) / (visited_bytes as f64)
    };
    let active_syms = count_active_live(bpe, live_ids, round_scale, stage.width);
    let rem_slots = final_cap.saturating_sub(active_syms);
    // Stop U12 refill rounds once the table is within 3% (`final_cap / 32`) of full so we don't
    // spend an extra full `PhraseIndex` scan chasing a few dozen low-gain tail phrases. Keep
    // refilling U8 down to `rem_slots == 0` since every slot matters on a 256-entry table.
    if rem_slots == 0
        || (stage.width == SymbolWidth::U12 && round >= rounds && rem_slots <= final_cap / 32)
    {
        return round_stop_outcome(visited_all);
    }
    let add_budget = if round < rounds {
        rem_slots.div_ceil(rounds - round).min(geo_cap)
    } else {
        rem_slots
    };
    prune_live_ids(
        bpe,
        live_ids,
        add_budget,
        round_scale,
        visited_all,
        stage.width,
    );
    if bpe.pairs.collect_candidates(
        &bpe.active_lens,
        add_budget,
        stage.width.code_bytes(),
        round_scale,
    ) == 0
    {
        return round_stop_outcome(visited_all);
    }
    let (added, max_added_len) = materialize_lpm_phrases(bpe, live_ids, add_budget);
    if added == 0 {
        return round_stop_outcome(visited_all);
    }
    RoundOutcome::Added { max_added_len }
}

/// Statically-dispatched row stream fed to [`scan_lpm`].
#[derive(Clone, Copy)]
enum LpmSampleSource<'a> {
    Budget(&'a [&'a [u8]], usize, usize),
    Full(&'a [&'a [u8]]),
}

impl LpmSampleSource<'_> {
    #[inline(always)]
    fn for_each_row(self, mut visit: impl FnMut(&[u8])) -> (usize, bool) {
        match self {
            Self::Budget(samples, total_bytes, budget) => {
                for_each_strided_budget(samples, total_bytes, budget, visit)
            }
            Self::Full(samples) => {
                for &row in samples {
                    visit(row);
                }
                (0, true)
            }
        }
    }
}

/// Greedy LPM matcher for rows when all live phrases have length `1..=2`, checking `short2_lut`
/// before falling back to `single`.
#[inline(always)]
fn for_each_short2_match(
    row: &[u8],
    single: &[u16; 256],
    short2_lut: &[u16; 65_536],
    mut on_token: impl FnMut(u16),
) {
    let mut pos = 0usize;
    while pos < row.len() {
        let (tok, step) = if pos + 1 < row.len() {
            let key = usize::from(row[pos]) | (usize::from(row[pos + 1]) << 8);
            let pair_code = short2_lut[key];
            if pair_code != u16::MAX {
                (pair_code, 2usize)
            } else {
                (single[usize::from(row[pos])], 1usize)
            }
        } else {
            (single[usize::from(row[pos])], 1usize)
        };
        on_token(tok);
        pos += step;
    }
}

/// Single 3-tier LPM scanner shared between per-round pair counting (`COUNT_PAIRS = true`) and
/// final usage refresh (`COUNT_PAIRS = false`), keeping the tier branch hoisted outside the row
/// loop with 100% static dispatch.
fn scan_lpm<const COUNT_PAIRS: bool>(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    live_ids: &[u16],
    tier: LpmMatcherTier,
    source: LpmSampleSource<'_>,
) -> (usize, bool) {
    let cur_syms = bpe.active.spans.len();
    if COUNT_PAIRS {
        bpe.reset_round_tables(cur_syms);
    } else {
        bpe.symbol_counts.clear();
        bpe.symbol_counts.resize(cur_syms, 0);
    }

    match tier {
        LpmMatcherTier::Singles => {
            let single = &bpe.loaded_single;
            let counts = &mut bpe.symbol_counts;
            let pairs = &mut bpe.pairs;
            source.for_each_row(|row| {
                let mut prev = TOKEN_SENTINEL;
                for &byte in row {
                    let tok = single[usize::from(byte)];
                    counts[usize::from(tok)] += 1;
                    if COUNT_PAIRS {
                        if prev != TOKEN_SENTINEL {
                            pairs.inc(prev, tok);
                        }
                        prev = tok;
                    }
                }
            })
        }
        LpmMatcherTier::UpToPairs => {
            bpe.load_live_short2(short2, live_ids);
            let single = &bpe.loaded_single;
            let short2_lut = short2.lut();
            let counts = &mut bpe.symbol_counts;
            let pairs = &mut bpe.pairs;
            source.for_each_row(|row| {
                let mut prev = TOKEN_SENTINEL;
                for_each_short2_match(row, single, short2_lut, |tok| {
                    counts[usize::from(tok)] += 1;
                    if COUNT_PAIRS {
                        if prev != TOKEN_SENTINEL {
                            // Both tokens have length `<= 2`, so `len <= 4 <= PHRASE_LEN_MAX`.
                            pairs.inc(prev, tok);
                        }
                        prev = tok;
                    }
                });
            })
        }
        LpmMatcherTier::FullIndex => {
            bpe.rebuild_live_index(short2, live_ids);
            let index = &bpe.index;
            let table_bytes = bpe.active.bytes.as_slice();
            let single = &bpe.loaded_single;
            let short2_lut = short2.lut();
            let counts = &mut bpe.symbol_counts;
            let pairs = &mut bpe.pairs;
            let phrase_len_max = usize::from(PHRASE_LEN_MAX);
            source.for_each_row(|row| {
                let mut prev = TOKEN_SENTINEL;
                let mut prev_len = 0usize;
                index.for_each_match_with_len(row, table_bytes, single, short2_lut, |len, code| {
                    counts[usize::from(code)] += 1;
                    if COUNT_PAIRS {
                        if prev != TOKEN_SENTINEL && prev_len + len <= phrase_len_max {
                            pairs.inc(prev, code);
                        }
                        prev = code;
                        prev_len = len;
                    }
                });
            })
        }
    }
}

/// Count mandatory singles plus live multi-byte symbols that currently pass `multi_byte_net_gain`.
fn count_active_live(
    bpe: &BpeWorkspace,
    live_ids: &[u16],
    train_scale: f64,
    width: SymbolWidth,
) -> usize {
    let mut active_syms = 0usize;
    for &id in live_ids {
        let idx = usize::from(id);
        let len = usize::from(bpe.active_lens[idx]);
        if len == 1 {
            active_syms += 1;
            continue;
        }
        let hits = u64::from(bpe.symbol_counts[idx]);
        if hits > 0 && multi_byte_net_gain(hits, len, train_scale, width).is_some() {
            active_syms += 1;
        }
    }
    active_syms
}

/// Evict zero-hit dead stepping stones from `live_ids` (only after a full-sample scan so partial
/// early rounds never drop rare valid phrases), and if `live_ids.len() + add_budget` would still
/// exceed `SYMBOLS_MAX`, evict the weakest unprofitable multi-byte phrases so `PhraseIndex` stays
/// strictly within `SYMBOLS_MAX` entries.
fn prune_live_ids(
    bpe: &BpeWorkspace,
    live_ids: &mut Vec<u16>,
    add_budget: usize,
    train_scale: f64,
    evict_zero_hits: bool,
    width: SymbolWidth,
) {
    if evict_zero_hits {
        live_ids.retain(|&id| {
            let idx = usize::from(id);
            bpe.active_lens[idx] == 1 || bpe.symbol_counts[idx] > 0
        });
    }
    let max_keep = SYMBOLS_MAX.saturating_sub(add_budget);
    if live_ids.len() <= max_keep {
        return;
    }

    let excess = live_ids.len() - max_keep;
    let mut unprofitable: Vec<(u32, u16)> = live_ids
        .iter()
        .copied()
        .filter(|&id| {
            let idx = usize::from(id);
            let len = usize::from(bpe.active_lens[idx]);
            len > 1
                && multi_byte_net_gain(u64::from(bpe.symbol_counts[idx]), len, train_scale, width)
                    .is_none()
        })
        .map(|id| (bpe.symbol_counts[usize::from(id)], id))
        .collect();
    unprofitable.sort_unstable();
    let drop_count = excess.min(unprofitable.len());
    let mut drop_ids: Vec<u16> = unprofitable[..drop_count]
        .iter()
        .map(|&(_, id)| id)
        .collect();
    drop_ids.sort_unstable();
    live_ids.retain(|id| drop_ids.binary_search(id).is_err());
    assert!(
        live_ids.len() + add_budget <= SYMBOLS_MAX,
        "dropping unprofitable stepping stones leaves room for add_budget within SYMBOLS_MAX"
    );
}

/// Materialize up to `add_budget` new deduplicated phrases from `bpe.pairs.cands()` into
/// `bpe.active`, `bpe.active_lens`, and `live_ids`, returning `(added, max_added_len)`.
fn materialize_lpm_phrases(
    bpe: &mut BpeWorkspace,
    live_ids: &mut Vec<u16>,
    add_budget: usize,
) -> (usize, usize) {
    let cand_count = bpe.pairs.cands().len();
    let mut added = 0usize;
    let mut max_added_len = 0usize;
    for cand_idx in 0..cand_count {
        if added >= add_budget
            || bpe.active.spans.len() >= POOL_CAP
            || live_ids.len() >= SYMBOLS_MAX
        {
            break;
        }
        let key = bpe.pairs.cands()[cand_idx].1;
        let (new_id, merged_len, is_new) = bpe.materialize_pair(key);
        if is_new {
            live_ids.push(new_id);
            max_added_len = max_added_len.max(merged_len);
            added += 1;
        }
    }
    (added, max_added_len)
}
