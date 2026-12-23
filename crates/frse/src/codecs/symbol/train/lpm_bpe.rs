//! Deterministic geometric Longest-Prefix-Match BPE (`Geo-LPM-BPE`) trainer unified across
//! both `U8` (`<= 256` phrases) and `U12` (`257..=SYMBOLS_MAX` phrases) symbol dictionaries.

use super::super::index::Short2Scratch;
use super::super::{PHRASE_LEN_MAX, SYMBOLS_MAX, SymbolWidth};
use super::sample::for_each_strided_budget;
use super::workspace::{
    BYTES_PER_SLOT, BpeWorkspace, POOL_CAP, REFILL_ROUNDS_MAX, TOKEN_SENTINEL, multi_byte_net_gain,
    prune_selected_symbols,
};
use crate::util::narrow;

/// Minimum progressive sample budget for early geometric rounds (`64 KiB`).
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

/// Train a `U8` or `U12` symbol dictionary into `bpe.active` using geometric LPM-aligned BPE,
/// returning `(selected_symbol_indices, exact_final_tokens)`.
pub(super) fn run_lpm_bpe(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    stage: &LpmBpeStage<'_>,
) -> (Vec<usize>, Option<usize>) {
    let final_cap = usize::from(stage.final_cap);
    let distinct_bytes = usize::from(stage.distinct_bytes);
    assert!(
        final_cap <= SYMBOLS_MAX && final_cap >= distinct_bytes,
        "final_cap must fit SYMBOLS_MAX and cover all distinct_bytes"
    );

    bpe.seed_active_singles(stage.present, distinct_bytes);
    let mut live_ids: Vec<u16> = Vec::with_capacity(final_cap.clamp(256, SYMBOLS_MAX));
    live_ids.extend(0..narrow::<u16, _>(distinct_bytes));
    let (mut is_singles, mut force_full, mut counts_fresh) = (true, false, false);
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
        match run_lpm_round(
            bpe,
            short2,
            &mut live_ids,
            stage,
            round,
            (is_singles, force_full),
        ) {
            Some(true) => {
                is_singles = false;
                counts_fresh = false;
            }
            Some(false) => force_full = true,
            None => {
                counts_fresh = true;
                break;
            }
        }
    }

    if !counts_fresh {
        scan_lpm::<false>(bpe, short2, &live_ids, is_singles, stage, usize::MAX);
    }
    assert_eq!(
        bpe.symbol_counts.len(),
        bpe.active.spans.len(),
        "final LPM pass populates one count per active phrase"
    );
    let final_tokens: usize = bpe.symbol_counts.iter().map(|&c| c as usize).sum();
    let (selected, pruned_hits) = prune_selected_symbols(
        &bpe.active,
        &bpe.symbol_counts,
        distinct_bytes,
        final_cap,
        full_scale,
        stage.width,
    );
    (selected, (!pruned_hits).then_some(final_tokens))
}

/// Returns `Some(true)` if new phrases were added, `Some(false)` to retry with full sample,
/// or `None` when converged on the full sample with fresh `symbol_counts`.
fn run_lpm_round(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    live_ids: &mut Vec<u16>,
    stage: &LpmBpeStage<'_>,
    round: usize,
    (is_singles, force_full): (bool, bool),
) -> Option<bool> {
    let (final_cap, train_bytes, rounds) = (
        usize::from(stage.final_cap),
        stage.train_bytes as usize,
        usize::from(stage.rounds),
    );
    let geo_cap = if round < rounds {
        64usize << round.min(10)
    } else {
        final_cap
    };
    let round_budget = if force_full || round + 1 >= rounds {
        train_bytes
    } else {
        (BYTES_PER_SLOT * (live_ids.len() + geo_cap).min(final_cap))
            .max(PROGRESSIVE_MIN_BYTES)
            .min(train_bytes)
    };
    let (visited_bytes, visited_all) =
        scan_lpm::<true>(bpe, short2, live_ids, is_singles, stage, round_budget);
    let denom = if visited_all {
        train_bytes
    } else {
        visited_bytes
    } as f64;
    let round_scale = (stage.projected_raw as f64) / denom;
    let rem_slots =
        final_cap.saturating_sub(count_active_live(bpe, live_ids, round_scale, stage.width));
    if rem_slots == 0
        || (stage.width == SymbolWidth::U12 && round >= rounds && rem_slots <= final_cap / 32)
    {
        return (!visited_all).then_some(false);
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
    let cand_n = bpe.pairs.collect_candidates(
        &bpe.active_lens,
        add_budget,
        stage.width.code_bytes(),
        round_scale,
    );
    let added = materialize_lpm_phrases(bpe, live_ids, cand_n, add_budget);
    if added > 0 {
        Some(true)
    } else {
        (!visited_all).then_some(false)
    }
}

fn materialize_lpm_phrases(
    bpe: &mut BpeWorkspace,
    live_ids: &mut Vec<u16>,
    cand_n: usize,
    add_budget: usize,
) -> usize {
    let mut added = 0usize;
    for i in 0..cand_n {
        if added >= add_budget
            || bpe.active.spans.len() >= POOL_CAP
            || live_ids.len() >= SYMBOLS_MAX
        {
            break;
        }
        let (new_id, _, is_new) = bpe.materialize_pair(bpe.pairs.cands()[i].1);
        if is_new {
            live_ids.push(new_id);
            added += 1;
        }
    }
    added
}

fn scan_lpm<const COUNT_PAIRS: bool>(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    live_ids: &[u16],
    is_singles: bool,
    stage: &LpmBpeStage<'_>,
    budget: usize,
) -> (usize, bool) {
    let cur_syms = bpe.active.spans.len();
    if COUNT_PAIRS {
        bpe.reset_round_tables(cur_syms, live_ids.len());
    } else {
        bpe.symbol_counts.clear();
        bpe.symbol_counts.resize(cur_syms, 0);
    }
    let train_bytes = stage.train_bytes as usize;
    if is_singles {
        let (single, counts, pairs) = (&bpe.loaded_single, &mut bpe.symbol_counts, &mut bpe.pairs);
        for_each_strided_budget(stage.train_samples, train_bytes, budget, |row| {
            let Some((&first, rest)) = row.split_first() else {
                return;
            };
            let mut prev = single[usize::from(first)];
            counts[usize::from(prev)] += 1;
            for &byte in rest {
                let tok = single[usize::from(byte)];
                counts[usize::from(tok)] += 1;
                if COUNT_PAIRS {
                    pairs.inc(prev, tok);
                    prev = tok;
                }
            }
        })
    } else {
        bpe.rebuild_live_index(short2, live_ids);
        let (index, table_bytes) = (&bpe.index, bpe.active.bytes.as_slice());
        let (single, short2_lut) = (&bpe.loaded_single, short2.lut());
        let (counts, pairs) = (&mut bpe.symbol_counts, &mut bpe.pairs);
        let phrase_len_max = usize::from(PHRASE_LEN_MAX);
        for_each_strided_budget(stage.train_samples, train_bytes, budget, |row| {
            let (mut prev, mut prev_len) = (TOKEN_SENTINEL, 0usize);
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

fn count_active_live(
    bpe: &BpeWorkspace,
    live_ids: &[u16],
    train_scale: f64,
    width: SymbolWidth,
) -> usize {
    live_ids
        .iter()
        .filter(|&&id| {
            let idx = usize::from(id);
            let len = usize::from(bpe.active_lens[idx]);
            len == 1
                || (bpe.symbol_counts[idx] > 0
                    && multi_byte_net_gain(
                        u64::from(bpe.symbol_counts[idx]),
                        len,
                        train_scale,
                        width,
                    )
                    .is_some())
        })
        .count()
}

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
    let mut drop_ids: Vec<u16> = unprofitable[..excess.min(unprofitable.len())]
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
