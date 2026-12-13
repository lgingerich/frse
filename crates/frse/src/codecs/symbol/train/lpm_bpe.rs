//! Deterministic geometric Longest-Prefix-Match BPE (`Geo-LPM-BPE`) trainer for `U12` symbol
//! dictionaries (`257..=SYMBOLS_MAX` phrases).
//!
//! Unlike token-stream BPE (`TokBPE`), which merges into a frozen token buffer whose boundaries can
//! diverge from greedy longest-match encoding, `Geo-LPM-BPE` re-parses the training sample each
//! round with the exact [`PhraseIndex`] + [`Short2Scratch`] greedy matcher used at encode time.
//! A geometric per-round admission ramp (`64, 128, 256, ...`) prevents Round-0 bigrams from
//! flooding cross-word or cross-UTF-8 boundaries before longer `3..=16`-byte phrases form.

use super::super::index::Short2Scratch;
use super::super::{PHRASE_LEN_MAX, SYMBOLS_MAX};
use super::bpe::{
    BYTES_PER_SLOT, BpeWorkspace, POOL_CAP, REFILL_ROUNDS_MAX, TOKEN_SENTINEL, U12_CODE_BYTES,
    multi_byte_net_gain, prune_selected_symbols,
};
use super::sample::TrainingSplit;
use crate::util::bytes::fnv64_parts;
use crate::util::narrow;

/// Minimum progressive sample budget for early geometric `U12` rounds (`64 KiB`, `1/4` of the
/// `256 KiB` `U12` training cap so even flat 1,000-token binary vocabularies have `>= 4` expected
/// hits per token in Round 0).
const PROGRESSIVE_MIN_BYTES: usize = 64 * 1024;

/// Immutable per-stage parameters for `U12` [`run_lpm_bpe_u12`].
pub(super) struct LpmBpeStage<'a> {
    pub(super) split: &'a TrainingSplit<'a>,
    pub(super) present: [u64; 4],
    pub(super) distinct_bytes: u16,
    pub(super) final_cap: u16,
    pub(super) rounds: u8,
    pub(super) projected_raw: u64,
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

/// Train a `U12` symbol dictionary into `bpe.active` using geometric LPM-aligned BPE, returning
/// the selected symbol indices (`<= stage.final_cap`).
pub(super) fn run_lpm_bpe_u12(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    stage: &LpmBpeStage<'_>,
) -> Vec<usize> {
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

    bpe.pairs.prepare(true);
    bpe.loaded = None;
    let mut live_ids = seed_single_bytes(bpe, stage.present, distinct_bytes);
    let mut max_live_len = 1usize;
    let mut counts_fresh = false;
    let mut force_full = false;

    let full_scale = (stage.projected_raw as f64) / f64::from(stage.split.train_bytes);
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
            max_live_len,
            stage,
            RoundCtx {
                round: narrow(round),
                rounds: stage.rounds,
                force_full,
                full_scale,
            },
        ) {
            RoundOutcome::Added { max_added_len } => {
                max_live_len = max_live_len.max(max_added_len);
                counts_fresh = false;
            }
            RoundOutcome::NeedFullSample => {
                force_full = true;
            }
            RoundOutcome::DoneFresh => {
                counts_fresh = true;
                break;
            }
        }
    }

    if !counts_fresh {
        count_final_lpm_usage(bpe, short2, &live_ids, max_live_len, &stage.split.train);
    }
    assert_eq!(
        bpe.symbol_counts.len(),
        bpe.active.spans.len(),
        "final LPM pass populates one count per active phrase"
    );
    bpe.active.usage.clear();
    bpe.active
        .usage
        .extend(bpe.symbol_counts.iter().map(|&count| u64::from(count)));
    prune_selected_symbols(&bpe.active, distinct_bytes, final_cap, full_scale, true)
}

#[derive(Clone, Copy)]
struct RoundCtx {
    round: u8,
    rounds: u8,
    force_full: bool,
    full_scale: f64,
}

fn run_lpm_round(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    live_ids: &mut Vec<u16>,
    max_live_len: usize,
    stage: &LpmBpeStage<'_>,
    ctx: RoundCtx,
) -> RoundOutcome {
    let final_cap = usize::from(stage.final_cap);
    let train_bytes = stage.split.train_bytes as usize;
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
    let (visited_bytes, visited_all) = scan_round_pairs(
        bpe,
        short2,
        live_ids,
        max_live_len,
        stage.split,
        round_budget,
    );
    let round_scale = if visited_all {
        ctx.full_scale
    } else {
        (stage.projected_raw as f64) / (visited_bytes as f64)
    };
    let active_syms = count_active_live(bpe, live_ids, round_scale);
    let rem_slots = final_cap.saturating_sub(active_syms);
    // Stop refill rounds once the table is within 3% (`final_cap / 32`) of full so we don't spend
    // an extra full `PhraseIndex` scan to chase a few dozen low-gain tail phrases.
    if rem_slots == 0 || (round >= rounds && rem_slots <= final_cap / 32) {
        return if visited_all {
            RoundOutcome::DoneFresh
        } else {
            RoundOutcome::NeedFullSample
        };
    }
    let add_budget = if round < rounds {
        rem_slots.div_ceil(rounds - round).min(geo_cap)
    } else {
        rem_slots
    };
    prune_live_ids(bpe, live_ids, add_budget, round_scale, visited_all);
    if bpe
        .pairs
        .collect_candidates(&bpe.active_lens, add_budget, U12_CODE_BYTES, round_scale)
        == 0
    {
        return if visited_all {
            RoundOutcome::DoneFresh
        } else {
            RoundOutcome::NeedFullSample
        };
    }
    let (added, max_added_len) = materialize_lpm_phrases(bpe, live_ids, add_budget);
    if added == 0 {
        return if visited_all {
            RoundOutcome::DoneFresh
        } else {
            RoundOutcome::NeedFullSample
        };
    }
    RoundOutcome::Added { max_added_len }
}

/// Seed mandatory single-byte fallback phrases into `bpe.active`, `bpe.dedup`, and
/// `bpe.loaded_single`, returning their live symbol IDs (`0..distinct_bytes`).
fn seed_single_bytes(bpe: &mut BpeWorkspace, present: [u64; 4], distinct_bytes: usize) -> Vec<u16> {
    bpe.active.clear();
    bpe.active_lens.clear();
    bpe.dedup.clear();
    bpe.loaded_single.fill(TOKEN_SENTINEL);
    let mut live_ids = Vec::with_capacity(SYMBOLS_MAX);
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
            bpe.active_lens.push(1);
            bpe.loaded_single[usize::from(byte)] = id;
            live_ids.push(id);
        }
    }
    assert_eq!(
        bpe.active.spans.len(),
        distinct_bytes,
        "one single-byte phrase per present byte"
    );
    live_ids
}

/// Populate `short2` with every 2-byte phrase in `live_ids` (used in Round 1 when no `>= 3`-byte
/// phrases exist yet, avoiding a full `PhraseIndex` rebuild and `hash3` lookups).
fn load_live_short2(bpe: &BpeWorkspace, short2: &mut Short2Scratch, live_ids: &[u16]) {
    short2.clear();
    for &id in live_ids {
        let span = bpe.active.spans[usize::from(id)];
        if span.len() == 2 {
            let phrase = span.bytes(&bpe.active.bytes);
            let key = u16::from(phrase[0]) | (u16::from(phrase[1]) << 8);
            short2.insert(key, id);
        }
    }
}

/// Rebuild `bpe.index` + `short2` from `live_ids` (`live_ids.len() <= SYMBOLS_MAX`).
fn rebuild_live_index(bpe: &mut BpeWorkspace, short2: &mut Short2Scratch, live_ids: &[u16]) {
    bpe.index.rebuild_from_phrases(
        &mut bpe.index_build,
        Some(short2),
        live_ids.iter().map(|&id| {
            let span = bpe.active.spans[usize::from(id)];
            (id, narrow(span.offset()), span.bytes(&bpe.active.bytes))
        }),
        bpe.active.bytes.as_slice(),
    );
}

/// Parse up to `round_budget` unbiased bytes from `split.train` under the exact greedy LPM
/// dictionary `live_ids`, counting per-symbol hits and adjacent pair frequencies.
///
/// Returns `(bytes_visited, visited_all)`.
fn scan_round_pairs(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    live_ids: &[u16],
    max_live_len: usize,
    split: &TrainingSplit<'_>,
    round_budget: usize,
) -> (usize, bool) {
    let cur_syms = bpe.active.spans.len();
    bpe.reset_round_tables(cur_syms);

    if max_live_len == 1 {
        scan_round0_singles(bpe, split, round_budget)
    } else if max_live_len == 2 {
        load_live_short2(bpe, short2, live_ids);
        scan_round1_short2(bpe, short2, split, round_budget)
    } else {
        rebuild_live_index(bpe, short2, live_ids);
        scan_round_index(bpe, short2, split, round_budget)
    }
}

/// Round-0 fast path: all live phrases are 1-byte fallbacks, so LPM matching is a direct byte map.
fn scan_round0_singles(
    bpe: &mut BpeWorkspace,
    split: &TrainingSplit<'_>,
    round_budget: usize,
) -> (usize, bool) {
    let single = &bpe.loaded_single;
    let counts = &mut bpe.symbol_counts;
    let pairs = &mut bpe.pairs;
    split.for_each_train_budget(round_budget, |row| {
        let mut prev = TOKEN_SENTINEL;
        for &byte in row {
            let tok = single[usize::from(byte)];
            counts[usize::from(tok)] += 1;
            if prev != TOKEN_SENTINEL {
                pairs.inc(prev, tok);
            }
            prev = tok;
        }
    })
}

/// Round-1 fast path: all live phrases have length `1..=2`, so LPM matching only checks `short2`.
fn scan_round1_short2(
    bpe: &mut BpeWorkspace,
    short2: &Short2Scratch,
    split: &TrainingSplit<'_>,
    round_budget: usize,
) -> (usize, bool) {
    let single = &bpe.loaded_single;
    let short2_lut = short2.lut();
    let counts = &mut bpe.symbol_counts;
    let pairs = &mut bpe.pairs;
    split.for_each_train_budget(round_budget, |row| {
        let mut pos = 0usize;
        let mut prev = TOKEN_SENTINEL;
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
            counts[usize::from(tok)] += 1;
            if prev != TOKEN_SENTINEL {
                // Both tokens have length `<= 2`, so their concatenation is `<= 4 <= PHRASE_LEN_MAX`.
                pairs.inc(prev, tok);
            }
            prev = tok;
            pos += step;
        }
    })
}

/// General LPM pair-counting pass using the exact `PhraseIndex` + `short2` greedy matcher.
fn scan_round_index(
    bpe: &mut BpeWorkspace,
    short2: &Short2Scratch,
    split: &TrainingSplit<'_>,
    round_budget: usize,
) -> (usize, bool) {
    let index = &bpe.index;
    let table_bytes = bpe.active.bytes.as_slice();
    let single = &bpe.loaded_single;
    let short2_lut = short2.lut();
    let counts = &mut bpe.symbol_counts;
    let pairs = &mut bpe.pairs;
    let phrase_len_max = usize::from(PHRASE_LEN_MAX);

    split.for_each_train_budget(round_budget, |row| {
        let mut prev = TOKEN_SENTINEL;
        let mut prev_len = 0usize;
        index.for_each_match_with_len(row, table_bytes, single, short2_lut, |len, code| {
            counts[usize::from(code)] += 1;
            if prev != TOKEN_SENTINEL && prev_len + len <= phrase_len_max {
                pairs.inc(prev, code);
            }
            prev = code;
            prev_len = len;
        });
    })
}

/// Count mandatory singles plus live multi-byte symbols that currently pass `multi_byte_net_gain`.
fn count_active_live(bpe: &BpeWorkspace, live_ids: &[u16], train_scale: f64) -> usize {
    let mut active_syms = 0usize;
    for &id in live_ids {
        let idx = usize::from(id);
        let len = usize::from(bpe.active_lens[idx]);
        if len == 1 {
            active_syms += 1;
            continue;
        }
        let hits = u64::from(bpe.symbol_counts[idx]);
        if hits > 0 && multi_byte_net_gain(hits, len, train_scale, true).is_some() {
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
                && multi_byte_net_gain(u64::from(bpe.symbol_counts[idx]), len, train_scale, true)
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
    let mut tmp = [0u8; PHRASE_LEN_MAX as usize];
    for cand_idx in 0..cand_count {
        if added >= add_budget
            || bpe.active.spans.len() >= POOL_CAP
            || live_ids.len() >= SYMBOLS_MAX
        {
            break;
        }
        let key = bpe.pairs.cands()[cand_idx].1;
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
        if is_new {
            bpe.active_lens.push(narrow(merged_len));
            live_ids.push(new_id);
            max_added_len = max_added_len.max(merged_len);
            added += 1;
        }
    }
    (added, max_added_len)
}

/// Final exact LPM usage count pass over `samples` (called only when the last round added new
/// phrases so `bpe.symbol_counts` needs refreshing before pruning).
fn count_final_lpm_usage(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    live_ids: &[u16],
    max_live_len: usize,
    samples: &[&[u8]],
) {
    let cur_syms = bpe.active.spans.len();
    bpe.symbol_counts.clear();
    bpe.symbol_counts.resize(cur_syms, 0);

    if max_live_len == 1 {
        let single = &bpe.loaded_single;
        for &row in samples {
            for &byte in row {
                bpe.symbol_counts[usize::from(single[usize::from(byte)])] += 1;
            }
        }
    } else if max_live_len == 2 {
        load_live_short2(bpe, short2, live_ids);
        let single = &bpe.loaded_single;
        let short2_lut = short2.lut();
        for &row in samples {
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
                bpe.symbol_counts[usize::from(tok)] += 1;
                pos += step;
            }
        }
    } else {
        rebuild_live_index(bpe, short2, live_ids);
        let index = &bpe.index;
        let table_bytes = bpe.active.bytes.as_slice();
        let single = &bpe.loaded_single;
        let short2_lut = short2.lut();
        let counts = &mut bpe.symbol_counts;
        for &row in samples {
            index.for_each_match(row, table_bytes, single, short2_lut, |code| {
                counts[usize::from(code)] += 1;
            });
        }
    }
}
