//! Deterministic symbol dictionary trainer (unified `U8`/`U12` `Geo-LPM-BPE` + Token-0
//! `LongPrefix`) and caller-owned [`EncodeScratch`] workspace.

mod long_prefix;
mod lpm_bpe;
mod sample;
mod workspace;

use std::sync::Arc;

pub(crate) use long_prefix::{
    LONG_PREFIX_CAP_U8, LONG_PREFIX_CAP_U12, LongPrefixSavingsEstimate, estimate_sample_savings,
};
use long_prefix::{
    LONG_PREFIX_NET_SAVINGS_MIN_BYTES, LONG_PREFIX_NET_SAVINGS_MIN_RATIO, MinedCandidates,
    long_prefix_min_hits, strip_train_samples, validation_prune,
};
use lpm_bpe::{LpmBpeStage, run_lpm_bpe};
use sample::{
    ByteScan, TrainingSplit, collect_training_and_validation_samples, scan_present_bytes,
};
use workspace::{BYTES_PER_SLOT, BpeWorkspace};

use super::encode::SymbolEncoder;
use super::index::Short2Scratch;
use super::{
    LONG_PREFIX_LEN_MAX, PHRASE_LEN_MAX, SymbolTable, SymbolWidth, U12_META_LEN_SHIFT,
    symbol_table_capacity, u12_bytes_capacity,
};
use crate::config::CodecConfig;
use crate::util::bytes::PrefixHashMatcher;
use crate::util::input::RowSource;
use crate::util::sample::golden_coprime_step;
use crate::util::{f64_to_usize, narrow, u64_to_usize};

const MIN_SAMPLE_BUDGET: usize = 4096;
/// Exact bigram sample size for the 8 KiB L1d incompressible-binary fast-reject.
const INCOMPRESSIBLE_BIGRAMS_TARGET: usize = 16_384;
const INCOMPRESSIBLE_H0_MIN: f64 = 7.85;
const INCOMPRESSIBLE_DISTINCT_BIGRAMS_MIN: usize = 14_100;
const _: () = assert!(PHRASE_LEN_MAX as u64 == 16);

/// Caller-owned reusable encoder scratch holding [`BpeWorkspace`] and [`Short2Scratch`].
#[derive(Debug, Default)]
pub(crate) struct EncodeScratch {
    bpe: Option<Box<BpeWorkspace>>,
    short2: Option<Box<Short2Scratch>>,
}

impl EncodeScratch {
    #[inline]
    fn bpe_and_short2_mut(&mut self) -> (&mut BpeWorkspace, &mut Short2Scratch) {
        (
            self.bpe
                .get_or_insert_with(|| Box::new(BpeWorkspace::new())),
            self.short2
                .get_or_insert_with(|| Box::new(Short2Scratch::new())),
        )
    }

    #[inline]
    pub(crate) fn short2_mut(&mut self) -> &mut Short2Scratch {
        self.short2
            .get_or_insert_with(|| Box::new(Short2Scratch::new()))
    }
}

#[inline]
const fn bpe_rounds_for(train_rounds: u8) -> u8 {
    match train_rounds {
        0 => 0,
        1 => 3,
        2 => 5,
        3 => 8,
        4 => 10,
        _ => 12,
    }
}

#[inline]
fn stage_sample_budget(final_cap: usize, scanned_raw: usize) -> usize {
    (BYTES_PER_SLOT * final_cap)
        .min(scanned_raw)
        .max(MIN_SAMPLE_BUDGET.min(scanned_raw))
}

#[inline]
const fn u12_wire_floor(
    total_raw_bytes: u64,
    valid_nonempty: u64,
    distinct_bytes: usize,
    mine_long_prefixes: bool,
) -> u64 {
    let min_tokens = if mine_long_prefixes {
        let rem = total_raw_bytes
            .saturating_sub(valid_nonempty.saturating_mul(LONG_PREFIX_LEN_MAX as u64));
        valid_nonempty + rem.div_ceil(PHRASE_LEN_MAX as u64)
    } else {
        let min_from_bytes = total_raw_bytes.div_ceil(PHRASE_LEN_MAX as u64);
        if valid_nonempty > min_from_bytes {
            valid_nonempty
        } else {
            min_from_bytes
        }
    };
    let d = distinct_bytes as u64;
    SymbolWidth::U12.payload_byte_len(min_tokens) + 4 + 2 * d + 3 * (257 - d)
}

#[inline]
const fn u12_beats_margin(u8_total: u64, u12_total: u64, margin_percent: usize) -> bool {
    (u8_total as u128) * 100 > (u12_total as u128) * (100 + margin_percent as u128)
}

impl SymbolTable {
    /// Train a zero-escape dictionary on full-block `rows` (called at most once per framed page).
    #[must_use]
    pub(crate) fn train<'a, 's>(
        rows: &dyn RowSource<'a>,
        config: &CodecConfig,
        mine_long_prefixes: bool,
        scratch: &'s mut EncodeScratch,
    ) -> (Arc<Self>, SymbolEncoder<'s>) {
        Self::train_impl(rows, 0, config, mine_long_prefixes, scratch)
    }

    #[cfg(test)]
    #[must_use]
    fn train_scaled<'a, 's>(
        rows: &dyn RowSource<'a>,
        target_raw_bytes: usize,
        config: &CodecConfig,
        mine_long_prefixes: bool,
        scratch: &'s mut EncodeScratch,
    ) -> (Arc<Self>, SymbolEncoder<'s>) {
        Self::train_impl(
            rows,
            target_raw_bytes as u64,
            config,
            mine_long_prefixes,
            scratch,
        )
    }

    fn train_impl<'a, 's>(
        rows: &dyn RowSource<'a>,
        target_raw_bytes: u64,
        config: &CodecConfig,
        mine_long_prefixes: bool,
        scratch: &'s mut EncodeScratch,
    ) -> (Arc<Self>, SymbolEncoder<'s>) {
        let scan = scan_present_bytes(rows);
        let symbol_table = if scan.rows_raw == 0 {
            if let Some(bpe) = scratch.bpe.as_deref_mut() {
                bpe.clear_index();
            }
            Arc::new(Self::empty())
        } else {
            let schedule = build_schedule(&scan, target_raw_bytes, config, mine_long_prefixes);
            let (bpe, short2) = scratch.bpe_and_short2_mut();
            struct ClearShort2<'a>(&'a mut Short2Scratch);
            impl Drop for ClearShort2<'_> {
                fn drop(&mut self) {
                    self.0.clear();
                }
            }
            let guard = ClearShort2(short2);
            let (use_u8_stash, width) =
                train_and_select_winner(bpe, guard.0, rows, &scan, schedule);
            let symbol_table = materialize_winner(bpe, use_u8_stash, width);
            assert!(
                usize::from(symbol_table.body_count()) >= usize::from(schedule.distinct_bytes),
                "every present byte keeps its single-byte fallback, so encoding needs no escapes"
            );
            symbol_table
        };
        let (bpe, short2) = scratch.bpe_and_short2_mut();
        let encoder = SymbolEncoder::from_prepared(Arc::clone(&symbol_table), &bpe.index, short2);
        (symbol_table, encoder)
    }
}

#[derive(Clone, Copy)]
struct StageSchedule {
    scanned_raw: u64,
    projected_raw: u64,
    projected_valid_nonempty: u64,
    u12_floor: u64,
    distinct_bytes: u16,
    symbols_max: u16,
    bpe_rounds: u8,
    margin_percent: u8,
    allow_u12: bool,
    mine_long_prefixes: bool,
}

fn build_schedule(
    scan: &ByteScan,
    target_raw_bytes: u64,
    config: &CodecConfig,
    mine_long_prefixes: bool,
) -> StageSchedule {
    let scanned_raw = scan.rows_raw;
    let projected_raw = target_raw_bytes.max(scanned_raw);
    let projected_valid_nonempty: u64 = if projected_raw == scanned_raw {
        scan.rows_valid_nonempty_heads
    } else {
        narrow(
            (u128::from(scan.rows_valid_nonempty_heads) * u128::from(projected_raw))
                / u128::from(scanned_raw),
        )
    };
    let distinct_bytes: usize = scan.present.iter().map(|w| w.count_ones() as usize).sum();
    let symbols_max = usize::from(config.symbols_max());
    let margin_percent = crate::config::U12_MARGIN_PERCENT;
    let u12_floor = u12_wire_floor(
        projected_raw,
        projected_valid_nonempty,
        distinct_bytes,
        mine_long_prefixes,
    );
    let u8_singles_wire = 4 + 2 * (distinct_bytes as u64) + projected_raw;
    let allow_u12 =
        symbols_max > 256 && u12_beats_margin(u8_singles_wire, u12_floor, margin_percent);
    StageSchedule {
        scanned_raw,
        projected_raw,
        projected_valid_nonempty,
        u12_floor,
        distinct_bytes: narrow(distinct_bytes),
        symbols_max: narrow(symbols_max),
        bpe_rounds: bpe_rounds_for(config.train_rounds()),
        margin_percent: narrow(margin_percent),
        allow_u12,
        mine_long_prefixes,
    }
}

/// 8 KiB L1d-resident exact bigram + unigram entropy check fast-rejecting incompressible binary.
fn is_incompressible_binary(samples: &[&[u8]]) -> bool {
    let n = samples.len();
    if n == 0 {
        return false;
    }
    let step = golden_coprime_step(n);
    let (mut bigram_bits, mut byte_counts) = ([0u64; 1024], [0u32; 256]);
    let (mut bigrams_seen, mut bytes_seen, mut distinct_bigrams, mut idx) = (0usize, 0, 0, 0);
    'outer: for _ in 0..n {
        let row = samples[idx];
        idx += step;
        if idx >= n {
            idx -= n;
        }
        let Some((&first, rest)) = row.split_first() else {
            continue;
        };
        if rest.is_empty() {
            continue;
        }
        let mut prev = first;
        byte_counts[usize::from(prev)] += 1;
        bytes_seen += 1;
        for &next in rest {
            byte_counts[usize::from(next)] += 1;
            bytes_seen += 1;
            let pair = (usize::from(prev) << 8) | usize::from(next);
            let bit = 1u64 << (pair & 63);
            let word = &mut bigram_bits[pair >> 6];
            if (*word & bit) == 0 {
                *word |= bit;
                distinct_bigrams += 1;
            }
            prev = next;
            bigrams_seen += 1;
            if bigrams_seen == INCOMPRESSIBLE_BIGRAMS_TARGET {
                break 'outer;
            }
        }
    }
    if bigrams_seen < INCOMPRESSIBLE_BIGRAMS_TARGET
        || distinct_bigrams <= INCOMPRESSIBLE_DISTINCT_BIGRAMS_MIN
    {
        return false;
    }
    let inv = 1.0 / (bytes_seen as f64);
    let h0: f64 = byte_counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = f64::from(c) * inv;
            -p * p.log2()
        })
        .sum();
    h0 > INCOMPRESSIBLE_H0_MIN
}

fn train_and_select_winner<'a>(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    rows: &dyn RowSource<'a>,
    scan: &ByteScan,
    schedule: StageSchedule,
) -> (bool, SymbolWidth) {
    let scanned_raw = u64_to_usize(schedule.scanned_raw);
    let projected_raw = u64_to_usize(schedule.projected_raw);
    if schedule.distinct_bytes == 256 {
        bpe.u8_stash.seed_singles(scan.present);
        if !schedule.allow_u12 {
            return (true, SymbolWidth::U8);
        }
        let budget = stage_sample_budget(usize::from(schedule.symbols_max), scanned_raw);
        let split =
            collect_training_and_validation_samples(rows, scan, projected_raw, budget, true);
        if is_incompressible_binary(&split.train.slices) {
            return (true, SymbolWidth::U8);
        }
        let mined = maybe_mine_long_prefixes(&split, schedule);
        let ctx = StageCtx {
            split: &split,
            present: scan.present,
            schedule,
            mined: mined.as_ref(),
        };
        return run_u12_and_select(bpe, short2, &ctx, None);
    }
    let u8_budget = stage_sample_budget(256, scanned_raw);
    let budget = if schedule.allow_u12 {
        stage_sample_budget(usize::from(schedule.symbols_max), scanned_raw).max(u8_budget)
    } else {
        u8_budget
    };
    let split = collect_training_and_validation_samples(
        rows,
        scan,
        projected_raw,
        budget,
        schedule.allow_u12 || schedule.mine_long_prefixes,
    );
    let mined = maybe_mine_long_prefixes(&split, schedule);
    let ctx = StageCtx {
        split: &split,
        present: scan.present,
        schedule,
        mined: mined.as_ref(),
    };
    let sub;
    let (u8_samples, u8_is_head, u8_bytes) = if schedule.allow_u12 {
        sub = split.sub_stride_train(u8_budget);
        (sub.0.as_slice(), sub.1.as_slice(), sub.2)
    } else {
        (
            split.train.slices.as_slice(),
            split.train.is_head.as_slice(),
            split.train.bytes,
        )
    };
    let (u8_gate_est, u8_eval_est) =
        run_u8_stage(bpe, short2, (u8_samples, u8_is_head, u8_bytes), &ctx);
    if !schedule.allow_u12
        || !u12_beats_margin(
            u8_gate_est,
            schedule.u12_floor,
            usize::from(schedule.margin_percent),
        )
    {
        return (true, SymbolWidth::U8);
    }
    run_u12_and_select(bpe, short2, &ctx, u8_eval_est)
}

fn maybe_mine_long_prefixes<'a>(
    split: &TrainingSplit<'a>,
    schedule: StageSchedule,
) -> Option<MinedCandidates<'a>> {
    if !schedule.mine_long_prefixes || split.train.heads.is_empty() {
        return None;
    }
    let min_hits = long_prefix_min_hits(split.train.heads.len());
    let mined = MinedCandidates::mine(&split.train.heads, split.source_row_count, min_hits);
    (!mined.is_empty()).then_some(mined)
}

#[inline]
fn heads_scale(head_count: usize, schedule: StageSchedule) -> f64 {
    if head_count == 0 {
        1.0
    } else {
        ((schedule.projected_valid_nonempty as f64) / (head_count as f64)).max(1.0)
    }
}

#[inline]
fn wire_estimate(table_wire: usize, width: SymbolWidth, tokens: usize, scale: f64) -> u64 {
    let payload_bytes = width.payload_byte_len(tokens as u64);
    (table_wire as u64) + f64_to_usize((payload_bytes as f64) * scale) as u64
}

fn prune_and_attach_long_prefixes<'a>(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    use_u8_stash: bool,
    candidates: &[&'a [u8]],
    split: &TrainingSplit<'a>,
    schedule: StageSchedule,
) -> Option<usize> {
    let width = if use_u8_stash {
        SymbolWidth::U8
    } else {
        SymbolWidth::U12
    };
    let eval_heads = if !split.val.heads.is_empty() {
        split.val.heads.as_slice()
    } else {
        split.train.heads.as_slice()
    };
    bpe.load_table(use_u8_stash, short2);
    let lut = short2.lut();
    let (surviving, net_savings) = validation_prune(
        candidates,
        eval_heads,
        heads_scale(eval_heads.len(), schedule),
        width.code_bytes(),
        |p| bpe.count_body_tokens(use_u8_stash, lut, p),
    );
    let mut kept_eval_tokens = None;
    if !surviving.is_empty() && net_savings >= LONG_PREFIX_NET_SAVINGS_MIN_BYTES {
        let (eval_samples, eval_is_head, eval_scale, _) =
            split.eval_samples(u64_to_usize(schedule.projected_raw));
        let lp = PrefixHashMatcher::from_slices(&surviving);
        let eval_tokens: usize = eval_samples
            .iter()
            .zip(eval_is_head)
            .map(|(&row, &is_head)| {
                let (lp_tok, body) =
                    match is_head.then(|| lp.match_slices(row, &surviving)).flatten() {
                        Some((plen, _)) => (1usize, &row[plen..]),
                        None => (0usize, row),
                    };
                lp_tok + bpe.count_body_tokens(use_u8_stash, lut, body)
            })
            .sum();
        let lp_table_bytes =
            size_of::<u16>() + surviving.iter().map(|p| 1 + p.len()).sum::<usize>();
        let est_sym_wire = (bpe.table(use_u8_stash).wire_len() + lp_table_bytes) as f64
            + (width.payload_byte_len(eval_tokens as u64) as f64) * eval_scale;
        if net_savings >= est_sym_wire * LONG_PREFIX_NET_SAVINGS_MIN_RATIO {
            kept_eval_tokens = Some(eval_tokens);
        }
    }
    bpe.table_mut(use_u8_stash)
        .set_long_prefixes(if kept_eval_tokens.is_some() {
            &surviving
        } else {
            &[]
        });
    kept_eval_tokens
}

struct StageCtx<'a> {
    split: &'a TrainingSplit<'a>,
    present: [u64; 4],
    schedule: StageSchedule,
    mined: Option<&'a MinedCandidates<'a>>,
}

/// Unified `LongPrefix` select -> strip -> `Geo-LPM-BPE` -> finalize -> validation-prune driver.
/// Returns `(eval_tokens_opt, unstripped_train_tokens_opt)`.
fn train_slot_stage<'a>(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    use_u8_stash: bool,
    (train_samples, train_is_head, train_bytes): (&[&'a [u8]], &[bool], u32),
    ctx: &StageCtx<'a>,
) -> (Option<usize>, Option<usize>) {
    let (width, slot_cap, lp_cap) = if use_u8_stash {
        (SymbolWidth::U8, 256usize, LONG_PREFIX_CAP_U8)
    } else {
        (
            SymbolWidth::U12,
            usize::from(ctx.schedule.symbols_max),
            LONG_PREFIX_CAP_U12,
        )
    };
    let max_lp = lp_cap.min(slot_cap.saturating_sub(usize::from(ctx.schedule.distinct_bytes)));
    let cands = match ctx.mined {
        Some(m) if max_lp > 0 && !ctx.split.train.heads.is_empty() => m.select(
            max_lp,
            heads_scale(ctx.split.train.heads.len(), ctx.schedule),
            ctx.schedule.projected_raw > ctx.schedule.scanned_raw,
            width.code_bytes(),
        ),
        _ => Vec::new(),
    };
    let stripped =
        (!cands.is_empty()).then(|| strip_train_samples(train_samples, train_is_head, &cands));
    let body_cap: u16 = narrow(slot_cap - cands.len());
    let train_tokens = if matches!(stripped, Some((_, 0))) {
        if use_u8_stash {
            bpe.u8_stash.seed_singles(ctx.present);
        } else {
            bpe.seed_active_singles(ctx.present, usize::from(ctx.schedule.distinct_bytes));
        }
        None
    } else {
        let (samples, bytes, projected_raw) = match stripped.as_ref() {
            None => (train_samples, train_bytes, ctx.schedule.projected_raw),
            Some((rows, b)) => (
                rows.as_slice(),
                narrow(*b),
                narrow(
                    ((u128::from(ctx.schedule.projected_raw) * (*b as u128))
                        / u128::from(train_bytes))
                    .max(*b as u128),
                ),
            ),
        };
        let stage = LpmBpeStage {
            train_samples: samples,
            train_bytes: bytes,
            present: ctx.present,
            distinct_bytes: ctx.schedule.distinct_bytes,
            final_cap: body_cap,
            rounds: ctx.schedule.bpe_rounds,
            projected_raw,
            width,
        };
        let (mut selected, exact_train_tokens) = run_lpm_bpe(bpe, short2, &stage);
        if use_u8_stash {
            bpe.u8_stash.copy_selected_from(&bpe.active, &selected);
        } else {
            selected.sort_unstable();
            bpe.active.compact_sorted(&selected);
        }
        exact_train_tokens
    };
    if cands.is_empty() {
        return (None, train_tokens);
    }
    let eval_toks =
        prune_and_attach_long_prefixes(bpe, short2, use_u8_stash, &cands, ctx.split, ctx.schedule);
    (eval_toks, None)
}

fn evaluate_candidate(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    use_u8_stash: bool,
    width: SymbolWidth,
    (eval_samples, eval_is_head, eval_scale): (&[&[u8]], &[bool], f64),
) -> u64 {
    let eval_tokens = bpe.count_samples(use_u8_stash, short2, eval_samples, eval_is_head);
    wire_estimate(
        bpe.table(use_u8_stash).wire_len(),
        width,
        eval_tokens,
        eval_scale,
    )
}

fn run_u8_stage<'a>(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    train: (&[&'a [u8]], &[bool], u32),
    ctx: &StageCtx<'a>,
) -> (u64, Option<u64>) {
    let (eval_toks, train_toks) = train_slot_stage(bpe, short2, true, train, ctx);
    assert!(
        bpe.u8_stash.total_symbol_count() <= 256,
        "U8 body + surviving LongPrefix count must fit in 256"
    );
    if let Some(toks) = eval_toks {
        let (_, _, eval_scale, _) = ctx
            .split
            .eval_samples(u64_to_usize(ctx.schedule.projected_raw));
        let est = wire_estimate(bpe.u8_stash.wire_len(), SymbolWidth::U8, toks, eval_scale);
        (est, Some(est))
    } else if let Some(toks) = train_toks {
        let scale = (ctx.schedule.projected_raw as f64) / f64::from(train.2);
        (
            wire_estimate(bpe.u8_stash.wire_len(), SymbolWidth::U8, toks, scale),
            None,
        )
    } else if !ctx.schedule.allow_u12 {
        (0, None)
    } else {
        let (es, eh, esc, _) = ctx
            .split
            .eval_samples(u64_to_usize(ctx.schedule.projected_raw));
        let est = evaluate_candidate(bpe, short2, true, SymbolWidth::U8, (es, eh, esc));
        (est, Some(est))
    }
}

fn run_u12_and_select<'a>(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    ctx: &StageCtx<'a>,
    u8_eval_est: Option<u64>,
) -> (bool, SymbolWidth) {
    let (eval_samples, eval_is_head, eval_scale, _) = ctx
        .split
        .eval_samples(u64_to_usize(ctx.schedule.projected_raw));
    let eval = (eval_samples, eval_is_head, eval_scale);
    let u8_total_est = if let Some(est) = u8_eval_est {
        est
    } else if ctx.schedule.distinct_bytes == 256 {
        let eval_bytes: usize = eval_samples.iter().map(|r| r.len()).sum();
        wire_estimate(
            bpe.u8_stash.wire_len(),
            SymbolWidth::U8,
            eval_bytes,
            eval_scale,
        )
    } else {
        evaluate_candidate(bpe, short2, true, SymbolWidth::U8, eval)
    };
    let train = (
        ctx.split.train.slices.as_slice(),
        ctx.split.train.is_head.as_slice(),
        ctx.split.train.bytes,
    );
    let (eval_toks, _) = train_slot_stage(bpe, short2, false, train, ctx);
    let active_fits_u8 = bpe.active.total_symbol_count() <= 256;
    let active_width = if active_fits_u8 {
        SymbolWidth::U8
    } else {
        SymbolWidth::U12
    };
    let active_total_est = match eval_toks {
        Some(toks) => wire_estimate(bpe.active.wire_len(), active_width, toks, eval_scale),
        None => evaluate_candidate(bpe, short2, false, active_width, eval),
    };
    if active_fits_u8 {
        if active_total_est < u8_total_est {
            (false, SymbolWidth::U8)
        } else {
            (true, SymbolWidth::U8)
        }
    } else if u12_beats_margin(
        u8_total_est,
        active_total_est,
        usize::from(ctx.schedule.margin_percent),
    ) {
        (false, SymbolWidth::U12)
    } else {
        (true, SymbolWidth::U8)
    }
}

fn sort_long_prefixes_lex(lp_offsets: &[u32], lp_bytes: &[u8]) -> (Vec<u32>, Vec<u8>) {
    if lp_offsets.len() <= 2 {
        return (lp_offsets.to_vec(), lp_bytes.to_vec());
    }
    let lp_count = lp_offsets.len() - 1;
    let mut order: Vec<usize> = (0..lp_count).collect();
    order.sort_unstable_by(|&a, &b| {
        lp_bytes[lp_offsets[a] as usize..lp_offsets[a + 1] as usize]
            .cmp(&lp_bytes[lp_offsets[b] as usize..lp_offsets[b + 1] as usize])
    });
    let (mut offs, mut bytes) = (
        Vec::with_capacity(lp_count + 1),
        Vec::with_capacity(lp_bytes.len()),
    );
    offs.push(0u32);
    for i in order {
        bytes.extend_from_slice(&lp_bytes[lp_offsets[i] as usize..lp_offsets[i + 1] as usize]);
        offs.push(narrow(bytes.len()));
    }
    (offs, bytes)
}

fn materialize_winner(
    bpe: &mut BpeWorkspace,
    use_u8_stash: bool,
    width: SymbolWidth,
) -> Arc<SymbolTable> {
    let table = bpe.table(use_u8_stash);
    let body_count = table.spans.len();
    if width == SymbolWidth::U8 {
        assert!(
            table.total_symbol_count() <= 256,
            "U8 symbol codes are one byte"
        );
    }
    let mut ordered: Vec<usize> = (0..body_count).collect();
    ordered.sort_unstable_by(|&a, &b| {
        table.spans[a]
            .bytes(&table.bytes)
            .cmp(table.spans[b].bytes(&table.bytes))
    });
    let cap = symbol_table_capacity(width, table.total_symbol_count());
    let mut len_max = 0u8;
    let lp = sort_long_prefixes_lex(&table.lp_offsets, &table.lp_bytes);
    let symbol_table = match width {
        SymbolWidth::U8 => {
            let (mut lens_pad, mut table16) = (vec![0u8; cap], vec![[0u8; 16]; cap]);
            for (id, &old) in ordered.iter().enumerate() {
                let span = table.spans[old];
                let l = span.len();
                lens_pad[id] = narrow(l);
                table16[id][..l].copy_from_slice(span.bytes(&table.bytes));
                len_max = len_max.max(lens_pad[id]);
            }
            Arc::new(SymbolTable::new_u8(
                lens_pad,
                table16,
                narrow(body_count),
                len_max,
                lp,
            ))
        }
        SymbolWidth::U12 => {
            let mut u12_meta = vec![0u32; cap];
            let mut u12_bytes = if cap == 0 {
                Vec::new()
            } else {
                vec![0u8; u12_bytes_capacity(cap)]
            };
            let mut off = 0usize;
            for (id, &old) in ordered.iter().enumerate() {
                let span = table.spans[old];
                let (l, l_u8) = (span.len(), narrow::<u8, _>(span.len()));
                u12_meta[id] = (u32::from(l_u8) << U12_META_LEN_SHIFT) | narrow::<u32, _>(off);
                u12_bytes[off..off + l].copy_from_slice(span.bytes(&table.bytes));
                off += l;
                len_max = len_max.max(l_u8);
            }
            Arc::new(SymbolTable::new_u12(
                u12_meta,
                u12_bytes,
                narrow(off),
                narrow(body_count),
                len_max,
                lp,
            ))
        }
    };
    symbol_table.assert_wire_rules();
    if len_max <= 2 {
        bpe.clear_index();
    } else {
        bpe.rebuild_index_for_table(&symbol_table);
    }
    symbol_table
}

#[cfg(test)]
mod tests;
