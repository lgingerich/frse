//! Zero-BPE 3-tier orthogonal algebraic planner for Stage 1 anchor framing (`WholeDictionary`,
//! `Delta16`, `Direct`), Tier-1 tail-filtered `Radix` fast paths, and `FLAG_RADIX_MULTI_PREFIX`
//! discovery, estimation, and emission.
//!
//! Runs in `< 50 µs` over [`AnchorSample`] without touching [`EncodeScratch`](crate::codecs::symbol::EncodeScratch)
//! or running any trial BPE:
//! - **Tier 0 (`WholeDictionary`):** Hard cardinality/byte/uniqueness gates followed by an
//!   algebraic wire comparison between recursive `WholeDictionary(MiniBlockIds + dict_page)` and
//!   post-`const_prefix` `Framed` pages.
//! - **Tier 1 (Prefix-Aware `Radix`):** Tail-alphabet-gated `CountingPforSink` pricing across
//!   `(const_prefix +) Direct`, `RadixMultiPrefix` (row-head LCP + repeated-outlier prefix
//!   discovery), and `Delta16 (+ const_prefix)`, emitting immediately when the winner clears the
//!   unified Shannon bigram + 8-gram entropy gate.
//! - **Tier 2 (`Delta16` vs `Direct`):** Algebraic comparison pairing exact post-`const_prefix`
//!   `Delta16` prefix savings against `< 50 µs` zero-BPE `LongPrefix` savings estimation, plus an
//!   exact wire-floor guard skipping `SymbolTable::train` on tiny blocks that cannot amortize it.

use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::HashMap;

use super::inspect::{AnchorSample, CHUNK_ROWS, record_chunk_majority};
use super::residual::{
    DeferredRadix, EmittedResidual, FastResidual, PrebuiltRadix, RadixBudget, RadixCountEstimate,
    RadixCountScale, emit_or_defer_radix_into, estimate_best_radix_count,
    estimate_best_radix_count_with_candidate, try_emit_deferred_radix_into,
};
use super::wire_cost::{
    self, COMPACT_ANCHOR_MIN_BYTES, FramedPrefixSpec, delta16_const_prefix_worthwhile,
    for_each_delta16_group_row_stripped, scale_bytes,
};
use crate::codecs::mini_block::MiniBlockIds;
use crate::codecs::radix::{PFOR_ROWS_DIVISOR, RadixSample};
use crate::codecs::symbol::{
    LONG_PREFIX_CAP_U8, LONG_PREFIX_CAP_U12, LongPrefixSavingsEstimate, PHRASE_LEN_MAX,
    estimate_sample_savings,
};
use crate::config::{
    CodecConfig, TRAINING_SAMPLE_CHUNK_BYTES_MAX, WHOLE_DICTIONARY_ANCHOR_BYTES_MAX,
    WHOLE_DICTIONARY_MAX_DISTINCT,
};
use crate::errors::FrseError;
use crate::page::layout::{
    AnchorMode, BuilderCheckpoint, DELTA16_GROUP_SIZE, ResidualMode, SLOT_AUX, WireBlockBuilder,
};
use crate::page::repr::RADIX_MULTI_PREFIX_MAX;
use crate::util::bytes::{BranchInterval, PrefixHashMatcher, mine_branch_intervals};
use crate::util::input::RowSource;
use crate::util::sample::golden_coprime_step;
use crate::util::{narrow, u64_to_usize};

/// Required algebraic wire ratio (`W_wd < W_framed * 0.96`) for `WholeDictionary` to outweigh
/// dictionary deduplication/sorting cost and decode indirection.
const WHOLE_DICT_WIN_FACTOR: f64 = 0.96;

/// Maximum evenly-strided 64-row sample chunks (`<= 512` rows) counted during Tier-1 `Radix`
/// `CountingPforSink` pricing, keeping Stage 1 strictly `O(1)`.
const TIER1_EVAL_CHUNKS_MAX: usize = 8;

/// Maximum sampled non-empty post-`const_prefix` body rows fed to
/// [`estimate_sample_savings`] during Tier-2 `Delta16` vs `Direct` planning (`< 50 µs`).
const TIER2_LP_HEADS_MAX: usize = 2_048;

/// Whether [`plan_block`] may select `WholeDictionary`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum WholeDictionaryCandidate {
    Included,
    /// `WholeDictionary` is excluded (recursive `dict_page` or mid-encode abort fallback).
    Excluded,
}

/// Zero-BPE wire estimate for a Tier-1 high-entropy `Radix` winner (`Direct`,
/// `const_prefix + Direct`, `RadixMultiPrefix`, or `Delta16`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Tier1RadixEstimate {
    pub(super) anchor_mode: AnchorMode,
    pub(super) residual_mode: ResidualMode,
    pub(super) prefix: FramedPrefixSpec,
    pub(super) has_exceptions: bool,
    /// Estimated section payload bytes excluding `[4] ROW_LENS`, header/dir, validity, and
    /// checksum (includes optional `CONST_PREFIX` / `AUX` + `RADIX_META` + `RESIDUALS` +
    /// optional `EXCEPTIONS`).
    pub(super) payload_and_aux_wire_bytes: u64,
}

/// Framed (non-`WholeDictionary`) execution plan chosen by Tier 1 / Tier 2 of [`plan_block`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FramedPlan {
    /// Tier 1 high-entropy `Radix` winner: emit directly at 500–1,000 MB/s without BPE.
    RadixFast(Tier1RadixEstimate),
    /// Tier 2 `Delta16` framed page (runs at most one `SymbolTable::train` unless `skip_symbol`).
    Delta16 { skip_symbol: bool },
    /// Tier 2 `Direct` framed page (runs at most one `SymbolTable::train` unless `skip_symbol`).
    Direct { skip_symbol: bool },
}

/// Pre-discovered Tier-1 fast-emit execution plan paired with [`FramedPlan::RadixFast`].
pub(super) enum PrebuiltRadixPlan<'a> {
    /// Plain `Direct + Radix` (no `const_prefix`, no `RadixMultiPrefix`).
    DirectPlain(PrebuiltRadix),
    /// `const_prefix + Direct + Radix` (reusable whenever `exact_cp.len() == expected_cp_len`).
    DirectConstPrefix {
        expected_cp_len: u32,
        radix: PrebuiltRadix,
    },
    /// `Direct + RadixMultiPrefix + Radix` carrying pre-discovered non-empty prefixes.
    DirectMultiPrefix { kept: Vec<&'a [u8]> },
    /// `Delta16 (+ const_prefix) + Radix`.
    Delta16 {
        expected_cp_len: u32,
        radix: PrebuiltRadix,
    },
}

/// Stage-1 block plan returned by [`plan_block`] (zero heap allocations, zero BPE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BlockPlan {
    /// Tier 0: Deduplicate rows into a recursive sorted `dict_page` + `MiniBlockIds`.
    /// On mid-encode budget abort, callers re-invoke [`plan_block`] with
    /// [`WholeDictionaryCandidate::Excluded`].
    WholeDictionary,
    /// Tier 1 / Tier 2 framed page.
    Framed(FramedPlan),
}

/// Run the zero-BPE 3-tier orthogonal algebraic planner over `sample`, also returning any
/// pre-discovered Tier-1 [`PrebuiltRadixPlan`] so emission skips redundant Radix discovery.
#[must_use]
pub(super) fn plan_block_for_encode<'a>(
    sample: &AnchorSample<'a>,
    config: &CodecConfig,
    whole_dictionary: WholeDictionaryCandidate,
    is_sorted_unique: bool,
) -> (BlockPlan, Option<PrebuiltRadixPlan<'a>>) {
    plan_block_scaled_impl(
        sample,
        sample.row_count(),
        sample.estimated_total_raw_bytes(),
        config,
        whole_dictionary,
        is_sorted_unique,
    )
}

/// Run the zero-BPE 3-tier orthogonal algebraic planner over `sample`.
#[must_use]
pub(super) fn plan_block(
    sample: &AnchorSample<'_>,
    config: &CodecConfig,
    whole_dictionary: WholeDictionaryCandidate,
) -> BlockPlan {
    plan_block_scaled(
        sample,
        sample.row_count(),
        sample.estimated_total_raw_bytes(),
        config,
        whole_dictionary,
        false,
    )
}

/// Zero-BPE 3-tier planner scaled to explicit `(target_row_count, target_raw_bytes)` (reused by
/// `estimate.rs` for scaled recursive `WholeDictionary` `dict_page` planning).
#[must_use]
pub(super) fn plan_block_scaled(
    sample: &AnchorSample<'_>,
    target_row_count: usize,
    target_raw_bytes: usize,
    config: &CodecConfig,
    whole_dictionary: WholeDictionaryCandidate,
    is_sorted_unique: bool,
) -> BlockPlan {
    plan_block_scaled_impl(
        sample,
        target_row_count,
        target_raw_bytes,
        config,
        whole_dictionary,
        is_sorted_unique,
    )
    .0
}

fn plan_block_scaled_impl<'a>(
    sample: &AnchorSample<'a>,
    target_row_count: usize,
    target_raw_bytes: usize,
    config: &CodecConfig,
    whole_dictionary: WholeDictionaryCandidate,
    is_sorted_unique: bool,
) -> (BlockPlan, Option<PrebuiltRadixPlan<'a>>) {
    if sample.sampled_valid_count == 0 || sample.sampled_bytes == 0 || target_raw_bytes == 0 {
        return (
            BlockPlan::Framed(FramedPlan::Direct { skip_symbol: false }),
            None,
        );
    }

    // Tier 0: Post-prefix algebraic WholeDictionary gate.
    if whole_dictionary == WholeDictionaryCandidate::Included
        && config.allow_whole_dictionary()
        && (config.force_whole_dictionary()
            || select_tier0_whole_dictionary(sample, config, target_row_count, target_raw_bytes))
    {
        return (BlockPlan::WholeDictionary, None);
    }

    // Tier 1: Tail-filtered prefix-aware Radix (`CountingPforSink`, zero BPE).
    let deferred_radix = if config.allow_radix() && sample.tail_admits_radix() {
        match plan_tier1_radix(
            sample,
            target_row_count,
            target_raw_bytes,
            config,
            is_sorted_unique,
        ) {
            Tier1Outcome::FastEmit(radix_fast, prebuilt) => {
                return (
                    BlockPlan::Framed(FramedPlan::RadixFast(radix_fast)),
                    Some(prebuilt),
                );
            }
            Tier1Outcome::Deferred(deferred) => deferred,
        }
    } else {
        Tier1Deferred::default()
    };

    // Tier 2: Algebraic `Delta16` vs `Direct` + exact wire-floor `skip_symbol` guard.
    (
        BlockPlan::Framed(plan_tier2_framed(
            sample,
            target_row_count,
            target_raw_bytes,
            deferred_radix,
            config,
            is_sorted_unique,
        )),
        None,
    )
}

// ================================================================================================
// Tier 0: Post-Prefix Algebraic WholeDictionary Gate
// ================================================================================================

/// Upper-bound compression factor (raw bytes per wire byte) from post-`const_prefix` unigram
/// alphabet size `|Sigma|` and Shannon entropy `H_0`:
/// - `H_0 > 7.2` bits/byte (random/encrypted/compressed binary): incompressible (`1.0x`).
/// - `H_0 > 5.5` bits/byte (Base64/ULID/high-entropy ASCII): `Radix64`/symbol ceiling (`1.5x`).
/// - `|Sigma| <= 16 && H_0 >= 2.8` (near-uniform decimal/hex IDs): bounded by Shannon's source
///   coding ceiling `8.0 / H_0` (`2.0x` on uniform hex `H_0 = 4.0`, `2.41x` on uniform decimal
///   `H_0 = 3.32`, capped at `2.5x`) so `Framed` cannot falsely claim `3.5x` on high-entropy
///   numeric/hex tails.
/// - `avg_body_len <= 20.0 && H_0 >= 4.0` (short high-entropy identifiers/usernames/handles):
///   `Symbol` phrases cannot span long multi-word contexts, so compression is bounded by
///   `(8.0 / H_0).clamp(1.5, 2.3)` instead of assuming `3.5x`.
/// - Otherwise (structured prose/URLs/JSON/logs with bigram/phrase redundancy): `Symbol + LongPrefix`
///   ceiling (`3.5x`).
#[inline]
fn tier0_compressibility_upper_bound(
    body_distinct_bytes: u32,
    body_entropy_bits: f64,
    avg_body_len: f64,
) -> f64 {
    if body_entropy_bits > 7.2 {
        1.0
    } else if body_entropy_bits > 5.5 {
        1.5
    } else if body_distinct_bytes <= 16 && body_entropy_bits >= 2.8 {
        (8.0 / body_entropy_bits).min(2.5)
    } else if avg_body_len <= 20.0 && body_entropy_bits >= 4.0 {
        (8.0 / body_entropy_bits).clamp(1.5, 2.3)
    } else {
        3.5
    }
}

/// Parameters for algebraic `dict_page` payload estimation (fixed-width fields only).
struct DictPayloadSpec {
    est_distinct_valid: u32,
    est_total_distinct: u32,
    est_unique_bytes: u64,
    cp_len: u32,
    c_upper: f64,
    allow_const_prefix: bool,
    allow_delta16: bool,
}

/// Estimate compressed payload bytes of `WholeDictionary`'s embedded sorted-unique `dict_page`
/// (excluding `dict_page` header/dir and `ROW_LENS`), pricing flat `Direct + Raw`, compressed
/// `(const_prefix +) Direct + Symbol`, and sorted `(const_prefix +) Delta16 + Symbol/Raw` without
/// running BPE.
fn estimate_dict_page_payload_algebraic(sample: &AnchorSample<'_>, spec: DictPayloadSpec) -> f64 {
    let est_unique_bytes = u64_to_usize(spec.est_unique_bytes);
    let flat = est_unique_bytes as f64;
    if est_unique_bytes < COMPACT_ANCHOR_MIN_BYTES {
        return flat;
    }
    let has_empty_unique = sample.unique_rows.iter().any(|r| r.is_empty());
    let sample_unique_nonempty = sample.unique_rows.len() - usize::from(has_empty_unique);
    let est_distinct_nonempty =
        (spec.est_distinct_valid as usize).saturating_sub(usize::from(has_empty_unique));
    let cp_len = spec.cp_len as usize;
    let dict_cp_len = if spec.allow_const_prefix
        && cp_len >= 2
        && est_distinct_nonempty.saturating_mul(cp_len) > 4 + cp_len
    {
        cp_len
    } else {
        0
    };
    let dict_cp_overhead = if dict_cp_len > 0 {
        (4 + dict_cp_len) as f64
    } else {
        0.0
    };
    let dict_body_bytes =
        est_unique_bytes.saturating_sub(est_distinct_nonempty.saturating_mul(dict_cp_len));
    let sample_body_bytes = (sample.unique_bytes as usize)
        .saturating_sub(sample_unique_nonempty.saturating_mul(dict_cp_len));
    let dict_body_f = dict_body_bytes as f64;
    let direct_comp = if dict_body_bytes == 0 {
        dict_cp_overhead
    } else {
        dict_cp_overhead
            + (dict_body_f / spec.c_upper)
                .max(est_distinct_nonempty as f64)
                .min(dict_body_f)
    };
    if !spec.allow_delta16 || sample.unique_rows.len() < 2 || sample_body_bytes == 0 {
        return flat.min(direct_comp);
    }

    let mut sorted_unique = sample.unique_rows.clone();
    sorted_unique.sort_unstable();
    let mut d16_stripped = 0usize;
    let mut d16_plens = Vec::with_capacity(sorted_unique.len());
    for group in sorted_unique.chunks(DELTA16_GROUP_SIZE) {
        for_each_delta16_group_row_stripped(
            group.len(),
            dict_cp_len,
            |i| Some(group[i]),
            |_, _, plen| {
                d16_plens.push(narrow(plen));
                d16_stripped += plen;
            },
        );
    }
    if d16_stripped == 0 {
        return flat.min(direct_comp);
    }
    let sample_suffix_bytes = sample_body_bytes.saturating_sub(d16_stripped);
    let est_dict_delta16_bytes =
        dict_body_f * (sample_suffix_bytes as f64) / (sample_body_bytes as f64);
    let dict_d16_plen_wire = wire_cost::estimate_indexed_packed_u32_slice_scaled(
        &d16_plens,
        spec.est_total_distinct as usize,
    );
    let d16_res_est = (est_dict_delta16_bytes / spec.c_upper)
        .max(est_distinct_nonempty as f64)
        .min(est_dict_delta16_bytes);
    let d16_comp = dict_cp_overhead + 4.0 + (dict_d16_plen_wire as f64) + d16_res_est;
    flat.min(direct_comp).min(d16_comp)
}

/// Shared post-`const_prefix` body volume and non-empty row counts used by Tier 0 and Tier 2.
#[derive(Clone, Copy)]
struct PostCpBody {
    cp_len: u32,
    body_bytes: u64,
    est_nonempty_body_rows: u32,
}

impl PostCpBody {
    #[inline]
    fn compute(sample: &AnchorSample<'_>, target_raw_bytes: usize, config: &CodecConfig) -> Self {
        let cp_len = if config.allow_const_prefix() {
            sample.standard_cp_len as usize
        } else {
            0
        };
        let est_nonempty_rows = sample.estimated_nonempty_rows();
        let (body_bytes, est_nonempty_body_rows) = if cp_len > 0 {
            (
                target_raw_bytes.saturating_sub(est_nonempty_rows.saturating_mul(cp_len)),
                sample.estimated_nonempty_body_rows(),
            )
        } else {
            (target_raw_bytes, est_nonempty_rows)
        };
        Self {
            cp_len: narrow(cp_len),
            body_bytes: body_bytes as u64,
            est_nonempty_body_rows: narrow(est_nonempty_body_rows),
        }
    }
}

/// Algebraic lower-bound wire cost of the best post-`const_prefix` `Framed` page (`Direct + Raw`,
/// `Direct + Symbol`, `Delta16 + Raw`, or `Delta16 + Symbol`) for Tier-0 comparison against
/// `WholeDictionary`.
fn estimate_framed_algebraic_floor(
    sample: &AnchorSample<'_>,
    config: &CodecConfig,
    target_row_count: usize,
    body: PostCpBody,
    c_upper: f64,
) -> f64 {
    let cp_len = body.cp_len as usize;
    let body_bytes = u64_to_usize(body.body_bytes);
    let est_nonempty_body_rows = body.est_nonempty_body_rows as usize;
    let cp_overhead = if cp_len > 0 { 4 + cp_len } else { 0 };
    let row_lens_wire = sample.estimated_row_lens_wire();
    let framed_overhead = wire_cost::header_and_dir_wire_len(3);
    // Irreducible `Symbol` wire framing beyond `header_and_dir(3) + row_lens`:
    // `4` (SymbolTable header) + `2 * |Sigma|` (single-byte fallback entries) + `4` (`stream_len`)
    // + `5` (minimum constant `IndexedPackedU32` token-offset header).
    let sym_base_overhead = 8 + 2 * (sample.body_distinct_bytes as usize);
    let sym_min_overhead = sym_base_overhead + 5;

    let w_framed_raw =
        (wire_cost::header_and_dir_wire_len(2) + cp_overhead + row_lens_wire + body_bytes) as f64;
    let direct_floor = ((body_bytes as f64) / c_upper).max(est_nonempty_body_rows as f64);
    let w_framed_direct =
        (framed_overhead + cp_overhead + row_lens_wire + sym_min_overhead) as f64 + direct_floor;
    let w_framed_delta16 = if config.allow_delta16()
        && sample.delta16_saved_bytes > 0
        && sample.sampled_body_bytes > 0
    {
        // Every 16-row Delta16 group emits at least one standalone leader (`plen == 0`), so
        // residual bytes and non-empty suffix rows are bounded below by `leaders` and
        // `leader_bytes` respectively.
        let leaders = est_nonempty_body_rows.div_ceil(DELTA16_GROUP_SIZE);
        let leader_bytes =
            (leaders as f64) * (body_bytes as f64) / (est_nonempty_body_rows.max(1) as f64);
        let d16_saved_full = (body_bytes as f64) * (sample.delta16_saved_bytes as f64)
            / (sample.sampled_body_bytes as f64);
        let d16_res_bytes = ((body_bytes as f64) - d16_saved_full).max(leader_bytes);
        let d16_zero_full = (est_nonempty_body_rows as f64)
            * (sample.delta16_zero_suffix_rows as f64)
            / (sample.sampled_nonempty_body_rows.max(1) as f64);
        let d16_nonempty_suffix_rows =
            ((est_nonempty_body_rows as f64) - d16_zero_full).max(leaders as f64);
        let d16_plen_wire = sample.delta16_plen_wire_scaled as f64;
        // Exact wire floor for `Delta16 + Raw` (`header_and_dir(3) + cp + row_lens + plen + res`).
        let w_d16_raw =
            (framed_overhead + cp_overhead + row_lens_wire) as f64 + d16_plen_wire + d16_res_bytes;
        // Exact wire floor for `Delta16 + Symbol`: whenever duplicate zero-suffix rows exist,
        // `tok_counts` mixes leaders (`>= 1`) with duplicates (`0`) and cannot use `mode = 0`
        // (`Constant`), paying the full `IndexedPackedU32` directory + `0..=1` FoR floor.
        let d16_tok_counts = wire_cost::delta16_symbol_tok_counts_floor(
            target_row_count,
            sample.active_groups_for(target_row_count),
            sample.delta16_zero_suffix_rows > 0,
        );
        let d16_sym_floor = (d16_res_bytes / c_upper).max(d16_nonempty_suffix_rows);
        let w_d16_sym = (framed_overhead
            + 4
            + cp_overhead
            + row_lens_wire
            + sym_base_overhead
            + d16_tok_counts) as f64
            + d16_plen_wire
            + d16_sym_floor;
        w_d16_raw.min(w_d16_sym)
    } else {
        f64::INFINITY
    };
    w_framed_direct.min(w_framed_delta16).min(w_framed_raw)
}

/// Tier-0 algebraic decision: select `WholeDictionary` iff cardinality and unique bytes stay
/// within hard caps and estimated `W_wd < W_framed * WHOLE_DICT_WIN_FACTOR`.
fn select_tier0_whole_dictionary(
    sample: &AnchorSample<'_>,
    config: &CodecConfig,
    target_row_count: usize,
    target_raw_bytes: usize,
) -> bool {
    let sampled_valid = sample.sampled_valid_count as usize;
    if sample.unique_rows.len() >= sampled_valid {
        return false;
    }
    let (est_distinct_valid, est_unique_bytes) = sample.extrapolate_whole_dictionary_cardinality();
    let est_total_distinct = est_distinct_valid + usize::from(sample.has_nulls());
    if est_total_distinct >= target_row_count
        || est_total_distinct > WHOLE_DICTIONARY_MAX_DISTINCT
        || est_unique_bytes > WHOLE_DICTIONARY_ANCHOR_BYTES_MAX
    {
        return false;
    }
    // High-uniqueness fast reject: when >50% of valid rows are distinct AND >75% of raw bytes
    // remain in the dictionary (e.g., bimodal 30% short/empty + 70% unique URLs or random blobs),
    // deduplication saves <25% of bytes and `WholeDictionary` would merely pay `O(U log U)` sort +
    // `MiniBlockIds` indirection to permute singletons. Using Chao2-extrapolated `est_distinct_valid`
    // avoids birthday-paradox false rejects when `sampled_valid < U << valid_count`.
    if est_distinct_valid * 2 > sample.valid_count() && est_unique_bytes * 4 > target_raw_bytes * 3
    {
        return false;
    }

    let ids_wire_est = sample.estimate_whole_dict_ids_wire(est_total_distinct);
    let dict_row_lens_est = sample.estimate_unique_row_lens_wire(est_total_distinct);
    let wd_overhead = wire_cost::header_and_dir_wire_len(2) + wire_cost::header_and_dir_wire_len(2);

    // Single constant non-empty string (`standard_cp_len` consumed the entire value): prefer
    // `WholeDictionary` whenever it shrinks raw bytes so callers get zero-copy `WholeDictView`
    // and `O(1)` dictionary pruning/filtering.
    if sample.standard_cp_len > 0 && sample.sampled_nonempty_body_rows == 0 {
        let w_wd_flat = wd_overhead + ids_wire_est + dict_row_lens_est + est_unique_bytes;
        return sample.sampled_nonempty_count >= 2 && w_wd_flat < target_raw_bytes;
    }

    let body = PostCpBody::compute(sample, target_raw_bytes, config);
    let avg_body_len = (body.body_bytes as f64) / (body.est_nonempty_body_rows.max(1) as f64);
    let c_upper = tier0_compressibility_upper_bound(
        sample.body_distinct_bytes,
        sample.body_entropy_bits,
        avg_body_len,
    );
    let w_framed = estimate_framed_algebraic_floor(sample, config, target_row_count, body, c_upper);
    let dict_payload_est = estimate_dict_page_payload_algebraic(
        sample,
        DictPayloadSpec {
            est_distinct_valid: narrow(est_distinct_valid),
            est_total_distinct: narrow(est_total_distinct),
            est_unique_bytes: est_unique_bytes as u64,
            cp_len: body.cp_len,
            c_upper,
            allow_const_prefix: config.allow_const_prefix(),
            allow_delta16: config.allow_delta16(),
        },
    );
    let w_wd = (wd_overhead + ids_wire_est + dict_row_lens_est) as f64 + dict_payload_est;

    w_wd < w_framed * WHOLE_DICT_WIN_FACTOR
}

// ================================================================================================
// Tier 1: Tail-Filtered Prefix-Aware Radix (`CountingPforSink`, Zero BPE)
// ================================================================================================

/// Candidate priced by Tier 1 (`compare_wire` adds the 4-byte directory entry delta for any extra
/// `CONST_PREFIX` / `AUX` slot so candidates with different slot counts compare apples-to-apples).
struct Tier1Candidate<'a> {
    compare_wire: u64,
    estimate: Tier1RadixEstimate,
    high_entropy: bool,
    prebuilt: PrebuiltRadixPlan<'a>,
}

impl<'a> Tier1Candidate<'a> {
    #[inline]
    fn from_count(
        anchor_mode: AnchorMode,
        prefix: FramedPrefixSpec,
        rc: RadixCountEstimate,
        aux_bytes: u64,
        dir_delta: u64,
        prebuilt: PrebuiltRadixPlan<'a>,
    ) -> Self {
        let payload_and_aux = aux_bytes + rc.wire_len;
        Self {
            compare_wire: dir_delta + payload_and_aux,
            estimate: Tier1RadixEstimate {
                anchor_mode,
                residual_mode: rc.mode,
                prefix,
                has_exceptions: rc.has_exceptions,
                payload_and_aux_wire_bytes: payload_and_aux,
            },
            high_entropy: rc.high_entropy,
            prebuilt,
        }
    }
}

fn collect_tier1_valid_sample<'s, 'a>(
    sample: &'s AnchorSample<'a>,
) -> (Cow<'s, [&'a [u8]]>, usize) {
    let max_rows = TIER1_EVAL_CHUNKS_MAX * CHUNK_ROWS;
    let src = sample.radix.rows.as_slice();
    if src.len() <= max_rows {
        let bytes: usize = src.iter().map(|row| row.len()).sum();
        return (Cow::Borrowed(src), bytes);
    }
    let stride = (src.len() / max_rows).max(1);
    let mut rows = Vec::with_capacity(max_rows);
    let mut bytes = 0usize;
    for &row in src.iter().step_by(stride).take(max_rows) {
        rows.push(row);
        bytes += row.len();
    }
    (Cow::Owned(rows), bytes)
}

#[inline]
fn keep_better_tier1<'a>(
    best: &mut Option<Tier1Candidate<'a>>,
    cand: Tier1Candidate<'a>,
    raw_cmp_baseline: u64,
) {
    if cand.compare_wire < raw_cmp_baseline
        && best
            .as_ref()
            .is_none_or(|cur| cand.compare_wire < cur.compare_wire)
    {
        *best = Some(cand);
    }
}

fn price_tier1_direct_slice<'a>(
    sample: &AnchorSample<'a>,
    valid_rows: &[&'a [u8]],
    valid_bytes: usize,
    target_row_count: usize,
    target_raw_bytes: usize,
    cp_len: usize,
) -> Option<Tier1Candidate<'a>> {
    let mut cp_rows = Vec::new();
    let (slice_rows, sample_bytes, scale, borrowed_rs) = if cp_len > 0 {
        cp_rows.reserve(valid_rows.len());
        let mut cp_bytes = 0usize;
        for &row in valid_rows {
            let body = row.split_at(cp_len.min(row.len())).1;
            cp_bytes += body.len();
            cp_rows.push(body);
        }
        if cp_bytes == 0 {
            return None;
        }
        let target_body =
            ((target_raw_bytes as f64) * (cp_bytes as f64) / (valid_bytes as f64)).round();
        (
            cp_rows.as_slice(),
            cp_bytes,
            target_body / (cp_bytes as f64),
            None,
        )
    } else {
        let same_rows = valid_rows.len() == sample.radix.rows.len();
        let scale = (target_raw_bytes as f64) / (valid_bytes as f64);
        (
            valid_rows,
            valid_bytes,
            scale,
            same_rows.then_some(&sample.radix),
        )
    };
    let owned_rs;
    let rs = match borrowed_rs {
        Some(s) => s,
        None => {
            owned_rs = RadixSample::from_source(&slice_rows);
            &owned_rs
        }
    };
    let scaling = RadixCountScale {
        sample_bytes: sample_bytes as u64,
        target_row_count: narrow(target_row_count),
        valid_count: narrow(sample.valid_count()),
        scale,
    };
    let (rc, prebuilt) = estimate_best_radix_count_with_candidate(&slice_rows, rs, None, scaling)?;
    let (prefix, aux, slots, plan) = if cp_len > 0 {
        let plan = PrebuiltRadixPlan::DirectConstPrefix {
            expected_cp_len: narrow(cp_len),
            radix: prebuilt,
        };
        (FramedPrefixSpec::ConstPrefix, cp_len as u64, 4, plan)
    } else {
        (
            FramedPrefixSpec::None,
            0,
            0,
            PrebuiltRadixPlan::DirectPlain(prebuilt),
        )
    };
    Some(Tier1Candidate::from_count(
        AnchorMode::Direct,
        prefix,
        rc,
        aux,
        slots,
        plan,
    ))
}

enum DirectTier1Outcome<'a> {
    /// Exception-free high-entropy plain `Direct + Radix` with no `const_prefix` and `< 10%`
    /// adjacent `Delta16` prefix overlap: short-circuit Tier 1 immediately.
    ShortCircuit(Tier1Candidate<'a>),
    Best(Option<Tier1Candidate<'a>>),
}

fn price_tier1_direct_radix<'a>(
    sample: &AnchorSample<'a>,
    target_row_count: usize,
    target_raw_bytes: usize,
    raw_cmp_baseline: u64,
    config: &CodecConfig,
) -> DirectTier1Outcome<'a> {
    let (valid_rows, valid_bytes) = collect_tier1_valid_sample(sample);
    if valid_rows.is_empty() || valid_bytes == 0 {
        return DirectTier1Outcome::Best(None);
    }
    let price = |cp_len| {
        price_tier1_direct_slice(
            sample,
            &valid_rows,
            valid_bytes,
            target_row_count,
            target_raw_bytes,
            cp_len,
        )
    };
    let mut best: Option<Tier1Candidate<'a>> = None;

    // 1a. Plain `Direct + Radix` FIRST when no shared `const_prefix` exists (or prefix framing is
    //     disabled): if clean (zero exceptions), high-entropy, and < 10% Delta16 overlap,
    //     short-circuit immediately so hot hex/UUID/ULID blocks skip `RadixMultiPrefix`,
    //     `const_prefix`, and `Delta16` discovery entirely.
    let try_cp = config.allow_const_prefix() && !sample.sample_const_prefix.is_empty();
    if !try_cp && let Some(cand) = price(0) {
        let low_delta16_overlap =
            u64::from(sample.delta16_saved_bytes) * 10 < u64::from(sample.sampled_body_bytes);
        if cand.compare_wire < raw_cmp_baseline
            && cand.high_entropy
            && !cand.estimate.has_exceptions
            && low_delta16_overlap
        {
            return DirectTier1Outcome::ShortCircuit(cand);
        }
        keep_better_tier1(&mut best, cand, raw_cmp_baseline);
    }

    // 1b. `const_prefix + Direct + Radix` (both standard `cp >= 2` and 1-byte radix unlock).
    if try_cp {
        if let Some(cand) = price(sample.sample_const_prefix.len()) {
            keep_better_tier1(&mut best, cand, raw_cmp_baseline);
        } else if sample.standard_cp_len == 0
            && let Some(cand) = price(0)
        {
            keep_better_tier1(&mut best, cand, raw_cmp_baseline);
        }
    }

    // 1c. `Direct + RadixMultiPrefix + Radix`.
    if config.allow_radix_multi_prefix()
        && let Some((
            RadixMultiPrefixEstimate {
                aux_wire_bytes,
                radix,
            },
            kept,
        )) =
            estimate_radix_multi_prefix_sample_with_kept(sample, target_row_count, target_raw_bytes)
    {
        keep_better_tier1(
            &mut best,
            Tier1Candidate::from_count(
                AnchorMode::Direct,
                FramedPrefixSpec::RadixMultiPrefix,
                radix,
                aux_wire_bytes,
                4,
                PrebuiltRadixPlan::DirectMultiPrefix { kept },
            ),
            raw_cmp_baseline,
        );
    }

    DirectTier1Outcome::Best(best)
}

struct Tier1Delta16Sample<'a> {
    plens: Vec<u32>,
    suffixes: Vec<&'a [u8]>,
    sample_raw_bytes: u64,
    sample_suffix_bytes: u64,
}

fn collect_tier1_delta16_sample<'a>(
    sample: &AnchorSample<'a>,
    cp_len: usize,
) -> Tier1Delta16Sample<'a> {
    let total_chunks = sample.sample_slots.len().div_ceil(CHUNK_ROWS);
    let chunk_stride = (total_chunks / TIER1_EVAL_CHUNKS_MAX).max(1);
    let cap = sample
        .sample_slots
        .len()
        .min(TIER1_EVAL_CHUNKS_MAX * CHUNK_ROWS);
    let mut plens = Vec::with_capacity(cap);
    let mut suffixes: Vec<&'a [u8]> = Vec::with_capacity(cap);
    let mut sample_raw_bytes = 0u64;
    let mut sample_suffix_bytes = 0u64;
    let mut chunks_taken = 0usize;

    for (chunk_idx, chunk) in sample.sample_slots.chunks(CHUNK_ROWS).enumerate() {
        if chunk_idx % chunk_stride != 0 || chunks_taken >= TIER1_EVAL_CHUNKS_MAX {
            continue;
        }
        chunks_taken += 1;
        for group in chunk.chunks(DELTA16_GROUP_SIZE) {
            for_each_delta16_group_row_stripped(
                group.len(),
                cp_len,
                |i| group[i].0.then_some(group[i].1),
                |_, row_opt, plen| {
                    plens.push(narrow(plen));
                    if let Some(row) = row_opt {
                        sample_raw_bytes += row.len() as u64;
                        let suffix = if row.len() <= cp_len {
                            &b""[..]
                        } else {
                            &row[cp_len + plen..]
                        };
                        sample_suffix_bytes += suffix.len() as u64;
                        suffixes.push(suffix);
                    }
                },
            );
        }
    }
    Tier1Delta16Sample {
        plens,
        suffixes,
        sample_raw_bytes,
        sample_suffix_bytes,
    }
}

fn delta16_plen_wire_estimate(
    sample: &AnchorSample<'_>,
    plens: &[u32],
    cp_len: usize,
    std_cp: usize,
    target_row_count: usize,
) -> u64 {
    if cp_len == std_cp && target_row_count == sample.row_count() {
        return sample.delta16_plen_wire_scaled;
    }
    wire_cost::estimate_indexed_packed_u32_slice_scaled_with_nulls(
        plens,
        target_row_count,
        sample.has_nulls(),
        sample.active_groups_for(target_row_count),
    ) as u64
}

fn price_tier1_delta16_radix<'a>(
    sample: &AnchorSample<'a>,
    target_row_count: usize,
    target_raw_bytes: usize,
    raw_cmp_baseline: u64,
    config: &CodecConfig,
) -> Option<Tier1Candidate<'a>> {
    if !config.allow_delta16() || sample.delta16_saved_bytes == 0 {
        return None;
    }
    let std_cp = if config.allow_const_prefix() {
        sample.standard_cp_len as usize
    } else {
        0
    };
    let cp_len = if std_cp >= 2
        && delta16_const_prefix_worthwhile(sample.estimated_nonempty_rows(), std_cp)
    {
        std_cp
    } else {
        0
    };
    let d16 = collect_tier1_delta16_sample(sample, cp_len);
    if d16.sample_raw_bytes == 0 || d16.sample_suffix_bytes == 0 {
        return None;
    }

    let suffix_slice = d16.suffixes.as_slice();
    let suffix_sample = RadixSample::from_source(&suffix_slice);
    let entropy_fallback = (sample.radix.distinct_bytes <= 16).then_some(&sample.radix);
    let scale = (target_raw_bytes as f64) / (d16.sample_raw_bytes as f64);
    let (rc, prebuilt) = estimate_best_radix_count_with_candidate(
        &suffix_slice,
        &suffix_sample,
        entropy_fallback,
        RadixCountScale {
            sample_bytes: d16.sample_suffix_bytes,
            target_row_count: narrow(target_row_count),
            valid_count: narrow(sample.valid_count()),
            scale,
        },
    )?;

    let plen_wire =
        delta16_plen_wire_estimate(sample, &d16.plens, cp_len, std_cp, target_row_count);
    let d16_raw_res = scale_bytes(u64_to_usize(d16.sample_suffix_bytes), scale) as u64;
    if rc.wire_len >= d16_raw_res {
        return None;
    }

    let cand = Tier1Candidate::from_count(
        AnchorMode::Delta16,
        if cp_len > 0 {
            FramedPrefixSpec::ConstPrefix
        } else {
            FramedPrefixSpec::None
        },
        rc,
        (cp_len as u64) + plen_wire,
        4 + if cp_len > 0 { 4 } else { 0 },
        PrebuiltRadixPlan::Delta16 {
            expected_cp_len: narrow(cp_len),
            radix: prebuilt,
        },
    );
    (cand.compare_wire < raw_cmp_baseline).then_some(cand)
}

/// Low-entropy Tier-1 Radix wire bounds forwarded to Tier 2 (`Delta16` vs `Direct`) so structured
/// fixed-length templates (e.g., `const_prefix + Direct + SkeletonNibble16` on sorted URLs) are
/// not overshadowed by a `Delta16 + Symbol` estimate.
#[derive(Default, Clone, Copy)]
struct Tier1Deferred {
    direct_radix_wire: Option<u64>,
    delta16_radix_wire: Option<u64>,
}

enum Tier1Outcome<'a> {
    FastEmit(Tier1RadixEstimate, PrebuiltRadixPlan<'a>),
    Deferred(Tier1Deferred),
}

fn plan_tier1_radix<'a>(
    sample: &AnchorSample<'a>,
    target_row_count: usize,
    target_raw_bytes: usize,
    config: &CodecConfig,
    is_sorted_unique: bool,
) -> Tier1Outcome<'a> {
    let raw_cmp_baseline =
        wire_cost::raw_residual_wire_len(target_row_count, target_raw_bytes, false) as u64;
    let direct = if config.force_delta16() && !is_sorted_unique {
        None
    } else {
        match price_tier1_direct_radix(
            sample,
            target_row_count,
            target_raw_bytes,
            raw_cmp_baseline,
            config,
        ) {
            DirectTier1Outcome::ShortCircuit(cand) => {
                return Tier1Outcome::FastEmit(cand.estimate, cand.prebuilt);
            }
            DirectTier1Outcome::Best(best) => best,
        }
    };
    let delta16 = price_tier1_delta16_radix(
        sample,
        target_row_count,
        target_raw_bytes,
        raw_cmp_baseline,
        config,
    );
    let margin = config.indirection_margin_percent() as u64;

    match (direct, delta16) {
        (Some(dir), Some(d16)) if dir.high_entropy && d16.high_entropy => {
            if u128::from(d16.compare_wire) * 100
                <= u128::from(dir.compare_wire) * u128::from(100 - margin)
            {
                Tier1Outcome::FastEmit(d16.estimate, d16.prebuilt)
            } else {
                Tier1Outcome::FastEmit(dir.estimate, dir.prebuilt)
            }
        }
        (Some(dir), Some(d16)) if d16.high_entropy && d16.compare_wire <= dir.compare_wire => {
            Tier1Outcome::FastEmit(d16.estimate, d16.prebuilt)
        }
        (Some(dir), Some(d16)) if dir.high_entropy && dir.compare_wire <= d16.compare_wire => {
            Tier1Outcome::FastEmit(dir.estimate, dir.prebuilt)
        }
        (Some(dir), None) if dir.high_entropy => Tier1Outcome::FastEmit(dir.estimate, dir.prebuilt),
        (None, Some(d16)) if d16.high_entropy => Tier1Outcome::FastEmit(d16.estimate, d16.prebuilt),
        (direct, delta16) => Tier1Outcome::Deferred(Tier1Deferred {
            direct_radix_wire: direct.map(|c| c.compare_wire),
            delta16_radix_wire: delta16.map(|c| c.compare_wire),
        }),
    }
}

// ================================================================================================
// Tier 2: Algebraic `Delta16` vs `Direct` + Exact Wire-Floor `skip_symbol`
// ================================================================================================

/// Collect up to [`TIER2_LP_HEADS_MAX`] evenly-strided non-empty post-`cp_len` body rows tagged
/// with their sampled chunk index and estimate `Direct + Symbol(LongPrefix)` wire savings in
/// `< 50 µs` with zero BPE.
fn estimate_tier2_long_prefix(
    sample: &AnchorSample<'_>,
    cp_len: usize,
    full_nonempty_body_rows: usize,
    config: &CodecConfig,
) -> LongPrefixSavingsEstimate {
    if !config.allow_long_prefix() || sample.sampled_nonempty_body_rows < 3 {
        return LongPrefixSavingsEstimate::default();
    }
    let total_nonempty = sample.sampled_nonempty_body_rows as usize;
    let stride = (total_nonempty / TIER2_LP_HEADS_MAX).max(1);
    let mut heads: Vec<(&[u8], u32)> = Vec::with_capacity(total_nonempty.min(TIER2_LP_HEADS_MAX));
    let mut seen = 0usize;
    for (chunk_idx, chunk) in sample.sample_slots.chunks(CHUNK_ROWS).enumerate() {
        let chunk_tag: u32 = narrow(chunk_idx);
        for &(valid, row) in chunk {
            if !valid || row.len() <= cp_len {
                continue;
            }
            if seen.is_multiple_of(stride) {
                heads.push((&row[cp_len..], chunk_tag));
                if heads.len() >= TIER2_LP_HEADS_MAX {
                    break;
                }
            }
            seen += 1;
        }
        if heads.len() >= TIER2_LP_HEADS_MAX {
            break;
        }
    }
    let (max_prefixes, token_bytes) = if config.symbols_max() > 256 {
        (LONG_PREFIX_CAP_U12, 1.5)
    } else {
        (LONG_PREFIX_CAP_U8, 1.0)
    };
    let require_multi_chunk =
        sample.chunk_count >= 2 && (sample.sampled_slots as usize) < sample.row_count();
    estimate_sample_savings(
        &heads,
        require_multi_chunk,
        full_nonempty_body_rows,
        max_prefixes,
        token_bytes,
    )
}

/// Expected `Symbol` compression factor on post-prefix bodies for Tier-2 `Delta16` vs `Direct`
/// comparison:
/// - `H_0 > 7.2`: incompressible binary (`1.0x`)
/// - `|Sigma| <= 16 || H_0 > 5.5`: compact hex/decimal or high-entropy ASCII (`1.5x`)
/// - otherwise: structured ASCII/UTF-8 prose, URLs, or JSON (`3.0x`)
#[inline]
fn tier2_symbol_compression_factor(body_distinct_bytes: u32, body_entropy_bits: f64) -> f64 {
    if body_entropy_bits > 7.2 {
        1.0
    } else if body_distinct_bytes <= 16 || body_entropy_bits > 5.5 {
        1.5
    } else {
        3.0
    }
}

/// Exact algebraic wire floor proving `Symbol` cannot beat `Raw` on an exact full-block sample:
/// `4 (SLOT_SYMBOL_TABLE dir) + 4 (table hdr) + 2*D (single-byte fallbacks) + 3 (min 2B phrase)
/// + 4 (stream_len) + 5 (min IndexedPackedU32 tok_wire) + min_tokens (1 B/token U8 floor)`.
#[inline]
fn symbol_cannot_amortize_exact(
    sample: &AnchorSample<'_>,
    target_row_count: usize,
    is_delta16: bool,
    cp_len: usize,
    config: &CodecConfig,
) -> bool {
    let exact_post_cp = config.allow_const_prefix() || sample.standard_cp_len == 0;
    if !exact_post_cp || !sample.is_full_block() || target_row_count != sample.row_count() {
        return false;
    }
    let delta16_drops_cp = is_delta16
        && cp_len > 0
        && !delta16_const_prefix_worthwhile(sample.sampled_nonempty_count as usize, cp_len);
    if delta16_drops_cp && sample.sampled_nonempty_body_rows < sample.sampled_nonempty_count {
        // Exact `const_prefix` rows change `Delta16` `prev_body` chaining once `const_prefix` is
        // dropped; stay conservative and let `Symbol` compete.
        return false;
    }
    let effective_cp_len = if delta16_drops_cp { 0 } else { cp_len };
    let res_bytes = if is_delta16 {
        let extra_leader_bytes = if delta16_drops_cp {
            let active_leaders = sample
                .sample_slots
                .chunks(DELTA16_GROUP_SIZE)
                .filter(|group| group.iter().any(|&(valid, row)| valid && !row.is_empty()))
                .count();
            active_leaders.saturating_mul(cp_len)
        } else {
            0
        };
        (sample.delta16_body_bytes as usize).saturating_add(extra_leader_bytes)
    } else {
        sample.sampled_body_bytes as usize
    };
    if res_bytes == 0 {
        return true;
    }
    let res_nonempty = if is_delta16 {
        (sample.sampled_nonempty_body_rows - sample.delta16_zero_suffix_rows) as usize
    } else {
        sample.sampled_nonempty_body_rows as usize
    };
    let allow_lp = !is_delta16 && config.allow_long_prefix();
    let min_tokens = if allow_lp {
        res_nonempty
    } else {
        res_nonempty.max(res_bytes.div_ceil(usize::from(PHRASE_LEN_MAX)))
    };
    let sym_wire_floor = 20 + 2 * (sample.body_distinct_bytes as usize) + min_tokens;
    let raw_group_offsets = effective_cp_len > 0
        && (sample.has_nulls() || sample.sampled_nonempty_count < sample.sampled_valid_count);
    let raw_wire = wire_cost::raw_residual_wire_len(target_row_count, res_bytes, raw_group_offsets);
    sym_wire_floor >= raw_wire
}

fn should_pick_delta16_tier2(
    sample: &AnchorSample<'_>,
    body: PostCpBody,
    target_row_count: usize,
    deferred_radix: Tier1Deferred,
    config: &CodecConfig,
    is_sorted_unique: bool,
) -> bool {
    let cp_len = body.cp_len as usize;
    let body_bytes = u64_to_usize(body.body_bytes);
    let est_nonempty_body_rows = body.est_nonempty_body_rows as usize;
    let cp_overhead = if cp_len > 0 { (4 + cp_len) as f64 } else { 0.0 };
    let lp = estimate_tier2_long_prefix(sample, cp_len, est_nonempty_body_rows, config);
    let c_sym =
        tier2_symbol_compression_factor(sample.body_distinct_bytes, sample.body_entropy_bits);
    let d16_saved_full = (body_bytes as f64) * (sample.delta16_saved_bytes as f64)
        / (sample.sampled_body_bytes as f64);
    let row_ratio = if target_row_count == sample.row_count() {
        1.0
    } else {
        (target_row_count as f64) / (sample.row_count().max(1) as f64)
    };
    let d16_plen_wire = (sample.delta16_plen_wire_scaled as f64) * row_ratio;
    let est_split_rows =
        (est_nonempty_body_rows as f64) * row_ratio * (sample.delta16_split_rows as f64)
            / (sample.sampled_nonempty_body_rows.max(1) as f64);
    let split_frag_bytes = if is_sorted_unique {
        0.0
    } else {
        est_split_rows * 0.5
    };
    // Gate purely on derived algebraic break-even (`d16_saved_full > d16_plen_wire + 4.0 +
    // split_frag_bytes`) and let `margin_pct` below guard decode-speed indirection on top-level
    // pages (eliminating the arbitrary 25% cliff that falsely rejected partially-sorted columns).
    let d16_meaningful = d16_saved_full > d16_plen_wire + 4.0 + split_frag_bytes;
    // Both `w_delta16_sym` and `w_direct_sym` include `cp_overhead` (canceling the common 4 B
    // codec-metadata slot between `SYMBOL_TABLE` and `RADIX_META`) so deferred Radix bounds
    // compare apples-to-apples against Symbol estimates.
    let w_delta16_sym = if d16_meaningful {
        cp_overhead
            + 4.0
            + d16_plen_wire
            + split_frag_bytes
            + ((body_bytes as f64) - d16_saved_full).max(0.0) / c_sym
    } else {
        f64::INFINITY
    };
    let w_direct_sym = cp_overhead
        + (lp.wire_bytes as f64)
        + ((body_bytes as f64) - (lp.saved_bytes as f64)).max(0.0) / c_sym;
    let w_delta16 = deferred_radix
        .delta16_radix_wire
        .map_or(w_delta16_sym, |r| w_delta16_sym.min(r as f64));
    let w_direct = deferred_radix
        .direct_radix_wire
        .map_or(w_direct_sym, |r| w_direct_sym.min(r as f64));
    // Require at least a 2% margin (or configured `indirection_margin_percent()`, 3% Balanced /
    // 5% Fast) on top-level pages so `Direct` wins near-ties for 3-5x faster decode; `0%` on
    // sorted-unique `dict_page`s.
    let margin_pct = if is_sorted_unique {
        0
    } else {
        config.indirection_margin_percent().max(2)
    };
    w_delta16 < w_direct * ((100 - margin_pct) as f64 / 100.0)
}

fn plan_tier2_framed(
    sample: &AnchorSample<'_>,
    target_row_count: usize,
    target_raw_bytes: usize,
    deferred_radix: Tier1Deferred,
    config: &CodecConfig,
    is_sorted_unique: bool,
) -> FramedPlan {
    let body = PostCpBody::compute(sample, target_raw_bytes, config);
    let is_delta16 = config.allow_delta16()
        && sample.delta16_saved_bytes > 0
        && sample.sampled_body_bytes > 0
        && body.body_bytes > 0
        && ((config.force_delta16() && !is_sorted_unique)
            || should_pick_delta16_tier2(
                sample,
                body,
                target_row_count,
                deferred_radix,
                config,
                is_sorted_unique,
            ));

    let skip_symbol = symbol_cannot_amortize_exact(
        sample,
        target_row_count,
        is_delta16,
        body.cp_len as usize,
        config,
    );
    if is_delta16 {
        FramedPlan::Delta16 { skip_symbol }
    } else {
        FramedPlan::Direct { skip_symbol }
    }
}

// ================================================================================================
// RadixMultiPrefix Discovery, Estimation, and Emission (`FLAG_RADIX_MULTI_PREFIX`)
// ================================================================================================

/// Maximum strided non-empty rows scanned during prefix discovery.
const DISCOVER_ROWS_MAX: usize = 512;
/// Minimum non-empty sampled rows needed to justify multi-prefix discovery.
const DISCOVER_ROWS_MIN: usize = 4;
/// Minimum row-head LCP length mined for Case A (`mine_branch_intervals` 4-byte head prefilter).
const MULTI_PREFIX_LEN_MIN: usize = 4;
/// Maximum kept non-empty prefix buckets (leaving room for optional entry 0 `b""`).
const MULTI_PREFIX_CANDIDATES_MAX: usize = 128;
/// Maximum byte length of any single discovered prefix (prevents giant-blob prefix bloat).
const MULTI_PREFIX_LEN_MAX: usize = 512;
/// Minimum Case-A row coverage percentage (`>= 85%`) of non-empty sampled rows.
const MULTI_PREFIX_COVERAGE_PERCENT_MIN: usize = 85;
/// Minimum child-row retention (`>= 85%`) when replacing a parent LCP node with its children.
const FRONTIER_CHILD_COVERAGE_PERCENT_MIN: usize = 85;
/// Minimum Case-B radix-matching majority percentage (`>= 75%`) of non-empty sampled rows.
const OUTLIER_RADIX_MAJORITY_PERCENT_MIN: usize = 75;
/// Maximum repeated non-radix outlier strings promoted to Case-B prefixes.
const OUTLIER_PREFIX_MAX: usize = 32;
/// Maximum sampled 64-row chunks evaluated during `RadixMultiPrefix` sizing (`<= 512` rows).
const ESTIMATE_RMP_CHUNKS_MAX: usize = 8;

/// Full-block prefix assignment ready for `FLAG_RADIX_MULTI_PREFIX` emission.
struct MultiPrefixAssignment<'a> {
    prefixes: Vec<&'a [u8]>,
    ids: Vec<u32>,
    mini_ids: MiniBlockIds,
    total_tail_bytes: u64,
    aux_wire_bytes: u32,
    prefixes_all_ascii: bool,
}

/// Low-entropy `RadixMultiPrefix` candidate deferred to compete against `(const_prefix +) Symbol`.
pub(super) struct DeferredRadixMultiPrefix<'a> {
    assignment: MultiPrefixAssignment<'a>,
    deferred_radix: DeferredRadix,
}

/// Outcome of [`try_discover_and_emit_radix_multi_prefix`] /
/// [`try_emit_radix_multi_prefix_with_kept`].
pub(super) enum RadixMultiPrefixResult<'a> {
    /// High-entropy `RadixMultiPrefix` already emitted (`SLOT_AUX`, `SLOT_RADIX_META`,
    /// `SLOT_RESIDUALS`, optional `SLOT_EXCEPTIONS`) into the builder.
    Emitted(EmittedResidual),
    /// Low-entropy `RadixMultiPrefix` candidate to compare against `(const_prefix +) Symbol`.
    Deferred(Box<DeferredRadixMultiPrefix<'a>>),
    /// No viable `RadixMultiPrefix` candidate found.
    None,
}

/// Zero-allocation `RowSource` stripping each row's assigned multi-prefix.
struct MultiPrefixResiduals<'a, 'b, R> {
    rows: &'b R,
    prefixes: &'b [&'a [u8]],
    ids: &'b [u32],
}

impl<'a, 'b, R: RowSource<'a>> RowSource<'b> for MultiPrefixResiduals<'a, 'b, R>
where
    'a: 'b,
{
    #[inline(always)]
    fn len(&self) -> usize {
        self.rows.len()
    }
    #[inline(always)]
    fn has_nulls(&self) -> bool {
        self.rows.has_nulls()
    }
    #[inline(always)]
    fn null_count(&self) -> usize {
        self.rows.null_count()
    }
    #[inline(always)]
    fn row(&self, index: usize) -> &'b [u8] {
        match self.row_opt(index) {
            Some(row) => row,
            None => &[],
        }
    }
    #[inline(always)]
    fn row_opt(&self, index: usize) -> Option<&'b [u8]> {
        let row = self.rows.row_opt(index)?;
        let plen = self.prefixes[self.ids[index] as usize].len();
        if row.len() <= plen {
            Some(&[])
        } else {
            Some(&row[plen..])
        }
    }
    #[inline(always)]
    fn validity_bitmap(&self) -> Option<&[u8]> {
        self.rows.validity_bitmap()
    }
}

/// Sample-based zero-BPE wire-size estimate for `FLAG_RADIX_MULTI_PREFIX` (`[5] AUX` prefix table
/// + `MiniBlockIds` + `Radix` tails), shared by Tier 1 planning and `estimate.rs`.
#[derive(Clone, Copy)]
pub(super) struct RadixMultiPrefixEstimate {
    /// Wire bytes of `[5] AUX` (`prefix_table + MiniBlockIds`, excluding the 4-byte dir entry).
    pub(super) aux_wire_bytes: u64,
    /// Estimated `[2] RADIX_META + [6] EXCEPTIONS + [7] RESIDUALS` wire bytes and mode metadata.
    pub(super) radix: RadixCountEstimate,
}

struct RmpSampleTails<'a> {
    tail_rows: Vec<&'a [u8]>,
    chunk_exc_rates: Vec<f32>,
    const_chunks: u32,
    sampled_chunks: u32,
    used_empty: bool,
    sample_raw_bytes: u64,
    sample_tail_bytes: u64,
}

fn match_rmp_chunk<'a>(
    chunk: &[(bool, &'a [u8])],
    kept: &[&[u8]],
    matcher: &PrefixHashMatcher,
    out: &mut RmpSampleTails<'a>,
) {
    let mut chunk_ids = [0u32; CHUNK_ROWS];
    for (lane, &(valid, row)) in chunk.iter().enumerate() {
        chunk_ids[lane] = if !valid || row.is_empty() {
            out.used_empty = true;
            if valid {
                out.tail_rows.push(&[]);
            }
            0u32
        } else {
            out.sample_raw_bytes += row.len() as u64;
            match matcher.match_slices(row, kept) {
                Some((plen, pi)) => {
                    let tail = &row[plen..];
                    out.sample_tail_bytes += tail.len() as u64;
                    out.tail_rows.push(tail);
                    narrow::<u32, _>(pi + 1)
                }
                None => {
                    out.used_empty = true;
                    out.sample_tail_bytes += row.len() as u64;
                    out.tail_rows.push(row);
                    0u32
                }
            }
        };
    }
    record_chunk_majority(
        chunk_ids[..chunk.len()].iter().copied(),
        &mut out.const_chunks,
        &mut out.chunk_exc_rates,
    );
}

fn collect_rmp_sample_tails<'a>(
    sample: &AnchorSample<'a>,
    kept: &[&[u8]],
    matcher: &PrefixHashMatcher,
) -> RmpSampleTails<'a> {
    let total_sampled_chunks = sample.sample_slots.len().div_ceil(CHUNK_ROWS);
    let chunk_stride = (total_sampled_chunks / ESTIMATE_RMP_CHUNKS_MAX).max(1);
    let mut out = RmpSampleTails {
        tail_rows: Vec::with_capacity(
            sample
                .sample_slots
                .len()
                .min(ESTIMATE_RMP_CHUNKS_MAX * CHUNK_ROWS),
        ),
        chunk_exc_rates: Vec::with_capacity(ESTIMATE_RMP_CHUNKS_MAX),
        const_chunks: 0,
        sampled_chunks: 0,
        used_empty: false,
        sample_raw_bytes: 0,
        sample_tail_bytes: 0,
    };
    for (chunk_idx, chunk) in sample.sample_slots.chunks(CHUNK_ROWS).enumerate() {
        if chunk_idx % chunk_stride != 0 || (out.sampled_chunks as usize) >= ESTIMATE_RMP_CHUNKS_MAX
        {
            continue;
        }
        out.sampled_chunks += 1;
        match_rmp_chunk(chunk, kept, matcher, &mut out);
    }
    out
}

/// Discover and size `FLAG_RADIX_MULTI_PREFIX` directly over `sample` using `CountingPforSink`
/// (zero BPE, zero full-block scan), also returning the discovered non-empty prefixes so Tier-1
/// emission skips redundant discovery.
pub(super) fn estimate_radix_multi_prefix_sample_with_kept<'a>(
    sample: &AnchorSample<'a>,
    target_row_count: usize,
    target_raw_bytes: usize,
) -> Option<(RadixMultiPrefixEstimate, Vec<&'a [u8]>)> {
    if sample.valid_count() < DISCOVER_ROWS_MIN || !sample.tail_admits_radix() {
        return None;
    }
    let kept = discover_candidate_prefixes(sample)?;
    let matcher = PrefixHashMatcher::from_slices(&kept);
    let tails = collect_rmp_sample_tails(sample, &kept, &matcher);

    let prefix_count = kept.len() + usize::from(tails.used_empty);
    if (!tails.used_empty && kept.len() < 2)
        || prefix_count < 2
        || tails.sample_tail_bytes == 0
        || tails.sample_raw_bytes == 0
    {
        return None;
    }

    let tail_slice = tails.tail_rows.as_slice();
    let tail_sample = RadixSample::from_source(&tail_slice);
    let radix = estimate_best_radix_count(
        &tail_slice,
        &tail_sample,
        None,
        RadixCountScale {
            sample_bytes: tails.sample_tail_bytes,
            target_row_count: narrow(target_row_count),
            valid_count: narrow(sample.valid_count()),
            scale: (target_raw_bytes as f64) / (tails.sample_raw_bytes as f64),
        },
    )?;

    let total_prefix_bytes: usize = kept.iter().map(|p| p.len()).sum();
    let aux_wire_bytes =
        wire_cost::radix_multi_prefix_table_wire_len(prefix_count, total_prefix_bytes)
            + sample.estimate_mini_block_ids_wire_for(
                target_row_count,
                prefix_count,
                tails.const_chunks,
                tails.sampled_chunks,
                &tails.chunk_exc_rates,
            );
    Some((
        RadixMultiPrefixEstimate {
            aux_wire_bytes: aux_wire_bytes as u64,
            radix,
        },
        kept,
    ))
}

/// Emit `FLAG_RADIX_MULTI_PREFIX` using already-discovered `kept_prefixes` (skipping sample
/// discovery when Tier 1 already selected `RadixMultiPrefix`).
pub(super) fn try_emit_radix_multi_prefix_with_kept<'a, R: RowSource<'a>>(
    rows: &R,
    kept_prefixes: &[&'a [u8]],
    ceiling_bytes: usize,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<RadixMultiPrefixResult<'a>, FrseError> {
    let valid_count = rows.len() - rows.null_count();
    let Some(assignment) = assign_multi_prefixes(rows, kept_prefixes) else {
        return Ok(RadixMultiPrefixResult::None);
    };
    let extra_meta_bytes = 4 + assignment.aux_wire_bytes as usize;
    if extra_meta_bytes >= ceiling_bytes {
        return Ok(RadixMultiPrefixResult::None);
    }

    let total_tail_bytes = u64_to_usize(assignment.total_tail_bytes);
    let fast = {
        let tail_rows = MultiPrefixResiduals {
            rows,
            prefixes: &assignment.prefixes,
            ids: &assignment.ids,
        };
        let tail_sample = RadixSample::from_source(&tail_rows);
        if !tail_sample.tail_admits_radix(valid_count) {
            return Ok(RadixMultiPrefixResult::None);
        }
        emit_or_defer_radix_into(
            &tail_rows,
            &tail_sample,
            RadixBudget::new(total_tail_bytes, ceiling_bytes, extra_meta_bytes),
            builder,
        )?
    };
    finish_radix_multi_prefix(fast, assignment, builder)
}

/// Discover multi-prefix buckets on `sample`, assign prefixes across `rows`, and either emit
/// high-entropy `RadixMultiPrefix + Radix` directly into `builder` (when strictly beating
/// `ceiling_bytes`) or return a deferred low-entropy candidate.
pub(super) fn try_discover_and_emit_radix_multi_prefix<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &AnchorSample<'a>,
    ceiling_bytes: usize,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<RadixMultiPrefixResult<'a>, FrseError> {
    let valid_count = rows.len() - rows.null_count();
    if valid_count < DISCOVER_ROWS_MIN || !sample.radix.tail_admits_radix(valid_count) {
        return Ok(RadixMultiPrefixResult::None);
    }
    let Some(kept_prefixes) = discover_candidate_prefixes(sample) else {
        return Ok(RadixMultiPrefixResult::None);
    };
    try_emit_radix_multi_prefix_with_kept(rows, &kept_prefixes, ceiling_bytes, builder)
}

fn finish_radix_multi_prefix<'a>(
    fast: FastResidual,
    assignment: MultiPrefixAssignment<'a>,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<RadixMultiPrefixResult<'a>, FrseError> {
    match fast {
        FastResidual::Emitted(mut emitted) => {
            emit_aux_section(&assignment, builder)?;
            emitted.all_ascii &= assignment.prefixes_all_ascii;
            Ok(RadixMultiPrefixResult::Emitted(emitted))
        }
        FastResidual::Deferred(Some(deferred_radix)) => Ok(RadixMultiPrefixResult::Deferred(
            Box::new(DeferredRadixMultiPrefix {
                assignment,
                deferred_radix,
            }),
        )),
        FastResidual::Deferred(None) => Ok(RadixMultiPrefixResult::None),
    }
}

/// Compete a deferred low-entropy `RadixMultiPrefix` candidate against an already-emitted
/// `(const_prefix +) Symbol / Radix / Raw` branch (which occupies `branch_wire_bytes` starting at
/// `branch_cp`), rolling `builder` back to `branch_cp` and emitting `RadixMultiPrefix` only when
/// it strictly beats `branch_wire_bytes`.
pub(super) fn try_replace_with_deferred_radix_multi_prefix<'a, R: RowSource<'a>>(
    rows: &R,
    deferred: DeferredRadixMultiPrefix<'a>,
    branch_cp: BuilderCheckpoint,
    branch_wire_bytes: usize,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<Option<EmittedResidual>, FrseError> {
    let total_tail_bytes = u64_to_usize(deferred.assignment.total_tail_bytes);
    let tail_rows = MultiPrefixResiduals {
        rows,
        prefixes: &deferred.assignment.prefixes,
        ids: &deferred.assignment.ids,
    };
    let Some(mut emitted) = try_emit_deferred_radix_into(
        &tail_rows,
        total_tail_bytes,
        branch_wire_bytes,
        deferred.deferred_radix,
        Some(branch_cp),
        builder,
    )?
    else {
        return Ok(None);
    };
    emit_aux_section(&deferred.assignment, builder)?;
    emitted.all_ascii &= deferred.assignment.prefixes_all_ascii;
    Ok(Some(emitted))
}

fn emit_aux_section(
    assignment: &MultiPrefixAssignment<'_>,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<(), FrseError> {
    let aux_start = builder.begin_section(SLOT_AUX);
    write_radix_multi_prefix(
        &assignment.prefixes,
        &assignment.mini_ids,
        builder.buf_mut(),
    );
    builder.finish_section(SLOT_AUX, aux_start)
}

/// Serialize a `FLAG_RADIX_MULTI_PREFIX` `[5] AUX` section directly into `out`:
/// `[prefix_count: u16 LE][prefix_offsets: [u32 LE; P+1]][prefix_bytes][MiniBlockIds]`.
fn write_radix_multi_prefix(prefixes: &[&[u8]], mini_ids: &MiniBlockIds, out: &mut Vec<u8>) {
    assert!(
        (2..=RADIX_MULTI_PREFIX_MAX).contains(&prefixes.len()),
        "RadixMultiPrefix requires 2..=256 prefixes"
    );
    let prefix_count: u16 = narrow(prefixes.len());
    out.extend_from_slice(&prefix_count.to_le_bytes());
    let mut running = 0u32;
    out.extend_from_slice(&0u32.to_le_bytes());
    for &p in prefixes {
        running += narrow::<u32, _>(p.len());
        out.extend_from_slice(&running.to_le_bytes());
    }
    for &p in prefixes {
        out.extend_from_slice(p);
    }
    mini_ids.write_indexed_wire(out);
}

// ================================================================================================
// Unified Row-Head LCP (Case A) + Repeated-Outlier (Case B) Prefix Discovery
// ================================================================================================

/// Collect up to `DISCOVER_ROWS_MAX` coprime-strided non-empty sampled rows tagged with their
/// 64-row sample chunk index, plus `require_multi_chunk` (true when `sample` is a chunked
/// subsample of a larger block so single-chunk runs cannot overfit sorted columns).
fn collect_strided_tagged<'a>(sample: &AnchorSample<'a>) -> (Vec<(&'a [u8], u32)>, bool) {
    let use_slots = (sample.sampled_nonempty_count as usize) >= DISCOVER_ROWS_MIN;
    let n = if use_slots {
        sample.sample_slots.len()
    } else {
        sample.radix.rows.len()
    };
    if n == 0 {
        return (Vec::new(), false);
    }
    let step = golden_coprime_step(n);
    let mut tagged = Vec::with_capacity(n.min(DISCOVER_ROWS_MAX));
    let mut idx = 0usize;
    for _ in 0..n {
        let entry = if use_slots {
            let (valid, row) = sample.sample_slots[idx];
            (valid && !row.is_empty()).then(|| (row, narrow(idx / CHUNK_ROWS)))
        } else {
            let row = sample.radix.rows[idx];
            (!row.is_empty()).then_some((row, 0u32))
        };
        if let Some(pair) = entry {
            tagged.push(pair);
            if tagged.len() >= DISCOVER_ROWS_MAX {
                break;
            }
        }
        idx += step;
        if idx >= n {
            idx -= n;
        }
    }
    let require_multi_chunk = use_slots
        && sample.chunk_count >= 2
        && (sample.sampled_slots as usize) < sample.row_count();
    (tagged, require_multi_chunk)
}

/// Score a candidate prefix set directly on `strided` (`<= 512` rows) scaled to `valid_count`:
/// `prefix_table_wire + dense_ids_wire + best_radix_residual_wire`. Evaluates every LCP level and
/// Case-B outlier candidate on exact wire bytes so uneven deeper splits never break uniform
/// `SkeletonNibble16` tails.
fn score_candidate_prefixes<'a>(
    strided: &[&'a [u8]],
    kept: &[&'a [u8]],
    valid_count: usize,
) -> Option<u64> {
    let matcher = PrefixHashMatcher::from_slices(kept);
    let mut stripped: Vec<&'a [u8]> = Vec::with_capacity(strided.len());
    let mut total_tail = 0usize;
    let mut used_empty = false;
    for &row in strided {
        let tail = match matcher.match_slices(row, kept) {
            Some((plen, _)) => &row[plen..],
            None => {
                used_empty = true;
                row
            }
        };
        total_tail += tail.len();
        stripped.push(tail);
    }
    let prefix_count = kept.len() + usize::from(used_empty);
    if total_tail == 0 || prefix_count < 2 || (!used_empty && kept.len() < 2) {
        return None;
    }
    let tail_slice = stripped.as_slice();
    let tail_sample = RadixSample::from_source(&tail_slice);
    let rc = estimate_best_radix_count(
        &tail_slice,
        &tail_sample,
        None,
        RadixCountScale {
            sample_bytes: total_tail as u64,
            target_row_count: narrow(valid_count),
            valid_count: narrow(valid_count),
            scale: (valid_count as f64) / (strided.len() as f64),
        },
    )?;
    let total_prefix_bytes: usize = kept.iter().map(|p| p.len()).sum();
    let prefix_table_wire =
        wire_cost::radix_multi_prefix_table_wire_len(prefix_count, total_prefix_bytes);
    let bit_width = (prefix_count - 1).ilog2() as usize + 1;
    let ids_wire = valid_count.saturating_mul(bit_width).div_ceil(8);
    Some(((prefix_table_wire + ids_wire) as u64) + rc.wire_len)
}

#[inline]
fn children_gain(
    sorted: &[BranchInterval],
    parent: BranchInterval,
    cs: &[usize],
) -> (usize, usize) {
    let mut child_rows = 0usize;
    let mut extra_bytes = 0usize;
    for &c in cs {
        let count = sorted[c].count();
        child_rows += count;
        extra_bytes += (sorted[c].height() - parent.height()) * count;
    }
    (child_rows, extra_bytes)
}

#[inline]
fn push_unpromoted_children(cs: &[usize], promoted: &mut [bool], next: &mut Vec<usize>) {
    for &c in cs {
        if !promoted[c] {
            promoted[c] = true;
            next.push(c);
        }
    }
}

fn expand_frontier_step(
    frontier: Vec<usize>,
    sorted: &[BranchInterval],
    children: &[Vec<usize>],
    promoted: &mut [bool],
    total_strided: usize,
    low_fanout: bool,
) -> (Vec<usize>, bool) {
    let mut expanded_any = false;
    let mut next = Vec::with_capacity(frontier.len());
    let mut cur_len = frontier.len();
    for u in frontier {
        let cs = &children[u];
        if cs.is_empty() {
            next.push(u);
            continue;
        }
        let u_iv = sorted[u];
        let (child_rows, extra_bytes) = children_gain(sorted, u_iv, cs);
        let new_children = cs.iter().filter(|&&c| !promoted[c]).count();
        let fits = cur_len - 1 + new_children <= MULTI_PREFIX_CANDIDATES_MAX;
        if low_fanout {
            if fits && cs.len() <= 4 && child_rows * 100 >= u_iv.count() * 98 {
                cur_len = cur_len - 1 + new_children;
                push_unpromoted_children(cs, promoted, &mut next);
                expanded_any = true;
            } else {
                next.push(u);
            }
            continue;
        }
        let retains_cov = child_rows * 100 >= u_iv.count() * FRONTIER_CHILD_COVERAGE_PERCENT_MIN;
        let has_multibyte_gc = cs.len() <= 8
            && child_rows * 100 >= u_iv.count() * 98
            && cs.iter().any(|&c| {
                let gcs = &children[c];
                if gcs.is_empty() {
                    return false;
                }
                let (gc_rows, gc_extra) = children_gain(sorted, sorted[c], gcs);
                gc_rows * 100 >= sorted[c].count() * FRONTIER_CHILD_COVERAGE_PERCENT_MIN
                    && gc_extra >= 2 * gc_rows
            });
        if fits && retains_cov && (extra_bytes >= 2 * child_rows || has_multibyte_gc) {
            cur_len = cur_len - 1 + new_children;
            push_unpromoted_children(cs, promoted, &mut next);
            expanded_any = true;
        } else {
            next.push(u);
            if !retains_cov {
                for &c in cs {
                    if !promoted[c]
                        && cur_len < MULTI_PREFIX_CANDIDATES_MAX
                        && sorted[c].height() - u_iv.height() >= 2
                        && sorted[c].count() * 20 >= total_strided
                    {
                        promoted[c] = true;
                        next.push(c);
                        cur_len += 1;
                        expanded_any = true;
                    }
                }
            }
        }
    }
    assert_eq!(cur_len, next.len(), "frontier length tracks pushed nodes");
    (next, expanded_any)
}

/// Build the sorted LCP interval tree in one `O(M)` stack pass, returning
/// `(sorted_intervals, initial_root_frontier, children_by_node)`.
fn build_lcp_hierarchy(
    intervals: &[BranchInterval],
) -> (Vec<BranchInterval>, Vec<usize>, Vec<Vec<usize>>) {
    let mut sorted = intervals.to_vec();
    sorted.sort_unstable_by_key(|iv| (iv.start(), Reverse(iv.end()), iv.height()));
    let mut frontier = Vec::new();
    let mut children = vec![Vec::new(); sorted.len()];
    let mut stack: Vec<usize> = Vec::with_capacity(32);
    for (idx, iv) in sorted.iter().enumerate() {
        while stack
            .last()
            .is_some_and(|&top| sorted[top].end() < iv.end())
        {
            stack.pop();
        }
        if let Some(&parent) = stack.last() {
            children[parent].push(idx);
        } else {
            frontier.push(idx);
        }
        stack.push(idx);
    }
    if frontier.len() > MULTI_PREFIX_CANDIDATES_MAX {
        frontier.sort_unstable_by_key(|&u| Reverse(sorted[u].count()));
        frontier.truncate(MULTI_PREFIX_CANDIDATES_MAX);
    }
    (sorted, frontier, children)
}

/// Build the LCP parent-child hierarchy in one `O(M)` stack pass and visit valid candidate prefix
/// sets across top-down expansion levels (plus one final low-fanout 1-byte delimiter split).
fn visit_lcp_frontiers<'a>(
    intervals: &[BranchInterval],
    slices: &[&'a [u8]],
    total_strided: usize,
    require_multi_chunk: bool,
    mut on_frontier: impl FnMut(Vec<&'a [u8]>),
) {
    let (sorted, mut frontier, children) = build_lcp_hierarchy(intervals);

    let mut covered = vec![false; slices.len()];
    let mut emit = |nodes: &[usize]| {
        covered.fill(false);
        let mut single_chunk_rows = 0usize;
        let mut kept = Vec::with_capacity(nodes.len());
        for &u in nodes {
            let iv = sorted[u];
            if require_multi_chunk && iv.span() == 0 {
                single_chunk_rows += iv.count();
            }
            kept.push(&slices[iv.start()][..iv.height()]);
            covered[iv.start()..iv.end()].fill(true);
        }
        // Reject frontiers where > 5% of sampled rows belong to single-chunk intervals (`span == 0`)
        // on chunked subsamples, and require `>= 85%` coverage plus `prefix_count >= 2`.
        if require_multi_chunk && single_chunk_rows * 20 > total_strided {
            return;
        }
        let covered_rows = covered.iter().filter(|&&b| b).count();
        if covered_rows * 100 >= total_strided * MULTI_PREFIX_COVERAGE_PERCENT_MIN
            && (kept.len() >= 2 || covered_rows < total_strided)
        {
            on_frontier(kept);
        }
    };

    let mut promoted = vec![false; sorted.len()];
    for &u in &frontier {
        promoted[u] = true;
    }

    emit(&frontier);
    for _ in 0..6 {
        let (next, expanded) = expand_frontier_step(
            frontier,
            &sorted,
            &children,
            &mut promoted,
            total_strided,
            false,
        );
        frontier = next;
        if !expanded {
            break;
        }
        emit(&frontier);
    }
    let (low_fanout, expanded) = expand_frontier_step(
        frontier,
        &sorted,
        &children,
        &mut promoted,
        total_strided,
        true,
    );
    if expanded {
        emit(&low_fanout);
    }
}

/// Case B: when `>= 75%` of non-empty sampled rows fit a 16- or 64-byte radix alphabet and the
/// remaining non-radix outliers collapse into `1..=32` repeated exact strings, emit those repeated
/// outlier strings as prefixes (IDs `1..=K`, stripping them to `""`) with ID `0 = ""` for the
/// radix rows.
fn discover_outlier_prefixes<'a>(strided: &[&'a [u8]]) -> Vec<Vec<&'a [u8]>> {
    let mut row_masks: Vec<[u64; 4]> = Vec::with_capacity(strided.len());
    let mut byte_row_hits = [0u32; 256];
    for &row in strided {
        let mut mask = [0u64; 4];
        for &b in row.iter().take(TRAINING_SAMPLE_CHUNK_BYTES_MAX) {
            mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
        }
        for (w, &word) in mask.iter().enumerate() {
            let mut rem = word;
            while rem != 0 {
                let bit = rem.trailing_zeros() as usize;
                byte_row_hits[(w << 6) | bit] += 1;
                rem &= rem - 1;
            }
        }
        row_masks.push(mask);
    }
    let mut ranked: Vec<(u8, u32)> = byte_row_hits
        .iter()
        .enumerate()
        .filter_map(|(b, &c)| (c > 0).then_some((narrow(b), c)))
        .collect();
    ranked.sort_unstable_by_key(|&(b, c)| (Reverse(c), b));

    let mut out = Vec::new();
    for k in [16usize, 64usize] {
        if ranked.len() <= k {
            continue;
        }
        let mut alpha_mask = [0u64; 4];
        for &(b, _) in ranked.iter().take(k) {
            alpha_mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
        }
        let mut matching = 0usize;
        let mut outlier_counts: HashMap<&'a [u8], u32> = HashMap::new();
        for (&row, mask) in strided.iter().zip(&row_masks) {
            let fits = (0..4).all(|w| (mask[w] & !alpha_mask[w]) == 0);
            if fits {
                matching += 1;
            } else if row.len() <= MULTI_PREFIX_LEN_MAX {
                *outlier_counts.entry(row).or_insert(0) += 1;
            }
        }
        if matching * 100 < strided.len() * OUTLIER_RADIX_MAJORITY_PERCENT_MIN
            || matching == strided.len()
        {
            continue;
        }
        let mut repeated: Vec<(&'a [u8], u32)> = outlier_counts
            .into_iter()
            .filter(|&(_, freq)| freq >= 2)
            .collect();
        if repeated.is_empty() {
            continue;
        }
        repeated.sort_unstable_by(|&(pa, fa), &(pb, fb)| fb.cmp(&fa).then_with(|| pa.cmp(pb)));
        repeated.truncate(OUTLIER_PREFIX_MAX);
        let covered_outliers: usize = repeated.iter().map(|&(_, f)| f as usize).sum();
        let uncovered = (strided.len() - matching).saturating_sub(covered_outliers);
        if uncovered * PFOR_ROWS_DIVISOR <= strided.len() {
            out.push(repeated.into_iter().map(|(p, _)| p).collect());
        }
    }
    out
}

/// Discover the lowest-wire-cost candidate prefix set across all Case-A LCP levels and Case-B
/// repeated-outlier sets on up to `DISCOVER_ROWS_MAX` coprime-strided non-empty sampled rows.
fn discover_candidate_prefixes<'a>(sample: &AnchorSample<'a>) -> Option<Vec<&'a [u8]>> {
    let valid_count = sample.valid_count();
    if valid_count < DISCOVER_ROWS_MIN {
        return None;
    }
    let (heads, require_multi_chunk) = collect_strided_tagged(sample);
    if heads.len() < DISCOVER_ROWS_MIN {
        return None;
    }
    let strided: Vec<&'a [u8]> = heads.iter().map(|&(r, _)| r).collect();

    let mut best: Option<(u64, Vec<&'a [u8]>)> = None;
    let mut consider = |kept: Vec<&'a [u8]>| {
        if let Some(score) = score_candidate_prefixes(&strided, &kept, valid_count)
            && best.as_ref().is_none_or(|&(cur, _)| score < cur)
        {
            best = Some((score, kept));
        }
    };

    // Case A: Unified row-head LCP miner (`min_len = 4`) across every expansion level.
    let min_hits = if heads.len() >= 32 { 3 } else { 2 };
    let mined = mine_branch_intervals(&heads, MULTI_PREFIX_LEN_MIN, MULTI_PREFIX_LEN_MAX, min_hits);
    if !mined.is_empty() {
        visit_lcp_frontiers(
            mined.intervals(),
            mined.slices(),
            strided.len(),
            require_multi_chunk,
            &mut consider,
        );
    }

    // Case B: Radix majority (>= 75%) + 1..=32 repeated non-radix outlier strings.
    for kept in discover_outlier_prefixes(&strided) {
        consider(kept);
    }

    best.map(|(_, kept)| kept)
}

// ================================================================================================
// Full-Block Multi-Prefix Assignment
// ================================================================================================

fn assign_multi_prefixes<'a, R: RowSource<'a>>(
    rows: &R,
    kept: &[&'a [u8]],
) -> Option<MultiPrefixAssignment<'a>> {
    let row_count = rows.len();
    let matcher = PrefixHashMatcher::from_slices(kept);
    let mut ids = Vec::with_capacity(row_count);
    let mut used_empty = false;
    let mut total_tail_bytes = 0u64;

    for row_index in 0..row_count {
        let Some(row) = rows.row_opt(row_index) else {
            ids.push(0);
            used_empty = true;
            continue;
        };
        if row.is_empty() {
            ids.push(0);
            used_empty = true;
            continue;
        }
        match matcher.match_slices(row, kept) {
            Some((plen, pi)) => {
                ids.push(narrow::<u32, _>(pi + 1));
                total_tail_bytes += (row.len() - plen) as u64;
            }
            None => {
                ids.push(0);
                used_empty = true;
                total_tail_bytes += row.len() as u64;
            }
        }
    }
    if total_tail_bytes == 0 {
        return None;
    }

    let prefixes: Vec<&'a [u8]> = if used_empty {
        let mut all = Vec::with_capacity(kept.len() + 1);
        all.push(&b""[..]);
        all.extend_from_slice(kept);
        all
    } else {
        if kept.len() < 2 {
            return None;
        }
        for id in &mut ids {
            *id -= 1;
        }
        kept.to_vec()
    };
    if prefixes.len() < 2 {
        return None;
    }

    let mini_ids = MiniBlockIds::encode(&ids, prefixes.len())?;
    let total_prefix_bytes: usize = prefixes.iter().map(|p| p.len()).sum();
    let aux_wire_bytes =
        wire_cost::radix_multi_prefix_table_wire_len(prefixes.len(), total_prefix_bytes)
            + mini_ids.indexed_wire_len();
    let prefixes_all_ascii = prefixes.iter().all(|p| p.is_ascii());

    Some(MultiPrefixAssignment {
        prefixes,
        ids,
        mini_ids,
        total_tail_bytes,
        aux_wire_bytes: narrow(aux_wire_bytes),
        prefixes_all_ascii,
    })
}

#[cfg(test)]
mod tests {
    use super::super::inspect::{GOLDEN_RATIO_64, smooth_chunk_count};
    use super::*;
    use crate::util::input::SliceRows;
    use crate::{CodecConfig, DecodeOptions, FrseCodec, FrsePage};

    #[test]
    fn adaptive_chunk_sampling_and_zero_bpe_plan_stay_bounded() {
        let storage: Vec<[u8; 8]> = (0..262_144usize)
            .map(|i| (i as u64).to_le_bytes())
            .collect();
        let all_refs: Vec<&[u8]> = storage.iter().map(<[u8; 8]>::as_slice).collect();
        let config = CodecConfig::default();

        for row_count in [4_096usize, 16_384, 65_536, 262_144] {
            let expected_chunks = smooth_chunk_count(row_count, row_count, row_count * 8);
            let sample =
                AnchorSample::collect(&SliceRows::new(&all_refs[..row_count], None).expect("rows"));
            assert_eq!(sample.chunk_count as usize, expected_chunks);
            assert_eq!(sample.sampled_slots as usize, expected_chunks * CHUNK_ROWS);
            assert_ne!(
                plan_block(&sample, &config, WholeDictionaryCandidate::Included),
                BlockPlan::WholeDictionary
            );
        }
    }

    #[test]
    fn tier0_picks_repeated_urls_and_rejects_high_unique_random_bimodal() {
        let config = CodecConfig::default();

        // 1. Repeated Twitter-style URLs (~20% distinct, long shared prefix -> AppsStorefree class)
        //    must pick WholeDictionary.
        let url_pool: Vec<Vec<u8>> = (0..800usize)
            .map(|i| {
                format!(
                    "http://twitter.com/AppsStorefree/status/{:018}",
                    100_000_000_000_000_000u64 + (i as u64) * 7919
                )
                .into_bytes()
            })
            .collect();
        let repeated_urls: Vec<&[u8]> = (0..4_096usize)
            .map(|i| url_pool[(i * 13) % url_pool.len()].as_slice())
            .collect();
        let url_sample =
            AnchorSample::collect(&SliceRows::new(&repeated_urls, None).expect("rows"));
        assert_eq!(
            plan_block(&url_sample, &config, WholeDictionaryCandidate::Included),
            BlockPlan::WholeDictionary,
            "repeated URLs with strong sorted-dict prefix sharing must pick WholeDictionary"
        );

        // 2. Bimodal 30% hot short enum + 70% unique high-entropy strings (no shared prefix) must
        //    reject WholeDictionary.
        let mut h = 0xD1B5_4A32_D192_ED03u64;
        let bimodal_storage: Vec<Vec<u8>> = (0..16_384usize)
            .map(|i| {
                h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                if (h >> 56) % 10 < 3 {
                    format!("hot_{:02}", (h >> 32) % 4).into_bytes()
                } else {
                    let mut row = Vec::with_capacity(24);
                    let mut x = (i as u64 + 1).wrapping_mul(GOLDEN_RATIO_64);
                    for _ in 0..24 {
                        x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        row.push(b'!' + ((x >> 56) as u8 % 90));
                    }
                    row
                }
            })
            .collect();
        let bimodal_refs: Vec<&[u8]> = bimodal_storage.iter().map(Vec::as_slice).collect();
        let bimodal_sample =
            AnchorSample::collect(&SliceRows::new(&bimodal_refs, None).expect("rows"));
        assert_ne!(
            plan_block(&bimodal_sample, &config, WholeDictionaryCandidate::Included),
            BlockPlan::WholeDictionary,
            "30% hot + 70% unique prefix-free bimodal block must reject WholeDictionary"
        );
    }

    #[test]
    fn tiny_incompressible_block_sets_skip_symbol_while_compressible_single_row_trains() {
        let config = CodecConfig::default();

        // Tiny 4-row distinct ASCII block (24 B total, 20 distinct bytes): sym_wire_floor >= 64 > 24.
        let tiny: &[&[u8]] = &[b"abcdef", b"ghijkl", b"mnopqr", b"stuvwx"];
        let tiny_sample = AnchorSample::collect(&SliceRows::new(tiny, None).expect("rows"));
        assert_eq!(
            plan_block(&tiny_sample, &config, WholeDictionaryCandidate::Included),
            BlockPlan::Framed(FramedPlan::Direct { skip_symbol: true })
        );

        // Single 256-byte repetitive row (1 distinct byte): sym_wire_floor = 38 << 256 -> trains!
        let rep = vec![b'a'; 256];
        let single: &[&[u8]] = &[rep.as_slice()];
        let single_sample = AnchorSample::collect(&SliceRows::new(single, None).expect("rows"));
        assert_eq!(
            plan_block(&single_sample, &config, WholeDictionaryCandidate::Included),
            BlockPlan::Framed(FramedPlan::Direct { skip_symbol: false })
        );
    }

    #[test]
    fn byte_budgeted_sampling_caps_long_strings_and_roundtrips_small_and_large_rows() {
        let mut h = GOLDEN_RATIO_64;
        let long_storage: Vec<Vec<u8>> = (0..64)
            .map(|i| {
                let mut row = Vec::with_capacity(65_536);
                let header = format!("{{\"doc_id\":{i:04},\"payload\":\"");
                row.extend_from_slice(header.as_bytes());
                while row.len() + 2 < 65_536 {
                    h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    row.push(32 + ((h >> 56) as u8 % 95));
                }
                row.extend_from_slice(b"\"}");
                row
            })
            .collect();
        let long_refs: Vec<&[u8]> = long_storage.iter().map(Vec::as_slice).collect();
        let long_sample = AnchorSample::collect(&SliceRows::new(&long_refs, None).expect("rows"));
        assert_eq!(long_sample.sampled_slots as usize, 64);

        let codec = FrseCodec::default();
        let long_buf = codec.encode(&long_refs).expect("long encode");
        let long_decoded =
            FrsePage::open(long_buf.as_bytes(), &DecodeOptions::new()).expect("wire");
        let (mut data, mut offsets) = (Vec::new(), Vec::new());
        long_decoded.decode().all(&mut data, &mut offsets);
        for (i, &expected) in long_refs.iter().enumerate() {
            assert_eq!(
                &data[offsets[i] as usize..offsets[i + 1] as usize],
                expected,
                "64 KiB row {i} mismatch"
            );
        }

        let small_storage: Vec<Vec<u8>> = (0..64)
            .map(|i| {
                format!("https://api.example.com/v2/items/record-{i:04}-small-block-row")
                    .into_bytes()
            })
            .collect();
        let small_refs: Vec<&[u8]> = small_storage.iter().map(Vec::as_slice).collect();
        let small_buf = codec.encode(&small_refs).expect("small encode");
        let small_decoded =
            FrsePage::open(small_buf.as_bytes(), &DecodeOptions::new()).expect("wire");
        data.clear();
        offsets.clear();
        small_decoded.decode().all(&mut data, &mut offsets);
        for (i, &expected) in small_refs.iter().enumerate() {
            assert_eq!(
                &data[offsets[i] as usize..offsets[i + 1] as usize],
                expected,
                "4 KiB row {i} mismatch"
            );
        }
    }

    #[test]
    fn small_10row_10kib_dup_json_picks_whole_dictionary() {
        let make_json = |id: usize| -> Vec<u8> {
            let mut doc = format!("{{\"template_id\":{id},\"items\":[");
            while doc.len() < 10_000 {
                doc.push_str("{\"k\":\"value\",\"n\":12345},");
            }
            doc.push_str("{\"end\":true}]}");
            doc.into_bytes()
        };
        let a = make_json(1);
        let b = make_json(2);
        let rows: Vec<&[u8]> = (0..10)
            .map(|i| {
                if i % 2 == 0 {
                    a.as_slice()
                } else {
                    b.as_slice()
                }
            })
            .collect();

        let buf = FrseCodec::default().encode(&rows).expect("encode");
        assert_eq!(
            buf.as_page().anchor_mode(),
            AnchorMode::WholeDictionary,
            "10 x 10 KiB duplicated JSON must pick WholeDictionary"
        );
        let page = FrsePage::open(buf.as_bytes(), &DecodeOptions::new()).expect("open");
        let (mut data, mut offsets) = (Vec::new(), Vec::new());
        page.decode().all(&mut data, &mut offsets);
        for (i, &expected) in rows.iter().enumerate() {
            assert_eq!(
                &data[offsets[i] as usize..offsets[i + 1] as usize],
                expected
            );
        }
    }

    #[test]
    fn tier1_short_circuits_clean_radix_and_handles_shift_fallback() {
        let config = CodecConfig::default();
        let mut h = GOLDEN_RATIO_64;
        let hex = b"0123456789abcdef";
        let hex_storage: Vec<Vec<u8>> = (0..4_096usize)
            .map(|_| {
                (0..64)
                    .map(|_| {
                        h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        hex[(h >> 60) as usize]
                    })
                    .collect()
            })
            .collect();
        let hex_refs: Vec<&[u8]> = hex_storage.iter().map(Vec::as_slice).collect();
        let hex_sample = AnchorSample::collect(&SliceRows::new(&hex_refs, None).expect("rows"));
        let (plan, prebuilt) = plan_block_for_encode(
            &hex_sample,
            &config,
            WholeDictionaryCandidate::Included,
            false,
        );
        assert!(matches!(plan, BlockPlan::Framed(FramedPlan::RadixFast(_))));
        assert!(matches!(prebuilt, Some(PrebuiltRadixPlan::DirectPlain(_))));

        // Distribution shift: first 80% pure 64B hex, last 20% non-hex UTF-8 text.
        // Even if the sample picks `DirectPlain`, full-block encode must roll back cleanly.
        let mut shift_storage = hex_storage;
        for row in shift_storage.iter_mut().skip(3_200) {
            *row = b"shifted-non-hex-utf8-payload-\xE2\x9C\x93-fallback-test".to_vec();
        }
        let shift_refs: Vec<&[u8]> = shift_storage.iter().map(Vec::as_slice).collect();
        let buf = FrseCodec::default()
            .encode(&shift_refs)
            .expect("encode shift");
        let page = FrsePage::open(buf.as_bytes(), &DecodeOptions::new()).expect("open shift");
        let (mut data, mut offsets) = (Vec::new(), Vec::new());
        page.decode().all(&mut data, &mut offsets);
        for (i, &expected) in shift_refs.iter().enumerate() {
            assert_eq!(
                &data[offsets[i] as usize..offsets[i + 1] as usize],
                expected
            );
        }
    }

    #[test]
    fn tier2_delta16_fragmentation_prefers_direct_on_short_lcp_and_keeps_prefix_heavy() {
        let config = CodecConfig::default().with_whole_dictionary(false);

        // 1. Short-LCP sorted handles (`~15%` adjacent overlap, mid-word splits, no exact dups):
        //    must prefer `Direct` over `Delta16` to avoid BPE phrase fragmentation.
        let mut h = 0xCAFE_BABE_DEAD_BEEFu64;
        let alpha = b"abcdefghijklmnopqrstuvwxyz";
        let mut handles: Vec<Vec<u8>> = (0..2_048usize)
            .map(|i| {
                let mut row = Vec::with_capacity(28);
                for _ in 0..16 {
                    h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    row.push(alpha[((h >> 56) as usize) % alpha.len()]);
                }
                row.extend_from_slice(format!("_user_{:04}", i).as_bytes());
                row
            })
            .collect();
        handles.sort();
        handles.dedup();
        let handle_refs: Vec<&[u8]> = handles.iter().map(Vec::as_slice).collect();
        let handle_sample =
            AnchorSample::collect(&SliceRows::new(&handle_refs, None).expect("rows"));
        assert!(
            handle_sample.delta16_saved_bytes > 0 && handle_sample.delta16_split_rows > 0,
            "short-LCP handles must exercise mid-row Delta16 splits"
        );
        assert!(
            matches!(
                plan_block(&handle_sample, &config, WholeDictionaryCandidate::Excluded),
                BlockPlan::Framed(FramedPlan::Direct { .. })
            ),
            "short-LCP sorted handles must prefer Direct over Delta16"
        );

        // 2. Prefix-heavy sorted warehouse paths with variable-length non-radix text tails
        //    (`~65%` post-const_prefix overlap): must keep Tier-2 `Delta16`.
        let exts = [
            "summary.parquet",
            "metrics_hourly.json",
            "audit_v2.csv",
            "events_stream.arrow",
        ];
        let mut paths: Vec<Vec<u8>> = (0..2_048usize)
            .map(|i| {
                let grp = i / 16;
                format!(
                    "/warehouse/tenant-{grp:03}_cluster-{:02}/dataset-{:02}/partition-{:02}/chunk-{i:05}_{}",
                    (grp * 17) % 97,
                    (i / 8) % 16,
                    (i / 4) % 8,
                    exts[(i * 7 + grp) % exts.len()]
                )
                .into_bytes()
            })
            .collect();
        paths.sort();
        let path_refs: Vec<&[u8]> = paths.iter().map(Vec::as_slice).collect();
        let path_sample = AnchorSample::collect(&SliceRows::new(&path_refs, None).expect("rows"));
        let path_plan = plan_block(&path_sample, &config, WholeDictionaryCandidate::Excluded);
        assert!(
            matches!(path_plan, BlockPlan::Framed(FramedPlan::Delta16 { .. })),
            "prefix-heavy sorted paths must keep Delta16, got {path_plan:?}"
        );
    }

    #[test]
    fn tier0_sorted_run_tiny_enum_picks_whole_dictionary() {
        let config = CodecConfig::default();
        // `transcript_support_level`-style sorted-run tiny enum (1-4 B labels in ~128-row runs):
        // Tier 0 must price Delta16's standalone 16-row leaders + `plen` + `tok_counts` honestly
        // so `WholeDictionary` (`MiniBlockIds` RLE-collapsing 64-row constant runs) wins.
        let labels: [&[u8]; 6] = [b"tsl1", b"tsl2", b"tsl3", b"tsl4", b"tsl5", b"tsNA"];
        let rows: Vec<&[u8]> = (0..16_384usize)
            .map(|i| labels[(i / 128) % labels.len()])
            .collect();
        let sample = AnchorSample::collect(&SliceRows::new(&rows, None).expect("rows"));
        assert_eq!(
            plan_block(&sample, &config, WholeDictionaryCandidate::Included),
            BlockPlan::WholeDictionary,
            "sorted-run tiny enum must pick WholeDictionary instead of Delta16+Raw"
        );
        let buf = FrseCodec::default().encode(&rows).expect("encode enum");
        assert_eq!(buf.as_page().anchor_mode(), AnchorMode::WholeDictionary);
    }

    #[test]
    fn tier0_and_post_dedup_reject_high_distinct_bimodal_with_giant_outlier() {
        use super::super::deduplicate_whole_dictionary_rows;

        let config = CodecConfig::default();
        // ~93% distinct short rows (~20 B) + a single 600 KB outlier blob (LoDa class).
        // Even if the stratified sample misses the 600 KB outlier, scaling `exact_total_raw_bytes`
        // by the sample retention ratio keeps Tier-0 honest, and post-dedup mirrors the guard.
        let mut storage: Vec<Vec<u8>> = (0..4_096usize)
            .map(|i| {
                let id = if i % 14 == 0 { i / 14 } else { 10_000 + i };
                format!("loc_tag_{id:08}_xyz").into_bytes()
            })
            .collect();
        let mut outlier = Vec::with_capacity(600_000);
        let mut x = GOLDEN_RATIO_64;
        for _ in 0..600_000 {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            outlier.push(b'a' + ((x >> 56) as u8 % 26));
        }
        // Place the outlier at an index outside the first chunk so stratified sampling can miss it.
        storage[2_017] = outlier;

        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let rows = SliceRows::new(&refs, None).expect("rows");
        let sample = AnchorSample::collect(&rows);
        assert_ne!(
            plan_block(&sample, &config, WholeDictionaryCandidate::Included),
            BlockPlan::WholeDictionary,
            "93%-distinct bimodal block with 600 KB outlier must reject WholeDictionary in Tier 0"
        );
        assert!(
            deduplicate_whole_dictionary_rows(&rows).is_none(),
            "post-dedup high-uniqueness guard must also reject 93%-distinct bimodal outlier block"
        );
    }

    fn synthetic_twimg_urls(count: usize) -> Vec<Vec<u8>> {
        let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-~.";
        let exts = [
            "_normal.jpeg",
            "_bigger.png",
            "_mini.jpg",
            "_profile.webp",
            "_400x400.JPG",
        ];
        let mut h = GOLDEN_RATIO_64;
        let mut urls: Vec<Vec<u8>> = (0..count)
            .map(|i| {
                let id = 378_800_000_000_000_000u64 + (i as u64) * 97_531;
                let slug: String = (0..24 + (i % 15))
                    .map(|_| {
                        h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        char::from(alphabet[(h >> 56) as usize % alphabet.len()])
                    })
                    .collect();
                let ext = exts[i % exts.len()];
                format!("https://pbs.twimg.com/profile_images/{id}/{slug}{ext}").into_bytes()
            })
            .collect();
        urls.sort();
        urls
    }

    #[test]
    fn sorted_unique_dict_page_selects_delta16_for_variable_digit_urls() {
        let config = CodecConfig::default();
        // Sorted unique `pbs.twimg.com`-style URLs: after `const_prefix` strips
        // `"https://pbs.twimg.com/profile_images/"`, adjacent sorted entries share ~10-12 leading
        // variable digits (`~18-20%` of the ~60B body, below the top-level 25% / 16B cliffs)
        // followed by variable-length mixed-alphabet filenames (so Tier 2 decides, not Radix).
        let unique_urls = synthetic_twimg_urls(2_048);
        let unique_refs: Vec<&[u8]> = unique_urls.iter().map(Vec::as_slice).collect();
        let dict_sample = AnchorSample::collect(&SliceRows::new(&unique_refs, None).expect("rows"));
        let framed_cfg = config.with_whole_dictionary(false);
        let (sorted_plan, _) = plan_block_for_encode(
            &dict_sample,
            &framed_cfg,
            WholeDictionaryCandidate::Excluded,
            true,
        );
        assert!(matches!(
            sorted_plan,
            BlockPlan::Framed(FramedPlan::Delta16 { .. })
        ));
        let (top_level_plan, _) = plan_block_for_encode(
            &dict_sample,
            &framed_cfg,
            WholeDictionaryCandidate::Excluded,
            false,
        );
        assert!(matches!(
            top_level_plan,
            BlockPlan::Framed(FramedPlan::Direct { .. })
        ));

        let repeated: Vec<&[u8]> = (0..12_288usize)
            .map(|i| {
                if i % 3 == 0 {
                    unique_refs[(i * 7) % 128]
                } else {
                    unique_refs[(i / 3) % unique_refs.len()]
                }
            })
            .collect();
        let buf = FrseCodec::default()
            .encode(&repeated)
            .expect("encode repeated twimg URLs");
        let page = FrsePage::open(buf.as_bytes(), &DecodeOptions::new()).expect("open");
        assert_eq!(page.anchor_mode(), AnchorMode::WholeDictionary);
        let crate::page::layout::ValidatedLayout::WholeDictionary { dict_layout, .. } =
            crate::page::layout::ValidatedLayout::parse(buf.as_bytes()).expect("parsed layout")
        else {
            panic!("expected WholeDictionary layout");
        };
        assert_eq!(dict_layout.header.anchor_mode, AnchorMode::Delta16);
        let (mut data, mut offsets) = (Vec::new(), Vec::new());
        page.decode().all(&mut data, &mut offsets);
        for (i, &expected) in repeated.iter().enumerate() {
            assert_eq!(
                &data[offsets[i] as usize..offsets[i + 1] as usize],
                expected
            );
        }
    }

    #[test]
    fn delta16_small_block_with_dropped_const_prefix_does_not_skip_symbol() {
        // 16 rows sharing a 500-byte repetitive prefix (`"a" * 500`) plus two 8-row local groups
        // so `Delta16` wins Tier 2 without needing `force_delta16`, while `delta16_const_prefix`
        // drops `const_prefix` (`leaders = 1`, `1 * 500 <= 4 + 500`). Row 0's leader residual
        // retains all 500 `"a"` bytes, so `symbol_cannot_amortize_exact` must NOT set
        // `skip_symbol = true`.
        let shared = b"a".repeat(500);
        let rows: Vec<Vec<u8>> = (0..16usize)
            .map(|i| {
                let mut row = shared.clone();
                let group = if i < 8 {
                    "alpha_shared_segment_"
                } else {
                    "beta__shared_segment_"
                };
                row.extend_from_slice(format!("{group}{i:02}").as_bytes());
                row
            })
            .collect();
        let refs: Vec<&[u8]> = rows.iter().map(Vec::as_slice).collect();
        let config = CodecConfig::default().with_whole_dictionary(false);
        let buf = FrseCodec::with_config(config)
            .encode(&refs)
            .expect("encode 16-row Delta16 block");
        let page = buf.as_page();
        assert_eq!(page.anchor_mode(), AnchorMode::Delta16);
        assert_eq!(
            page.residual_mode(),
            ResidualMode::Symbol,
            "Delta16 leader retaining dropped 500-byte const_prefix must use Symbol, not Raw"
        );
    }

    #[cfg(feature = "ablation")]
    #[test]
    fn force_delta16_small_block_with_dropped_const_prefix_selects_symbol() {
        let shared = b"a".repeat(500);
        let rows: Vec<Vec<u8>> = (1..=16usize)
            .map(|i| {
                let mut row = shared.clone();
                row.extend_from_slice(format!("{i:04}").as_bytes());
                row
            })
            .collect();
        let refs: Vec<&[u8]> = rows.iter().map(Vec::as_slice).collect();
        let config = CodecConfig::default()
            .with_whole_dictionary(false)
            .with_force_delta16(true);
        let buf = FrseCodec::with_config(config)
            .encode(&refs)
            .expect("encode forced 16-row Delta16 block");
        let page = buf.as_page();
        assert_eq!(page.anchor_mode(), AnchorMode::Delta16);
        assert_eq!(
            page.residual_mode(),
            ResidualMode::Symbol,
            "forced 16-row Delta16 with dropped 500B const_prefix must choose Symbol"
        );
    }

    #[cfg(feature = "ablation")]
    #[test]
    fn force_delta16_does_not_block_tier1_direct_radix_on_sorted_unique_dict_page() {
        // Sorted-unique high-entropy 32-hex strings: minimal adjacent LCP (~1-2 bytes) so
        // `Direct + Nibble16` beats `Delta16 + Nibble16`. Under `force_delta16(true)`,
        // top-level (`is_sorted_unique = false`) blocks Direct Radix, whereas an embedded
        // `dict_page` (`is_sorted_unique = true`) must NOT be blocked by the ablation flag.
        let mut storage: Vec<Vec<u8>> = (0..128u64)
            .map(|i| {
                let a = i.wrapping_mul(GOLDEN_RATIO_64) ^ 0xA5A5_5A5A_1234_5678;
                let b = a.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                format!("{a:016x}{b:016x}").into_bytes()
            })
            .collect();
        storage.sort();
        storage.dedup();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let sample = AnchorSample::collect(&SliceRows::new(&refs, None).expect("rows"));
        let config = CodecConfig::default()
            .with_whole_dictionary(false)
            .with_force_delta16(true);

        let (dict_plan, _) =
            plan_block_for_encode(&sample, &config, WholeDictionaryCandidate::Excluded, true);
        assert!(
            matches!(
                dict_plan,
                BlockPlan::Framed(FramedPlan::RadixFast(est))
                    if est.anchor_mode == AnchorMode::Direct
            ),
            "sorted-unique dict_page must still admit Tier-1 Direct Radix under force_delta16, got {dict_plan:?}"
        );

        let (top_plan, _) =
            plan_block_for_encode(&sample, &config, WholeDictionaryCandidate::Excluded, false);
        assert!(
            !matches!(
                top_plan,
                BlockPlan::Framed(FramedPlan::RadixFast(est))
                    if est.anchor_mode == AnchorMode::Direct
            ),
            "top-level force_delta16 must still skip Tier-1 Direct Radix, got {top_plan:?}"
        );
    }

    use std::collections::HashSet;

    #[test]
    fn lcp_frontier_mixed_expansion_and_child_promotion_has_no_duplicate_prefixes() {
        // Root A (`"aaaa/"`) fully expands across two rounds (`"aaaa/sub1/"` -> `"aaaa/sub1/deep1/"`
        // and `"aaaa/sub1/deep2/"`, plus `"aaaa/sub2/"`).
        // Root B (`"bbbb/"`) does NOT retain >=85% coverage across branch children because half of
        // its rows diverge immediately, while the other half share heavy child `"bbbb/heavy/"`.
        // Across multiple rounds, `"bbbb/heavy/"` must be promoted once without duplicating it.
        let mut storage: Vec<Vec<u8>> = Vec::new();
        for i in 0..10u8 {
            let tag = i.wrapping_mul(17);
            storage.push(format!("aaaa/sub1/deep1/{tag:02x}").into_bytes());
            storage.push(format!("aaaa/sub1/deep2/{tag:02x}").into_bytes());
            storage.push(format!("aaaa/sub2/leaf/{tag:02x}").into_bytes());
        }
        for i in 0..15u8 {
            let tag = i.wrapping_mul(17);
            storage.push(format!("bbbb/heavy/{tag:02x}").into_bytes());
        }
        for i in 0..15u8 {
            // Unique first byte after `"bbbb/"` so these rows form no child branch interval.
            let ch = b'A' + i;
            storage.push(format!("bbbb/{}{i:02x}", ch as char).into_bytes());
        }
        let heads: Vec<(&[u8], u32)> = storage
            .iter()
            .enumerate()
            .map(|(idx, row)| (row.as_slice(), narrow(idx % 4)))
            .collect();
        let mined = mine_branch_intervals(&heads, MULTI_PREFIX_LEN_MIN, MULTI_PREFIX_LEN_MAX, 3);
        let mut emitted: Vec<Vec<&[u8]>> = Vec::new();
        visit_lcp_frontiers(
            mined.intervals(),
            mined.slices(),
            heads.len(),
            false,
            |kept| emitted.push(kept),
        );

        assert!(
            emitted.len() >= 3,
            "expected multi-round frontier expansion, got {} frontiers",
            emitted.len()
        );
        for frontier in &emitted {
            let unique: HashSet<&[u8]> = frontier.iter().copied().collect();
            assert_eq!(
                unique.len(),
                frontier.len(),
                "emitted frontier must not contain duplicate prefixes: {frontier:?}"
            );
        }
        assert!(
            emitted
                .iter()
                .any(|f| f.contains(&b"bbbb/heavy/".as_slice())
                    && f.contains(&b"aaaa/sub1/deep1/".as_slice())),
            "final frontier should contain both promoted heavy child and multi-round expanded sibling"
        );
    }

    #[test]
    fn lcp_frontier_sole_child_promotion_is_emitted_not_silently_dropped() {
        // Two roots (`"xxxx/"`, `"yyyy/"`) where neither retains >=85% child coverage, so no
        // sibling takes the full-replacement branch; `"xxxx/"` has one heavy child
        // `"xxxx/heavy_sub/"` (>= 5% of total rows, >= 2 bytes deeper). The promoted child must
        // set `expanded_any = true` and be emitted rather than silently discarded.
        let mut storage: Vec<Vec<u8>> = Vec::new();
        for i in 0..12u8 {
            let tag = i.wrapping_mul(17);
            storage.push(format!("xxxx/heavy_sub/{tag:02x}").into_bytes());
        }
        for i in 0..18u8 {
            let ch = b'A' + i;
            storage.push(format!("xxxx/{}{i:02x}", ch as char).into_bytes());
        }
        for i in 0..18u8 {
            let ch = b'A' + i;
            storage.push(format!("yyyy/{}{i:02x}", ch as char).into_bytes());
        }
        let heads: Vec<(&[u8], u32)> = storage
            .iter()
            .enumerate()
            .map(|(idx, row)| (row.as_slice(), narrow(idx % 4)))
            .collect();
        let mined = mine_branch_intervals(&heads, MULTI_PREFIX_LEN_MIN, MULTI_PREFIX_LEN_MAX, 3);
        let mut emitted: Vec<Vec<&[u8]>> = Vec::new();
        visit_lcp_frontiers(
            mined.intervals(),
            mined.slices(),
            heads.len(),
            false,
            |kept| emitted.push(kept),
        );

        assert!(
            emitted
                .iter()
                .any(|f| f.contains(&b"xxxx/heavy_sub/".as_slice())),
            "sole heavy-child promotion must be emitted rather than dropped: {emitted:?}"
        );
    }
}
