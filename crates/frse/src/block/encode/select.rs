//! Zero-BPE 3-tier orthogonal algebraic planner for Stage 1 anchor framing (`WholeDictionary`,
//! `Delta16`, `Direct`) and Tier-1 tail-filtered `Radix` fast paths.
//!
//! Runs in `< 50 µs` over [`AnchorSample`] without touching [`EncodeScratch`](crate::codecs::symbol::EncodeScratch)
//! or running any trial BPE:
//! - **Tier 0 (`WholeDictionary`):** Hard cardinality/byte/uniqueness gates followed by an
//!   algebraic wire comparison between recursive `WholeDictionary(MiniBlockIds + dict_page)` and
//!   post-`const_prefix` `Framed` pages.
//! - **Tier 1 (Prefix-Aware `Radix`):** Tail-alphabet-gated `CountingPforSink` pricing across
//!   `(const_prefix +) Direct`, `RadixMultiPrefix`, and `Delta16 (+ const_prefix)`, emitting
//!   immediately when the winner clears the unified Shannon bigram + 8-gram entropy gate.
//! - **Tier 2 (`Delta16` vs `Direct`):** Algebraic comparison pairing exact post-`const_prefix`
//!   `Delta16` prefix savings against `< 50 µs` zero-BPE `LongPrefix` savings estimation, plus an
//!   exact wire-floor guard skipping `SymbolTable::train` on tiny blocks that cannot amortize it.

use std::borrow::Cow;

use super::COMPACT_ANCHOR_MIN_BYTES;
use super::anchor::{delta16_const_prefix_worthwhile, for_each_delta16_group_row_stripped};
use super::inspect::{
    AnchorSample, CHUNK_ROWS, extrapolate_whole_dictionary_cardinality, scale_bytes,
};
use super::radix_prefix::{RadixMultiPrefixEstimate, estimate_radix_multi_prefix_sample_with_kept};
use super::residual::{
    PrebuiltRadix, RadixWireCount, count_radix4_wire_with_candidate, count_radix64_wire,
};
use crate::block::wire_cost::{self, FramedPrefixSpec};
use crate::block::{AnchorMode, DELTA16_GROUP_SIZE, ResidualMode};
use crate::codecs::radix::{RadixSample, discover_radix64_sample};
use crate::codecs::symbol::{
    LONG_PREFIX_CAP_U8, LONG_PREFIX_CAP_U12, LongPrefixSavingsEstimate, PHRASE_LEN_MAX,
    estimate_sample_savings,
};
use crate::config::{
    CodecConfig, WHOLE_DICTIONARY_ANCHOR_BYTES_MAX, WHOLE_DICTIONARY_MAX_DISTINCT,
};
use crate::util::input::RowSource;
use crate::util::{narrow, u64_to_usize};

/// Blocks below this estimated uncompressed byte volume cap `SymbolTable::train` rounds to 2 via
/// [`effective_block_config`](super::effective_block_config).
pub(super) const SMALL_BLOCK_BYTES_MAX: usize = 16 * 1024;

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
pub(in crate::block) enum WholeDictionaryCandidate {
    Included,
    /// `WholeDictionary` is excluded (recursive `dict_page` or mid-encode abort fallback).
    Excluded,
}

/// Zero-BPE wire estimate for a Tier-1 high-entropy `Radix` winner (`Direct`,
/// `const_prefix + Direct`, `RadixMultiPrefix`, or `Delta16`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::block) struct Tier1RadixEstimate {
    pub(in crate::block) anchor_mode: AnchorMode,
    pub(in crate::block) residual_mode: ResidualMode,
    pub(in crate::block) prefix: FramedPrefixSpec,
    pub(in crate::block) has_exceptions: bool,
    /// Estimated section payload bytes excluding `[4] ROW_LENS`, header/dir, validity, and
    /// checksum (includes optional `CONST_PREFIX` / `AUX` + `RADIX_META` + `RESIDUALS` +
    /// optional `EXCEPTIONS`).
    pub(in crate::block) payload_and_aux_wire_bytes: u64,
}

/// Framed (non-`WholeDictionary`) execution plan chosen by Tier 1 / Tier 2 of [`plan_block`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::block) enum FramedPlan {
    /// Tier 1 high-entropy `Radix` winner: emit directly at 500–1,000 MB/s without BPE.
    RadixFast(Tier1RadixEstimate),
    /// Tier 2 `Delta16` framed page (runs at most one `SymbolTable::train` unless `skip_symbol`).
    Delta16 { skip_symbol: bool },
    /// Tier 2 `Direct` framed page (runs at most one `SymbolTable::train` unless `skip_symbol`).
    Direct { skip_symbol: bool },
}

/// Pre-discovered Tier-1 fast-emit execution plan paired with [`FramedPlan::RadixFast`].
pub(in crate::block) enum PrebuiltRadixPlan<'a> {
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
pub(in crate::block) enum BlockPlan {
    /// Tier 0: Deduplicate rows into a recursive sorted `dict_page` + `MiniBlockIds`.
    /// On mid-encode budget abort, callers re-invoke [`plan_block`] with
    /// [`WholeDictionaryCandidate::Excluded`].
    WholeDictionary,
    /// Tier 1 / Tier 2 framed page.
    Framed(FramedPlan),
}

/// Result of counting the best `Radix4` / `Radix64` residual wire size via `CountingPforSink`
/// (shared between Tier 1 and `estimate.rs`).
#[derive(Clone, Copy)]
pub(super) struct RadixCountEstimate {
    pub(super) wire_len: u64,
    pub(super) mode: ResidualMode,
    pub(super) has_exceptions: bool,
    pub(super) high_entropy: bool,
}

/// Run the zero-BPE 3-tier orthogonal algebraic planner over `sample`, also returning any
/// pre-discovered Tier-1 [`PrebuiltRadixPlan`] so emission skips redundant Radix discovery.
#[must_use]
pub(in crate::block) fn plan_block_for_encode<'a>(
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
pub(in crate::block) fn plan_block(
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
    let (est_distinct_valid, est_unique_bytes) = extrapolate_whole_dictionary_cardinality(sample);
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

/// Scaling parameters for [`estimate_best_radix_count`] (fixed-width fields only).
#[derive(Clone, Copy)]
pub(super) struct RadixCountScale {
    pub(super) sample_bytes: u64,
    pub(super) target_row_count: u32,
    pub(super) valid_count: u32,
    pub(super) scale: f64,
}

#[inline]
fn scale_radix_count_estimate(
    wc: RadixWireCount,
    high_entropy: bool,
    scaling: RadixCountScale,
) -> RadixCountEstimate {
    let wire_len = wire_cost::radix_residual_wire_len(
        scaling.target_row_count as usize,
        wc.meta_bytes as usize,
        scale_bytes(u64_to_usize(wc.payload_bytes), scaling.scale),
        scale_bytes(u64_to_usize(wc.exception_wire_bytes), scaling.scale),
    ) as u64;
    RadixCountEstimate {
        wire_len,
        mode: wc.mode,
        has_exceptions: wc.exception_wire_bytes > 0,
        high_entropy,
    }
}

/// Count the best `Radix4` (`SkeletonNibble16` / `Nibble16`) or `Radix64` residual wire bytes for
/// `residual_rows` scaled by `scaling.scale`, also returning the winning [`PrebuiltRadix`] so
/// Tier-1 emission never re-runs discovery or entropy checks. Skips `Radix64` whenever `Radix4`
/// succeeds with zero exceptions (`16 + ceil(L/2) < 64 + ceil(3L/4)` for every `L >= 0`).
fn estimate_best_radix_count_with_candidate<'a, R: RowSource<'a>>(
    residual_rows: &R,
    radix_sample: &RadixSample<'_>,
    radix4_entropy_fallback: Option<&RadixSample<'_>>,
    scaling: RadixCountScale,
) -> Option<(RadixCountEstimate, PrebuiltRadix)> {
    let total_sample_bytes = u64_to_usize(scaling.sample_bytes);
    if total_sample_bytes == 0 || !radix_sample.tail_admits_radix(scaling.valid_count as usize) {
        return None;
    }
    let mut best: Option<(RadixCountEstimate, PrebuiltRadix)> = None;

    if let Some((wc, high_entropy, candidate)) = count_radix4_wire_with_candidate(
        residual_rows,
        radix_sample,
        radix4_entropy_fallback,
        total_sample_bytes,
    ) {
        best = Some((
            scale_radix_count_estimate(wc, high_entropy, scaling),
            PrebuiltRadix::Radix4(candidate),
        ));
    }

    // Exception-free 4-bit Radix strictly dominates 6-bit Radix64 (`16 + ceil(L/2) < 64 + ceil(3L/4)`).
    if best.as_ref().is_none_or(|(cur, _)| cur.has_exceptions)
        && let Some(candidate) = discover_radix64_sample(radix_sample)
    {
        let high_entropy = candidate.high_entropy;
        if let Some(wc) = count_radix64_wire(
            residual_rows,
            total_sample_bytes,
            total_sample_bytes,
            candidate.clone(),
        ) {
            let est = scale_radix_count_estimate(wc, high_entropy, scaling);
            if best
                .as_ref()
                .is_none_or(|(cur, _)| est.wire_len < cur.wire_len)
            {
                best = Some((est, PrebuiltRadix::Radix64(candidate)));
            }
        }
    }

    best
}

/// Count the best `Radix4` (`SkeletonNibble16` / `Nibble16`) or `Radix64` residual wire bytes for
/// `residual_rows` scaled by `scaling.scale`, preferring 4-bit Radix over 6-bit Radix when smaller.
/// Shared by Tier-1 planning and `estimate.rs`.
pub(super) fn estimate_best_radix_count<'a, R: RowSource<'a>>(
    residual_rows: &R,
    radix_sample: &RadixSample<'_>,
    radix4_entropy_fallback: Option<&RadixSample<'_>>,
    scaling: RadixCountScale,
) -> Option<RadixCountEstimate> {
    estimate_best_radix_count_with_candidate(
        residual_rows,
        radix_sample,
        radix4_entropy_fallback,
        scaling,
    )
    .map(|(est, _)| est)
}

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

#[cfg(test)]
mod tests {
    use super::super::inspect::{GOLDEN_RATIO_64, collect_anchor_sample, smooth_chunk_count};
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
                collect_anchor_sample(&SliceRows::new(&all_refs[..row_count], None).expect("rows"));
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
            collect_anchor_sample(&SliceRows::new(&repeated_urls, None).expect("rows"));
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
            collect_anchor_sample(&SliceRows::new(&bimodal_refs, None).expect("rows"));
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
        let tiny_sample = collect_anchor_sample(&SliceRows::new(tiny, None).expect("rows"));
        assert_eq!(
            plan_block(&tiny_sample, &config, WholeDictionaryCandidate::Included),
            BlockPlan::Framed(FramedPlan::Direct { skip_symbol: true })
        );

        // Single 256-byte repetitive row (1 distinct byte): sym_wire_floor = 38 << 256 -> trains!
        let rep = vec![b'a'; 256];
        let single: &[&[u8]] = &[rep.as_slice()];
        let single_sample = collect_anchor_sample(&SliceRows::new(single, None).expect("rows"));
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
        let long_sample = collect_anchor_sample(&SliceRows::new(&long_refs, None).expect("rows"));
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
        let hex_sample = collect_anchor_sample(&SliceRows::new(&hex_refs, None).expect("rows"));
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
            collect_anchor_sample(&SliceRows::new(&handle_refs, None).expect("rows"));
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
        let path_sample = collect_anchor_sample(&SliceRows::new(&path_refs, None).expect("rows"));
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
        let sample = collect_anchor_sample(&SliceRows::new(&rows, None).expect("rows"));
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
        use super::super::anchor::deduplicate_whole_dictionary_rows;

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
        let sample = collect_anchor_sample(&rows);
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
        let dict_sample = collect_anchor_sample(&SliceRows::new(&unique_refs, None).expect("rows"));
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
        let crate::block::layout::ValidatedLayout::WholeDictionary { dict_layout, .. } =
            crate::block::layout::ValidatedLayout::parse(buf.as_bytes()).expect("parsed layout")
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
        let sample = collect_anchor_sample(&SliceRows::new(&refs, None).expect("rows"));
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
}
