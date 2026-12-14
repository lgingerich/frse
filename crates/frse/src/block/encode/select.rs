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

use super::COMPACT_ANCHOR_MIN_BYTES;
use super::anchor::for_each_delta16_group_row_stripped;
use super::inspect::{
    AnchorSample, CHUNK_ROWS, extrapolate_whole_dictionary_cardinality, scale_bytes,
};
use super::radix_prefix::{RadixMultiPrefixEstimate, estimate_radix_multi_prefix_sample};
use super::residual::{RadixWireCount, count_radix4_wire, count_radix64_wire};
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
) -> BlockPlan {
    if sample.sampled_valid_count == 0 || sample.sampled_bytes == 0 || target_raw_bytes == 0 {
        return BlockPlan::Framed(FramedPlan::Direct { skip_symbol: false });
    }

    // Tier 0: Post-prefix algebraic WholeDictionary gate.
    if whole_dictionary == WholeDictionaryCandidate::Included
        && config.allow_whole_dictionary()
        && select_tier0_whole_dictionary(sample, config, target_row_count, target_raw_bytes)
    {
        return BlockPlan::WholeDictionary;
    }

    // Tier 1: Tail-filtered prefix-aware Radix (`CountingPforSink`, zero BPE).
    let deferred_radix = if config.allow_radix() && sample.tail_admits_radix() {
        match plan_tier1_radix(sample, target_row_count, target_raw_bytes, config) {
            Tier1Outcome::FastEmit(radix_fast) => {
                return BlockPlan::Framed(FramedPlan::RadixFast(radix_fast));
            }
            Tier1Outcome::Deferred(deferred) => deferred,
        }
    } else {
        Tier1Deferred::default()
    };

    // Tier 2: Algebraic `Delta16` vs `Direct` + exact wire-floor `skip_symbol` guard.
    BlockPlan::Framed(plan_tier2_framed(
        sample,
        target_row_count,
        target_raw_bytes,
        deferred_radix,
        config,
    ))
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
/// - Otherwise (structured prose/URLs/JSON/logs with bigram/phrase redundancy): `Symbol + LongPrefix`
///   ceiling (`3.5x`).
#[inline]
fn tier0_compressibility_upper_bound(body_distinct_bytes: u32, body_entropy_bits: f64) -> f64 {
    if body_entropy_bits > 7.2 {
        1.0
    } else if body_entropy_bits > 5.5 {
        1.5
    } else if body_distinct_bytes <= 16 && body_entropy_bits >= 2.8 {
        (8.0 / body_entropy_bits).min(2.5)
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
    allow_prefix_framing: bool,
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
    let dict_cp_len = if spec.allow_prefix_framing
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
    if !spec.allow_prefix_framing || sample.unique_rows.len() < 2 || sample_body_bytes == 0 {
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

/// Algebraic lower-bound wire cost of the best post-`const_prefix` `Framed` page (`Direct + Raw`,
/// `Direct + Symbol`, or `Delta16 + Symbol`) for Tier-0 comparison against `WholeDictionary`.
fn estimate_framed_algebraic_floor(
    sample: &AnchorSample<'_>,
    config: &CodecConfig,
    target_raw_bytes: usize,
    cp_len: usize,
    c_upper: f64,
) -> f64 {
    let cp_overhead = if cp_len > 0 { 4 + cp_len } else { 0 };
    let est_nonempty_rows = sample.estimated_nonempty_rows();
    let body_bytes = if cp_len > 0 {
        target_raw_bytes.saturating_sub(est_nonempty_rows.saturating_mul(cp_len))
    } else {
        target_raw_bytes
    };
    let est_nonempty_body_rows = if cp_len > 0 {
        sample.estimated_nonempty_body_rows()
    } else {
        est_nonempty_rows
    };
    let row_lens_wire = sample.estimated_row_lens_wire();
    let framed_overhead = wire_cost::header_and_dir_wire_len(3);
    // Irreducible `Symbol` wire framing beyond `header_and_dir(3) + row_lens`:
    // `4` (SymbolTable header) + `2 * |Sigma|` (single-byte fallback entries) + `4` (`stream_len`)
    // + `5` (minimum `IndexedPackedU32` token-offset header).
    let sym_min_overhead = 13 + 2 * (sample.body_distinct_bytes as usize);

    let w_framed_raw =
        (wire_cost::header_and_dir_wire_len(2) + cp_overhead + row_lens_wire + body_bytes) as f64;
    let direct_floor = ((body_bytes as f64) / c_upper).max(est_nonempty_body_rows as f64);
    let w_framed_direct =
        (framed_overhead + cp_overhead + row_lens_wire + sym_min_overhead) as f64 + direct_floor;
    let w_framed_delta16 = if config.allow_prefix_framing()
        && sample.delta16_saved_bytes > 0
        && sample.sampled_body_bytes > 0
    {
        let d16_saved_full = (body_bytes as f64) * (sample.delta16_saved_bytes as f64)
            / (sample.sampled_body_bytes as f64);
        let d16_res_bytes = ((body_bytes as f64) - d16_saved_full).max(0.0);
        let d16_zero_full = (est_nonempty_body_rows as f64)
            * (sample.delta16_zero_suffix_rows as f64)
            / (sample.sampled_nonempty_body_rows.max(1) as f64);
        let d16_nonempty_suffix_rows = ((est_nonempty_body_rows as f64) - d16_zero_full).max(0.0);
        let d16_floor = (d16_res_bytes / c_upper).max(d16_nonempty_suffix_rows);
        (framed_overhead + 4 + cp_overhead + row_lens_wire + sym_min_overhead) as f64
            + (sample.delta16_plen_wire_scaled as f64)
            + d16_floor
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
    let sample_unique_lens: Vec<u32> = sample
        .unique_rows
        .iter()
        .map(|row| narrow(row.len()))
        .collect();
    let dict_row_lens_est = wire_cost::estimate_indexed_packed_u32_slice_scaled(
        &sample_unique_lens,
        est_total_distinct,
    );
    let wd_overhead = wire_cost::header_and_dir_wire_len(2) + wire_cost::header_and_dir_wire_len(2);

    // Single constant non-empty string (`standard_cp_len` consumed the entire value): prefer
    // `WholeDictionary` whenever it shrinks raw bytes so callers get zero-copy `WholeDictView`
    // and `O(1)` dictionary pruning/filtering.
    if sample.standard_cp_len > 0 && sample.sampled_nonempty_body_rows == 0 {
        let w_wd_flat = wd_overhead + ids_wire_est + dict_row_lens_est + est_unique_bytes;
        return sample.sampled_nonempty_count >= 2 && w_wd_flat < target_raw_bytes;
    }

    let c_upper =
        tier0_compressibility_upper_bound(sample.body_distinct_bytes, sample.body_entropy_bits);
    let cp_len = if config.allow_prefix_framing() {
        sample.standard_cp_len as usize
    } else {
        0
    };
    let w_framed =
        estimate_framed_algebraic_floor(sample, config, target_raw_bytes, cp_len, c_upper);
    let dict_payload_est = estimate_dict_page_payload_algebraic(
        sample,
        DictPayloadSpec {
            est_distinct_valid: narrow(est_distinct_valid),
            est_total_distinct: narrow(est_total_distinct),
            est_unique_bytes: est_unique_bytes as u64,
            cp_len: narrow(cp_len),
            c_upper,
            allow_prefix_framing: config.allow_prefix_framing(),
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

/// Count the best `Radix4` (`SkeletonNibble16` / `Nibble16`) or `Radix64` residual wire bytes for
/// `residual_rows` scaled by `scaling.scale`, preferring 4-bit Radix over 6-bit Radix when smaller.
/// Shared by Tier-1 planning and `estimate.rs`.
pub(super) fn estimate_best_radix_count<'a, R: RowSource<'a>>(
    residual_rows: &R,
    radix_sample: &RadixSample<'_>,
    radix4_entropy_fallback: Option<&RadixSample<'_>>,
    scaling: RadixCountScale,
) -> Option<RadixCountEstimate> {
    let total_sample_bytes = u64_to_usize(scaling.sample_bytes);
    let target_row_count = scaling.target_row_count as usize;
    let valid_count = scaling.valid_count as usize;
    if total_sample_bytes == 0 || !radix_sample.tail_admits_radix(valid_count) {
        return None;
    }
    let mut best: Option<RadixCountEstimate> = None;

    if let Some((
        RadixWireCount {
            mode,
            meta_bytes,
            payload_bytes,
            exception_wire_bytes,
        },
        high_entropy,
    )) = count_radix4_wire(
        residual_rows,
        radix_sample,
        radix4_entropy_fallback,
        total_sample_bytes,
    ) {
        let wire_len = wire_cost::radix_residual_wire_len(
            target_row_count,
            meta_bytes as usize,
            scale_bytes(u64_to_usize(payload_bytes), scaling.scale),
            scale_bytes(u64_to_usize(exception_wire_bytes), scaling.scale),
        ) as u64;
        best = Some(RadixCountEstimate {
            wire_len,
            mode,
            has_exceptions: exception_wire_bytes > 0,
            high_entropy,
        });
    }

    if let Some(candidate) = discover_radix64_sample(radix_sample) {
        let high_entropy = candidate.high_entropy;
        if let Some(RadixWireCount {
            meta_bytes,
            payload_bytes,
            exception_wire_bytes,
            ..
        }) = count_radix64_wire(
            residual_rows,
            total_sample_bytes,
            total_sample_bytes,
            candidate,
        ) {
            let wire_len = wire_cost::radix_residual_wire_len(
                target_row_count,
                meta_bytes as usize,
                scale_bytes(u64_to_usize(payload_bytes), scaling.scale),
                scale_bytes(u64_to_usize(exception_wire_bytes), scaling.scale),
            ) as u64;
            if best.is_none_or(|cur| wire_len < cur.wire_len) {
                best = Some(RadixCountEstimate {
                    wire_len,
                    mode: ResidualMode::Radix64,
                    has_exceptions: exception_wire_bytes > 0,
                    high_entropy,
                });
            }
        }
    }

    best
}

/// Candidate priced by Tier 1 (`compare_wire` adds the 4-byte directory entry delta for any extra
/// `CONST_PREFIX` / `AUX` slot so candidates with different slot counts compare apples-to-apples).
#[derive(Clone, Copy)]
struct Tier1Candidate {
    compare_wire: u64,
    estimate: Tier1RadixEstimate,
    high_entropy: bool,
}

fn collect_tier1_valid_sample<'a>(sample: &AnchorSample<'a>) -> (Vec<&'a [u8]>, usize) {
    let max_rows = TIER1_EVAL_CHUNKS_MAX * CHUNK_ROWS;
    let src = &sample.radix.rows;
    let stride = (src.len() / max_rows).max(1);
    let mut rows = Vec::with_capacity(src.len().min(max_rows));
    let mut bytes = 0usize;
    for &row in src.iter().step_by(stride).take(max_rows) {
        rows.push(row);
        bytes += row.len();
    }
    (rows, bytes)
}

#[inline]
fn keep_better_tier1(
    best: &mut Option<Tier1Candidate>,
    cand: Tier1Candidate,
    raw_cmp_baseline: u64,
) {
    if cand.compare_wire < raw_cmp_baseline
        && best.is_none_or(|cur| cand.compare_wire < cur.compare_wire)
    {
        *best = Some(cand);
    }
}

fn price_tier1_const_prefix_radix(
    sample: &AnchorSample<'_>,
    valid_rows: &[&[u8]],
    valid_bytes: usize,
    target_row_count: usize,
    target_raw_bytes: usize,
) -> Option<Tier1Candidate> {
    let cp_len = sample.sample_const_prefix.len();
    let mut cp_rows = Vec::with_capacity(valid_rows.len());
    let mut cp_sample_bytes = 0usize;
    for &row in valid_rows {
        let body = if row.len() <= cp_len {
            &b""[..]
        } else {
            &row[cp_len..]
        };
        cp_sample_bytes += body.len();
        cp_rows.push(body);
    }
    if cp_sample_bytes == 0 {
        return None;
    }
    let cp_sample = RadixSample::from_source(&cp_rows.as_slice());
    let target_body_bytes =
        ((target_raw_bytes as f64) * (cp_sample_bytes as f64) / (valid_bytes as f64)).round();
    let rc = estimate_best_radix_count(
        &cp_rows.as_slice(),
        &cp_sample,
        None,
        RadixCountScale {
            sample_bytes: cp_sample_bytes as u64,
            target_row_count: narrow(target_row_count),
            valid_count: narrow(sample.valid_count()),
            scale: target_body_bytes / (cp_sample_bytes as f64),
        },
    )?;
    let payload_and_aux = (cp_len as u64) + rc.wire_len;
    Some(Tier1Candidate {
        compare_wire: 4 + payload_and_aux,
        estimate: Tier1RadixEstimate {
            anchor_mode: AnchorMode::Direct,
            residual_mode: rc.mode,
            prefix: FramedPrefixSpec::ConstPrefix,
            has_exceptions: rc.has_exceptions,
            payload_and_aux_wire_bytes: payload_and_aux,
        },
        high_entropy: rc.high_entropy,
    })
}

fn price_tier1_plain_radix(
    sample: &AnchorSample<'_>,
    valid_rows: &[&[u8]],
    valid_bytes: usize,
    target_row_count: usize,
    target_raw_bytes: usize,
) -> Option<Tier1Candidate> {
    let owned_rs = (valid_rows.len() != sample.radix.rows.len())
        .then(|| RadixSample::from_source(&valid_rows));
    let rs = owned_rs.as_ref().unwrap_or(&sample.radix);
    let rc = estimate_best_radix_count(
        &valid_rows,
        rs,
        None,
        RadixCountScale {
            sample_bytes: valid_bytes as u64,
            target_row_count: narrow(target_row_count),
            valid_count: narrow(sample.valid_count()),
            scale: (target_raw_bytes as f64) / (valid_bytes as f64),
        },
    )?;
    Some(Tier1Candidate {
        compare_wire: rc.wire_len,
        estimate: Tier1RadixEstimate {
            anchor_mode: AnchorMode::Direct,
            residual_mode: rc.mode,
            prefix: FramedPrefixSpec::None,
            has_exceptions: rc.has_exceptions,
            payload_and_aux_wire_bytes: rc.wire_len,
        },
        high_entropy: rc.high_entropy,
    })
}

fn price_tier1_direct_radix(
    sample: &AnchorSample<'_>,
    target_row_count: usize,
    target_raw_bytes: usize,
    raw_cmp_baseline: u64,
    config: &CodecConfig,
) -> Option<Tier1Candidate> {
    let (valid_rows, valid_bytes) = collect_tier1_valid_sample(sample);
    if valid_rows.is_empty() || valid_bytes == 0 {
        return None;
    }
    let mut best: Option<Tier1Candidate> = None;

    // 1a. Plain `Direct + Radix` (when no standard `const_prefix` applies).
    if (!config.allow_prefix_framing() || sample.standard_cp_len == 0)
        && let Some(cand) = price_tier1_plain_radix(
            sample,
            &valid_rows,
            valid_bytes,
            target_row_count,
            target_raw_bytes,
        )
    {
        keep_better_tier1(&mut best, cand, raw_cmp_baseline);
    }

    // 1b. `const_prefix + Direct + Radix` (both standard `cp >= 2` and 1-byte radix unlock).
    if config.allow_prefix_framing()
        && !sample.sample_const_prefix.is_empty()
        && let Some(cand) = price_tier1_const_prefix_radix(
            sample,
            &valid_rows,
            valid_bytes,
            target_row_count,
            target_raw_bytes,
        )
    {
        keep_better_tier1(&mut best, cand, raw_cmp_baseline);
    }

    // 1c. `Direct + RadixMultiPrefix + Radix`.
    if config.allow_prefix_framing()
        && let Some(RadixMultiPrefixEstimate {
            aux_wire_bytes,
            residual_wire_bytes,
            mode,
            has_exceptions,
            high_entropy,
        }) = estimate_radix_multi_prefix_sample(sample, target_row_count, target_raw_bytes)
    {
        let payload_and_aux = aux_wire_bytes + residual_wire_bytes;
        keep_better_tier1(
            &mut best,
            Tier1Candidate {
                compare_wire: 4 + payload_and_aux,
                estimate: Tier1RadixEstimate {
                    anchor_mode: AnchorMode::Direct,
                    residual_mode: mode,
                    prefix: FramedPrefixSpec::RadixMultiPrefix,
                    has_exceptions,
                    payload_and_aux_wire_bytes: payload_and_aux,
                },
                high_entropy,
            },
            raw_cmp_baseline,
        );
    }

    best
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

fn price_tier1_delta16_radix(
    sample: &AnchorSample<'_>,
    target_row_count: usize,
    target_raw_bytes: usize,
    raw_cmp_baseline: u64,
    config: &CodecConfig,
) -> Option<Tier1Candidate> {
    if !config.allow_prefix_framing() || sample.delta16_saved_bytes == 0 {
        return None;
    }
    let std_cp = sample.standard_cp_len as usize;
    let leaders = sample
        .estimated_nonempty_rows()
        .div_ceil(DELTA16_GROUP_SIZE);
    let cp_len = if std_cp >= 2 && leaders.saturating_mul(std_cp) > 4 + std_cp {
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
    let rc = estimate_best_radix_count(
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

    let plen_wire = if cp_len == std_cp && target_row_count == sample.row_count() {
        sample.delta16_plen_wire_scaled
    } else {
        let active_groups = if target_row_count == sample.row_count() {
            sample.active_group_count()
        } else {
            target_row_count.div_ceil(CHUNK_ROWS)
        };
        wire_cost::estimate_indexed_packed_u32_slice_scaled_with_nulls(
            &d16.plens,
            target_row_count,
            sample.has_nulls(),
            active_groups,
        ) as u64
    };
    let d16_raw_res = scale_bytes(u64_to_usize(d16.sample_suffix_bytes), scale) as u64;
    if rc.wire_len >= d16_raw_res {
        return None;
    }

    let payload_and_aux = (cp_len as u64) + plen_wire + rc.wire_len;
    let compare_wire = 4 + if cp_len > 0 { 4 } else { 0 } + payload_and_aux;
    if compare_wire >= raw_cmp_baseline {
        return None;
    }
    Some(Tier1Candidate {
        compare_wire,
        estimate: Tier1RadixEstimate {
            anchor_mode: AnchorMode::Delta16,
            residual_mode: rc.mode,
            prefix: if cp_len > 0 {
                FramedPrefixSpec::ConstPrefix
            } else {
                FramedPrefixSpec::None
            },
            has_exceptions: rc.has_exceptions,
            payload_and_aux_wire_bytes: payload_and_aux,
        },
        high_entropy: rc.high_entropy,
    })
}

/// Low-entropy Tier-1 Radix wire bounds forwarded to Tier 2 (`Delta16` vs `Direct`) so structured
/// fixed-length templates (e.g., `const_prefix + Direct + SkeletonNibble16` on sorted URLs) are
/// not overshadowed by a `Delta16 + Symbol` estimate.
#[derive(Default, Clone, Copy)]
struct Tier1Deferred {
    direct_radix_wire: Option<u64>,
    delta16_radix_wire: Option<u64>,
}

enum Tier1Outcome {
    FastEmit(Tier1RadixEstimate),
    Deferred(Tier1Deferred),
}

fn plan_tier1_radix(
    sample: &AnchorSample<'_>,
    target_row_count: usize,
    target_raw_bytes: usize,
    config: &CodecConfig,
) -> Tier1Outcome {
    let raw_cmp_baseline =
        wire_cost::raw_residual_wire_len(target_row_count, target_raw_bytes, false) as u64;
    let direct = price_tier1_direct_radix(
        sample,
        target_row_count,
        target_raw_bytes,
        raw_cmp_baseline,
        config,
    );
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
                Tier1Outcome::FastEmit(d16.estimate)
            } else {
                Tier1Outcome::FastEmit(dir.estimate)
            }
        }
        (Some(dir), Some(d16)) if d16.high_entropy && d16.compare_wire <= dir.compare_wire => {
            Tier1Outcome::FastEmit(d16.estimate)
        }
        (Some(dir), Some(d16)) if dir.high_entropy && dir.compare_wire <= d16.compare_wire => {
            Tier1Outcome::FastEmit(dir.estimate)
        }
        (Some(dir), None) if dir.high_entropy => Tier1Outcome::FastEmit(dir.estimate),
        (None, Some(d16)) if d16.high_entropy => Tier1Outcome::FastEmit(d16.estimate),
        _ => Tier1Outcome::Deferred(Tier1Deferred {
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
    if !config.allow_prefix_framing() || sample.sampled_nonempty_body_rows < 3 {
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
    let exact_post_cp = config.allow_prefix_framing() || sample.standard_cp_len == 0;
    if !exact_post_cp || !sample.is_full_block() || target_row_count != sample.row_count() {
        return false;
    }
    let res_bytes = if is_delta16 {
        sample.delta16_body_bytes as usize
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
    let allow_lp = !is_delta16 && config.allow_prefix_framing();
    let min_tokens = if allow_lp {
        res_nonempty
    } else {
        res_nonempty.max(res_bytes.div_ceil(usize::from(PHRASE_LEN_MAX)))
    };
    let sym_wire_floor = 20 + 2 * (sample.body_distinct_bytes as usize) + min_tokens;
    let raw_group_offsets = cp_len > 0
        && (sample.has_nulls() || sample.sampled_nonempty_count < sample.sampled_valid_count);
    let raw_wire = wire_cost::raw_residual_wire_len(target_row_count, res_bytes, raw_group_offsets);
    sym_wire_floor >= raw_wire
}

fn plan_tier2_framed(
    sample: &AnchorSample<'_>,
    target_row_count: usize,
    target_raw_bytes: usize,
    deferred_radix: Tier1Deferred,
    config: &CodecConfig,
) -> FramedPlan {
    let cp_len = if config.allow_prefix_framing() {
        sample.standard_cp_len as usize
    } else {
        0
    };
    let cp_overhead = if cp_len > 0 { (4 + cp_len) as f64 } else { 0.0 };
    let est_nonempty_rows = sample.estimated_nonempty_rows();
    let body_bytes = if cp_len > 0 {
        target_raw_bytes.saturating_sub(est_nonempty_rows.saturating_mul(cp_len))
    } else {
        target_raw_bytes
    };
    let est_nonempty_body_rows = if cp_len > 0 {
        sample.estimated_nonempty_body_rows()
    } else {
        est_nonempty_rows
    };

    let is_delta16 = if config.allow_prefix_framing()
        && sample.delta16_saved_bytes > 0
        && sample.sampled_body_bytes > 0
        && body_bytes > 0
    {
        let lp = estimate_tier2_long_prefix(sample, cp_len, est_nonempty_body_rows, config);
        let c_sym =
            tier2_symbol_compression_factor(sample.body_distinct_bytes, sample.body_entropy_bits);
        let d16_saved_full = (body_bytes as f64) * (sample.delta16_saved_bytes as f64)
            / (sample.sampled_body_bytes as f64);
        let d16_plen_wire = if target_row_count == sample.row_count() {
            sample.delta16_plen_wire_scaled as f64
        } else {
            (sample.delta16_plen_wire_scaled as f64) * (target_row_count as f64)
                / (sample.row_count().max(1) as f64)
        };
        // Both `w_delta16_sym` and `w_direct_sym` include `cp_overhead` (canceling the common 4 B
        // codec-metadata slot between `SYMBOL_TABLE` and `RADIX_META`) so deferred Radix bounds
        // compare apples-to-apples against Symbol estimates.
        let w_delta16_sym = cp_overhead
            + 4.0
            + d16_plen_wire
            + ((body_bytes as f64) - d16_saved_full).max(0.0) / c_sym;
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
        // 5% Fast) so `Direct` wins near-ties for 3-5x faster decode.
        let margin_pct = config.indirection_margin_percent().max(2);
        w_delta16 < w_direct * ((100 - margin_pct) as f64 / 100.0)
    } else {
        false
    };

    let skip_symbol =
        symbol_cannot_amortize_exact(sample, target_row_count, is_delta16, cp_len, config);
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
}
