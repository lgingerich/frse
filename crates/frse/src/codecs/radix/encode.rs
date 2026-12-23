//! Radix sample telemetry, alphabet/skeleton discovery, bit-packing encoders, and shared PFOR
//! sparse exception collection.

use std::ops::ControlFlow;

use super::{Alphabet, Alphabet16, Alphabet64, NO_DIGIT, RadixExceptions, SkeletonTemplate};
use crate::util::bitmap::BITMAP_WORD_BITS;
use crate::util::bytes::mask_popcount;
use crate::util::input::{RowSource, try_for_each_row_batch};
use crate::util::sample::golden_coprime_step;
#[cfg(test)]
use crate::util::shrink_if_oversized;
use crate::util::wire::PACKED_GROUP_SIZE;
use crate::util::{narrow, u64_to_usize};

// Discovery thresholds. Percentages compare `count * 100` against `total * PERCENT`.

/// Shortest row length `SkeletonNibble16` is tried for: derived directly from
/// [`SKELETON_CONSTANTS_MIN`] + [`SKELETON_VARIABLES_MIN`] (`3 + 5 = 8`), so stripped bodies
/// after `const_prefix` removal (e.g. `"15:30:45Z"` or `"{:03x}-{:04x}_Z"`) still unlock
/// 4-bit skeleton packing whenever they have enough constants and variable nibbles.
const SKELETON_LEN_MIN: usize = SKELETON_CONSTANTS_MIN + SKELETON_VARIABLES_MIN;
/// Share of sampled rows one row length must hold before a skeleton is tried, and share that
/// must match the discovered delimiters. A loose prefilter, below the 93.75% that the 1/16 PFOR
/// row budget needs, so sampling noise does not reject a viable skeleton; the encoder's exact
/// budget check decides.
const SKELETON_ROWS_PERCENT_MIN: usize = 92;
/// Share of same-length rows that must agree on a byte for its position to become a skeleton
/// delimiter. Stricter than [`SKELETON_ROWS_PERCENT_MIN`]: every row with a wrong delimiter
/// becomes a PFOR exception.
const SKELETON_CONSTANT_PERCENT_MIN: usize = 98;
/// Fewest delimiter positions a skeleton needs to be told apart from a plain `Nibble16` row.
const SKELETON_CONSTANTS_MIN: usize = 3;
/// Fewest variable (packed) positions a skeleton needs: nearly constant rows leave too little for
/// 4-bit packing to pay for the template.
const SKELETON_VARIABLES_MIN: usize = 5;
/// Distinct sample bytes above which a 4-bit alphabet is not tried without a skeleton: the top
/// 16 bytes of so wide an alphabet rarely cover [`PFOR_COVERAGE_PERCENT_MIN`] of rows, and the
/// cheap reject spares prose, JSON, and UTF-8 columns the counting pass.
const RADIX4_DISTINCT_BYTES_MAX: u32 = 48;
/// Distinct sample bytes above which `Radix64` is not tried: its top 64 bytes rarely cover
/// [`PFOR_COVERAGE_PERCENT_MIN`] of rows.
pub(crate) const RADIX64_DISTINCT_BYTES_MAX: u32 = 96;
/// [`ExceptionBudget::VALID_ROWS_DIVISOR`] for `usize` row counts: discovery allows at most
/// `valid_count / PFOR_ROWS_DIVISOR` outliers, the same row budget
/// [`encode_with_pfor_exceptions_into`] enforces, so PFOR alphabets need at least this many valid
/// rows to admit one exception.
/// Minimum valid row count needed to admit at least one PFOR exception (`1/16` budget).
pub(crate) const PFOR_ROWS_DIVISOR: usize = 16;
const _: () = assert!(PFOR_ROWS_DIVISOR as u64 == ExceptionBudget::VALID_ROWS_DIVISOR);
/// Share of sampled rows a top-K alphabet (or a skeleton with one) must cover when the sample
/// does not fit the alphabet exactly. The rest become PFOR exceptions, which may take at most
/// 1/16 (6.25%) of valid rows, so 95% leaves a margin for sampling error.
const PFOR_COVERAGE_PERCENT_MIN: usize = 95;

// Unified uncorrected Shannon bigram entropy (`H1 / 2` bpc) + 8-gram uniqueness gate that marks
// high-entropy radix candidates (random hex, UUIDs, ULID/Base32, Base36, Base64 with `"=="`) so
// they fast-path without training `Symbol`, while low-entropy alphabets (base-10 decimals, skewed
// hex, repeated hex tokens, English prose/JSON) compete against `Symbol` on exact wire size.

/// Maximum digit bigrams counted into the exact `[u16; 4096]` table.
const ENTROPY_BIGRAMS_CAP: usize = 16_384;
/// Maximum stride-4 8-grams collected for the multi-token repetition guard.
const ENTROPY_8GRAMS_CAP: usize = 2_048;
/// Minimum 8-grams required before enforcing the 8-gram distinctness floor (rows `< 8 B` skip it).
const ENTROPY_8GRAMS_MIN: u32 = 128;
/// Minimum percentage of distinct 8-grams required to fast-path (blocks `tok_A + tok_B` pools).
const ENTROPY_8GRAM_DISTINCT_PERCENT_MIN: u64 = 75;
/// Minimum digit bigrams for `Nibble16` / `SkeletonNibble16` fast-path.
pub(crate) const NIBBLE16_ENTROPY_BIGRAMS_MIN: u32 = 256;
/// Minimum uncorrected Shannon bigram entropy (bits/char) for `Nibble16` / `SkeletonNibble16`.
pub(crate) const NIBBLE16_ENTROPY_BPC_MIN: f64 = 3.70;
/// Minimum digit bigrams for `Radix64` fast-path.
pub(crate) const RADIX64_ENTROPY_BIGRAMS_MIN: u32 = 2_048;
/// Minimum uncorrected Shannon bigram entropy (bits/char) for `Radix64`.
pub(crate) const RADIX64_ENTROPY_BPC_MIN: f64 = 4.75;
/// Per-row byte cap for `RadixSample` byte-mask and entropy scanning (shared with training tile size).
const RADIX_SAMPLE_ROW_BYTES_MAX: usize = crate::config::TRAINING_SAMPLE_CHUNK_BYTES_MAX;
/// Total scanned payload byte cap for `RadixSample::from_source` (`128 KiB`).
const RADIX_SAMPLE_BYTES_MAX: usize = 128 * 1024;
/// Target row count for `RadixSample::from_source`.
const RADIX_SAMPLE_ROWS_MAX: usize = 512;
const _: () = assert!(ENTROPY_BIGRAMS_CAP <= u16::MAX as usize);
const _: () = assert!(NO_DIGIT & 0x80 != 0);

/// Uncorrected Shannon bigram entropy (`-0.5 * sum(p * log2(p))` bits/char) and 8-gram uniqueness
/// telemetry over a radix sample.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RadixEntropyStats {
    pub(crate) bigrams: u32,
    pub(crate) entropy_bpc: f64,
    pub(crate) eight_grams: u32,
    pub(crate) distinct_eight_grams: u32,
}

impl RadixEntropyStats {
    /// True iff bigram count, Shannon bigram entropy, and 8-gram uniqueness all clear the gate.
    #[inline]
    #[must_use]
    pub(crate) fn is_high_entropy(&self, min_bigrams: u32, min_bpc: f64) -> bool {
        if self.bigrams < min_bigrams || self.entropy_bpc < min_bpc {
            return false;
        }
        if self.eight_grams >= ENTROPY_8GRAMS_MIN {
            return u64::from(self.distinct_eight_grams) * 100
                >= u64::from(self.eight_grams) * ENTROPY_8GRAM_DISTINCT_PERCENT_MIN;
        }
        true
    }
}

struct EntropyAccumulator<const BUCKETS: usize, const SHIFT: u32> {
    bigram_counts: [u16; BUCKETS],
    bigrams: u32,
    eight_grams: Vec<u64>,
}

impl<const BUCKETS: usize, const SHIFT: u32> EntropyAccumulator<BUCKETS, SHIFT> {
    fn new() -> Self {
        const {
            assert!(
                (1usize << (2 * SHIFT)) == BUCKETS,
                "bigram table size must equal (1 << SHIFT)^2"
            );
        }
        Self {
            bigram_counts: [0u16; BUCKETS],
            bigrams: 0,
            eight_grams: Vec::new(),
        }
    }

    fn push_row(&mut self, row: &[u8], inverse: &[u8; 256]) {
        let capped = &row[..row.len().min(RADIX_SAMPLE_ROW_BYTES_MAX)];
        if (self.bigrams as usize) < ENTROPY_BIGRAMS_CAP {
            let mut prev = NO_DIGIT;
            for &byte in capped {
                let d = inverse[usize::from(byte)];
                if d == NO_DIGIT {
                    prev = NO_DIGIT;
                    continue;
                }
                if prev != NO_DIGIT {
                    let idx = (usize::from(prev) << SHIFT) | usize::from(d);
                    self.bigram_counts[idx] += 1;
                    self.bigrams += 1;
                    if (self.bigrams as usize) >= ENTROPY_BIGRAMS_CAP {
                        break;
                    }
                }
                prev = d;
            }
        }
        if self.eight_grams.len() < ENTROPY_8GRAMS_CAP && capped.len() >= 8 {
            let mut pos = 0usize;
            while pos + 8 <= capped.len() && self.eight_grams.len() < ENTROPY_8GRAMS_CAP {
                let mut chunk = [0u8; 8];
                chunk.copy_from_slice(&capped[pos..pos + 8]);
                self.eight_grams.push(u64::from_le_bytes(chunk));
                pos += 4;
            }
        }
    }

    fn finish(mut self) -> RadixEntropyStats {
        let entropy_bpc = if self.bigrams == 0 {
            0.0
        } else {
            let inv_total = 1.0 / f64::from(self.bigrams);
            let mut h_bigram = 0.0f64;
            for &count in &self.bigram_counts {
                if count > 0 {
                    let p = f64::from(count) * inv_total;
                    h_bigram -= p * p.log2();
                }
            }
            0.5 * h_bigram
        };
        let eight_grams: u32 = narrow(self.eight_grams.len());
        self.eight_grams.sort_unstable();
        self.eight_grams.dedup();
        let distinct_eight_grams: u32 = narrow(self.eight_grams.len());
        RadixEntropyStats {
            bigrams: self.bigrams,
            entropy_bpc,
            eight_grams,
            distinct_eight_grams,
        }
    }
}

fn radix_entropy_stats_impl<const BUCKETS: usize, const SHIFT: u32>(
    sample: &RadixSample<'_>,
    inverse: &[u8; 256],
) -> RadixEntropyStats {
    let mut acc = EntropyAccumulator::<BUCKETS, SHIFT>::new();
    let n = sample.rows.len();
    if n == 0 {
        return acc.finish();
    }
    let step = golden_coprime_step(n);
    let mut idx = 0usize;
    let mut prev_row: Option<&[u8]> = None;
    for _ in 0..n {
        let row = sample.rows[idx];
        idx += step;
        if idx >= n {
            idx -= n;
        }
        // Skip consecutive whole-row repeats (Stage 1 WholeDictionary / RLE territory) so sorted
        // runs of random tokens don't trip the 8-gram multi-token repetition guard.
        if prev_row == Some(row) {
            continue;
        }
        prev_row = Some(row);
        acc.push_row(row, inverse);
        if (acc.bigrams as usize) >= ENTROPY_BIGRAMS_CAP
            && acc.eight_grams.len() >= ENTROPY_8GRAMS_CAP
        {
            break;
        }
    }
    acc.finish()
}

/// Compute uncorrected Shannon bigram entropy (`H1 / 2` bpc) and 8-gram uniqueness over
/// `sample.rows` mapped through `alphabet` (`Alphabet16` uses 256 buckets, `Alphabet64` uses 4096).
///
/// Steps across `sample.rows` using [`golden_coprime_step`] so distribution shifts (e.g., first
/// half high-entropy hex + second half low-entropy/structured) cannot fool the entropy gate.
#[must_use]
pub(crate) fn radix_entropy_stats<const N: usize>(
    sample: &RadixSample<'_>,
    alphabet: &Alphabet<N>,
) -> RadixEntropyStats {
    match N {
        16 => radix_entropy_stats_impl::<256, 4>(sample, alphabet.inverse()),
        64 => radix_entropy_stats_impl::<4096, 6>(sample, alphabet.inverse()),
        _ => unreachable!("Alphabet<N> is only instantiated for N=16 and N=64"),
    }
}

/// Compute uncorrected Shannon bigram entropy (`H1 / 2` bpc) and 8-gram uniqueness over the
/// extracted variable digits of skeleton-matching rows in `sample.rows`.
///
/// Steps across `sample.rows` using [`golden_coprime_step`] so distribution shifts cannot fool
/// the entropy gate.
#[must_use]
pub(crate) fn skeleton_entropy_stats(
    sample: &RadixSample<'_>,
    skeleton: &SkeletonTemplate,
    alphabet: &Alphabet16,
) -> RadixEntropyStats {
    let mut acc = EntropyAccumulator::<256, 4>::new();
    let n = sample.rows.len();
    if n == 0 {
        return acc.finish();
    }
    let total_len = usize::from(skeleton.total_len);
    let var_positions = &skeleton.variable_positions[..usize::from(skeleton.variable_len)];
    let mut var_buf = [0u8; 64];
    let inverse = alphabet.inverse();
    let step = golden_coprime_step(n);
    let mut idx = 0usize;
    let mut prev_row: Option<&[u8]> = None;
    for _ in 0..n {
        let row = sample.rows[idx];
        idx += step;
        if idx >= n {
            idx -= n;
        }
        if prev_row == Some(row) {
            continue;
        }
        prev_row = Some(row);
        if row.len() != total_len
            || !matches_constant_mask(row, &skeleton.template_bytes, skeleton.constant_mask)
        {
            continue;
        }
        for (dst, &pos) in var_buf.iter_mut().zip(var_positions) {
            *dst = row[usize::from(pos)];
        }
        acc.push_row(&var_buf[..var_positions.len()], inverse);
        if (acc.bigrams as usize) >= ENTROPY_BIGRAMS_CAP
            && acc.eight_grams.len() >= ENTROPY_8GRAMS_CAP
        {
            break;
        }
    }
    acc.finish()
}

/// Byte-stream sink for radix bit-packers, shared by [`Vec<u8>`] (single-needle encoding),
/// [`DirectPforSink`] (full block encoding), and [`CountingPforSink`] (wire-size probing).
pub(crate) trait PayloadSink {
    /// True for count-only sinks that validate bytes and advance length without packing payload.
    const IS_COUNTING_ONLY: bool = false;

    /// Current packed payload byte length.
    fn payload_len(&self) -> usize;

    /// Ensure capacity for `additional` packed payload bytes.
    fn reserve_payload(&mut self, additional: usize);

    /// Append a slice of packed payload bytes.
    fn extend_payload(&mut self, bytes: &[u8]);

    /// Advance payload length without writing bytes (only called when `IS_COUNTING_ONLY`).
    #[inline(always)]
    fn advance_counting(&mut self, _bytes: usize) {
        unreachable!("advance_counting is only called on count-only sinks")
    }

    /// Roll back the payload to `len` when a row turns out to be a PFOR exception.
    fn truncate_payload(&mut self, len: usize);
}

impl PayloadSink for Vec<u8> {
    #[inline(always)]
    fn payload_len(&self) -> usize {
        self.len()
    }

    #[inline(always)]
    fn reserve_payload(&mut self, additional: usize) {
        self.reserve(additional);
    }

    #[inline(always)]
    fn extend_payload(&mut self, bytes: &[u8]) {
        self.extend_from_slice(bytes);
    }

    #[inline(always)]
    fn truncate_payload(&mut self, len: usize) {
        self.truncate(len);
    }
}

/// Zero-cost sink for [`encode_pfor_with_sink`], shared between full payload encoding
/// ([`DirectPforSink`]) and zero-payload-allocation wire sizing ([`CountingPforSink`]).
trait PforSink: PayloadSink {
    /// Record the current payload offset at the start of a 64-row group (or final end offset).
    fn push_group_offset(&mut self);

    /// Append raw bytes of an exception row.
    fn push_exception_bytes(&mut self, row: &[u8]);

    /// Total raw exception bytes accumulated so far.
    fn exception_data_bytes(&self) -> usize;
}

/// [`PforSink`] that writes `[group_offsets: [u32 LE; G]][packed_payload]` directly into a
/// caller-owned wire buffer with zero intermediate payload copy and zero trailing SIMD padding.
pub(crate) struct DirectPforSink<'a> {
    out: &'a mut Vec<u8>,
    dir_start: u64,
    payload_start: u64,
    group_count: u32,
    next_group: u32,
    exception_data: Vec<u8>,
}

impl PayloadSink for DirectPforSink<'_> {
    #[inline(always)]
    fn payload_len(&self) -> usize {
        self.out.len() - u64_to_usize(self.payload_start)
    }

    #[inline(always)]
    fn reserve_payload(&mut self, additional: usize) {
        self.out.reserve(additional);
    }

    #[inline(always)]
    fn extend_payload(&mut self, bytes: &[u8]) {
        self.out.extend_from_slice(bytes);
    }

    #[inline(always)]
    fn truncate_payload(&mut self, len: usize) {
        self.out.truncate(u64_to_usize(self.payload_start) + len);
    }
}

impl PforSink for DirectPforSink<'_> {
    #[inline(always)]
    fn push_group_offset(&mut self) {
        if self.next_group < self.group_count {
            let offset: u32 = narrow(self.payload_len());
            let pos = u64_to_usize(self.dir_start) + (self.next_group as usize) * size_of::<u32>();
            self.out[pos..pos + 4].copy_from_slice(&offset.to_le_bytes());
            self.next_group += 1;
        }
    }

    #[inline(always)]
    fn push_exception_bytes(&mut self, row: &[u8]) {
        self.exception_data.extend_from_slice(row);
    }

    #[inline(always)]
    fn exception_data_bytes(&self) -> usize {
        self.exception_data.len()
    }
}

/// [`PforSink`] that materializes packed payloads, 64-row group offsets, and raw exception bytes.
#[cfg(test)]
pub(super) struct AllocatingPforSink {
    group_offsets: Vec<u32>,
    payload: Vec<u8>,
    exception_data: Vec<u8>,
}

#[cfg(test)]
impl PayloadSink for AllocatingPforSink {
    #[inline(always)]
    fn payload_len(&self) -> usize {
        self.payload.len()
    }

    #[inline(always)]
    fn reserve_payload(&mut self, additional: usize) {
        self.payload.reserve(additional);
    }

    #[inline(always)]
    fn extend_payload(&mut self, bytes: &[u8]) {
        self.payload.extend_from_slice(bytes);
    }

    #[inline(always)]
    fn truncate_payload(&mut self, len: usize) {
        self.payload.truncate(len);
    }
}

#[cfg(test)]
impl PforSink for AllocatingPforSink {
    #[inline(always)]
    fn push_group_offset(&mut self) {
        self.group_offsets.push(narrow(self.payload.len()));
    }

    #[inline(always)]
    fn push_exception_bytes(&mut self, row: &[u8]) {
        self.exception_data.extend_from_slice(row);
    }

    #[inline(always)]
    fn exception_data_bytes(&self) -> usize {
        self.exception_data.len()
    }
}

/// [`PforSink`] that counts exact payload and exception byte lengths without allocating payloads.
pub(crate) struct CountingPforSink {
    payload_bytes: u64,
    exception_data_bytes: u64,
}

impl PayloadSink for CountingPforSink {
    const IS_COUNTING_ONLY: bool = true;

    #[inline(always)]
    fn payload_len(&self) -> usize {
        u64_to_usize(self.payload_bytes)
    }

    #[inline(always)]
    fn reserve_payload(&mut self, _additional: usize) {}

    #[inline(always)]
    fn extend_payload(&mut self, bytes: &[u8]) {
        self.payload_bytes += narrow::<u64, _>(bytes.len());
    }

    #[inline(always)]
    fn advance_counting(&mut self, bytes: usize) {
        self.payload_bytes += narrow::<u64, _>(bytes);
    }

    #[inline(always)]
    fn truncate_payload(&mut self, len: usize) {
        self.payload_bytes = narrow(len);
    }
}

impl PforSink for CountingPforSink {
    #[inline(always)]
    fn push_group_offset(&mut self) {}

    #[inline(always)]
    fn push_exception_bytes(&mut self, row: &[u8]) {
        self.exception_data_bytes += narrow::<u64, _>(row.len());
    }

    #[inline(always)]
    fn exception_data_bytes(&self) -> usize {
        u64_to_usize(self.exception_data_bytes)
    }
}

#[inline]
fn all_in_alphabet(source: &[u8], inv: &[u8; 256]) -> bool {
    let (chunks, rem) = source.as_chunks::<8>();
    for c in chunks {
        let invalid = (inv[usize::from(c[0])] | inv[usize::from(c[1])])
            | (inv[usize::from(c[2])] | inv[usize::from(c[3])])
            | (inv[usize::from(c[4])] | inv[usize::from(c[5])])
            | (inv[usize::from(c[6])] | inv[usize::from(c[7])]);
        if invalid & 0x80 != 0 {
            return false;
        }
    }
    let mut invalid = 0u8;
    for &b in rem {
        invalid |= inv[usize::from(b)];
    }
    invalid & 0x80 == 0
}

#[inline(always)]
fn pack_nibble16_16(c: &[u8; 16], inv: &[u8; 256]) -> Option<[u8; 8]> {
    let d0 = inv[usize::from(c[0])];
    let d1 = inv[usize::from(c[1])];
    let d2 = inv[usize::from(c[2])];
    let d3 = inv[usize::from(c[3])];
    let d4 = inv[usize::from(c[4])];
    let d5 = inv[usize::from(c[5])];
    let d6 = inv[usize::from(c[6])];
    let d7 = inv[usize::from(c[7])];
    let d8 = inv[usize::from(c[8])];
    let d9 = inv[usize::from(c[9])];
    let d10 = inv[usize::from(c[10])];
    let d11 = inv[usize::from(c[11])];
    let d12 = inv[usize::from(c[12])];
    let d13 = inv[usize::from(c[13])];
    let d14 = inv[usize::from(c[14])];
    let d15 = inv[usize::from(c[15])];
    let invalid =
        (d0 | d1 | d2 | d3) | (d4 | d5 | d6 | d7) | (d8 | d9 | d10 | d11) | (d12 | d13 | d14 | d15);
    if invalid & 0x80 != 0 {
        return None;
    }
    Some([
        d0 | (d1 << 4),
        d2 | (d3 << 4),
        d4 | (d5 << 4),
        d6 | (d7 << 4),
        d8 | (d9 << 4),
        d10 | (d11 << 4),
        d12 | (d13 << 4),
        d14 | (d15 << 4),
    ])
}

#[inline(always)]
fn pack_nibble16_4(c: &[u8; 4], inv: &[u8; 256]) -> Option<[u8; 2]> {
    let d0 = inv[usize::from(c[0])];
    let d1 = inv[usize::from(c[1])];
    let d2 = inv[usize::from(c[2])];
    let d3 = inv[usize::from(c[3])];
    if (d0 | d1 | d2 | d3) & 0x80 != 0 {
        return None;
    }
    Some([d0 | (d1 << 4), d2 | (d3 << 4)])
}

/// Pack up to 64 `Nibble16` source bytes into a stack `[u8; 32]` buffer, returning the packed byte
/// count (`<= 32`) or `None` if any byte falls outside the alphabet.
#[inline(always)]
fn pack_nibble16_short(source: &[u8], inv: &[u8; 256], buf: &mut [u8; 32]) -> Option<usize> {
    assert!(
        source.len() <= 64,
        "pack_nibble16_short handles at most 64 bytes"
    );
    let mut out = 0usize;
    let (chunks16, rem16) = source.as_chunks::<16>();
    for chunk in chunks16 {
        let packed = pack_nibble16_16(chunk, inv)?;
        buf[out..out + 8].copy_from_slice(&packed);
        out += 8;
    }
    let (chunks4, rem4) = rem16.as_chunks::<4>();
    for chunk in chunks4 {
        let packed = pack_nibble16_4(chunk, inv)?;
        buf[out..out + 2].copy_from_slice(&packed);
        out += 2;
    }
    match *rem4 {
        [] => {}
        [a] => {
            let d0 = inv[usize::from(a)];
            if d0 & 0x80 != 0 {
                return None;
            }
            buf[out] = d0;
            out += 1;
        }
        [a, b] => {
            let d0 = inv[usize::from(a)];
            let d1 = inv[usize::from(b)];
            if (d0 | d1) & 0x80 != 0 {
                return None;
            }
            buf[out] = d0 | (d1 << 4);
            out += 1;
        }
        [a, b, c] => {
            let d0 = inv[usize::from(a)];
            let d1 = inv[usize::from(b)];
            let d2 = inv[usize::from(c)];
            if (d0 | d1 | d2) & 0x80 != 0 {
                return None;
            }
            buf[out] = d0 | (d1 << 4);
            buf[out + 1] = d2;
            out += 2;
        }
        _ => unreachable!("remainder of as_chunks::<4> has length 0..=3"),
    }
    Some(out)
}

#[inline(always)]
fn pack_radix64_16(c: &[u8; 16], inv: &[u8; 256]) -> Option<[u8; 12]> {
    let d0 = inv[usize::from(c[0])];
    let d1 = inv[usize::from(c[1])];
    let d2 = inv[usize::from(c[2])];
    let d3 = inv[usize::from(c[3])];
    let d4 = inv[usize::from(c[4])];
    let d5 = inv[usize::from(c[5])];
    let d6 = inv[usize::from(c[6])];
    let d7 = inv[usize::from(c[7])];
    let d8 = inv[usize::from(c[8])];
    let d9 = inv[usize::from(c[9])];
    let d10 = inv[usize::from(c[10])];
    let d11 = inv[usize::from(c[11])];
    let d12 = inv[usize::from(c[12])];
    let d13 = inv[usize::from(c[13])];
    let d14 = inv[usize::from(c[14])];
    let d15 = inv[usize::from(c[15])];
    let invalid =
        (d0 | d1 | d2 | d3) | (d4 | d5 | d6 | d7) | (d8 | d9 | d10 | d11) | (d12 | d13 | d14 | d15);
    if invalid & 0x80 != 0 {
        return None;
    }
    let p0 = u32::from(d0) | (u32::from(d1) << 6) | (u32::from(d2) << 12) | (u32::from(d3) << 18);
    let p1 = u32::from(d4) | (u32::from(d5) << 6) | (u32::from(d6) << 12) | (u32::from(d7) << 18);
    let p2 = u32::from(d8) | (u32::from(d9) << 6) | (u32::from(d10) << 12) | (u32::from(d11) << 18);
    let p3 =
        u32::from(d12) | (u32::from(d13) << 6) | (u32::from(d14) << 12) | (u32::from(d15) << 18);
    let w0 = (u64::from(p0) | (u64::from(p1) << 24) | (u64::from(p2 & 0xFFFF) << 48)).to_le_bytes();
    let w1 = ((p2 >> 16) | (p3 << 8)).to_le_bytes();
    Some([
        w0[0], w0[1], w0[2], w0[3], w0[4], w0[5], w0[6], w0[7], w1[0], w1[1], w1[2], w1[3],
    ])
}

#[inline(always)]
fn pack_radix64_4(c: &[u8; 4], inv: &[u8; 256]) -> Option<[u8; 3]> {
    let d0 = inv[usize::from(c[0])];
    let d1 = inv[usize::from(c[1])];
    let d2 = inv[usize::from(c[2])];
    let d3 = inv[usize::from(c[3])];
    if (d0 | d1 | d2 | d3) & 0x80 != 0 {
        return None;
    }
    let packed =
        u32::from(d0) | (u32::from(d1) << 6) | (u32::from(d2) << 12) | (u32::from(d3) << 18);
    let b = packed.to_le_bytes();
    Some([b[0], b[1], b[2]])
}

/// Pack up to 64 `Radix64` source bytes into a stack `[u8; 48]` buffer, returning the packed byte
/// count (`<= 48`) or `None` if any byte falls outside the alphabet.
#[inline(always)]
fn pack_radix64_short(source: &[u8], inv: &[u8; 256], buf: &mut [u8; 48]) -> Option<usize> {
    assert!(
        source.len() <= 64,
        "pack_radix64_short handles at most 64 bytes"
    );
    let mut out = 0usize;
    let (chunks16, rem16) = source.as_chunks::<16>();
    for chunk in chunks16 {
        let packed = pack_radix64_16(chunk, inv)?;
        buf[out..out + 12].copy_from_slice(&packed);
        out += 12;
    }
    let (chunks4, rem4) = rem16.as_chunks::<4>();
    for chunk in chunks4 {
        let packed = pack_radix64_4(chunk, inv)?;
        buf[out..out + 3].copy_from_slice(&packed);
        out += 3;
    }
    match *rem4 {
        [] => {}
        [a] => {
            let d0 = inv[usize::from(a)];
            if d0 & 0x80 != 0 {
                return None;
            }
            buf[out] = d0;
            out += 1;
        }
        [a, b] => {
            let d0 = inv[usize::from(a)];
            let d1 = inv[usize::from(b)];
            if (d0 | d1) & 0x80 != 0 {
                return None;
            }
            let bytes = (u32::from(d0) | (u32::from(d1) << 6)).to_le_bytes();
            buf[out] = bytes[0];
            buf[out + 1] = bytes[1];
            out += 2;
        }
        [a, b, c] => {
            let d0 = inv[usize::from(a)];
            let d1 = inv[usize::from(b)];
            let d2 = inv[usize::from(c)];
            if (d0 | d1 | d2) & 0x80 != 0 {
                return None;
            }
            let bytes =
                (u32::from(d0) | (u32::from(d1) << 6) | (u32::from(d2) << 12)).to_le_bytes();
            buf[out] = bytes[0];
            buf[out + 1] = bytes[1];
            buf[out + 2] = bytes[2];
            out += 3;
        }
        _ => unreachable!("remainder of as_chunks::<4> has length 0..=3"),
    }
    Some(out)
}

impl Alphabet16 {
    /// Pack bytes into 4-bit nibbles (2 chars -> 1 byte, 2.0x compression).
    #[inline]
    pub(crate) fn encode(&self, source: &[u8], out: &mut Vec<u8>) {
        assert!(
            self.try_encode_row(source, out),
            "radix encoders only see rows that were admitted to the alphabet"
        );
    }

    /// Fused alphabet-check and 4-bit nibble pack into `sink`, looking up `inverse` once per byte
    /// and rolling back `sink` only if a byte falls outside the alphabet.
    #[inline]
    pub(crate) fn try_encode_row<S: PayloadSink>(&self, source: &[u8], sink: &mut S) -> bool {
        let packed_len = source.len().div_ceil(2);
        if S::IS_COUNTING_ONLY {
            if !all_in_alphabet(source, &self.inverse) {
                return false;
            }
            sink.advance_counting(packed_len);
            return true;
        }
        let mut buf = [0u8; 32];
        if source.len() <= 64 {
            let Some(out_len) = pack_nibble16_short(source, &self.inverse, &mut buf) else {
                return false;
            };
            sink.extend_payload(&buf[..out_len]);
            return true;
        }
        let start_len = sink.payload_len();
        sink.reserve_payload(packed_len);
        let (blocks64, rem64) = source.as_chunks::<64>();
        for block in blocks64 {
            let Some(out_len) = pack_nibble16_short(block, &self.inverse, &mut buf) else {
                sink.truncate_payload(start_len);
                return false;
            };
            sink.extend_payload(&buf[..out_len]);
        }
        if !rem64.is_empty() {
            let Some(out_len) = pack_nibble16_short(rem64, &self.inverse, &mut buf) else {
                sink.truncate_payload(start_len);
                return false;
            };
            sink.extend_payload(&buf[..out_len]);
        }
        true
    }
}

impl Alphabet64 {
    /// Pack bytes into 6-bit triples (4 chars -> 3 bytes, 1.333x compression).
    #[inline]
    pub(crate) fn encode(&self, source: &[u8], out: &mut Vec<u8>) {
        assert!(
            self.try_encode_row(source, out),
            "radix encoders only see rows that were admitted to the alphabet"
        );
    }

    /// Fused alphabet-check and 6-bit triple pack into `sink`, looking up `inverse` once per byte
    /// and rolling back `sink` only if a byte falls outside the alphabet.
    #[inline]
    pub(crate) fn try_encode_row<S: PayloadSink>(&self, source: &[u8], sink: &mut S) -> bool {
        let packed_len = (source.len() * 3).div_ceil(4);
        if S::IS_COUNTING_ONLY {
            if !all_in_alphabet(source, &self.inverse) {
                return false;
            }
            sink.advance_counting(packed_len);
            return true;
        }
        let mut buf = [0u8; 48];
        if source.len() <= 64 {
            let Some(out_len) = pack_radix64_short(source, &self.inverse, &mut buf) else {
                return false;
            };
            sink.extend_payload(&buf[..out_len]);
            return true;
        }
        let start_len = sink.payload_len();
        sink.reserve_payload(packed_len);
        let (blocks64, rem64) = source.as_chunks::<64>();
        for block in blocks64 {
            let Some(out_len) = pack_radix64_short(block, &self.inverse, &mut buf) else {
                sink.truncate_payload(start_len);
                return false;
            };
            sink.extend_payload(&buf[..out_len]);
        }
        if !rem64.is_empty() {
            let Some(out_len) = pack_radix64_short(rem64, &self.inverse, &mut buf) else {
                sink.truncate_payload(start_len);
                return false;
            };
            sink.extend_payload(&buf[..out_len]);
        }
        true
    }
}

impl SkeletonTemplate {
    /// Pack variable bytes of `row` into 4-bit nibbles.
    #[inline]
    pub(crate) fn encode(&self, row: &[u8], alphabet: &Alphabet16, out: &mut Vec<u8>) {
        assert!(
            self.try_encode_row(row, alphabet, out),
            "skeleton encoder only sees rows matching the template and alphabet"
        );
    }

    /// Fused skeleton-check (length, constant delimiters, variable alphabet) and 4-bit nibble pack
    /// into `sink`, looking up each byte once and rolling back `sink` only if a variable byte falls
    /// outside `alphabet`.
    #[inline]
    pub(crate) fn try_encode_row<S: PayloadSink>(
        &self,
        row: &[u8],
        alphabet: &Alphabet16,
        sink: &mut S,
    ) -> bool {
        if row.len() != usize::from(self.total_len) {
            return false;
        }
        if !matches_constant_mask(row, &self.template_bytes, self.constant_mask) {
            return false;
        }
        let variable_len = usize::from(self.variable_len);
        let packed_len = variable_len.div_ceil(2);
        let inverse = alphabet.inverse();
        let positions = &self.variable_positions[..variable_len];
        if S::IS_COUNTING_ONLY {
            let mut invalid = 0u8;
            for &pos in positions {
                invalid |= inverse[usize::from(row[usize::from(pos)])];
            }
            if invalid & 0x80 != 0 {
                return false;
            }
            sink.advance_counting(packed_len);
            return true;
        }
        let mut buf = [0u8; 32];
        let mut out_idx = 0usize;
        let (pairs, rem) = positions.as_chunks::<2>();
        let mut invalid = 0u8;
        for &[p0, p1] in pairs {
            let lo = inverse[usize::from(row[usize::from(p0)])];
            let hi = inverse[usize::from(row[usize::from(p1)])];
            invalid |= lo | hi;
            buf[out_idx] = lo | (hi << 4);
            out_idx += 1;
        }
        if let &[p0] = rem {
            let lo = inverse[usize::from(row[usize::from(p0)])];
            invalid |= lo;
            buf[out_idx] = lo;
            out_idx += 1;
        }
        if invalid & 0x80 != 0 {
            return false;
        }
        sink.extend_payload(&buf[..out_idx]);
        true
    }
}

/// Encoded radix row payload (`+32B` padded), 64-row group offsets (`group_count + 1`), plus
/// optional PFOR sparse exception table.
#[cfg(test)]
pub(super) struct RadixEncoded {
    pub(super) group_offsets: Vec<u32>,
    pub(super) payload: Vec<u8>,
    pub(super) exceptions: Option<Box<RadixExceptions>>,
}

/// Byte sizes that bound one [`encode_with_pfor_exceptions_into`] call.
pub(crate) struct PforSizes {
    /// Raw bytes of the valid rows; exceptions may hold at most a tenth of them.
    pub(crate) total_raw_bytes: u64,
    /// Expected payload bytes; only presizes the payload buffer.
    pub(crate) payload_estimate: u64,
    /// Wire bytes of the codec metadata (alphabet, skeleton) charged against the ceiling.
    pub(crate) meta_bytes: u64,
    /// Total wire bytes (`payload + meta_bytes + exceptions`) must be strictly below this.
    pub(crate) ceiling_bytes: u64,
}

/// PFOR exception budget: exceptions may cover at most 1/16 (6.25%) of the valid rows and
/// 1/10 of the raw bytes. Both divisions floor on purpose: a budget never rounds up.
struct ExceptionBudget {
    rows_max: u64,
    bytes_max: u64,
}

impl ExceptionBudget {
    const VALID_ROWS_DIVISOR: u64 = 16;
    const RAW_BYTES_DIVISOR: u64 = 10;

    fn new<'a>(rows: &dyn RowSource<'a>, total_raw_bytes: u64) -> Self {
        let valid_count: u64 = narrow(rows.len() - rows.null_count());
        Self {
            rows_max: valid_count / Self::VALID_ROWS_DIVISOR,
            bytes_max: total_raw_bytes / Self::RAW_BYTES_DIVISOR,
        }
    }

    /// True iff one more exception row of `row_len` bytes fits after `exception_count` rows
    /// holding `exception_bytes` bytes.
    fn admits(&self, exception_count: usize, exception_bytes: usize, row_len: usize) -> bool {
        narrow::<u64, _>(exception_count) < self.rows_max
            && narrow::<u64, _>(exception_bytes + row_len) <= self.bytes_max
    }
}

/// Exact wire-byte sizes of a radix encoding counted via [`CountingPforSink`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PforCounted {
    pub(crate) payload_bytes: u64,
    pub(crate) exception_wire_bytes: u64,
}

/// Output of the shared [`encode_pfor_with_sink`] driver.
struct PforSinkResult<S> {
    sink: S,
    exception_ids: Vec<u32>,
    exception_offsets: Vec<u32>,
    exception_wire_bytes: u64,
}

/// Single source of truth for PFOR radix encoding and count-only wire sizing.
///
/// Both [`encode_with_pfor_exceptions_into`] and [`count_with_pfor_exceptions`] run this exact row
/// loop, `ExceptionBudget`, exception id/offset accumulation, monotonic early-exit ceiling check,
/// and `RadixExceptions::wire_len_of` calculation so sizing can never drift from encoding.
fn encode_pfor_with_sink<'a, S: PforSink>(
    rows: &dyn RowSource<'a>,
    sizes: &PforSizes,
    mut sink: S,
    mut try_encode_row: impl FnMut(&[u8], &mut S) -> bool,
) -> Option<PforSinkResult<S>> {
    let meta_bytes = u64_to_usize(sizes.meta_bytes);
    let ceiling_bytes = u64_to_usize(sizes.ceiling_bytes);
    if meta_bytes >= ceiling_bytes {
        return None;
    }
    let body_ceiling = ceiling_bytes - meta_bytes;
    let budget = ExceptionBudget::new(rows, sizes.total_raw_bytes);
    let mut exception_ids = Vec::new();
    let mut exception_offsets = Vec::new();

    // `ROW_BATCH_SIZE == PACKED_GROUP_SIZE`, so every batch starts on a 64-row group boundary.
    let exceeded = try_for_each_row_batch(rows, |start, batch| {
        sink.push_group_offset();
        for (i, &row_opt) in batch.iter().enumerate() {
            let Some(row) = row_opt.filter(|r| !r.is_empty()) else {
                continue;
            };
            if !try_encode_row(row, &mut sink) {
                if !budget.admits(exception_ids.len(), sink.exception_data_bytes(), row.len()) {
                    return ControlFlow::Break(());
                }
                if exception_offsets.is_empty() {
                    exception_offsets.push(0u32);
                }
                exception_ids.push(narrow(start + i));
                sink.push_exception_bytes(row);
                exception_offsets.push(narrow(sink.exception_data_bytes()));
            }
            // `payload_len` and `exception_data_bytes` are monotonic and
            // `RadixExceptions::wire_len_of` is always `>= exception_data_bytes`, so reaching
            // `body_ceiling` rules out beating the ceiling.
            if sink.payload_len() + sink.exception_data_bytes() >= body_ceiling {
                return ControlFlow::Break(());
            }
        }
        ControlFlow::Continue(())
    });
    if exceeded.is_break() {
        return None;
    }
    sink.push_group_offset();
    assert!(
        narrow::<u64, _>(exception_ids.len()) <= budget.rows_max,
        "budget.admits caps the exception rows"
    );
    assert!(
        narrow::<u64, _>(sink.exception_data_bytes()) <= budget.bytes_max,
        "budget.admits caps the exception bytes"
    );
    let exception_wire = if exception_ids.is_empty() {
        assert!(
            exception_offsets.is_empty(),
            "the leading offset is pushed with the first exception"
        );
        0
    } else {
        RadixExceptions::wire_len_of(
            &exception_ids,
            &exception_offsets,
            sink.exception_data_bytes(),
        )
    };
    if narrow::<u64, _>(sink.payload_len() + exception_wire) + sizes.meta_bytes
        >= sizes.ceiling_bytes
    {
        return None;
    }
    Some(PforSinkResult {
        sink,
        exception_ids,
        exception_offsets,
        exception_wire_bytes: narrow(exception_wire),
    })
}

/// Count exact payload and PFOR exception wire bytes without allocating the packed payload.
///
/// Returns `Some` iff [`encode_with_pfor_exceptions_into`] with the same `rows`, `sizes`, and
/// `try_encode_row` returns `Some`.
pub(crate) fn count_with_pfor_exceptions<'a>(
    rows: &dyn RowSource<'a>,
    sizes: &PforSizes,
    try_encode_row: impl FnMut(&[u8], &mut CountingPforSink) -> bool,
) -> Option<PforCounted> {
    let result = encode_pfor_with_sink(
        rows,
        sizes,
        CountingPforSink {
            payload_bytes: 0,
            exception_data_bytes: 0,
        },
        try_encode_row,
    )?;
    Some(PforCounted {
        payload_bytes: result.sink.payload_bytes,
        exception_wire_bytes: result.exception_wire_bytes,
    })
}

/// Exact wire-byte check determining whether `Nibble16` with `alphabet` fits within the PFOR
/// exception budget and strictly beats `sizes.ceiling_bytes`, without allocating the payload.
pub(crate) fn nibble16_beats_ceiling<'a>(
    rows: &dyn RowSource<'a>,
    sizes: &PforSizes,
    alphabet: &Alphabet16,
) -> bool {
    count_with_pfor_exceptions(rows, sizes, |row, sink| alphabet.try_encode_row(row, sink))
        .is_some()
}

/// Exact wire-byte check determining whether `SkeletonNibble16` fits within the PFOR exception
/// budget and strictly beats `sizes.ceiling_bytes`, without allocating the payload.
pub(crate) fn skeleton_beats_ceiling<'a>(
    rows: &dyn RowSource<'a>,
    sizes: &PforSizes,
    alphabet: &Alphabet16,
    skeleton: &SkeletonTemplate,
) -> bool {
    count_with_pfor_exceptions(rows, sizes, |row, sink| {
        skeleton.try_encode_row(row, alphabet, sink)
    })
    .is_some()
}

/// Exact wire-byte check determining whether `Radix64` with `alphabet` fits within the PFOR
/// exception budget and strictly beats `sizes.ceiling_bytes`, without allocating the payload.
///
/// Returns `true` iff [`encode_with_pfor_exceptions_into`] with the same `rows` and `sizes`
/// (`payload_estimate` only presizes, so it is ignored here) returns `Some`.
pub(crate) fn radix64_beats_ceiling<'a>(
    rows: &dyn RowSource<'a>,
    sizes: &PforSizes,
    alphabet: &Alphabet64,
) -> bool {
    count_with_pfor_exceptions(rows, sizes, |row, sink| alphabet.try_encode_row(row, sink))
        .is_some()
}

/// Encode `rows` directly into `out` as `[group_offsets: [u32 LE; G]][packed_payload]` (zero
/// intermediate payload copy and zero trailing SIMD padding), returning `Some(exceptions)` if
/// exceptions fit within the PFOR budget and total wire bytes strictly beat `sizes.ceiling_bytes`.
///
/// On `None`, `out` is truncated back to its original length.
pub(crate) fn encode_with_pfor_exceptions_into<'a>(
    rows: &dyn RowSource<'a>,
    sizes: &PforSizes,
    out: &mut Vec<u8>,
    try_encode_row: impl FnMut(&[u8], &mut DirectPforSink<'_>) -> bool,
) -> Option<Option<Box<RadixExceptions>>> {
    let dir_start = out.len();
    let group_count = rows.len().div_ceil(PACKED_GROUP_SIZE);
    let dir_bytes = group_count * size_of::<u32>();
    out.reserve(dir_bytes + u64_to_usize(sizes.payload_estimate));
    out.resize(dir_start + dir_bytes, 0);
    let payload_start = out.len();
    let sink = DirectPforSink {
        out,
        dir_start: narrow(dir_start),
        payload_start: narrow(payload_start),
        group_count: narrow(group_count),
        next_group: 0,
        exception_data: Vec::new(),
    };
    let Some(PforSinkResult {
        sink:
            DirectPforSink {
                next_group,
                exception_data,
                ..
            },
        exception_ids,
        exception_offsets,
        ..
    }) = encode_pfor_with_sink(rows, sizes, sink, try_encode_row)
    else {
        out.truncate(dir_start);
        return None;
    };
    assert_eq!(
        next_group as usize, group_count,
        "every 64-row group offset must be written"
    );
    let exceptions = if exception_ids.is_empty() {
        None
    } else {
        Some(Box::new(RadixExceptions::new(
            exception_ids,
            exception_offsets,
            exception_data,
        )))
    };
    Some(exceptions)
}

/// Encode `rows` into a uniform radix payload with optional PFOR sparse exceptions.
///
/// `NULL` rows emit 0 payload bytes, are never placed in `RadixExceptions`, and never consume
/// the 6.25% PFOR exception budget (`exception_rows_max = valid_count / 16`).
///
/// Returns `None` if exceptions exceed budget (`<= 6.25%` valid rows and `<= 10%` raw bytes) or if
/// total wire bytes (`payload + meta_bytes + exceptions`) fail to strictly beat `ceiling_bytes`.
#[cfg(test)]
pub(super) const TEST_RADIX_PADDING_BYTES: usize = 32;

#[cfg(test)]
pub(super) fn encode_with_pfor_exceptions<'a>(
    rows: &dyn RowSource<'a>,
    sizes: &PforSizes,
    try_encode_row: impl FnMut(&[u8], &mut AllocatingPforSink) -> bool,
) -> Option<RadixEncoded> {
    let group_count = rows.len().div_ceil(PACKED_GROUP_SIZE);
    let sink = AllocatingPforSink {
        group_offsets: Vec::with_capacity(group_count + 1),
        payload: Vec::with_capacity(
            u64_to_usize(sizes.payload_estimate) + TEST_RADIX_PADDING_BYTES,
        ),
        exception_data: Vec::new(),
    };
    let PforSinkResult {
        sink:
            AllocatingPforSink {
                group_offsets,
                mut payload,
                mut exception_data,
            },
        mut exception_ids,
        mut exception_offsets,
        ..
    } = encode_pfor_with_sink(rows, sizes, sink, try_encode_row)?;
    assert_eq!(
        group_offsets.len(),
        group_count + 1,
        "one payload offset per 64-row group plus the end"
    );

    let exceptions = if exception_ids.is_empty() {
        None
    } else {
        shrink_if_oversized(&mut exception_ids);
        shrink_if_oversized(&mut exception_offsets);
        shrink_if_oversized(&mut exception_data);
        Some(Box::new(RadixExceptions::new(
            exception_ids,
            exception_offsets,
            exception_data,
        )))
    };
    payload.resize(payload.len() + TEST_RADIX_PADDING_BYTES, 0);
    shrink_if_oversized(&mut payload);
    Some(RadixEncoded {
        group_offsets,
        payload,
        exceptions,
    })
}

/// Reusable row-level radix telemetry accumulator (byte mask, tail byte mask, and 0..=64 length
/// histogram) shared by [`RadixSampleBuilder`] and `AnchorSampleTally`.
pub(crate) struct RadixTelemetry {
    pub(crate) byte_mask: [u64; 4],
    pub(crate) byte_mask_saturated: bool,
    pub(crate) tail_byte_mask: [u64; 4],
    pub(crate) length_histogram: [u16; 65],
}

impl RadixTelemetry {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            byte_mask: [0u64; 4],
            byte_mask_saturated: false,
            tail_byte_mask: [0u64; 4],
            length_histogram: [0u16; 65],
        }
    }

    #[inline]
    pub(crate) fn reset(&mut self) {
        *self = Self::new();
    }

    /// Update `byte_mask` (with 64-byte chunked saturation once distinct bytes exceed
    /// `max_distinct`, capped at `max_row_bytes` per row), `tail_byte_mask` (last 8 bytes of
    /// non-empty rows), and `length_histogram` for one valid row. Returns the number of bytes
    /// scanned.
    #[inline]
    pub(crate) fn record_row(
        &mut self,
        row: &[u8],
        max_row_bytes: usize,
        max_distinct: u32,
    ) -> usize {
        if row.len() <= 64 {
            self.length_histogram[row.len()] += 1;
        }
        if !row.is_empty() {
            let tail_start = row.len().saturating_sub(TAIL_MASK_BYTES);
            for &byte in &row[tail_start..] {
                self.tail_byte_mask[usize::from(byte >> 6)] |= 1u64 << (byte & 63);
            }
        }
        let scan_len = row.len().min(max_row_bytes);
        if !self.byte_mask_saturated {
            for chunk in row[..scan_len].chunks(64) {
                for &byte in chunk {
                    self.byte_mask[usize::from(byte >> 6)] |= 1u64 << (byte & 63);
                }
                if mask_popcount(self.byte_mask) > max_distinct {
                    self.byte_mask_saturated = true;
                    break;
                }
            }
        }
        scan_len
    }
}

/// Running byte-budgeted state for [`RadixSample::from_source`].
struct RadixSampleBuilder<'a> {
    rows: Vec<&'a [u8]>,
    telemetry: RadixTelemetry,
    scanned_bytes: u32,
}

impl<'a> RadixSampleBuilder<'a> {
    fn new(capacity: usize) -> Self {
        Self {
            rows: Vec::with_capacity(capacity),
            telemetry: RadixTelemetry::new(),
            scanned_bytes: 0,
        }
    }

    fn reset(&mut self) {
        self.rows.clear();
        self.telemetry.reset();
        self.scanned_bytes = 0;
    }

    #[inline]
    fn push(&mut self, row: &'a [u8]) {
        self.rows.push(row);
        let scan_len =
            self.telemetry
                .record_row(row, RADIX_SAMPLE_ROW_BYTES_MAX, RADIX64_DISTINCT_BYTES_MAX);
        self.scanned_bytes += narrow::<u32, _>(scan_len);
    }

    #[inline]
    fn budget_exhausted(&self) -> bool {
        !self.rows.is_empty() && (self.scanned_bytes as usize) >= RADIX_SAMPLE_BYTES_MAX
    }

    fn finish(self) -> RadixSample<'a> {
        RadixSample::from_telemetry(
            self.rows,
            self.telemetry.byte_mask,
            self.telemetry.tail_byte_mask,
            self.telemetry.length_histogram,
        )
    }
}

/// Sparse-NULL backfill skipping empty `""` rows, using the validity bitmap `u64` words when
/// available so 99.9% NULL blocks avoid per-row null checks.
fn backfill_sparse_radix_sample<'a>(
    rows: &dyn RowSource<'a>,
    sample_target: usize,
    valid_count: usize,
    builder: &mut RadixSampleBuilder<'a>,
) {
    builder.reset();
    let valid_stride = (valid_count / sample_target).max(1);
    let mut seen_valid = 0usize;
    if let Some(bitmap) = rows.validity_bitmap() {
        let row_count = rows.len();
        let word_count = row_count.div_ceil(BITMAP_WORD_BITS);
        for word_idx in 0..word_count {
            let mut word = crate::util::bitmap::validity_word(Some(bitmap), word_idx, row_count);
            let base = word_idx * BITMAP_WORD_BITS;
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                word &= word - 1;
                let row_index = base + bit;
                if row_index >= row_count {
                    break;
                }
                let row = rows.row(row_index);
                if row.is_empty() {
                    continue;
                }
                if seen_valid.is_multiple_of(valid_stride) {
                    builder.push(row);
                    if builder.rows.len() >= sample_target || builder.budget_exhausted() {
                        return;
                    }
                }
                seen_valid += 1;
            }
        }
        return;
    }
    for row_index in 0..rows.len() {
        let Some(row) = rows.row_opt(row_index) else {
            continue;
        };
        if row.is_empty() {
            continue;
        }
        if seen_valid.is_multiple_of(valid_stride) {
            builder.push(row);
            if builder.rows.len() >= sample_target || builder.budget_exhausted() {
                return;
            }
        }
        seen_valid += 1;
    }
}

/// Number of trailing bytes per non-empty sampled row accumulated into `tail_byte_mask` for
/// the prefix-invariant radix prefilter.
const TAIL_MASK_BYTES: usize = 8;

/// Fused sample telemetry reused across anchor selection and radix discovery (zero redundant
/// sampling passes). Samples exclusively non-null rows so high-NULL columns still discover
/// algebraic radix formats cleanly.
pub(crate) struct RadixSample<'a> {
    pub(crate) rows: Vec<&'a [u8]>,
    pub(crate) byte_mask: [u64; 4],
    pub(crate) distinct_bytes: u32,
    /// 256-bit presence mask over the last [`TAIL_MASK_BYTES`] (8) bytes of every non-empty
    /// sampled row, invariant to arbitrary URL/ARN/path prefixes.
    pub(crate) tail_byte_mask: [u64; 4],
    pub(crate) length_histogram: [u16; 65],
}

impl<'a> RadixSample<'a> {
    /// Distinct bytes observed across the last 8 bytes of non-empty sampled rows.
    #[inline]
    #[must_use]
    pub(crate) fn tail_distinct_bytes(&self) -> u32 {
        mask_popcount(self.tail_byte_mask)
    }

    /// True iff `tail_distinct_bytes()` admits any Radix residual (clean `<= 64` when PFOR has 0
    /// row budget, or `<= RADIX64_DISTINCT_BYTES_MAX` = 96 when `valid_count >= 16` admits PFOR
    /// exceptions).
    #[inline]
    #[must_use]
    pub(crate) fn tail_admits_radix(&self, valid_count: usize) -> bool {
        let cap = if valid_count < PFOR_ROWS_DIVISOR {
            64
        } else {
            RADIX64_DISTINCT_BYTES_MAX
        };
        self.tail_distinct_bytes() <= cap
    }

    /// Build a [`RadixSample`] from pre-accumulated row slices and telemetry.
    #[must_use]
    pub(crate) fn from_telemetry(
        rows: Vec<&'a [u8]>,
        byte_mask: [u64; 4],
        tail_byte_mask: [u64; 4],
        length_histogram: [u16; 65],
    ) -> Self {
        let distinct_bytes = mask_popcount(byte_mask);
        let histogram_rows: usize = length_histogram
            .iter()
            .map(|&count| usize::from(count))
            .sum();
        assert!(
            histogram_rows <= rows.len(),
            "each sampled row is counted in at most one length bucket"
        );
        Self {
            rows,
            byte_mask,
            distinct_bytes,
            tail_byte_mask,
            length_histogram,
        }
    }

    /// Collect a byte-budgeted stratified sample of up to [`RADIX_SAMPLE_ROWS_MAX`] valid rows
    /// (capping per-row scanning at `512 B` and total scanned bytes at `128 KiB`).
    #[must_use]
    pub(crate) fn from_source(rows: &dyn RowSource<'a>) -> Self {
        let row_count = rows.len();
        let valid_count = row_count - rows.null_count();
        if valid_count == 0 {
            return Self {
                rows: Vec::new(),
                byte_mask: [0u64; 4],
                distinct_bytes: 0,
                tail_byte_mask: [0u64; 4],
                length_histogram: [0u16; 65],
            };
        }
        let sample_target = valid_count.min(RADIX_SAMPLE_ROWS_MAX);
        let mut builder = RadixSampleBuilder::new(sample_target);
        if row_count <= RADIX_SAMPLE_ROWS_MAX {
            let _ = try_for_each_row_batch(rows, |_, batch| {
                for &row_opt in batch {
                    if let Some(row) = row_opt {
                        builder.push(row);
                        if builder.budget_exhausted() {
                            return ControlFlow::Break(());
                        }
                    }
                }
                ControlFlow::Continue(())
            });
        } else {
            // Smooth stratified sampling across `RADIX_SAMPLE_ROWS_MAX` disjoint strata with
            // golden-ratio jitter: zero cliff at 1023 -> 1024 and immune to power-of-2 periodicity.
            let strata = RADIX_SAMPLE_ROWS_MAX;
            for k in 0..strata {
                let lo = (k * row_count) / strata;
                let hi = ((k + 1) * row_count) / strata;
                let width = hi - lo;
                let jitter =
                    (((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize) % width;
                if let Some(row) = rows.row_opt(lo + jitter) {
                    builder.push(row);
                    if builder.budget_exhausted() {
                        break;
                    }
                }
            }
        }
        // On sparse-valid blocks (>85% NULLs), backfill non-empty valid rows via bitmap/scan.
        let sample_short_of_valid_rows =
            rows.has_nulls() && builder.rows.len() < sample_target.min(64);
        if builder.rows.is_empty() || sample_short_of_valid_rows {
            backfill_sparse_radix_sample(rows, sample_target, valid_count, &mut builder);
        }
        builder.finish()
    }

    /// Convenience wrapper for unit tests over non-null slices.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn from_rows(rows: &[&'a [u8]]) -> Self {
        Self::from_source(&rows)
    }
}

/// Candidate 4-bit algebraic radix encoding discovered from a block (clean or PFOR-patched).
pub(crate) enum Radix4Candidate {
    SkeletonNibble16 {
        alphabet: Box<Alphabet16>,
        skeleton: Box<SkeletonTemplate>,
    },
    Nibble16 {
        alphabet: Box<Alphabet16>,
        /// True iff the exact full-block scan confirmed every valid row fits `alphabet`.
        all_fit: bool,
    },
}

/// Sample-discovered 6-bit (`Radix64`) candidate (zero full-block scan until committed).
#[derive(Clone)]
pub(crate) struct Radix64Candidate {
    pub(crate) alphabet: Box<Alphabet64>,
    pub(crate) high_entropy: bool,
    pub(crate) sample_mask: [u64; 4],
    pub(crate) sample_exact: bool,
}

impl Radix4Candidate {
    /// Discover a 4-bit (`SkeletonNibble16` or `Nibble16`) candidate using fused sample telemetry.
    ///
    /// Supports both clean 100%-matching blocks (`exceptions == None`) and dirty columns where
    /// `>= 95%` of sampled valid rows match the skeleton/alphabet (outliers isolated in
    /// `RadixExceptions`).
    #[must_use]
    pub(crate) fn discover<'a>(sample: &RadixSample<'_>, rows: &dyn RowSource<'a>) -> Option<Self> {
        let valid_count = rows.len() - rows.null_count();
        if valid_count == 0 || sample.rows.is_empty() {
            return None;
        }
        let sample_count = sample.rows.len();

        // Check whether a single length in `SKELETON_LEN_MIN..=64` accounts for enough rows.
        let mut best_len = 0usize;
        let mut best_count = 0usize;
        let length_counts = sample.length_histogram.iter().enumerate();
        for (len, &count_u16) in length_counts.skip(SKELETON_LEN_MIN) {
            let count = usize::from(count_u16);
            if count > best_count {
                best_count = count;
                best_len = len;
            }
        }
        let empty_count = usize::from(sample.length_histogram[0]);
        let skeleton_viable = best_count > 0
            && (best_count + empty_count) * 100 >= sample_count * SKELETON_ROWS_PERCENT_MIN;

        // Fast O(1) reject for prose/JSON/UTF-8 columns with wide byte alphabets and no skeleton.
        if !skeleton_viable && sample.distinct_bytes > RADIX4_DISTINCT_BYTES_MAX {
            return None;
        }

        if skeleton_viable
            && let Some((alphabet, skeleton)) = discover_skeleton(&sample.rows, rows, best_len)
        {
            return Some(Self::SkeletonNibble16 {
                alphabet: Box::new(alphabet),
                skeleton: Box::new(skeleton),
            });
        }

        if sample.distinct_bytes == 16 {
            // The sample already fills all 16 nibble slots, so an exact scan cannot discover any
            // new byte; let `encode_with_pfor_exceptions_into` handle clean and PFOR-dirty rows in
            // one pass.
            return Some(Self::Nibble16 {
                alphabet: Box::new(Alphabet16::from_mask(sample.byte_mask)),
                all_fit: false,
            });
        }
        if sample.distinct_bytes < 16
            && let Some(exact) = discover_nibble16_exact(sample.byte_mask, rows)
        {
            return Some(exact);
        }

        // Dirty-column PFOR fallback (17..=48 distinct sample bytes, or a clean sample with rare
        // dirty rows): take top-16 bytes from the sample and require >= 95% valid-row coverage.
        if sample.distinct_bytes <= RADIX4_DISTINCT_BYTES_MAX && valid_count >= PFOR_ROWS_DIVISOR {
            return discover_nibble16_pfor(&sample.rows);
        }

        None
    }
}

/// Exact full-block 4-bit alphabet scan: covers 100% of valid rows within `<= 16` distinct bytes,
/// stopping early once all 16 slots fill.
fn discover_nibble16_exact<'a>(
    sample_mask: [u64; 4],
    rows: &dyn RowSource<'a>,
) -> Option<Radix4Candidate> {
    let mut full_mask = sample_mask;
    if let ControlFlow::Break(result) = try_for_each_row_batch(rows, |_, batch| {
        for &row_opt in batch {
            let Some(row) = row_opt else {
                continue;
            };
            for &byte in row {
                full_mask[usize::from(byte >> 6)] |= 1u64 << (byte & 63);
            }
            let pop = mask_popcount(full_mask);
            if pop > 16 {
                return ControlFlow::Break(None);
            }
            if pop == 16 {
                // All 16 nibble slots are full; let `encode_with_pfor_exceptions_into` verify
                // remaining rows in one pass.
                return ControlFlow::Break(Some(Radix4Candidate::Nibble16 {
                    alphabet: Box::new(Alphabet16::from_mask(full_mask)),
                    all_fit: false,
                }));
            }
        }
        ControlFlow::Continue(())
    }) {
        return result;
    }
    Some(Radix4Candidate::Nibble16 {
        alphabet: Box::new(Alphabet16::from_mask(full_mask)),
        all_fit: true,
    })
}

/// Top-16 PFOR fallback candidate on a sample with `<= RADIX4_DISTINCT_BYTES_MAX` distinct bytes.
fn discover_nibble16_pfor(sample_rows: &[&[u8]]) -> Option<Radix4Candidate> {
    let mut counts = [0u32; 256];
    for &row in sample_rows {
        for &byte in row.iter().take(RADIX_SAMPLE_ROW_BYTES_MAX) {
            counts[usize::from(byte)] += 1;
        }
    }
    let alphabet = Alphabet16::from_mask(top_k_mask::<16>(&counts));
    let covered = sample_rows
        .iter()
        .filter(|&&row| alphabet.covers(row))
        .count();
    (covered * 100 >= sample_rows.len() * PFOR_COVERAGE_PERCENT_MIN).then(|| {
        Radix4Candidate::Nibble16 {
            alphabet: Box::new(alphabet),
            all_fit: false,
        }
    })
}

/// Sample-only `Radix64` discovery (zero full-block byte scan).
///
/// Fast-rejects in `O(1)` when `sample.distinct_bytes > RADIX64_DISTINCT_BYTES_MAX`, evaluates the
/// unified uncorrected Shannon bigram entropy + 8-gram uniqueness gate on the already-collected
/// sample rows, and builds either an exact `<= 64`-byte alphabet or a PFOR top-64 alphabet
/// covering `>= PFOR_COVERAGE_PERCENT_MIN` of sampled rows.
#[must_use]
pub(crate) fn discover_radix64_sample(sample: &RadixSample<'_>) -> Option<Radix64Candidate> {
    if sample.rows.is_empty() || sample.distinct_bytes > RADIX64_DISTINCT_BYTES_MAX {
        return None;
    }

    let (alphabet, sample_exact) = if sample.distinct_bytes <= 64 {
        (Alphabet64::from_mask(sample.byte_mask), true)
    } else {
        let mut counts = [0u32; 256];
        for &row in &sample.rows {
            for &byte in row.iter().take(RADIX_SAMPLE_ROW_BYTES_MAX) {
                counts[usize::from(byte)] += 1;
            }
        }
        let alphabet = Alphabet64::from_mask(top_k_mask::<64>(&counts));
        let covered = sample
            .rows
            .iter()
            .filter(|&&row| alphabet.covers(row))
            .count();
        if covered * 100 < sample.rows.len() * PFOR_COVERAGE_PERCENT_MIN {
            return None;
        }
        (alphabet, false)
    };

    let stats = radix_entropy_stats(sample, &alphabet);
    let high_entropy = stats.is_high_entropy(RADIX64_ENTROPY_BIGRAMS_MIN, RADIX64_ENTROPY_BPC_MIN);
    Some(Radix64Candidate {
        alphabet: Box::new(alphabet),
        high_entropy,
        sample_mask: sample.byte_mask,
        sample_exact,
    })
}

/// Before encoding a committed `Radix64` candidate whose sample saw `< 64` distinct bytes,
/// absorb any remaining valid alphabet characters up to 64 so clean columns with a rare 63rd
/// character stay zero-exception.
#[must_use]
pub(crate) fn refine_radix64_alphabet<'a>(
    candidate: Radix64Candidate,
    rows: &dyn RowSource<'a>,
) -> Box<Alphabet64> {
    if !candidate.sample_exact || mask_popcount(candidate.sample_mask) >= 64 {
        return candidate.alphabet;
    }
    let mut full_mask = candidate.sample_mask;
    let _ = try_for_each_row_batch(rows, |_, batch| {
        for &row_opt in batch {
            let Some(row) = row_opt else {
                continue;
            };
            let mut next_mask = full_mask;
            for &byte in row {
                next_mask[usize::from(byte >> 6)] |= 1u64 << (byte & 63);
            }
            if mask_popcount(next_mask) <= 64 {
                full_mask = next_mask;
                if mask_popcount(full_mask) == 64 {
                    return ControlFlow::Break(());
                }
            }
        }
        ControlFlow::Continue(())
    });
    for (full_word, sample_word) in full_mask.iter().zip(candidate.sample_mask) {
        assert_eq!(
            full_word & sample_word,
            sample_word,
            "refinement only adds bytes to the sampled alphabet"
        );
    }
    Box::new(Alphabet64::from_mask(full_mask))
}

#[inline]
fn matches_constant_mask(row: &[u8], template_bytes: &[u8; 64], mut constant_mask: u64) -> bool {
    while constant_mask != 0 {
        let position = constant_mask.trailing_zeros() as usize;
        if row[position] != template_bytes[position] {
            return false;
        }
        constant_mask &= constant_mask - 1;
    }
    true
}

/// Absorb any rare valid variable bytes up to 16 from clean skeleton-matching valid rows so
/// clean columns never suffer spurious exceptions. Returns `false` if outliers exceed budget.
fn absorb_skeleton_variable_bytes<'a>(
    rows: &dyn RowSource<'a>,
    skeleton: &SkeletonTemplate,
    len: usize,
    valid_count: usize,
    variable_mask: &mut [u64; 4],
) -> bool {
    let scan_outliers_max = valid_count / PFOR_ROWS_DIVISOR;
    let mut outliers = 0usize;
    let variable_positions = &skeleton.variable_positions[..usize::from(skeleton.variable_len)];
    if let ControlFlow::Break(false) = try_for_each_row_batch(rows, |_, batch| {
        for &row_opt in batch {
            let Some(row) = row_opt.filter(|r| !r.is_empty()) else {
                continue;
            };
            if row.len() != len
                || !matches_constant_mask(row, &skeleton.template_bytes, skeleton.constant_mask)
            {
                outliers += 1;
                if outliers > scan_outliers_max {
                    return ControlFlow::Break(false);
                }
                continue;
            }
            let mut next_mask = *variable_mask;
            for &variable_position in variable_positions {
                let byte = row[usize::from(variable_position)];
                next_mask[usize::from(byte >> 6)] |= 1u64 << (byte & 63);
            }
            if mask_popcount(next_mask) <= 16 {
                *variable_mask = next_mask;
                if mask_popcount(*variable_mask) == 16 {
                    return ControlFlow::Break(true);
                }
            } else {
                outliers += 1;
                if outliers > scan_outliers_max {
                    return ControlFlow::Break(false);
                }
            }
        }
        ControlFlow::Continue(())
    }) {
        return false;
    }
    assert!(
        mask_popcount(*variable_mask) <= 16,
        "only masks that fit a 4-bit alphabet are absorbed"
    );
    true
}

/// The positions of `len`-byte rows that hold one byte in at least
/// [`SKELETON_CONSTANT_PERCENT_MIN`] of `matching_len` rows: their mask, the template with those
/// bytes set, and their count.
fn discover_skeleton_constants(matching_len: &[&[u8]], len: usize) -> (u64, [u8; 64], usize) {
    let constant_match_min = (matching_len.len() * SKELETON_CONSTANT_PERCENT_MIN).div_ceil(100);
    let max_mismatches = matching_len.len() - constant_match_min;
    let mut constant_mask = 0u64;
    let mut template_bytes = [0u8; 64];
    let mut constant_count = 0usize;
    for position in 0..len {
        // Test candidate constant bytes from up to the first 3 length-matching rows so a dirty
        // row 0 never breaks delimiter detection.
        let found = matching_len.iter().take(3).find_map(|probe_row| {
            let candidate = probe_row[position];
            let mut mismatches = 0usize;
            for &row in matching_len {
                if row[position] != candidate {
                    mismatches += 1;
                    if mismatches > max_mismatches {
                        return None;
                    }
                }
            }
            Some(candidate)
        });
        if let Some(constant_byte) = found {
            constant_mask |= 1u64 << position;
            template_bytes[position] = constant_byte;
            constant_count += 1;
        }
    }
    assert_eq!(
        constant_mask.count_ones() as usize,
        constant_count,
        "one mask bit per constant position"
    );
    if len < 64 {
        assert_eq!(
            constant_mask >> len,
            0,
            "constant positions lie inside the row"
        );
    }
    (constant_mask, template_bytes, constant_count)
}

fn discover_skeleton<'a>(
    sample: &[&[u8]],
    rows: &dyn RowSource<'a>,
    len: usize,
) -> Option<(Alphabet16, SkeletonTemplate)> {
    assert!(
        len <= 64,
        "skeleton lengths come from the 0..=64 length histogram"
    );
    assert!(
        len >= SKELETON_LEN_MIN,
        "discover only proposes length buckets SKELETON_LEN_MIN..=64"
    );
    let matching_len: Vec<&[u8]> = sample
        .iter()
        .copied()
        .filter(|row| row.len() == len)
        .collect();
    if matching_len.is_empty() {
        return None;
    }
    let (constant_mask, template_bytes, constant_count) =
        discover_skeleton_constants(&matching_len, len);
    // `discover_skeleton_constants` asserts its positions lie inside the row, so
    // `constant_count <= len`.
    if constant_count < SKELETON_CONSTANTS_MIN || len - constant_count < SKELETON_VARIABLES_MIN {
        return None;
    }

    let skeleton = SkeletonTemplate::from_parts(narrow(len), template_bytes, constant_mask);

    // Collect variable-position byte frequencies across delimiter-matching sampled rows.
    let mut variable_mask = [0u64; 4];
    let mut variable_counts = [0u32; 256];
    let mut delimiter_matches = 0usize;
    let variable_positions = &skeleton.variable_positions[..usize::from(skeleton.variable_len)];
    for &row in &matching_len {
        if !matches_constant_mask(row, &template_bytes, constant_mask) {
            continue;
        }
        delimiter_matches += 1;
        for &variable_position in variable_positions {
            let byte = row[usize::from(variable_position)];
            variable_mask[usize::from(byte >> 6)] |= 1u64 << (byte & 63);
            variable_counts[usize::from(byte)] += 1;
        }
    }
    let empty_count = sample.iter().filter(|row| row.is_empty()).count();
    if delimiter_matches == 0
        || (delimiter_matches + empty_count) * 100 < sample.len() * SKELETON_ROWS_PERCENT_MIN
    {
        return None;
    }

    let valid_count = rows.len() - rows.null_count();
    let variable_distinct = mask_popcount(variable_mask);
    if variable_distinct <= 16 {
        if variable_distinct < 16
            && !absorb_skeleton_variable_bytes(
                rows,
                &skeleton,
                len,
                valid_count,
                &mut variable_mask,
            )
        {
            return None;
        }
        return Some((Alphabet16::from_mask(variable_mask), skeleton));
    }

    if variable_distinct <= RADIX4_DISTINCT_BYTES_MAX && valid_count >= PFOR_ROWS_DIVISOR {
        let alphabet = Alphabet16::from_mask(top_k_mask::<16>(&variable_counts));
        let covered = sample
            .iter()
            .filter(|&&row| row.is_empty() || skeleton.matches_row(row, &alphabet))
            .count();
        if covered * 100 >= sample.len() * PFOR_COVERAGE_PERCENT_MIN {
            return Some((alphabet, skeleton));
        }
    }

    None
}

/// Build a 256-bit mask of the `K` most frequent non-zero bytes (deterministic tie-break by byte).
fn top_k_mask<const K: usize>(counts: &[u32; 256]) -> [u64; 4] {
    let mut pairs: [(u32, u8); 256] = std::array::from_fn(|byte| (counts[byte], narrow(byte)));
    pairs.sort_unstable_by(|left, right| right.0.cmp(&left.0).then_with(|| left.1.cmp(&right.1)));
    let mut mask = [0u64; 4];
    for &(count, byte) in pairs.iter().take(K) {
        if count == 0 {
            break;
        }
        mask[usize::from(byte >> 6)] |= 1u64 << (byte & 63);
    }
    assert!(
        mask_popcount(mask) as usize <= K,
        "at most K distinct bytes are taken"
    );
    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tail_distinct_bytes_filters_wide_alphabet_tails() {
        // Wide binary tails (> 64 distinct bytes in last 8 bytes) -> reject Radix immediately.
        let wide_storage: Vec<Vec<u8>> = (0..128u16)
            .map(|i| {
                (0..16u16)
                    .map(|j| ((i * 13 + j * 29) & 0xFF) as u8)
                    .collect()
            })
            .collect();
        let wide_refs: Vec<&[u8]> = wide_storage.iter().map(Vec::as_slice).collect();
        let wide_sample = RadixSample::from_rows(&wide_refs);
        assert!(wide_sample.tail_distinct_bytes() > 64);
        assert!(!wide_sample.tail_admits_radix(wide_refs.len()));

        // Multi-prefix URLs with hex tails: full-row distinct bytes include URL chars, while the
        // last 8 tail bytes have <= 16 distinct hex digits -> admits Radix!
        let hex_url_storage: Vec<Vec<u8>> = (0..128usize)
            .map(|i| format!("https://UPPER-Host_{i:02}.Example.ORG/Path/{i:016x}").into_bytes())
            .collect();
        let hex_url_refs: Vec<&[u8]> = hex_url_storage.iter().map(Vec::as_slice).collect();
        let hex_sample = RadixSample::from_rows(&hex_url_refs);
        assert!(hex_sample.tail_distinct_bytes() <= 16);
        assert!(hex_sample.tail_admits_radix(hex_url_refs.len()));
    }

    #[test]
    fn distribution_shift_entropy_uses_golden_coprime_step() {
        // First half: 256 rows of uniform random 64-hex (high entropy ~4.0 bpc).
        // Second half: 256 rows of low-entropy `"0000...1111"` (alternating constant nibbles).
        // Because `radix_entropy_stats` traverses `sample.rows` via `golden_coprime_step`, it sees
        // BOTH halves before hitting `ENTROPY_BIGRAMS_CAP` and does NOT fast-path as high entropy.
        let mut rng = 0xDEAD_BEEF_CAFE_BABEu64;
        let mut storage: Vec<Vec<u8>> = Vec::with_capacity(512);
        for _ in 0..256 {
            let mut row = Vec::with_capacity(64);
            for _ in 0..64 {
                rng = rng
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                row.push(b"0123456789abcdef"[(rng >> 60) as usize]);
            }
            storage.push(row);
        }
        for i in 0u8..=255 {
            let mut row = vec![b'0'; 64];
            row[63] = b'0' + (i & 7);
            storage.push(row);
        }
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let sample = RadixSample::from_rows(&refs);
        let alphabet = Alphabet16::from_mask(sample.byte_mask);
        let stats = radix_entropy_stats(&sample, &alphabet);
        assert!(
            !stats.is_high_entropy(NIBBLE16_ENTROPY_BIGRAMS_MIN, NIBBLE16_ENTROPY_BPC_MIN),
            "distribution-shifted block must not pass high-entropy gate: {stats:?}"
        );

        // Same check for `skeleton_entropy_stats` on shifted UUIDs (first half random UUIDv4,
        // second half all-zeros UUID with varying final nibble).
        let mut uuid_storage: Vec<Vec<u8>> = Vec::with_capacity(512);
        for _ in 0..256 {
            let mut row = Vec::with_capacity(36);
            for pos in 0..36 {
                if matches!(pos, 8 | 13 | 18 | 23) {
                    row.push(b'-');
                } else {
                    rng = rng
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    row.push(b"0123456789abcdef"[(rng >> 60) as usize]);
                }
            }
            uuid_storage.push(row);
        }
        for i in 0..256 {
            uuid_storage.push(format!("00000000-0000-0000-0000-0000000000{:02x}", i).into_bytes());
        }
        let uuid_refs: Vec<&[u8]> = uuid_storage.iter().map(Vec::as_slice).collect();
        let uuid_sample = RadixSample::from_rows(&uuid_refs);
        let Some(Radix4Candidate::SkeletonNibble16 {
            alphabet: skel_alphabet,
            skeleton,
        }) = Radix4Candidate::discover(&uuid_sample, &uuid_refs.as_slice())
        else {
            panic!("expected SkeletonNibble16 discovery on UUID fixture");
        };
        let sk_stats = skeleton_entropy_stats(&uuid_sample, &skeleton, &skel_alphabet);
        assert!(
            !sk_stats.is_high_entropy(NIBBLE16_ENTROPY_BIGRAMS_MIN, NIBBLE16_ENTROPY_BPC_MIN),
            "distribution-shifted UUIDs must not pass high-entropy gate: {sk_stats:?}"
        );
    }

    #[test]
    fn skeleton_discovery_ignores_empty_valid_residuals_as_zero_exception_rows() {
        // 1. 14 UUIDs using 15 distinct hex digits (`0..=e`, so `variable_distinct = 15 < 16`
        //    triggers `absorb_skeleton_variable_bytes`) + 1 empty `""` row (`valid_count = 15`,
        //    so `scan_outliers_max = 15 / 16 = 0`). The empty row must not count as an outlier.
        let digits15 = b"0123456789abcde";
        let mut small_storage: Vec<Vec<u8>> = (0..14usize)
            .map(|i| {
                let mut row = Vec::with_capacity(36);
                for pos in 0..36 {
                    if matches!(pos, 8 | 13 | 18 | 23) {
                        row.push(b'-');
                    } else {
                        row.push(digits15[(i * 7 + pos * 3) % digits15.len()]);
                    }
                }
                row
            })
            .collect();
        small_storage.push(Vec::new());
        let small_refs: Vec<&[u8]> = small_storage.iter().map(Vec::as_slice).collect();
        let small_sample = RadixSample::from_rows(&small_refs);
        let Some(Radix4Candidate::SkeletonNibble16 { alphabet, skeleton }) =
            Radix4Candidate::discover(&small_sample, &small_refs.as_slice())
        else {
            panic!("expected SkeletonNibble16 on 14 UUIDs + 1 empty row");
        };
        let total_raw: u64 = small_refs.iter().map(|r| r.len() as u64).sum();
        let counted = count_with_pfor_exceptions(
            &small_refs.as_slice(),
            &PforSizes {
                total_raw_bytes: total_raw,
                payload_estimate: total_raw / 2,
                meta_bytes: (Alphabet16::WIRE_LEN + skeleton.wire_len()) as u64,
                ceiling_bytes: total_raw,
            },
            |row, sink| skeleton.try_encode_row(row, &alphabet, sink),
        )
        .expect("skeleton PFOR count should succeed");
        assert_eq!(
            counted.exception_wire_bytes, 0,
            "empty valid residual must emit 0 PFOR exceptions"
        );

        // 2. 92% clean 16-hex UUIDs + 1% PFOR-outlier UUIDs (introducing `'g'` so
        //    `variable_distinct = 17` hits the PFOR coverage path) + 7% empty `""` residuals:
        //    99% non-outlier coverage (>= 95%) must discover `SkeletonNibble16`.
        let digits16 = b"0123456789abcdef";
        let mut mixed_storage: Vec<Vec<u8>> = Vec::with_capacity(100);
        for i in 0..92usize {
            let mut row = Vec::with_capacity(36);
            for pos in 0..36 {
                if matches!(pos, 8 | 13 | 18 | 23) {
                    row.push(b'-');
                } else {
                    row.push(digits16[(i * 5 + pos * 11) % digits16.len()]);
                }
            }
            mixed_storage.push(row);
        }
        // 1 row with a 17th variable byte (`'g'`) so `variable_distinct == 17`.
        mixed_storage.push(b"g1234567-89ab-cdef-0123-456789abcdef".to_vec());
        for _ in 0..7 {
            mixed_storage.push(Vec::new());
        }
        let mixed_refs: Vec<&[u8]> = mixed_storage.iter().map(Vec::as_slice).collect();
        let mixed_sample = RadixSample::from_rows(&mixed_refs);
        assert!(
            matches!(
                Radix4Candidate::discover(&mixed_sample, &mixed_refs.as_slice()),
                Some(Radix4Candidate::SkeletonNibble16 { .. })
            ),
            "92% UUIDs + 1% outlier + 7% empty residuals must discover SkeletonNibble16"
        );
    }

    #[test]
    fn chunked_radix_packers_roundtrip_and_rollback_every_length_and_exception_offset() {
        use super::super::{decode_nibble16_scalar, decode_radix64_scalar};

        let a16 = Alphabet16::from_digit_bytes(*b"0123456789abcdef");
        let a64 = Alphabet64::from_digit_bytes(
            *b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/",
        );
        for len in 0..=40usize {
            let row16: Vec<u8> = (0..len)
                .map(|i| a16.digit_bytes()[(i * 7 + 3) % 16])
                .collect();
            let mut packed16 = vec![0xAAu8; 3];
            assert!(a16.try_encode_row(&row16, &mut packed16));
            let mut count16 = CountingPforSink {
                payload_bytes: 0,
                exception_data_bytes: 0,
            };
            assert!(a16.try_encode_row(&row16, &mut count16));
            assert_eq!(packed16.len() - 3, count16.payload_len());
            let mut decoded16 = vec![0u8; len];
            decode_nibble16_scalar(&packed16[3..], len, &a16, &mut decoded16);
            assert_eq!(decoded16, row16);

            let row64: Vec<u8> = (0..len)
                .map(|i| a64.digit_bytes()[(i * 13 + 5) % 64])
                .collect();
            let mut packed64 = vec![0xBBu8; 5];
            assert!(a64.try_encode_row(&row64, &mut packed64));
            let mut count64 = CountingPforSink {
                payload_bytes: 0,
                exception_data_bytes: 0,
            };
            assert!(a64.try_encode_row(&row64, &mut count64));
            assert_eq!(packed64.len() - 5, count64.payload_len());
            let mut decoded64 = vec![0u8; len];
            decode_radix64_scalar(&packed64[5..], len, &a64, &mut decoded64);
            assert_eq!(decoded64, row64);

            for bad_pos in 0..len {
                let mut bad16 = row16.clone();
                bad16[bad_pos] = b'!';
                let prev_len16 = packed16.len();
                assert!(!a16.try_encode_row(&bad16, &mut packed16));
                assert_eq!(
                    packed16.len(),
                    prev_len16,
                    "nibble16 rollback len={len} pos={bad_pos}"
                );
                assert!(!a16.try_encode_row(&bad16, &mut count16));

                let mut bad64 = row64.clone();
                bad64[bad_pos] = b'!';
                let prev_len64 = packed64.len();
                assert!(!a64.try_encode_row(&bad64, &mut packed64));
                assert_eq!(
                    packed64.len(),
                    prev_len64,
                    "radix64 rollback len={len} pos={bad_pos}"
                );
                assert!(!a64.try_encode_row(&bad64, &mut count64));
            }
        }
    }
}
