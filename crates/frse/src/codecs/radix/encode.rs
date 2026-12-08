//! Radix sample telemetry, alphabet/skeleton discovery, bit-packing encoders, and shared PFOR
//! sparse exception collection.

use super::{Alphabet, Alphabet16, Alphabet64, NO_DIGIT, RadixExceptions, SkeletonTemplate};
use crate::config::RESIDUAL_PADDING_BYTES;
use crate::util::bytes::{coprime_stride, mask_popcount};
use crate::util::input::RowSource;
use crate::util::shrink_if_oversized;
use crate::util::{narrow, u64_to_usize};

// Discovery thresholds. Percentages compare `count * 100` against `total * PERCENT`.

/// Shortest row length `SkeletonNibble16` is tried for: shorter rows have too few positions to
/// split into at least [`SKELETON_CONSTANTS_MIN`] delimiters and [`SKELETON_VARIABLES_MIN`]
/// packed positions.
const SKELETON_LEN_MIN: usize = 12;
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
const RADIX64_DISTINCT_BYTES_MAX: u32 = 96;
/// [`ExceptionBudget::VALID_ROWS_DIVISOR`] for `usize` row counts: discovery allows at most
/// `valid_count / PFOR_ROWS_DIVISOR` outliers, the same row budget `encode_with_pfor_exceptions`
/// enforces, so PFOR alphabets need at least this many valid rows to admit one exception.
const PFOR_ROWS_DIVISOR: usize = 16;
const _: () = assert!(PFOR_ROWS_DIVISOR as u64 == ExceptionBudget::VALID_ROWS_DIVISOR);
/// Share of sampled rows a top-K alphabet (or a skeleton with one) must cover when the sample
/// does not fit the alphabet exactly. The rest become PFOR exceptions, which may take at most
/// 1/16 (6.25%) of valid rows, so 95% leaves a margin for sampling error.
const PFOR_COVERAGE_PERCENT_MIN: usize = 95;

// Bigram-entropy test that marks a `Radix64` candidate high-entropy (random-looking tokens such
// as Base64, Base62, and ULIDs, which `Symbol` cannot beat), letting it skip `Symbol` training.

/// Fewest alphabet bytes for the test: smaller alphabets have too few possible bigrams for the
/// distinct-bigram share to separate random tokens from text.
const HIGH_ENTROPY_ALPHABET_MIN: u32 = 24;
/// Fewest sampled bigrams for the test to say anything.
const HIGH_ENTROPY_BIGRAMS_MIN: usize = 256;
/// Bigram count the distinct share is measured against at most. The 4096-bit filter saturates as
/// the sample grows, so without a cap a large random sample could not reach the share.
const HIGH_ENTROPY_BIGRAMS_CAP: usize = 3000;
/// Share of the (capped) bigram count that must be distinct: random tokens over a wide alphabet
/// rarely repeat a bigram, while text repeats its common ones.
const HIGH_ENTROPY_DISTINCT_PERCENT_MIN: usize = 55;
/// Odd multiplier that spreads a bigram's first byte across the filter's 12-bit index before the
/// second byte is XORed in.
const BIGRAM_HASH_MULTIPLIER: usize = 131;
/// Bits in the hashed bigram filter (64 `u64` words).
const BIGRAM_FILTER_BITS: usize = 4096;

impl<const N: usize> Alphabet<N> {
    /// Digit of `byte`; the write-side pair of the reader's canonical-digit check.
    #[inline(always)]
    fn digit(&self, byte: u8) -> u8 {
        let digit = self.inverse[usize::from(byte)];
        assert_ne!(
            digit, 255,
            "radix encoders only see rows that were admitted to the alphabet"
        );
        digit
    }
}

/// Zero-cost sink for [`encode_pfor_with_sink`], shared between full payload encoding
/// ([`AllocatingPforSink`]) and zero-payload-allocation wire sizing ([`CountingPforSink`]).
pub(crate) trait PforSink {
    /// Current packed payload byte length.
    fn payload_len(&self) -> usize;

    /// Append one packed payload byte.
    fn push_payload_byte(&mut self, byte: u8);

    /// Roll back the payload to `len` when a row turns out to be a PFOR exception.
    fn truncate_payload(&mut self, len: usize);

    /// Record the current payload offset at the start of a row (no-op when counting).
    fn push_row_offset(&mut self);

    /// Append raw bytes of an exception row.
    fn push_exception_bytes(&mut self, row: &[u8]);

    /// Total raw exception bytes accumulated so far.
    fn exception_data_bytes(&self) -> usize;
}

/// [`PforSink`] that materializes packed payloads, row offsets, and raw exception bytes.
pub(crate) struct AllocatingPforSink {
    byte_offsets: Vec<u32>,
    payload: Vec<u8>,
    exception_data: Vec<u8>,
}

impl PforSink for AllocatingPforSink {
    #[inline(always)]
    fn payload_len(&self) -> usize {
        self.payload.len()
    }

    #[inline(always)]
    fn push_payload_byte(&mut self, byte: u8) {
        self.payload.push(byte);
    }

    #[inline(always)]
    fn truncate_payload(&mut self, len: usize) {
        self.payload.truncate(len);
    }

    #[inline(always)]
    fn push_row_offset(&mut self) {
        self.byte_offsets.push(narrow(self.payload.len()));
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

impl PforSink for CountingPforSink {
    #[inline(always)]
    fn payload_len(&self) -> usize {
        u64_to_usize(self.payload_bytes)
    }

    #[inline(always)]
    fn push_payload_byte(&mut self, _byte: u8) {
        self.payload_bytes += 1;
    }

    #[inline(always)]
    fn truncate_payload(&mut self, len: usize) {
        self.payload_bytes = narrow(len);
    }

    #[inline(always)]
    fn push_row_offset(&mut self) {}

    #[inline(always)]
    fn push_exception_bytes(&mut self, row: &[u8]) {
        self.exception_data_bytes += narrow::<u64, _>(row.len());
    }

    #[inline(always)]
    fn exception_data_bytes(&self) -> usize {
        u64_to_usize(self.exception_data_bytes)
    }
}

impl Alphabet16 {
    /// Pack bytes into 4-bit nibbles (2 chars -> 1 byte, 2.0x compression).
    #[inline]
    pub(crate) fn encode(&self, source: &[u8], out: &mut Vec<u8>) {
        let mut byte_index = 0usize;
        while byte_index + 1 < source.len() {
            let low_nibble = self.digit(source[byte_index]);
            let high_nibble = self.digit(source[byte_index + 1]);
            out.push(low_nibble | (high_nibble << 4));
            byte_index += 2;
        }
        if byte_index < source.len() {
            out.push(self.digit(source[byte_index]));
        }
    }

    /// Fused alphabet-check and 4-bit nibble pack into `sink`, looking up `inverse` once per byte
    /// and rolling back `sink` only if a byte falls outside the alphabet.
    #[inline]
    pub(crate) fn try_encode_row(&self, source: &[u8], sink: &mut impl PforSink) -> bool {
        let start_len = sink.payload_len();
        let mut byte_index = 0usize;
        while byte_index + 1 < source.len() {
            let low_nibble = self.inverse[usize::from(source[byte_index])];
            let high_nibble = self.inverse[usize::from(source[byte_index + 1])];
            // Valid 4-bit digits are in `0..16`, so `low | high == NO_DIGIT` iff either is absent.
            if (low_nibble | high_nibble) == NO_DIGIT {
                sink.truncate_payload(start_len);
                return false;
            }
            sink.push_payload_byte(low_nibble | (high_nibble << 4));
            byte_index += 2;
        }
        if byte_index < source.len() {
            let nibble = self.inverse[usize::from(source[byte_index])];
            if nibble == NO_DIGIT {
                sink.truncate_payload(start_len);
                return false;
            }
            sink.push_payload_byte(nibble);
        }
        true
    }
}

impl Alphabet64 {
    /// Pack bytes into 6-bit triples (4 chars -> 3 bytes, 1.333x compression).
    #[inline]
    pub(crate) fn encode(&self, source: &[u8], out: &mut Vec<u8>) {
        let (chunks, remainder) = source.as_chunks::<4>();
        for chunk in chunks {
            let packed = u32::from(self.digit(chunk[0]))
                | (u32::from(self.digit(chunk[1])) << 6)
                | (u32::from(self.digit(chunk[2])) << 12)
                | (u32::from(self.digit(chunk[3])) << 18);
            out.push((packed & 0xFF) as u8);
            out.push(((packed >> 8) & 0xFF) as u8);
            out.push(((packed >> 16) & 0xFF) as u8);
        }
        if !remainder.is_empty() {
            let mut bit_buffer = 0u32;
            let mut bits = 0u32;
            for &byte in remainder {
                bit_buffer |= u32::from(self.digit(byte)) << bits;
                bits += 6;
                while bits >= 8 {
                    out.push((bit_buffer & 0xFF) as u8);
                    bit_buffer >>= 8;
                    bits -= 8;
                }
            }
            if bits > 0 {
                out.push((bit_buffer & 0xFF) as u8);
            }
        }
    }

    /// Fused alphabet-check and 6-bit triple pack into `sink`, looking up `inverse` once per byte
    /// and rolling back `sink` only if a byte falls outside the alphabet.
    #[inline]
    pub(crate) fn try_encode_row(&self, source: &[u8], sink: &mut impl PforSink) -> bool {
        let start_len = sink.payload_len();
        let (chunks, remainder) = source.as_chunks::<4>();
        for chunk in chunks {
            let d0 = self.inverse[usize::from(chunk[0])];
            let d1 = self.inverse[usize::from(chunk[1])];
            let d2 = self.inverse[usize::from(chunk[2])];
            let d3 = self.inverse[usize::from(chunk[3])];
            // Valid 6-bit digits are in `0..64`, so their OR equals `NO_DIGIT` iff any is absent.
            if (d0 | d1 | d2 | d3) == NO_DIGIT {
                sink.truncate_payload(start_len);
                return false;
            }
            let packed = u32::from(d0)
                | (u32::from(d1) << 6)
                | (u32::from(d2) << 12)
                | (u32::from(d3) << 18);
            sink.push_payload_byte((packed & 0xFF) as u8);
            sink.push_payload_byte(((packed >> 8) & 0xFF) as u8);
            sink.push_payload_byte(((packed >> 16) & 0xFF) as u8);
        }
        if !remainder.is_empty() {
            let mut bit_buffer = 0u32;
            let mut bits = 0u32;
            for &byte in remainder {
                let digit = self.inverse[usize::from(byte)];
                if digit == NO_DIGIT {
                    sink.truncate_payload(start_len);
                    return false;
                }
                bit_buffer |= u32::from(digit) << bits;
                bits += 6;
                while bits >= 8 {
                    sink.push_payload_byte((bit_buffer & 0xFF) as u8);
                    bit_buffer >>= 8;
                    bits -= 8;
                }
            }
            if bits > 0 {
                sink.push_payload_byte((bit_buffer & 0xFF) as u8);
            }
        }
        true
    }
}

impl SkeletonTemplate {
    /// Pack variable bytes of `row` into 4-bit nibbles.
    #[inline]
    pub(crate) fn encode(&self, row: &[u8], alphabet: &Alphabet16, out: &mut Vec<u8>) {
        let variable_len = usize::from(self.variable_len);
        let mut variable_index = 0usize;
        while variable_index + 1 < variable_len {
            let low_nibble =
                alphabet.digit(row[usize::from(self.variable_positions[variable_index])]);
            let high_nibble =
                alphabet.digit(row[usize::from(self.variable_positions[variable_index + 1])]);
            out.push(low_nibble | (high_nibble << 4));
            variable_index += 2;
        }
        if variable_index < variable_len {
            out.push(alphabet.digit(row[usize::from(self.variable_positions[variable_index])]));
        }
    }

    /// Fused skeleton-check (length, constant delimiters, variable alphabet) and 4-bit nibble pack
    /// into `sink`, looking up each byte once and rolling back `sink` only if a variable byte falls
    /// outside `alphabet`.
    #[inline]
    pub(crate) fn try_encode_row(
        &self,
        row: &[u8],
        alphabet: &Alphabet16,
        sink: &mut impl PforSink,
    ) -> bool {
        if row.len() != usize::from(self.total_len) {
            return false;
        }
        if !matches_constant_mask(row, &self.template_bytes, self.constant_mask) {
            return false;
        }
        let start_len = sink.payload_len();
        let variable_len = usize::from(self.variable_len);
        let inverse = alphabet.inverse();
        let mut variable_index = 0usize;
        while variable_index + 1 < variable_len {
            let low_nibble =
                inverse[usize::from(row[usize::from(self.variable_positions[variable_index])])];
            let high_nibble =
                inverse[usize::from(row[usize::from(self.variable_positions[variable_index + 1])])];
            if (low_nibble | high_nibble) == NO_DIGIT {
                sink.truncate_payload(start_len);
                return false;
            }
            sink.push_payload_byte(low_nibble | (high_nibble << 4));
            variable_index += 2;
        }
        if variable_index < variable_len {
            let nibble =
                inverse[usize::from(row[usize::from(self.variable_positions[variable_index])])];
            if nibble == NO_DIGIT {
                sink.truncate_payload(start_len);
                return false;
            }
            sink.push_payload_byte(nibble);
        }
        true
    }
}

/// Encoded radix row payload (`+32B` padded) plus optional PFOR sparse exception table.
pub(crate) struct RadixEncoded {
    pub(crate) byte_offsets: Vec<u32>,
    pub(crate) payload: Vec<u8>,
    pub(crate) exceptions: Option<Box<RadixExceptions>>,
}

/// Byte sizes that bound one [`encode_with_pfor_exceptions`] call.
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

    fn new<'a, R: RowSource<'a>>(rows: &R, total_raw_bytes: u64) -> Self {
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
/// Both [`encode_with_pfor_exceptions`] and [`count_with_pfor_exceptions`] run this exact row
/// loop, `ExceptionBudget`, exception id/offset accumulation, monotonic early-exit ceiling check,
/// and `RadixExceptions::wire_len_of` calculation so sizing can never drift from encoding.
fn encode_pfor_with_sink<'a, R: RowSource<'a>, S: PforSink>(
    rows: &R,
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

    for row_index in 0..rows.len() {
        sink.push_row_offset();
        let Some(row) = rows.row_opt(row_index) else {
            continue;
        };
        if !try_encode_row(row, &mut sink) {
            if !budget.admits(exception_ids.len(), sink.exception_data_bytes(), row.len()) {
                return None;
            }
            if exception_offsets.is_empty() {
                exception_offsets.push(0u32);
            }
            exception_ids.push(narrow(row_index));
            sink.push_exception_bytes(row);
            exception_offsets.push(narrow(sink.exception_data_bytes()));
        }
        // `payload_len` and `exception_data_bytes` are monotonic and `RadixExceptions::wire_len_of`
        // is always `>= exception_data_bytes`, so reaching `body_ceiling` rules out beating the
        // ceiling.
        if sink.payload_len() + sink.exception_data_bytes() >= body_ceiling {
            return None;
        }
    }
    sink.push_row_offset();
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
/// Returns `Some` iff [`encode_with_pfor_exceptions`] with the same `rows`, `sizes`, and
/// `try_encode_row` returns `Some`.
pub(crate) fn count_with_pfor_exceptions<'a, R: RowSource<'a>>(
    rows: &R,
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

/// Exact wire-byte check determining whether `Radix64` with `alphabet` fits within the PFOR
/// exception budget and strictly beats `sizes.ceiling_bytes`, without allocating the payload.
///
/// Returns `true` iff [`encode_with_pfor_exceptions`] with the same `rows` and `sizes`
/// (`payload_estimate` only presizes, so it is ignored here) returns `Some`.
pub(crate) fn radix64_beats_ceiling<'a, R: RowSource<'a>>(
    rows: &R,
    sizes: &PforSizes,
    alphabet: &Alphabet64,
) -> bool {
    count_with_pfor_exceptions(rows, sizes, |row, sink| alphabet.try_encode_row(row, sink))
        .is_some()
}

/// Encode `rows` into a uniform radix payload with optional PFOR sparse exceptions.
///
/// `NULL` rows emit 0 payload bytes, are never placed in `RadixExceptions`, and never consume
/// the 6.25% PFOR exception budget (`exception_rows_max = valid_count / 16`).
///
/// Returns `None` if exceptions exceed budget (`<= 6.25%` valid rows and `<= 10%` raw bytes) or if
/// total wire bytes (`payload + meta_bytes + exceptions`) fail to strictly beat `ceiling_bytes`.
pub(crate) fn encode_with_pfor_exceptions<'a, R: RowSource<'a>>(
    rows: &R,
    sizes: &PforSizes,
    try_encode_row: impl FnMut(&[u8], &mut AllocatingPforSink) -> bool,
) -> Option<RadixEncoded> {
    let sink = AllocatingPforSink {
        byte_offsets: Vec::with_capacity(rows.len() + 1),
        payload: Vec::with_capacity(u64_to_usize(sizes.payload_estimate) + RESIDUAL_PADDING_BYTES),
        exception_data: Vec::new(),
    };
    let PforSinkResult {
        sink:
            AllocatingPforSink {
                byte_offsets,
                mut payload,
                mut exception_data,
            },
        mut exception_ids,
        mut exception_offsets,
        ..
    } = encode_pfor_with_sink(rows, sizes, sink, try_encode_row)?;
    assert_eq!(
        byte_offsets.len(),
        rows.len() + 1,
        "one payload offset per row plus the end"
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
    payload.resize(payload.len() + RESIDUAL_PADDING_BYTES, 0);
    shrink_if_oversized(&mut payload);
    Some(RadixEncoded {
        byte_offsets,
        payload,
        exceptions,
    })
}

/// Add `row` to a [`RadixSample`] under construction: keep it, count its length (rows over 64
/// bytes have no histogram bucket), and mark its bytes in the 256-bit presence mask.
#[inline]
fn push_sample<'a>(
    row: &'a [u8],
    sample_rows: &mut Vec<&'a [u8]>,
    length_histogram: &mut [u16; 65],
    byte_mask: &mut [u64; 4],
) {
    sample_rows.push(row);
    if row.len() <= 64 {
        length_histogram[row.len()] += 1;
    }
    for &byte in row {
        byte_mask[usize::from(byte >> 6)] |= 1u64 << (byte & 63);
    }
}

/// Fused sample telemetry reused across anchor selection and radix discovery (zero redundant
/// sampling passes). Samples exclusively non-null rows so high-NULL columns still discover
/// algebraic radix formats cleanly.
pub(crate) struct RadixSample<'a> {
    pub(crate) rows: Vec<&'a [u8]>,
    pub(crate) byte_mask: [u64; 4],
    pub(crate) distinct_bytes: u32,
    pub(crate) length_histogram: [u16; 65],
}

impl<'a> RadixSample<'a> {
    /// Collect a coprime-strided sample of up to 512 valid rows with byte-presence and length
    /// telemetry.
    #[must_use]
    pub(crate) fn from_source<R: RowSource<'a>>(rows: &R) -> Self {
        let valid_count = rows.len() - rows.null_count();
        if valid_count == 0 {
            return Self {
                rows: Vec::new(),
                byte_mask: [0u64; 4],
                distinct_bytes: 0,
                length_histogram: [0u16; 65],
            };
        }
        let sample_target = valid_count.min(512);
        // `rows.len() >= valid_count >= sample_target >= 1`, so the quotient is at least 1.
        let step = coprime_stride(rows.len() / sample_target);
        let mut sample_rows = Vec::with_capacity(sample_target + 1);
        let mut byte_mask = [0u64; 4];
        let mut length_histogram = [0u16; 65];
        for row_index in (0..rows.len()).step_by(step) {
            if let Some(row) = rows.row_opt(row_index) {
                push_sample(row, &mut sample_rows, &mut length_histogram, &mut byte_mask);
            }
        }
        // On very sparse-valid blocks (>90% NULLs), the strided pass may hit mostly NULLs; fall
        // back to scanning linearly for up to `sample_target` valid rows so discovery stays
        // accurate.
        let sample_short_of_valid_rows =
            rows.has_nulls() && sample_rows.len() < sample_target.min(64);
        if sample_rows.is_empty() || sample_short_of_valid_rows {
            sample_rows.clear();
            byte_mask = [0u64; 4];
            length_histogram = [0u16; 65];
            let valid_step = coprime_stride(valid_count / sample_target);
            let mut seen_valid = 0usize;
            for row_index in 0..rows.len() {
                let Some(row) = rows.row_opt(row_index) else {
                    continue;
                };
                if seen_valid.is_multiple_of(valid_step) {
                    push_sample(row, &mut sample_rows, &mut length_histogram, &mut byte_mask);
                    if sample_rows.len() >= sample_target {
                        break;
                    }
                }
                seen_valid += 1;
            }
        }
        assert!(
            !sample_rows.is_empty(),
            "the linear fallback samples the first valid row, and valid_count > 0"
        );
        let distinct_bytes = mask_popcount(byte_mask);
        let histogram_rows: usize = length_histogram
            .iter()
            .map(|&count| usize::from(count))
            .sum();
        assert!(
            histogram_rows <= sample_rows.len(),
            "each sampled row is counted in at most one length bucket"
        );
        Self {
            rows: sample_rows,
            byte_mask,
            distinct_bytes,
            length_histogram,
        }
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
        /// Exact count of valid non-empty rows collected during the exact full-block scan,
        /// avoiding a second scan in `try_encode_radix4`.
        nonempty_count: Option<u32>,
    },
}

/// Sample-discovered 6-bit (`Radix64`) candidate (zero full-block scan until committed).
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
    pub(crate) fn discover<'a, R: RowSource<'a>>(
        sample: &RadixSample<'_>,
        rows: &R,
    ) -> Option<Self> {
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
        let skeleton_viable = best_count * 100 >= sample_count * SKELETON_ROWS_PERCENT_MIN;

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
            // new byte; let `encode_with_pfor_exceptions` handle clean and PFOR-dirty rows in one
            // pass.
            return Some(Self::Nibble16 {
                alphabet: Box::new(Alphabet16::from_mask(sample.byte_mask)),
                all_fit: false,
                nonempty_count: None,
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

/// Exact full-block 4-bit alphabet scan: covers 100% of valid rows within `<= 16` distinct bytes
/// while counting valid non-empty rows in the same pass, stopping early once all 16 slots fill.
fn discover_nibble16_exact<'a, R: RowSource<'a>>(
    sample_mask: [u64; 4],
    rows: &R,
) -> Option<Radix4Candidate> {
    let mut full_mask = sample_mask;
    let mut nonempty_count = 0u32;
    for row_index in 0..rows.len() {
        let Some(row) = rows.row_opt(row_index) else {
            continue;
        };
        if !row.is_empty() {
            nonempty_count += 1;
        }
        for &byte in row {
            full_mask[usize::from(byte >> 6)] |= 1u64 << (byte & 63);
        }
        let pop = mask_popcount(full_mask);
        if pop > 16 {
            return None;
        }
        if pop == 16 {
            // All 16 nibble slots are full; let `encode_with_pfor_exceptions` verify remaining
            // rows in one pass.
            return Some(Radix4Candidate::Nibble16 {
                alphabet: Box::new(Alphabet16::from_mask(full_mask)),
                all_fit: false,
                nonempty_count: None,
            });
        }
    }
    Some(Radix4Candidate::Nibble16 {
        alphabet: Box::new(Alphabet16::from_mask(full_mask)),
        all_fit: true,
        nonempty_count: Some(nonempty_count),
    })
}

/// Top-16 PFOR fallback candidate on a sample with `<= RADIX4_DISTINCT_BYTES_MAX` distinct bytes.
fn discover_nibble16_pfor(sample_rows: &[&[u8]]) -> Option<Radix4Candidate> {
    let mut counts = [0u32; 256];
    for &row in sample_rows {
        for &byte in row {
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
            nonempty_count: None,
        }
    })
}

/// Sample-only `Radix64` discovery (zero full-block byte scan).
///
/// Fast-rejects in `O(1)` when `sample.distinct_bytes > RADIX64_DISTINCT_BYTES_MAX`, estimates
/// bigram entropy on the already-collected sample rows, and builds either an exact `<= 64`-byte
/// alphabet or a PFOR top-64 alphabet covering `>= PFOR_COVERAGE_PERCENT_MIN` of sampled rows.
#[must_use]
pub(crate) fn discover_radix64_sample(sample: &RadixSample<'_>) -> Option<Radix64Candidate> {
    if sample.rows.is_empty() || sample.distinct_bytes > RADIX64_DISTINCT_BYTES_MAX {
        return None;
    }

    let (alphabet, sample_exact, alphabet_size) = if sample.distinct_bytes <= 64 {
        (
            Alphabet64::from_mask(sample.byte_mask),
            true,
            sample.distinct_bytes,
        )
    } else {
        let mut counts = [0u32; 256];
        for &row in &sample.rows {
            for &byte in row {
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
        (alphabet, false, 64)
    };
    assert!(
        alphabet_size <= 64,
        "a Radix64 alphabet holds at most 64 digit bytes"
    );

    // 4096-bit hashed bigram bloom filter for entropy check (Base64/Base62/ULID vs ASCII prose).
    let mut seen_bigrams = [0u64; BIGRAM_FILTER_BITS / 64];
    let mut bigram_total = 0usize;
    let mut bigram_distinct = 0usize;
    for &row in &sample.rows {
        for pair in row.windows(2) {
            let hash = ((usize::from(pair[0]) * BIGRAM_HASH_MULTIPLIER) ^ usize::from(pair[1]))
                & (BIGRAM_FILTER_BITS - 1);
            let bit = 1u64 << (hash & 63);
            if (seen_bigrams[hash >> 6] & bit) == 0 {
                seen_bigrams[hash >> 6] |= bit;
                bigram_distinct += 1;
            }
            bigram_total += 1;
        }
    }
    if bigram_total == 0 {
        return None;
    }
    let high_entropy = alphabet_size >= HIGH_ENTROPY_ALPHABET_MIN
        && bigram_total >= HIGH_ENTROPY_BIGRAMS_MIN
        && bigram_distinct * 100
            >= bigram_total.min(HIGH_ENTROPY_BIGRAMS_CAP) * HIGH_ENTROPY_DISTINCT_PERCENT_MIN;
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
pub(crate) fn refine_radix64_alphabet<'a, R: RowSource<'a>>(
    candidate: Radix64Candidate,
    rows: &R,
) -> Box<Alphabet64> {
    if !candidate.sample_exact || mask_popcount(candidate.sample_mask) >= 64 {
        return candidate.alphabet;
    }
    let mut full_mask = candidate.sample_mask;
    for row_index in 0..rows.len() {
        let Some(row) = rows.row_opt(row_index) else {
            continue;
        };
        let mut next_mask = full_mask;
        for &byte in row {
            next_mask[usize::from(byte >> 6)] |= 1u64 << (byte & 63);
        }
        if mask_popcount(next_mask) <= 64 {
            full_mask = next_mask;
            if mask_popcount(full_mask) == 64 {
                break;
            }
        }
    }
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
fn absorb_skeleton_variable_bytes<'a, R: RowSource<'a>>(
    rows: &R,
    skeleton: &SkeletonTemplate,
    len: usize,
    valid_count: usize,
    variable_mask: &mut [u64; 4],
) -> bool {
    let scan_outliers_max = valid_count / PFOR_ROWS_DIVISOR;
    let mut outliers = 0usize;
    let variable_positions = &skeleton.variable_positions[..usize::from(skeleton.variable_len)];
    for row_index in 0..rows.len() {
        let Some(row) = rows.row_opt(row_index) else {
            continue;
        };
        if row.len() != len
            || !matches_constant_mask(row, &skeleton.template_bytes, skeleton.constant_mask)
        {
            outliers += 1;
            if outliers > scan_outliers_max {
                return false;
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
                break;
            }
        } else {
            outliers += 1;
            if outliers > scan_outliers_max {
                return false;
            }
        }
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
    let mut constant_mask = 0u64;
    let mut template_bytes = [0u8; 64];
    let mut constant_count = 0usize;
    for position in 0..len {
        // Test candidate constant bytes from up to the first 3 length-matching rows so a dirty
        // row 0 never breaks delimiter detection.
        let found = matching_len.iter().take(3).find_map(|probe_row| {
            let candidate = probe_row[position];
            (matching_len
                .iter()
                .filter(|row| row[position] == candidate)
                .count()
                >= constant_match_min)
                .then_some(candidate)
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

fn discover_skeleton<'a, R: RowSource<'a>>(
    sample: &[&[u8]],
    rows: &R,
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
    if delimiter_matches * 100 < sample.len() * SKELETON_ROWS_PERCENT_MIN {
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
            .filter(|&&row| skeleton.matches_row(row, &alphabet))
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
