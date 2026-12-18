//! Zero-escape dual-width phrase symbol engine (`U8` 1B/code and `U12` 1.5B/code, 16-byte SIMD
//! phrases).
//!
//! Submodules:
//! - [`index`]: Shared lossless 4-way cache-line `PhraseIndex` (+ overflow) and 2-byte LUT phrase
//!   matcher.
//! - [`train`]: Multi-round conflict-aware pair-merge dictionary trainer and unified scratch.
//! - [`encode`]: Greedy zero-escape `U8` / `U12` single-slice and uniform batch encoders.
//! - [`decode`]: Fixed-size 16B-stride `fearless_simd` and `O(1)` random-access decoders.
//! - [`wire`]: `SymbolTable` serialization, deserialization, and stream validation.
//! - [`query`]: First-token verdicts, early-exit token predicates, and Shift-And NFA `CONTAINS`.

/// Run `$call` with the const `$tier` bound to the `U12` power-of-two table tier equal to
/// `$capacity` (`{16, 64, 256, 512, 1024, 2048, 4096}`), so each tier gets its own monomorphized
/// copy with constant masks and table lengths.
macro_rules! dispatch_u12_tier {
    ($capacity:expr, $tier:ident => $call:expr) => {
        match $capacity {
            16 => {
                const $tier: usize = 16;
                $call
            }
            64 => {
                const $tier: usize = 64;
                $call
            }
            256 => {
                const $tier: usize = 256;
                $call
            }
            512 => {
                const $tier: usize = 512;
                $call
            }
            1024 => {
                const $tier: usize = 1024;
                $call
            }
            2048 => {
                const $tier: usize = 2048;
                $call
            }
            $crate::codecs::symbol::SYMBOLS_MAX => {
                const $tier: usize = $crate::codecs::symbol::SYMBOLS_MAX;
                $call
            }
            other => unreachable!("U12 table capacity {other} is not a power-of-two tier"),
        }
    };
}

mod decode;
mod encode;
mod index;
mod query;
mod train;
mod wire;

use std::sync::OnceLock;

pub(crate) use decode::read_u12_token;
pub(crate) use dispatch_u12_tier;
pub(crate) use encode::{PreparedSymbolEncoder, SymbolEncoder};
pub(crate) use query::{
    NFA_PATTERN_LEN_MAX, NeedleHeads, NeedleTails, NfaFilter, SuffixMatch, TOK0_LCP_MATCHED,
    TOK0_LCP_UNDECIDED, TOK0_ORD_GT_BASE, TOK0_ORD_UNDECIDED, cmp_bytes_case, max_lcp_in_sorted,
};
pub(crate) use train::{
    EncodeScratch, LONG_PREFIX_CAP_U8, LONG_PREFIX_CAP_U12, LongPrefixSavingsEstimate,
    SymbolProbeOptions, SymbolProbeResult, estimate_sample_savings,
};

use crate::config::{CodecConfig, DECODE_BUFFER_PADDING};
use crate::util::bytes::ByteMask;
use crate::util::narrow;
use crate::util::u64_to_usize;

/// Masks for matching `0..=8` leading bytes of a little-endian `u64` in 1 cycle.
pub(super) const LEN_MASK: [u64; 9] = [
    0x0000_0000_0000_0000,
    0x0000_0000_0000_00FF,
    0x0000_0000_0000_FFFF,
    0x0000_0000_00FF_FFFF,
    0x0000_0000_FFFF_FFFF,
    0x0000_00FF_FFFF_FFFF,
    0x0000_FFFF_FFFF_FFFF,
    0x00FF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_FFFF_FFFF,
];

/// Maximum number of symbols supported in a single dictionary (`2^12`): the end of
/// [`CodecConfig::SYMBOLS_MAX_RANGE`], so the largest `symbols_max` the config accepts always
/// fits the trainer's fixed-size tables.
pub(crate) const SYMBOLS_MAX: usize = *CodecConfig::SYMBOLS_MAX_RANGE.end() as usize;

/// Maximum byte length of a single body phrase (`16` bytes -> single 128-bit `u8x16` load/store).
pub(crate) const PHRASE_LEN_MAX: u8 = 16;

/// Minimum byte length of a token-0 `LongPrefix` phrase (`17` bytes, strictly longer than body
/// `table16` phrases).
pub(super) const LONG_PREFIX_LEN_MIN: usize = 17;

/// Maximum byte length of a token-0 `LongPrefix` phrase (`17 + 255 = 272` bytes, encoded as a
/// single `u8` `len - 17` on the wire).
pub(super) const LONG_PREFIX_LEN_MAX: usize = LONG_PREFIX_LEN_MIN + (u8::MAX as usize);

const _: () = assert!(SYMBOLS_MAX == (1usize << 12));
const _: () = assert!(SYMBOLS_MAX.is_power_of_two());
const _: () = assert!(PHRASE_LEN_MAX as usize == 16);
const _: () = assert!(LONG_PREFIX_LEN_MIN == (PHRASE_LEN_MAX as usize) + 1);
const _: () = assert!(LONG_PREFIX_LEN_MAX == 272);
// 4-phrase unrolled SIMD decode writes up to `4 * PHRASE_LEN_MAX` bytes within output tail padding.
const _: () = assert!(DECODE_BUFFER_PADDING as usize >= 4 * (PHRASE_LEN_MAX as usize));

/// Code width of the zero-escape symbol dictionary (diagnostic/observability tag).
///
/// New variants may be added in minor releases, so a `match` on this type needs a wildcard arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SymbolWidth {
    /// 1-byte codes (`0..=255`), zero escapes.
    U8,
    /// Packed 12-bit codes (`0..4096`, 3 bytes per 2 codes), zero escapes.
    U12,
}

impl SymbolWidth {
    /// Wire byte cost per emitted symbol code (`1.0` for `U8`, `1.5` for `U12`).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn code_bytes(self) -> f64 {
        match self {
            Self::U8 => 1.0,
            Self::U12 => 1.5,
        }
    }

    /// Packed payload byte length for `total_tokens` continuous symbols (`1 B/token` for `U8`,
    /// `ceil(1.5 * total_tokens)` for `U12`, written without intermediate multiplication overflow).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn payload_byte_len(self, total_tokens: u64) -> u64 {
        match self {
            Self::U8 => total_tokens,
            Self::U12 => total_tokens + total_tokens.div_ceil(2),
        }
    }
}

/// Minimum power-of-two table capacity covering `symbol_count` symbols for zero-bounds-check
/// indexing.
///
/// - `symbol_count == 0`: `0` (zero heap allocation for empty dictionaries).
/// - `SymbolWidth::U8`: `256` (fixed 4.25 KiB L1d table).
/// - `SymbolWidth::U12`: smallest tier in `{16, 64, 256, 512, 1024, 2048, 4096}` covering
///   `symbol_count`.
#[inline]
#[must_use]
pub(crate) const fn symbol_table_capacity(width: SymbolWidth, symbol_count: usize) -> usize {
    assert!(
        symbol_count <= SYMBOLS_MAX,
        "the wire reader rejects and the trainer evicts larger dictionaries before sizing"
    );
    if symbol_count == 0 {
        return 0;
    }
    let capacity = match width {
        SymbolWidth::U8 => 256,
        SymbolWidth::U12 => {
            if symbol_count <= 16 {
                16
            } else if symbol_count <= 64 {
                64
            } else if symbol_count <= 256 {
                256
            } else if symbol_count <= 512 {
                512
            } else if symbol_count <= 1024 {
                1024
            } else if symbol_count <= 2048 {
                2048
            } else {
                SYMBOLS_MAX
            }
        }
    };
    assert!(
        capacity >= symbol_count,
        "the tier covers every symbol code (U8 tables hold at most 256)"
    );
    capacity
}

/// Zero-escape phrase dictionary with power-of-two padded 16B-stride L1d decode tables (`256` for
/// `U8`, `{16, 64, 256, 512, 1024, 2048, 4096}` for `U12`) enabling zero-bounds-check safe-Rust
/// indexing, plus an optional token-0 `LongPrefix` tier (`17..=272 B` phrases at codes
/// `body_count..(body_count + prefix_count)`).
///
/// Fields are private: every table is built by [`SymbolTable::new`] or
/// [`SymbolTable::new_with_long_prefixes`], which assert the shape invariants the decode tables
/// rely on.
#[derive(Debug)]
pub(crate) struct SymbolTable {
    width: SymbolWidth,
    /// Power-of-two padded body phrase lengths (`0` when empty) for zero-bounds-check lookup.
    /// Sized to `symbol_table_capacity(width, body_count + prefix_count)`.
    lens_pad: Vec<u8>,
    /// Power-of-two padded 16B-stride body phrase entries (`0` when empty).
    /// Sized to `symbol_table_capacity(width, body_count + prefix_count)`.
    table16: Vec<[u8; 16]>,
    /// Number of active body phrases in `table16` (`0..body_count`, lengths `1..=16`).
    body_count: u16,
    /// Number of active token-0 `LongPrefix` phrases (`body_count..symbol_count`, lengths
    /// `17..=272`). Always `0` when `body_count == 0`.
    prefix_count: u16,
    /// Monotonic byte offsets (`len == prefix_count + 1` when `prefix_count > 0`, empty when `0`)
    /// indexing `prefix_bytes`.
    prefix_offsets: Vec<u32>,
    /// Contiguous raw bytes of all `LongPrefix` phrases (empty when `prefix_count == 0`).
    prefix_bytes: Vec<u8>,
    /// Maximum body phrase length present in `table16` (`0` if empty, else `1..=16`).
    len_max: u8,
    /// Lazily computed 256-bit presence bitmask of every byte occurring in at least one active
    /// body or `LongPrefix` phrase.
    present_bytes: OnceLock<ByteMask>,
}

impl Clone for SymbolTable {
    fn clone(&self) -> Self {
        let present_bytes = self
            .present_bytes
            .get()
            .copied()
            .map_or_else(OnceLock::new, OnceLock::from);
        Self {
            width: self.width,
            lens_pad: self.lens_pad.clone(),
            table16: self.table16.clone(),
            body_count: self.body_count,
            prefix_count: self.prefix_count,
            prefix_offsets: self.prefix_offsets.clone(),
            prefix_bytes: self.prefix_bytes.clone(),
            len_max: self.len_max,
            present_bytes,
        }
    }
}

impl PartialEq for SymbolTable {
    fn eq(&self, other: &Self) -> bool {
        self.width == other.width
            && self.body_count == other.body_count
            && self.prefix_count == other.prefix_count
            && self.len_max == other.len_max
            && self.lens_pad == other.lens_pad
            && self.table16 == other.table16
            && self.prefix_offsets == other.prefix_offsets
            && self.prefix_bytes == other.prefix_bytes
    }
}

impl Eq for SymbolTable {}

/// Byte offset of `U12` token `token_index` in a packed payload (12 bits per token).
///
/// Floor division on purpose: an odd token starts at the high nibble of the byte this returns.
#[inline(always)]
pub(super) const fn u12_byte_offset(token_index: usize) -> usize {
    token_index * 3 / 2
}

impl SymbolTable {
    /// Construct a body-only `SymbolTable` (no `LongPrefix` tier).
    #[must_use]
    pub(crate) fn new(
        width: SymbolWidth,
        lens_pad: Vec<u8>,
        table16: Vec<[u8; 16]>,
        symbol_count: u16,
        len_max: u8,
    ) -> Self {
        Self::new_with_long_prefixes(
            width,
            lens_pad,
            table16,
            symbol_count,
            len_max,
            (Vec::new(), Vec::new()),
        )
    }

    /// Construct a `SymbolTable` with an optional token-0 `LongPrefix` tier (`17..=272 B`).
    ///
    /// Asserts the O(1) shape invariants: total `body_count + prefix_count <= SYMBOLS_MAX`
    /// (`<= 256` for `U8`), `table16`/`lens_pad` padded to `symbol_table_capacity(width,
    /// body_count + prefix_count)`, `len_max` in `1..=16` iff `body_count > 0`, and
    /// `prefix_count > 0` only when `body_count > 0` with valid monotonic `prefix_offsets`.
    #[must_use]
    pub(crate) fn new_with_long_prefixes(
        width: SymbolWidth,
        lens_pad: Vec<u8>,
        table16: Vec<[u8; 16]>,
        body_count: u16,
        len_max: u8,
        long_prefixes: (Vec<u32>, Vec<u8>),
    ) -> Self {
        let (prefix_offsets, prefix_bytes) = long_prefixes;
        let prefix_count = if prefix_offsets.is_empty() {
            assert!(
                prefix_bytes.is_empty(),
                "prefix_bytes must be empty when prefix_offsets is empty"
            );
            0usize
        } else {
            assert!(
                prefix_offsets.len() >= 2,
                "non-empty prefix_offsets must have at least one prefix"
            );
            assert_eq!(prefix_offsets[0], 0, "prefix_offsets must start at 0");
            assert_eq!(
                *prefix_offsets.last().expect("non-empty prefix_offsets") as usize,
                prefix_bytes.len(),
                "prefix_offsets last entry must match prefix_bytes length"
            );
            prefix_offsets.len() - 1
        };
        let body = usize::from(body_count);
        if prefix_count > 0 {
            assert!(
                body > 0,
                "a SymbolTable with long prefixes must have at least one body symbol"
            );
        }
        let total_count = body + prefix_count;
        assert!(
            total_count <= SYMBOLS_MAX,
            "a symbol table holds at most SYMBOLS_MAX phrases"
        );
        if width == SymbolWidth::U8 {
            assert!(total_count <= 256, "U8 symbol codes are one byte");
        }
        let capacity = symbol_table_capacity(width, total_count);
        assert_eq!(
            lens_pad.len(),
            capacity,
            "lens_pad is padded to the width's capacity tier"
        );
        assert_eq!(
            table16.len(),
            capacity,
            "table16 is padded to the width's capacity tier"
        );
        assert!(
            len_max <= PHRASE_LEN_MAX,
            "a symbol phrase fits one 16-byte table entry"
        );
        assert_eq!(
            body == 0,
            len_max == 0,
            "len_max is 0 exactly when the table is empty"
        );
        Self {
            width,
            lens_pad,
            table16,
            body_count,
            prefix_count: crate::util::narrow(prefix_count),
            prefix_offsets,
            prefix_bytes,
            len_max,
            present_bytes: OnceLock::new(),
        }
    }

    /// Empty stub dictionary (zero heap allocation).
    #[must_use]
    pub(crate) fn empty() -> Self {
        Self::new(SymbolWidth::U8, Vec::new(), Vec::new(), 0, 0)
    }

    /// Symbol code width.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn width(&self) -> SymbolWidth {
        self.width
    }

    /// Number of active `1..=16 B` body phrases (`0..body_count`).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn body_count(&self) -> u16 {
        self.body_count
    }

    /// Number of active `17..=272 B` token-0 `LongPrefix` phrases (`body_count..symbol_count`).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn prefix_count(&self) -> u16 {
        self.prefix_count
    }

    /// True iff this dictionary carries one or more token-0 `LongPrefix` phrases.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn has_long_prefixes(&self) -> bool {
        self.prefix_count > 0
    }

    /// Total number of active symbols (`body_count + prefix_count`).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn symbol_count(&self) -> u16 {
        self.body_count + self.prefix_count
    }

    /// True iff this dictionary contains at least one multi-byte phrase (`len_max > 1` or any
    /// `LongPrefix`).
    ///
    /// An empty (`len_max == 0`) or single-byte-only (`len_max == 1`, `prefix_count == 0`)
    /// dictionary can never shrink raw bytes, so callers can skip symbol encoding immediately.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn has_multi_byte_phrases(&self) -> bool {
        self.len_max > 1 || self.prefix_count > 0
    }

    /// Allocated padded table capacity (`0` if empty, `256` for `U8`, or a power-of-two tier
    /// in `{16, 64, 256, 512, 1024, 2048, 4096}` for `U12`, covering `symbol_count()`).
    #[inline(always)]
    #[must_use]
    pub(crate) fn table_capacity(&self) -> usize {
        self.table16.len()
    }

    /// Packed payload byte length for `total_tokens` continuous symbols.
    #[inline(always)]
    #[must_use]
    pub(crate) fn payload_byte_len(&self, total_tokens: usize) -> usize {
        u64_to_usize(self.width.payload_byte_len(total_tokens as u64))
    }

    /// Fixed 256-entry padded decode tables for zero-bounds-check `U8` lookup (non-empty `U8`
    /// symbol table).
    #[inline(always)]
    #[must_use]
    pub(crate) fn tables_u8(&self) -> (&[[u8; 16]; 256], &[u8; 256]) {
        self.tables_array::<256>()
    }

    /// Fixed `N`-entry padded decode tables for zero-bounds-check lookup
    /// (`N == self.table_capacity()`).
    #[inline(always)]
    #[must_use]
    pub(crate) fn tables_array<const N: usize>(&self) -> (&[[u8; 16]; N], &[u8; N]) {
        let Some(table) = self.table16.first_chunk::<N>() else {
            unreachable!("table16 capacity must match dispatched power-of-two tier");
        };
        let Some(lens) = self.lens_pad.first_chunk::<N>() else {
            unreachable!("lens_pad capacity must match dispatched power-of-two tier");
        };
        (table, lens)
    }

    /// Borrow the exact byte slice for body symbol `symbol_index` (`symbol_index < self.body_count`).
    /// `usize`: a per-value helper whose argument only indexes the decode tables.
    #[inline(always)]
    #[must_use]
    pub(crate) fn phrase(&self, symbol_index: usize) -> &[u8] {
        let len = usize::from(self.lens_pad[symbol_index]);
        &self.table16[symbol_index][..len]
    }

    /// Exact byte length of body symbol `symbol_index` (`symbol_index < self.body_count`) without
    /// slicing into `table16`.
    #[inline(always)]
    #[must_use]
    pub(crate) fn phrase_len(&self, symbol_index: usize) -> usize {
        usize::from(self.lens_pad[symbol_index])
    }

    /// Borrow the exact byte slice for `LongPrefix` `prefix_index` (`0..self.prefix_count`).
    #[inline(always)]
    #[must_use]
    pub(crate) fn long_prefix(&self, prefix_index: usize) -> &[u8] {
        let start = self.prefix_offsets[prefix_index] as usize;
        let end = self.prefix_offsets[prefix_index + 1] as usize;
        &self.prefix_bytes[start..end]
    }

    /// Borrow the exact byte slice for any active symbol `symbol_index` (`0..self.symbol_count()`),
    /// spanning both `table16` body phrases (`0..body_count`) and token-0 `LongPrefix`es
    /// (`body_count..symbol_count`).
    #[inline(always)]
    #[must_use]
    pub(crate) fn any_phrase(&self, symbol_index: usize) -> &[u8] {
        let body = usize::from(self.body_count);
        if symbol_index < body {
            self.phrase(symbol_index)
        } else {
            self.long_prefix(symbol_index - body)
        }
    }

    /// Exact byte length of any active symbol `symbol_index` (`0..self.symbol_count()`).
    #[inline(always)]
    #[must_use]
    pub(crate) fn any_phrase_len(&self, symbol_index: usize) -> usize {
        let body = usize::from(self.body_count);
        if symbol_index < body {
            self.phrase_len(symbol_index)
        } else {
            let pi = symbol_index - body;
            (self.prefix_offsets[pi + 1] - self.prefix_offsets[pi]) as usize
        }
    }

    /// True iff every byte across all active body and `LongPrefix` phrases is ASCII (`<= 0x7F`).
    ///
    /// Active entries zero-pad unused tail bytes in `table16`, so a single contiguous SIMD
    /// `is_ascii()` scan over `table16[..body_count]` plus `prefix_bytes` is exact.
    #[inline]
    #[must_use]
    pub(crate) fn is_ascii(&self) -> bool {
        self.table16[..usize::from(self.body_count)]
            .as_flattened()
            .is_ascii()
            && self.prefix_bytes.is_ascii()
    }

    /// Build a 4096-bit stack bitset where bit `code` is `1` iff active symbol `code` (body or
    /// `LongPrefix`) contains any non-ASCII byte (`> 0x7F`).
    #[must_use]
    pub(crate) fn non_ascii_symbol_bitset(&self) -> [u64; 64] {
        let mut bits = [0u64; 64];
        let body = usize::from(self.body_count);
        for (code, entry) in self.table16[..body].iter().enumerate() {
            if !entry.is_ascii() {
                bits[code >> 6] |= 1u64 << (code & 63);
            }
        }
        for pi in 0..usize::from(self.prefix_count) {
            if !self.long_prefix(pi).is_ascii() {
                let code = body + pi;
                bits[code >> 6] |= 1u64 << (code & 63);
            }
        }
        bits
    }

    /// Lazily computed 256-bit presence bitmask of every byte appearing in at least one active
    /// phrase (body or `LongPrefix`) of this dictionary.
    #[inline]
    #[must_use]
    pub(crate) fn present_bytes(&self) -> &ByteMask {
        self.present_bytes.get_or_init(|| {
            compute_present_bytes(
                &self.table16,
                &self.lens_pad,
                usize::from(self.body_count),
                &self.prefix_bytes,
            )
        })
    }

    /// True iff `present_bytes` has already been materialized.
    #[inline]
    #[must_use]
    pub(crate) fn has_present_bytes(&self) -> bool {
        self.present_bytes.get().is_some()
    }

    /// True iff every byte in `needle` appears in at least one phrase of this dictionary.
    #[inline]
    #[must_use]
    pub(crate) fn might_contain_bytes(&self, needle: &[u8]) -> bool {
        needle.is_empty() || self.present_bytes().covers(needle, false)
    }

    /// True iff every byte in `needle` has a case-equivalent byte (either ASCII case for ASCII
    /// letters, exact for all other bytes) in at least one phrase of this dictionary.
    #[inline]
    #[must_use]
    pub(crate) fn might_contain_bytes_ignore_ascii_case(&self, needle: &[u8]) -> bool {
        needle.is_empty() || self.present_bytes().covers(needle, true)
    }

    /// True iff at least one active symbol (`0..symbol_count()`, including token-0 `LongPrefix`es)
    /// can begin a row matching non-empty `prefix`.
    #[inline]
    #[must_use]
    pub(crate) fn any_first_token_matches(&self, prefix: &[u8]) -> bool {
        let Some(&b0) = prefix.first() else {
            return true;
        };
        let body = usize::from(self.body_count);
        let plen = prefix.len();
        for (entry, &len_u8) in self.table16[..body].iter().zip(&self.lens_pad[..body]) {
            if entry[0] != b0 {
                continue;
            }
            let check = usize::from(len_u8).min(plen);
            if check == 1 || short_tail_eq(&entry[1..check], &prefix[1..check]) {
                return true;
            }
        }
        for pi in 0..usize::from(self.prefix_count) {
            let lp = self.long_prefix(pi);
            if lp[0] == b0 {
                let check = lp.len().min(plen);
                if lp[1..check] == prefix[1..check] {
                    return true;
                }
            }
        }
        false
    }
}

/// Inline byte-slice equality for short `1..=15`-byte tails (avoids libc `memcmp` call overhead).
#[inline(always)]
fn short_tail_eq(a: &[u8], b: &[u8]) -> bool {
    a.iter().zip(b).all(|(x, y)| x == y)
}

fn compute_present_bytes(
    table16: &[[u8; 16]],
    lens_pad: &[u8],
    body_count: usize,
    prefix_bytes: &[u8],
) -> ByteMask {
    // Accumulate into a byte table (independent stores, zero RMW store-to-load stalls on ASCII
    // runs) and pack into the 256-bit `ByteMask` once at the end.
    let mut seen = [0u8; 256];
    for (phrase, &phrase_len) in table16[..body_count].iter().zip(&lens_pad[..body_count]) {
        for &b in &phrase[..usize::from(phrase_len)] {
            seen[usize::from(b)] = 1;
        }
    }
    for &b in prefix_bytes {
        seen[usize::from(b)] = 1;
    }
    let mut present_bytes = ByteMask::EMPTY;
    for (b, &flag) in seen.iter().enumerate() {
        if flag != 0 {
            present_bytes.insert(narrow(b));
        }
    }
    present_bytes
}
