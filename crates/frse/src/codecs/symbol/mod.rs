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
/// `$capacity` (`{1024, 4096}`), so each tier gets its own monomorphized copy with constant masks
/// and table lengths. The 3-const form additionally binds the packed byte-buffer capacity
/// `$bytes_len = tier * 16 + 16` and offset mask `$off_mask = tier * 16 - 1`.
macro_rules! dispatch_u12_tier {
    ($capacity:expr, $tier:ident => $call:expr) => {
        match $capacity {
            1024 => {
                const $tier: usize = 1024;
                $call
            }
            $crate::codecs::symbol::SYMBOLS_MAX => {
                const $tier: usize = $crate::codecs::symbol::SYMBOLS_MAX;
                $call
            }
            other => unreachable!("U12 table capacity {other} is not a power-of-two tier"),
        }
    };
    ($capacity:expr, ($tier:ident, $bytes_len:ident, $off_mask:ident) => $call:expr) => {
        match $capacity {
            1024 => {
                const $tier: usize = 1024;
                const $bytes_len: usize = $crate::codecs::symbol::u12_bytes_capacity(1024);
                const $off_mask: usize = 1024 * 16 - 1;
                $call
            }
            $crate::codecs::symbol::SYMBOLS_MAX => {
                const $tier: usize = $crate::codecs::symbol::SYMBOLS_MAX;
                const $bytes_len: usize =
                    $crate::codecs::symbol::u12_bytes_capacity($crate::codecs::symbol::SYMBOLS_MAX);
                const $off_mask: usize = $crate::codecs::symbol::SYMBOLS_MAX * 16 - 1;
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

pub(crate) use decode::{InlineSymEntry, read_packed_token};
pub(crate) use dispatch_u12_tier;
pub(crate) use encode::{PreparedSymbolEncoder, SymbolEncoder};
pub(crate) use query::{
    LexEqPlan, LexPrefixPlan, NFA_PATTERN_LEN_MAX, NeedleHeads, NeedleTails, NfaFilter,
    SuffixMatch, TOK0_LCP_MATCHED, TOK0_LCP_UNDECIDED, TOK0_ORD_GT_BASE, TOK0_ORD_UNDECIDED,
    cmp_bytes_case, max_lcp_in_sorted,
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

/// Bit shift of the `1..=16` phrase length inside a packed `U12` `meta: u32` descriptor:
/// `meta = ((len as u32) << U12_META_LEN_SHIFT) | (byte_offset as u32)`.
///
/// Because `u32 >> 27` is statically in `0..=31`, LLVM proves three phrase advances plus a
/// 16-byte SIMD store stay inside a 128-byte window (`3 * 31 + 16 <= 128`) without an extra mask.
pub(super) const U12_META_LEN_SHIFT: u32 = 27;

/// Bitmask covering every valid `U12` body phrase start offset (`<= 4095 * 16 = 65_520 <= 0xFFFF`).
pub(super) const U12_META_OFF_MASK: u32 = 0xFFFF;

/// Padded `u12_bytes` backing capacity for power-of-two `U12` tier `tier` (`tier * 16 + 16`), so
/// masking `off & (tier * 16 - 1)` proves `off + 16 <= u12_bytes.len()` for zero-bounds-check 16B
/// loads while only `0..u12_body_bytes + 16` is ever touched in L1d (~32–40 KiB active).
#[inline(always)]
#[must_use]
pub(crate) const fn u12_bytes_capacity(tier: usize) -> usize {
    tier * (PHRASE_LEN_MAX as usize) + (PHRASE_LEN_MAX as usize)
}

const _: () = assert!(SYMBOLS_MAX == (1usize << 12));
const _: () = assert!(SYMBOLS_MAX.is_power_of_two());
const _: () = assert!(PHRASE_LEN_MAX as usize == 16);
const _: () = assert!(LONG_PREFIX_LEN_MIN == (PHRASE_LEN_MAX as usize) + 1);
const _: () = assert!(LONG_PREFIX_LEN_MAX == 272);
// 4-phrase unrolled SIMD decode writes up to `4 * PHRASE_LEN_MAX` bytes within output tail padding.
const _: () = assert!(DECODE_BUFFER_PADDING as usize >= 4 * (PHRASE_LEN_MAX as usize));
// Packed U12 descriptor invariants: 5-bit length (`1..=16`), 16-bit offset (`<= 65_520`), disjoint.
const _: () = assert!(32 - U12_META_LEN_SHIFT == 5);
const _: () = assert!((PHRASE_LEN_MAX as u32) < (1u32 << (32 - U12_META_LEN_SHIFT)));
const _: () = assert!(((u32::MAX >> U12_META_LEN_SHIFT) as usize) * 3 + 16 <= 128);
const _: () = assert!((SYMBOLS_MAX - 1) * (PHRASE_LEN_MAX as usize) <= U12_META_OFF_MASK as usize);
const _: () = assert!(U12_META_OFF_MASK < (1u32 << U12_META_LEN_SHIFT));

/// Code width of the zero-escape symbol dictionary (diagnostic/observability tag).
///
/// New variants may be added in minor releases, so a `match` on this type needs a wildcard arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SymbolWidth {
    /// 1-byte codes (`0..=255`), zero escapes.
    U8,
    /// Bit-packed 9-bit codes (`0..512`, 1.125 B/code), zero escapes.
    U9,
    /// Bit-packed 10-bit codes (`0..1024`, 1.25 B/code), zero escapes.
    U10,
    /// Bit-packed 11-bit codes (`0..2048`, 1.375 B/code), zero escapes.
    U11,
    /// Packed 12-bit codes (`0..4096`, 3 bytes per 2 codes), zero escapes.
    U12,
}

impl SymbolWidth {
    /// Bit width per emitted symbol code (`8..=12`).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn bits(self) -> usize {
        match self {
            Self::U8 => 8,
            Self::U9 => 9,
            Self::U10 => 10,
            Self::U11 => 11,
            Self::U12 => 12,
        }
    }

    /// Maximum total symbols representable at this width (`1 << bits`).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn max_symbols(self) -> usize {
        1usize << self.bits()
    }

    /// Tightest `SymbolWidth` covering `symbol_count` total symbols (`<= 4096`).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn for_symbol_count(symbol_count: usize) -> Self {
        if symbol_count <= 256 {
            Self::U8
        } else if symbol_count <= 512 {
            Self::U9
        } else if symbol_count <= 1024 {
            Self::U10
        } else if symbol_count <= 2048 {
            Self::U11
        } else {
            Self::U12
        }
    }

    /// Wire byte cost per emitted symbol code (`1.0` for `U8` .. `1.5` for `U12`).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn code_bytes(self) -> f64 {
        match self {
            Self::U8 => 1.0,
            Self::U9 => 1.125,
            Self::U10 => 1.25,
            Self::U11 => 1.375,
            Self::U12 => 1.5,
        }
    }

    /// Packed payload byte length for `total_tokens` continuous symbols (`ceil(bits * total_tokens / 8)`),
    /// written without intermediate multiplication overflow.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn payload_byte_len(self, total_tokens: u64) -> u64 {
        match self {
            Self::U8 => total_tokens,
            Self::U9 => total_tokens + total_tokens.div_ceil(8),
            Self::U10 => total_tokens + total_tokens.div_ceil(4),
            Self::U11 => {
                total_tokens + (total_tokens / 8) * 3 + ((total_tokens % 8) * 3).div_ceil(8)
            }
            Self::U12 => total_tokens + total_tokens.div_ceil(2),
        }
    }
}

/// Minimum power-of-two table capacity covering `symbol_count` symbols for zero-bounds-check
/// indexing.
///
/// - `symbol_count == 0`: `0` (zero heap allocation for empty dictionaries).
/// - `SymbolWidth::U8`: `256` (fixed 4.25 KiB L1d table).
/// - `SymbolWidth::U9 | U10`: `1024` (L1d-resident tier).
/// - `SymbolWidth::U11 | U12`: smallest tier in `{1024, 4096}` covering `symbol_count`.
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
        SymbolWidth::U9 | SymbolWidth::U10 => 1024,
        SymbolWidth::U11 | SymbolWidth::U12 => {
            if symbol_count <= 1024 {
                1024
            } else {
                SYMBOLS_MAX
            }
        }
    };
    assert!(
        capacity >= symbol_count,
        "the tier covers every symbol code"
    );
    capacity
}

/// Zero-escape phrase dictionary with compact L1d decode tables (`256`-entry 16B-stride
/// `table16`/`lens_pad` = 4.25 KiB for `U8`, and OnPair-style packed `u12_meta` + `u12_bytes` =
/// ~32–40 KiB active for `{1024, 4096}` `U12`) enabling zero-bounds-check safe-Rust indexing, plus
/// an optional token-0 `LongPrefix` tier (`17..=272 B` phrases at codes
/// `body_count..(body_count + prefix_count)`).
///
/// Fields are private: every table is built by [`SymbolTable::new_u8`], [`SymbolTable::new_u12`],
/// or [`SymbolTable::empty`], which assert the shape invariants the decode tables rely on.
#[derive(Debug)]
pub(crate) struct SymbolTable {
    width: SymbolWidth,
    /// Power-of-two padded `U8` body phrase lengths (`256` entries when non-empty `U8`, empty for
    /// empty tables; unused when `width == SymbolWidth::U12`).
    lens_pad: Vec<u8>,
    /// Power-of-two padded 16B-stride `U8` body phrase entries (`256` entries = 4 KiB when
    /// non-empty `U8`, empty for empty tables; unused when `width == SymbolWidth::U12`).
    table16: Vec<[u8; 16]>,
    /// Power-of-two padded `U12` fused `(len << 27) | byte_offset` descriptor table (`{1024, 4096}`
    /// entries when non-empty `U12`; unused when `width == SymbolWidth::U8`).
    u12_meta: Vec<u32>,
    /// Contiguous packed `U12` body phrase bytes padded to `u12_bytes_capacity(N)` (`N * 16 + 16`)
    /// so `off & (N * 16 - 1)` elides bounds checks while only `0..u12_body_bytes + 16` is touched
    /// in L1d.
    u12_bytes: Vec<u8>,
    /// Active byte count in `u12_bytes` (`0` for `U8` or empty tables).
    u12_body_bytes: u32,
    /// Number of active body phrases (`0..body_count`, lengths `1..=16`).
    body_count: u16,
    /// Number of active token-0 `LongPrefix` phrases (`body_count..symbol_count`, lengths
    /// `17..=272`). Always `0` when `body_count == 0`.
    prefix_count: u16,
    /// Monotonic byte offsets (`len == prefix_count + 1` when `prefix_count > 0`, empty when `0`)
    /// indexing `prefix_bytes`.
    prefix_offsets: Vec<u32>,
    /// Contiguous raw bytes of all `LongPrefix` phrases (empty when `prefix_count == 0`).
    prefix_bytes: Vec<u8>,
    /// Maximum body phrase length present (`0` if empty, else `1..=16`).
    len_max: u8,
    /// Lazily computed 256-bit presence bitmask of every byte occurring in at least one active
    /// body or `LongPrefix` phrase.
    present_bytes: OnceLock<ByteMask>,
    /// Lazily computed UTF-8 validity summary of all active body and `LongPrefix` phrases.
    utf8_info: OnceLock<SymbolUtf8Info>,
}

/// Cached per-symbol standalone UTF-8 validity metadata for fast compressed-stream UTF-8 checks.
#[derive(Debug, Clone)]
enum SymbolUtf8Info {
    /// Every active body and `LongPrefix` phrase is standalone valid UTF-8.
    AllValid,
    /// `U8` table: `1` iff code `c` is NOT standalone valid UTF-8 (including unused slots).
    NonUtf8U8(Box<[u8; 256]>),
    /// `U12` 4096-bit bitset: bit `c` is `1` iff code `c` is NOT standalone valid UTF-8.
    NonUtf8U12(Box<[u64; 64]>),
}

impl Clone for SymbolTable {
    fn clone(&self) -> Self {
        let present_bytes = self
            .present_bytes
            .get()
            .copied()
            .map_or_else(OnceLock::new, OnceLock::from);
        let utf8_info = self
            .utf8_info
            .get()
            .cloned()
            .map_or_else(OnceLock::new, OnceLock::from);
        let (lens_pad, table16, u12_meta, u12_bytes, u12_body_bytes) = if self.body_count == 0 {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0)
        } else {
            match self.width {
                SymbolWidth::U8 => (
                    self.lens_pad.clone(),
                    self.table16.clone(),
                    Vec::new(),
                    Vec::new(),
                    0,
                ),
                SymbolWidth::U9 | SymbolWidth::U10 | SymbolWidth::U11 | SymbolWidth::U12 => (
                    Vec::new(),
                    Vec::new(),
                    self.u12_meta.clone(),
                    self.u12_bytes.clone(),
                    self.u12_body_bytes,
                ),
            }
        };
        Self {
            width: self.width,
            lens_pad,
            table16,
            u12_meta,
            u12_bytes,
            u12_body_bytes,
            body_count: self.body_count,
            prefix_count: self.prefix_count,
            prefix_offsets: self.prefix_offsets.clone(),
            prefix_bytes: self.prefix_bytes.clone(),
            len_max: self.len_max,
            present_bytes,
            utf8_info,
        }
    }
}

impl PartialEq for SymbolTable {
    fn eq(&self, other: &Self) -> bool {
        if self.width != other.width
            || self.body_count != other.body_count
            || self.prefix_count != other.prefix_count
            || self.len_max != other.len_max
            || self.prefix_offsets != other.prefix_offsets
            || self.prefix_bytes != other.prefix_bytes
        {
            return false;
        }
        if self.body_count == 0 {
            return true;
        }
        match self.width {
            SymbolWidth::U8 => self.lens_pad == other.lens_pad && self.table16 == other.table16,
            SymbolWidth::U9 | SymbolWidth::U10 | SymbolWidth::U11 | SymbolWidth::U12 => {
                (0..usize::from(self.body_count)).all(|i| self.phrase(i) == other.phrase(i))
            }
        }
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

/// Validate `long_prefixes` shape invariants and return `prefix_count`.
fn validate_long_prefixes_shape(prefix_offsets: &[u32], prefix_bytes: &[u8]) -> usize {
    if prefix_offsets.is_empty() {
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
    }
}

/// Validate shared `SymbolTable` shape invariants and return `(prefix_count, capacity)`.
fn validate_table_shape(
    width: SymbolWidth,
    body_count: u16,
    len_max: u8,
    prefix_offsets: &[u32],
    prefix_bytes: &[u8],
) -> (usize, usize) {
    let prefix_count = validate_long_prefixes_shape(prefix_offsets, prefix_bytes);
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
    assert!(
        total_count <= width.max_symbols(),
        "symbol count must fit within the chosen SymbolWidth"
    );
    assert!(
        len_max <= PHRASE_LEN_MAX,
        "a symbol phrase fits one 16-byte load"
    );
    assert_eq!(
        body == 0,
        len_max == 0,
        "len_max is 0 exactly when the table is empty"
    );
    let capacity = symbol_table_capacity(width, total_count);
    (prefix_count, capacity)
}

impl SymbolTable {
    /// Construct a `SymbolWidth::U8` table with an optional token-0 `LongPrefix` tier (`17..=272 B`).
    ///
    /// Asserts the O(1) shape invariants: total `body_count + prefix_count <= 256`,
    /// `table16`/`lens_pad` padded to `symbol_table_capacity(U8, body_count + prefix_count)`,
    /// `len_max` in `1..=16` iff `body_count > 0`, and `prefix_count > 0` only when
    /// `body_count > 0` with valid monotonic `prefix_offsets`.
    #[must_use]
    pub(crate) fn new_u8(
        lens_pad: Vec<u8>,
        table16: Vec<[u8; 16]>,
        body_count: u16,
        len_max: u8,
        long_prefixes: (Vec<u32>, Vec<u8>),
    ) -> Self {
        let (prefix_offsets, prefix_bytes) = long_prefixes;
        let (prefix_count, capacity) = validate_table_shape(
            SymbolWidth::U8,
            body_count,
            len_max,
            &prefix_offsets,
            &prefix_bytes,
        );
        assert_eq!(
            lens_pad.len(),
            capacity,
            "lens_pad is padded to the U8 capacity tier"
        );
        assert_eq!(
            table16.len(),
            capacity,
            "table16 is padded to the U8 capacity tier"
        );
        Self {
            width: SymbolWidth::U8,
            lens_pad,
            table16,
            u12_meta: Vec::new(),
            u12_bytes: Vec::new(),
            u12_body_bytes: 0,
            body_count,
            prefix_count: narrow(prefix_count),
            prefix_offsets,
            prefix_bytes,
            len_max,
            present_bytes: OnceLock::new(),
            utf8_info: OnceLock::new(),
        }
    }

    /// Construct a packed (`U9`/`U10`/`U11`/`U12`) table directly from `(u12_meta, u12_bytes)`
    /// without allocating an intermediate 64 KiB `table16`.
    #[must_use]
    pub(crate) fn new_packed(
        width: SymbolWidth,
        (u12_meta, u12_bytes, u12_body_bytes): (Vec<u32>, Vec<u8>, u32),
        body_count: u16,
        len_max: u8,
        long_prefixes: (Vec<u32>, Vec<u8>),
    ) -> Self {
        assert!(width != SymbolWidth::U8, "new_packed requires width > U8");
        let (prefix_offsets, prefix_bytes) = long_prefixes;
        let (prefix_count, capacity) =
            validate_table_shape(width, body_count, len_max, &prefix_offsets, &prefix_bytes);
        assert_eq!(
            u12_meta.len(),
            capacity,
            "u12_meta is padded to the packed capacity tier"
        );
        if capacity == 0 {
            assert!(u12_bytes.is_empty() && u12_body_bytes == 0);
        } else {
            assert_eq!(
                u12_bytes.len(),
                u12_bytes_capacity(capacity),
                "u12_bytes is padded to u12_bytes_capacity(tier)"
            );
            assert!(
                (u12_body_bytes as usize) + (PHRASE_LEN_MAX as usize) <= u12_bytes.len(),
                "u12_body_bytes leaves 16B tail padding inside u12_bytes"
            );
        }
        Self {
            width,
            lens_pad: Vec::new(),
            table16: Vec::new(),
            u12_meta,
            u12_bytes,
            u12_body_bytes,
            body_count,
            prefix_count: narrow(prefix_count),
            prefix_offsets,
            prefix_bytes,
            len_max,
            present_bytes: OnceLock::new(),
            utf8_info: OnceLock::new(),
        }
    }

    /// Test helper: construct a body-only `SymbolTable` from `table16`/`lens_pad` for any width.
    #[cfg(test)]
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

    /// Test helper: construct a `SymbolTable` with optional token-0 `LongPrefix`es from
    /// `table16`/`lens_pad`, packing into `u12_meta`/`u12_bytes` when `width != SymbolWidth::U8`.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn new_with_long_prefixes(
        width: SymbolWidth,
        lens_pad: Vec<u8>,
        table16: Vec<[u8; 16]>,
        body_count: u16,
        len_max: u8,
        long_prefixes: (Vec<u32>, Vec<u8>),
    ) -> Self {
        match width {
            SymbolWidth::U8 => Self::new_u8(lens_pad, table16, body_count, len_max, long_prefixes),
            SymbolWidth::U9 | SymbolWidth::U10 | SymbolWidth::U11 | SymbolWidth::U12 => {
                let (_, capacity) = validate_table_shape(
                    width,
                    body_count,
                    len_max,
                    &long_prefixes.0,
                    &long_prefixes.1,
                );
                assert_eq!(lens_pad.len(), capacity);
                assert_eq!(table16.len(), capacity);
                let (u12_meta, u12_bytes, u12_body_bytes) = if body_count == 0 {
                    (Vec::new(), Vec::new(), 0)
                } else {
                    pack_u12_from_table16(capacity, usize::from(body_count), &lens_pad, &table16)
                };
                Self::new_packed(
                    width,
                    (u12_meta, u12_bytes, u12_body_bytes),
                    body_count,
                    len_max,
                    long_prefixes,
                )
            }
        }
    }

    /// Empty stub dictionary (zero heap allocation).
    #[must_use]
    pub(crate) fn empty() -> Self {
        Self::new_u8(Vec::new(), Vec::new(), 0, 0, (Vec::new(), Vec::new()))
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
    /// in `{1024, 4096}` for `U12`, covering `symbol_count()`).
    #[inline(always)]
    #[must_use]
    pub(crate) fn table_capacity(&self) -> usize {
        if self.body_count == 0 {
            return 0;
        }
        match self.width {
            SymbolWidth::U8 => self.table16.len(),
            SymbolWidth::U9 | SymbolWidth::U10 | SymbolWidth::U11 | SymbolWidth::U12 => {
                self.u12_meta.len()
            }
        }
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
        let Some(table) = self.table16.first_chunk::<256>() else {
            unreachable!("U8 table16 capacity must be 256");
        };
        let Some(lens) = self.lens_pad.first_chunk::<256>() else {
            unreachable!("U8 lens_pad capacity must be 256");
        };
        (table, lens)
    }

    /// Fixed `N`-entry packed `U12` descriptor and byte arrays for zero-bounds-check `U12` lookup
    /// (`N == self.table_capacity()`, `BYTES_LEN == u12_bytes_capacity(N)`).
    #[inline(always)]
    #[must_use]
    pub(crate) fn tables_u12<const N: usize, const BYTES_LEN: usize>(
        &self,
    ) -> (&[u32; N], &[u8; BYTES_LEN]) {
        let Some(meta) = self.u12_meta.first_chunk::<N>() else {
            unreachable!("u12_meta capacity must match dispatched power-of-two tier");
        };
        let Some(bytes) = self.u12_bytes.first_chunk::<BYTES_LEN>() else {
            unreachable!("u12_bytes capacity must match dispatched power-of-two tier");
        };
        (meta, bytes)
    }

    /// Borrow the exact byte slice for body symbol `symbol_index` (`symbol_index < self.body_count`).
    /// `usize`: a per-value helper whose argument only indexes the decode tables.
    #[inline(always)]
    #[must_use]
    pub(crate) fn phrase(&self, symbol_index: usize) -> &[u8] {
        match self.width {
            SymbolWidth::U8 => {
                let len = usize::from(self.lens_pad[symbol_index]);
                &self.table16[symbol_index][..len]
            }
            SymbolWidth::U9 | SymbolWidth::U10 | SymbolWidth::U11 | SymbolWidth::U12 => {
                let meta = self.u12_meta[symbol_index];
                let off = (meta & U12_META_OFF_MASK) as usize;
                let len = (meta >> U12_META_LEN_SHIFT) as usize;
                &self.u12_bytes[off..off + len]
            }
        }
    }

    /// Exact byte length of body symbol `symbol_index` (`symbol_index < self.body_count`) without
    /// slicing into the phrase bytes.
    #[inline(always)]
    #[must_use]
    pub(crate) fn phrase_len(&self, symbol_index: usize) -> usize {
        match self.width {
            SymbolWidth::U8 => usize::from(self.lens_pad[symbol_index]),
            SymbolWidth::U9 | SymbolWidth::U10 | SymbolWidth::U11 | SymbolWidth::U12 => {
                (self.u12_meta[symbol_index] >> U12_META_LEN_SHIFT) as usize
            }
        }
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
    /// spanning both body phrases (`0..body_count`) and token-0 `LongPrefix`es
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

    /// Width-specialized exact byte length of any active symbol (`IS_U8` -> `U8`, `!IS_U8` -> `U12`),
    /// avoiding a per-token `match self.width` branch in hot `Delta16` NFA loops.
    #[inline(always)]
    #[must_use]
    pub(crate) fn any_phrase_len_width<const IS_U8: bool>(&self, symbol_index: usize) -> usize {
        let body = usize::from(self.body_count);
        if symbol_index < body {
            if IS_U8 {
                usize::from(self.lens_pad[symbol_index & 0xFF])
            } else {
                (self.u12_meta[symbol_index] >> U12_META_LEN_SHIFT) as usize
            }
        } else {
            let pi = symbol_index - body;
            (self.prefix_offsets[pi + 1] - self.prefix_offsets[pi]) as usize
        }
    }

    /// True iff both body phrases (`0..body_count`) and `LongPrefix` phrases
    /// (`body_count..symbol_count`) are strictly lexicographically sorted (`P[i] < P[i + 1]`).
    #[must_use]
    pub(crate) fn is_lex_sorted(&self) -> bool {
        let body = usize::from(self.body_count);
        for i in 1..body {
            if self.phrase(i - 1) >= self.phrase(i) {
                return false;
            }
        }
        let lp = usize::from(self.prefix_count);
        for j in 1..lp {
            if self.long_prefix(j - 1) >= self.long_prefix(j) {
                return false;
            }
        }
        true
    }

    /// True iff every byte across all active body and `LongPrefix` phrases is ASCII (`<= 0x7F`).
    ///
    /// Active `U8` entries zero-pad unused tail bytes in `table16`, and `U12` packs all active
    /// phrases contiguously into `u12_bytes[..u12_body_bytes]`, so a single SIMD `is_ascii()` scan
    /// over body bytes plus `prefix_bytes` is exact.
    #[inline]
    #[must_use]
    pub(crate) fn is_ascii(&self) -> bool {
        let body_ascii = if self.body_count == 0 {
            true
        } else {
            match self.width {
                SymbolWidth::U8 => self.table16[..usize::from(self.body_count)]
                    .as_flattened()
                    .is_ascii(),
                SymbolWidth::U9 | SymbolWidth::U10 | SymbolWidth::U11 | SymbolWidth::U12 => {
                    self.u12_bytes[..self.u12_body_bytes as usize].is_ascii()
                }
            }
        };
        body_ascii && self.prefix_bytes.is_ascii()
    }

    /// True iff every active body phrase (`0..body_count`) and every `LongPrefix` phrase in this
    /// dictionary is standalone valid UTF-8 (padded slots `body_count..N` are empty `""`).
    #[inline]
    #[must_use]
    pub(crate) fn all_slots_utf8(&self) -> bool {
        matches!(
            self.utf8_info.get_or_init(|| self.compute_utf8_info()),
            SymbolUtf8Info::AllValid
        )
    }

    /// True iff every token emitted in a validated `Direct + Symbol` `stream` maps to a
    /// standalone valid UTF-8 phrase (body or `LongPrefix`).
    ///
    /// Lazily caches per-symbol UTF-8 status on `self` (stored in the per-thread `SymbolTable`
    /// LRU cache), short-circuiting in `O(1)` when all phrases are standalone UTF-8 and bailing
    /// out within 64 tokens if any emitted token splits a multi-byte codepoint or is invalid
    /// UTF-8.
    #[inline]
    #[must_use]
    pub(crate) fn stream_all_phrases_utf8(&self, stream: &[u8]) -> bool {
        let info = self.utf8_info.get_or_init(|| self.compute_utf8_info());
        match info {
            SymbolUtf8Info::AllValid => true,
            SymbolUtf8Info::NonUtf8U8(lut) => {
                let (chunks, rem) = stream.as_chunks::<64>();
                for chunk in chunks {
                    let mut bad = 0u8;
                    for &[a, b, c, d] in chunk.as_chunks::<4>().0 {
                        bad |= lut[usize::from(a)]
                            | lut[usize::from(b)]
                            | lut[usize::from(c)]
                            | lut[usize::from(d)];
                    }
                    if bad != 0 {
                        return false;
                    }
                }
                for &t in rem {
                    if lut[usize::from(t)] != 0 {
                        return false;
                    }
                }
                true
            }
            SymbolUtf8Info::NonUtf8U12(bits) => {
                if self.width != SymbolWidth::U12 {
                    let token_count = (stream.len() * 8) / self.width.bits();
                    for ti in 0..token_count {
                        let t = read_packed_token(self.width, stream, ti);
                        if ((bits[t >> 6] >> (t & 63)) & 1) != 0 {
                            return false;
                        }
                    }
                    return true;
                }
                let (triples, rem) = stream.as_chunks::<3>();
                for &triple in triples {
                    let (t0, t1) = decode::unpack_u12_pair(triple);
                    let bad = ((bits[t0 >> 6] >> (t0 & 63)) | (bits[t1 >> 6] >> (t1 & 63))) & 1;
                    if bad != 0 {
                        return false;
                    }
                }
                if rem.len() == 2 {
                    let t0 = usize::from(rem[0]) | (usize::from(rem[1] & 0x0F) << 8);
                    if ((bits[t0 >> 6] >> (t0 & 63)) & 1) != 0 {
                        return false;
                    }
                }
                true
            }
        }
    }

    fn compute_utf8_info(&self) -> SymbolUtf8Info {
        if self.is_ascii() {
            return SymbolUtf8Info::AllValid;
        }
        let body = usize::from(self.body_count);
        let prefix_count = usize::from(self.prefix_count);
        match self.width {
            SymbolWidth::U8 => {
                let mut lut = Box::new([1u8; 256]);
                let mut any_invalid = false;
                for (code, slot) in lut.iter_mut().enumerate().take(body) {
                    if std::str::from_utf8(self.phrase(code)).is_ok() {
                        *slot = 0;
                    } else {
                        any_invalid = true;
                    }
                }
                for pi in 0..prefix_count {
                    if std::str::from_utf8(self.long_prefix(pi)).is_ok() {
                        lut[body + pi] = 0;
                    } else {
                        any_invalid = true;
                    }
                }
                if !any_invalid {
                    SymbolUtf8Info::AllValid
                } else {
                    SymbolUtf8Info::NonUtf8U8(lut)
                }
            }
            SymbolWidth::U9 | SymbolWidth::U10 | SymbolWidth::U11 | SymbolWidth::U12 => {
                let mut bits = Box::new([u64::MAX; 64]);
                let mut any_invalid = false;
                for code in 0..body {
                    if std::str::from_utf8(self.phrase(code)).is_ok() {
                        bits[code >> 6] &= !(1u64 << (code & 63));
                    } else {
                        any_invalid = true;
                    }
                }
                for pi in 0..prefix_count {
                    let code = body + pi;
                    if std::str::from_utf8(self.long_prefix(pi)).is_ok() {
                        bits[code >> 6] &= !(1u64 << (code & 63));
                    } else {
                        any_invalid = true;
                    }
                }
                if !any_invalid {
                    SymbolUtf8Info::AllValid
                } else {
                    SymbolUtf8Info::NonUtf8U12(bits)
                }
            }
        }
    }

    /// Build a 4096-bit stack bitset where bit `code` is `1` iff active symbol `code` (body or
    /// `LongPrefix`) contains any non-ASCII byte (`> 0x7F`).
    #[must_use]
    pub(crate) fn non_ascii_symbol_bitset(&self) -> [u64; 64] {
        let mut bits = [0u64; 64];
        let body = usize::from(self.body_count);
        for code in 0..body {
            if !self.phrase(code).is_ascii() {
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
            if self.body_count == 0 {
                return ByteMask::EMPTY;
            }
            match self.width {
                SymbolWidth::U8 => compute_present_bytes_u8(
                    &self.table16,
                    &self.lens_pad,
                    usize::from(self.body_count),
                    &self.prefix_bytes,
                ),
                SymbolWidth::U9 | SymbolWidth::U10 | SymbolWidth::U11 | SymbolWidth::U12 => {
                    compute_present_bytes_flat(
                        &self.u12_bytes[..self.u12_body_bytes as usize],
                        &self.prefix_bytes,
                    )
                }
            }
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
        for code in 0..body {
            let entry = self.phrase(code);
            if entry[0] != b0 {
                continue;
            }
            let check = entry.len().min(plen);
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

/// Pack `table16`/`lens_pad` into `U12` `(u12_meta, u12_bytes, u12_body_bytes)`.
#[cfg(test)]
fn pack_u12_from_table16(
    capacity: usize,
    body: usize,
    lens_pad: &[u8],
    table16: &[[u8; 16]],
) -> (Vec<u32>, Vec<u8>, u32) {
    let mut u12_meta = vec![0u32; capacity];
    let mut u12_bytes = vec![0u8; u12_bytes_capacity(capacity)];
    let mut off = 0usize;
    for i in 0..body {
        let len = usize::from(lens_pad[i]);
        u12_meta[i] = (u32::from(lens_pad[i]) << U12_META_LEN_SHIFT) | narrow::<u32, _>(off);
        u12_bytes[off..off + len].copy_from_slice(&table16[i][..len]);
        off += len;
    }
    (u12_meta, u12_bytes, narrow(off))
}

/// Inline byte-slice equality for short `1..=15`-byte tails (avoids libc `memcmp` call overhead).
#[inline(always)]
fn short_tail_eq(a: &[u8], b: &[u8]) -> bool {
    a.iter().zip(b).all(|(x, y)| x == y)
}

fn compute_present_bytes_u8(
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
    pack_seen_bytes(&seen)
}

fn compute_present_bytes_flat(body_bytes: &[u8], prefix_bytes: &[u8]) -> ByteMask {
    let mut seen = [0u8; 256];
    for &b in body_bytes {
        seen[usize::from(b)] = 1;
    }
    for &b in prefix_bytes {
        seen[usize::from(b)] = 1;
    }
    pack_seen_bytes(&seen)
}

fn pack_seen_bytes(seen: &[u8; 256]) -> ByteMask {
    let mut present_bytes = ByteMask::EMPTY;
    for (b, &flag) in seen.iter().enumerate() {
        if flag != 0 {
            present_bytes.insert(narrow(b));
        }
    }
    present_bytes
}
