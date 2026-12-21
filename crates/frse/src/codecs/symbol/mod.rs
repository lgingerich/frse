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
mod huff12;
mod index;
mod query;
mod train;
mod wire;

use std::sync::OnceLock;

pub(crate) use decode::read_u12_token;
pub(crate) use dispatch_u12_tier;
pub(crate) use encode::{PreparedSymbolEncoder, SymbolEncoder};
pub(crate) use huff12::{Huff12Tables, compute_code_lens};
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

/// Maximum byte length of a single short body phrase (`16` bytes -> single 128-bit `u8x16`
/// load/store).
pub(crate) const PHRASE_LEN_MAX: u8 = 16;

/// Maximum byte length of any body phrase (`128` bytes), including long interior phrases
/// (`17..=128 B`) stored in `long_offsets`/`long_bytes` right after short `1..=16 B` phrases.
pub(crate) const BODY_PHRASE_LEN_MAX: u8 = 128;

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
const _: () = assert!(BODY_PHRASE_LEN_MAX as usize == 128);
const _: () = assert!(BODY_PHRASE_LEN_MAX > PHRASE_LEN_MAX);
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
    /// Packed 12-bit codes (`0..4096`, 3 bytes per 2 codes), zero escapes.
    U12,
    /// Bit-aligned canonical 12-bit length-limited Huffman codes (`0..4096`), zero escapes.
    Huff12,
}

impl SymbolWidth {
    /// Wire / const-generic tag for [`Self::U8`].
    pub(crate) const TAG_U8: u8 = 0;
    /// Wire / const-generic tag for [`Self::U12`].
    pub(crate) const TAG_U12: u8 = 1;
    /// Wire / const-generic tag for [`Self::Huff12`].
    pub(crate) const TAG_HUFF12: u8 = 2;

    /// Whether random-access `O(1)` indexing of a row's last token (`end - 1`) is supported.
    ///
    /// `Huff12` streams are variable-bit-length per token, so only token 0 (at the row's start bit
    /// offset) can be peeked in `O(1)` without scanning the row.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn supports_last_token_index(self) -> bool {
        !matches!(self, Self::Huff12)
    }

    /// Wire byte cost per emitted symbol code (`1.0` for `U8`, `1.5` for `U12`).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn code_bytes(self) -> f64 {
        match self {
            Self::U8 => 1.0,
            Self::U12 | Self::Huff12 => 1.5,
        }
    }

    /// Packed payload byte length for `total_tokens` continuous symbols (`1 B/token` for `U8`,
    /// `ceil(1.5 * total_tokens)` for `U12`, or `ceil(total_bits / 8)` for `Huff12` where the
    /// counter tracks total bitstream bits).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn payload_byte_len(self, total_tokens: u64) -> u64 {
        match self {
            Self::U8 => total_tokens,
            Self::U12 => total_tokens + total_tokens.div_ceil(2),
            Self::Huff12 => total_tokens.div_ceil(8),
        }
    }
}

/// Minimum power-of-two table capacity covering `symbol_count` symbols for zero-bounds-check
/// indexing.
///
/// - `symbol_count == 0`: `0` (zero heap allocation for empty dictionaries).
/// - `SymbolWidth::U8`: `256` (fixed 4.25 KiB L1d table).
/// - `SymbolWidth::U12` / `SymbolWidth::Huff12`: smallest tier in `{1024, 4096}` covering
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
        SymbolWidth::U12 | SymbolWidth::Huff12 => {
            if symbol_count <= 1024 {
                1024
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
    /// Number of active `1..=16 B` short body phrases (`0..short_body_count`) stored in
    /// `table16`/`lens_pad` (`U8`) or `u12_meta`/`u12_bytes` (`U12`). Equals `body_count` whenever
    /// `len_max <= 16`.
    short_body_count: u16,
    /// Total number of active body phrases (`0..body_count`, lengths `1..=BODY_PHRASE_LEN_MAX`).
    /// Codes `short_body_count..body_count` are long interior phrases (`17..=128 B`) stored at the
    /// front of `long_offsets`/`long_bytes`.
    body_count: u16,
    /// Number of active token-0 `LongPrefix` phrases (`body_count..symbol_count`, lengths
    /// `17..=272 B`), stored immediately after long interior phrases in `long_offsets`/`long_bytes`.
    /// Always `0` when `body_count == 0`.
    prefix_count: u16,
    /// Monotonic byte offsets (`len == long_body_count + prefix_count + 1` when non-empty, empty
    /// when `0`) indexing `long_bytes` for all codes `short_body_count..symbol_count`.
    long_offsets: Vec<u32>,
    /// Contiguous raw bytes of all long interior body phrases (`short_body_count..body_count`)
    /// followed by token-0 `LongPrefix` phrases (`body_count..symbol_count`).
    long_bytes: Vec<u8>,
    /// Maximum body phrase length present (`0` if empty, else `1..=BODY_PHRASE_LEN_MAX`).
    len_max: u8,
    /// Lazily computed 256-bit presence bitmask of every byte occurring in at least one active
    /// body or `LongPrefix` phrase.
    present_bytes: OnceLock<ByteMask>,
    /// Lazily computed UTF-8 validity summary of all active body and `LongPrefix` phrases.
    utf8_info: OnceLock<SymbolUtf8Info>,
    /// Canonical 12-bit Huffman tables (`Some` iff `width == SymbolWidth::Huff12`).
    huff: Option<Huff12Tables>,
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
                SymbolWidth::U12 | SymbolWidth::Huff12 => (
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
            short_body_count: self.short_body_count,
            body_count: self.body_count,
            prefix_count: self.prefix_count,
            long_offsets: self.long_offsets.clone(),
            long_bytes: self.long_bytes.clone(),
            len_max: self.len_max,
            present_bytes,
            utf8_info,
            huff: self.huff.clone(),
        }
    }
}

impl PartialEq for SymbolTable {
    fn eq(&self, other: &Self) -> bool {
        if self.width != other.width
            || self.short_body_count != other.short_body_count
            || self.body_count != other.body_count
            || self.prefix_count != other.prefix_count
            || self.len_max != other.len_max
            || self.long_offsets != other.long_offsets
            || self.long_bytes != other.long_bytes
        {
            return false;
        }
        if self.body_count == 0 {
            return true;
        }
        match self.width {
            SymbolWidth::U8 => self.lens_pad == other.lens_pad && self.table16 == other.table16,
            SymbolWidth::U12 | SymbolWidth::Huff12 => {
                self.u12_body_bytes == other.u12_body_bytes
                    && self.u12_meta == other.u12_meta
                    && self.u12_bytes[..self.u12_body_bytes as usize]
                        == other.u12_bytes[..other.u12_body_bytes as usize]
                    && self.huff.as_ref().map(Huff12Tables::code_lens)
                        == other.huff.as_ref().map(Huff12Tables::code_lens)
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

/// Validate `long_offsets`/`long_bytes` shape invariants and return total long phrase count.
fn validate_long_phrases_shape(long_offsets: &[u32], long_bytes: &[u8]) -> usize {
    if long_offsets.is_empty() {
        assert!(
            long_bytes.is_empty(),
            "long_bytes must be empty when long_offsets is empty"
        );
        0usize
    } else {
        assert!(
            long_offsets.len() >= 2,
            "non-empty long_offsets must have at least one entry"
        );
        assert_eq!(long_offsets[0], 0, "long_offsets must start at 0");
        assert_eq!(
            *long_offsets.last().expect("non-empty long_offsets") as usize,
            long_bytes.len(),
            "long_offsets last entry must match long_bytes length"
        );
        long_offsets.len() - 1
    }
}

/// Validate shared `SymbolTable` shape invariants and return `(prefix_count, capacity)`.
fn validate_table_shape(
    width: SymbolWidth,
    short_body_count: u16,
    body_count: u16,
    len_max: u8,
    long_offsets: &[u32],
    long_bytes: &[u8],
) -> (usize, usize) {
    assert!(
        short_body_count <= body_count,
        "short_body_count cannot exceed body_count"
    );
    let long_body_count = usize::from(body_count - short_body_count);
    let total_long = validate_long_phrases_shape(long_offsets, long_bytes);
    assert!(
        total_long >= long_body_count,
        "long_offsets must cover every long interior body phrase"
    );
    let prefix_count = total_long - long_body_count;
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
    assert!(
        len_max <= BODY_PHRASE_LEN_MAX,
        "a body phrase cannot exceed BODY_PHRASE_LEN_MAX"
    );
    assert_eq!(
        body == 0,
        len_max == 0,
        "len_max is 0 exactly when the table is empty"
    );
    assert_eq!(
        long_body_count > 0,
        len_max > PHRASE_LEN_MAX,
        "long interior body phrases exist iff len_max > PHRASE_LEN_MAX"
    );
    let capacity = symbol_table_capacity(width, total_count);
    (prefix_count, capacity)
}

impl SymbolTable {
    /// Construct a `SymbolWidth::U8` table with optional long interior phrases (`17..=128 B`) and
    /// token-0 `LongPrefix`es (`17..=272 B`) stored contiguously in `long_phrases`.
    #[must_use]
    pub(crate) fn new_u8(
        lens_pad: Vec<u8>,
        table16: Vec<[u8; 16]>,
        short_body_count: u16,
        body_count: u16,
        len_max: u8,
        long_phrases: (Vec<u32>, Vec<u8>),
    ) -> Self {
        let (long_offsets, long_bytes) = long_phrases;
        let (prefix_count, capacity) = validate_table_shape(
            SymbolWidth::U8,
            short_body_count,
            body_count,
            len_max,
            &long_offsets,
            &long_bytes,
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
            short_body_count,
            body_count,
            prefix_count: narrow(prefix_count),
            long_offsets,
            long_bytes,
            len_max,
            present_bytes: OnceLock::new(),
            utf8_info: OnceLock::new(),
            huff: None,
        }
    }

    /// Construct a packed `SymbolWidth::U12` table directly from `(u12_meta, u12_bytes)` without
    /// allocating an intermediate 64 KiB `table16`, with optional long interior phrases and
    /// token-0 `LongPrefix`es stored contiguously in `long_phrases`.
    #[must_use]
    pub(crate) fn new_u12(
        u12_meta: Vec<u32>,
        u12_bytes: Vec<u8>,
        u12_body_bytes: u32,
        (short_body_count, body_count): (u16, u16),
        len_max: u8,
        long_phrases: (Vec<u32>, Vec<u8>),
    ) -> Self {
        let (long_offsets, long_bytes) = long_phrases;
        let (prefix_count, capacity) = validate_table_shape(
            SymbolWidth::U12,
            short_body_count,
            body_count,
            len_max,
            &long_offsets,
            &long_bytes,
        );
        assert_eq!(
            u12_meta.len(),
            capacity,
            "u12_meta is padded to the U12 capacity tier"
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
            width: SymbolWidth::U12,
            lens_pad: Vec::new(),
            table16: Vec::new(),
            u12_meta,
            u12_bytes,
            u12_body_bytes,
            short_body_count,
            body_count,
            prefix_count: narrow(prefix_count),
            long_offsets,
            long_bytes,
            len_max,
            present_bytes: OnceLock::new(),
            utf8_info: OnceLock::new(),
            huff: None,
        }
    }

    /// Upgrade an existing `U8` or `U12` symbol table into `SymbolWidth::Huff12`, attaching `huff`
    /// and packing short body phrases into `u12_meta`/`u12_bytes` if the source was `U8`.
    #[must_use]
    pub(crate) fn to_huff12(&self, huff: Huff12Tables) -> Self {
        let total = usize::from(self.symbol_count());
        assert_eq!(
            huff.code_lens().len(),
            total,
            "Huff12 code_lens length must equal total symbol count"
        );
        let (u12_meta, u12_bytes, u12_body_bytes) = match self.width {
            SymbolWidth::U8 => {
                let capacity = symbol_table_capacity(SymbolWidth::Huff12, total);
                pack_u12_from_table16(
                    capacity,
                    usize::from(self.short_body_count),
                    &self.lens_pad,
                    &self.table16,
                )
            }
            SymbolWidth::U12 | SymbolWidth::Huff12 => (
                self.u12_meta.clone(),
                self.u12_bytes.clone(),
                self.u12_body_bytes,
            ),
        };
        Self {
            width: SymbolWidth::Huff12,
            lens_pad: Vec::new(),
            table16: Vec::new(),
            u12_meta,
            u12_bytes,
            u12_body_bytes,
            short_body_count: self.short_body_count,
            body_count: self.body_count,
            prefix_count: self.prefix_count,
            long_offsets: self.long_offsets.clone(),
            long_bytes: self.long_bytes.clone(),
            len_max: self.len_max,
            present_bytes: OnceLock::new(),
            utf8_info: OnceLock::new(),
            huff: Some(huff),
        }
    }

    /// Borrow the `Huff12` tables, panicking if `self.width != SymbolWidth::Huff12`.
    #[inline(always)]
    #[must_use]
    pub(crate) fn huff_tables(&self) -> &Huff12Tables {
        self.huff
            .as_ref()
            .expect("SymbolWidth::Huff12 table always carries Huff12Tables")
    }

    /// Test helper: construct a body-only `SymbolTable` from `table16`/`lens_pad` for either width.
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
    /// `table16`/`lens_pad`, packing into `u12_meta`/`u12_bytes` when `width == SymbolWidth::U12`.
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
            SymbolWidth::U8 => Self::new_u8(
                lens_pad,
                table16,
                body_count,
                body_count,
                len_max,
                long_prefixes,
            ),
            SymbolWidth::U12 | SymbolWidth::Huff12 => {
                let (_, capacity) = validate_table_shape(
                    width,
                    body_count,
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
                Self::new_u12(
                    u12_meta,
                    u12_bytes,
                    u12_body_bytes,
                    (body_count, body_count),
                    len_max,
                    long_prefixes,
                )
            }
        }
    }

    /// Empty stub dictionary (zero heap allocation).
    #[must_use]
    pub(crate) fn empty() -> Self {
        Self::new_u8(Vec::new(), Vec::new(), 0, 0, 0, (Vec::new(), Vec::new()))
    }

    /// Symbol code width.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn width(&self) -> SymbolWidth {
        self.width
    }

    /// Number of active `17..=128 B` long interior body phrases (`short_body_count..body_count`).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn long_body_count(&self) -> usize {
        (self.body_count - self.short_body_count) as usize
    }

    /// Number of active body phrases (`0..body_count`, lengths `1..=128 B`).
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

    /// True iff this dictionary carries one or more `17..=128 B` long interior body phrases.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn has_long_body(&self) -> bool {
        self.short_body_count < self.body_count
    }

    /// True iff this dictionary carries one or more token-0 `LongPrefix` phrases.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn has_long_prefixes(&self) -> bool {
        self.prefix_count > 0
    }

    /// True iff this dictionary carries any `> 16 B` phrase (either long interior body phrases or
    /// token-0 `LongPrefix`es).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn has_long_phrases(&self) -> bool {
        self.short_body_count < self.body_count || self.prefix_count > 0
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
            SymbolWidth::U12 | SymbolWidth::Huff12 => self.u12_meta.len(),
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
        let short = usize::from(self.short_body_count);
        if symbol_index >= short {
            return self.long_phrase(symbol_index - short);
        }
        match self.width {
            SymbolWidth::U8 => {
                let len = usize::from(self.lens_pad[symbol_index]);
                &self.table16[symbol_index][..len]
            }
            SymbolWidth::U12 | SymbolWidth::Huff12 => {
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
        let short = usize::from(self.short_body_count);
        if symbol_index >= short {
            return self.long_phrase_len(symbol_index - short);
        }
        match self.width {
            SymbolWidth::U8 => usize::from(self.lens_pad[symbol_index]),
            SymbolWidth::U12 | SymbolWidth::Huff12 => {
                (self.u12_meta[symbol_index] >> U12_META_LEN_SHIFT) as usize
            }
        }
    }

    /// Borrow the exact byte slice for long phrase `long_index` (`code - short_body_count`),
    /// spanning long interior body phrases (`0..long_body_count`) followed by token-0 `LongPrefix`es
    /// (`long_body_count..long_body_count + prefix_count`).
    #[inline(always)]
    #[must_use]
    pub(crate) fn long_phrase(&self, long_index: usize) -> &[u8] {
        let start = self.long_offsets[long_index] as usize;
        let end = self.long_offsets[long_index + 1] as usize;
        &self.long_bytes[start..end]
    }

    /// Exact byte length of long phrase `long_index` (`code - short_body_count`).
    #[inline(always)]
    #[must_use]
    pub(crate) fn long_phrase_len(&self, long_index: usize) -> usize {
        (self.long_offsets[long_index + 1] - self.long_offsets[long_index]) as usize
    }

    /// Borrow the exact byte slice for `LongPrefix` `prefix_index` (`0..self.prefix_count`).
    #[inline(always)]
    #[must_use]
    pub(crate) fn long_prefix(&self, prefix_index: usize) -> &[u8] {
        self.long_phrase(self.long_body_count() + prefix_index)
    }

    /// Width-specialized exact byte length of any active symbol (`IS_U8` -> `U8`, `!IS_U8` -> `U12`),
    /// avoiding a per-token `match self.width` branch in hot `Delta16` NFA loops.
    #[inline(always)]
    #[must_use]
    pub(crate) fn any_phrase_len_width<const IS_U8: bool>(&self, symbol_index: usize) -> usize {
        let short = usize::from(self.short_body_count);
        if symbol_index < short {
            if IS_U8 {
                usize::from(self.lens_pad[symbol_index & 0xFF])
            } else {
                (self.u12_meta[symbol_index] >> U12_META_LEN_SHIFT) as usize
            }
        } else {
            self.long_phrase_len(symbol_index - short)
        }
    }

    /// True iff every byte across all active body and `LongPrefix` phrases is ASCII (`<= 0x7F`).
    ///
    /// Active `U8` entries zero-pad unused tail bytes in `table16`, and `U12` packs all active
    /// short phrases contiguously into `u12_bytes[..u12_body_bytes]`, so a single SIMD `is_ascii()`
    /// scan over short body bytes plus `long_bytes` is exact.
    #[inline]
    #[must_use]
    pub(crate) fn is_ascii(&self) -> bool {
        let body_ascii = if self.short_body_count == 0 {
            true
        } else {
            match self.width {
                SymbolWidth::U8 => self.table16[..usize::from(self.short_body_count)]
                    .as_flattened()
                    .is_ascii(),
                SymbolWidth::U12 | SymbolWidth::Huff12 => {
                    self.u12_bytes[..self.u12_body_bytes as usize].is_ascii()
                }
            }
        };
        body_ascii && self.long_bytes.is_ascii()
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
                if self.width == SymbolWidth::Huff12 {
                    return false;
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
            SymbolWidth::U12 | SymbolWidth::Huff12 => {
                let mut bits = Box::new([u64::MAX; 64]);
                let mut any_invalid = false;
                let huff_lens = self.huff.as_ref().map(Huff12Tables::code_lens);
                for code in 0..body {
                    if huff_lens.is_some_and(|l| l[code] == 0) {
                        continue;
                    }
                    if std::str::from_utf8(self.phrase(code)).is_ok() {
                        bits[code >> 6] &= !(1u64 << (code & 63));
                    } else {
                        any_invalid = true;
                    }
                }
                for pi in 0..prefix_count {
                    let code = body + pi;
                    if huff_lens.is_some_and(|l| l[code] == 0) {
                        continue;
                    }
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
                    usize::from(self.short_body_count),
                    &self.long_bytes,
                ),
                SymbolWidth::U12 | SymbolWidth::Huff12 => compute_present_bytes_flat(
                    &self.u12_bytes[..self.u12_body_bytes as usize],
                    &self.long_bytes,
                ),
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
