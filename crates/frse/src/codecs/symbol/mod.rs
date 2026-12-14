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
pub(crate) mod query;
mod train;
mod wire;

use std::sync::OnceLock;

pub(crate) use encode::SymbolEncoder;
pub(crate) use query::{
    NeedleHeads, Verdict, symbol_early_exit_compare, symbol_early_exit_compare_lcp,
    symbol_early_exit_ends_with, symbol_early_exit_ends_with_ignore_ascii_case,
    symbol_early_exit_eq, symbol_early_exit_eq_ignore_ascii_case, symbol_early_exit_starts_with,
    symbol_early_exit_starts_with_ignore_ascii_case,
};
pub(crate) use train::{EncodeScratch, SymbolProbeResult};

use crate::config::{CodecConfig, DECODE_BUFFER_PADDING};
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
pub(super) const SYMBOLS_MAX: usize = *CodecConfig::SYMBOLS_MAX_RANGE.end() as usize;

/// Maximum byte length of a single phrase (`16` bytes -> single 128-bit `u8x16` load/store).
pub(crate) const PHRASE_LEN_MAX: u8 = 16;

const _: () = assert!(SYMBOLS_MAX == (1usize << 12));
const _: () = assert!(SYMBOLS_MAX.is_power_of_two());
const _: () = assert!(PHRASE_LEN_MAX as usize == 16);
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
/// indexing.
///
/// Fields are private: every table is built by [`SymbolTable::new`], which asserts the shape
/// invariants the decode tables rely on.
#[derive(Debug)]
pub(crate) struct SymbolTable {
    width: SymbolWidth,
    /// Power-of-two padded phrase lengths (`0` when empty) for zero-bounds-check lookup.
    lens_pad: Vec<u8>,
    /// Power-of-two padded 16B-stride phrase entries (`0` when empty).
    table16: Vec<[u8; 16]>,
    /// Number of active symbols (`<= 256` for `U8`, `<= SYMBOLS_MAX` for `U12`).
    symbol_count: u16,
    /// Maximum phrase length present in this dictionary (`0` if empty, else `1..=16`).
    len_max: u8,
    /// Lazily computed 256-bit presence bitmask of every byte occurring in at least one active
    /// phrase.
    present_bytes: OnceLock<[u64; 4]>,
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
            symbol_count: self.symbol_count,
            len_max: self.len_max,
            present_bytes,
        }
    }
}

impl PartialEq for SymbolTable {
    fn eq(&self, other: &Self) -> bool {
        self.width == other.width
            && self.symbol_count == other.symbol_count
            && self.len_max == other.len_max
            && self.lens_pad == other.lens_pad
            && self.table16 == other.table16
    }
}

impl Eq for SymbolTable {}

/// Borrowed compressed symbol token stream paired with its [`SymbolTable`] and per-row token
/// Byte offset of `U12` token `token_index` in a packed payload (12 bits per token).
///
/// Floor division on purpose: an odd token starts at the high nibble of the byte this returns.
#[inline(always)]
pub(super) const fn u12_byte_offset(token_index: usize) -> usize {
    token_index * 3 / 2
}

impl SymbolTable {
    /// The one constructor. Asserts the O(1) shape invariants: at most `SYMBOLS_MAX` symbols
    /// (256 for `U8`), both tables padded to the width's capacity tier, and `len_max` in
    /// `1..=16` exactly when the table is non-empty.
    ///
    /// The per-phrase rules (no empty phrase, `len_max` equals the real maximum) cost a scan of
    /// the table: the wire reader already rejects violations with typed errors, and the trainer
    /// asserts them via `assert_wire_rules`, so they are not repeated here.
    #[must_use]
    pub(crate) fn new(
        width: SymbolWidth,
        lens_pad: Vec<u8>,
        table16: Vec<[u8; 16]>,
        symbol_count: u16,
        len_max: u8,
    ) -> Self {
        let count = usize::from(symbol_count);
        assert!(
            count <= SYMBOLS_MAX,
            "a symbol table holds at most SYMBOLS_MAX phrases"
        );
        if width == SymbolWidth::U8 {
            assert!(count <= 256, "U8 symbol codes are one byte");
        }
        let capacity = symbol_table_capacity(width, count);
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
            count == 0,
            len_max == 0,
            "len_max is 0 exactly when the table is empty"
        );
        Self {
            width,
            lens_pad,
            table16,
            symbol_count,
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

    /// Number of active symbols.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn symbol_count(&self) -> u16 {
        self.symbol_count
    }

    /// True iff this dictionary contains at least one multi-byte phrase (`len_max > 1`).
    ///
    /// An empty (`len_max == 0`) or single-byte-only (`len_max == 1`) dictionary can never shrink
    /// raw bytes, so callers can skip symbol encoding immediately.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn has_multi_byte_phrases(&self) -> bool {
        self.len_max > 1
    }

    /// Allocated padded table capacity (`0` if empty, `256` for `U8`, or a power-of-two tier
    /// in `{16, 64, 256, 512, 1024, 2048, 4096}` for `U12`).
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

    /// Borrow the exact byte slice for symbol `symbol_index` (`symbol_index < self.symbol_count`).
    /// `usize`: a per-value helper whose argument only indexes the decode tables.
    #[inline(always)]
    #[must_use]
    pub(crate) fn phrase(&self, symbol_index: usize) -> &[u8] {
        let len = usize::from(self.lens_pad[symbol_index]);
        &self.table16[symbol_index][..len]
    }

    /// Exact byte length of symbol `symbol_index` (`symbol_index < self.symbol_count`) without
    /// slicing into `table16`.
    #[inline(always)]
    #[must_use]
    pub(crate) fn phrase_len(&self, symbol_index: usize) -> usize {
        usize::from(self.lens_pad[symbol_index])
    }

    /// True iff every byte across all active phrases in this dictionary is ASCII (`<= 0x7F`).
    ///
    /// Active entries zero-pad unused tail bytes in `table16`, so a single contiguous SIMD
    /// `is_ascii()` scan over `table16[..symbol_count]` is exact.
    #[inline]
    #[must_use]
    pub(crate) fn is_ascii(&self) -> bool {
        self.table16[..usize::from(self.symbol_count)]
            .as_flattened()
            .is_ascii()
    }

    /// Alias for [`Self::is_ascii`]: true iff every byte in every active phrase is ASCII.
    #[inline]
    #[must_use]
    pub(crate) fn all_phrases_ascii(&self) -> bool {
        self.is_ascii()
    }

    /// Build a 4096-bit stack bitset where bit `code` is `1` iff active phrase `code` contains
    /// any non-ASCII byte (`> 0x7F`).
    #[must_use]
    pub(crate) fn non_ascii_symbol_bitset(&self) -> [u64; 64] {
        let mut bits = [0u64; 64];
        let count = usize::from(self.symbol_count);
        for (code, entry) in self.table16[..count].iter().enumerate() {
            if !entry.is_ascii() {
                bits[code >> 6] |= 1u64 << (code & 63);
            }
        }
        bits
    }

    /// Lazily computed 256-bit presence bitmask of every byte appearing in at least one active
    /// phrase of this dictionary.
    #[inline]
    #[must_use]
    pub(crate) fn present_bytes(&self) -> &[u64; 4] {
        self.present_bytes.get_or_init(|| {
            compute_present_bytes(
                &self.table16,
                &self.lens_pad,
                usize::from(self.symbol_count),
            )
        })
    }

    /// True iff `present_bytes` has already been materialized.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn has_present_bytes(&self) -> bool {
        self.present_bytes.get().is_some()
    }

    /// True iff every byte in `needle` appears in at least one phrase of this dictionary.
    #[inline]
    #[must_use]
    pub(crate) fn might_contain_bytes(&self, needle: &[u8]) -> bool {
        if needle.is_empty() {
            return true;
        }
        let present = self.present_bytes();
        needle
            .iter()
            .all(|&byte| (present[usize::from(byte >> 6)] & (1u64 << (byte & 63))) != 0)
    }

    /// True iff every byte in `needle` has a case-equivalent byte (either ASCII case for ASCII
    /// letters, exact for all other bytes) in at least one phrase of this dictionary.
    #[inline]
    #[must_use]
    pub(crate) fn might_contain_bytes_ignore_ascii_case(&self, needle: &[u8]) -> bool {
        if needle.is_empty() {
            return true;
        }
        let present = self.present_bytes();
        needle.iter().all(|&byte| {
            if byte.is_ascii_alphabetic() {
                let lower = byte | 0x20;
                let upper = byte & !0x20;
                // Both `A..=Z` (`0x41..=0x5A`) and `a..=z` (`0x61..=0x7A`) live in word 1.
                (present[1] & ((1u64 << (lower & 63)) | (1u64 << (upper & 63)))) != 0
            } else {
                (present[usize::from(byte >> 6)] & (1u64 << (byte & 63))) != 0
            }
        })
    }
}

fn compute_present_bytes(table16: &[[u8; 16]], lens_pad: &[u8], count: usize) -> [u64; 4] {
    let mut present_bytes = [0u64; 4];
    for (phrase, &phrase_len) in table16[..count].iter().zip(&lens_pad[..count]) {
        for &byte in &phrase[..usize::from(phrase_len)] {
            present_bytes[usize::from(byte >> 6)] |= 1u64 << (byte & 63);
        }
    }
    present_bytes
}
