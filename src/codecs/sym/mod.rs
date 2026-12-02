//! Zero-escape dual-width phrase symbol engine (`U8` 1B/code and `U12` 1.5B/code, 16-byte SIMD
//! phrases) plus reusable column-level [`SeedDictionary`].
//!
//! Submodules:
//! - [`index`]: Shared lossless 4-way cache-line `Hash3` (+ overflow) and `Short2` phrase matcher.
//! - [`train`]: Multi-round conflict-aware pair-merge dictionary trainer and unified scratch.
//! - [`encode`]: Greedy zero-escape `U8` / `U12` single-slice and uniform batch encoders.
//! - [`decode`]: Fixed-size 16B-stride `fearless_simd` and `O(1)` random-access decoders.
//! - [`wire`]: `SymDict` / `SeedDictionary` serialization, deserialization, and stream validation.
//! - [`query`]: First-token verdicts, early-exit token predicates, and Shift-And NFA `CONTAINS`.

mod decode;
mod encode;
mod index;
pub(crate) mod query;
mod train;
mod wire;

use std::sync::{Arc, OnceLock};

pub(crate) use encode::SymEncoder;
pub(crate) use query::{
    Verdict, filter_contains_direct_sym, filter_contains_direct_sym_ignore_ascii_case,
    scan_sym_verdicts, sym_early_exit_cmp, sym_early_exit_ends_with,
    sym_early_exit_ends_with_ignore_ascii_case, sym_early_exit_eq,
    sym_early_exit_eq_ignore_ascii_case, sym_early_exit_starts_with,
    sym_early_exit_starts_with_ignore_ascii_case, sym_u12_tokens_eq,
};
pub(crate) use train::{SymScratchSlot, release_sym_thread_scratch};

use crate::config::CodecConfig;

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

/// Maximum number of symbols supported in a single dictionary (`2^12`).
pub(super) const MAX_SYMS: usize = 4096;

/// Maximum byte length of a single phrase (`16` bytes -> single 128-bit `u8x16` load/store).
pub(super) const MAX_PHRASE_LEN: u8 = 16;

/// Code width of the zero-escape symbol dictionary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SymWidth {
    /// 1-byte codes (`0..=255`), zero escapes.
    U8,
    /// Packed 12-bit codes (`0..4096`, 3 bytes per 2 codes), zero escapes.
    U12,
}

/// Zero-escape phrase dictionary with fixed-size 16B-stride L1d decode tables (`256` for `U8`,
/// `4096` for `U12`) enabling zero-bounds-check safe-Rust indexing.
#[derive(Debug, Clone)]
pub(crate) struct SymDict {
    pub(crate) width: SymWidth,
    /// Fixed-width padded lengths (`256` for `U8`, `4096` for `U12`) for zero-bounds-check lookup.
    pub(crate) lens_pad: Vec<u8>,
    /// Fixed-width padded 16B-stride phrase entries (`256` for `U8`, `4096` for `U12`).
    pub(crate) table16: Vec<[u8; 16]>,
    /// Number of active symbols (`<= 256` for `U8`, `<= 4096` for `U12`).
    pub(crate) n_syms: usize,
    /// Maximum phrase length present in this dictionary (`0` if empty, else `1..=16`).
    pub(crate) max_len: u8,
}

/// Pretrained column-level seed dictionary shared across many blocks or 64 KB storage pages.
///
/// Sharing a single `SeedDictionary` eliminates both per-page dictionary training time and
/// per-page dictionary storage overhead on the wire. Each block encoded with an external seed
/// records its 128-bit [`fingerprint`](Self::fingerprint) so mismatched seeds fail fast with
/// [`CodecError::SeedMismatch`](crate::CodecError::SeedMismatch).
///
/// Dictionaries trained with [`SymWidth::U12`] include fallback entries for all 256 single-byte
/// values (`0..=255`) so unseen bytes on future pages never trigger per-page fallback training.
/// On [`from_bytes`](Self::from_bytes), the encoder lookup table is constructed lazily on first
/// encode so read-only query/decode paths pay zero encoder memory or CPU.
#[derive(Debug, Clone)]
pub struct SeedDictionary {
    pub(crate) dict: Arc<SymDict>,
    pub(super) encoder: Arc<OnceLock<SymEncoder>>,
    pub(super) fingerprint: u128,
}

impl SeedDictionary {
    /// Train a reusable column-level seed dictionary from representative sample rows.
    #[must_use]
    pub fn train(sample_rows: &[&[u8]], config: &CodecConfig) -> Self {
        let (dict, encoder) = SymDict::train_seed(sample_rows, config);
        let fingerprint = dict.fingerprint();
        Self {
            dict,
            encoder: Arc::new(OnceLock::from(encoder)),
            fingerprint,
        }
    }

    /// Borrow (or lazily construct on first encode) the greedy encoder for this seed dictionary.
    #[inline]
    #[must_use]
    pub(crate) fn encoder(&self) -> &SymEncoder {
        self.encoder
            .get_or_init(|| SymEncoder::from_dict(Arc::clone(&self.dict)))
    }

    /// Number of symbols in this seed dictionary.
    #[must_use]
    pub fn sym_count(&self) -> usize {
        self.dict.n_syms
    }

    /// Symbol code width selected for this seed dictionary.
    #[must_use]
    pub fn sym_width(&self) -> SymWidth {
        self.dict.width
    }

    /// Deterministic 128-bit SipHash-2-4 fingerprint of the canonical dictionary wire bytes.
    #[must_use]
    pub const fn fingerprint(&self) -> u128 {
        self.fingerprint
    }
}

impl SymDict {
    /// Empty stub dictionary.
    #[must_use]
    pub(crate) fn empty() -> Self {
        Self {
            width: SymWidth::U8,
            lens_pad: vec![0u8; 256],
            table16: vec![[0u8; 16]; 256],
            n_syms: 0,
            max_len: 0,
        }
    }

    /// Fixed table capacity for this dictionary's code width (`256` for `U8`, `4096` for `U12`).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn table_cap(&self) -> usize {
        match self.width {
            SymWidth::U8 => 256,
            SymWidth::U12 => MAX_SYMS,
        }
    }

    /// Packed payload byte length for `total_tokens` continuous symbols (overflow-safe on 32-bit).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn payload_byte_len(&self, total_tokens: usize) -> usize {
        match self.width {
            SymWidth::U8 => total_tokens,
            SymWidth::U12 => ((total_tokens as u64) * 3).div_ceil(2) as usize,
        }
    }

    /// Tight `O(1)` upper bound on the number of raw bytes a compressed payload of `comp_len` bytes
    /// can expand to under this dictionary.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn max_decoded_bytes(&self, comp_len: usize) -> u64 {
        let max_tokens = match self.width {
            SymWidth::U8 => comp_len as u64,
            SymWidth::U12 => ((comp_len as u64) * 2) / 3,
        };
        max_tokens.saturating_mul(self.max_len as u64)
    }

    /// Fixed 256-entry padded decode tables for zero-bounds-check `U8` lookup.
    #[inline(always)]
    #[must_use]
    pub(crate) fn tables_u8(&self) -> (&[[u8; 16]; 256], &[u8; 256]) {
        let Some(tbl) = self.table16.first_chunk::<256>() else {
            unreachable!("table16 is always padded to >= 256 entries");
        };
        let Some(lens) = self.lens_pad.first_chunk::<256>() else {
            unreachable!("lens_pad is always padded to >= 256 entries");
        };
        (tbl, lens)
    }

    /// Fixed 4096-entry padded decode tables for zero-bounds-check `U12` lookup.
    #[inline(always)]
    #[must_use]
    pub(crate) fn tables_u12(&self) -> (&[[u8; 16]; MAX_SYMS], &[u8; MAX_SYMS]) {
        let Some(tbl) = self.table16.first_chunk::<MAX_SYMS>() else {
            unreachable!("U12 table16 is always padded to 4096 entries");
        };
        let Some(lens) = self.lens_pad.first_chunk::<MAX_SYMS>() else {
            unreachable!("U12 lens_pad is always padded to 4096 entries");
        };
        (tbl, lens)
    }

    /// Borrow the exact byte slice for symbol `idx` (`idx < self.n_syms`).
    #[inline(always)]
    #[must_use]
    pub(crate) fn phrase(&self, idx: usize) -> &[u8] {
        let len = usize::from(self.lens_pad[idx]);
        &self.table16[idx][..len]
    }
}
