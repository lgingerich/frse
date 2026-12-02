//! Zero-Escape Dual-Width Phrase Engine (`U8` 1B/code and `U12` 1.5B/code, 16-byte SIMD phrases).
//!
//! Submodules:
//! - [`index`]: Shared lossless 4-way cache-line `Hash3` (+ overflow) + `Short2` phrase matcher.
//! - [`train`]: Multi-round conflict-aware pair-merge trainer with thread-local zero-alloc workspace.
//! - [`encode`]: Greedy zero-escape `U8` / `U12` encoder + batch uniform encoder.
//! - [`decode`]: Fixed-size 16B-stride `fearless_simd` decoders & wire validation.
//! - [`nfa`]: Homomorphic compressed-symbol Shift-And NFA for exact compressed-domain `CONTAINS`.

mod decode;
mod encode;
mod index;
mod nfa;
mod train;

use std::cmp::Ordering;
use std::sync::Arc;

pub(crate) use decode::{read_u12_token, unpack_u12_pair};
pub(crate) use encode::SymEncoder;
pub(crate) use nfa::NfaFilter;

use crate::bytes::fnv1a_64;
use crate::config::{CodecConfig, CodecError};
use crate::wire::{CountingSink, WireReader, WireSink};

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

const SEED_MAGIC: &[u8; 4] = b"FSD1";

/// Code width of the zero-escape symbol dictionary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SymWidth {
    /// 1-byte codes (`0..=255`), zero escapes.
    U8,
    /// Packed 12-bit codes (`0..4096`, 3 bytes per 2 codes), zero escapes.
    U12,
}

/// Three-way first-token verdict for O(1) compressed-domain prefix and range filtering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Verdict {
    Reject = 0,
    Accept = 1,
    Undecided = 2,
}

/// Zero-escape phrase dictionary with fixed-size 16B-stride L1d decode tables (`256` for `U8`,
/// `4096` for `U12`) enabling zero-bounds-check safe-Rust indexing.
#[derive(Debug, Clone)]
pub(crate) struct SymDict {
    pub(crate) width: SymWidth,
    /// Flat contiguous phrase bytes (padded +32B for safe unaligned reads).
    pub(crate) bytes: Vec<u8>,
    /// Start offset in `bytes` for each code `0..n_syms`.
    pub(crate) offsets: Vec<u32>,
    /// Exact phrase lengths (`0..n_syms`, each in `1..=16`).
    pub(crate) lens: Vec<u8>,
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
/// records its 64-bit [`fingerprint`](Self::fingerprint) so mismatched seeds fail fast with
/// [`CodecError::SeedMismatch`].
#[derive(Debug, Clone)]
pub struct SeedDictionary {
    pub(crate) dict: Arc<SymDict>,
    pub(crate) encoder: Arc<SymEncoder>,
    fingerprint: u64,
}

impl SeedDictionary {
    /// Train a reusable column-level seed dictionary from representative sample rows.
    #[must_use]
    pub fn train(sample_rows: &[&[u8]], config: &CodecConfig) -> Self {
        let (dict, encoder) = SymDict::train(sample_rows, config);
        let fingerprint = dict.fingerprint();
        Self {
            dict: Arc::new(dict),
            encoder: Arc::new(encoder),
            fingerprint,
        }
    }

    /// Serialize this seed dictionary into a self-describing byte stream.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.compressed_bytes());
        self.write_wire(&mut out);
        out
    }

    /// Deserialize and validate a seed dictionary from bytes produced by [`Self::to_bytes`].
    ///
    /// # Errors
    /// Returns [`CodecError`] on invalid magic, truncated data, corrupt symbol tables, or
    /// unexpected trailing bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CodecError> {
        if bytes.len() < 4 || &bytes[..4] != SEED_MAGIC {
            return Err(CodecError::InvalidHeader);
        }
        let mut reader = WireReader::new(bytes);
        let _magic = reader.read_array::<4>()?;
        let dict = SymDict::read_wire(&mut reader)?;
        reader.finish()?;
        let fingerprint = dict.fingerprint();
        let encoder = SymEncoder::from_dict(&dict);
        Ok(Self {
            dict: Arc::new(dict),
            encoder: Arc::new(encoder),
            fingerprint,
        })
    }

    fn write_wire(&self, out: &mut impl WireSink) {
        out.extend_bytes(SEED_MAGIC);
        self.dict.write_wire(out);
    }

    /// Exact serialized byte length of [`Self::to_bytes`].
    #[must_use]
    pub fn compressed_bytes(&self) -> usize {
        let mut sink = CountingSink::default();
        self.write_wire(&mut sink);
        sink.0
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

    /// 64-bit FNV-1a fingerprint of the serialized dictionary bytes.
    #[must_use]
    pub const fn fingerprint(&self) -> u64 {
        self.fingerprint
    }
}

pub(super) fn build_padded_tables(
    width: SymWidth,
    bytes: &[u8],
    offsets: &[u32],
    lens: &[u8],
) -> (Vec<u8>, Vec<[u8; 16]>) {
    let n_syms = lens.len();
    let cap = match width {
        SymWidth::U8 => 256,
        SymWidth::U12 => MAX_SYMS,
    };
    let mut lens_pad = vec![0u8; cap];
    lens_pad[..n_syms].copy_from_slice(lens);
    let mut table16 = vec![[0u8; 16]; cap];
    for i in 0..n_syms {
        let off = offsets[i] as usize;
        let l = usize::from(lens[i]);
        table16[i][..l].copy_from_slice(&bytes[off..off + l]);
    }
    (lens_pad, table16)
}

impl SymDict {
    /// Empty stub dictionary.
    #[must_use]
    pub(crate) fn empty() -> Self {
        Self {
            width: SymWidth::U8,
            bytes: vec![0u8; 32],
            offsets: Vec::new(),
            lens: Vec::new(),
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

    /// Packed payload byte length for `total_tokens` continuous symbols.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn payload_byte_len(&self, total_tokens: usize) -> usize {
        match self.width {
            SymWidth::U8 => total_tokens,
            SymWidth::U12 => (total_tokens * 3).div_ceil(2),
        }
    }

    /// Overflow-checked packed payload byte length for untrusted wire inputs.
    #[inline]
    pub(crate) fn checked_payload_byte_len(
        &self,
        total_tokens: usize,
    ) -> Result<usize, CodecError> {
        match self.width {
            SymWidth::U8 => Ok(total_tokens),
            SymWidth::U12 => {
                let bytes = (total_tokens as u64)
                    .checked_mul(3)
                    .map(|n| n.div_ceil(2))
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or(CodecError::CorruptBlock {
                        detail: "U12 symbol payload byte length overflow",
                    })?;
                Ok(bytes)
            }
        }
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
        let off = self.offsets[idx] as usize;
        let len = usize::from(self.lens[idx]);
        &self.bytes[off..off + len]
    }

    /// Exact serialized byte length of this dictionary on the wire.
    #[must_use]
    pub(crate) fn wire_bytes(&self) -> usize {
        let mut sink = CountingSink::default();
        self.write_wire(&mut sink);
        sink.0
    }

    /// Deterministic 64-bit FNV-1a fingerprint over the canonical wire representation.
    #[must_use]
    pub(crate) fn fingerprint(&self) -> u64 {
        let mut buf = Vec::with_capacity(self.wire_bytes());
        self.write_wire(&mut buf);
        fnv1a_64(&buf)
    }

    /// Serialize dictionary into `out`.
    pub(crate) fn write_wire(&self, out: &mut impl WireSink) {
        out.write_u16_le(self.n_syms as u16);
        if self.n_syms == 0 {
            return;
        }
        let wtag = match self.width {
            SymWidth::U8 => 0u8,
            SymWidth::U12 => 1u8,
        };
        out.push_byte(wtag);
        out.push_byte(self.max_len);
        out.extend_bytes(&self.lens[..self.n_syms]);
        let raw_len = self.bytes.len().saturating_sub(32);
        out.extend_bytes(&self.bytes[..raw_len]);
    }

    /// Deserialize and strictly validate a dictionary from `reader`.
    pub(crate) fn read_wire(reader: &mut WireReader<'_>) -> Result<Self, CodecError> {
        let n_syms = usize::from(reader.read_u16_le()?);
        if n_syms == 0 {
            return Ok(Self::empty());
        }
        if n_syms > MAX_SYMS {
            return Err(CodecError::CorruptBlock {
                detail: "symbol dictionary exceeds 4096 entries",
            });
        }
        let wtag = reader.read_u8()?;
        let max_len = reader.read_u8()?;
        if max_len == 0 || max_len > MAX_PHRASE_LEN {
            return Err(CodecError::CorruptBlock {
                detail: "symbol dictionary max_len out of 1..=16 range",
            });
        }
        let width = match wtag {
            0 => {
                if n_syms > 256 {
                    return Err(CodecError::CorruptBlock {
                        detail: "SymWidth::U8 dictionary exceeds 256 symbols",
                    });
                }
                SymWidth::U8
            }
            1 => SymWidth::U12,
            other => {
                return Err(CodecError::InvalidTag {
                    field: "SymWidth",
                    tag: other,
                });
            }
        };

        let lens = reader.read_bytes(n_syms)?.to_vec();
        let mut offsets = Vec::with_capacity(n_syms);
        let mut total_bytes = 0usize;
        for &l in &lens {
            if l == 0 || l > max_len {
                return Err(CodecError::CorruptBlock {
                    detail: "symbol phrase length is zero or exceeds max_len",
                });
            }
            offsets.push(total_bytes as u32);
            total_bytes += usize::from(l);
        }

        let raw_bytes = reader.read_bytes(total_bytes)?;
        let mut bytes = Vec::with_capacity(total_bytes + 32);
        bytes.extend_from_slice(raw_bytes);
        bytes.resize(total_bytes + 32, 0);

        let (lens_pad, table16) = build_padded_tables(width, &bytes, &offsets, &lens);
        Ok(Self {
            width,
            bytes,
            offsets,
            lens,
            lens_pad,
            table16,
            n_syms,
            max_len,
        })
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_starts_with(prefix)`.
    #[must_use]
    pub(crate) fn build_prefix_verdicts(&self, prefix: &[u8]) -> Vec<Verdict> {
        let mut st = vec![Verdict::Reject; self.table_cap()];
        for (s, slot) in st.iter_mut().enumerate().take(self.n_syms) {
            let phrase = self.phrase(s);
            let c = phrase.len().min(prefix.len());
            *slot = if phrase[..c] != prefix[..c] {
                Verdict::Reject
            } else if phrase.len() >= prefix.len() {
                Verdict::Accept
            } else {
                Verdict::Undecided
            };
        }
        st
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_lt(bound)`.
    #[must_use]
    pub(crate) fn build_lt_verdicts(&self, bound: &[u8]) -> Vec<Verdict> {
        let mut st = vec![Verdict::Reject; self.table_cap()];
        for (s, slot) in st.iter_mut().enumerate().take(self.n_syms) {
            let phrase = self.phrase(s);
            let c = phrase.len().min(bound.len());
            *slot = match phrase[..c].cmp(&bound[..c]) {
                Ordering::Less => Verdict::Accept,
                Ordering::Greater => Verdict::Reject,
                Ordering::Equal => {
                    if phrase.len() < bound.len() {
                        Verdict::Undecided
                    } else {
                        Verdict::Reject
                    }
                }
            };
        }
        st
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_wire_rejects_malformed_dictionaries() {
        // n_syms = 4097 (> 4096)
        let mut buf = (4097u16).to_le_bytes().to_vec();
        buf.extend_from_slice(&[0, 1]);
        let mut r = WireReader::new(&buf);
        assert!(matches!(
            SymDict::read_wire(&mut r),
            Err(CodecError::CorruptBlock { .. })
        ));

        // max_len = 0 with n_syms = 1
        let mut r = WireReader::new(&[1, 0, 0, 0, 1, b'a']);
        assert!(matches!(
            SymDict::read_wire(&mut r),
            Err(CodecError::CorruptBlock { .. })
        ));

        // max_len = 17 (> 16)
        let mut r = WireReader::new(&[1, 0, 0, 17, 1, b'a']);
        assert!(matches!(
            SymDict::read_wire(&mut r),
            Err(CodecError::CorruptBlock { .. })
        ));

        // symbol length = 0
        let mut r = WireReader::new(&[1, 0, 0, 8, 0]);
        assert!(matches!(
            SymDict::read_wire(&mut r),
            Err(CodecError::CorruptBlock { .. })
        ));

        // invalid wtag = 2
        let mut r = WireReader::new(&[1, 0, 2, 8, 1, b'a']);
        assert!(matches!(
            SymDict::read_wire(&mut r),
            Err(CodecError::InvalidTag { tag: 2, .. })
        ));
    }

    #[test]
    fn seed_dictionary_wire_roundtrip_and_fingerprint() {
        let rows: Vec<&[u8]> = vec![
            b"https://example.com/api/v1/users/1001",
            b"https://example.com/api/v1/users/1002",
            b"https://example.com/api/v1/orders/2001",
            b"https://example.com/api/v1/orders/2002",
        ];
        let seed = SeedDictionary::train(&rows, &CodecConfig::default());
        let wire = seed.to_bytes();
        assert_eq!(wire.len(), seed.compressed_bytes());
        let restored = SeedDictionary::from_bytes(&wire).expect("seed roundtrip should succeed");
        assert_eq!(restored.fingerprint(), seed.fingerprint());
        assert_eq!(restored.sym_count(), seed.sym_count());
        assert_eq!(restored.sym_width(), seed.sym_width());
    }
}
