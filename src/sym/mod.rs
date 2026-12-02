//! Zero-Escape Triple-Width Phrase Engine (`Sym8` 1B/code, `Sym12` 1.5B/code, `Sym16Wide` 2B/code).
//!
//! Submodules:
//! - [`train`]: OptFSST-inspired multi-round trainer with thread-local zero-alloc workspace.
//! - [`encode`]: O(1) lossless 4-way cache-line Hash3 + L1d Short2 greedy & DP/Viterbi encoders.
//! - [`decode`]: Power-of-2 padded fixed-stride L1d SIMD decoders (`table16` / `table32`) & safe
//!   wire validation.
//! - [`nfa`]: Homomorphic compressed-symbol Shift-And NFA for exact compressed-domain `CONTAINS`.

mod decode;
mod encode;
mod nfa;
mod train;

use std::cmp::Ordering;

pub(crate) use encode::SymEncoder;
pub(crate) use nfa::NfaFilter;

use crate::config::CodecError;
use crate::wire::WireReader;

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

/// Maximum byte length of a single phrase in a dictionary.
pub(super) const MAX_PHRASE_LEN: u8 = 32;

/// Code width of the zero-escape symbol dictionary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SymWidth {
    /// 1-byte codes (`0..=255`), zero escapes.
    U8,
    /// 2-byte `u16` codes (`0..n_syms`, up to 4096), zero escapes.
    U16,
    /// Bit-packed `k`-bit codes, zero escapes. `k = 12` takes the fast 3B->2-code path; the
    /// trainer emits `9..=12` and the wire format accepts `1..=16`.
    BitPacked {
        /// Number of bits per symbol code.
        bit_width: u8,
    },
}

/// Zero-escape phrase dictionary with power-of-2 padded fixed-stride L1d decode tables
/// (`table16` / `table32`) eliminating both offset indirection and per-symbol bounds checks.
#[derive(Debug, Clone)]
pub(crate) struct SymDict {
    pub(crate) width: SymWidth,
    /// Flat contiguous phrase bytes (padded +32B for safe reads).
    pub(crate) bytes: Vec<u8>,
    /// Start offset in `bytes` for each code `0..n_syms`.
    pub(crate) offsets: Vec<u32>,
    /// Exact phrase lengths (`0..n_syms`).
    pub(crate) lens: Vec<u8>,
    /// Power-of-2 padded lengths (`256 | 512 | 1024 | 2048 | 4096`) for zero-bounds-check indexing.
    pub(crate) lens_pad: Vec<u8>,
    /// Power-of-2 padded 16B fixed-stride entries (populated when `max_len <= 16`).
    pub(crate) table16: Vec<[u8; 16]>,
    /// Power-of-2 padded 32B fixed-stride entries (populated when `max_len > 16`).
    pub(crate) table32: Vec<[u8; 32]>,
    /// Power-of-2 capacity mask (`255`, `511`, `1023`, `2047`, or `4095`).
    pub(crate) cap_mask: usize,
    /// Number of active symbols (`<= 256` for `U8`, `<= 4096` for `U12`/`U16`/`BitPacked`).
    pub(crate) n_syms: usize,
    /// Maximum phrase length present in this dictionary (`0` if empty, else `1..=32`).
    pub(crate) max_len: u8,
}

/// Pretrained column-level seed dictionary produced by [`WarehouseProfiler`](crate::WarehouseProfiler).
///
/// Sharing a single `SeedDictionary` across many 64 KB pages eliminates both per-page dictionary
/// training time and per-page dictionary storage overhead on the wire.
#[derive(Debug, Clone)]
pub struct SeedDictionary {
    pub(crate) dict: SymDict,
    pub(crate) encoder: SymEncoder,
}

impl SeedDictionary {
    /// Serialized wire footprint of the shared symbol dictionary in bytes.
    #[must_use]
    pub fn wire_bytes(&self) -> usize {
        self.dict.wire_bytes()
    }

    /// Number of symbols in this seed dictionary.
    #[must_use]
    pub const fn sym_count(&self) -> usize {
        self.dict.n_syms
    }

    /// Symbol code width selected for this seed dictionary.
    #[must_use]
    pub const fn sym_width(&self) -> SymWidth {
        self.dict.width
    }
}

/// One 16-byte hash slot inside a 64-byte 4-way cache-line bucket (`[HashSlot; 4]`).
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct HashSlot {
    /// Leading `min(len, 8)` bytes of the symbol (little-endian, high bytes zero).
    pub(super) word: u64,
    /// Offset in `bytes` (only read when `len > 8`).
    pub(super) off: u32,
    pub(super) code: u16,
    /// Exact phrase length (`0` = empty slot; `3..=32` = occupied).
    pub(super) len: u8,
    /// On `slots[3]`: `1` iff this bucket has lossless overflow entries in `ovf_span[bkt]`.
    pub(super) has_ovf: u8,
}

/// Choose a sampling stride coprime to `2, 3, 5` so periodic multi-format columns never alias.
#[inline]
#[must_use]
pub(crate) fn coprime_stride(raw_stride: usize) -> usize {
    if raw_stride <= 1 {
        return 1;
    }
    let mut s = raw_stride | 1;
    while s.is_multiple_of(3) || s.is_multiple_of(5) {
        s += 2;
    }
    s
}

#[inline(always)]
pub(super) fn hash3_bucket(w3: u32, shift: u32, mask: usize) -> usize {
    ((w3.wrapping_mul(0x9E37_79B1) >> shift) as usize) & mask
}

#[inline(always)]
pub(super) fn read_le_prefix8(slice: &[u8]) -> u64 {
    if slice.len() >= 8 {
        u64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ])
    } else {
        let mut buf = [0u8; 8];
        buf[..slice.len()].copy_from_slice(slice);
        u64::from_le_bytes(buf)
    }
}

pub(super) type PaddedTables = (Vec<u8>, Vec<[u8; 16]>, Vec<[u8; 32]>, usize);

pub(super) fn build_padded_tables(
    bytes: &[u8],
    offsets: &[u32],
    lens: &[u8],
    max_len: u8,
) -> PaddedTables {
    let n_syms = lens.len();
    let cap = if n_syms <= 256 {
        256
    } else if n_syms <= 512 {
        512
    } else if n_syms <= 1024 {
        1024
    } else if n_syms <= 2048 {
        2048
    } else {
        MAX_SYMS
    };
    let mut lens_pad = vec![0u8; cap];
    lens_pad[..n_syms].copy_from_slice(lens);
    if max_len <= 16 {
        let mut t16 = vec![[0u8; 16]; cap];
        for i in 0..n_syms {
            let off = offsets[i] as usize;
            let l = usize::from(lens[i]);
            t16[i][..l].copy_from_slice(&bytes[off..off + l]);
        }
        (lens_pad, t16, Vec::new(), cap - 1)
    } else {
        let mut t32 = vec![[0u8; 32]; cap];
        for i in 0..n_syms {
            let off = offsets[i] as usize;
            let l = usize::from(lens[i]);
            t32[i][..l].copy_from_slice(&bytes[off..off + l]);
        }
        (lens_pad, Vec::new(), t32, cap - 1)
    }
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
            table32: Vec::new(),
            cap_mask: 255,
            n_syms: 0,
            max_len: 0,
        }
    }

    /// True if this dictionary uses 16-byte fixed-stride entries (`max_len <= 16`).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn is_stride16(&self) -> bool {
        self.max_len <= 16
    }

    /// True if `decode_ra_slice` is self-delimited by compressed length (never needs `rlen`).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn ra_self_delimited(&self) -> bool {
        matches!(
            self.width,
            SymWidth::U8 | SymWidth::U16 | SymWidth::BitPacked { bit_width: 12 }
        )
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
        if self.n_syms == 0 {
            return 2;
        }
        let raw_len = self.bytes.len().saturating_sub(32);
        4 + self.n_syms + raw_len
    }

    /// Serialize dictionary into `out`.
    pub(crate) fn write_wire(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(self.n_syms as u16).to_le_bytes());
        if self.n_syms == 0 {
            return;
        }
        let wtag = match self.width {
            SymWidth::U8 => 0u8,
            SymWidth::U16 => 1u8,
            SymWidth::BitPacked { bit_width } => 2u8 | (bit_width << 2),
        };
        out.push(wtag);
        out.push(self.max_len);
        out.extend_from_slice(&self.lens[..self.n_syms]);
        let raw_len = self.bytes.len().saturating_sub(32);
        out.extend_from_slice(&self.bytes[..raw_len]);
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
                detail: "symbol dictionary max_len out of 1..=32 range",
            });
        }
        let width = match wtag & 3 {
            0 => {
                if (wtag >> 2) != 0 {
                    return Err(CodecError::InvalidTag {
                        field: "SymWidth",
                        tag: wtag,
                    });
                }
                if n_syms > 256 {
                    return Err(CodecError::CorruptBlock {
                        detail: "SymWidth::U8 dictionary exceeds 256 symbols",
                    });
                }
                SymWidth::U8
            }
            1 => {
                if (wtag >> 2) != 0 {
                    return Err(CodecError::InvalidTag {
                        field: "SymWidth",
                        tag: wtag,
                    });
                }
                SymWidth::U16
            }
            2 => {
                let bit_width = wtag >> 2;
                if bit_width == 0 || bit_width > 16 {
                    return Err(CodecError::CorruptBlock {
                        detail: "SymWidth::BitPacked bit_width out of 1..=16 range",
                    });
                }
                if n_syms > (1usize << bit_width) {
                    return Err(CodecError::CorruptBlock {
                        detail: "symbol count exceeds BitPacked code space",
                    });
                }
                SymWidth::BitPacked { bit_width }
            }
            _ => {
                return Err(CodecError::InvalidTag {
                    field: "SymWidth",
                    tag: wtag,
                });
            }
        };

        let raw_lens = reader.read_bytes(n_syms)?;
        let lens = raw_lens.to_vec();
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

        let (lens_pad, table16, table32, cap_mask) =
            build_padded_tables(&bytes, &offsets, &lens, max_len);
        Ok(Self {
            width,
            bytes,
            offsets,
            lens,
            lens_pad,
            table16,
            table32,
            cap_mask,
            n_syms,
            max_len,
        })
    }

    /// Build 1-byte per-symbol state table for O(1) first-token `filter_starts_with(prefix)`:
    /// `0 = definite reject`, `1 = definite accept`, `2 = check remaining tokens`.
    #[must_use]
    pub(crate) fn build_prefix_state_table(&self, prefix: &[u8]) -> Vec<u8> {
        let cap = self.cap_mask + 1;
        let mut st = vec![0u8; cap];
        for (s, slot) in st.iter_mut().enumerate().take(self.n_syms) {
            let phrase = self.phrase(s);
            let c = phrase.len().min(prefix.len());
            *slot = if phrase[..c] != prefix[..c] {
                0
            } else if phrase.len() >= prefix.len() {
                1
            } else {
                2
            };
        }
        st
    }

    /// Build 1-byte per-symbol state table for O(1) first-token `filter_lt(bound)`:
    /// `0 = definite reject (>=)`, `1 = definite accept (<)`, `2 = tie (check remaining tokens)`.
    #[must_use]
    pub(crate) fn build_lt_state_table(&self, bound: &[u8]) -> Vec<u8> {
        let cap = self.cap_mask + 1;
        let mut st = vec![0u8; cap];
        for (s, slot) in st.iter_mut().enumerate().take(self.n_syms) {
            let phrase = self.phrase(s);
            let c = phrase.len().min(bound.len());
            *slot = match phrase[..c].cmp(&bound[..c]) {
                Ordering::Less => 1,
                Ordering::Greater => 0,
                Ordering::Equal => u8::from(phrase.len() < bound.len()) * 2,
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

        // symbol length = 0 (would cause infinite loop in BitPacked decode)
        let mut r = WireReader::new(&[1, 0, 0, 8, 0]);
        assert!(matches!(
            SymDict::read_wire(&mut r),
            Err(CodecError::CorruptBlock { .. })
        ));

        // invalid wtag = 3
        let mut r = WireReader::new(&[1, 0, 3, 8, 1, b'a']);
        assert!(matches!(
            SymDict::read_wire(&mut r),
            Err(CodecError::InvalidTag { tag: 3, .. })
        ));

        // BitPacked bit_width = 0
        let mut r = WireReader::new(&[1, 0, 2, 8, 1, b'a']);
        assert!(matches!(
            SymDict::read_wire(&mut r),
            Err(CodecError::CorruptBlock { .. })
        ));
    }
}
