//! Unified `VectraCodec` and `VectraBlock` implementation.
//!
//! Splits responsibilities into four focused submodules:
//! - [`encode`]: Structural sampling, anchor frame selection, radix/dictionary training, and encoding.
//! - [`wire`]: Exact `VCT1` serialization and hardened, panic-free untrusted deserialization.
//! - [`decode`]: 4-quarter ILP `fearless_simd` sequential decoding and strict `O(1)` random access.
//! - [`query`]: Compressed-domain equality, prefix, range, hashing, and exact `CONTAINS` execution.

mod decode;
mod encode;
mod query;
mod wire;

use crate::config::{AblationFlags, CodecConfig, CodecError};
use crate::mini_block::MiniBlockIds;
use crate::radix::RadixModel;
use crate::sym::{SeedDictionary, SymDict, SymWidth};

pub(super) const WIRE_MAGIC: [u8; 4] = *b"VCT1";

/// Per-row residual representation tag (one 4-bit nibble per row on the wire, or a single byte
/// when every row shares the same mode).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidualMode {
    /// Zero-length residual (entire row represented by prefix or empty string).
    Empty = 0,
    /// Zero-escape phrase dictionary codes (`Sym8` / `Sym12` / `Sym16Wide` / `BitPacked`).
    Sym = 1,
    /// 4-bit nibble-packed 16-character alphabet.
    Nibble16 = 2,
    /// Fixed-length delimiter skeleton template + 4-bit nibble-packed variable positions.
    SkeletonNibble16 = 3,
    /// 6-bit packed 64-character alphabet.
    Radix64 = 4,
    /// Uncompressed literal bytes.
    Raw = 5,
}

impl TryFrom<u8> for ResidualMode {
    type Error = CodecError;

    #[inline]
    fn try_from(tag: u8) -> Result<Self, Self::Error> {
        match tag {
            0 => Ok(Self::Empty),
            1 => Ok(Self::Sym),
            2 => Ok(Self::Nibble16),
            3 => Ok(Self::SkeletonNibble16),
            4 => Ok(Self::Radix64),
            5 => Ok(Self::Raw),
            _ => Err(CodecError::InvalidTag {
                field: "ResidualMode",
                tag,
            }),
        }
    }
}

/// Unified 1-hop anchor frame mode (auto-selected per block; strictly `<= 1 hop` `O(1)` RA).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnchorMode {
    /// Whole-value dictionary (compressed anchor table + `O(1)` 64-row RLE/bit-packed IDs).
    WholeDict = 0,
    /// Stride-8 local anchors (every 8th row is an anchor; others share prefix + residual).
    Stride8Prefix = 1,
    /// Mined top frequent prefixes (unsorted URLs, JSON logs, UTF-8) + residual.
    MinedPrefix = 2,
    /// Direct residual coding (no prefix anchors).
    Direct = 3,
}

impl TryFrom<u8> for AnchorMode {
    type Error = CodecError;

    #[inline]
    fn try_from(tag: u8) -> Result<Self, Self::Error> {
        match tag {
            0 => Ok(Self::WholeDict),
            1 => Ok(Self::Stride8Prefix),
            2 => Ok(Self::MinedPrefix),
            3 => Ok(Self::Direct),
            _ => Err(CodecError::InvalidTag {
                field: "AnchorMode",
                tag,
            }),
        }
    }
}

/// Top-level configurable codec entry point.
///
/// `VectraCodec::default()` uses zero-config defaults (`CodecConfig::default()`).
#[derive(Debug, Clone, Copy, Default)]
pub struct VectraCodec {
    config: CodecConfig,
}

impl VectraCodec {
    /// Create a codec with explicit [`CodecConfig`].
    #[must_use]
    pub const fn with_config(config: CodecConfig) -> Self {
        Self { config }
    }

    /// Return the active [`CodecConfig`].
    #[must_use]
    pub const fn config(&self) -> CodecConfig {
        self.config
    }

    /// Encode a block of string rows using this codec's configuration.
    ///
    /// # Panics
    ///
    /// Panics if any row, or the block as a whole, exceeds `u32::MAX` bytes.
    #[must_use]
    pub fn encode(&self, rows: &[&[u8]]) -> VectraBlock {
        VectraBlock::encode_internal(rows, &self.config, None)
    }

    /// Encode a block using a pretrained column-level [`SeedDictionary`] from
    /// [`WarehouseProfiler`](crate::WarehouseProfiler).
    ///
    /// # Panics
    ///
    /// Panics if any row, or the block as a whole, exceeds `u32::MAX` bytes.
    #[must_use]
    pub fn encode_with_seed(&self, rows: &[&[u8]], seed: &SeedDictionary) -> VectraBlock {
        VectraBlock::encode_internal(rows, &self.config, Some(seed))
    }
}

/// A self-describing compressed columnar string block with strict `O(1)` random access
/// (`<= 1` anchor hop) and exact compressed-domain query execution.
///
/// # Panics
///
/// Every method taking a `row_id` (or `id_a` / `id_b`) panics if it is `>= self.num_rows()`.
#[derive(Debug, Clone)]
pub struct VectraBlock {
    /// Decode/query-time research toggles (`enable_ilp4`, `enable_compressed_queries`). Not
    /// serialized: blocks from [`VectraBlock::from_bytes`] always use the defaults.
    pub(super) ablations: AblationFlags,
    pub(super) anchor_mode: AnchorMode,
    pub(super) num_rows: usize,
    pub(super) total_raw_bytes: usize,
    /// `WholeDict` mode: `O(1)` 64-row mini-blocks of dictionary IDs.
    pub(super) whole_ids: Option<MiniBlockIds>,
    /// Materialized anchor table bytes (padded `+64B` for SIMD loads); compressed on wire.
    pub(super) anchor_data: Vec<u8>,
    pub(super) anchor_offsets: Vec<u32>,
    /// Precomputed anchor hashes (for `O(1)` `hash_row` in `WholeDict`).
    pub(super) anchor_hashes: Vec<u64>,
    /// Serialized anchor payload bytes stored verbatim on the wire.
    pub(super) anchor_wire_payload: Vec<u8>,
    pub(super) anchor_wire_compressed: bool,
    /// Per-row anchor ID (for `MinedPrefix`; `u8::MAX` = no prefix anchor).
    pub(super) row_anchor_id: Vec<u8>,
    /// Per-row prefix length (for `Stride8Prefix` and `MinedPrefix`).
    pub(super) row_prefix_len: Vec<u16>,
    /// Exact uncompressed byte lengths per row (strict `O(1)` `byte_len`).
    pub(super) row_lens: Vec<u32>,
    /// Precomputed output offsets (`num_rows + 1`) for 4-quarter ILP decoding.
    pub(super) row_out_offsets: Vec<u32>,
    /// Homogeneous residual mode (`Some(mode)` iff every row shares the same residual mode).
    pub(super) uniform_mode: Option<ResidualMode>,
    /// Per-row residual mode; empty when `uniform_mode.is_some()`.
    pub(super) row_modes: Vec<ResidualMode>,
    /// Residual payload offsets (`num_rows + 1`).
    pub(super) row_payload_offsets: Vec<u32>,
    /// Residual encoded payload bytes (padded `+32B` for SIMD loads).
    pub(super) payload: Vec<u8>,
    /// Zero-escape phrase dictionary (`Sym8` / `Sym12` / `Sym16Wide` / `BitPacked`).
    pub(super) sym_dict: SymDict,
    /// True iff `sym_dict` is supplied externally via a shared column [`SeedDictionary`].
    pub(super) uses_external_seed: bool,
    /// Discovered algebraic radix model (`Nibble16`, `Radix64`, `SkeletonNibble16`).
    pub(super) radix: RadixModel,
    /// Exact serialized wire byte count (`== self.to_bytes().len()`).
    pub(super) wire_bytes: usize,
}

impl VectraBlock {
    /// Exact total compressed bytes on the wire (`== self.to_bytes().len()`).
    #[inline]
    #[must_use]
    pub const fn compressed_bytes(&self) -> usize {
        self.wire_bytes
    }

    /// Number of rows stored in this block.
    #[inline]
    #[must_use]
    pub const fn num_rows(&self) -> usize {
        self.num_rows
    }

    /// Returns `true` if the block contains zero rows.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.num_rows == 0
    }

    /// Total uncompressed string payload size in bytes across all rows.
    #[inline]
    #[must_use]
    pub const fn total_raw_bytes(&self) -> usize {
        self.total_raw_bytes
    }

    /// Selected 1-hop anchor frame mode for this block.
    #[inline]
    #[must_use]
    pub const fn anchor_mode(&self) -> AnchorMode {
        self.anchor_mode
    }

    /// Homogeneous residual mode if all rows use the same mode, or `None` for mixed blocks.
    #[inline]
    #[must_use]
    pub const fn uniform_mode(&self) -> Option<ResidualMode> {
        self.uniform_mode
    }

    /// Code width of this block's phrase dictionary.
    #[inline]
    #[must_use]
    pub const fn sym_width(&self) -> SymWidth {
        self.sym_dict.width
    }

    /// Number of symbols in this block's phrase dictionary (`0` if unused).
    #[inline]
    #[must_use]
    pub const fn sym_count(&self) -> usize {
        self.sym_dict.n_syms
    }

    /// Returns `true` if this block omits its dictionary on the wire because it references a
    /// shared external [`SeedDictionary`].
    #[inline]
    #[must_use]
    pub const fn uses_external_seed(&self) -> bool {
        self.uses_external_seed
    }

    /// Maximum uncompressed row byte length in this block (useful for sizing scratch buffers).
    #[inline]
    #[must_use]
    pub fn max_row_len(&self) -> usize {
        self.row_lens.iter().copied().max().unwrap_or(0) as usize
    }

    #[inline(always)]
    pub(super) fn all_sym_or_empty(&self) -> bool {
        match self.uniform_mode {
            Some(ResidualMode::Sym | ResidualMode::Empty) => true,
            Some(_) => false,
            None => self
                .row_modes
                .iter()
                .all(|&m| matches!(m, ResidualMode::Sym | ResidualMode::Empty)),
        }
    }

    #[inline(always)]
    pub(super) fn row_mode(&self, row_id: usize) -> ResidualMode {
        if let Some(um) = self.uniform_mode {
            um
        } else {
            self.row_modes[row_id]
        }
    }

    #[inline(always)]
    pub(super) fn prefix_slice(&self, row_id: usize) -> Option<&[u8]> {
        match self.anchor_mode {
            AnchorMode::Stride8Prefix => {
                let plen = usize::from(self.row_prefix_len[row_id]);
                let a_off = self.anchor_offsets[row_id >> 3] as usize;
                Some(&self.anchor_data[a_off..a_off + plen])
            }
            AnchorMode::MinedPrefix => {
                let aid = self.row_anchor_id[row_id];
                if aid == u8::MAX {
                    None
                } else {
                    let plen = usize::from(self.row_prefix_len[row_id]);
                    let a_off = self.anchor_offsets[usize::from(aid)] as usize;
                    Some(&self.anchor_data[a_off..a_off + plen])
                }
            }
            AnchorMode::WholeDict | AnchorMode::Direct => None,
        }
    }
}

/// Fast 8-byte word-wise longest common prefix length.
#[inline]
pub(crate) fn lcp_len(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0usize;
    while i + 8 <= n {
        let wa = u64::from_le_bytes([
            a[i],
            a[i + 1],
            a[i + 2],
            a[i + 3],
            a[i + 4],
            a[i + 5],
            a[i + 6],
            a[i + 7],
        ]);
        let wb = u64::from_le_bytes([
            b[i],
            b[i + 1],
            b[i + 2],
            b[i + 3],
            b[i + 4],
            b[i + 5],
            b[i + 6],
            b[i + 7],
        ]);
        let x = wa ^ wb;
        if x != 0 {
            return i + (x.trailing_zeros() >> 3) as usize;
        }
        i += 8;
    }
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

#[inline]
pub(super) fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

#[inline]
pub(super) fn find_substring_pos(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    if needle.len() > haystack.len() {
        return None;
    }
    let first = needle[0];
    let last = haystack.len() - needle.len();
    let mut i = 0usize;
    while i <= last {
        if haystack[i] == first && haystack[i..i + needle.len()] == *needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
pub(super) fn slice_contains(haystack: &[u8], needle: &[u8]) -> bool {
    find_substring_pos(haystack, needle).is_some()
}
