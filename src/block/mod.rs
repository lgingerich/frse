//! Core FRSE columnar string block ([`FrseCodec`], [`FrseBlock`]) orchestrating 1-hop anchor
//! framing, uniform residual coding, wire framing, SIMD decoding, and compressed-domain queries.
//!
//! Submodules:
//! - [`errors`]: Typed block-level wire and structural errors ([`BlockError`](errors::BlockError)).
//! - [`encode`]: Contiguous sampling, MDL anchor/residual selection, and per-mode block encoders.
//! - [`wire`]: Exact `FRSE` serialization (`WireSink`) and hardened untrusted deserialization.
//! - [`decode`]: 4-quarter ILP `fearless_simd` batch decoders and strict `O(1)` random access.
//! - [`query`]: Scalar predicates and vectorized bitmap filters directly over compressed blocks.

mod decode;
mod encode;
pub(crate) mod errors;
mod query;
mod wire;

use std::fmt;
use std::sync::{Arc, OnceLock};

use crate::codecs::mini_block::MiniBlockIds;
use crate::codecs::radix::{Alpha16, Alpha64, RadixExceptions, SkeletonTemplate};
use crate::codecs::sym::{
    SeedDictionary, SymDict, SymScratchSlot, SymWidth, release_sym_thread_scratch,
};
use crate::config::CodecConfig;
use crate::errors::CodecError;
use crate::util::bytes::fnv1a_64;
use crate::util::errors::WireError;

pub(super) const WIRE_MAGIC: [u8; 4] = *b"FRSE";
pub(super) const WIRE_VERSION: u8 = 1;

/// Reusable encode/decode scratch workspace eliminating thread-local scratch allocations.
///
/// Pass a `&mut CodecScratch` to [`FrseCodec::encode_with_scratch`],
/// [`FrseCodec::encode_with_seed_and_scratch`], or [`FrseBlock::decode_all_with_scratch`]
/// to keep thread-local storage at zero bytes and account scratch memory inside caller-managed
/// memory pools (e.g. async runtimes or multi-tenant query engines).
#[derive(Default)]
pub struct CodecScratch {
    pub(super) sym: SymScratchSlot,
    pub(super) prefix_decode: decode::PrefixDecodeScratchSlot,
}

impl CodecScratch {
    /// Create an empty lazy scratch workspace (allocates internal buffers only on first use).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl fmt::Debug for CodecScratch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CodecScratch")
            .field("sym_allocated", &self.sym.is_some())
            .field("prefix_decode_allocated", &self.prefix_decode.is_some())
            .finish()
    }
}

/// Release any lazily allocated per-thread encode/decode scratch buffers on the calling thread.
///
/// Useful for short-lived worker threads or memory-constrained pools that use the convenience
/// methods ([`FrseCodec::encode`], [`FrseBlock::decode_all`]) without an explicit [`CodecScratch`].
pub fn release_thread_scratch() {
    release_sym_thread_scratch();
    decode::release_decode_thread_scratch();
}

/// Uniform block-level residual representation tag (ordered by information-theoretic code rate).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidualMode {
    /// Zero-length residuals (`WholeDict`, empty block, or all-empty residuals).
    Empty = 0,
    /// Fixed-length delimiter skeleton template + 4-bit nibble-packed variable positions.
    SkeletonNibble16 = 1,
    /// 4-bit nibble-packed 16-character alphabet (`|Σ| <= 16`, 2.0x).
    Nibble16 = 2,
    /// 6-bit packed 64-character alphabet (`|Σ| <= 64`, 1.33x, Base64/Base62/ULID/JWT).
    Radix64 = 3,
    /// Zero-escape phrase dictionary codes (`SymWidth::U8` or `SymWidth::U12`).
    Sym = 4,
    /// Uncompressed literal bytes.
    Raw = 5,
}

impl ResidualMode {
    #[inline]
    pub(super) fn from_tag(tag: u8) -> Result<Self, WireError> {
        match tag {
            0 => Ok(Self::Empty),
            1 => Ok(Self::SkeletonNibble16),
            2 => Ok(Self::Nibble16),
            3 => Ok(Self::Radix64),
            4 => Ok(Self::Sym),
            5 => Ok(Self::Raw),
            _ => Err(WireError::InvalidTag {
                field: "ResidualMode",
                tag,
            }),
        }
    }
}

impl TryFrom<u8> for ResidualMode {
    type Error = CodecError;

    #[inline]
    fn try_from(tag: u8) -> Result<Self, Self::Error> {
        Self::from_tag(tag).map_err(CodecError::from)
    }
}

/// Unified 1-hop anchor frame mode (auto-selected per block; strictly `<= 1 hop` `O(1)` RA).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnchorMode {
    /// Whole-value dictionary (compressed anchor table + `O(1)` 64-row RLE/bit-packed IDs).
    WholeDict = 0,
    /// Stride-8 local prefix frame (every 8th row is an anchor; others share prefix + residual).
    Stride8Prefix = 1,
    /// Global prefix dictionary (up to 255 frequent shared prefixes + anchor `0 = ""`, 1B/row).
    PrefixDict = 2,
    /// Identity frame (no prefix anchors; direct uniform residual coding).
    Direct = 3,
}

impl AnchorMode {
    #[inline]
    pub(super) fn from_tag(tag: u8) -> Result<Self, WireError> {
        match tag {
            0 => Ok(Self::WholeDict),
            1 => Ok(Self::Stride8Prefix),
            2 => Ok(Self::PrefixDict),
            3 => Ok(Self::Direct),
            _ => Err(WireError::InvalidTag {
                field: "AnchorMode",
                tag,
            }),
        }
    }
}

impl TryFrom<u8> for AnchorMode {
    type Error = CodecError;

    #[inline]
    fn try_from(tag: u8) -> Result<Self, Self::Error> {
        Self::from_tag(tag).map_err(CodecError::from)
    }
}

/// Top-level configurable codec entry point.
///
/// `FrseCodec::default()` uses zero-config defaults (`CodecConfig::default()`).
#[derive(Debug, Clone, Copy, Default)]
pub struct FrseCodec {
    config: CodecConfig,
}

impl FrseCodec {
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
    /// Panics if `rows.len()`, any individual row's byte length, or the block's total
    /// uncompressed byte length exceeds `u32::MAX`.
    #[must_use]
    pub fn encode(&self, rows: &[&[u8]]) -> FrseBlock {
        FrseBlock::encode_internal(rows, &self.config, None, None)
    }

    /// Encode a block of string rows using a caller-owned reusable [`CodecScratch`] (touching
    /// zero thread-local storage).
    ///
    /// # Panics
    ///
    /// Panics if `rows.len()`, any individual row's byte length, or the block's total
    /// uncompressed byte length exceeds `u32::MAX`.
    #[must_use]
    pub fn encode_with_scratch(&self, rows: &[&[u8]], scratch: &mut CodecScratch) -> FrseBlock {
        FrseBlock::encode_internal(rows, &self.config, None, Some(&mut scratch.sym))
    }

    /// Encode a block using a pretrained column-level [`SeedDictionary`].
    ///
    /// # Panics
    ///
    /// Panics if `rows.len()`, any individual row's byte length, or the block's total
    /// uncompressed byte length exceeds `u32::MAX`.
    #[must_use]
    pub fn encode_with_seed(&self, rows: &[&[u8]], seed: &SeedDictionary) -> FrseBlock {
        FrseBlock::encode_internal(rows, &self.config, Some(seed), None)
    }

    /// Encode a block using a pretrained [`SeedDictionary`] and a caller-owned reusable
    /// [`CodecScratch`] (touching zero thread-local storage).
    ///
    /// # Panics
    ///
    /// Panics if `rows.len()`, any individual row's byte length, or the block's total
    /// uncompressed byte length exceeds `u32::MAX`.
    #[must_use]
    pub fn encode_with_seed_and_scratch(
        &self,
        rows: &[&[u8]],
        seed: &SeedDictionary,
        scratch: &mut CodecScratch,
    ) -> FrseBlock {
        FrseBlock::encode_internal(rows, &self.config, Some(seed), Some(&mut scratch.sym))
    }
}

/// Materialized anchor table (`+64B` padded for SIMD loads) plus optional compressed wire payload.
#[derive(Debug)]
pub(super) struct AnchorTable {
    /// Materialized anchor bytes (padded `+64B`).
    pub(super) data: Vec<u8>,
    /// Prefix-sum byte offsets (`n_anchors + 1`).
    pub(super) offsets: Vec<u32>,
    /// Lazily computed FNV-1a hashes per anchor (populated on first `WholeDict::hash_row` call).
    pub(super) hashes: OnceLock<Vec<u64>>,
    /// Compressed wire bytes when `SymDict`-compressed; `None` when stored uncompressed on the
    /// wire (serialized straight from `&data[..raw_len]`, avoiding a duplicate buffer).
    pub(super) wire_compressed: Option<Vec<u8>>,
    /// Maximum byte length of any anchor in this table.
    pub(super) max_len: usize,
}

impl Clone for AnchorTable {
    fn clone(&self) -> Self {
        let hashes = OnceLock::new();
        if let Some(h) = self.hashes.get() {
            let _ = hashes.set(h.clone());
        }
        Self {
            data: self.data.clone(),
            offsets: self.offsets.clone(),
            hashes,
            wire_compressed: self.wire_compressed.clone(),
            max_len: self.max_len,
        }
    }
}

impl AnchorTable {
    #[inline(always)]
    pub(super) fn count(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[inline(always)]
    pub(super) fn len_of(&self, id: usize) -> usize {
        (self.offsets[id + 1] - self.offsets[id]) as usize
    }

    #[inline(always)]
    pub(super) fn slice(&self, id: usize) -> &[u8] {
        let s = self.offsets[id] as usize;
        let e = self.offsets[id + 1] as usize;
        &self.data[s..e]
    }

    #[inline(always)]
    pub(super) const fn is_wire_compressed(&self) -> bool {
        self.wire_compressed.is_some()
    }

    #[inline(always)]
    pub(super) fn raw_wire_bytes(&self) -> &[u8] {
        match &self.wire_compressed {
            Some(buf) => buf,
            None => &self.data[..self.offsets[self.count()] as usize],
        }
    }

    #[inline]
    pub(super) fn hashes(&self) -> &[u64] {
        self.hashes.get_or_init(|| {
            let n = self.count();
            let mut h = Vec::with_capacity(n);
            for i in 0..n {
                h.push(fnv1a_64(self.slice(i)));
            }
            h
        })
    }
}

/// Prefix indexing strategy inside a [`PrefixFrame`].
#[derive(Debug, Clone)]
pub(super) enum PrefixIndex {
    /// Local stride-8 anchor (`anchor_id = row >> 3`) with variable per-row prefix length.
    Stride8 { prefix_lens: Vec<u16> },
    /// Global prefix dictionary (`anchor_id = row_anchors[row]`, exact full-anchor match;
    /// anchor `0` is always the empty prefix `""`).
    Dict { row_anchors: Vec<u8> },
}

/// Unified 1-hop prefix frame shared by `Stride8Prefix` and `PrefixDict`.
#[derive(Debug, Clone)]
pub(super) struct PrefixFrame {
    pub(super) anchors: AnchorTable,
    pub(super) index: PrefixIndex,
}

impl PrefixFrame {
    #[inline(always)]
    pub(super) const fn mode(&self) -> AnchorMode {
        match self.index {
            PrefixIndex::Stride8 { .. } => AnchorMode::Stride8Prefix,
            PrefixIndex::Dict { .. } => AnchorMode::PrefixDict,
        }
    }

    #[inline(always)]
    pub(super) fn anchor_id(&self, row_id: usize) -> usize {
        match &self.index {
            PrefixIndex::Stride8 { .. } => row_id >> 3,
            PrefixIndex::Dict { row_anchors } => usize::from(row_anchors[row_id]),
        }
    }

    #[inline(always)]
    pub(super) fn prefix_len(&self, row_id: usize) -> usize {
        match &self.index {
            PrefixIndex::Stride8 { prefix_lens } => usize::from(prefix_lens[row_id]),
            PrefixIndex::Dict { row_anchors } => {
                self.anchors.len_of(usize::from(row_anchors[row_id]))
            }
        }
    }

    #[inline(always)]
    pub(super) fn prefix_slice(&self, row_id: usize) -> &[u8] {
        match &self.index {
            PrefixIndex::Stride8 { prefix_lens } => {
                let plen = usize::from(prefix_lens[row_id]);
                let a_off = self.anchors.offsets[row_id >> 3] as usize;
                &self.anchors.data[a_off..a_off + plen]
            }
            PrefixIndex::Dict { row_anchors } => {
                self.anchors.slice(usize::from(row_anchors[row_id]))
            }
        }
    }

    #[inline(always)]
    pub(super) fn anchor_off_and_len(&self, row_id: usize) -> (usize, usize) {
        match &self.index {
            PrefixIndex::Stride8 { prefix_lens } => (
                self.anchors.offsets[row_id >> 3] as usize,
                usize::from(prefix_lens[row_id]),
            ),
            PrefixIndex::Dict { row_anchors } => {
                let id = usize::from(row_anchors[row_id]);
                let off = self.anchors.offsets[id] as usize;
                (off, self.anchors.offsets[id + 1] as usize - off)
            }
        }
    }
}

/// Exact byte length of `row_id` from a framed block's prefix-sum `row_out_offsets`.
#[inline(always)]
pub(super) fn row_len(row_out_offsets: &[u32], row_id: usize) -> usize {
    (row_out_offsets[row_id + 1] - row_out_offsets[row_id]) as usize
}

/// Byte span `(start, end)` of `row_id` inside `ResidualData::Raw::payload`.
///
/// For `Direct + Raw`, `offsets` is `None` and `row_out_offsets` is reused directly.
#[inline(always)]
pub(super) fn raw_row_span(
    offsets: Option<&[u32]>,
    row_out_offsets: &[u32],
    row_id: usize,
) -> (usize, usize) {
    let offs = offsets.unwrap_or(row_out_offsets);
    (offs[row_id] as usize, offs[row_id + 1] as usize)
}

/// Byte span `(start, end)` of `row_id` inside `ResidualData::SkeletonNibble16::payload`.
///
/// For clean skeleton blocks (`exceptions.is_none()`), `offsets` is `None` and every row has
/// constant packed stride `skel_plen = ceil(skeleton.var_len / 2)`.
#[inline(always)]
pub(super) fn skel_row_span(
    offsets: Option<&[u32]>,
    skel_plen: usize,
    row_id: usize,
) -> (usize, usize) {
    match offsets {
        Some(offs) => (offs[row_id] as usize, offs[row_id + 1] as usize),
        None => {
            let ps = row_id * skel_plen;
            (ps, ps + skel_plen)
        }
    }
}

/// Typed uniform block-level residual payload (each variant fits in one cache line).
#[derive(Debug, Clone)]
pub(super) enum ResidualData {
    Empty,
    SkeletonNibble16 {
        alpha: Box<Alpha16>,
        skeleton: Box<SkeletonTemplate>,
        /// `None` when `exceptions.is_none()` (constant packed stride `ceil(var_len / 2)`).
        offsets: Option<Vec<u32>>,
        /// 4-bit packed variable-position stream (padded `+32B` for SIMD loads).
        payload: Vec<u8>,
        /// Optional PFOR-style sparse exception patch table (`None` for clean blocks).
        exceptions: Option<Box<RadixExceptions>>,
    },
    Nibble16 {
        alpha: Box<Alpha16>,
        offsets: Vec<u32>,
        /// 4-bit packed nibble stream (padded `+32B` for SIMD loads).
        payload: Vec<u8>,
        /// Optional PFOR-style sparse exception patch table (`None` for clean blocks).
        exceptions: Option<Box<RadixExceptions>>,
    },
    Radix64 {
        alpha: Box<Alpha64>,
        offsets: Vec<u32>,
        /// 6-bit packed radix stream (padded `+32B` for SIMD loads).
        payload: Vec<u8>,
        /// Optional PFOR-style sparse exception patch table (`None` for clean blocks).
        exceptions: Option<Box<RadixExceptions>>,
    },
    Sym {
        dict: Arc<SymDict>,
        offsets: Vec<u32>,
        /// Compressed symbol stream (padded `+32B` for SIMD loads).
        payload: Vec<u8>,
    },
    Raw {
        /// `None` when `Direct` (reuses `BlockData::Framed::row_out_offsets`).
        offsets: Option<Vec<u32>>,
        /// Raw literal bytes (padded `+32B`).
        payload: Vec<u8>,
    },
}

impl ResidualData {
    #[inline(always)]
    pub(super) const fn mode(&self) -> ResidualMode {
        match self {
            Self::Empty => ResidualMode::Empty,
            Self::SkeletonNibble16 { .. } => ResidualMode::SkeletonNibble16,
            Self::Nibble16 { .. } => ResidualMode::Nibble16,
            Self::Radix64 { .. } => ResidualMode::Radix64,
            Self::Sym { .. } => ResidualMode::Sym,
            Self::Raw { .. } => ResidualMode::Raw,
        }
    }

    #[inline(always)]
    pub(super) fn exceptions(&self) -> Option<&RadixExceptions> {
        match self {
            Self::SkeletonNibble16 { exceptions, .. }
            | Self::Nibble16 { exceptions, .. }
            | Self::Radix64 { exceptions, .. } => exceptions.as_deref(),
            Self::Empty | Self::Sym { .. } | Self::Raw { .. } => None,
        }
    }
}

/// Typed internal block storage eliminating mode-specific Option/empty-Vec clutter.
#[derive(Debug, Clone)]
pub(super) enum BlockData {
    WholeDict {
        anchors: AnchorTable,
        ids: MiniBlockIds,
        /// Byte offset at the start of each 64-row mini-block (`n_groups + 1`), enabling
        /// `O(wire_bytes)` deserialization memory and 4-quarter ILP decode.
        group_out_offsets: Vec<u32>,
    },
    Framed {
        prefix: Option<PrefixFrame>,
        row_out_offsets: Vec<u32>,
        residuals: ResidualData,
    },
}

/// A self-describing compressed columnar string block with strict `O(1)` random access
/// (`<= 1` anchor hop) and exact compressed-domain query execution.
///
/// # Panics
///
/// Every method taking a `row_id` (or `id_a` / `id_b`) panics if it is `>= self.num_rows()`.
#[derive(Debug, Clone)]
pub struct FrseBlock {
    pub(super) num_rows: usize,
    pub(super) total_raw_bytes: usize,
    /// Block-level symbol dictionary shared by compressed anchors and/or `ResidualData::Sym`.
    pub(super) sym_dict: Option<Arc<SymDict>>,
    /// If `Some(fp)`, `sym_dict` is supplied externally via a [`SeedDictionary`] matching `fp`.
    pub(super) external_seed_fingerprint: Option<u64>,
    pub(super) data: BlockData,
    /// Exact serialized wire byte count (`== self.to_bytes().len()`).
    pub(super) wire_bytes: usize,
}

impl FrseBlock {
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
        match &self.data {
            BlockData::WholeDict { .. } => AnchorMode::WholeDict,
            BlockData::Framed { prefix, .. } => match prefix {
                Some(p) => p.mode(),
                None => AnchorMode::Direct,
            },
        }
    }

    /// Uniform residual mode for this block (`ResidualMode::Empty` for `WholeDict` or empty blocks).
    #[inline]
    #[must_use]
    pub const fn residual_mode(&self) -> ResidualMode {
        match &self.data {
            BlockData::WholeDict { .. } => ResidualMode::Empty,
            BlockData::Framed { residuals, .. } => residuals.mode(),
        }
    }

    /// Number of PFOR sparse exception rows stored alongside a radix residual mode (`0` for clean
    /// radix blocks and all non-radix blocks).
    #[inline]
    #[must_use]
    pub fn radix_exception_count(&self) -> usize {
        match &self.data {
            BlockData::WholeDict { .. } => 0,
            BlockData::Framed { residuals, .. } => {
                residuals.exceptions().map_or(0, RadixExceptions::len)
            }
        }
    }

    /// Code width of this block's phrase dictionary (`SymWidth::U8` if no dictionary is used).
    #[inline]
    #[must_use]
    pub fn sym_width(&self) -> SymWidth {
        self.sym_dict.as_deref().map_or(SymWidth::U8, |d| d.width)
    }

    /// Number of symbols in this block's phrase dictionary (`0` if unused).
    #[inline]
    #[must_use]
    pub fn sym_count(&self) -> usize {
        self.sym_dict.as_deref().map_or(0, |d| d.n_syms)
    }

    /// Returns `true` if this block omits its dictionary on the wire because it references a
    /// shared external [`SeedDictionary`].
    #[inline]
    #[must_use]
    pub const fn uses_external_seed(&self) -> bool {
        self.external_seed_fingerprint.is_some()
    }

    /// Maximum uncompressed row byte length in this block (useful for sizing scratch buffers).
    #[inline]
    #[must_use]
    pub fn max_row_len(&self) -> usize {
        match &self.data {
            BlockData::WholeDict { anchors, .. } => anchors.max_len,
            BlockData::Framed {
                row_out_offsets, ..
            } => row_out_offsets
                .windows(2)
                .map(|w| w[1] - w[0])
                .max()
                .unwrap_or(0) as usize,
        }
    }
}
