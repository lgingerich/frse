//! Core FRSE columnar string block ([`FrseCodec`], [`FrseBlock`], [`FrseBlockRef`]) orchestrating
//! 1-hop anchor framing, uniform residual coding, wire serialization, SIMD decoding, and
//! compressed-domain queries.
//!
//! Submodules:
//! - [`encode`]: Contiguous sampling, MDL anchor/residual selection, and per-mode block encoders.
//! - [`wire`]: Exact `FRSE` serialization (`WireSink`), CRC32C integrity, and hardened untrusted
//!   deserialization.
//! - [`block_ref`]: Zero-copy borrowed [`FrseBlockRef`] view with `O(1) + O(|dict|)` trusted /
//!   checksummed loading.
//! - [`decode`]: 4-quarter ILP `fearless_simd` batch decoders, columnar flat-buffer targets,
//!   range/take late materialization, and strict `O(1)` random access.
//! - [`query`]: Scalar predicates, vectorized bitmap filters with selection-mask pushdown,
//!   block-level zone-map/alphabet pruning, and batch hashing.

mod block_ref;
mod decode;
mod encode;
mod query;
mod wire;

use std::cmp::Ordering;
use std::fmt;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

pub use block_ref::FrseBlockRef;
pub use wire::{ReadOptions, verify_block_checksum};

use crate::codecs::mini_block::{GroupKind, MiniBlockIds};
use crate::codecs::radix::{Alpha16, Alpha64, RadixExceptions, SkeletonTemplate};
use crate::codecs::sym::{
    SeedDictionary, SymDict, SymScratchSlot, SymWidth, release_sym_thread_scratch,
};
use crate::config::CodecConfig;
use crate::errors::{CodecError, RowError};
use crate::util::bitmap::is_valid_bit;
use crate::util::bytes::fnv1a_64;
use crate::util::input::{ColumnOffset, FlatRows, SliceRows};

pub(super) const WIRE_MAGIC: [u8; 4] = *b"FRSE";
pub(super) const WIRE_VERSION: u8 = 1;

/// `ext_flags` bit 0: block carries an Arrow-compatible LSB-first validity bitmap (`null_count > 0`).
pub(super) const EXT_HAS_NULLS: u8 = 0x01;
/// `ext_flags` bit 1: block carries a trailing 4-byte little-endian CRC32C checksum.
pub(super) const EXT_HAS_CHECKSUM: u8 = 0x02;
pub(super) const EXT_KNOWN_MASK: u8 = EXT_HAS_NULLS | EXT_HAS_CHECKSUM;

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
    pub(super) fn from_tag(tag: u8) -> Result<Self, CodecError> {
        match tag {
            0 => Ok(Self::Empty),
            1 => Ok(Self::SkeletonNibble16),
            2 => Ok(Self::Nibble16),
            3 => Ok(Self::Radix64),
            4 => Ok(Self::Sym),
            5 => Ok(Self::Raw),
            _ => Err(CodecError::InvalidTag {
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
        Self::from_tag(tag)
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
    pub(super) fn from_tag(tag: u8) -> Result<Self, CodecError> {
        match tag {
            0 => Ok(Self::WholeDict),
            1 => Ok(Self::Stride8Prefix),
            2 => Ok(Self::PrefixDict),
            3 => Ok(Self::Direct),
            _ => Err(CodecError::InvalidTag {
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
        Self::from_tag(tag)
    }
}

/// Zero-copy dictionary export handle for [`AnchorMode::WholeDict`] blocks.
///
/// Allows columnar query engines (Arrow `DictionaryArray<UInt32Type>`, DuckDB, Velox) to
/// consume the deduplicated dictionary values directly without materializing expanded row strings
/// and unpack compact `u32` row IDs on demand.
#[derive(Debug, Clone, Copy)]
pub struct WholeDictExport<'a> {
    dict_data: &'a [u8],
    dict_offsets: &'a [u32],
    ids: &'a MiniBlockIds,
    num_rows: usize,
    validity: Option<&'a [u8]>,
}

impl<'a> WholeDictExport<'a> {
    /// Contiguous UTF-8 / binary dictionary values buffer (exact unpadded length).
    #[inline]
    #[must_use]
    pub const fn dict_data(&self) -> &'a [u8] {
        self.dict_data
    }

    /// Prefix-sum byte offsets into [`Self::dict_data`] (`dict_count() + 1` entries).
    #[inline]
    #[must_use]
    pub const fn dict_offsets(&self) -> &'a [u32] {
        self.dict_offsets
    }

    /// Number of distinct dictionary entries.
    #[inline]
    #[must_use]
    pub const fn dict_count(&self) -> usize {
        self.dict_offsets.len().saturating_sub(1)
    }

    /// Borrow dictionary entry `dict_id`.
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `dict_id >= self.dict_count()`.
    #[inline]
    pub fn value(&self, dict_id: usize) -> Result<&'a [u8], RowError> {
        if dict_id >= self.dict_count() {
            return Err(RowError::out_of_bounds(dict_id));
        }
        let s = self.dict_offsets[dict_id] as usize;
        let e = self.dict_offsets[dict_id + 1] as usize;
        Ok(&self.dict_data[s..e])
    }

    /// Total number of rows in the block.
    #[inline]
    #[must_use]
    pub const fn num_rows(&self) -> usize {
        self.num_rows
    }

    /// Optional Arrow-compatible LSB-first validity bitmap (`None` when non-nullable).
    #[inline]
    #[must_use]
    pub const fn validity_bitmap(&self) -> Option<&'a [u8]> {
        self.validity
    }

    /// `O(1)` dictionary ID lookup for `row_id`.
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.num_rows()`.
    #[inline]
    pub fn id_at(&self, row_id: usize) -> Result<u32, RowError> {
        if row_id >= self.num_rows {
            return Err(RowError::out_of_bounds(row_id));
        }
        Ok(self.ids.get(row_id))
    }

    /// Unpack all `num_rows` dictionary IDs into `out` (`out.len() >= num_rows`).
    ///
    /// # Errors
    /// Returns [`RowError::BufferTooSmall`] if `out.len() < self.num_rows()`.
    pub fn unpack_ids(&self, out: &mut [u32]) -> Result<(), RowError> {
        self.unpack_ids_range(0..self.num_rows, out)
    }

    /// Unpack dictionary IDs for `range` into `out` (`out.len() >= range.len()`).
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `range` is reversed or ends past `self.num_rows()`,
    /// and [`RowError::BufferTooSmall`] if `out.len() < range.len()`.
    pub fn unpack_ids_range(&self, range: Range<usize>, out: &mut [u32]) -> Result<(), RowError> {
        if range.start > range.end || range.end > self.num_rows {
            return Err(RowError::out_of_bounds(range.end.max(range.start)));
        }
        let len = range.end - range.start;
        if out.len() < len {
            return Err(RowError::buffer_too_small(len));
        }
        if len == 0 {
            return Ok(());
        }
        let mut pos = range.start;
        let mut dst = 0usize;
        let mut grp_buf = [0u32; 64];
        while pos < range.end {
            let g = pos >> 6;
            let lane = pos & 63;
            let grp_total = (self.num_rows - (g << 6)).min(64);
            let take = (grp_total - lane).min(range.end - pos);
            match self.ids.group_kind(g) {
                GroupKind::Constant(c) => {
                    out[dst..dst + take].fill(c);
                }
                GroupKind::Packed => {
                    if lane == 0
                        && let Some(chunk) = out[dst..].first_chunk_mut::<64>()
                        && take == 64
                    {
                        self.ids.unpack_group(g, 64, chunk);
                    } else {
                        self.ids.unpack_group(g, grp_total, &mut grp_buf);
                        out[dst..dst + take].copy_from_slice(&grp_buf[lane..lane + take]);
                    }
                }
            }
            pos += take;
            dst += take;
        }
        Ok(())
    }
}

/// Comparison operator for [`FrseBlock::filter_with_collation`] and generic range/equality queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompareOp {
    /// Equal (`=`)
    Eq,
    /// Not equal (`!=` / `<>`)
    Ne,
    /// Strictly less than (`<`)
    Lt,
    /// Less than or equal (`<=`)
    Le,
    /// Strictly greater than (`>`)
    Gt,
    /// Greater than or equal (`>=`)
    Ge,
}

impl CompareOp {
    #[inline(always)]
    #[must_use]
    pub(crate) const fn matches(self, ord: Ordering) -> bool {
        match self {
            Self::Eq => matches!(ord, Ordering::Equal),
            Self::Ne => !matches!(ord, Ordering::Equal),
            Self::Lt => matches!(ord, Ordering::Less),
            Self::Le => matches!(ord, Ordering::Less | Ordering::Equal),
            Self::Gt => matches!(ord, Ordering::Greater),
            Self::Ge => matches!(ord, Ordering::Greater | Ordering::Equal),
        }
    }
}

/// Pluggable string collation hook for custom SQL / ICU / case-insensitive comparison filters.
pub trait Collation {
    /// Compare two byte slices under this collation's total order.
    fn compare(&self, a: &[u8], b: &[u8]) -> Ordering;

    /// Check equality under this collation (defaults to `compare(a, b) == Ordering::Equal`).
    #[inline]
    fn eq(&self, a: &[u8], b: &[u8]) -> bool {
        self.compare(a, b) == Ordering::Equal
    }
}

/// Standard unsigned byte-order (UTF-8 code-point order) collation.
#[derive(Debug, Clone, Copy, Default)]
pub struct BinaryCollation;

impl Collation for BinaryCollation {
    #[inline(always)]
    fn compare(&self, a: &[u8], b: &[u8]) -> Ordering {
        a.cmp(b)
    }

    #[inline(always)]
    fn eq(&self, a: &[u8], b: &[u8]) -> bool {
        a == b
    }
}

/// ASCII case-insensitive collation (`'A'..='Z'` folded to `'a'..='z'`; non-ASCII compared by byte).
#[derive(Debug, Clone, Copy, Default)]
pub struct AsciiCaseInsensitiveCollation;

impl Collation for AsciiCaseInsensitiveCollation {
    #[inline]
    fn compare(&self, a: &[u8], b: &[u8]) -> Ordering {
        for (&x, &y) in a.iter().zip(b.iter()) {
            let ord = x.to_ascii_lowercase().cmp(&y.to_ascii_lowercase());
            if ord != Ordering::Equal {
                return ord;
            }
        }
        a.len().cmp(&b.len())
    }

    #[inline]
    fn eq(&self, a: &[u8], b: &[u8]) -> bool {
        a.eq_ignore_ascii_case(b)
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

    /// Encode a non-nullable block of string rows using this codec's configuration.
    ///
    /// # Errors
    /// Returns [`CodecError::LimitExceeded`] if `rows.len()` exceeds
    /// [`MAX_BLOCK_ROWS`](crate::MAX_BLOCK_ROWS) or valid uncompressed bytes exceed
    /// [`MAX_BLOCK_UNCOMPRESSED_BYTES`](crate::MAX_BLOCK_UNCOMPRESSED_BYTES).
    pub fn encode(&self, rows: &[&[u8]]) -> Result<FrseBlock, CodecError> {
        let src = SliceRows::new(rows, None)?;
        Ok(FrseBlock::encode_source(src, &self.config, None, None))
    }

    /// Encode a non-nullable block of string rows using a caller-owned reusable [`CodecScratch`]
    /// (touching zero thread-local storage).
    ///
    /// # Errors
    /// Returns [`CodecError::LimitExceeded`] if block dimensions exceed
    /// [`MAX_BLOCK_ROWS`](crate::MAX_BLOCK_ROWS) or
    /// [`MAX_BLOCK_UNCOMPRESSED_BYTES`](crate::MAX_BLOCK_UNCOMPRESSED_BYTES).
    pub fn encode_with_scratch(
        &self,
        rows: &[&[u8]],
        scratch: &mut CodecScratch,
    ) -> Result<FrseBlock, CodecError> {
        let src = SliceRows::new(rows, None)?;
        Ok(FrseBlock::encode_source(
            src,
            &self.config,
            None,
            Some(&mut scratch.sym),
        ))
    }

    /// Encode a non-nullable block using a pretrained column-level [`SeedDictionary`].
    ///
    /// # Errors
    /// Returns [`CodecError::LimitExceeded`] if block dimensions exceed
    /// [`MAX_BLOCK_ROWS`](crate::MAX_BLOCK_ROWS) or
    /// [`MAX_BLOCK_UNCOMPRESSED_BYTES`](crate::MAX_BLOCK_UNCOMPRESSED_BYTES).
    pub fn encode_with_seed(
        &self,
        rows: &[&[u8]],
        seed: &SeedDictionary,
    ) -> Result<FrseBlock, CodecError> {
        let src = SliceRows::new(rows, None)?;
        Ok(FrseBlock::encode_source(
            src,
            &self.config,
            Some(seed),
            None,
        ))
    }

    /// Encode a non-nullable block using a pretrained [`SeedDictionary`] and a caller-owned
    /// reusable [`CodecScratch`] (touching zero thread-local storage).
    ///
    /// # Errors
    /// Returns [`CodecError::LimitExceeded`] if block dimensions exceed
    /// [`MAX_BLOCK_ROWS`](crate::MAX_BLOCK_ROWS) or
    /// [`MAX_BLOCK_UNCOMPRESSED_BYTES`](crate::MAX_BLOCK_UNCOMPRESSED_BYTES).
    pub fn encode_with_seed_and_scratch(
        &self,
        rows: &[&[u8]],
        seed: &SeedDictionary,
        scratch: &mut CodecScratch,
    ) -> Result<FrseBlock, CodecError> {
        let src = SliceRows::new(rows, None)?;
        Ok(FrseBlock::encode_source(
            src,
            &self.config,
            Some(seed),
            Some(&mut scratch.sym),
        ))
    }

    /// Encode a nullable block of string rows with an optional Arrow-compatible LSB-first
    /// validity bitmap (`1` = valid, `0` = `NULL`).
    ///
    /// When `validity` is `None` or every row bit is `1`, the block is encoded as non-nullable
    /// with zero overhead.
    ///
    /// # Errors
    /// Returns [`CodecError::InvalidInput`] if `validity` is shorter than `ceil(rows.len() / 8)`
    /// bytes, or [`CodecError::LimitExceeded`] if block dimensions exceed
    /// [`MAX_BLOCK_ROWS`](crate::MAX_BLOCK_ROWS) or
    /// [`MAX_BLOCK_UNCOMPRESSED_BYTES`](crate::MAX_BLOCK_UNCOMPRESSED_BYTES).
    pub fn encode_nullable(
        &self,
        rows: &[&[u8]],
        validity: Option<&[u8]>,
    ) -> Result<FrseBlock, CodecError> {
        let src = SliceRows::new(rows, validity)?;
        Ok(FrseBlock::encode_source(src, &self.config, None, None))
    }

    /// Encode a nullable block with optional [`SeedDictionary`] and optional [`CodecScratch`].
    ///
    /// # Errors
    /// Returns [`CodecError`] on invalid validity bitmap or exceeded block limits.
    pub fn encode_nullable_with_seed_and_scratch(
        &self,
        rows: &[&[u8]],
        validity: Option<&[u8]>,
        seed: Option<&SeedDictionary>,
        scratch: Option<&mut CodecScratch>,
    ) -> Result<FrseBlock, CodecError> {
        let src = SliceRows::new(rows, validity)?;
        Ok(FrseBlock::encode_source(
            src,
            &self.config,
            seed,
            scratch.map(|s| &mut s.sym),
        ))
    }

    /// Zero-copy encode directly from an Arrow/DuckDB-style flat byte buffer and monotonic
    /// offset array (`i32` for Arrow `Utf8`, `u32` for compact buffers, `i64` for Arrow
    /// `LargeUtf8`) with optional LSB-first validity bitmap.
    ///
    /// Avoids allocating an intermediate 16 B/row `Vec<&[u8]>` staging vector.
    ///
    /// # Errors
    /// Returns [`CodecError::InvalidInput`] if offsets are negative, non-monotonic, or out of
    /// bounds of `data`, or if `validity` is too short; returns [`CodecError::LimitExceeded`] if
    /// row count exceeds [`MAX_BLOCK_ROWS`](crate::MAX_BLOCK_ROWS) or valid byte volume exceeds
    /// [`MAX_BLOCK_UNCOMPRESSED_BYTES`](crate::MAX_BLOCK_UNCOMPRESSED_BYTES).
    pub fn encode_offsets<O: ColumnOffset>(
        &self,
        data: &[u8],
        offsets: &[O],
        validity: Option<&[u8]>,
    ) -> Result<FrseBlock, CodecError> {
        let src = FlatRows::new(data, offsets, validity)?;
        Ok(FrseBlock::encode_source(src, &self.config, None, None))
    }

    /// Zero-copy flat-buffer offset-array encode with optional [`SeedDictionary`] and optional
    /// reusable [`CodecScratch`].
    ///
    /// # Errors
    /// Returns [`CodecError`] on invalid offsets/validity or exceeded block limits.
    pub fn encode_offsets_with_seed_and_scratch<O: ColumnOffset>(
        &self,
        data: &[u8],
        offsets: &[O],
        validity: Option<&[u8]>,
        seed: Option<&SeedDictionary>,
        scratch: Option<&mut CodecScratch>,
    ) -> Result<FrseBlock, CodecError> {
        let src = FlatRows::new(data, offsets, validity)?;
        Ok(FrseBlock::encode_source(
            src,
            &self.config,
            seed,
            scratch.map(|s| &mut s.sym),
        ))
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

    #[inline(always)]
    pub(super) fn raw_data_slice(&self) -> &[u8] {
        &self.data[..self.offsets[self.count()] as usize]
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
/// For clean non-nullable skeleton blocks (`exceptions.is_none()` and no NULLs), `offsets` is
/// `None` and every row has constant packed stride `skel_plen = ceil(skeleton.var_len / 2)`.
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
        /// `None` when `exceptions.is_none()` and the block has no `NULL`s (constant packed stride
        /// `ceil(var_len / 2)`).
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

/// Compact cached exact `(min, max)` zone-map bounds over non-null rows.
///
/// For `WholeDict` and `Direct + Raw`, stores lightweight indices/spans into existing block
/// buffers (zero extra byte allocations); for other modes stores exact shrunk owned bytes.
#[derive(Debug, Clone)]
pub(super) enum ZoneMapCache {
    WholeDictAnchors(u32, u32),
    RawSpans((usize, usize), (usize, usize)),
    Owned(Vec<u8>, Vec<u8>),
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
/// (`<= 1` anchor hop), optional SQL `NULL` validity bitmaps, optional CRC32C integrity
/// checksums, lazily cached zone-map statistics, and exact compressed-domain query execution.
///
/// # Errors
///
/// Every method taking a `row_id` (or `id_a` / `id_b`) returns [`RowError::OutOfBounds`] if it is
/// `>= self.num_rows()`. No caller-supplied id or buffer makes these methods panic.
#[derive(Debug)]
pub struct FrseBlock {
    pub(super) num_rows: usize,
    pub(super) total_raw_bytes: usize,
    /// Optional Arrow-compatible LSB-first validity bitmap (`None` iff `null_count == 0`).
    pub(super) validity: Option<Vec<u8>>,
    /// Number of `NULL` rows (`0` iff `validity.is_none()`).
    pub(super) null_count: usize,
    /// Whether this block emits a trailing CRC32C checksum on the wire (`EXT_HAS_CHECKSUM`).
    pub(super) has_checksum: bool,
    /// Lazily populated exact `(min, max)` over non-null rows (`None` iff
    /// `num_rows == 0 || null_count == num_rows`).
    pub(super) zone_map: OnceLock<Option<ZoneMapCache>>,
    /// Block-level symbol dictionary shared by compressed anchors and/or `ResidualData::Sym`.
    pub(super) sym_dict: Option<Arc<SymDict>>,
    /// If `Some(fp)`, `sym_dict` is supplied externally via a [`SeedDictionary`] matching `fp`.
    pub(super) external_seed_fingerprint: Option<u128>,
    pub(super) data: BlockData,
    /// Exact serialized wire byte count (`== self.to_bytes().len()`).
    pub(super) wire_bytes: usize,
}

impl Clone for FrseBlock {
    fn clone(&self) -> Self {
        let zone_map = OnceLock::new();
        if let Some(zm) = self.zone_map.get() {
            let _ = zone_map.set(zm.clone());
        }
        Self {
            num_rows: self.num_rows,
            total_raw_bytes: self.total_raw_bytes,
            validity: self.validity.clone(),
            null_count: self.null_count,
            has_checksum: self.has_checksum,
            zone_map,
            sym_dict: self.sym_dict.clone(),
            external_seed_fingerprint: self.external_seed_fingerprint,
            data: self.data.clone(),
            wire_bytes: self.wire_bytes,
        }
    }
}

impl FrseBlock {
    /// Exact total compressed bytes on the wire (`== self.to_bytes().len()`).
    #[inline]
    #[must_use]
    pub const fn compressed_bytes(&self) -> usize {
        self.wire_bytes
    }

    /// Number of rows stored in this block (including any `NULL` rows).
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

    /// Total uncompressed string payload size in bytes across all valid (non-null) rows.
    #[inline]
    #[must_use]
    pub const fn total_raw_bytes(&self) -> usize {
        self.total_raw_bytes
    }

    /// Returns `true` iff this block contains at least one `NULL` row.
    #[inline]
    #[must_use]
    pub const fn has_nulls(&self) -> bool {
        self.null_count > 0
    }

    /// Number of `NULL` rows in this block (`0` for non-nullable blocks).
    #[inline]
    #[must_use]
    pub const fn null_count(&self) -> usize {
        self.null_count
    }

    /// Number of non-null rows in this block (`num_rows() - null_count()`).
    #[inline]
    #[must_use]
    pub const fn valid_count(&self) -> usize {
        self.num_rows - self.null_count
    }

    /// Returns `true` iff `row_id` is non-null (`O(1)`).
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.num_rows()`.
    #[inline(always)]
    pub fn is_valid(&self, row_id: usize) -> Result<bool, RowError> {
        if row_id >= self.num_rows {
            return Err(RowError::out_of_bounds(row_id));
        }
        Ok(is_valid_bit(self.validity.as_deref(), row_id))
    }

    /// Returns `true` iff `row_id` is `NULL` (`O(1)`).
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.num_rows()`.
    #[inline(always)]
    pub fn is_null(&self, row_id: usize) -> Result<bool, RowError> {
        Ok(!self.is_valid(row_id)?)
    }

    /// Borrow the Arrow-compatible LSB-first validity bitmap (`None` when `null_count() == 0`).
    #[inline]
    #[must_use]
    pub fn validity_bitmap(&self) -> Option<&[u8]> {
        self.validity.as_deref()
    }

    /// Returns `true` if this block emits/carries a wire-level CRC32C integrity checksum.
    #[inline]
    #[must_use]
    pub const fn has_checksum(&self) -> bool {
        self.has_checksum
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

    /// External [`SeedDictionary`] 128-bit fingerprint if this block uses an external seed.
    #[inline]
    #[must_use]
    pub const fn external_seed_fingerprint(&self) -> Option<u128> {
        self.external_seed_fingerprint
    }

    /// Zero-copy dictionary export handle when this block uses [`AnchorMode::WholeDict`].
    #[inline]
    #[must_use]
    pub fn as_whole_dict(&self) -> Option<WholeDictExport<'_>> {
        let BlockData::WholeDict { anchors, ids, .. } = &self.data else {
            return None;
        };
        Some(WholeDictExport {
            dict_data: anchors.raw_data_slice(),
            dict_offsets: &anchors.offsets,
            ids,
            num_rows: self.num_rows,
            validity: self.validity.as_deref(),
        })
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
