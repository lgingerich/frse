//! Two-stage FRSE page encoding pipeline ([`FrseEncoder`], [`FrseCodec::encode`],
//! [`FrseCodec::encode_with`]) emitting the compact `16 + 4*k`-byte directory-indexed `FRSE`
//! (`version = 1`) wire format directly into [`FrseBuf<Vec<u8>>`] or a caller-owned `Vec<u8>`.
//!
//! Submodules (strictly acyclic DAG):
//! - [`wire_cost`]: Single-source-of-truth wire-length formulas and block-sizing constants shared
//!   across planner, estimator, and emitters.
//! - [`anchor`]: Stage 1 builders (`WholeDictionary` deduplication, `const_prefix` verification,
//!   and `Delta16` prefix deltas).
//! - [`inspect`]: Contiguous 64-row stratified chunk sampling (`AnchorSample`) and Chao2
//!   cardinality extrapolation.
//! - [`residual`]: Stage 2 builders (radix 4-bit/6-bit packing and sizing, single-turn symbol
//!   training, `RowLz`, and exact checkpoint-rollback residual selection).
//! - [`radix_prefix`]: Backward-from-tail prefix discovery and emission for `RadixMultiPrefix`.
//! - [`select`]: Zero-BPE 3-tier orthogonal algebraic planner (`plan_block`) across Stage 1 and
//!   Tier-1 prefix-aware `Radix`.
//! - [`estimate`]: Block-wide wire-size estimation and [`SizeEstimate`] powering
//!   [`FrseEncoder::estimate`].
//! - [`emit`]: Direct-to-`WireBlockBuilder` wire-emission orchestration.

mod anchor;
mod emit;
mod estimate;
mod inspect;
mod radix_prefix;
mod residual;
mod select;
mod wire_cost;

pub use estimate::SizeEstimate;

use emit::encode_source_into;
use estimate::estimate_source;
use residual::CachedSymbolTable;

use super::layout::ValidatedLayout;
use super::repr::{FrseBuf, FrsePage};
use crate::codecs::symbol::EncodeScratch;
use crate::config::CodecConfig;
use crate::errors::FrseError;
use crate::util::input::{ColumnOffset, FlatRows, OffsetSlice, SliceRows, ViewRows, erase_offsets};
use crate::util::shrink_if_oversized;

/// Top-level configurable codec entry point (core API).
///
/// `FrseCodec::default()` uses zero-config defaults ([`CodecConfig::default`]).
///
/// - Use [`Self::encode`] for non-nullable `&[&[u8]]` slices.
/// - Use [`Self::encode_with`] with [`EncodeInput`] for Arrow/DuckDB flat offset buffers,
///   16-byte German-string views, or SQL `NULL` validity bitmaps.
///
/// # Example
///
/// ```
/// use frse::FrseCodec;
///
/// let codec = FrseCodec::default();
/// let buf = codec.encode(&[b"alpha".as_slice(), b"beta"])?;
/// assert_eq!(buf.as_page().row_count(), 2);
/// # Ok::<(), frse::FrseError>(())
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct FrseCodec {
    config: CodecConfig,
}

/// Borrowed row input for [`FrseCodec::encode_with`]: a slice of byte slices, an Arrow/DuckDB-style
/// flat byte buffer with monotonic offsets, or 16-byte German-string views with backing buffers,
/// plus an optional LSB-first SQL `NULL` validity bitmap (`1` = valid, `0` = `NULL`).
///
/// ```
/// use frse::{EncodeInput, FrseCodec};
///
/// let codec = FrseCodec::default();
/// let data = b"alphabeta";
/// let offsets: [u32; 3] = [0, 5, 9];
/// let buf = codec.encode_with(EncodeInput::offsets(data, &offsets))?;
/// assert_eq!(buf.as_page().row_count(), 2);
/// # Ok::<(), frse::FrseError>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct EncodeInput<'a> {
    source: EncodeSource<'a>,
    validity: Option<&'a [u8]>,
    validity_bit_offset: u64,
}

#[derive(Debug, Clone, Copy)]
enum EncodeSource<'a> {
    Slices(&'a [&'a [u8]]),
    Offsets {
        data: &'a [u8],
        byte_offsets: OffsetSlice<'a>,
    },
    Views {
        views: &'a [[u8; 16]],
        buffers: &'a [&'a [u8]],
    },
}

impl<'a> EncodeInput<'a> {
    /// Construct an input from a slice of byte slices (`&[&[u8]]`).
    #[inline]
    #[must_use]
    pub const fn slices(rows: &'a [&'a [u8]]) -> Self {
        Self {
            source: EncodeSource::Slices(rows),
            validity: None,
            validity_bit_offset: 0,
        }
    }

    /// Construct a zero-copy input from a flat byte buffer and monotonic offset array (`i32` for
    /// Arrow `Utf8`, `u32` for compact buffers, `i64` for Arrow `LargeUtf8`).
    ///
    /// Avoids allocating an intermediate 16 B/row `Vec<&[u8]>` staging vector.
    #[inline]
    #[must_use]
    pub fn offsets<O: ColumnOffset>(data: &'a [u8], byte_offsets: &'a [O]) -> Self {
        Self {
            source: EncodeSource::Offsets {
                data,
                byte_offsets: erase_offsets(byte_offsets),
            },
            validity: None,
            validity_bit_offset: 0,
        }
    }

    /// Construct a zero-copy input from 16-byte German-string views (Apache Arrow / Vortex / DuckDB
    /// `StringView` / `BinaryView` layout) and their backing data `buffers`.
    ///
    /// Each 16-byte view begins with a little-endian `u32` byte length `len`:
    /// - `len <= 12`: bytes are stored inline at `view[4..4 + len]`.
    /// - `len > 12`: `view[8..12]` is the little-endian `u32` buffer index into `buffers` and
    ///   `view[12..16]` is the little-endian `u32` byte offset, referencing
    ///   `&buffers[buffer_index][offset..offset + len]`.
    ///
    /// Avoids allocating an intermediate 16 B/row `Vec<&[u8]>` staging vector.
    #[inline]
    #[must_use]
    pub const fn views(views: &'a [[u8; 16]], buffers: &'a [&'a [u8]]) -> Self {
        Self {
            source: EncodeSource::Views { views, buffers },
            validity: None,
            validity_bit_offset: 0,
        }
    }

    /// Attach an Arrow-compatible LSB-first validity bitmap (`1` = valid, `0` = `NULL`).
    #[inline]
    #[must_use]
    pub const fn with_validity(mut self, validity: &'a [u8]) -> Self {
        self.validity = Some(validity);
        self.validity_bit_offset = 0;
        self
    }

    /// Attach an Arrow-compatible LSB-first validity bitmap starting at `bit_offset` bits into
    /// `validity` (`1` = valid, `0` = `NULL`), avoiding an intermediate copy for sliced bitmaps
    /// whose start is not byte-aligned.
    #[inline]
    #[must_use]
    pub const fn with_validity_at(mut self, validity: &'a [u8], bit_offset: u64) -> Self {
        self.validity = Some(validity);
        self.validity_bit_offset = bit_offset;
        self
    }
}

/// Reusable stateful FRSE page encoder owning [`CodecConfig`], internal training/encoding scratch
/// buffers, and an optional in-memory `SymbolTable` cache with zero hidden thread-local storage.
///
/// Every emitted page is 100% self-contained (always embedding its own `SLOT_SYMBOL_TABLE`). By
/// default, `FrseEncoder` caches its last trained `SymbolTable` in memory so subsequent pages of
/// the same column skip `Geo-LPM-BPE` training when coverage and total wire ratio stay within
/// drift bounds.
///
/// Reuse one `FrseEncoder` per column chunk (e.g. a Parquet row-group column writer or Vortex
/// chunk encoder) to amortize both scratch allocation and dictionary training, and use
/// [`Self::encode_into`] to reuse a caller-owned output `Vec<u8>`. If reusing a single encoder
/// across unrelated columns or when byte-identical deterministic output independent of prior pages
/// is required, call [`Self::reset_cache`] between columns or disable caching with
/// [`Self::with_symbol_cache`] set to `false`.
///
/// ```
/// use frse::{EncodeInput, FrseEncoder};
///
/// let mut encoder = FrseEncoder::new();
/// let rows = [b"alpha".as_slice(), b"beta"];
/// let mut wire = Vec::new();
/// let page = encoder.encode_into(EncodeInput::slices(&rows), &mut wire)?;
/// assert_eq!(page.row_count(), 2);
/// # Ok::<(), frse::FrseError>(())
/// ```
#[derive(Debug)]
pub struct FrseEncoder {
    config: CodecConfig,
    scratch: EncodeScratch,
    symbol_cache: Option<CachedSymbolTable>,
    symbol_cache_enabled: bool,
}

impl Default for FrseEncoder {
    #[inline]
    fn default() -> Self {
        Self::with_config(CodecConfig::default())
    }
}

macro_rules! dispatch_encode_input {
    ($input:expr, |$rows_source:ident| $body:expr) => {{
        let input = $input;
        match input.source {
            EncodeSource::Slices(rows) => {
                let $rows_source =
                    SliceRows::new_at(rows, input.validity, input.validity_bit_offset)?;
                $body
            }
            EncodeSource::Offsets { data, byte_offsets } => match byte_offsets {
                OffsetSlice::I32(offsets) => {
                    let $rows_source =
                        FlatRows::new_at(data, offsets, input.validity, input.validity_bit_offset)?;
                    $body
                }
                OffsetSlice::U32(offsets) => {
                    let $rows_source =
                        FlatRows::new_at(data, offsets, input.validity, input.validity_bit_offset)?;
                    $body
                }
                OffsetSlice::I64(offsets) => {
                    let $rows_source =
                        FlatRows::new_at(data, offsets, input.validity, input.validity_bit_offset)?;
                    $body
                }
            },
            EncodeSource::Views { views, buffers } => {
                let $rows_source =
                    ViewRows::new_at(views, buffers, input.validity, input.validity_bit_offset)?;
                $body
            }
        }
    }};
}

impl FrseEncoder {
    /// Create a reusable encoder with default [`CodecConfig`].
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a reusable encoder with explicit [`CodecConfig`].
    #[inline]
    #[must_use]
    pub fn with_config(config: CodecConfig) -> Self {
        Self {
            config,
            scratch: EncodeScratch::default(),
            symbol_cache: None,
            symbol_cache_enabled: true,
        }
    }

    /// Enable or disable cross-page in-memory `SymbolTable` caching (enabled by default).
    ///
    /// Disabling the cache clears any cached table and guarantees each `encode` call depends only
    /// on its own input and [`CodecConfig`], while still reusing internal scratch buffers.
    #[inline]
    #[must_use]
    pub fn with_symbol_cache(mut self, enabled: bool) -> Self {
        self.symbol_cache_enabled = enabled;
        if !enabled {
            self.symbol_cache = None;
        }
        self
    }

    /// Clear any in-memory cached `SymbolTable` while keeping internal scratch buffers allocated.
    ///
    /// Call this between unrelated columns when pooling one `FrseEncoder` on a worker thread.
    #[inline]
    pub fn reset_cache(&mut self) {
        self.symbol_cache = None;
    }

    /// Return whether cross-page in-memory `SymbolTable` caching is enabled.
    #[inline]
    #[must_use]
    pub const fn symbol_cache_enabled(&self) -> bool {
        self.symbol_cache_enabled
    }

    /// Return the active [`CodecConfig`].
    #[inline]
    #[must_use]
    pub const fn config(&self) -> CodecConfig {
        self.config
    }

    /// Encode `input` directly into a newly owned, right-sized [`FrseBuf<Vec<u8>>`].
    ///
    /// # Errors
    /// Returns [`FrseError::InvalidInput`] if offsets, views, or validity bounds are invalid, or
    /// [`FrseError::LimitExceeded`] if block dimensions exceed wire limits.
    pub fn encode(&mut self, input: EncodeInput<'_>) -> Result<FrseBuf<Vec<u8>>, FrseError> {
        let mut wire = Vec::new();
        self.encode_into_vec(input, &mut wire)?;
        shrink_if_oversized(&mut wire);
        let layout = ValidatedLayout::parse(&wire)?;
        Ok(FrseBuf::from_validated(wire, layout))
    }

    /// Clear `out`, encode `input` directly into `out` without shrinking `out`'s existing
    /// capacity, and return a zero-copy [`FrsePage`] borrowing `out`.
    ///
    /// # Errors
    /// Returns [`FrseError::InvalidInput`] if offsets, views, or validity bounds are invalid, or
    /// [`FrseError::LimitExceeded`] if block dimensions exceed wire limits.
    pub fn encode_into<'a>(
        &mut self,
        input: EncodeInput<'_>,
        out: &'a mut Vec<u8>,
    ) -> Result<FrsePage<'a>, FrseError> {
        self.encode_into_vec(input, out)?;
        let layout = ValidatedLayout::parse(out)?;
        Ok(FrsePage {
            bytes: out.as_slice(),
            layout,
        })
    }

    /// Estimate the compressed wire size and winning modes for `input` by running `Inspect + Plan`
    /// on the full array without emitting payloads.
    ///
    /// # Errors
    /// Returns [`FrseError::InvalidInput`] if offsets, views, or validity bounds are invalid, or
    /// [`FrseError::LimitExceeded`] if block dimensions exceed wire limits.
    pub fn estimate(&mut self, input: EncodeInput<'_>) -> Result<SizeEstimate, FrseError> {
        dispatch_encode_input!(input, |rows_source| Ok(estimate_source(
            &rows_source,
            &self.config,
            &mut self.scratch,
        )))
    }

    fn encode_into_vec(
        &mut self,
        input: EncodeInput<'_>,
        out: &mut Vec<u8>,
    ) -> Result<(), FrseError> {
        let symbol_cache = self.symbol_cache_enabled.then_some(&mut self.symbol_cache);
        dispatch_encode_input!(input, |rows_source| encode_source_into(
            rows_source,
            &self.config,
            &mut self.scratch,
            symbol_cache,
            out,
        ))
    }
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

    /// Encode a non-nullable slice of string rows using this codec's configuration into a
    /// zero-copy [`FrseBuf<Vec<u8>>`].
    ///
    /// For nullable inputs, flat-buffer offset arrays, or 16-byte German-string views, use
    /// [`Self::encode_with`]. For reusable scratch and in-memory symbol-table caching across many
    /// pages, use [`FrseEncoder`].
    ///
    /// # Errors
    /// Returns [`FrseError::LimitExceeded`] if `rows.len()` exceeds
    /// [`BLOCK_ROWS_MAX`](crate::BLOCK_ROWS_MAX) or valid uncompressed bytes exceed
    /// [`BLOCK_UNCOMPRESSED_BYTES_MAX`](crate::BLOCK_UNCOMPRESSED_BYTES_MAX).
    pub fn encode(&self, rows: &[&[u8]]) -> Result<FrseBuf<Vec<u8>>, FrseError> {
        self.encode_with(EncodeInput::slices(rows))
    }

    /// Encode `input` (slices, flat offset buffer, or 16-byte German-string views, with optional
    /// SQL `NULL` validity bitmap) directly into a zero-copy [`FrseBuf<Vec<u8>>`].
    ///
    /// Stateless convenience wrapper over [`FrseEncoder::with_config`].
    ///
    /// # Errors
    /// Returns [`FrseError::InvalidInput`] if offsets are negative, non-monotonic, or out of
    /// bounds of `data`, if any valid out-of-line view references an out-of-bounds buffer or range,
    /// or if `validity` is shorter than `ceil(row_count / 8)` bytes; returns
    /// [`FrseError::LimitExceeded`] if block dimensions exceed
    /// [`BLOCK_ROWS_MAX`](crate::BLOCK_ROWS_MAX) or
    /// [`BLOCK_UNCOMPRESSED_BYTES_MAX`](crate::BLOCK_UNCOMPRESSED_BYTES_MAX).
    pub fn encode_with(&self, input: EncodeInput<'_>) -> Result<FrseBuf<Vec<u8>>, FrseError> {
        FrseEncoder::with_config(self.config())
            .with_symbol_cache(false)
            .encode(input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DecodeOptions;
    use crate::page::layout::{AnchorMode, ResidualMode, WIRE_HEADER_LEN};

    #[test]
    fn frse_encoder_encode_into_reuses_buffer_without_shrinking_and_matches_encode() {
        let mut encoder = FrseEncoder::with_config(CodecConfig::default().with_checksum(true));
        assert!(encoder.config().checksum());

        let rows1: Vec<Vec<u8>> = (0..256usize)
            .map(|i| {
                format!(
                    "https://api.example.com/v2/region-{}/item-{i:04}?active=true",
                    i % 5
                )
                .into_bytes()
            })
            .collect();
        let slices1: Vec<&[u8]> = rows1.iter().map(Vec::as_slice).collect();
        let rows2: Vec<&[u8]> = vec![b"const_enum_value"; 128];

        let mut out = Vec::with_capacity(64 * 1024);
        out.extend_from_slice(b"stale bytes that must be cleared");
        let initial_cap = out.capacity();

        let owned1 = encoder
            .encode(EncodeInput::slices(&slices1))
            .expect("encode 1");
        let page1 = encoder
            .encode_into(EncodeInput::slices(&slices1), &mut out)
            .expect("encode_into 1");
        assert_eq!(page1.wire_bytes(), owned1.as_bytes());
        assert_eq!(
            out.capacity(),
            initial_cap,
            "encode_into must not shrink caller buffer"
        );
        FrsePage::open(&out, &DecodeOptions::new().with_require_checksum(true))
            .expect("valid checksummed page");

        // Second encode into the same buffer overwrites cleanly and preserves capacity.
        let owned2 = encoder
            .encode(EncodeInput::slices(&rows2))
            .expect("encode 2");
        let page2 = encoder
            .encode_into(EncodeInput::slices(&rows2), &mut out)
            .expect("encode_into 2");
        assert_eq!(page2.wire_bytes(), owned2.as_bytes());
        assert_eq!(page2.anchor_mode(), AnchorMode::WholeDictionary);
        assert_eq!(
            out.capacity(),
            initial_cap,
            "encode_into must not shrink caller buffer"
        );
    }

    #[test]
    fn frse_encoder_estimate_reports_modes_and_reasonable_sizes() {
        let mut encoder = FrseEncoder::new();

        // Empty block is exactly 16 bytes.
        let empty: &[&[u8]] = &[];
        let empty_est = encoder.estimate(EncodeInput::slices(empty)).expect("empty");
        assert_eq!(empty_est.anchor_mode(), AnchorMode::Direct);
        assert_eq!(empty_est.residual_mode(), ResidualMode::Empty);
        assert_eq!(empty_est.estimated_bytes(), WIRE_HEADER_LEN as u64);

        // All-NULL block.
        let nulls_rows: Vec<&[u8]> = vec![b""; 64];
        let all_null_bm = [0u8; 8];
        let null_est = encoder
            .estimate(EncodeInput::slices(&nulls_rows).with_validity(&all_null_bm))
            .expect("all null");
        assert_eq!(null_est.anchor_mode(), AnchorMode::Direct);
        assert_eq!(null_est.residual_mode(), ResidualMode::Empty);
        let null_buf = encoder
            .encode(EncodeInput::slices(&nulls_rows).with_validity(&all_null_bm))
            .expect("encode all null");
        assert_eq!(
            null_est.estimated_bytes(),
            null_buf.compressed_bytes() as u64
        );

        // Low-cardinality enum -> WholeDictionary + Empty.
        let enums: Vec<&[u8]> = (0..512)
            .map(|i| match i % 4 {
                0 => b"us-east-1-production".as_slice(),
                1 => b"eu-west-1-production".as_slice(),
                2 => b"ap-south-1-production".as_slice(),
                _ => b"sa-east-1-production".as_slice(),
            })
            .collect();
        let enum_est = encoder
            .estimate(EncodeInput::slices(&enums))
            .expect("enum est");
        let enum_buf = encoder
            .encode(EncodeInput::slices(&enums))
            .expect("enum enc");
        assert_eq!(enum_est.anchor_mode(), AnchorMode::WholeDictionary);
        assert_eq!(enum_est.residual_mode(), ResidualMode::Empty);
        assert!(enum_est.estimated_bytes() >= WIRE_HEADER_LEN as u64);
        assert_eq!(
            enum_buf.as_page().anchor_mode(),
            AnchorMode::WholeDictionary
        );

        // High-entropy hex -> Direct + Nibble16.
        let hexes: Vec<Vec<u8>> = (0..512usize)
            .map(|i| {
                let x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x1234_5678;
                let y = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                format!("{x:016x}{y:016x}").into_bytes()
            })
            .collect();
        let hex_slices: Vec<&[u8]> = hexes.iter().map(Vec::as_slice).collect();
        let hex_est = encoder
            .estimate(EncodeInput::slices(&hex_slices))
            .expect("hex est");
        assert_eq!(hex_est.anchor_mode(), AnchorMode::Direct);
        assert_eq!(hex_est.residual_mode(), ResidualMode::Nibble16);
        let hex_buf = encoder
            .encode(EncodeInput::slices(&hex_slices))
            .expect("hex enc");
        let actual = hex_buf.compressed_bytes() as u64;
        assert!(
            hex_est.estimated_bytes().abs_diff(actual) * 10 <= actual,
            "hex estimate {} should be within 10% of actual {actual}",
            hex_est.estimated_bytes()
        );
    }

    #[test]
    fn frse_encoder_estimate_tracks_default_urls() {
        let mut encoder =
            FrseEncoder::with_config(CodecConfig::default().with_whole_dictionary(false));
        let urls: Vec<Vec<u8>> = (0..4096usize)
            .map(|i| {
                format!(
                    "https://shop-{:02}.example.com/v2/catalog/item-{:03}/review/{:04x}?ref=campaign-{:02}",
                    i % 19,
                    (i * 7) % 311,
                    (i * 31) & 0xffff,
                    (i * 13) % 43
                )
                .into_bytes()
            })
            .collect();
        let url_slices: Vec<&[u8]> = urls.iter().map(Vec::as_slice).collect();
        let url_est = encoder
            .estimate(EncodeInput::slices(&url_slices))
            .expect("url est");
        let url_buf = encoder
            .encode(EncodeInput::slices(&url_slices))
            .expect("url enc");
        let url_actual = url_buf.compressed_bytes() as u64;
        assert!(
            url_est.estimated_bytes().abs_diff(url_actual) * 100 <= url_actual * 15,
            "url estimate {} ({:?}/{:?}) should be within 15% of actual {url_actual}",
            url_est.estimated_bytes(),
            url_est.anchor_mode(),
            url_est.residual_mode()
        );
    }

    #[test]
    fn frse_encoder_estimate_is_unbiased_on_prose_and_unique_blocks() {
        let mut encoder = FrseEncoder::with_config(
            CodecConfig::default()
                .with_whole_dictionary(false)
                .with_store_validity(false),
        );

        let vocab: Vec<String> = (0..1800usize).map(|i| format!("word{i:04}")).collect();
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let prose: Vec<Vec<u8>> = (0..12_000usize)
            .map(|_| {
                let mut s = Vec::with_capacity(110);
                for w in 0..12 {
                    rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    let idx = ((rng >> 33) as usize) % vocab.len();
                    if w > 0 {
                        s.push(b' ');
                    }
                    s.extend_from_slice(vocab[idx].as_bytes());
                }
                s
            })
            .collect();
        let prose_slices: Vec<&[u8]> = prose.iter().map(Vec::as_slice).collect();
        let prose_est = encoder
            .estimate(EncodeInput::slices(&prose_slices))
            .expect("prose est");
        let prose_buf = encoder
            .encode(EncodeInput::slices(&prose_slices))
            .expect("prose enc");
        let prose_actual = prose_buf.compressed_bytes() as u64;
        assert_eq!(prose_est.anchor_mode(), prose_buf.as_page().anchor_mode());
        assert_eq!(prose_est.residual_mode(), ResidualMode::Symbol);
        assert!(
            prose_est.estimated_bytes().abs_diff(prose_actual) * 100 <= prose_actual * 8,
            "prose estimate {} must track actual {prose_actual} within 8%",
            prose_est.estimated_bytes(),
        );

        let unique: Vec<Vec<u8>> = (0..16_384usize)
            .map(|i| {
                let a = (i as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
                let b = a.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                format!(
                    "q-{:02}-{} {:04x}-{:04x}-{:08x}",
                    i % 37,
                    vocab[i % 900],
                    (a >> 48) & 0xffff,
                    (b >> 48) & 0xffff,
                    (a ^ b) & 0xffff_ffff
                )
                .into_bytes()
            })
            .collect();
        let unique_slices: Vec<&[u8]> = unique.iter().map(Vec::as_slice).collect();
        let unique_est = encoder
            .estimate(EncodeInput::slices(&unique_slices))
            .expect("unique est");
        let unique_buf = encoder
            .encode(EncodeInput::slices(&unique_slices))
            .expect("unique enc");
        let unique_actual = unique_buf.compressed_bytes() as u64;
        assert!(
            unique_est.estimated_bytes() * 100 >= unique_actual * 92
                && unique_est.estimated_bytes() * 100 <= unique_actual * 108,
            "unique estimate {} must stay within +/-8% of actual {unique_actual}",
            unique_est.estimated_bytes(),
        );
    }

    #[test]
    fn frse_encoder_estimate_rejects_random_binary_overfitting() {
        let mut encoder = FrseEncoder::with_config(
            CodecConfig::default()
                .with_whole_dictionary(false)
                .with_store_validity(false),
        );
        let mut rng = 0x517C_C1B7_2722_0A95u64;
        let random_rows: Vec<Vec<u8>> = (0..8_192usize)
            .map(|_| {
                let mut row = Vec::with_capacity(64);
                for _ in 0..8 {
                    rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    row.extend_from_slice(&rng.to_le_bytes());
                }
                row
            })
            .collect();
        let random_slices: Vec<&[u8]> = random_rows.iter().map(Vec::as_slice).collect();
        let random_est = encoder
            .estimate(EncodeInput::slices(&random_slices))
            .expect("random est");
        let random_buf = encoder
            .encode(EncodeInput::slices(&random_slices))
            .expect("random enc");
        let random_actual = random_buf.compressed_bytes() as u64;
        assert_eq!(random_est.residual_mode(), ResidualMode::Raw);
        assert!(
            random_est.estimated_bytes().abs_diff(random_actual) * 100 <= random_actual * 5,
            "random binary estimate {} must stay within 5% of actual {random_actual}",
            random_est.estimated_bytes(),
        );
    }

    #[test]
    fn frse_encoder_estimate_handles_delta16_and_sparse_nulls() {
        let mut encoder = FrseEncoder::with_config(
            CodecConfig::default()
                .with_whole_dictionary(false)
                .with_store_validity(false),
        );

        let mut sorted_urls: Vec<Vec<u8>> = (0..8_192usize)
            .map(|i| {
                format!(
                    "https://cdn-{:02}.example.com/static/assets/v2/tenant-{:03}/img_{:05}.webp",
                    i % 8,
                    i / 64,
                    i
                )
                .into_bytes()
            })
            .collect();
        sorted_urls.sort();
        let url_slices: Vec<&[u8]> = sorted_urls.iter().map(Vec::as_slice).collect();
        let url_est = encoder
            .estimate(EncodeInput::slices(&url_slices))
            .expect("delta16 est");
        let url_buf = encoder
            .encode(EncodeInput::slices(&url_slices))
            .expect("delta16 enc");
        let url_actual = url_buf.compressed_bytes() as u64;
        assert_eq!(url_est.anchor_mode(), url_buf.as_page().anchor_mode());
        assert!(
            url_est.estimated_bytes().abs_diff(url_actual) * 100 <= url_actual * 15,
            "delta16 estimate {} ({:?}/{:?}) must track actual {url_actual}",
            url_est.estimated_bytes(),
            url_est.anchor_mode(),
            url_est.residual_mode(),
        );

        // 98% sparse NULLs across 32,768 rows.
        let n = 32_768usize;
        let mut validity = vec![0u8; n.div_ceil(8)];
        let sparse_storage: Vec<Vec<u8>> = (0..n)
            .map(|i| {
                if i % 50 == 0 {
                    validity[i / 8] |= 1u8 << (i % 8);
                    format!(
                        "event-log/region-{:02}/shard-{:03}/payload-{i:06}",
                        i % 16,
                        i % 128
                    )
                    .into_bytes()
                } else {
                    Vec::new()
                }
            })
            .collect();
        let sparse_slices: Vec<&[u8]> = sparse_storage.iter().map(Vec::as_slice).collect();
        let sparse_input = EncodeInput::slices(&sparse_slices).with_validity(&validity);
        let sparse_est = encoder.estimate(sparse_input).expect("sparse est");
        let sparse_buf = encoder
            .encode(EncodeInput::slices(&sparse_slices).with_validity(&validity))
            .expect("sparse enc");
        let sparse_actual = sparse_buf.compressed_bytes() as u64;
        assert_eq!(sparse_est.anchor_mode(), sparse_buf.as_page().anchor_mode());
        assert!(
            sparse_est.estimated_bytes().abs_diff(sparse_actual) * 100 <= sparse_actual * 15,
            "sparse-null estimate {} must track actual {sparse_actual}",
            sparse_est.estimated_bytes(),
        );
    }

    #[test]
    fn whole_dictionary_mid_encode_abort_falls_back_cleanly_to_framed() {
        use super::inspect::{AnchorSample, smooth_chunk_count, stratified_chunk_start};
        use super::select::{BlockPlan, WholeDictionaryCandidate, plan_block};
        use crate::DecodeOptions;

        let config = CodecConfig::default();
        let codec = FrseCodec::with_config(config);
        let mk_row = |mut h: u64| -> Vec<u8> {
            (0..12)
                .map(|_| {
                    h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    33 + ((h >> 56) as u8 % 90)
                })
                .collect()
        };

        // Construct blocks whose sampled 64-row chunks repeat strongly (causing Tier 0 to select
        // WholeDictionary), while unsampled rows are all distinct (triggering mid-encode abort and
        // clean re-planning with WholeDictionaryCandidate::Excluded).
        for (row_count, pool) in [(4096usize, 300usize), (4096, 4)] {
            let c_eff = smooth_chunk_count(row_count, row_count, row_count * 12);
            let mut sampled = vec![false; row_count];
            for k in 0..c_eff {
                let s = stratified_chunk_start(row_count, c_eff, k);
                sampled[s..s + 64].fill(true);
            }
            let mut seq = 0usize;
            let storage: Vec<Vec<u8>> = sampled
                .iter()
                .enumerate()
                .map(|(i, &is_s)| {
                    if is_s {
                        let id = seq % pool;
                        seq += 1;
                        mk_row((id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    } else {
                        mk_row((i as u64 + 1_000_000).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                    }
                })
                .collect();
            let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
            let sample = AnchorSample::collect(&SliceRows::new(&refs, None).expect("rows"));
            assert_eq!(
                plan_block(&sample, &config, WholeDictionaryCandidate::Included),
                BlockPlan::WholeDictionary
            );
            let buf = codec.encode(&refs).expect("encode");
            assert_ne!(buf.as_page().anchor_mode(), AnchorMode::WholeDictionary);
            let decoded = FrsePage::open(buf.as_bytes(), &DecodeOptions::new()).expect("wire");
            let (mut bytes, mut offsets) = (Vec::new(), Vec::new());
            decoded.decode().all(&mut bytes, &mut offsets);
            for (i, &exp) in refs.iter().enumerate() {
                assert_eq!(&bytes[offsets[i] as usize..offsets[i + 1] as usize], exp);
            }
        }
    }

    fn extract_symbol_table_wire(buf: &FrseBuf<Vec<u8>>) -> Vec<u8> {
        use crate::page::layout::{ResidualLayout, ValidatedLayout};
        let ValidatedLayout::Framed(f) = buf.as_page().layout else {
            panic!("expected Framed layout");
        };
        let ResidualLayout::Symbol { symbol_table, .. } = f.residuals else {
            panic!("expected Symbol residual");
        };
        symbol_table.slice(buf.as_bytes()).to_vec()
    }

    fn open_and_decode_all(buf: &FrseBuf<Vec<u8>>) -> Vec<Vec<u8>> {
        let page = FrsePage::open(buf.as_bytes(), &DecodeOptions::default())
            .expect("every page must be 100% self-contained and canonically valid");
        let mut data = Vec::new();
        let mut offsets = Vec::new();
        page.decode().all(&mut data, &mut offsets);
        offsets
            .windows(2)
            .map(|w| data[w[0] as usize..w[1] as usize].to_vec())
            .collect()
    }

    #[test]
    fn symbol_long_prefix_tiler_guard_and_validation_pruning() {
        use crate::codecs::symbol::SymbolTable;
        use crate::page::layout::{ResidualLayout, ValidatedLayout};
        use crate::util::wire::WireReader;

        // 1. Mid-row `LongRowTiler` tile guard: repeated 48 B pattern ONLY at offset 600 must NEVER
        //    mine a `LongPrefix`.
        let repeated_mid = "REPEATED_MID_ROW_TILE_PATTERN_NEVER_MINED_AS_LP_";
        let tiled_storage: Vec<Vec<u8>> = (0..64u32)
            .map(|i| {
                let mut row = format!("u{i:03}_").into_bytes();
                row.extend(std::iter::repeat_n(
                    b'a' + u8::try_from(i % 26).expect("mod 26"),
                    595,
                ));
                row.extend_from_slice(repeated_mid.as_bytes());
                row.extend_from_slice(b"_tail_end");
                row
            })
            .collect();
        let tiled_refs: Vec<&[u8]> = tiled_storage.iter().map(Vec::as_slice).collect();
        let tiled_buf = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false))
            .encode(&tiled_refs)
            .expect("encode tiled");
        if let ValidatedLayout::Framed(f) = &tiled_buf.as_page().layout
            && let ResidualLayout::Symbol { symbol_table, .. } = f.residuals
        {
            let mut reader = WireReader::new(symbol_table.slice(tiled_buf.as_bytes()));
            let mut table = SymbolTable::empty();
            table
                .reload_from_wire(&mut reader)
                .expect("read symbol table");
            assert_eq!(table.prefix_count(), 0);
        }

        // 2. Unprofitable rare prefix must prune back to `width_tag & 0x80 == 0`.
        let mut prune_storage: Vec<Vec<u8>> = (0..128usize)
            .map(|i| format!("row_{i:03}_alpha_beta_gamma_delta_epsilon_zeta").into_bytes())
            .collect();
        for idx in [10, 50, 90] {
            prune_storage[idx] =
                format!("rare_twenty_byte_pfx_row_{idx:03}_alpha_beta").into_bytes();
        }
        let prune_refs: Vec<&[u8]> = prune_storage.iter().map(Vec::as_slice).collect();
        let prune_buf = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false))
            .encode(&prune_refs)
            .expect("encode pruned");
        if let ValidatedLayout::Framed(f) = &prune_buf.as_page().layout
            && let ResidualLayout::Symbol { symbol_table, .. } = f.residuals
        {
            let sym_wire = symbol_table.slice(prune_buf.as_bytes());
            assert_eq!(sym_wire[2] & 0x80, 0);
        }
    }

    #[test]
    fn frse_encoder_symbol_cache_reuses_and_retrains_on_drift() {
        let mut enc = FrseEncoder::new();
        let mk_urls = |base: usize| -> Vec<Vec<u8>> {
            const CATS: [&str; 4] = ["books", "music", "video", "games"];
            (base..base + 1024)
                .map(|i| {
                    let h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
                    format!(
                        "https://cdn.service-alpha.example.com/v2/catalog/region-{}/{}/item-{:06}?ref=home&lang=en",
                        h % 19,
                        CATS[(h as usize) % CATS.len()],
                        h % 1_000_000,
                    )
                    .into_bytes()
                })
                .collect()
        };

        let p0 = mk_urls(0);
        let p0_refs: Vec<&[u8]> = p0.iter().map(Vec::as_slice).collect();
        let buf0 = enc
            .encode(EncodeInput::slices(&p0_refs))
            .expect("encode p0");
        assert_eq!(open_and_decode_all(&buf0), p0);

        let p1 = mk_urls(1024);
        let p1_refs: Vec<&[u8]> = p1.iter().map(Vec::as_slice).collect();
        let buf1 = enc
            .encode(EncodeInput::slices(&p1_refs))
            .expect("encode p1");
        assert_eq!(open_and_decode_all(&buf1), p1);
        assert_eq!(
            extract_symbol_table_wire(&buf0),
            extract_symbol_table_wire(&buf1),
            "Page 1 with matching distribution must reuse cached SLOT_SYMBOL_TABLE bytes"
        );

        let p2: Vec<Vec<u8>> = (0..1024)
            .map(|i| {
                format!(
                    "SELECT customer_id, order_total FROM warehouse_orders WHERE status = 'SHIPPED' AND shard = {} AND seq = {i:06};",
                    i % 23
                )
                .into_bytes()
            })
            .collect();
        let p2_refs: Vec<&[u8]> = p2.iter().map(Vec::as_slice).collect();
        let buf2 = enc
            .encode(EncodeInput::slices(&p2_refs))
            .expect("encode p2");
        assert_eq!(open_and_decode_all(&buf2), p2);
        assert_ne!(
            extract_symbol_table_wire(&buf0),
            extract_symbol_table_wire(&buf2)
        );
    }

    #[test]
    fn frse_encoder_symbol_cache_respects_non_ascii_and_delta16() {
        let mut enc = FrseEncoder::new();
        let p0: Vec<Vec<u8>> = (0..1024)
            .map(|i| {
                format!(
                    "https://cdn.service-alpha.example.com/v2/catalog/region-{}/item-{i:06}?ref=home",
                    i % 19
                )
                .into_bytes()
            })
            .collect();
        let p0_refs: Vec<&[u8]> = p0.iter().map(Vec::as_slice).collect();
        let buf0 = enc
            .encode(EncodeInput::slices(&p0_refs))
            .expect("encode p0");
        assert_eq!(open_and_decode_all(&buf0), p0);

        let p1: Vec<Vec<u8>> = (0..1024)
            .map(|i| {
                format!(
                    "https://cdn.service-alpha.example.com/v2/catalog/region-{}/café-résumé-{i:06}?ref=home",
                    i % 19
                )
                .into_bytes()
            })
            .collect();
        let p1_refs: Vec<&[u8]> = p1.iter().map(Vec::as_slice).collect();
        let buf1 = enc
            .encode(EncodeInput::slices(&p1_refs))
            .expect("encode p1");
        assert!(!buf1.as_page().is_ascii());
        assert_eq!(open_and_decode_all(&buf1), p1);
        assert_ne!(
            extract_symbol_table_wire(&buf0),
            extract_symbol_table_wire(&buf1)
        );

        let mut p2: Vec<Vec<u8>> = (0..1024)
            .map(|i| {
                format!(
                    "/var/warehouse/prod/org-{:03}_cluster-{:02}/workspace-{:03}/leaf-{i:06}_snapshot.parquet",
                    i / 16,
                    (i * 7) % 31,
                    i / 8
                )
                .into_bytes()
            })
            .collect();
        p2.sort();
        let p2_refs: Vec<&[u8]> = p2.iter().map(Vec::as_slice).collect();
        let buf2 = enc
            .encode(EncodeInput::slices(&p2_refs))
            .expect("encode p2");
        assert_eq!(open_and_decode_all(&buf2), p2);
    }

    #[test]
    fn frse_encoder_symbol_cache_guards_tiny_page_and_determinism() {
        let mk_urls = |start: usize, count: usize| -> Vec<Vec<u8>> {
            const CATS: [&str; 4] = ["books", "music", "video", "games"];
            (start..start + count)
                .map(|i| {
                    let h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
                    format!(
                        "https://cdn.service-alpha.example.com/v2/catalog/region-{}/{}/item-{:06}?ref=home&lang=en",
                        h % 19,
                        CATS[(h as usize) % CATS.len()],
                        h % 1_000_000,
                    )
                    .into_bytes()
                })
                .collect()
        };

        // 1. Tiny Page 0 (< 8 KiB) must not populate the cache and poison Page 1.
        let mut enc = FrseEncoder::new();
        let tiny = mk_urls(0, 64);
        let tiny_refs: Vec<&[u8]> = tiny.iter().map(Vec::as_slice).collect();
        let buf_tiny = enc
            .encode(EncodeInput::slices(&tiny_refs))
            .expect("encode tiny");
        let big = mk_urls(64, 1024);
        let big_refs: Vec<&[u8]> = big.iter().map(Vec::as_slice).collect();
        let buf_big = enc
            .encode(EncodeInput::slices(&big_refs))
            .expect("encode big");
        assert_ne!(
            extract_symbol_table_wire(&buf_tiny),
            extract_symbol_table_wire(&buf_big),
            "tiny Page 0 (< 8 KiB) must not populate symbol_cache for subsequent large pages"
        );

        // 2. with_symbol_cache(false) and reset_cache() produce byte-identical deterministic output.
        let p0 = mk_urls(0, 1024);
        let p1 = mk_urls(1024, 1024);
        let p0_refs: Vec<&[u8]> = p0.iter().map(Vec::as_slice).collect();
        let p1_refs: Vec<&[u8]> = p1.iter().map(Vec::as_slice).collect();
        let fresh_p1 = FrseCodec::default()
            .encode(&p1_refs)
            .expect("fresh encode p1");

        let mut uncached = FrseEncoder::new().with_symbol_cache(false);
        assert!(!uncached.symbol_cache_enabled());
        let _ = uncached.encode(EncodeInput::slices(&p0_refs)).expect("p0");
        let uncached_p1 = uncached.encode(EncodeInput::slices(&p1_refs)).expect("p1");
        assert_eq!(uncached_p1.as_bytes(), fresh_p1.as_bytes());

        let mut reset_enc = FrseEncoder::new();
        let _ = reset_enc.encode(EncodeInput::slices(&p0_refs)).expect("p0");
        reset_enc.reset_cache();
        let reset_p1 = reset_enc.encode(EncodeInput::slices(&p1_refs)).expect("p1");
        assert_eq!(reset_p1.as_bytes(), fresh_p1.as_bytes());
    }

    #[test]
    fn frse_encoder_symbol_cache_rejects_oversized_table_on_small_trailing_page() {
        const WORDS: [&str; 16] = [
            "Warehouse",
            "Customer",
            "OrderLine",
            "Shipment",
            "Invoice",
            "Catalog",
            "Payment",
            "Tracking",
            "Supplier",
            "Discount",
            "Quantity",
            "Priority",
            "Manifest",
            "Terminal",
            "Dispatch",
            "Checkout",
        ];
        let mut enc_u12 = FrseEncoder::new();
        let large_u12: Vec<Vec<u8>> = (0u64..4096)
            .map(|i| {
                let h = i.wrapping_mul(0x517C_C1B7_2722_0A95) >> 16;
                format!(
                    "{}:{}|{}#{}@{}[{:05}]?z={}&x={}&q={:04}~END!",
                    WORDS[(h as usize) & 15],
                    WORDS[((h >> 4) as usize) & 15],
                    WORDS[((h >> 8) as usize) & 15],
                    (h >> 12) % 199,
                    WORDS[((h >> 16) as usize) & 15],
                    h % 99_999,
                    (h >> 20) % 29,
                    WORDS[((h >> 24) as usize) & 15],
                    (h >> 28) % 9973,
                )
                .into_bytes()
            })
            .collect();
        let large_refs: Vec<&[u8]> = large_u12.iter().map(Vec::as_slice).collect();
        let buf_large = enc_u12
            .encode(EncodeInput::slices(&large_refs))
            .expect("encode large u12");
        let trailing_refs: Vec<&[u8]> = large_u12[..128].iter().map(Vec::as_slice).collect();
        let buf_trailing = enc_u12
            .encode(EncodeInput::slices(&trailing_refs))
            .expect("encode trailing");
        assert_eq!(open_and_decode_all(&buf_trailing), large_u12[..128]);
        assert!(
            extract_symbol_table_wire(&buf_trailing).len()
                < extract_symbol_table_wire(&buf_large).len(),
            "small trailing page must retrain instead of embedding an oversized cached table"
        );
    }

    #[test]
    fn frse_encoder_symbol_cache_preserves_all_ascii_with_unused_non_ascii_long_prefix() {
        // Page 0 has a mix of a non-ASCII LongPrefix group ("café-résumé-...") and an ASCII group
        // ("alpha-omega-..."), so its cached SymbolTable has a non-ASCII LongPrefix entry.
        // Page 1 has ONLY the ASCII group: it can hit the cache and MUST keep is_ascii() == true.
        let mut enc = FrseEncoder::new();
        let p0: Vec<Vec<u8>> = (0u64..1024)
            .map(|i| {
                let h = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
                if i % 2 == 0 {
                    format!(
                        "café-résumé-long-prefix-segment/region-{}/item-{:06}?ref=home",
                        h % 19,
                        h % 1_000_000,
                    )
                    .into_bytes()
                } else {
                    format!(
                        "alpha-omega-long-prefix-segment/region-{}/item-{:06}?ref=home",
                        h % 19,
                        h % 1_000_000,
                    )
                    .into_bytes()
                }
            })
            .collect();
        let p0_refs: Vec<&[u8]> = p0.iter().map(Vec::as_slice).collect();
        let buf0 = enc.encode(EncodeInput::slices(&p0_refs)).expect("p0");
        assert!(!buf0.as_page().is_ascii());

        let p1: Vec<Vec<u8>> = (1024u64..2048)
            .map(|i| {
                let h = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
                format!(
                    "alpha-omega-long-prefix-segment/region-{}/item-{:06}?ref=home",
                    h % 19,
                    h % 1_000_000,
                )
                .into_bytes()
            })
            .collect();
        let p1_refs: Vec<&[u8]> = p1.iter().map(Vec::as_slice).collect();
        let buf1 = enc.encode(EncodeInput::slices(&p1_refs)).expect("p1");
        assert!(
            buf1.as_page().is_ascii(),
            "pure-ASCII Page 1 must preserve FLAG_ALL_ASCII even when cached table has unused non-ASCII entries"
        );
        assert_eq!(open_and_decode_all(&buf1), p1);
    }
}
