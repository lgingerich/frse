//! Core FRSE columnar string page ([`FrseCodec`], [`FrseEncoder`], [`FrseBuf`], [`FrsePage`])
//! over the compact `16 + 4*k`-byte directory-indexed `FRSE` (`version = 1`) wire format.
//!
//! Submodules:
//! - [`codec`]: [`FrseCodec`], [`EncodeInput`], [`AnchorMode`], [`ResidualMode`], and stage
//!   constants (`DELTA16_GROUP_SIZE`).
//! - [`layout`]: Compact `16 + 4*k`-byte `FRSE` (`version = 1`) wire header, section directory,
//!   [`DecodeOptions`], `ValidatedLayout`, and `WireBlockBuilder`.
//! - [`bounds`]: Byte-range emptiness and constant-prefix bound-stripping helpers.
//! - [`pattern`]: SQL `LIKE` / `ILIKE` pattern parser, pruning, and SIMD matcher.
//! - [`repr`]: Core page representation ([`FrsePage`], [`FrseBuf`], [`WholeDictView`]) and
//!   internal section/group views.
//! - [`tile`]: Shared 4-quarter `Symbol` and SIMD `Radix` tile decode kernels.
//! - [`encode`]: Two-stage page encoder (`FrseEncoder`, `emit`, `inspect`, `select`, `estimate`,
//!   `wire_cost`, Stage 1 `anchor`/`radix_prefix`, Stage 2 `residual`).
//! - [`validate`]: Hardened zero-allocation `O(wire_bytes)` canonical validation (`open`).
//! - [`search`]: `O(log D)` sorted-unique dictionary binary search.
//! - [`decode`]: [`PageDecoder`] (`all`, `all_into`, `range`, `append_range`, `indices`, `mask`,
//!   `row`, `row_into`).
//! - [`rows`]: [`PageRows`] (`is_valid`, `byte_len`, `byte_lengths`, `eq`, `ne`).
//! - [`prune`]: [`PagePruner`] (strictly `O(1)` / `O(log D)` non-materializing pruning) and
//!   [`FrsePage::compute_min_max`].
//! - [`filter`]: [`PageFilter`] (vectorized 64-bit bitmap filters with selection-mask pushdown,
//!   ASCII case-insensitive mode, and unified `> 16B` `NfaFilter` 16-byte prefilter).

mod bounds;
mod codec;
mod decode;
mod encode;
mod filter;
mod layout;
mod pattern;
mod prune;
mod repr;
mod rows;
mod search;
mod tile;
mod validate;

#[cfg(test)]
mod tests;

use crate::errors::FrseError;
pub use codec::{AnchorMode, EncodeInput, FrseCodec, ResidualMode};
pub use decode::PageDecoder;
pub use encode::{FrseEncoder, SizeEstimate};
pub use filter::PageFilter;
pub use layout::DecodeOptions;
use layout::ValidatedLayout;
pub use prune::PagePruner;
pub use repr::{FrseBuf, FrsePage, WholeDictView};
pub use rows::PageRows;

impl<'a> FrsePage<'a> {
    /// Open an `FRSE` wire buffer with full canonical validation (`O(wire_bytes)`).
    ///
    /// Enforces `opts.rows_max()`, `opts.decoded_bytes_max()`, optional `opts.require_checksum()`,
    /// trailing CRC32C verification (whenever present), exact section coverage, canonical
    /// `IndexedPackedU32` offsets and sums, embedded `WholeDictionary` `DICT_PAGE` ordering/bounds,
    /// `MiniBlockIdsView` bounds/padding, `Delta16` per-group prefix bounds, `SymbolTable`/stream
    /// lengths, `Radix`/exception canonicality, and `all_ascii` consistency so all subsequent
    /// operations are panic-free.
    ///
    /// # Errors
    /// Returns [`FrseError`] if any header, directory, checksum, limit, or inner-section invariant
    /// fails.
    pub fn open(bytes: &'a [u8], opts: &DecodeOptions) -> Result<Self, FrseError> {
        validate::open(bytes, opts)
    }

    /// Open an `FRSE` wire block in strict `O(1)` time for integrity-verified storage (such as
    /// Vortex `ByteBuffer`, CRC-verified Parquet pages, or trusted `mmap` files).
    ///
    /// Enforces all compact header and section-directory invariants (magic, version, flags,
    /// bounds, contiguous slot layout, and `WholeDictionary` depth `<= 1`) with zero heap
    /// allocations and zero payload copies. Call [`Self::verify_checksum`] if you also want
    /// hardware CRC32C verification.
    ///
    /// # Errors
    /// Returns [`FrseError::InvalidHeader`], [`FrseError::Truncated`], [`FrseError::CorruptBlock`],
    /// or [`FrseError::LimitExceeded`] if the header or section directory is invalid.
    #[inline]
    pub fn open_trusted(bytes: &'a [u8]) -> Result<Self, FrseError> {
        let layout = ValidatedLayout::parse(bytes)?;
        Ok(Self { bytes, layout })
    }

    /// Borrow a vectorized compressed-domain bitmap filter view over this page.
    #[inline(always)]
    #[must_use]
    pub const fn filter(&self) -> PageFilter<'a> {
        PageFilter::new(*self)
    }

    /// Borrow a decoding view over this page (`all`, `range`, `indices`, `mask`, `row`).
    #[inline(always)]
    #[must_use]
    pub const fn decode(&self) -> PageDecoder<'a> {
        PageDecoder::new(*self)
    }

    /// Borrow a scalar per-row metadata and predicate view (`is_valid`, `byte_len`, `eq`).
    #[inline(always)]
    #[must_use]
    pub const fn rows(&self) -> PageRows<'a> {
        PageRows::new(*self)
    }

    /// Borrow a strictly `O(1)` / `O(log D)` non-materializing pruning view over this page.
    #[inline(always)]
    #[must_use]
    pub const fn prune(&self) -> PagePruner<'a> {
        PagePruner::new(*self)
    }

    /// Explicitly compute exact `(min, max)` non-null values over this page under unsigned byte
    /// lexicographic order (`None` if the page has zero valid rows).
    #[must_use]
    pub fn compute_min_max(&self) -> Option<(Vec<u8>, Vec<u8>)> {
        prune::compute_min_max(*self)
    }
}

impl<B: AsRef<[u8]>> FrseBuf<B> {
    /// Validate a wire buffer in full (`O(wire_bytes)`) and wrap `buf`.
    ///
    /// # Errors
    /// Returns [`FrseError`] if any header, checksum, limit, directory, or inner-section check
    /// fails.
    #[inline]
    pub fn open(buf: B, opts: &DecodeOptions) -> Result<Self, FrseError> {
        let page = FrsePage::open(buf.as_ref(), opts)?;
        let layout = page.layout;
        Ok(Self { buf, layout })
    }

    /// Open an owned or refcounted wire buffer in strict `O(1)` time (for trusted/CRC-verified
    /// storage).
    ///
    /// # Errors
    /// Returns [`FrseError`] if the compact header or section directory is invalid.
    #[inline]
    pub fn open_trusted(buf: B) -> Result<Self, FrseError> {
        let layout = ValidatedLayout::parse(buf.as_ref())?;
        Ok(Self { buf, layout })
    }
}
