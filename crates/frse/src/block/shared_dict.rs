//! Pure byte-serializable cross-page shared symbol dictionary ([`FrseSharedDict`]).
//!
//! Analogous to `ZSTD_CDict` or a Parquet `DICTIONARY_PAGE`, [`FrseSharedDict`] lets columnar
//! formats (Parquet, Vortex, Lance, DuckDB, Polars, Velox) train one phrase dictionary across a
//! column chunk or row group, store its opaque bytes (`"FRSD"` v1) once in format metadata, and
//! reference it from any number of `FRSE` pages encoded with `FLAG_EXTERNAL_SYMBOL_TABLE`.
//!
//! Pages encoded with a shared dictionary stay 100% compatible with adaptive framing: any page
//! that prefers `WholeDictionary`, `Radix`, `Raw`, or a local `SymbolTable` (for example on a
//! distribution shift) automatically emits a self-contained page and still opens seamlessly via
//! [`FrsePage::open_with_dict`](crate::FrsePage::open_with_dict).

use std::sync::Arc;

use crate::block::{EncodeInput, FrseEncoder};
use crate::codecs::symbol::{EncodeScratch, PreparedSymbolEncoder, SymbolTable, SymbolWidth};
use crate::config::CodecConfig;
use crate::errors::FrseError;
use crate::util::input::RowSource;
use crate::util::wire::WireReader;

const FRSD_MAGIC: [u8; 4] = *b"FRSD";
const FRSD_VERSION: u8 = 1;
const FRSD_HEADER_LEN: usize = 12;

/// Pure byte-serializable shared symbol dictionary for encoding and decoding multiple `FRSE`
/// pages against a single amortized phrase table (`Send + Sync`).
///
/// # Wire Format (`"FRSD"` v1)
///
/// ```text
/// [0..4]   magic      = b"FRSD"
/// [4]      version    = 1
/// [5]      flags      = 0 (reserved, must be zero)
/// [6..8]   reserved   = 0u16 LE (must be zero)
/// [8..12]  dict_id    = crc32c(symbol_table_wire) (u32 LE)
/// [12..]   symbol_table_wire (canonical SymbolTable wire encoding)
/// ```
///
/// # Example
///
/// ```
/// use frse::{DecodeOptions, EncodeInput, FrseCodec, FrseEncoder, FrsePage, FrseSharedDict};
///
/// let sample = [
///     b"https://api.example.com/v1/users/1001".as_slice(),
///     b"https://api.example.com/v1/users/1002",
///     b"https://api.example.com/v1/orders/9001",
/// ];
/// let dict = FrseSharedDict::train(EncodeInput::slices(&sample), &FrseCodec::default().config())?;
///
/// // Persist and reload from raw bytes (e.g. Parquet/Vortex column-chunk metadata).
/// let reloaded = FrseSharedDict::from_bytes(dict.as_bytes())?;
/// assert_eq!(reloaded.id(), dict.id());
///
/// let mut encoder = FrseEncoder::new();
/// let wire = encoder.encode_with_dict(EncodeInput::slices(&sample), &reloaded)?;
/// let page = FrsePage::open_with_dict(&wire, &reloaded, &DecodeOptions::default())?;
/// assert_eq!(page.row_count(), 3);
/// # Ok::<(), frse::FrseError>(())
/// ```
#[derive(Debug, Clone)]
pub struct FrseSharedDict {
    wire: Vec<u8>,
    id: u32,
    encoder: Arc<PreparedSymbolEncoder>,
}

const _: () = {
    fn assert_send_sync<T: Send + Sync>() {}
    let _ = assert_send_sync::<FrseSharedDict>;
};

impl FrseSharedDict {
    /// Train a shared symbol dictionary on `input` using `config`.
    ///
    /// When `config.symbols_max() > 256` (the default `U12` budget), all 256 single-byte fallback
    /// symbols are always reserved so [`Self::covers_all_bytes`] is `true` and every future page
    /// can be encoded without byte-coverage misses.
    ///
    /// # Errors
    /// Returns [`FrseError::InvalidInput`] if `input` has invalid offsets, views, or validity
    /// bounds, or [`FrseError::LimitExceeded`] if block limits are exceeded.
    pub fn train(input: EncodeInput<'_>, config: &CodecConfig) -> Result<Self, FrseError> {
        FrseEncoder::with_config(*config).train_shared_dict(input)
    }

    /// Deserialize and validate a shared dictionary from `"FRSD"` v1 wire bytes.
    ///
    /// Verifies magic, version, reserved header fields, CRC32C `dict_id`, and canonical
    /// `SymbolTable` structure, then builds the reusable phrase encoder index once.
    ///
    /// # Errors
    /// Returns [`FrseError::Truncated`], [`FrseError::InvalidHeader`],
    /// [`FrseError::ChecksumMismatch`], or [`FrseError::CorruptBlock`] if the bytes are invalid.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FrseError> {
        if bytes.len() < FRSD_HEADER_LEN {
            return Err(FrseError::Truncated {
                expected: FRSD_HEADER_LEN as u64,
                actual: bytes.len() as u64,
            });
        }
        if bytes[0..4] != FRSD_MAGIC
            || bytes[4] != FRSD_VERSION
            || bytes[5] != 0
            || bytes[6] != 0
            || bytes[7] != 0
        {
            return Err(FrseError::InvalidHeader);
        }
        let expected_id = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let payload = &bytes[FRSD_HEADER_LEN..];
        let actual_id = ::crc32c::crc32c(payload);
        if actual_id != expected_id {
            return Err(FrseError::ChecksumMismatch {
                expected: expected_id,
                actual: actual_id,
            });
        }
        let mut reader = WireReader::new(payload);
        let mut table = SymbolTable::empty();
        table.reload_from_wire(&mut reader)?;
        reader.finish()?;
        if table.body_count() == 0 {
            return Err(FrseError::CorruptBlock {
                detail: "FRSD shared dictionary cannot have an empty symbol table",
            });
        }
        let encoder = Arc::new(PreparedSymbolEncoder::from_table(Arc::new(table)));
        Ok(Self {
            wire: bytes.to_vec(),
            id: expected_id,
            encoder,
        })
    }

    /// Train directly from a validated [`RowSource`] reusing `scratch`.
    pub(in crate::block) fn train_from_source<'a, R: RowSource<'a>>(
        rows: &R,
        config: &CodecConfig,
        scratch: &mut EncodeScratch,
    ) -> Result<Self, FrseError> {
        let mine_long_prefixes = config.allow_long_prefix();
        let table = SymbolTable::train_shared(rows, config, mine_long_prefixes, scratch).ok_or(
            FrseError::InvalidInput {
                detail: "cannot train shared dictionary on empty or all-null input",
            },
        )?;
        Ok(Self::from_table(table))
    }

    fn from_table(table: Arc<SymbolTable>) -> Self {
        table.assert_wire_rules();
        let mut wire = Vec::with_capacity(FRSD_HEADER_LEN + 256);
        wire.extend_from_slice(&FRSD_MAGIC);
        wire.push(FRSD_VERSION);
        wire.push(0);
        wire.extend_from_slice(&0u16.to_le_bytes());
        wire.extend_from_slice(&0u32.to_le_bytes());
        table.write_wire(&mut wire);
        let id = ::crc32c::crc32c(&wire[FRSD_HEADER_LEN..]);
        wire[8..12].copy_from_slice(&id.to_le_bytes());
        let encoder = Arc::new(PreparedSymbolEncoder::from_table(table));
        Self { wire, id, encoder }
    }

    /// Borrow the canonical `"FRSD"` v1 serialized wire bytes of this shared dictionary.
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.wire
    }

    /// Deterministic 32-bit CRC32C content identifier of this shared dictionary.
    #[inline]
    #[must_use]
    pub const fn id(&self) -> u32 {
        self.id
    }

    /// Total number of active symbols (body phrases plus optional token-0 long prefixes).
    #[inline]
    #[must_use]
    pub fn symbol_count(&self) -> u16 {
        self.encoder.table().symbol_count()
    }

    /// Code width (`U8` or `U12`) of this shared dictionary.
    #[inline]
    #[must_use]
    pub fn symbol_width(&self) -> SymbolWidth {
        self.encoder.table().width()
    }

    /// Returns `true` iff every possible byte value (`0x00..=0xFF`) has a single-byte fallback
    /// entry in this dictionary (always `true` when trained with `symbols_max > 256`).
    #[inline]
    #[must_use]
    pub fn covers_all_bytes(&self) -> bool {
        self.encoder.covers_all_bytes()
    }

    /// Borrow the pre-parsed [`SymbolTable`] directly (zero TLS lookup, zero wire parsing).
    #[inline(always)]
    pub(in crate::block) fn symbol_table(&self) -> &SymbolTable {
        self.encoder.table()
    }

    /// Borrow the pre-built [`PreparedSymbolEncoder`] for zero-training page encoding.
    #[inline(always)]
    pub(in crate::block) fn prepared_encoder(&self) -> &PreparedSymbolEncoder {
        &self.encoder
    }

    /// Returns `true` iff this dictionary contains at least one token-0 `LongPrefix` starting with
    /// `prefix` (so stripping `prefix` as a page `const_prefix` would break `LongPrefix` matches).
    #[inline]
    pub(in crate::block) fn has_long_prefix_starting_with(&self, prefix: &[u8]) -> bool {
        let table = self.symbol_table();
        if prefix.is_empty() || !table.has_long_prefixes() {
            return false;
        }
        (0..usize::from(table.prefix_count())).any(|pi| table.long_prefix(pi).starts_with(prefix))
    }
}
