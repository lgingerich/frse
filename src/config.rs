//! Numerical and wire-feature configuration parameters for [`FrseCodec`](crate::FrseCodec).

/// Maximum number of rows permitted in a single [`FrseBlock`](crate::FrseBlock) (`u32::MAX`).
///
/// Matches the 4-byte `num_rows: u32` wire header field and keeps in-memory row offsets at
/// 4 bytes/row (`Vec<u32>`). Multi-gigabyte columns should be partitioned into standard
/// 64 KiB–16 MiB pages by the host container for multi-core decode and zone-map pruning.
pub const MAX_BLOCK_ROWS: usize = u32::MAX as usize;

/// Maximum total valid uncompressed byte length permitted in a single
/// [`FrseBlock`](crate::FrseBlock) (`u32::MAX`, ~4 GiB).
///
/// Keeps in-memory `row_out_offsets` and residual `offsets` at 4 bytes/row (`Vec<u32>`) instead
/// of doubling offset metadata to `Vec<u64>`, while exceeding every mainstream columnar page
/// format (Parquet/Arrow `StringArray`/ORC ≤ 2 GiB; Vortex/Lance/DuckDB/ClickHouse use `u32`
/// offsets over 64 KiB–16 MiB pages). Larger columns should be split across multiple blocks by
/// the host container.
pub const MAX_BLOCK_UNCOMPRESSED_BYTES: usize = u32::MAX as usize;

/// Configuration parameters for [`FrseCodec`](crate::FrseCodec).
///
/// All parameters are plain value fields — every block uses the same codec architecture and
/// fast paths regardless of configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodecConfig {
    /// Maximum symbol dictionary capacity (`256..=4096`, default `4096`).
    ///
    /// Values `<= 256` naturally stay in 8-bit (`SymWidth::U8`, `<= 4 KB` L1d-resident) and skip
    /// 12-bit candidate evaluation; larger values allow `SymWidth::U12` up to this cap when it
    /// beats `U8` on total wire bytes.
    pub max_symbols: usize,
    /// Number of pair-merge training rounds (`1..=5`, default `4`).
    ///
    /// Lower values reduce dictionary training time and sample budget at a modest ratio cost;
    /// higher values train deeper phrases up to 16 bytes.
    pub train_rounds: u8,
    /// Emit a trailing 4-byte CRC32C integrity checksum on serialized wire blocks (default `false`).
    ///
    /// Enabled via `ext_flags` bit `1` (`HAS_CHECKSUM`), allowing zero-copy
    /// [`FrseBlockRef::from_bytes_checksummed`](crate::FrseBlockRef::from_bytes_checksummed)
    /// verification on cold/mmap storage pages.
    pub checksum: bool,
}

impl Default for CodecConfig {
    fn default() -> Self {
        Self {
            max_symbols: 4096,
            train_rounds: 4,
            checksum: false,
        }
    }
}

impl CodecConfig {
    /// Enable or disable trailing CRC32C block integrity checksums.
    #[inline]
    #[must_use]
    pub const fn with_checksum(mut self, checksum: bool) -> Self {
        self.checksum = checksum;
        self
    }
}
