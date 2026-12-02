//! Numerical configuration parameters for [`FrseCodec`](crate::FrseCodec).

/// Numerical tuning parameters for [`FrseCodec`](crate::FrseCodec).
///
/// All parameters are pure numerical constants — every block uses the same codec architecture and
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
}

impl Default for CodecConfig {
    fn default() -> Self {
        Self {
            max_symbols: 4096,
            train_rounds: 4,
        }
    }
}
