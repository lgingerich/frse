//! Stateful per-column block encoder ([`ColumnEncoder`]) with sticky mode hints and reusable
//! scratch buffers.

use std::hash::Hasher;
use std::sync::Arc;

use super::residual::ResidualPlan;
use super::select::{
    AnchorChoice, WholeDictionaryCandidate, collect_anchor_sample, mine_frequent_prefixes,
    select_anchor_mode,
};
use super::{EncodeSettings, OwnedRowSource};
use crate::block::{
    AnchorMode, BlockData, CodecScratch, EncodeInput, EncodeOptions, EncodeSource, FrseBlock,
    FrseCodec, PrefixFrame, PrefixIndex, ResidualMode, SharedWholeDictionary,
};
use crate::codecs::symbol::{SeedDictionary, SymbolEncoder, SymbolTable};
use crate::errors::CodecError;
use crate::util::bytes::FastHasher;
use crate::util::input::{FlatRows, OffsetSlice, RowSource, SliceRows};

/// Re-run the full MDL tournament every `REPROBE_INTERVAL` blocks to catch regime shifts toward
/// more compressible data.
const REPROBE_INTERVAL: u32 = 32;

/// Minimum uncompressed byte volume required before recording or enforcing the compression-ratio
/// degradation guard.
const RATIO_GUARD_RAW_BYTES_MIN: usize = 4096;

/// Relative compression-ratio degradation threshold (`+15%`) that invalidates the sticky hint so
/// the next block re-runs the full MDL tournament.
const RATIO_DEGRADATION_FACTOR: f64 = 1.15;

/// Relative compression-ratio improvement threshold (`-25%`) that invalidates the sticky hint so
/// the next block re-runs the full MDL tournament when the column shifts toward a more
/// compressible regime.
const RATIO_IMPROVEMENT_FACTOR: f64 = 0.75;

/// Minimum row count required to record or apply a sticky mode hint (below 16 rows,
/// `select_anchor_mode` always short-circuits to `Direct`).
const HINT_MIN_ROWS: usize = 16;

/// Number of strided rows inspected by lightweight pre-encode drift probes.
const DRIFT_PROBE_ROWS: usize = 32;

/// Maximum head/tail bytes hashed per row during the lightweight pre-encode distinctness probe so
/// 64 KiB rows stay sub-microsecond.
const DRIFT_PROBE_EDGE_BYTES: usize = 128;

/// Lazily initialized cached [`SymbolEncoder`] retained across hinted blocks of a
/// [`ColumnEncoder`]. Single-block columns never pay to construct a `SymbolEncoder`.
#[derive(Debug, Clone)]
enum CachedSymbol {
    Pending(Arc<SymbolTable>),
    Ready(Arc<SymbolEncoder>),
}

impl CachedSymbol {
    fn from_block(block: &FrseBlock, seed: Option<&SeedDictionary>) -> Option<Self> {
        if seed.is_some() || block.external_seed_fingerprint.is_some() {
            return None;
        }
        let table = block.symbol_table.as_ref()?;
        (table.symbol_count() > 0).then(|| Self::Pending(Arc::clone(table)))
    }

    fn symbol_table(&self) -> &Arc<SymbolTable> {
        match self {
            Self::Pending(table) => table,
            Self::Ready(encoder) => encoder.symbol_table(),
        }
    }

    fn encoder_arc(&mut self) -> Arc<SymbolEncoder> {
        match self {
            Self::Ready(encoder) => Arc::clone(encoder),
            Self::Pending(table) => {
                let encoder = Arc::new(SymbolEncoder::from_symbol_table(Arc::clone(table)));
                *self = Self::Ready(Arc::clone(&encoder));
                encoder
            }
        }
    }
}

/// Sticky per-column encoding mode hint cached across blocks by [`ColumnEncoder`].
#[derive(Debug, Clone)]
struct ColumnModeHint {
    anchor_mode: AnchorMode,
    residual_mode: ResidualMode,
    /// Cached sorted, non-empty, prefix-free prefixes when `anchor_mode == PrefixDictionary`.
    prefixes: Vec<Vec<u8>>,
    /// Cached trained `SymbolEncoder` reused on subsequent unseeded hinted blocks (still writing
    /// each block's inline `SymbolTable` to wire).
    cached_symbol: Option<CachedSymbol>,
    /// Baseline `estimated_compressed_bytes / total_raw_bytes` from the last full-tournament probe
    /// on a block with at least [`RATIO_GUARD_RAW_BYTES_MIN`] raw bytes.
    baseline_ratio: Option<f64>,
    /// Whether to run the pre-encode 32-row repetition probe before reusing a non-`WholeDictionary`
    /// hint (disabled if the probed block itself had `<= 50%` distinct sample rows yet still chose
    /// a framed mode, preventing per-block re-probe thrashing on bimodal columns).
    allow_whole_dict_drift_probe: bool,
    /// Number of hinted blocks encoded since the last full-tournament probe.
    blocks_since_probe: u32,
}

impl ColumnModeHint {
    fn from_block(
        block: &FrseBlock,
        seed: Option<&SeedDictionary>,
        allow_whole_dict_drift_probe: bool,
    ) -> Self {
        let anchor_mode = block.anchor_mode();
        let residual_mode = block.residual_mode();
        let prefixes = match &block.data {
            BlockData::Framed {
                prefix:
                    Some(PrefixFrame {
                        anchors,
                        index: PrefixIndex::Dictionary { .. },
                    }),
                ..
            } => (1..anchors.count())
                .map(|anchor_id| anchors.slice(anchor_id).to_vec())
                .collect(),
            _ => Vec::new(),
        };
        let cached_symbol = CachedSymbol::from_block(block, seed);
        let raw_bytes = block.total_raw_bytes() as usize;
        let baseline_ratio = (raw_bytes >= RATIO_GUARD_RAW_BYTES_MIN)
            .then(|| (block.estimated_compressed_bytes() as f64) / (raw_bytes as f64));
        Self {
            anchor_mode,
            residual_mode,
            prefixes,
            cached_symbol,
            baseline_ratio,
            allow_whole_dict_drift_probe,
            blocks_since_probe: 0,
        }
    }
}

/// Stateful per-column block encoder with sticky mode hints and reusable scratch buffers.
///
/// On the first block (and periodically or after a regime shift), runs the full holdout MDL
/// tournament to pick the best anchor framing and residual coding mode, then reuses that winning
/// mode family directly on subsequent blocks without repeating the tournament.
///
/// Safety valves protect compression ratio across regime shifts:
/// - A hinted [`AnchorMode::WholeDictionary`] that exceeds its cardinality or byte budget
///   mid-encode falls back immediately to the full framed tournament and updates the hint.
/// - If a block of at least 4 KiB raw bytes degrades by more than 15% relative to the baseline
///   compression ratio, the hint is invalidated so the next block re-runs the full tournament.
/// - Every 32 blocks, a periodic re-probe runs the full tournament to pick up improvements if the
///   column becomes more compressible.
///
/// For strictly stateless, per-block deterministic encoding, use [`FrseCodec`] directly.
///
/// # Example
///
/// ```
/// use frse::ColumnEncoder;
///
/// let mut encoder = ColumnEncoder::new();
/// let rows: Vec<&[u8]> = vec![b"https://example.com/a", b"https://example.com/b"];
/// let block = encoder.encode(&rows)?;
/// assert_eq!(block.row_count(), 2);
/// # Ok::<(), frse::CodecError>(())
/// ```
#[derive(Debug, Default)]
pub struct ColumnEncoder {
    codec: FrseCodec,
    scratch: CodecScratch,
    hint: Option<ColumnModeHint>,
    last_compression_ratio: Option<f64>,
}

impl ColumnEncoder {
    /// Create a stateful column encoder with default [`FrseCodec`] settings and sticky mode hints
    /// enabled.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a stateful column encoder backed by an explicit [`FrseCodec`] configuration.
    #[must_use]
    pub fn with_codec(codec: FrseCodec) -> Self {
        Self {
            codec,
            scratch: CodecScratch::new(),
            hint: None,
            last_compression_ratio: None,
        }
    }

    /// Return the underlying [`FrseCodec`].
    #[must_use]
    pub const fn codec(&self) -> FrseCodec {
        self.codec
    }

    /// Clear any cached sticky mode hint so the next block runs the full MDL tournament.
    pub fn reset_hint(&mut self) {
        self.hint = None;
    }

    /// Estimated `compressed / raw` ratio of the most recently encoded non-empty block, or `None`
    /// before any non-empty block has been encoded.
    #[must_use]
    pub const fn last_compression_ratio(&self) -> Option<f64> {
        self.last_compression_ratio
    }

    /// Encode a non-nullable slice of string rows, reusing the column's sticky mode hint and
    /// internal [`CodecScratch`].
    ///
    /// # Errors
    /// Returns [`CodecError::LimitExceeded`] if `rows.len()` exceeds
    /// [`BLOCK_ROWS_MAX`](crate::BLOCK_ROWS_MAX) or valid uncompressed bytes exceed
    /// [`BLOCK_UNCOMPRESSED_BYTES_MAX`](crate::BLOCK_UNCOMPRESSED_BYTES_MAX).
    pub fn encode(&mut self, rows: &[&[u8]]) -> Result<FrseBlock, CodecError> {
        self.encode_with(EncodeInput::slices(rows), None)
    }

    /// Encode `input` (slices or flat offset buffer, with optional SQL `NULL` validity bitmap)
    /// using an optional pretrained [`SeedDictionary`], reusing the column's sticky mode hint and
    /// internal [`CodecScratch`].
    ///
    /// # Errors
    /// Returns [`CodecError::InvalidInput`] if offsets are negative, non-monotonic, or out of
    /// bounds of `data`, or if `validity` is shorter than `ceil(row_count / 8)` bytes; returns
    /// [`CodecError::LimitExceeded`] if block dimensions exceed
    /// [`BLOCK_ROWS_MAX`](crate::BLOCK_ROWS_MAX) or
    /// [`BLOCK_UNCOMPRESSED_BYTES_MAX`](crate::BLOCK_UNCOMPRESSED_BYTES_MAX).
    pub fn encode_with(
        &mut self,
        input: EncodeInput<'_>,
        seed: Option<&SeedDictionary>,
    ) -> Result<FrseBlock, CodecError> {
        match input.source {
            EncodeSource::Slices(rows) => {
                let rows_source =
                    SliceRows::new_at(rows, input.validity, input.validity_bit_offset)?;
                Ok(self.encode_source(rows_source, seed))
            }
            EncodeSource::Offsets { data, byte_offsets } => match byte_offsets {
                OffsetSlice::I32(offsets) => {
                    let rows_source =
                        FlatRows::new_at(data, offsets, input.validity, input.validity_bit_offset)?;
                    Ok(self.encode_source(rows_source, seed))
                }
                OffsetSlice::U32(offsets) => {
                    let rows_source =
                        FlatRows::new_at(data, offsets, input.validity, input.validity_bit_offset)?;
                    Ok(self.encode_source(rows_source, seed))
                }
                OffsetSlice::I64(offsets) => {
                    let rows_source =
                        FlatRows::new_at(data, offsets, input.validity, input.validity_bit_offset)?;
                    Ok(self.encode_source(rows_source, seed))
                }
            },
        }
    }

    /// Encode `input` against a [`SharedWholeDictionary`] when every valid row is covered (zero
    /// anchor-table bytes on the wire), falling back automatically to [`Self::encode_with`] if any
    /// row is unseen.
    ///
    /// # Errors
    /// Returns [`CodecError::InvalidInput`] or [`CodecError::LimitExceeded`] if `input` violates
    /// structural or block-capacity preconditions.
    pub fn encode_with_shared_dictionary(
        &mut self,
        input: EncodeInput<'_>,
        dict: &SharedWholeDictionary,
        seed: Option<&SeedDictionary>,
    ) -> Result<FrseBlock, CodecError> {
        if let Some(block) =
            FrseBlock::try_encode_with_shared_dictionary(input, dict, &self.codec.config())?
        {
            self.record_last_ratio(&block);
            return Ok(block);
        }
        self.encode_with(input, seed)
    }

    fn encode_source<'a, R: OwnedRowSource<'a>>(
        &mut self,
        rows: R,
        seed: Option<&SeedDictionary>,
    ) -> FrseBlock {
        let config = self.codec.config();
        let row_count = rows.len();

        // Empty, all-NULL, or tiny blocks bypass and preserve any existing column hint.
        if rows.null_count() == row_count || row_count < HINT_MIN_ROWS {
            let block = FrseBlock::encode_source(
                rows,
                &config,
                EncodeOptions::new()
                    .with_optional_seed(seed)
                    .with_scratch(&mut self.scratch),
            );
            self.record_last_ratio(&block);
            return block;
        }

        let needs_probe = self
            .hint
            .as_ref()
            .is_none_or(|hint| hint.blocks_since_probe >= REPROBE_INTERVAL);
        if needs_probe {
            return self.probe_and_record(rows, seed);
        }

        self.encode_hinted(rows, seed)
    }

    fn record_last_ratio(&mut self, block: &FrseBlock) {
        let raw_bytes = block.total_raw_bytes();
        if raw_bytes > 0 {
            self.last_compression_ratio =
                Some((block.estimated_compressed_bytes() as f64) / f64::from(raw_bytes));
        }
    }

    fn probe_and_record<'a, R: OwnedRowSource<'a>>(
        &mut self,
        rows: R,
        seed: Option<&SeedDictionary>,
    ) -> FrseBlock {
        let config = self.codec.config();
        let sample_repeats_strongly =
            config.allow_whole_dictionary() && probe_shows_strong_repetition(&rows);
        let block = FrseBlock::encode_source(
            rows,
            &config,
            EncodeOptions::new()
                .with_optional_seed(seed)
                .with_scratch(&mut self.scratch),
        );
        self.record_last_ratio(&block);
        let allow_drift_probe =
            block.anchor_mode() == AnchorMode::WholeDictionary || !sample_repeats_strongly;
        self.hint = Some(ColumnModeHint::from_block(&block, seed, allow_drift_probe));
        block
    }

    fn encode_hinted<'a, R: OwnedRowSource<'a>>(
        &mut self,
        rows: R,
        seed: Option<&SeedDictionary>,
    ) -> FrseBlock {
        let config = self.codec.config();
        let check_repetition_drift = config.allow_whole_dictionary()
            && self.hint.as_ref().is_some_and(|hint| {
                hint.anchor_mode != AnchorMode::WholeDictionary && hint.allow_whole_dict_drift_probe
            });
        if check_repetition_drift && probe_shows_strong_repetition(&rows) {
            return self.probe_and_record(rows, seed);
        }
        let cached_symbol = self.cached_symbol_for_hint(seed);
        let settings = EncodeSettings {
            config: &config,
            seed,
            cached_symbol: cached_symbol.as_deref(),
        };
        let uncached = EncodeSettings {
            config: &config,
            seed,
            cached_symbol: None,
        };
        let active = self
            .hint
            .as_ref()
            .expect("encode_hinted is called only with an active hint");
        let plan = ResidualPlan::from_hint(active.residual_mode);

        let block = match active.anchor_mode {
            AnchorMode::WholeDictionary if config.allow_whole_dictionary() => {
                match FrseBlock::encode_whole_dictionary(
                    rows,
                    settings,
                    Some(&mut self.scratch.symbol),
                ) {
                    Ok(block) => block,
                    Err(rows) => return self.fallback_from_whole_dictionary(rows, uncached),
                }
            }
            AnchorMode::Stride8Prefix if config.allow_prefix_framing() => {
                FrseBlock::encode_stride8_prefix(
                    rows,
                    settings,
                    plan,
                    Some(&mut self.scratch.symbol),
                )
            }
            AnchorMode::PrefixDictionary
                if config.allow_prefix_framing() && !active.prefixes.is_empty() =>
            {
                if cached_prefixes_hit_well(&rows, &active.prefixes) {
                    let prefix_refs: Vec<&[u8]> =
                        active.prefixes.iter().map(Vec::as_slice).collect();
                    FrseBlock::encode_prefix_dictionary(
                        rows,
                        &prefix_refs,
                        settings,
                        plan,
                        Some(&mut self.scratch.symbol),
                    )
                } else {
                    return self.reprobe_prefix_dictionary(rows, seed, uncached, plan);
                }
            }
            AnchorMode::Direct => {
                FrseBlock::encode_direct(rows, None, settings, plan, Some(&mut self.scratch.symbol))
            }
            _ => return self.probe_and_record(rows, seed),
        };

        self.update_hint_after_block(&block, seed);
        block
    }

    fn cached_symbol_for_hint(
        &mut self,
        seed: Option<&SeedDictionary>,
    ) -> Option<Arc<SymbolEncoder>> {
        if seed.is_some() {
            return None;
        }
        self.hint
            .as_mut()
            .and_then(|hint| hint.cached_symbol.as_mut())
            .map(CachedSymbol::encoder_arc)
    }

    fn reprobe_prefix_dictionary<'a, R: OwnedRowSource<'a>>(
        &mut self,
        rows: R,
        seed: Option<&SeedDictionary>,
        settings: EncodeSettings<'_>,
        plan: ResidualPlan,
    ) -> FrseBlock {
        let row_count = rows.len();
        let step = (row_count / 512).max(1);
        let mut sample = Vec::with_capacity(row_count.min(512));
        let mut idx = 0usize;
        while idx < row_count && sample.len() < 512 {
            if let Some(row) = rows.row_opt(idx) {
                sample.push(row);
            }
            idx += step;
        }
        let Some(fresh_prefixes) = mine_frequent_prefixes(&sample, row_count) else {
            return self.probe_and_record(rows, seed);
        };
        let owned: Vec<Vec<u8>> = fresh_prefixes.iter().map(|p| p.to_vec()).collect();
        let block = FrseBlock::encode_prefix_dictionary(
            rows,
            &fresh_prefixes,
            settings,
            plan,
            Some(&mut self.scratch.symbol),
        );
        if let Some(active) = self.hint.as_mut() {
            active.prefixes = owned;
        }
        self.update_hint_after_block(&block, seed);
        block
    }

    fn fallback_from_whole_dictionary<'a, R: OwnedRowSource<'a>>(
        &mut self,
        rows: R,
        settings: EncodeSettings<'_>,
    ) -> FrseBlock {
        let sample = collect_anchor_sample(&rows);
        let framed = match select_anchor_mode(
            &sample,
            settings,
            Some(&mut self.scratch.symbol),
            WholeDictionaryCandidate::Excluded,
        ) {
            AnchorChoice::Framed(framed) => framed,
            AnchorChoice::WholeDictionary { .. } => {
                unreachable!("WholeDictionary disabled on fallback selection")
            }
        };
        let block = FrseBlock::encode_framed_choice(
            rows,
            framed,
            &sample.radix,
            settings,
            Some(&mut self.scratch.symbol),
        );
        self.record_last_ratio(&block);
        self.hint = Some(ColumnModeHint::from_block(&block, settings.seed, true));
        block
    }

    fn update_hint_after_block(&mut self, block: &FrseBlock, seed: Option<&SeedDictionary>) {
        self.record_last_ratio(block);
        let Some(active) = self.hint.as_mut() else {
            return;
        };
        if block.residual_mode() != active.residual_mode {
            self.hint = None;
            return;
        }
        let raw_bytes = block.total_raw_bytes() as usize;
        if raw_bytes >= RATIO_GUARD_RAW_BYTES_MIN {
            let ratio = (block.estimated_compressed_bytes() as f64) / (raw_bytes as f64);
            match active.baseline_ratio {
                Some(baseline)
                    if ratio > baseline * RATIO_DEGRADATION_FACTOR
                        || ratio < baseline * RATIO_IMPROVEMENT_FACTOR =>
                {
                    self.hint = None;
                    return;
                }
                None => {
                    active.baseline_ratio = Some(ratio);
                }
                Some(_) => {}
            }
        }
        if seed.is_none()
            && block.external_seed_fingerprint.is_none()
            && let Some(ref table) = block.symbol_table
            && table.symbol_count() > 0
        {
            let same_table = active
                .cached_symbol
                .as_ref()
                .is_some_and(|cached| Arc::ptr_eq(cached.symbol_table(), table));
            if !same_table {
                active.cached_symbol = Some(CachedSymbol::Pending(Arc::clone(table)));
            }
        }
        active.blocks_since_probe += 1;
    }
}

/// Fast stack-only 32-row distinctness probe: returns `true` when at least 16 valid rows are
/// sampled and `<= 50%` of them are distinct (indicating a low-cardinality `WholeDictionary`
/// regime shift in <1 us, zero heap allocation).
fn probe_shows_strong_repetition<'a, R: RowSource<'a>>(rows: &R) -> bool {
    let row_count = rows.len();
    let step = (row_count / DRIFT_PROBE_ROWS).max(1);
    let mut hashes = [0u64; DRIFT_PROBE_ROWS];
    let mut slices: [&[u8]; DRIFT_PROBE_ROWS] = [&[]; DRIFT_PROBE_ROWS];
    let mut checked = 0usize;
    let mut distinct = 0usize;
    let mut idx = 0usize;
    while idx < row_count && checked < DRIFT_PROBE_ROWS {
        if let Some(row) = rows.row_opt(idx) {
            checked += 1;
            let hash = hash_row_fingerprint(row);
            let mut seen = false;
            for i in 0..distinct {
                if hashes[i] == hash && slices[i] == row {
                    seen = true;
                    break;
                }
            }
            if !seen {
                hashes[distinct] = hash;
                slices[distinct] = row;
                distinct += 1;
            }
        }
        idx += step;
    }
    checked >= HINT_MIN_ROWS && distinct * 2 <= checked
}

/// Hash a row's length plus up to `2 * DRIFT_PROBE_EDGE_BYTES` edge bytes so long rows stay O(1).
#[inline]
fn hash_row_fingerprint(row: &[u8]) -> u64 {
    let mut hasher = FastHasher::default();
    hasher.write_usize(row.len());
    if row.len() <= DRIFT_PROBE_EDGE_BYTES * 2 {
        hasher.write(row);
    } else {
        hasher.write(&row[..DRIFT_PROBE_EDGE_BYTES]);
        hasher.write(&row[row.len() - DRIFT_PROBE_EDGE_BYTES..]);
    }
    hasher.finish()
}

/// Fast 32-row probe checking whether cached `PrefixDictionary` prefixes still match at least
/// half of sampled valid rows (catching prefix drift and regime shifts in <1 us).
fn cached_prefixes_hit_well<'a, R: RowSource<'a>>(rows: &R, prefixes: &[Vec<u8>]) -> bool {
    let row_count = rows.len();
    let step = (row_count / 32).max(1);
    let mut checked = 0usize;
    let mut matched = 0usize;
    let mut idx = 0usize;
    while idx < row_count && checked < 32 {
        if let Some(row) = rows.row_opt(idx) {
            checked += 1;
            let pos = prefixes.partition_point(|prefix| prefix.as_slice() <= row);
            if pos > 0 && row.starts_with(&prefixes[pos - 1]) {
                matched += 1;
            }
        }
        idx += step;
    }
    checked > 0 && matched * 2 >= checked
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ReadOptions;

    fn assert_roundtrip(block: &FrseBlock, expected: &[&[u8]]) {
        let wire = block.to_bytes();
        let decoded = FrseBlock::from_bytes(&wire, &ReadOptions::new()).expect("valid wire block");
        assert_eq!(decoded.row_count() as usize, expected.len());
        let (mut data, mut offsets) = (Vec::new(), Vec::new());
        decoded.decode().all(&mut data, &mut offsets);
        for (i, &exp) in expected.iter().enumerate() {
            assert_eq!(
                &data[offsets[i] as usize..offsets[i + 1] as usize],
                exp,
                "row {i} mismatch"
            );
        }
    }

    fn make_whole_dict_block(block_idx: usize, rows: usize) -> Vec<Vec<u8>> {
        const VALUES: &[&[u8]] = &[
            b"UNITED STATES",
            b"GERMANY",
            b"JAPAN",
            b"CANADA",
            b"FRANCE",
            b"BRAZIL",
            b"INDIA",
            b"AUSTRALIA",
        ];
        (0..rows)
            .map(|i| VALUES[(i + block_idx) % VALUES.len()].to_vec())
            .collect()
    }

    fn make_uuid_block(block_idx: usize, rows: usize) -> Vec<Vec<u8>> {
        let mut h = (block_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let hex = b"0123456789abcdef";
        (0..rows)
            .map(|_| {
                let mut out = Vec::with_capacity(36);
                for pos in 0..36 {
                    if matches!(pos, 8 | 13 | 18 | 23) {
                        out.push(b'-');
                    } else {
                        h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        out.push(hex[((h >> 60) & 0xF) as usize]);
                    }
                }
                out
            })
            .collect()
    }

    fn make_url_block(block_idx: usize, rows: usize) -> Vec<Vec<u8>> {
        const PREFIXES: &[&str] = &[
            "https://api.example.com/v2/catalog/items/",
            "https://cdn.example.net/static/assets/images/",
            "https://shop.example.org/orders/fulfillment/",
            "https://metrics.example.io/ingest/telemetry/",
        ];
        (0..rows)
            .map(|i| {
                let p = PREFIXES[(i * 7 + block_idx) % PREFIXES.len()];
                let id = (block_idx * 100_000 + i * 31) % 999_999;
                format!("{p}item-{id:06}-page-{block_idx:02}").into_bytes()
            })
            .collect()
    }

    fn make_sorted_stride8_block(block_idx: usize, rows: usize) -> Vec<Vec<u8>> {
        let mut h = (block_idx as u64 + 3).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let alpha = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
        let groups = rows.div_ceil(8);
        let mut out = Vec::with_capacity(rows);
        for g in 0..groups {
            let mut prefix = Vec::with_capacity(48);
            for _ in 0..48 {
                h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                prefix.push(alpha[((h >> 58) & 63) as usize]);
            }
            for lane in 0..8 {
                if out.len() == rows {
                    break;
                }
                let mut row = prefix.clone();
                row.extend_from_slice(format!("/{g:04}-{lane:02}").as_bytes());
                out.push(row);
            }
        }
        out
    }

    fn make_prose_block(block_idx: usize, rows: usize) -> Vec<Vec<u8>> {
        const WORDS: &[&str] = &[
            "quickly",
            "around",
            "regular",
            "packages",
            "detect",
            "furiously",
            "special",
            "deposits",
            "ironic",
            "theodolites",
            "haggle",
            "slyly",
            "above",
            "final",
            "accounts",
            "sleep",
        ];
        let mut h = (block_idx as u64 + 7).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        (0..rows)
            .map(|_| {
                let mut s = String::with_capacity(64);
                for w in 0..7 {
                    if w > 0 {
                        s.push(' ');
                    }
                    h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    s.push_str(WORDS[((h >> 56) as usize) % WORDS.len()]);
                }
                s.into_bytes()
            })
            .collect()
    }

    fn make_random_raw_block(block_idx: usize, rows: usize) -> Vec<Vec<u8>> {
        let mut h = (block_idx as u64 + 13).wrapping_mul(0xD1B5_4A32_D192_ED03);
        (0..rows)
            .map(|_| {
                (0..40)
                    .map(|_| {
                        h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        (h >> 56) as u8
                    })
                    .collect()
            })
            .collect()
    }

    struct ModeWorkload {
        name: &'static str,
        blocks: Vec<Vec<Vec<u8>>>,
        expected_anchor: AnchorMode,
        expected_residual: Option<ResidualMode>,
    }

    #[test]
    fn column_encoder_roundtrips_every_mode_across_multiple_blocks() {
        let workloads = [
            ModeWorkload {
                name: "whole_dict",
                blocks: (0..4).map(|b| make_whole_dict_block(b, 512)).collect(),
                expected_anchor: AnchorMode::WholeDictionary,
                expected_residual: Some(ResidualMode::Empty),
            },
            ModeWorkload {
                name: "stride8",
                blocks: (0..4).map(|b| make_sorted_stride8_block(b, 512)).collect(),
                expected_anchor: AnchorMode::Stride8Prefix,
                expected_residual: None,
            },
            ModeWorkload {
                name: "prefix_dict",
                blocks: (0..4).map(|b| make_url_block(b, 512)).collect(),
                expected_anchor: AnchorMode::PrefixDictionary,
                expected_residual: None,
            },
            ModeWorkload {
                name: "direct_radix",
                blocks: (0..4).map(|b| make_uuid_block(b, 512)).collect(),
                expected_anchor: AnchorMode::Direct,
                expected_residual: Some(ResidualMode::SkeletonNibble16),
            },
            ModeWorkload {
                name: "direct_symbol",
                blocks: (0..4).map(|b| make_prose_block(b, 512)).collect(),
                expected_anchor: AnchorMode::Direct,
                expected_residual: Some(ResidualMode::Symbol),
            },
            ModeWorkload {
                name: "direct_raw",
                blocks: (0..4).map(|b| make_random_raw_block(b, 512)).collect(),
                expected_anchor: AnchorMode::Direct,
                expected_residual: Some(ResidualMode::Raw),
            },
        ];

        for workload in &workloads {
            let mut encoder = ColumnEncoder::new();
            for (idx, storage) in workload.blocks.iter().enumerate() {
                let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
                let block = encoder.encode(&refs).expect("encode");
                assert_eq!(
                    block.anchor_mode(),
                    workload.expected_anchor,
                    "{} block {idx} anchor mode",
                    workload.name
                );
                if let Some(res) = workload.expected_residual {
                    assert_eq!(
                        block.residual_mode(),
                        res,
                        "{} block {idx} residual mode",
                        workload.name
                    );
                }
                assert_roundtrip(&block, &refs);
            }
        }
    }

    #[test]
    fn column_encoder_handles_regime_shifts_near_stateless_size() {
        let mut sequence: Vec<Vec<Vec<u8>>> = Vec::new();
        for b in 0..10 {
            sequence.push(make_whole_dict_block(b, 512));
        }
        for b in 0..10 {
            sequence.push(make_uuid_block(b, 512));
        }
        for b in 0..10 {
            sequence.push(make_url_block(b, 512));
        }
        for b in 0..10 {
            sequence.push(make_prose_block(b, 512));
        }

        let stateless = FrseCodec::default();
        let mut stateful = ColumnEncoder::new();
        let mut stateless_total = 0u64;
        let mut stateful_total = 0u64;

        for (idx, storage) in sequence.iter().enumerate() {
            let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
            let b_stateless = stateless.encode(&refs).expect("stateless");
            let b_stateful = stateful.encode(&refs).expect("stateful");
            assert_roundtrip(&b_stateful, &refs);
            stateless_total += b_stateless.compressed_bytes();
            stateful_total += b_stateful.compressed_bytes();

            // After each transition block, verify the column encoder converged onto the new regime.
            if idx == 9 {
                assert_eq!(b_stateful.anchor_mode(), AnchorMode::WholeDictionary);
            } else if idx == 19 {
                assert_eq!(b_stateful.anchor_mode(), AnchorMode::Direct);
                assert_eq!(b_stateful.residual_mode(), ResidualMode::SkeletonNibble16);
            } else if idx == 29 {
                assert_eq!(b_stateful.anchor_mode(), AnchorMode::PrefixDictionary);
            } else if idx == 39 {
                assert_eq!(b_stateful.anchor_mode(), AnchorMode::Direct);
                assert_eq!(b_stateful.residual_mode(), ResidualMode::Symbol);
            }
        }

        let overhead_pct =
            ((stateful_total as f64 - stateless_total as f64) / (stateless_total as f64)) * 100.0;
        assert!(
            overhead_pct <= 5.0,
            "stateful total {stateful_total} exceeded stateless {stateless_total} by {overhead_pct:.2}%"
        );
    }

    #[test]
    fn column_encoder_periodic_reprobe_and_reset_hint() {
        let mut encoder = ColumnEncoder::new();

        // Start in Direct + Raw (ratio ~1.0).
        let raw_block = make_random_raw_block(0, 512);
        let raw_refs: Vec<&[u8]> = raw_block.iter().map(Vec::as_slice).collect();
        let b0 = encoder.encode(&raw_refs).expect("raw");
        assert_eq!(b0.anchor_mode(), AnchorMode::Direct);
        assert_eq!(b0.residual_mode(), ResidualMode::Raw);

        // Switch to WholeDictionary data: Raw does not degrade by >15%, so periodic re-probe at
        // REPROBE_INTERVAL must catch the improvement.
        let dict_block = make_whole_dict_block(0, 512);
        let dict_refs: Vec<&[u8]> = dict_block.iter().map(Vec::as_slice).collect();
        let mut caught = false;
        for _ in 0..=REPROBE_INTERVAL {
            let block = encoder.encode(&dict_refs).expect("dict");
            assert_roundtrip(&block, &dict_refs);
            if block.anchor_mode() == AnchorMode::WholeDictionary {
                caught = true;
                break;
            }
        }
        assert!(
            caught,
            "periodic re-probe should catch shift to WholeDictionary"
        );

        // Manual reset_hint forces immediate re-probe on next block.
        encoder.reset_hint();
        let b_after_reset = encoder.encode(&raw_refs).expect("after reset");
        assert_eq!(b_after_reset.anchor_mode(), AnchorMode::Direct);
        assert_eq!(b_after_reset.residual_mode(), ResidualMode::Raw);
    }

    #[test]
    fn column_encoder_caches_symbol_and_retrains_on_unseen_bytes_direct() {
        let mut encoder = ColumnEncoder::new();
        let b0_rows = make_prose_block(0, 512);
        let b1_rows = make_prose_block(1, 512);
        let mut b2_rows = make_prose_block(2, 512);
        b2_rows[17].extend_from_slice(b"\x00caf\xc3\xa9 \xf0\x9f\x9a\x80\xff");
        let mut b3_rows = make_prose_block(3, 512);
        b3_rows[42].extend_from_slice(b"\x00caf\xc3\xa9 \xf0\x9f\x9a\x80\xff");

        let r0: Vec<&[u8]> = b0_rows.iter().map(Vec::as_slice).collect();
        let r1: Vec<&[u8]> = b1_rows.iter().map(Vec::as_slice).collect();
        let r2: Vec<&[u8]> = b2_rows.iter().map(Vec::as_slice).collect();
        let r3: Vec<&[u8]> = b3_rows.iter().map(Vec::as_slice).collect();

        let b0 = encoder.encode(&r0).expect("b0");
        let b1 = encoder.encode(&r1).expect("b1");
        let b2 = encoder.encode(&r2).expect("b2");
        let b3 = encoder.encode(&r3).expect("b3");

        for (block, refs) in [(&b0, &r0), (&b1, &r1), (&b2, &r2), (&b3, &r3)] {
            assert_eq!(block.anchor_mode(), AnchorMode::Direct);
            assert_eq!(block.residual_mode(), ResidualMode::Symbol);
            assert!(block.external_seed_fingerprint.is_none());
            assert_roundtrip(block, refs);
        }

        let t0 = b0.symbol_table.as_ref().expect("b0 symbol table");
        let t1 = b1.symbol_table.as_ref().expect("b1 symbol table");
        let t2 = b2.symbol_table.as_ref().expect("b2 symbol table");
        let t3 = b3.symbol_table.as_ref().expect("b3 symbol table");
        assert!(
            Arc::ptr_eq(t0, t1),
            "matching alphabet block should reuse cached SymbolEncoder/SymbolTable"
        );
        assert!(
            !Arc::ptr_eq(t0, t2),
            "block with unseen bytes must re-train a fresh SymbolTable"
        );
        assert!(
            Arc::ptr_eq(t2, t3),
            "subsequent block with the new alphabet should hit the refreshed cache"
        );
    }

    #[test]
    fn column_encoder_caches_symbol_and_retrains_on_unseen_bytes_prefix() {
        let mut url_encoder = ColumnEncoder::new();
        let u0_rows = make_url_block(0, 512);
        let u1_rows = make_url_block(1, 512);
        let mut u2_rows = make_url_block(2, 512);
        u2_rows[10].extend_from_slice(b"?q=\x00\xff\xc3\xa9");
        let ur0: Vec<&[u8]> = u0_rows.iter().map(Vec::as_slice).collect();
        let ur1: Vec<&[u8]> = u1_rows.iter().map(Vec::as_slice).collect();
        let ur2: Vec<&[u8]> = u2_rows.iter().map(Vec::as_slice).collect();
        let ub0 = url_encoder.encode(&ur0).expect("url b0");
        let ub1 = url_encoder.encode(&ur1).expect("url b1");
        let ub2 = url_encoder.encode(&ur2).expect("url b2");
        for (block, refs) in [(&ub0, &ur0), (&ub1, &ur1), (&ub2, &ur2)] {
            assert_eq!(block.anchor_mode(), AnchorMode::PrefixDictionary);
            assert!(block.external_seed_fingerprint.is_none());
            assert_roundtrip(block, refs);
        }
        if let (Some(t0), Some(t1), Some(t2)) = (
            ub0.symbol_table.as_ref(),
            ub1.symbol_table.as_ref(),
            ub2.symbol_table.as_ref(),
        ) {
            assert!(Arc::ptr_eq(t0, t1), "URL block 1 should reuse cached table");
            assert!(
                !Arc::ptr_eq(t0, t2),
                "URL block 2 with unseen bytes must re-train"
            );
        }
    }

    #[test]
    fn column_encoder_caches_symbol_and_retrains_on_unseen_bytes_whole_dict() {
        let make_long_dict_block = |salt: usize, extra: &[u8]| -> Vec<Vec<u8>> {
            let entries: Vec<Vec<u8>> = (0..64)
                .map(|i| {
                    let mut v = format!(
                        "region-us-east-warehouse-analytics-partition-{:02}-shard-{:02}-bucket",
                        (i + salt) % 64,
                        (i * 3 + salt) % 32
                    )
                    .into_bytes();
                    if i == 0 {
                        v.extend_from_slice(extra);
                    }
                    v
                })
                .collect();
            (0..1024)
                .map(|r| entries[r % entries.len()].clone())
                .collect()
        };
        let mut wd_encoder = ColumnEncoder::new();
        let w0_rows = make_long_dict_block(0, b"");
        let w1_rows = make_long_dict_block(1, b"");
        let w2_rows = make_long_dict_block(2, b"\x00\xff\xf0\x9f\x9a\x80");
        let wr0: Vec<&[u8]> = w0_rows.iter().map(Vec::as_slice).collect();
        let wr1: Vec<&[u8]> = w1_rows.iter().map(Vec::as_slice).collect();
        let wr2: Vec<&[u8]> = w2_rows.iter().map(Vec::as_slice).collect();
        let wb0 = wd_encoder.encode(&wr0).expect("wd b0");
        let wb1 = wd_encoder.encode(&wr1).expect("wd b1");
        let wb2 = wd_encoder.encode(&wr2).expect("wd b2");
        for (block, refs) in [(&wb0, &wr0), (&wb1, &wr1), (&wb2, &wr2)] {
            assert_eq!(block.anchor_mode(), AnchorMode::WholeDictionary);
            assert!(block.external_seed_fingerprint.is_none());
            assert_roundtrip(block, refs);
        }
        let wt0 = wb0.symbol_table.as_ref().expect("wd b0 symbol table");
        let wt1 = wb1.symbol_table.as_ref().expect("wd b1 symbol table");
        let wt2 = wb2.symbol_table.as_ref().expect("wd b2 symbol table");
        assert!(
            Arc::ptr_eq(wt0, wt1),
            "WholeDictionary block 1 should reuse cached anchor SymbolTable"
        );
        assert!(
            !Arc::ptr_eq(wt0, wt2),
            "WholeDictionary block 2 with unseen bytes must re-train anchor SymbolTable"
        );
    }

    #[test]
    fn column_encoder_regime_shift_prose_uuids_urls_binary() {
        let mut sequence: Vec<Vec<Vec<u8>>> = Vec::new();
        for b in 0..10 {
            sequence.push(make_prose_block(b, 512));
        }
        for b in 0..10 {
            sequence.push(make_uuid_block(b, 512));
        }
        for b in 0..10 {
            sequence.push(make_url_block(b, 512));
        }
        for b in 0..10 {
            sequence.push(make_random_raw_block(b, 512));
        }

        let stateless = FrseCodec::default();
        let mut stateful = ColumnEncoder::new();
        let mut stateless_total = 0u64;
        let mut stateful_total = 0u64;

        for (idx, storage) in sequence.iter().enumerate() {
            let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
            let b_stateless = stateless.encode(&refs).expect("stateless");
            let b_stateful = stateful.encode(&refs).expect("stateful");
            assert_roundtrip(&b_stateful, &refs);
            stateless_total += b_stateless.compressed_bytes();
            stateful_total += b_stateful.compressed_bytes();

            if idx == 9 {
                assert_eq!(b_stateful.anchor_mode(), AnchorMode::Direct);
                assert_eq!(b_stateful.residual_mode(), ResidualMode::Symbol);
            } else if idx == 19 {
                assert_eq!(b_stateful.anchor_mode(), AnchorMode::Direct);
                assert_eq!(b_stateful.residual_mode(), ResidualMode::SkeletonNibble16);
            } else if idx == 29 {
                assert_eq!(b_stateful.anchor_mode(), AnchorMode::PrefixDictionary);
            } else if idx == 39 {
                assert_eq!(b_stateful.anchor_mode(), AnchorMode::Direct);
                assert_eq!(b_stateful.residual_mode(), ResidualMode::Raw);
            }
        }

        let overhead_pct =
            ((stateful_total as f64 - stateless_total as f64) / (stateless_total as f64)) * 100.0;
        assert!(
            overhead_pct <= 5.0,
            "stateful total {stateful_total} exceeded stateless {stateless_total} by {overhead_pct:.2}%"
        );
    }

    #[test]
    fn column_encoder_bidirectional_drift_recovers_fast_and_tracks_ratio() {
        let mut encoder = ColumnEncoder::new();
        assert_eq!(encoder.last_compression_ratio(), None);

        // Empty block leaves `last_compression_ratio()` as `None`.
        let empty: [&[u8]; 0] = [];
        let _ = encoder.encode(&empty).expect("empty");
        assert_eq!(encoder.last_compression_ratio(), None);

        // Phase 1: Direct/Symbol prose blocks.
        for b in 0..3 {
            let prose = make_prose_block(b, 512);
            let refs: Vec<&[u8]> = prose.iter().map(Vec::as_slice).collect();
            let block = encoder.encode(&refs).expect("prose");
            assert_eq!(block.anchor_mode(), AnchorMode::Direct);
            assert_eq!(block.residual_mode(), ResidualMode::Symbol);
            assert_roundtrip(&block, &refs);

            let reported = encoder
                .last_compression_ratio()
                .expect("non-empty block records ratio");
            let exact = (block.compressed_bytes() as f64) / f64::from(block.total_raw_bytes());
            assert!(
                reported > 0.0 && reported < 2.0 && (reported - exact).abs() < 0.25,
                "reported ratio {reported:.3} should track exact {exact:.3}"
            );
        }

        // Phase 2: Drift directly to WholeDictionary — must recover within 1-2 blocks (not 32).
        let mut recovered_at = None;
        for b in 0..3 {
            let dict = make_whole_dict_block(b, 512);
            let refs: Vec<&[u8]> = dict.iter().map(Vec::as_slice).collect();
            let block = encoder.encode(&refs).expect("dict");
            assert_roundtrip(&block, &refs);
            if block.anchor_mode() == AnchorMode::WholeDictionary && recovered_at.is_none() {
                recovered_at = Some(b);
            }
        }
        assert!(
            recovered_at.is_some_and(|idx| idx <= 1),
            "expected Direct/Symbol -> WholeDictionary recovery within 1-2 blocks, got {recovered_at:?}"
        );
        let dict_ratio = encoder
            .last_compression_ratio()
            .expect("whole-dict ratio recorded");
        assert!(
            dict_ratio < 0.25,
            "WholeDictionary ratio should be compact, got {dict_ratio:.3}"
        );
    }
}
