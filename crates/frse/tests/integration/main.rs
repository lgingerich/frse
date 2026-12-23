#![expect(
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    reason = "integration tests intentionally group multi-mode assertions in single test functions"
)]
#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "test helpers panic on bad fixtures; clippy's allow-*-in-tests stopped covering \
              them once this crate moved under crates/"
)]

// Bench-support modules shared with `benches/frse`: the synthetic corpus feeds the codec tests,
// and the Parquet/block baselines are roundtrip-tested here. The tests use only part of them.
#[expect(dead_code, reason = "shared with benches/frse")]
#[path = "../../benches/frse/baselines.rs"]
mod baselines;
#[expect(dead_code, reason = "shared with benches/frse")]
#[path = "../../benches/frse/corpus.rs"]
mod corpus;
#[expect(dead_code, reason = "shared with benches/frse")]
#[path = "../../benches/frse/parquet_codecs.rs"]
mod parquet_codecs;

mod baselines_roundtrip;
mod codec_invariants;
mod columnar_io;
mod complexity_invariants;
mod memory_bounds;
mod nullability;
mod page_parity;
mod property_differential;
mod query_surface;
mod roundtrip;
mod row_bounds;
mod row_lz;
mod wire_golden;
mod wire_safety;

/// Shared fixture tuple: `(label, encoded_buf, expected_rows)`.
pub(crate) type TestBlock = (&'static str, frse::FrseBuf<Vec<u8>>, Vec<Option<Vec<u8>>>);

/// Exact byte length of the compact `16 + 4*k` header + section directory.
pub(crate) fn header_and_dir_len(wire: &[u8]) -> usize {
    16 + 4 * (wire[5].count_ones() as usize)
}

/// Look up `(offset, len)` of compact directory slot `slot` (`0..8`), or `None` if absent.
pub(crate) fn section_span(wire: &[u8], slot: u8) -> Option<(usize, usize)> {
    let mask = wire[5];
    if (mask & (1u8 << slot)) == 0 {
        return None;
    }
    let dir_len = header_and_dir_len(wire);
    let mut offset = dir_len;
    let mut entry_idx = 0usize;
    for s in 0u8..8 {
        if (mask & (1u8 << s)) == 0 {
            continue;
        }
        let pos = 16 + entry_idx * 4;
        let len = u32::from_le_bytes(wire[pos..pos + 4].try_into().unwrap()) as usize;
        if s == slot {
            return Some((offset, len));
        }
        offset += len;
        entry_idx += 1;
    }
    None
}

/// Pack a boolean validity mask into an Arrow-compatible LSB-first byte bitmap.
pub(crate) fn build_validity(mask: &[bool]) -> Vec<u8> {
    let mut bytes = vec![0u8; mask.len().div_ceil(8)];
    for (row_idx, &valid) in mask.iter().enumerate() {
        if valid {
            bytes[row_idx >> 3] |= 1u8 << (row_idx & 7);
        }
    }
    bytes
}

/// Test whether `row_idx` is set in a 64-bit word bitmap.
pub(crate) fn bit_is_set(bitmap: &[u64], row_idx: usize) -> bool {
    ((bitmap[row_idx >> 6] >> (row_idx & 63)) & 1) != 0
}

/// Standard codec configurations exercised by roundtrip and wire-safety tests (3 tiers under
/// `ablation`, or the single default configuration otherwise to avoid redundant triple runs).
#[cfg(feature = "ablation")]
pub(crate) fn test_configs() -> [frse::CodecConfig; 3] {
    [
        test_config(256, 2),
        test_config(1024, 3),
        test_config(4096, 4),
    ]
}

/// Standard codec configuration exercised by roundtrip and wire-safety tests without `ablation`.
#[cfg(not(feature = "ablation"))]
pub(crate) fn test_configs() -> [frse::CodecConfig; 1] {
    [frse::CodecConfig::default()]
}

/// Deterministic Knuth LCG PRNG for integration test fixtures.
pub(crate) struct TestRng(u64);

impl TestRng {
    pub(crate) const fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    pub(crate) fn next_hex(&mut self, len: usize) -> Vec<u8> {
        (0..len)
            .map(|_| b"0123456789abcdef"[(self.next_u64() >> 60) as usize])
            .collect()
    }
}

/// Build a [`frse::CodecConfig`] from values the test knows are in range.
#[cfg(feature = "ablation")]
fn test_config(symbols_max: u16, train_rounds: u8) -> frse::CodecConfig {
    frse::CodecConfig::default()
        .with_symbols_max(symbols_max)
        .and_then(|config| config.with_train_rounds(train_rounds))
        .unwrap()
}

/// Build the default [`frse::CodecConfig`] when `ablation` overrides are disabled.
#[cfg(not(feature = "ablation"))]
fn test_config(_symbols_max: u16, _train_rounds: u8) -> frse::CodecConfig {
    frse::CodecConfig::default()
}
