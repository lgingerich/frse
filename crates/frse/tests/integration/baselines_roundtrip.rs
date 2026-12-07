use crate::baselines::{BaselineBlock, BaselineKind};
use crate::corpus::{Regime, generate_column};

/// Every Parquet baseline codec roundtrips all 8 synthetic regimes across bulk decode and random
/// access, ensuring benchmark comparisons validate byte-exact baselines.
#[test]
fn all_parquet_baselines_roundtrip_all_8_regimes() {
    let mut decoded_data = Vec::new();
    let mut offsets = Vec::new();
    let mut row_buf = Vec::new();

    for regime in Regime::ALL {
        let column = generate_column(regime, 16 * 1024);
        let rows = column.rows();
        for kind in BaselineKind::ALL {
            let block = BaselineBlock::encode(kind, &rows);
            block.decode_all(&mut decoded_data, &mut offsets);
            assert_eq!(offsets.len(), rows.len() + 1, "{kind:?} on {regime:?}");
            for (row_idx, &expected) in rows.iter().enumerate() {
                let start = offsets[row_idx] as usize;
                let end = offsets[row_idx + 1] as usize;
                assert_eq!(
                    &decoded_data[start..end],
                    expected,
                    "decode_all mismatch {kind:?} {regime:?} row {row_idx}"
                );
            }
            // Spot-check random access on first, middle, last rows
            for &row_idx in &[0, rows.len() / 2, rows.len().saturating_sub(1)] {
                block.decode_row(row_idx, &mut row_buf);
                assert_eq!(
                    row_buf.as_slice(),
                    rows[row_idx],
                    "decode_row mismatch {kind:?} {regime:?} row {row_idx}"
                );
            }
        }
    }
}
