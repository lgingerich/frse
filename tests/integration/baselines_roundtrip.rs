use crate::baselines::{BaselineBlock, BaselineKind};
use crate::corpus::{Regime, generate_column};

#[test]
fn all_parquet_baselines_roundtrip_all_8_regimes() {
    let mut out = Vec::new();
    let mut offsets = Vec::new();
    let mut row_buf = Vec::new();

    for regime in Regime::ALL {
        let col = generate_column(regime, 16 * 1024);
        let rows = col.rows();
        for kind in BaselineKind::ALL {
            let block = BaselineBlock::encode(kind, &rows);
            block.decode_all(&mut out, &mut offsets);
            assert_eq!(offsets.len(), rows.len() + 1, "{kind:?} on {regime:?}");
            for (i, &expected) in rows.iter().enumerate() {
                let s = offsets[i] as usize;
                let e = offsets[i + 1] as usize;
                assert_eq!(
                    &out[s..e],
                    expected,
                    "decode_all mismatch {kind:?} {regime:?} row {i}"
                );
            }
            // Spot-check random access on first, middle, last rows
            for &idx in &[0, rows.len() / 2, rows.len().saturating_sub(1)] {
                block.decode_row(idx, &mut row_buf);
                assert_eq!(
                    row_buf.as_slice(),
                    rows[idx],
                    "decode_row mismatch {kind:?} {regime:?} row {idx}"
                );
            }
        }
    }
}
