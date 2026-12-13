#![no_main]

use std::ops::Bound;

use frse::{DecodeOptions, FrseError, FrsePage};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(page) = FrsePage::open(data, &DecodeOptions::default()) else {
        return;
    };
    page.verify_checksum()
        .expect("accepted page must pass verify_checksum");

    let trusted = FrsePage::open_trusted(data).expect("accepted page must open_trusted");
    assert_eq!(trusted.row_count(), page.row_count());
    assert_eq!(trusted.has_nulls(), page.has_nulls());

    let num_rows = page.row_count();
    if num_rows > 0 {
        let err = FrsePage::open(data, &DecodeOptions::new().with_rows_max(num_rows - 1))
            .expect_err("rows_max below row_count must reject");
        assert!(matches!(err, FrseError::LimitExceeded { .. }));
    }
    let total_raw_bytes = page.total_raw_bytes();
    if total_raw_bytes > 0 {
        let err = FrsePage::open(
            data,
            &DecodeOptions::new().with_decoded_bytes_max(total_raw_bytes - 1),
        )
        .expect_err("decoded_bytes_max below total_raw_bytes must reject");
        assert!(matches!(err, FrseError::LimitExceeded { .. }));
    }

    let _ = page.wire_bytes();
    let _ = page.has_nulls();
    let _ = page.prune().might_contain(b"test");
    let _ = page.prune().might_contain_range(
        Bound::Included(b"a".as_slice()),
        Bound::Excluded(b"z".as_slice()),
    );
    let _ = page.prune().might_contain_prefix(b"a");

    // Exercise bounded decode, late materialization, export & query operations on accepted pages.
    if num_rows <= 4096 {
        let _ = page.compute_min_max();
        let mut decoded_data = Vec::new();
        let mut decoded_offsets = Vec::new();
        page.decode().all(&mut decoded_data, &mut decoded_offsets);
        if let Some(wd) = page.whole_dictionary() {
            let mut ids = vec![0u32; num_rows as usize];
            wd.unpack_ids(&mut ids).expect("ids holds num_rows entries");
        }
        let _ = page
            .decode()
            .range(0..num_rows.min(64), &mut decoded_data, &mut decoded_offsets);
        let sample_indices: Vec<u32> = [0, num_rows / 2, num_rows.saturating_sub(1)]
            .into_iter()
            .filter(|&row_idx| row_idx < num_rows)
            .collect();
        let _ = page
            .decode()
            .indices(&sample_indices, &mut decoded_data, &mut decoded_offsets);
        let mut scratch = vec![0u8; 256];
        for &row_idx in &sample_indices {
            let _ = page.decode().row_into(row_idx, &mut scratch);
            let _ = page.rows().byte_len(row_idx);
            let _ = page.rows().eq(row_idx, b"a");
            let _ = page.rows().ne(row_idx, b"a");
        }
        // Ids at and past the end, and a too-small buffer, must be rejected without panicking.
        for row_idx in [num_rows, num_rows + 1, num_rows.div_ceil(64) * 64, u32::MAX] {
            assert!(page.rows().byte_len(row_idx).is_err());
            assert!(page.rows().is_valid(row_idx).is_err());
            assert!(page.rows().eq(row_idx, b"a").is_err());
            assert!(page.rows().ne(row_idx, b"a").is_err());
            assert!(page.decode().row(row_idx, &mut decoded_data).is_err());
            assert!(page.decode().row_into(row_idx, &mut scratch).is_err());
        }
        if num_rows > 0 {
            let _ = page.decode().row_into(0, &mut []);
        }
        let mut bitmap = Vec::new();
        page.filter()
            .eq(b"a", &mut bitmap)
            .expect("no selection mask to reject");
        page.filter()
            .ne(b"a", &mut bitmap)
            .expect("no selection mask to reject");
        page.filter()
            .lt(b"m", &mut bitmap)
            .expect("no selection mask to reject");
        page.filter()
            .le(b"m", &mut bitmap)
            .expect("no selection mask to reject");
        page.filter()
            .gt(b"m", &mut bitmap)
            .expect("no selection mask to reject");
        page.filter()
            .ge(b"m", &mut bitmap)
            .expect("no selection mask to reject");
        page.filter()
            .between(
                Bound::Included(b"a".as_slice()),
                Bound::Included(b"z".as_slice()),
                &mut bitmap,
            )
            .expect("no selection mask to reject");
        page.filter()
            .in_values(&[b"a", b"b"], &mut bitmap)
            .expect("no selection mask to reject");
        page.filter()
            .starts_with(b"a", &mut bitmap)
            .expect("no selection mask to reject");
        page.filter()
            .contains(b"a", &mut bitmap)
            .expect("no selection mask to reject");
        page.filter()
            .ends_with(b"a", &mut bitmap)
            .expect("no selection mask to reject");
        page.filter()
            .ignore_ascii_case()
            .eq(b"a", &mut bitmap)
            .expect("no selection mask to reject");
        page.filter()
            .ignore_ascii_case()
            .starts_with(b"a", &mut bitmap)
            .expect("no selection mask to reject");
        page.filter()
            .ignore_ascii_case()
            .ends_with(b"a", &mut bitmap)
            .expect("no selection mask to reject");
        page.filter()
            .ignore_ascii_case()
            .contains(b"a", &mut bitmap)
            .expect("no selection mask to reject");
        page.filter()
            .is_null(&mut bitmap)
            .expect("no selection mask to reject");
        page.filter()
            .is_not_null(&mut bitmap)
            .expect("no selection mask to reject");
    }
});
