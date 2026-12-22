#![no_main]

use std::ops::Bound;

use frse::{DecodeOptions, FrseError, FrsePage};
use frse_arrow::FrsePageArrowExt;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(page) = FrsePage::open(data, &DecodeOptions::default()) else {
        return;
    };
    if page.verify_checksum().is_err() {
        // Unchecksummed pages return MissingChecksum; checksummed pages must pass.
        assert!(matches!(
            page.verify_checksum(),
            Err(FrseError::MissingChecksum)
        ));
    }

    let trusted = FrsePage::open_trusted(data).expect("accepted page must open_trusted");
    assert_eq!(trusted.row_count(), page.row_count());
    assert_eq!(trusted.has_nulls(), page.has_nulls());
    assert_eq!(trusted.total_raw_bytes(), page.total_raw_bytes());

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
    let _ = page.prune().might_contain_like(b"%a%");

    // Exercise bounded decode, pinned, views, mask, query & Arrow surfaces on accepted pages.
    if num_rows <= 4096 && total_raw_bytes <= 1_048_576 {
        let _ = page.compute_min_max();
        let mut decoded_data = Vec::new();
        let mut decoded_offsets = Vec::new();
        page.decode().all(&mut decoded_data, &mut decoded_offsets);
        assert_eq!(decoded_offsets.len(), num_rows as usize + 1);

        let mut vdata = Vec::new();
        let mut views = Vec::new();
        let _ = page.decode().all_views(0, &mut vdata, &mut views);
        assert_eq!(views.len(), num_rows as usize);

        // Pinned decoder must open without error on any validated page.
        let pinned = page
            .into_pinned()
            .expect("validated page must open into_pinned");
        pinned.all(&mut decoded_data, &mut decoded_offsets);
        let _ = pinned.all_views(0, &mut vdata, &mut views);

        if let Some(wd) = page.whole_dictionary() {
            let mut ids = vec![0u32; num_rows as usize];
            wd.unpack_ids(&mut ids).expect("ids holds num_rows entries");
        }
        let end = num_rows.min(64);
        let _ = page
            .decode()
            .range(0..end, &mut decoded_data, &mut decoded_offsets);
        let _ = page
            .decode()
            .range_views(0..end, 0, &mut vdata, &mut views);
        let _ = pinned.range(0..end, &mut decoded_data, &mut decoded_offsets);
        let _ = pinned.range_views(0..end, 0, &mut vdata, &mut views);

        let sample_indices: Vec<u32> = [0, num_rows / 2, num_rows.saturating_sub(1)]
            .into_iter()
            .filter(|&row_idx| row_idx < num_rows)
            .collect();
        let _ = page
            .decode()
            .indices(&sample_indices, &mut decoded_data, &mut decoded_offsets);
        let _ = page
            .decode()
            .indices_views(&sample_indices, 0, &mut vdata, &mut views);
        let _ = pinned.indices(&sample_indices, &mut decoded_data, &mut decoded_offsets);
        let _ = pinned.indices_views(&sample_indices, 0, &mut vdata, &mut views);

        let words = (num_rows as usize).div_ceil(64);
        let sel_mask = vec![0xAAAA_5555_AAAA_5555u64; words];
        let _ = page
            .decode()
            .mask(&sel_mask, &mut decoded_data, &mut decoded_offsets);
        let _ = page
            .decode()
            .mask_views(&sel_mask, 0, &mut vdata, &mut views);

        let mut scratch = vec![0u8; 256];
        for &row_idx in &sample_indices {
            let _ = page.decode().row_into(row_idx, &mut scratch);
            let _ = pinned.row(row_idx, &mut decoded_data);
            let _ = pinned.row_into(row_idx, &mut scratch);
            let _ = page.rows().byte_len(row_idx);
            let _ = page.rows().eq(row_idx, b"a");
            let _ = page.rows().ne(row_idx, b"a");
        }
        for row_idx in [num_rows, num_rows.saturating_add(1), u32::MAX] {
            assert!(page.rows().byte_len(row_idx).is_err());
            assert!(page.rows().is_valid(row_idx).is_err());
            assert!(page.rows().eq(row_idx, b"a").is_err());
            assert!(page.rows().ne(row_idx, b"a").is_err());
            assert!(page.decode().row(row_idx, &mut decoded_data).is_err());
            assert!(page.decode().row_into(row_idx, &mut scratch).is_err());
            assert!(pinned.row(row_idx, &mut decoded_data).is_err());
        }

        // Filters (case-sensitive, ignore_ascii_case, like/ilike, with_row_range, with_selection_mask).
        let mut bitmap = Vec::new();
        page.filter().eq(b"a", &mut bitmap).unwrap();
        page.filter().ne(b"a", &mut bitmap).unwrap();
        page.filter().lt(b"m", &mut bitmap).unwrap();
        page.filter().le(b"m", &mut bitmap).unwrap();
        page.filter().gt(b"m", &mut bitmap).unwrap();
        page.filter().ge(b"m", &mut bitmap).unwrap();
        page.filter()
            .between(
                Bound::Included(b"a".as_slice()),
                Bound::Included(b"z".as_slice()),
                &mut bitmap,
            )
            .unwrap();
        page.filter().in_values(&[b"a", b"b"], &mut bitmap).unwrap();
        page.filter().starts_with(b"a", &mut bitmap).unwrap();
        page.filter().contains(b"a", &mut bitmap).unwrap();
        page.filter().ends_with(b"a", &mut bitmap).unwrap();
        page.filter().like(b"%a_b%", &mut bitmap).unwrap();
        page.filter().ignore_ascii_case().eq(b"a", &mut bitmap).unwrap();
        page.filter().ignore_ascii_case().starts_with(b"a", &mut bitmap).unwrap();
        page.filter().ignore_ascii_case().ends_with(b"a", &mut bitmap).unwrap();
        page.filter().ignore_ascii_case().contains(b"a", &mut bitmap).unwrap();
        page.filter().ignore_ascii_case().like(b"%a_b%", &mut bitmap).unwrap();
        page.filter().is_null(&mut bitmap).unwrap();
        page.filter().is_not_null(&mut bitmap).unwrap();
        page.filter()
            .with_row_range(0..end)
            .with_selection_mask(&sel_mask[..((end as usize).div_ceil(64))])
            .contains(b"a", &mut bitmap)
            .unwrap();

        // Arrow decoders must never panic or UB on any validated page (non-UTF8 returns Err).
        let _ = page.to_binary_array();
        let _ = page.to_binary_view_array();
        let _ = page.to_string_array();
        let _ = page.to_string_view_array();
        let _ = page.to_dictionary_string_array();
        let _ = page.range_to_string_view_array(0..end);
        let _ = page.take_to_string_view_array(&sample_indices);
        let _ = page.mask_to_string_view_array(&sel_mask);
    }
});
