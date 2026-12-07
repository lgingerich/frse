//! Per-row calls reject out-of-range ids and short buffers with [`RowError`] on every block
//! layout, instead of panicking or returning another row's data.
//!
//! The row counts are deliberately not multiples of 64: `WholeDictionary` stores ids in 64-row
//! groups, so ids just past the end land inside the last group's padding and index real dictionary
//! entries unless they are checked.

use frse::{
    AnchorMode, CodecError, DECODE_BUFFER_PADDING, FrseBlock, FrseBlockRef, FrseCodec, ReadOptions,
    RowError,
};

const NUM_ROWS: u32 = 100;

fn layouts() -> Vec<(&'static str, FrseBlock)> {
    let codec = FrseCodec::default();
    let encode = |rows: &[String], validity: Option<&[u8]>| {
        let refs: Vec<&[u8]> = rows.iter().map(String::as_bytes).collect();
        codec.encode_nullable(&refs, validity).unwrap()
    };
    let constant: Vec<String> = (0..NUM_ROWS).map(|_| "hello".to_owned()).collect();
    let low_cardinality: Vec<String> = (0..NUM_ROWS)
        .map(|row_idx| format!("status-{}", row_idx % 3))
        .collect();
    let urls: Vec<String> = (0..NUM_ROWS)
        .map(|row_idx| {
            format!(
                "https://example.com/path/{:08x}/item{row_idx}",
                row_idx * 7919
            )
        })
        .collect();
    let hex: Vec<String> = (0..u64::from(NUM_ROWS))
        .map(|row_idx| format!("{:016x}", row_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15)))
        .collect();
    let mut validity = vec![0xFFu8; NUM_ROWS.div_ceil(8) as usize];
    validity[0] = 0b1111_1101;
    vec![
        ("constant", encode(&constant, None)),
        ("low cardinality", encode(&low_cardinality, None)),
        ("constant nullable", encode(&constant, Some(&validity))),
        ("urls", encode(&urls, None)),
        ("urls nullable", encode(&urls, Some(&validity))),
        ("hex ids", encode(&hex, None)),
    ]
}

/// Ids at the end, just past it, at the end of the last 64-row group, and far past it.
fn out_of_range_ids() -> [u32; 5] {
    [
        NUM_ROWS,
        NUM_ROWS + 1,
        NUM_ROWS.div_ceil(64) * 64 - 1,
        NUM_ROWS + 5_000,
        u32::MAX,
    ]
}

/// The error a per-row call must return for out-of-range `index`.
fn out_of_bounds_error<T>(id: u32) -> Result<T, RowError> {
    Err(RowError::IdOutOfBounds { id })
}

fn range_out_of_bounds_error<T>(range: std::ops::Range<u32>) -> Result<T, RowError> {
    Err(RowError::RangeOutOfBounds {
        start: range.start,
        end: range.end,
    })
}

/// The error a call must return when its buffer needs `required` elements.
fn buffer_too_small_error<T>(required: usize) -> Result<T, RowError> {
    Err(RowError::BufferTooSmall {
        required: required as u64,
    })
}

/// Out-of-range row ids (at `row_count`, past padding, and `u32::MAX`) return
/// `RowError::IdOutOfBounds` on every per-row `FrseBlock` and `FrseBlockRef` method across all
/// layouts.
#[test]
fn out_of_range_row_ids_are_rejected_on_every_layout() {
    let mut seen_whole_dict = false;
    let mut seen_framed = false;
    for (label, block) in layouts() {
        assert_eq!(block.row_count(), NUM_ROWS, "{label}");
        seen_whole_dict |= block.anchor_mode() == AnchorMode::WholeDictionary;
        seen_framed |= block.anchor_mode() != AnchorMode::WholeDictionary;
        let wire = block.to_bytes();
        let block_ref = FrseBlockRef::from_bytes_trusted(&wire, &ReadOptions::default()).unwrap();
        let mut vec_out = Vec::new();
        let mut slice_out = vec![0u8; 256];

        for row_id in out_of_range_ids() {
            let context = format!("{label}, row_id {row_id}");
            assert_eq!(
                block.byte_len(row_id),
                out_of_bounds_error(row_id),
                "{context}"
            );
            assert_eq!(
                block.is_valid(row_id),
                out_of_bounds_error(row_id),
                "{context}"
            );
            assert_eq!(
                block.is_null(row_id),
                out_of_bounds_error(row_id),
                "{context}"
            );
            assert_eq!(
                block.decode_row(row_id, &mut vec_out),
                out_of_bounds_error(row_id),
                "{context}"
            );
            assert_eq!(
                block.decode_row_into_slice(row_id, &mut slice_out),
                out_of_bounds_error(row_id),
                "{context}"
            );
            assert_eq!(
                block.eq(row_id, b"hello"),
                out_of_bounds_error(row_id),
                "{context}"
            );
            assert_eq!(
                block.ne(row_id, b"hello"),
                out_of_bounds_error(row_id),
                "{context}"
            );
            assert_eq!(
                block.starts_with(row_id, b"h"),
                out_of_bounds_error(row_id),
                "{context}"
            );
            assert_eq!(
                block.ends_with(row_id, b"o"),
                out_of_bounds_error(row_id),
                "{context}"
            );
            assert_eq!(
                block.contains(row_id, b"l"),
                out_of_bounds_error(row_id),
                "{context}"
            );
            assert_eq!(
                block.contains(row_id, b""),
                out_of_bounds_error(row_id),
                "{context}"
            );
            assert_eq!(
                block.lt(row_id, b"m"),
                out_of_bounds_error(row_id),
                "{context}"
            );
            assert_eq!(
                block.le(row_id, b"m"),
                out_of_bounds_error(row_id),
                "{context}"
            );
            assert_eq!(
                block.gt(row_id, b"m"),
                out_of_bounds_error(row_id),
                "{context}"
            );
            assert_eq!(
                block.ge(row_id, b"m"),
                out_of_bounds_error(row_id),
                "{context}"
            );
            assert_eq!(
                block.compare_bound(row_id, b"m"),
                out_of_bounds_error(row_id),
                "{context}"
            );
            assert_eq!(
                block.hash_row(row_id),
                out_of_bounds_error(row_id),
                "{context}"
            );
            assert_eq!(
                block.decode_row_exact(row_id, &mut slice_out),
                out_of_bounds_error(row_id),
                "{context}"
            );
            // Either position, including next to a valid row, a NULL row, and itself.
            for other in [0, 1, row_id] {
                assert_eq!(
                    block.row_eq(row_id, other),
                    out_of_bounds_error(row_id),
                    "{context}"
                );
                assert_eq!(
                    block.row_eq(other, row_id),
                    out_of_bounds_error(row_id),
                    "{context}"
                );
                assert_eq!(
                    block.compare_rows(row_id, other),
                    out_of_bounds_error(row_id),
                    "{context}"
                );
                assert_eq!(
                    block.compare_rows(other, row_id),
                    out_of_bounds_error(row_id),
                    "{context}"
                );
            }
            assert_eq!(
                block_ref.is_valid(row_id),
                out_of_bounds_error(row_id),
                "{context}"
            );
            assert_eq!(
                block_ref.is_null(row_id),
                out_of_bounds_error(row_id),
                "{context}"
            );
            if let Some(export) = block.as_whole_dictionary() {
                assert_eq!(
                    export.id_at(row_id),
                    out_of_bounds_error(row_id),
                    "{context}"
                );
            }
        }

        // The last in-range row still answers.
        let last = NUM_ROWS - 1;
        assert!(block.byte_len(last).is_ok(), "{label}");
        assert_eq!(block.is_valid(last), Ok(true), "{label}");
        assert_eq!(block.decode_row(last, &mut vec_out), Ok(true), "{label}");
        assert_eq!(
            block.byte_len(last),
            Ok(u32::try_from(vec_out.len()).unwrap()),
            "{label}"
        );
    }
    assert!(
        seen_whole_dict && seen_framed,
        "both block layouts must be covered"
    );
}

/// `decode_row_into_slice` and `decode_row_exact` reject buffers one byte short of the required
/// length with `RowError::BufferTooSmall` instead of panicking or overrunning.
#[test]
fn short_output_buffers_are_rejected_not_overrun() {
    for (label, block) in layouts() {
        let row_id = NUM_ROWS - 1;
        let len = block.byte_len(row_id).unwrap() as usize;
        let exact = len + DECODE_BUFFER_PADDING as usize;

        let mut one_short = vec![0u8; exact - 1];
        assert_eq!(
            block.decode_row_into_slice(row_id, &mut one_short),
            buffer_too_small_error(exact),
            "{label}"
        );
        let mut empty: [u8; 0] = [];
        assert_eq!(
            block.decode_row_into_slice(row_id, &mut empty),
            buffer_too_small_error(exact),
            "{label}"
        );
        let mut enough = vec![0u8; exact];
        assert_eq!(
            block.decode_row_into_slice(row_id, &mut enough),
            Ok(Some(block.byte_len(row_id).unwrap())),
            "{label}"
        );

        // A NULL row writes nothing, so any buffer is accepted.
        if block.null_count() > 0 {
            assert_eq!(
                block.decode_row_into_slice(1, &mut empty),
                Ok(None),
                "{label}"
            );
        }
    }
}

/// `WholeDictionaryExport` accepts the last valid id/range and rejects out-of-bounds dictionary
/// ids, inverted/past-end ranges, and undersized output slices with typed `RowError`s.
#[test]
fn whole_dict_export_rejects_bad_ids_ranges_and_buffers() {
    let (_, block) = layouts().swap_remove(1);
    let export = block
        .as_whole_dictionary()
        .expect("low-cardinality rows encode as WholeDictionary");
    let dictionary_count = export.dictionary_count();

    assert!(export.value(dictionary_count - 1).is_ok());
    assert_eq!(
        export.value(dictionary_count),
        out_of_bounds_error(dictionary_count)
    );
    assert_eq!(export.value(u32::MAX), out_of_bounds_error(u32::MAX));

    let mut ids = vec![0u32; NUM_ROWS as usize];
    assert_eq!(export.unpack_ids(&mut ids), Ok(()));
    assert_eq!(
        export.unpack_ids(&mut ids[..NUM_ROWS as usize - 1]),
        buffer_too_small_error(NUM_ROWS as usize)
    );

    assert_eq!(export.unpack_ids_range(90..NUM_ROWS, &mut ids), Ok(()));
    assert_eq!(
        export.unpack_ids_range(90..NUM_ROWS + 1, &mut ids),
        range_out_of_bounds_error(90..NUM_ROWS + 1)
    );
    #[expect(
        clippy::reversed_empty_ranges,
        reason = "a reversed range is the input under test"
    )]
    let reversed = 10..5;
    assert_eq!(
        export.unpack_ids_range(reversed.clone(), &mut ids),
        range_out_of_bounds_error(reversed)
    );
    assert_eq!(
        export.unpack_ids_range(0..10, &mut ids[..9]),
        buffer_too_small_error(10)
    );
}

/// `RowError` converts into `CodecError::Row` via `?` while preserving the offending index in both
/// the error variant and its `Display` message.
#[test]
fn row_error_keeps_its_number_through_codec_error() {
    let (_, block) = layouts().swap_remove(0);
    let via_question_mark = || -> Result<bool, CodecError> { Ok(block.eq(NUM_ROWS, b"hello")?) };
    assert_eq!(
        via_question_mark(),
        Err(CodecError::Row(RowError::IdOutOfBounds { id: 100 }))
    );
    // The number survives the conversion and reaches the message.
    assert_eq!(
        via_question_mark().unwrap_err().to_string(),
        "row or dictionary id 100 out of bounds"
    );
    assert_eq!(
        CodecError::from(RowError::BufferTooSmall { required: 69 }).to_string(),
        "output buffer too small: need at least 69"
    );
}

/// Batch calls can fail in other ways too, so they return `CodecError`, but a bad id, range, or
/// buffer is reported through the same `RowError` that per-row calls return, never a second
/// spelling of the same condition.
#[test]
fn batch_calls_report_the_same_row_error_wrapped() {
    fn wrapped<T>(err: Result<T, RowError>) -> Result<T, CodecError> {
        err.map_err(CodecError::Row)
    }
    for (label, block) in layouts() {
        let wire = block.to_bytes();
        let block_ref = FrseBlockRef::from_bytes_trusted(&wire, &ReadOptions::default()).unwrap();
        let (mut decoded_data, mut offsets, mut validity) = (Vec::new(), Vec::new(), Vec::new());
        let past_end = NUM_ROWS + 1;
        let bad_index = NUM_ROWS;

        assert_eq!(
            block.decode_range(0..past_end, &mut decoded_data, &mut offsets),
            wrapped(range_out_of_bounds_error(0..past_end)),
            "{label}"
        );
        assert_eq!(
            block.decode_indices(&[0, bad_index], &mut decoded_data, &mut offsets),
            wrapped(out_of_bounds_error(NUM_ROWS)),
            "{label}"
        );
        assert_eq!(
            block.copy_validity_range(0..past_end, &mut validity),
            wrapped(range_out_of_bounds_error(0..past_end)),
            "{label}"
        );
        assert_eq!(
            block.copy_validity_indices(&[bad_index], &mut validity),
            wrapped(out_of_bounds_error(NUM_ROWS)),
            "{label}"
        );
        assert_eq!(
            block_ref.byte_len(NUM_ROWS),
            wrapped(out_of_bounds_error(NUM_ROWS)),
            "{label}"
        );
        assert_eq!(
            block_ref.decode_row_exact(NUM_ROWS, &mut [0u8; 64]),
            wrapped(out_of_bounds_error(NUM_ROWS)),
            "{label}"
        );

        // Short buffers: the exact-size decode on both views, and the whole-block decode.
        let last = NUM_ROWS - 1;
        let len = block.byte_len(last).unwrap() as usize;
        assert!(len > 0, "{label}");
        let mut one_short = vec![0u8; len - 1];
        assert_eq!(
            block.decode_row_exact(last, &mut one_short),
            buffer_too_small_error(len),
            "{label}"
        );
        assert_eq!(
            block_ref.decode_row_exact(last, &mut one_short),
            wrapped(buffer_too_small_error(len)),
            "{label}"
        );
        let mut exact = vec![0u8; len];
        assert_eq!(
            block.decode_row_exact(last, &mut exact),
            Ok(Some(block.byte_len(last).unwrap())),
            "{label}"
        );

        let required_bytes = usize::try_from(block.decoded_buffer_len()).unwrap();
        let mut bytes = vec![0u8; required_bytes];
        let mut row_offsets = vec![0u32; NUM_ROWS as usize + 1];
        assert_eq!(
            block.decode_all_into(&mut bytes[..required_bytes - 1], &mut row_offsets),
            wrapped(buffer_too_small_error(required_bytes)),
            "{label}"
        );
        assert_eq!(
            block.decode_all_into(&mut bytes, &mut row_offsets[..NUM_ROWS as usize]),
            wrapped(buffer_too_small_error(NUM_ROWS as usize + 1)),
            "{label}"
        );
        assert!(
            block.decode_all_into(&mut bytes, &mut row_offsets).is_ok(),
            "{label}"
        );
    }
}
