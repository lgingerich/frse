//! Per-row calls reject out-of-range ids and short buffers with [`RowError`] on every block
//! layout, instead of panicking or returning another row's data.
//!
//! The row counts are deliberately not multiples of 64: `WholeDict` stores ids in 64-row groups,
//! so ids just past the end land inside the last group's padding and index real dictionary
//! entries unless they are checked.

use frse::{
    AnchorMode, CodecError, DECODE_BUFFER_PADDING, FrseBlock, FrseBlockRef, FrseCodec, ReadOptions,
    RowError,
};

const NUM_ROWS: usize = 100;

fn layouts() -> Vec<(&'static str, FrseBlock)> {
    let codec = FrseCodec::default();
    let encode = |rows: &[String], validity: Option<&[u8]>| {
        let refs: Vec<&[u8]> = rows.iter().map(String::as_bytes).collect();
        codec.encode_nullable(&refs, validity).unwrap()
    };
    let constant: Vec<String> = (0..NUM_ROWS).map(|_| "hello".to_owned()).collect();
    let low_cardinality: Vec<String> = (0..NUM_ROWS).map(|i| format!("status-{}", i % 3)).collect();
    let urls: Vec<String> = (0..NUM_ROWS)
        .map(|i| format!("https://example.com/path/{:08x}/item{i}", i * 7919))
        .collect();
    let hex: Vec<String> = (0..NUM_ROWS as u64)
        .map(|i| format!("{:016x}", i.wrapping_mul(0x9E37_79B9_7F4A_7C15)))
        .collect();
    let mut validity = vec![0xFFu8; NUM_ROWS.div_ceil(8)];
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
fn out_of_range_ids() -> [usize; 5] {
    [
        NUM_ROWS,
        NUM_ROWS + 1,
        NUM_ROWS.div_ceil(64) * 64 - 1,
        NUM_ROWS + 5_000,
        usize::MAX,
    ]
}

/// The error a per-row call must return for out-of-range `index`.
fn oob<T>(index: usize) -> Result<T, RowError> {
    Err(RowError::OutOfBounds {
        index: u32::try_from(index).unwrap_or(u32::MAX),
    })
}

/// The error a call must return when its buffer needs `required` elements.
fn too_small<T>(required: usize) -> Result<T, RowError> {
    Err(RowError::BufferTooSmall {
        required: u32::try_from(required).unwrap_or(u32::MAX),
    })
}

#[test]
fn out_of_range_row_ids_are_rejected_on_every_layout() {
    let mut seen_whole_dict = false;
    let mut seen_framed = false;
    for (label, block) in layouts() {
        assert_eq!(block.num_rows(), NUM_ROWS, "{label}");
        seen_whole_dict |= block.anchor_mode() == AnchorMode::WholeDict;
        seen_framed |= block.anchor_mode() != AnchorMode::WholeDict;
        let wire = block.to_bytes();
        let block_ref = FrseBlockRef::from_bytes(&wire, &ReadOptions::default()).unwrap();
        let mut vec_out = Vec::new();
        let mut slice_out = vec![0u8; 256];

        for row_id in out_of_range_ids() {
            let ctx = format!("{label}, row_id {row_id}");
            assert_eq!(block.byte_len(row_id), oob(row_id), "{ctx}");
            assert_eq!(block.is_valid(row_id), oob(row_id), "{ctx}");
            assert_eq!(block.is_null(row_id), oob(row_id), "{ctx}");
            assert_eq!(block.decode_row(row_id, &mut vec_out), oob(row_id), "{ctx}");
            assert_eq!(
                block.decode_row_into_slice(row_id, &mut slice_out),
                oob(row_id),
                "{ctx}"
            );
            assert_eq!(block.eq(row_id, b"hello"), oob(row_id), "{ctx}");
            assert_eq!(block.ne(row_id, b"hello"), oob(row_id), "{ctx}");
            assert_eq!(block.starts_with(row_id, b"h"), oob(row_id), "{ctx}");
            assert_eq!(block.ends_with(row_id, b"o"), oob(row_id), "{ctx}");
            assert_eq!(block.contains(row_id, b"l"), oob(row_id), "{ctx}");
            assert_eq!(block.contains(row_id, b""), oob(row_id), "{ctx}");
            assert_eq!(block.lt(row_id, b"m"), oob(row_id), "{ctx}");
            assert_eq!(block.le(row_id, b"m"), oob(row_id), "{ctx}");
            assert_eq!(block.gt(row_id, b"m"), oob(row_id), "{ctx}");
            assert_eq!(block.ge(row_id, b"m"), oob(row_id), "{ctx}");
            assert_eq!(block.cmp_bound(row_id, b"m"), oob(row_id), "{ctx}");
            assert_eq!(block.hash_row(row_id), oob(row_id), "{ctx}");
            // Either position, including next to a valid row, a NULL row, and itself.
            for other in [0, 1, row_id] {
                assert_eq!(block.row_eq(row_id, other), oob(row_id), "{ctx}");
                assert_eq!(block.row_eq(other, row_id), oob(row_id), "{ctx}");
                assert_eq!(block.cmp_rows(row_id, other), oob(row_id), "{ctx}");
                assert_eq!(block.cmp_rows(other, row_id), oob(row_id), "{ctx}");
            }
            assert_eq!(block_ref.is_valid(row_id), oob(row_id), "{ctx}");
            assert_eq!(block_ref.is_null(row_id), oob(row_id), "{ctx}");
            if let Some(export) = block.as_whole_dict() {
                assert_eq!(export.id_at(row_id), oob(row_id), "{ctx}");
            }
        }

        // The last in-range row still answers.
        let last = NUM_ROWS - 1;
        assert!(block.byte_len(last).is_ok(), "{label}");
        assert_eq!(block.is_valid(last), Ok(true), "{label}");
        assert_eq!(block.decode_row(last, &mut vec_out), Ok(true), "{label}");
        assert_eq!(block.byte_len(last), Ok(vec_out.len()), "{label}");
    }
    assert!(
        seen_whole_dict && seen_framed,
        "both block layouts must be covered"
    );
}

#[test]
fn short_output_buffers_are_rejected_not_overrun() {
    for (label, block) in layouts() {
        let row_id = NUM_ROWS - 1;
        let len = block.byte_len(row_id).unwrap();
        let exact = len + DECODE_BUFFER_PADDING;

        let mut one_short = vec![0u8; exact - 1];
        assert_eq!(
            block.decode_row_into_slice(row_id, &mut one_short),
            too_small(exact),
            "{label}"
        );
        let mut empty: [u8; 0] = [];
        assert_eq!(
            block.decode_row_into_slice(row_id, &mut empty),
            too_small(exact),
            "{label}"
        );
        let mut enough = vec![0u8; exact];
        assert_eq!(
            block.decode_row_into_slice(row_id, &mut enough),
            Ok(Some(len)),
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

#[test]
fn whole_dict_export_rejects_bad_ids_ranges_and_buffers() {
    let (_, block) = layouts().swap_remove(1);
    let export = block
        .as_whole_dict()
        .expect("low-cardinality rows encode as WholeDict");
    let dict_count = export.dict_count();

    assert!(export.value(dict_count - 1).is_ok());
    assert_eq!(export.value(dict_count), oob(dict_count));
    assert_eq!(export.value(usize::MAX), oob(usize::MAX));

    let mut ids = vec![0u32; NUM_ROWS];
    assert_eq!(export.unpack_ids(&mut ids), Ok(()));
    assert_eq!(
        export.unpack_ids(&mut ids[..NUM_ROWS - 1]),
        too_small(NUM_ROWS)
    );

    assert_eq!(export.unpack_ids_range(90..NUM_ROWS, &mut ids), Ok(()));
    assert_eq!(
        export.unpack_ids_range(90..NUM_ROWS + 1, &mut ids),
        oob(NUM_ROWS + 1)
    );
    #[expect(
        clippy::reversed_empty_ranges,
        reason = "a reversed range is the input under test"
    )]
    let reversed = 10..5;
    assert_eq!(export.unpack_ids_range(reversed, &mut ids), oob(10));
    assert_eq!(export.unpack_ids_range(0..10, &mut ids[..9]), too_small(10));
}

#[test]
fn row_error_keeps_its_number_through_codec_error() {
    let (_, block) = layouts().swap_remove(0);
    let via_question_mark = || -> Result<bool, CodecError> { Ok(block.eq(NUM_ROWS, b"hello")?) };
    assert_eq!(
        via_question_mark(),
        Err(CodecError::Row(RowError::OutOfBounds { index: 100 }))
    );
    // The number survives the conversion and reaches the message.
    assert_eq!(
        via_question_mark().unwrap_err().to_string(),
        "row or dictionary index 100 out of bounds"
    );
    assert_eq!(
        CodecError::from(RowError::BufferTooSmall { required: 69 }).to_string(),
        "output buffer too small: need at least 69"
    );
}
