//! Internal Arrow array decoding, ByteView construction, offset conversion, and UTF-8 validation.

use std::ops::{ControlFlow, Range};
use std::sync::Arc;

use arrow_array::types::{
    BinaryType, BinaryViewType, ByteArrayType, ByteViewType, LargeBinaryType, LargeUtf8Type,
    StringViewType, UInt32Type, Utf8Type,
};
use arrow_array::{
    BinaryArray, BinaryViewArray, DictionaryArray, GenericByteArray, GenericByteViewArray,
    LargeBinaryArray, LargeStringArray, OffsetSizeTrait, PrimitiveArray, StringArray,
    StringViewArray,
};
use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow_schema::ArrowError;
use frse::{FrseError, FrsePage, WholeDictView};

use crate::errors::FrseArrowError;

// ================================================================================================
// INTERNAL HELPERS
// ================================================================================================

/// Longest value a 16-byte Arrow view stores inline: after the 4-byte length, the other 12 bytes
/// hold the value itself, while a longer value uses them for a 4-byte prefix, buffer index, and
/// offset. Fixed by the Arrow columnar format's "Variable-size Binary View Layout"
/// (`arrow_data::MAX_INLINE_VIEW_LEN`, not a dependency here).
const VIEW_INLINE_LEN_MAX: usize = 12;

/// View of an inline (`<= 12B`) value.
#[inline]
fn encode_inline_byte_view(bytes: &[u8]) -> u128 {
    assert!(
        bytes.len() <= VIEW_INLINE_LEN_MAX,
        "inline Arrow ByteView values are at most 12 bytes"
    );
    let mut raw = [0u8; 16];
    let len = u32::try_from(bytes.len()).expect("inline length is at most 12");
    raw[0..4].copy_from_slice(&len.to_le_bytes());
    raw[4..4 + bytes.len()].copy_from_slice(bytes);
    u128::from_le_bytes(raw)
}

/// View of an out-of-line (`> 12B`) value at `offset` in Arrow buffer 0 (every view array here
/// has at most one data buffer).
#[inline(always)]
fn encode_out_of_line_byte_view(bytes: &[u8], offset: u32, len: u32) -> u128 {
    assert!(
        bytes.len() > VIEW_INLINE_LEN_MAX,
        "out-of-line Arrow ByteView values exceed 12 bytes"
    );
    let prefix = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    u128::from(len) | (u128::from(prefix) << 32) | (u128::from(offset) << 96)
}

/// View of `data[range]` in Arrow buffer 0 (every view array here has at most one data buffer);
/// `range` holds the `u32` offsets FRSE already produced, so the view length needs no narrowing.
#[inline(always)]
fn encode_byte_view(data: &[u8], range: Range<u32>) -> u128 {
    assert!(
        range.start <= range.end,
        "decoded offsets are non-decreasing"
    );
    assert!(
        range.end as usize <= data.len(),
        "decoded offsets end inside the decoded bytes"
    );
    let bytes = &data[range.start as usize..range.end as usize];
    if bytes.len() <= VIEW_INLINE_LEN_MAX {
        encode_inline_byte_view(bytes)
    } else {
        encode_out_of_line_byte_view(bytes, range.start, range.end - range.start)
    }
}

/// Build Arrow byte views from `u32` offsets and report whether any view is out-of-line (`> 12B`).
fn build_views_from_u32_offsets(data: &[u8], byte_offsets: &[u32]) -> (Vec<u128>, bool) {
    let row_count = byte_offsets
        .len()
        .checked_sub(1)
        .expect("decoded row offsets are a prefix-sum array that starts with offsets[0]");
    let mut views = Vec::with_capacity(row_count);
    let mut any_out_of_line = false;
    for pair in byte_offsets.windows(2) {
        let start = pair[0];
        let end = pair[1];
        views.push(encode_byte_view(data, start..end));
        any_out_of_line |= (end - start) as usize > VIEW_INLINE_LEN_MAX;
    }
    assert_eq!(views.len(), row_count, "one view per decoded row");
    (views, any_out_of_line)
}

/// Bits per 64-bit selection-mask word (`u32` form for row-index arithmetic).
const BITMAP_WORD_BITS_U32: u32 = 64;

/// Bits per 64-bit selection-mask word.
const BITMAP_WORD_BITS: usize = BITMAP_WORD_BITS_U32 as usize;

/// High-bit mask covering the 12 inline value bytes (`bytes[4..16]`) of an Arrow ByteView `u128`.
/// When `(view & INLINE_NON_ASCII_MASK) == 0`, every inline byte is pure ASCII (`< 0x80`).
const INLINE_NON_ASCII_MASK: u128 = 0x8080_8080_8080_8080_8080_8080_0000_0000;

/// Sentinel key in [`CompactedViewCache`] representing an empty slot.
const CACHE_EMPTY_KEY: u32 = u32::MAX;

/// Multiplicative Fibonacci hash constant (`floor(2^32 / phi)`) for 32-bit dictionary IDs.
const FIBONACCI_HASH_32: u32 = 0x9E37_79B9;

/// Maximum set bits in a 64-row mask word for which direct `id_at` lookups beat unpacking the
/// entire 64-row `WholeDictionary` mini-block.
const SPARSE_MASK_WORD_BITS_MAX: u32 = 8;

/// Bitmask with the lowest `count` bits set (clamped to `u64::MAX` when `count >= 64`).
#[inline]
const fn word_tail_mask(count: usize) -> u64 {
    if count >= BITMAP_WORD_BITS {
        u64::MAX
    } else {
        (1u64 << count) - 1
    }
}

fn validate_and_count_mask(mask: &[u64], row_count: usize) -> Result<usize, FrseArrowError> {
    let word_count = row_count.div_ceil(BITMAP_WORD_BITS);
    if mask.len() < word_count {
        return Err(FrseError::BufferTooSmall {
            required: word_count as u64,
        }
        .into());
    }
    let mut selected = 0usize;
    for (word_index, &raw_word) in mask.iter().take(word_count).enumerate() {
        let count = (row_count - word_index * BITMAP_WORD_BITS).min(BITMAP_WORD_BITS);
        selected += (raw_word & word_tail_mask(count)).count_ones() as usize;
    }
    Ok(selected)
}

fn validate_utf8_with_offsets(bytes: &[u8], offsets: &[u32]) -> Result<(), FrseArrowError> {
    if bytes.is_ascii() {
        // O(n) check kept debug-only on hot path: callers guarantee `offsets` is monotonic and
        // spans `0..=bytes.len()`, and in pure ASCII every offset in `0..=bytes.len()` is a
        // valid UTF-8 char boundary.
        debug_assert!(
            offsets.is_sorted() && offsets.last().copied().unwrap_or(0) as usize <= bytes.len(),
            "validate_utf8_with_offsets requires monotonic offsets within bytes.len()"
        );
        return Ok(());
    }
    simdutf8::basic::from_utf8(bytes)
        .map_err(|err| ArrowError::InvalidArgumentError(format!("invalid utf-8: {err}")))?;
    for &offset in offsets {
        let idx = offset as usize;
        let is_boundary =
            idx == bytes.len() || bytes.get(idx).is_some_and(|&byte| (byte & 0xC0) != 0x80);
        if !is_boundary {
            return Err(ArrowError::InvalidArgumentError(format!(
                "invalid utf-8: byte offset {offset} is not a UTF-8 char boundary"
            ))
            .into());
        }
    }
    Ok(())
}

/// Validate that a single slice is valid UTF-8, matching `StringViewArray::try_new`'s error type.
#[inline]
fn validate_utf8_slice(bytes: &[u8]) -> Result<(), FrseArrowError> {
    simdutf8::basic::from_utf8(bytes)
        .map_err(|err| ArrowError::InvalidArgumentError(format!("invalid utf-8: {err}")))?;
    Ok(())
}

/// Build a `StringViewArray` or `BinaryViewArray` from views and buffers already validated by
/// this module (`VALIDATE_UTF8 = true` for `StringViewType`).
#[allow(
    unsafe_code,
    reason = "single-pass validation avoids arrow-array's per-row O(N) view re-validation in try_new"
)]
fn new_validated_byte_view_array<T: ByteViewType>(
    raw_views: Vec<u128>,
    buffers: Vec<Buffer>,
    nulls: Option<NullBuffer>,
) -> GenericByteViewArray<T> {
    assert!(
        nulls
            .as_ref()
            .is_none_or(|null_buffer| null_buffer.len() == raw_views.len()),
        "Arrow null buffer length must match view count"
    );
    // SAFETY: `raw_views` and `buffers` were built by this module's view builders: inline views
    // are <= 12B with zeroed trailing bytes, out-of-line views reference `buffers[0]` in-bounds
    // with matching 4B prefixes, `StringViewType` bytes were UTF-8 validated, and `nulls.len()`
    // was just asserted to match `raw_views.len()`.
    unsafe {
        GenericByteViewArray::<T>::new_unchecked(ScalarBuffer::from(raw_views), buffers, nulls)
    }
}

const COMPACTED_VIEW_CACHE_ENTRIES_MAX: usize = 1 << 29;

/// Compact selected rows into their own tight buffer instead of building all dictionary views and
/// copying the entire dictionary when the selection is small relative to the dictionary size.
#[inline]
fn should_compact_dictionary_views(selected_len: usize, dictionary_count: u32) -> bool {
    selected_len < (dictionary_count as usize) / 2
        && selected_len < COMPACTED_VIEW_CACHE_ENTRIES_MAX
}

/// Lightweight open-addressed cache mapping out-of-line `dictionary_id -> raw_views index`
/// during `WholeDictionary` view compaction, avoiding SipHash and 16B-aligned value slots.
struct CompactedViewCache {
    slots: Vec<(u32, u32)>,
    shift: u32,
}

impl CompactedViewCache {
    fn new(max_entries: usize) -> Self {
        let cap = max_entries
            .saturating_mul(2)
            .next_power_of_two()
            .clamp(16, 1 << 30);
        Self {
            slots: vec![(CACHE_EMPTY_KEY, 0); cap],
            shift: 32 - cap.trailing_zeros(),
        }
    }

    #[inline]
    fn mask(&self) -> usize {
        self.slots.len() - 1
    }

    #[inline]
    fn lookup(&self, key: u32) -> Option<usize> {
        let mask = self.mask();
        let mut slot = (key.wrapping_mul(FIBONACCI_HASH_32) >> self.shift) as usize;
        loop {
            let (stored_key, view_pos) = self.slots[slot];
            if stored_key == key {
                return Some(view_pos as usize);
            }
            if stored_key == CACHE_EMPTY_KEY {
                return None;
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline]
    fn insert(&mut self, key: u32, view_pos: u32) {
        let mask = self.mask();
        let mut slot = (key.wrapping_mul(FIBONACCI_HASH_32) >> self.shift) as usize;
        loop {
            if self.slots[slot].0 == CACHE_EMPTY_KEY {
                self.slots[slot] = (key, view_pos);
                return;
            }
            slot = (slot + 1) & mask;
        }
    }
}

/// Monomorphized source of `WholeDictionary` entry IDs (`range`, `take`, or `mask`), avoiding
/// per-row virtual dispatch (`&mut dyn FnMut`).
trait DictionaryIdSource {
    fn for_each_id(
        self,
        visit: impl FnMut(u32) -> Result<(), FrseArrowError>,
    ) -> Result<(), FrseArrowError>;

    fn fill_views(
        self,
        dictionary_views: &[u128],
        raw_views: &mut Vec<u128>,
    ) -> Result<(), FrseArrowError>;
}

fn flat_views(
    data: Vec<u8>,
    byte_offsets: &[u32],
    validate_utf8: bool,
) -> Result<(Vec<u128>, Vec<Buffer>), FrseArrowError> {
    if validate_utf8 {
        validate_utf8_with_offsets(&data, byte_offsets)?;
    }
    let (raw_views, any_out_of_line) = build_views_from_u32_offsets(&data, byte_offsets);
    if !any_out_of_line {
        return Ok((raw_views, Vec::new()));
    }
    if data.len() > i32::MAX as usize {
        return Err(FrseError::OffsetOverflow {
            detail: "Arrow ByteView buffer exceeds i32::MAX",
        }
        .into());
    }
    Ok((raw_views, vec![Buffer::from_vec(data)]))
}

/// Build Arrow nulls for `len` exported rows by letting `fill` populate their packed validity
/// bitmap, returning `None` when `fill` reports that no selected row is `NULL`.
fn exported_nulls(
    len: usize,
    fill: impl FnOnce(&mut Vec<u8>) -> Result<bool, FrseError>,
) -> Result<Option<NullBuffer>, FrseError> {
    let mut validity_bytes = Vec::new();
    Ok(fill(&mut validity_bytes)?.then(|| arrow_nulls(Buffer::from_vec(validity_bytes), len)))
}

fn build_arrow_nulls(validity: Option<&[u8]>, len: usize) -> Option<NullBuffer> {
    validity.map(|validity_bytes| arrow_nulls(Buffer::from_slice_ref(validity_bytes), len))
}

/// Arrow nulls over an FRSE validity bitmap already in an Arrow buffer.
fn arrow_nulls(validity: Buffer, len: usize) -> NullBuffer {
    assert_eq!(
        validity.len(),
        len.div_ceil(8),
        "FRSE validity bitmaps hold exactly one bit per row"
    );
    NullBuffer::new(BooleanBuffer::new(validity, 0, len))
}

const UTF8_OFFSET_OVERFLOW_DETAIL: &str = "decoded byte length exceeds Arrow Utf8 i32::MAX";
const BINARY_OFFSET_OVERFLOW_DETAIL: &str = "decoded byte length exceeds Arrow Binary i32::MAX";

trait ArrowByteOffset: OffsetSizeTrait {
    fn check_total_bytes(
        total_raw_bytes: u32,
        overflow_detail: &'static str,
    ) -> Result<(), FrseError>;

    fn from_u32_offsets(
        byte_offsets: Vec<u32>,
        data_len: usize,
        overflow_detail: &'static str,
    ) -> Result<OffsetBuffer<Self>, FrseError>;
}

impl ArrowByteOffset for i32 {
    fn check_total_bytes(
        total_raw_bytes: u32,
        overflow_detail: &'static str,
    ) -> Result<(), FrseError> {
        if total_raw_bytes as usize > i32::MAX as usize {
            return Err(FrseError::OffsetOverflow {
                detail: overflow_detail,
            });
        }
        Ok(())
    }

    fn from_u32_offsets(
        byte_offsets: Vec<u32>,
        data_len: usize,
        overflow_detail: &'static str,
    ) -> Result<OffsetBuffer<Self>, FrseError> {
        u32_offsets_to_i32_owned(byte_offsets, data_len, overflow_detail)
    }
}

impl ArrowByteOffset for i64 {
    fn check_total_bytes(
        _total_raw_bytes: u32,
        _overflow_detail: &'static str,
    ) -> Result<(), FrseError> {
        Ok(())
    }

    fn from_u32_offsets(
        byte_offsets: Vec<u32>,
        data_len: usize,
        _overflow_detail: &'static str,
    ) -> Result<OffsetBuffer<Self>, FrseError> {
        Ok(u32_offsets_to_i64(&byte_offsets, data_len))
    }
}

/// Build a `StringArray`, `LargeStringArray`, `BinaryArray`, or `LargeBinaryArray` from buffers
/// whose offsets, nulls, and (for UTF-8 types) UTF-8 validity were already validated by this
/// module.
#[allow(
    unsafe_code,
    reason = "single-pass simdutf8/ASCII validation (or O(|dict|) WholeDictionary validation) avoids scalar std::str::from_utf8 and redundant offset/null re-checks in GenericByteArray::try_new"
)]
fn new_validated_byte_array<T: ByteArrayType>(
    offsets: OffsetBuffer<T::Offset>,
    values: Buffer,
    nulls: Option<NullBuffer>,
) -> GenericByteArray<T> {
    assert!(
        nulls
            .as_ref()
            .is_none_or(|null_buffer| null_buffer.len() == offsets.len() - 1),
        "Arrow null buffer length must match row count"
    );
    // SAFETY: `offsets` was validated by `OffsetBuffer::new` and checked to span `0..values.len()`,
    // for UTF-8 types every row slice in `values` was validated by `validate_utf8_with_offsets`
    // (either directly over the decoded buffer or over the flat `WholeDictionary` table it was
    // copied from), and `nulls.len()` was just asserted to match `offsets.len() - 1`.
    unsafe { GenericByteArray::<T>::new_unchecked(offsets, values, nulls) }
}

/// Zero-copy convert FRSE `u32` row offsets into an Arrow `OffsetBuffer<i32>`, failing with
/// [`FrseError::OffsetOverflow`] if `data_len` exceeds `i32::MAX`.
fn u32_offsets_to_i32_owned(
    byte_offsets: Vec<u32>,
    data_len: usize,
    overflow_detail: &'static str,
) -> Result<OffsetBuffer<i32>, FrseError> {
    // The `data_len <= i32::MAX` check below bounds every offset only if the offsets start at 0
    // and end at `data_len`, which the decoder guarantees.
    assert_eq!(
        byte_offsets.first().copied(),
        Some(0),
        "decoded offsets start at 0"
    );
    assert_eq!(
        byte_offsets.last().map(|&offset| offset as usize),
        Some(data_len),
        "decoded offsets end at the decoded byte length"
    );
    if data_len > i32::MAX as usize {
        return Err(FrseError::OffsetOverflow {
            detail: overflow_detail,
        });
    }
    // Every `u32` offset is `<= i32::MAX`, so its bit pattern is an identical non-negative `i32`.
    // Reinterpreting the owned `Vec<u32>` buffer avoids a second allocation and diff/resum pass.
    let offset_count = byte_offsets.len();
    let scalar = ScalarBuffer::<i32>::new(Buffer::from_vec(byte_offsets), 0, offset_count);
    Ok(OffsetBuffer::new(scalar))
}

fn u32_offsets_to_i64(byte_offsets: &[u32], data_len: usize) -> OffsetBuffer<i64> {
    assert_eq!(
        byte_offsets.first().copied(),
        Some(0),
        "decoded offsets start at 0"
    );
    assert_eq!(
        byte_offsets.last().map(|&offset| offset as usize),
        Some(data_len),
        "decoded offsets end at the decoded byte length"
    );
    let offsets: Vec<i64> = byte_offsets
        .iter()
        .map(|&offset| i64::from(offset))
        .collect();
    OffsetBuffer::new(ScalarBuffer::from(offsets))
}

// ================================================================================================
// ZERO-COPY FrsePage INTERNAL HELPERS
// ================================================================================================

fn build_page_arrow_nulls(page: FrsePage<'_>) -> Option<NullBuffer> {
    if page.all_null() {
        Some(NullBuffer::new_null(page.row_count() as usize))
    } else {
        build_arrow_nulls(page.validity_bitmap(), page.row_count() as usize)
    }
}

/// Unpack flat `WholeDictionary` entry offsets via `copy_flat_dictionary_offsets` and verify
/// they are monotonic and span `0..=dict_data.len()` (catching corrupt `open_trusted` buffers).
fn checked_flat_dict_offsets(
    wd: &WholeDictView<'_>,
    dict_data: &[u8],
) -> Result<Vec<u32>, FrseArrowError> {
    let mut dict_offsets = Vec::new();
    let is_flat = wd.copy_flat_dictionary_offsets(&mut dict_offsets);
    assert!(is_flat, "dictionary_data() is Some iff dictionary is flat");
    if dict_offsets.last().map(|&end| end as usize) != Some(dict_data.len())
        || !dict_offsets.is_sorted()
    {
        return Err(FrseError::CorruptBlock {
            detail: "flat WholeDictionary offsets do not match dictionary payload length",
        }
        .into());
    }
    Ok(dict_offsets)
}

/// Verify that `WholeDictView::dictionary_offset` (which reads `IndexedPackedU32` group cumulative
/// sums, matching sparse `offset_and_len_at` lookups) agrees with `dict_offsets` at every 64-entry
/// group boundary and at `dictionary_count()`.
fn verify_flat_dict_group_offsets(
    wd: &WholeDictView<'_>,
    dict_offsets: &[u32],
) -> Result<(), FrseArrowError> {
    let count = wd.dictionary_count();
    if wd.dictionary_offset(count) != Some(dict_offsets[count as usize]) {
        return Err(FrseError::CorruptBlock {
            detail: "flat WholeDictionary total_raw_bytes does not match unpacked offsets",
        }
        .into());
    }
    // `IndexedPackedU32::Indexed` only exists for `count > 64`. Checking index 1 verifies
    // `group_cum(0) == 0` (since `offset_at(0)` short-circuits to 0 while `offset_and_len_at(0)`
    // reads `group_cum(0)`), and checking each 64-entry boundary verifies `group_cum(g)`.
    if count > 64 {
        if wd.dictionary_offset(1) != Some(dict_offsets[1]) {
            return Err(FrseError::CorruptBlock {
                detail: "flat WholeDictionary group 0 cumulative offset mismatch",
            }
            .into());
        }
        for group_start in (64..count).step_by(64) {
            if wd.dictionary_offset(group_start) != Some(dict_offsets[group_start as usize]) {
                return Err(FrseError::CorruptBlock {
                    detail: "flat WholeDictionary group cumulative offset mismatch",
                }
                .into());
            }
        }
    }
    Ok(())
}

/// Materialize a compressed `WholeDictionary` and verify that its offsets are monotonic and span
/// `0..=dict_data.len()`.
fn materialize_checked_dict(wd: &WholeDictView<'_>) -> Result<(Vec<u8>, Vec<u32>), FrseArrowError> {
    let mut dict_data = Vec::new();
    let mut dict_offsets = Vec::new();
    wd.materialize_dict(&mut dict_data, &mut dict_offsets);
    if dict_offsets.last().map(|&end| end as usize) != Some(dict_data.len())
        || !dict_offsets.is_sorted()
    {
        return Err(FrseError::CorruptBlock {
            detail: "materialized WholeDictionary offsets do not match payload length",
        }
        .into());
    }
    Ok((dict_data, dict_offsets))
}

fn validate_utf8_flat_whole_dict(
    wd: &WholeDictView<'_>,
    dict_bytes: &[u8],
) -> Result<(), FrseArrowError> {
    let dict_offsets = checked_flat_dict_offsets(wd, dict_bytes)?;
    verify_flat_dict_group_offsets(wd, &dict_offsets)?;
    validate_utf8_with_offsets(dict_bytes, &dict_offsets)?;
    Ok(())
}

fn page_to_dictionary_array<T: ByteArrayType<Offset = i32>, const VALIDATE_UTF8: bool>(
    page: FrsePage<'_>,
) -> Result<Option<DictionaryArray<UInt32Type>>, FrseArrowError> {
    let Some(wd) = page.whole_dictionary() else {
        return Ok(None);
    };
    let need_utf8 = VALIDATE_UTF8 && !wd.is_validated_ascii();
    let (dict_buf, dict_offsets, dict_len) = if let Some(dict_data) = wd.dictionary_data() {
        let dict_offsets = checked_flat_dict_offsets(&wd, dict_data)?;
        if need_utf8 {
            validate_utf8_with_offsets(dict_data, &dict_offsets)?;
        }
        (
            Buffer::from_slice_ref(dict_data),
            dict_offsets,
            dict_data.len(),
        )
    } else {
        let (dict_data, dict_offsets) = materialize_checked_dict(&wd)?;
        if need_utf8 {
            validate_utf8_with_offsets(&dict_data, &dict_offsets)?;
        }
        let dict_len = dict_data.len();
        (Buffer::from_vec(dict_data), dict_offsets, dict_len)
    };
    let offset_buffer = u32_offsets_to_i32_owned(
        dict_offsets,
        dict_len,
        "WholeDictionary dictionary data exceeds i32::MAX",
    )?;
    let values = new_validated_byte_array::<T>(offset_buffer, dict_buf, None);
    let mut keys = vec![0u32; wd.row_count() as usize];
    wd.unpack_ids(&mut keys)?;
    let nulls = build_page_arrow_nulls(page);
    let key_array = PrimitiveArray::<UInt32Type>::new(ScalarBuffer::from(keys), nulls);
    Ok(Some(DictionaryArray::try_new(key_array, Arc::new(values))?))
}

/// Optimistically validate a flat `WholeDictionary` once in `O(|dict|)` when the dictionary is
/// strictly smaller than `expanded_bytes`. Returns `Ok(true)` if the entire flat dictionary is
/// valid UTF-8, `Ok(false)` to fall back to validating the decoded buffer (non-flat, dictionary
/// not smaller, or an unreferenced dictionary entry is non-UTF-8), or `Err` on structural
/// corruption.
fn try_validate_utf8_flat_whole_dict(
    page: FrsePage<'_>,
    expanded_bytes: usize,
) -> Result<bool, FrseArrowError> {
    let Some(wd) = page.whole_dictionary() else {
        return Ok(false);
    };
    let Some(dict_bytes) = wd.dictionary_data() else {
        return Ok(false);
    };
    if dict_bytes.len() >= expanded_bytes {
        return Ok(false);
    }
    match validate_utf8_flat_whole_dict(&wd, dict_bytes) {
        Ok(()) => Ok(true),
        Err(FrseArrowError::Arrow(ArrowError::InvalidArgumentError(_))) => Ok(false),
        Err(err) => Err(err),
    }
}

/// Finish a `range_to_string_array` / `take_to_string_array` / `mask_to_string_array` decode,
/// using `O(|dict|)` validation on flat `WholeDictionary` pages when the decoded selection
/// exceeds the dictionary size (falling back to validating the selected buffer if an unreferenced
/// dictionary entry is non-UTF-8).
fn page_finish_selected_string_array(
    page: FrsePage<'_>,
    data: Vec<u8>,
    byte_offsets: Vec<u32>,
    nulls: Option<NullBuffer>,
) -> Result<StringArray, FrseArrowError> {
    if !page.is_validated_ascii() && !try_validate_utf8_flat_whole_dict(page, data.len())? {
        validate_utf8_with_offsets(&data, &byte_offsets)?;
    }
    let offset_buffer =
        u32_offsets_to_i32_owned(byte_offsets, data.len(), UTF8_OFFSET_OVERFLOW_DETAIL)?;
    Ok(new_validated_byte_array::<Utf8Type>(
        offset_buffer,
        Buffer::from_vec(data),
        nulls,
    ))
}

fn page_decode_to_byte_array<T: ByteArrayType, const VALIDATE_UTF8: bool>(
    page: FrsePage<'_>,
    overflow_detail: &'static str,
) -> Result<GenericByteArray<T>, FrseArrowError>
where
    T::Offset: ArrowByteOffset,
{
    T::Offset::check_total_bytes(page.total_raw_bytes(), overflow_detail)?;
    // Optimistically validate a flat `WholeDictionary` once in O(|dict|) when the dictionary is
    // smaller than the expanded output (falling back to per-decoded-buffer validation if an
    // unreferenced dictionary entry is non-UTF-8). Compressed dictionaries are decoded once by
    // `page.decode().all` and validated on the output buffer (with an instant ASCII fast path) to
    // avoid decompressing the dictionary twice.
    let need_utf8 = VALIDATE_UTF8 && !page.is_validated_ascii();
    let whole_dict_utf8_checked =
        need_utf8 && try_validate_utf8_flat_whole_dict(page, page.total_raw_bytes() as usize)?;
    let mut data = Vec::new();
    let mut byte_offsets = Vec::new();
    page.decode().all(&mut data, &mut byte_offsets);
    if need_utf8 && !whole_dict_utf8_checked {
        validate_utf8_with_offsets(&data, &byte_offsets)?;
    }
    let offset_buffer = T::Offset::from_u32_offsets(byte_offsets, data.len(), overflow_detail)?;
    let nulls = build_page_arrow_nulls(page);
    Ok(new_validated_byte_array::<T>(
        offset_buffer,
        Buffer::from_vec(data),
        nulls,
    ))
}

#[cfg(any(test, debug_assertions))]
#[inline]
fn validate_inline_view_padding(view: u128, len_u32: u32) -> Result<(), FrseArrowError> {
    let pad_mask = u128::MAX.checked_shl(32 + len_u32 * 8).unwrap_or(0);
    if (view & pad_mask) != 0 {
        return Err(FrseError::CorruptBlock {
            detail: "inline ByteView has non-zero trailing padding",
        }
        .into());
    }
    Ok(())
}

/// Verify Arrow `ByteView` layout invariants locally: inline views are `<= 12B` with zeroed
/// trailing padding, and when `has_outlined` is true, views partition `data` contiguously across
/// `0..data.len()` with matching inline bytes and out-of-line buffer index 0, offset, and 4B
/// prefix.
#[cfg(any(test, debug_assertions))]
fn validate_view_layout(
    raw_views: &[u128],
    data: &[u8],
    has_outlined: bool,
) -> Result<(), FrseArrowError> {
    if !has_outlined {
        for &view in raw_views {
            let bytes = view.to_le_bytes();
            let len_u32 = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            if (len_u32 as usize) > VIEW_INLINE_LEN_MAX {
                return Err(FrseError::CorruptBlock {
                    detail: "inline-only ByteView contains out-of-line view",
                }
                .into());
            }
            validate_inline_view_padding(view, len_u32)?;
        }
        return Ok(());
    }
    let mut running_off = 0usize;
    for &view in raw_views {
        let bytes = view.to_le_bytes();
        let len_u32 = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let len = len_u32 as usize;
        let Some(next_off) = running_off
            .checked_add(len)
            .filter(|&end| end <= data.len())
        else {
            return Err(FrseError::CorruptBlock {
                detail: "ByteView length exceeds backing buffer",
            }
            .into());
        };
        if len <= VIEW_INLINE_LEN_MAX {
            validate_inline_view_padding(view, len_u32)?;
            if bytes[4..4 + len] != data[running_off..next_off] {
                return Err(FrseError::CorruptBlock {
                    detail: "inline ByteView bytes do not match backing buffer",
                }
                .into());
            }
        } else {
            let buf_idx = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
            let offset = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
            if buf_idx != 0 || offset != running_off {
                return Err(FrseError::CorruptBlock {
                    detail: "out-of-line ByteView buffer index or offset mismatch",
                }
                .into());
            }
            if bytes[4..8] != data[running_off..running_off + 4] {
                return Err(FrseError::CorruptBlock {
                    detail: "out-of-line ByteView prefix does not match buffer bytes",
                }
                .into());
            }
        }
        running_off = next_off;
    }
    if running_off != data.len() {
        return Err(FrseError::CorruptBlock {
            detail: "ByteView lengths do not span backing buffer",
        }
        .into());
    }
    Ok(())
}

/// Validate UTF-8 over layout-valid Arrow `ByteView`s produced by `PageDecoder::range_views` or
/// `PageDecoder::indices_views`.
///
/// Both decoders enforce all Arrow `ByteView` layout invariants (even on corrupt `open_trusted`
/// pages): inline views are `<= 12B` with zeroed trailing bytes, and when `has_outlined` is true,
/// `data` is the exact concatenation of every selected row and byte 4 of every non-empty view
/// (inline or out-of-line) holds that row's first byte (`0x00` if empty).
fn validate_range_views_utf8(
    raw_views: &[u128],
    data: &[u8],
    has_outlined: bool,
) -> Result<(), FrseArrowError> {
    if !has_outlined {
        // Branchless OR-reduction across all inline bytes (bytes 4..16); zero trailing padding
        // guarantees the high-bit mask is 0 iff every inline view is pure ASCII.
        let any_non_ascii =
            raw_views.iter().copied().fold(0u128, |acc, v| acc | v) & INLINE_NON_ASCII_MASK;
        if any_non_ascii == 0 {
            return Ok(());
        }
        for &view in raw_views {
            if (view & INLINE_NON_ASCII_MASK) != 0 {
                let bytes = view.to_le_bytes();
                let len = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
                validate_utf8_slice(&bytes[4..4 + len])?;
            }
        }
        return Ok(());
    }
    if data.is_ascii() {
        return Ok(());
    }
    simdutf8::basic::from_utf8(data)
        .map_err(|err| ArrowError::InvalidArgumentError(format!("invalid utf-8: {err}")))?;
    // Since `data` is valid UTF-8 and partitions contiguously across `raw_views`, every row slice
    // is valid UTF-8 iff no row begins with a UTF-8 continuation byte (`0x80..=0xBF`).
    for (row_index, &view) in raw_views.iter().enumerate() {
        if (view.to_le_bytes()[4] & 0xC0) == 0x80 {
            return Err(ArrowError::InvalidArgumentError(format!(
                "invalid utf-8: row {row_index} starts with a UTF-8 continuation byte"
            ))
            .into());
        }
    }
    Ok(())
}

/// Validate that `raw_views` (and `data` when `has_outlined` is true) satisfy every Arrow
/// `StringViewArray` layout and UTF-8 invariant locally, without relying on upstream invariants.
#[cfg(test)]
pub(crate) fn validate_utf8_views(
    raw_views: &[u128],
    data: &[u8],
    has_outlined: bool,
) -> Result<(), FrseArrowError> {
    validate_view_layout(raw_views, data, has_outlined)?;
    validate_range_views_utf8(raw_views, data, has_outlined)
}

fn page_build_views<const VALIDATE_UTF8: bool>(
    page: FrsePage<'_>,
) -> Result<(Vec<u128>, Vec<Buffer>), FrseArrowError> {
    page_build_range_views::<VALIDATE_UTF8>(page, 0..page.row_count())
}

fn finish_decoded_views(
    raw_views: Vec<u128>,
    data: Vec<u8>,
    has_outlined: bool,
    expected_len: usize,
    validate_utf8: bool,
) -> Result<(Vec<u128>, Vec<Buffer>), FrseArrowError> {
    // O(n) layout verification kept debug-only on hot path: `PageDecoder::{range_views,
    // indices_views}` enforce all Arrow ByteView layout invariants (buffer index 0, contiguous
    // offsets spanning `0..data.len()`, matching 4B prefixes, zero-padded inline views) even on
    // corrupt `open_trusted` pages.
    #[cfg(debug_assertions)]
    debug_assert!(
        validate_view_layout(&raw_views, &data, has_outlined).is_ok(),
        "PageDecoder view decode must produce layout-valid Arrow ByteViews"
    );
    if validate_utf8 {
        validate_range_views_utf8(&raw_views, &data, has_outlined)?;
    }
    assert_eq!(raw_views.len(), expected_len, "one view per decoded row");
    if !has_outlined {
        return Ok((raw_views, Vec::new()));
    }
    if data.len() > i32::MAX as usize {
        return Err(FrseError::OffsetOverflow {
            detail: "Arrow ByteView buffer exceeds i32::MAX",
        }
        .into());
    }
    Ok((raw_views, vec![Buffer::from_vec(data)]))
}

fn page_build_range_views<const VALIDATE_UTF8: bool>(
    page: FrsePage<'_>,
    range: Range<u32>,
) -> Result<(Vec<u128>, Vec<Buffer>), FrseArrowError> {
    if range.start > range.end || range.end > page.row_count() {
        return Err(FrseError::RangeOutOfBounds {
            start: range.start,
            end: range.end,
        }
        .into());
    }
    if page.total_raw_bytes() == 0 {
        return Ok((vec![0u128; range.len()], Vec::new()));
    }
    if let Some(wd) = page.whole_dictionary() {
        return page_whole_dict_range_views::<VALIDATE_UTF8>(&wd, range);
    }
    let mut data = Vec::new();
    let mut raw_views = Vec::new();
    let has_outlined = page
        .decode()
        .range_views(range.clone(), 0, &mut data, &mut raw_views)?;
    finish_decoded_views(
        raw_views,
        data,
        has_outlined,
        range.len(),
        VALIDATE_UTF8 && !page.is_validated_ascii(),
    )
}

fn page_dictionary_view_parts<const VALIDATE_UTF8: bool>(
    wd: &WholeDictView<'_>,
) -> Result<(Vec<u128>, Vec<Buffer>), FrseArrowError> {
    let need_utf8 = VALIDATE_UTF8 && !wd.is_validated_ascii();
    if let Some(dictionary_bytes) = wd.dictionary_data() {
        let dict_offsets = checked_flat_dict_offsets(wd, dictionary_bytes)?;
        if need_utf8 {
            validate_utf8_with_offsets(dictionary_bytes, &dict_offsets)?;
        }
        let (views, any_out_of_line) =
            build_views_from_u32_offsets(dictionary_bytes, &dict_offsets);
        if !any_out_of_line {
            return Ok((views, Vec::new()));
        }
        if dictionary_bytes.len() > i32::MAX as usize {
            return Err(FrseError::OffsetOverflow {
                detail: "Arrow ByteView dictionary buffer exceeds i32::MAX",
            }
            .into());
        }
        return Ok((views, vec![Buffer::from_slice_ref(dictionary_bytes)]));
    }

    let (dict_data, dict_offsets) = materialize_checked_dict(wd)?;
    if need_utf8 {
        validate_utf8_with_offsets(&dict_data, &dict_offsets)?;
    }
    let (views, any_out_of_line) = build_views_from_u32_offsets(&dict_data, &dict_offsets);
    if !any_out_of_line {
        return Ok((views, Vec::new()));
    }
    if dict_data.len() > i32::MAX as usize {
        return Err(FrseError::OffsetOverflow {
            detail: "Arrow ByteView dictionary buffer exceeds i32::MAX",
        }
        .into());
    }
    Ok((views, vec![Buffer::from_vec(dict_data)]))
}

#[inline]
fn page_push_compacted_dictionary_view<const VALIDATE_UTF8: bool>(
    wd: &WholeDictView<'_>,
    dictionary_id: u32,
    entry_scratch: &mut Vec<u8>,
    seen_views: &mut Option<CompactedViewCache>,
    raw_views: &mut Vec<u128>,
    out_of_line_data: &mut Vec<u8>,
) -> Result<(), FrseArrowError> {
    let bytes: &[u8] = if let Some(flat_entry) = wd.flat_dictionary_entry(dictionary_id)? {
        flat_entry
    } else {
        wd.dictionary_entry_into(dictionary_id, entry_scratch)?;
        entry_scratch.as_slice()
    };
    if bytes.is_empty() {
        raw_views.push(0);
        return Ok(());
    }
    if bytes.len() <= VIEW_INLINE_LEN_MAX {
        let view = encode_inline_byte_view(bytes);
        if VALIDATE_UTF8 && (view & INLINE_NON_ASCII_MASK) != 0 {
            validate_utf8_slice(bytes)?;
        }
        raw_views.push(view);
        return Ok(());
    }
    if let Some(cache) = seen_views.as_ref()
        && let Some(view_pos) = cache.lookup(dictionary_id)
    {
        raw_views.push(raw_views[view_pos]);
        return Ok(());
    }
    if VALIDATE_UTF8 && (bytes[0] & 0xC0) == 0x80 {
        return Err(ArrowError::InvalidArgumentError(
            "invalid utf-8: dictionary entry begins with a UTF-8 continuation byte".to_string(),
        )
        .into());
    }
    if out_of_line_data
        .len()
        .checked_add(bytes.len())
        .is_none_or(|len| len > i32::MAX as usize)
    {
        return Err(FrseError::OffsetOverflow {
            detail: "Arrow ByteView buffer exceeds i32::MAX",
        }
        .into());
    }
    let offset = u32::try_from(out_of_line_data.len())
        .expect("out_of_line_data length is bounded by i32::MAX");
    let len = u32::try_from(bytes.len()).expect("dictionary entry length is bounded by i32::MAX");
    out_of_line_data.extend_from_slice(bytes);
    let view = encode_out_of_line_byte_view(bytes, offset, len);
    if let Some(cache) = seen_views.as_mut() {
        let view_pos = u32::try_from(raw_views.len())
            .expect("selected view count is bounded by page row_count (u32)");
        cache.insert(dictionary_id, view_pos);
    }
    raw_views.push(view);
    Ok(())
}

struct PageDictIdRange<'a> {
    wd: &'a WholeDictView<'a>,
    range: Range<u32>,
}

impl DictionaryIdSource for PageDictIdRange<'_> {
    fn for_each_id(
        self,
        mut visit: impl FnMut(u32) -> Result<(), FrseArrowError>,
    ) -> Result<(), FrseArrowError> {
        if let ControlFlow::Break(err) = self.wd.try_for_each_id_chunk(self.range, |id_chunk| {
            for &dictionary_id in id_chunk {
                if let Err(err) = visit(dictionary_id) {
                    return ControlFlow::Break(err);
                }
            }
            ControlFlow::Continue(())
        })? {
            return Err(err);
        }
        Ok(())
    }

    fn fill_views(
        self,
        dictionary_views: &[u128],
        raw_views: &mut Vec<u128>,
    ) -> Result<(), FrseArrowError> {
        let ControlFlow::Continue(()) = self.wd.try_for_each_id_chunk(self.range, |id_chunk| {
            raw_views.extend(
                id_chunk
                    .iter()
                    .map(|&dictionary_id| dictionary_views[dictionary_id as usize]),
            );
            ControlFlow::<std::convert::Infallible>::Continue(())
        })?;
        Ok(())
    }
}

struct PageDictIdTake<'a> {
    wd: &'a WholeDictView<'a>,
    indices: &'a [u32],
}

impl DictionaryIdSource for PageDictIdTake<'_> {
    fn for_each_id(
        self,
        mut visit: impl FnMut(u32) -> Result<(), FrseArrowError>,
    ) -> Result<(), FrseArrowError> {
        let row_count = self.wd.row_count();
        let mut group_ids = [0u32; BITMAP_WORD_BITS];
        // `row_index >> 6` is at most `u32::MAX >> 6`, so `u32::MAX` never matches a real group.
        let mut cached_group = u32::MAX;
        let mut pos = 0usize;
        while pos < self.indices.len() {
            let row_index = self.indices[pos];
            if row_index >= row_count {
                return Err(FrseError::IdOutOfBounds { id: row_index }.into());
            }
            let group = row_index >> 6;
            if group == cached_group {
                visit(group_ids[(row_index & 63) as usize])?;
                pos += 1;
                continue;
            }
            let mut run_end = pos + 1;
            while run_end < self.indices.len() && (self.indices[run_end] >> 6) == group {
                run_end += 1;
            }
            if run_end - pos > SPARSE_MASK_WORD_BITS_MAX as usize {
                let base_row = group << 6;
                let group_len = (row_count - base_row).min(BITMAP_WORD_BITS_U32);
                self.wd.unpack_ids_range(
                    base_row..base_row + group_len,
                    &mut group_ids[..group_len as usize],
                )?;
                cached_group = group;
                for &idx in &self.indices[pos..run_end] {
                    if idx >= row_count {
                        return Err(FrseError::IdOutOfBounds { id: idx }.into());
                    }
                    visit(group_ids[(idx & 63) as usize])?;
                }
            } else {
                for &idx in &self.indices[pos..run_end] {
                    visit(self.wd.id_at(idx)?)?;
                }
            }
            pos = run_end;
        }
        Ok(())
    }

    fn fill_views(
        self,
        dictionary_views: &[u128],
        raw_views: &mut Vec<u128>,
    ) -> Result<(), FrseArrowError> {
        self.for_each_id(|dictionary_id| {
            raw_views.push(dictionary_views[dictionary_id as usize]);
            Ok(())
        })
    }
}

struct PageDictIdMask<'a> {
    wd: &'a WholeDictView<'a>,
    mask: &'a [u64],
}

impl DictionaryIdSource for PageDictIdMask<'_> {
    fn for_each_id(
        self,
        mut visit: impl FnMut(u32) -> Result<(), FrseArrowError>,
    ) -> Result<(), FrseArrowError> {
        let row_count = self.wd.row_count() as usize;
        let word_count = row_count.div_ceil(BITMAP_WORD_BITS);
        let mut group_ids = [0u32; BITMAP_WORD_BITS];
        for (word_index, &raw_word) in self.mask.iter().take(word_count).enumerate() {
            let base_row = word_index * BITMAP_WORD_BITS;
            let group_len = (row_count - base_row).min(BITMAP_WORD_BITS);
            let mut active = raw_word & word_tail_mask(group_len);
            if active == 0 {
                continue;
            }
            if active.count_ones() <= SPARSE_MASK_WORD_BITS_MAX {
                while active != 0 {
                    let bit = active.trailing_zeros();
                    active &= active - 1;
                    let row_id = u32::try_from(base_row).expect("row index fits in u32") + bit;
                    visit(self.wd.id_at(row_id)?)?;
                }
            } else {
                let start = u32::try_from(base_row).expect("row index fits in u32");
                let end = start + u32::try_from(group_len).expect("group_len <= 64");
                self.wd
                    .unpack_ids_range(start..end, &mut group_ids[..group_len])?;
                while active != 0 {
                    let bit = active.trailing_zeros() as usize;
                    active &= active - 1;
                    visit(group_ids[bit])?;
                }
            }
        }
        Ok(())
    }

    fn fill_views(
        self,
        dictionary_views: &[u128],
        raw_views: &mut Vec<u128>,
    ) -> Result<(), FrseArrowError> {
        self.for_each_id(|dictionary_id| {
            raw_views.push(dictionary_views[dictionary_id as usize]);
            Ok(())
        })
    }
}

fn page_whole_dict_compacted_views<const VALIDATE_UTF8: bool>(
    wd: &WholeDictView<'_>,
    selected_len: usize,
    source: impl DictionaryIdSource,
) -> Result<(Vec<u128>, Vec<Buffer>), FrseArrowError> {
    let mut raw_views = Vec::with_capacity(selected_len);
    let mut out_of_line_data = Vec::new();
    let mut entry_scratch = Vec::new();
    let max_distinct = selected_len.min(wd.dictionary_count() as usize);
    let mut seen_views = (selected_len > 2 && max_distinct < COMPACTED_VIEW_CACHE_ENTRIES_MAX)
        .then(|| CompactedViewCache::new(max_distinct));
    source.for_each_id(|dictionary_id| {
        page_push_compacted_dictionary_view::<VALIDATE_UTF8>(
            wd,
            dictionary_id,
            &mut entry_scratch,
            &mut seen_views,
            &mut raw_views,
            &mut out_of_line_data,
        )
    })?;
    assert_eq!(raw_views.len(), selected_len, "one view per selected row");
    if VALIDATE_UTF8 && !out_of_line_data.is_empty() {
        validate_utf8_slice(&out_of_line_data)?;
    }
    let buffers = if out_of_line_data.is_empty() {
        Vec::new()
    } else {
        vec![Buffer::from_vec(out_of_line_data)]
    };
    Ok((raw_views, buffers))
}

fn page_whole_dict_views<const VALIDATE_UTF8: bool>(
    wd: &WholeDictView<'_>,
    selected_len: usize,
    source: impl DictionaryIdSource,
) -> Result<(Vec<u128>, Vec<Buffer>), FrseArrowError> {
    if selected_len == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if should_compact_dictionary_views(selected_len, wd.dictionary_count()) {
        return page_whole_dict_compacted_views::<VALIDATE_UTF8>(wd, selected_len, source);
    }
    match page_dictionary_view_parts::<VALIDATE_UTF8>(wd) {
        Ok((dictionary_views, buffers)) => {
            let mut raw_views = Vec::with_capacity(selected_len);
            source.fill_views(&dictionary_views, &mut raw_views)?;
            assert_eq!(raw_views.len(), selected_len, "one view per selected row");
            Ok((raw_views, buffers))
        }
        Err(
            FrseArrowError::Arrow(ArrowError::InvalidArgumentError(_))
            | FrseArrowError::Codec(FrseError::OffsetOverflow { .. }),
        ) => page_whole_dict_compacted_views::<VALIDATE_UTF8>(wd, selected_len, source),
        Err(err) => Err(err),
    }
}

fn page_whole_dict_range_views<const VALIDATE_UTF8: bool>(
    wd: &WholeDictView<'_>,
    range: Range<u32>,
) -> Result<(Vec<u128>, Vec<Buffer>), FrseArrowError> {
    let range_len = range.len();
    page_whole_dict_views::<VALIDATE_UTF8>(wd, range_len, PageDictIdRange { wd, range })
}

fn page_whole_dict_take_views<const VALIDATE_UTF8: bool>(
    wd: &WholeDictView<'_>,
    indices: &[u32],
) -> Result<(Vec<u128>, Vec<Buffer>), FrseArrowError> {
    page_whole_dict_views::<VALIDATE_UTF8>(wd, indices.len(), PageDictIdTake { wd, indices })
}

fn page_whole_dict_mask_views<const VALIDATE_UTF8: bool>(
    wd: &WholeDictView<'_>,
    mask: &[u64],
    selected_rows: usize,
) -> Result<(Vec<u128>, Vec<Buffer>), FrseArrowError> {
    if selected_rows == wd.row_count() as usize {
        return page_whole_dict_range_views::<VALIDATE_UTF8>(wd, 0..wd.row_count());
    }
    page_whole_dict_views::<VALIDATE_UTF8>(wd, selected_rows, PageDictIdMask { wd, mask })
}

fn page_to_byte_view_array<T: ByteViewType, const VALIDATE_UTF8: bool>(
    page: FrsePage<'_>,
) -> Result<GenericByteViewArray<T>, FrseArrowError> {
    let (raw_views, buffers) = page_build_views::<VALIDATE_UTF8>(page)?;
    let nulls = build_page_arrow_nulls(page);
    Ok(new_validated_byte_view_array::<T>(
        raw_views, buffers, nulls,
    ))
}

fn page_mask_to_byte_view_array<T: ByteViewType, const VALIDATE_UTF8: bool>(
    page: FrsePage<'_>,
    mask: &[u64],
) -> Result<GenericByteViewArray<T>, FrseArrowError> {
    let selected_rows = validate_and_count_mask(mask, page.row_count() as usize)?;
    if selected_rows == 0 {
        return Ok(new_validated_byte_view_array::<T>(
            Vec::new(),
            Vec::new(),
            None,
        ));
    }
    let (raw_views, buffers) = if page.total_raw_bytes() == 0 {
        (vec![0u128; selected_rows], Vec::new())
    } else if let Some(wd) = page.whole_dictionary() {
        page_whole_dict_mask_views::<VALIDATE_UTF8>(&wd, mask, selected_rows)?
    } else {
        let mut data = Vec::new();
        let mut byte_offsets = Vec::new();
        page.decode().mask(mask, &mut data, &mut byte_offsets)?;
        flat_views(
            data,
            &byte_offsets,
            VALIDATE_UTF8 && !page.is_validated_ascii(),
        )?
    };
    let nulls = if page.has_nulls() {
        exported_nulls(selected_rows, |validity_bytes| {
            page.decode().validity_mask(mask, validity_bytes)
        })?
    } else {
        None
    };
    Ok(new_validated_byte_view_array::<T>(
        raw_views, buffers, nulls,
    ))
}

// ================================================================================================
// CRATE-PUBLIC PAGE DECODE ENTRYPOINTS
// ================================================================================================

pub(crate) fn page_to_string_array(page: FrsePage<'_>) -> Result<StringArray, FrseArrowError> {
    page_decode_to_byte_array::<Utf8Type, true>(page, UTF8_OFFSET_OVERFLOW_DETAIL)
}

pub(crate) fn page_to_large_string_array(
    page: FrsePage<'_>,
) -> Result<LargeStringArray, FrseArrowError> {
    page_decode_to_byte_array::<LargeUtf8Type, true>(page, "")
}

pub(crate) fn page_to_binary_array(page: FrsePage<'_>) -> Result<BinaryArray, FrseArrowError> {
    page_decode_to_byte_array::<BinaryType, false>(page, BINARY_OFFSET_OVERFLOW_DETAIL)
}

pub(crate) fn page_to_large_binary_array(
    page: FrsePage<'_>,
) -> Result<LargeBinaryArray, FrseArrowError> {
    page_decode_to_byte_array::<LargeBinaryType, false>(page, "")
}

pub(crate) fn page_to_string_view_array(
    page: FrsePage<'_>,
) -> Result<StringViewArray, FrseArrowError> {
    page_to_byte_view_array::<StringViewType, true>(page)
}

pub(crate) fn page_to_binary_view_array(
    page: FrsePage<'_>,
) -> Result<BinaryViewArray, FrseArrowError> {
    page_to_byte_view_array::<BinaryViewType, false>(page)
}

pub(crate) fn page_to_dictionary_string_array(
    page: FrsePage<'_>,
) -> Result<Option<DictionaryArray<UInt32Type>>, FrseArrowError> {
    page_to_dictionary_array::<Utf8Type, true>(page)
}

pub(crate) fn page_to_dictionary_binary_array(
    page: FrsePage<'_>,
) -> Result<Option<DictionaryArray<UInt32Type>>, FrseArrowError> {
    page_to_dictionary_array::<BinaryType, false>(page)
}

pub(crate) fn page_range_to_string_array(
    page: FrsePage<'_>,
    range: Range<u32>,
) -> Result<StringArray, FrseArrowError> {
    let mut data = Vec::new();
    let mut byte_offsets = Vec::new();
    page.decode()
        .range(range.clone(), &mut data, &mut byte_offsets)?;
    let nulls = if page.has_nulls() {
        exported_nulls(range.len(), move |validity_bytes| {
            page.decode().validity_range(range, validity_bytes)
        })?
    } else {
        None
    };
    page_finish_selected_string_array(page, data, byte_offsets, nulls)
}

pub(crate) fn page_range_to_string_view_array(
    page: FrsePage<'_>,
    range: Range<u32>,
) -> Result<StringViewArray, FrseArrowError> {
    let (raw_views, buffers) = page_build_range_views::<true>(page, range.clone())?;
    let nulls = if page.has_nulls() {
        exported_nulls(range.len(), move |validity_bytes| {
            page.decode().validity_range(range, validity_bytes)
        })?
    } else {
        None
    };
    Ok(new_validated_byte_view_array::<StringViewType>(
        raw_views, buffers, nulls,
    ))
}

pub(crate) fn page_take_to_string_array(
    page: FrsePage<'_>,
    indices: &[u32],
) -> Result<StringArray, FrseArrowError> {
    let mut data = Vec::new();
    let mut byte_offsets = Vec::new();
    page.decode()
        .indices(indices, &mut data, &mut byte_offsets)?;
    let nulls = if page.has_nulls() {
        exported_nulls(indices.len(), |validity_bytes| {
            page.decode().validity_indices(indices, validity_bytes)
        })?
    } else {
        None
    };
    page_finish_selected_string_array(page, data, byte_offsets, nulls)
}

pub(crate) fn page_take_to_string_view_array(
    page: FrsePage<'_>,
    indices: &[u32],
) -> Result<StringViewArray, FrseArrowError> {
    let row_count = page.row_count();
    for &row_id in indices {
        if row_id >= row_count {
            return Err(FrseError::IdOutOfBounds { id: row_id }.into());
        }
    }
    let (raw_views, buffers) = if page.total_raw_bytes() == 0 {
        (vec![0u128; indices.len()], Vec::new())
    } else if let Some(wd) = page.whole_dictionary() {
        page_whole_dict_take_views::<true>(&wd, indices)?
    } else {
        let mut data = Vec::new();
        let mut raw_views = Vec::new();
        let has_outlined = page
            .decode()
            .indices_views(indices, 0, &mut data, &mut raw_views)?;
        finish_decoded_views(
            raw_views,
            data,
            has_outlined,
            indices.len(),
            !page.is_validated_ascii(),
        )?
    };
    let nulls = if page.has_nulls() {
        exported_nulls(indices.len(), |validity_bytes| {
            page.decode().validity_indices(indices, validity_bytes)
        })?
    } else {
        None
    };
    Ok(new_validated_byte_view_array::<StringViewType>(
        raw_views, buffers, nulls,
    ))
}

pub(crate) fn page_mask_to_binary_array(
    page: FrsePage<'_>,
    mask: &[u64],
) -> Result<BinaryArray, FrseArrowError> {
    let mut data = Vec::new();
    let mut byte_offsets = Vec::new();
    page.decode().mask(mask, &mut data, &mut byte_offsets)?;
    let selected_rows = byte_offsets.len() - 1;
    let offset_buffer =
        u32_offsets_to_i32_owned(byte_offsets, data.len(), BINARY_OFFSET_OVERFLOW_DETAIL)?;
    let nulls = if page.has_nulls() && selected_rows > 0 {
        exported_nulls(selected_rows, |validity_bytes| {
            page.decode().validity_mask(mask, validity_bytes)
        })?
    } else {
        None
    };
    Ok(new_validated_byte_array::<BinaryType>(
        offset_buffer,
        Buffer::from_vec(data),
        nulls,
    ))
}

pub(crate) fn page_mask_to_string_array(
    page: FrsePage<'_>,
    mask: &[u64],
) -> Result<StringArray, FrseArrowError> {
    let mut data = Vec::new();
    let mut byte_offsets = Vec::new();
    page.decode().mask(mask, &mut data, &mut byte_offsets)?;
    let selected_rows = byte_offsets.len() - 1;
    let nulls = if page.has_nulls() && selected_rows > 0 {
        exported_nulls(selected_rows, |validity_bytes| {
            page.decode().validity_mask(mask, validity_bytes)
        })?
    } else {
        None
    };
    page_finish_selected_string_array(page, data, byte_offsets, nulls)
}

pub(crate) fn page_mask_to_binary_view_array(
    page: FrsePage<'_>,
    mask: &[u64],
) -> Result<BinaryViewArray, FrseArrowError> {
    page_mask_to_byte_view_array::<BinaryViewType, false>(page, mask)
}

pub(crate) fn page_mask_to_string_view_array(
    page: FrsePage<'_>,
    mask: &[u64],
) -> Result<StringViewArray, FrseArrowError> {
    page_mask_to_byte_view_array::<StringViewType, true>(page, mask)
}
