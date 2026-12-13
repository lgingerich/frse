//! Stage 1 (cross-row anchor framing) block encoders:
//! - [`AnchorMode::WholeDictionary`](crate::AnchorMode::WholeDictionary): lexicographically sorted
//!   deduplicated dictionary with optional front-coding / symbol compression and 64-row mini-block
//!   IDs.
//! - [`AnchorMode::Stride8Prefix`](crate::AnchorMode::Stride8Prefix): 1-hop sorted prefix sharing.
//! - [`AnchorMode::PrefixDictionary`](crate::AnchorMode::PrefixDictionary): unsorted top-255 shared
//!   prefixes.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use crate::block::{PREFIX_DICTIONARY_PREFIXES_MAX, STRIDE8_ROWS};
use crate::config::{
    DECODE_BUFFER_PADDING, WHOLE_DICTIONARY_ANCHOR_BYTES_MAX, WHOLE_DICTIONARY_FALLBACK_ROWS_MIN,
};
use crate::util::bytes::lcp_len;
use crate::util::input::RowSource;
use crate::util::narrow;

/// Zero-allocation `RowSource` view of `Stride8Prefix` residuals
/// (`&rows.row(i)[prefix_lens[i]..]`).
pub(in crate::block) struct Stride8Residuals<'b, R> {
    pub(in crate::block) rows: &'b R,
    pub(in crate::block) prefix_lens: &'b [u16],
}

impl<'a, 'b, R: RowSource<'a>> RowSource<'b> for Stride8Residuals<'b, R>
where
    'a: 'b,
{
    #[inline(always)]
    fn len(&self) -> usize {
        self.rows.len()
    }
    #[inline(always)]
    fn has_nulls(&self) -> bool {
        self.rows.has_nulls()
    }
    #[inline(always)]
    fn null_count(&self) -> usize {
        self.rows.null_count()
    }
    #[inline(always)]
    fn row(&self, index: usize) -> &'b [u8] {
        match self.row_opt(index) {
            Some(row) => row,
            None => &[],
        }
    }
    #[inline(always)]
    fn row_opt(&self, index: usize) -> Option<&'b [u8]> {
        let row = self.rows.row_opt(index)?;
        Some(&row[usize::from(self.prefix_lens[index])..])
    }
    #[inline(always)]
    fn validity_bitmap(&self) -> Option<&[u8]> {
        self.rows.validity_bitmap()
    }
}

/// Zero-allocation `RowSource` view of `PrefixDictionary` residuals.
pub(in crate::block) struct PrefixDictionaryResiduals<'b, R> {
    pub(in crate::block) rows: &'b R,
    pub(in crate::block) row_anchors: &'b [u8],
    pub(in crate::block) anchor_offsets: &'b [u32],
}

impl<'a, 'b, R: RowSource<'a>> RowSource<'b> for PrefixDictionaryResiduals<'b, R>
where
    'a: 'b,
{
    #[inline(always)]
    fn len(&self) -> usize {
        self.rows.len()
    }
    #[inline(always)]
    fn has_nulls(&self) -> bool {
        self.rows.has_nulls()
    }
    #[inline(always)]
    fn null_count(&self) -> usize {
        self.rows.null_count()
    }
    #[inline(always)]
    fn row(&self, index: usize) -> &'b [u8] {
        match self.row_opt(index) {
            Some(row) => row,
            None => &[],
        }
    }
    #[inline(always)]
    fn row_opt(&self, index: usize) -> Option<&'b [u8]> {
        let row = self.rows.row_opt(index)?;
        let anchor_id = usize::from(self.row_anchors[index]);
        let prefix_len =
            (self.anchor_offsets[anchor_id + 1] - self.anchor_offsets[anchor_id]) as usize;
        Some(&row[prefix_len..])
    }
    #[inline(always)]
    fn validity_bitmap(&self) -> Option<&[u8]> {
        self.rows.validity_bitmap()
    }
}

pub(in crate::block) struct WholeDictionaryDedup<'a> {
    pub(in crate::block) unique_rows: Vec<&'a [u8]>,
    pub(in crate::block) unique_bytes: u32,
    pub(in crate::block) ids: Vec<u32>,
    pub(in crate::block) total_raw: u32,
}

pub(in crate::block) struct SortedWholeDictionaryAnchors {
    pub(in crate::block) anchor_data: Vec<u8>,
    pub(in crate::block) anchor_offsets: Vec<u32>,
    pub(in crate::block) ids: Vec<u32>,
    pub(in crate::block) total_raw: u32,
}

impl<'a> WholeDictionaryDedup<'a> {
    /// Sort deduplicated `WholeDictionary` anchors in strict unsigned byte lexicographic order,
    /// remap `ids`, and materialize `anchor_data`.
    pub(in crate::block) fn sort_and_materialize(mut self) -> SortedWholeDictionaryAnchors {
        let distinct = self.unique_rows.len();
        let unique_bytes = self.unique_bytes as usize;
        let already_sorted = self.unique_rows.windows(2).all(|pair| pair[0] < pair[1]);

        let mut anchor_data = Vec::with_capacity(unique_bytes + DECODE_BUFFER_PADDING as usize);
        let mut anchor_offsets = Vec::with_capacity(distinct + 1);
        anchor_offsets.push(0u32);

        if already_sorted {
            for &slice in &self.unique_rows {
                anchor_data.extend_from_slice(slice);
                anchor_offsets.push(narrow(anchor_data.len()));
            }
        } else {
            let mut order: Vec<u32> = (0..narrow::<u32, _>(distinct)).collect();
            order.sort_unstable_by(|&left_id, &right_id| {
                self.unique_rows[left_id as usize].cmp(self.unique_rows[right_id as usize])
            });

            let mut remap = vec![0u32; distinct];
            for (new_id, &old_id) in order.iter().enumerate() {
                remap[old_id as usize] = narrow(new_id);
                let slice = self.unique_rows[old_id as usize];
                anchor_data.extend_from_slice(slice);
                anchor_offsets.push(narrow(anchor_data.len()));
            }
            for row_anchor_id in &mut self.ids {
                *row_anchor_id = remap[*row_anchor_id as usize];
            }
        }

        assert_eq!(
            anchor_data.len(),
            unique_bytes,
            "materializing anchors copies every unique anchor byte once"
        );
        assert_eq!(
            anchor_offsets.len(),
            distinct + 1,
            "one offset per anchor plus the end"
        );

        SortedWholeDictionaryAnchors {
            anchor_data,
            anchor_offsets,
            ids: self.ids,
            total_raw: self.total_raw,
        }
    }
}

/// True iff the lower bound on `WholeDictionary` wire bytes (`unique_bytes` + bit-packed IDs
/// floor over valid rows) already meets or exceeds `seen_raw_bytes`.
///
/// Shared between the mid-dedup wire-divergence abort (once `seen_valid >=
/// WHOLE_DICTIONARY_FALLBACK_ROWS_MIN`) and the post-loop small-block guard.
#[inline]
fn whole_dictionary_exceeds_raw(
    seen_valid: usize,
    distinct: usize,
    unique_bytes: usize,
    seen_raw_bytes: usize,
) -> bool {
    if seen_valid == 0 || seen_raw_bytes == 0 || distinct < 2 {
        return false;
    }
    let bit_width = (distinct - 1).ilog2() as usize + 1;
    let mini_ids_floor = (seen_valid * bit_width) / 8;
    unique_bytes + mini_ids_floor >= seen_raw_bytes
}

pub(in crate::block) fn deduplicate_whole_dictionary_rows<'a, R: RowSource<'a>>(
    rows: &R,
) -> Option<WholeDictionaryDedup<'a>> {
    let row_count = rows.len();
    let mut unique_rows: Vec<&'a [u8]> = Vec::with_capacity(512);
    let mut unique_bytes = 0usize;
    let mut seen_values: HashMap<&'a [u8], u32> = HashMap::with_capacity(512);
    let mut ids = Vec::with_capacity(row_count);
    let mut total_raw = 0u32;
    let mut seen_valid = 0usize;
    let mut empty_anchor_id: Option<u32> = None;

    for row_index in 0..row_count {
        let Some(row) = rows.row_opt(row_index) else {
            let anchor_id = *empty_anchor_id.get_or_insert_with(|| {
                *seen_values.entry(&b""[..]).or_insert_with(|| {
                    let new_id: u32 = narrow(unique_rows.len());
                    unique_rows.push(&b""[..]);
                    new_id
                })
            });
            ids.push(anchor_id);
            continue;
        };
        // The source checked every row and their total against the `u32` block byte limit.
        let row_len: u32 = narrow(row.len());
        total_raw += row_len;
        seen_valid += 1;
        let anchor_id = match seen_values.entry(row) {
            Entry::Occupied(entry) => *entry.get(),
            Entry::Vacant(entry) => {
                // Both lengths are within the `u32` block byte limit, so the sum cannot overflow.
                let next_unique_bytes = unique_bytes + row.len();
                let next_distinct = unique_rows.len() + 1;
                if next_unique_bytes > WHOLE_DICTIONARY_ANCHOR_BYTES_MAX
                    || (seen_valid >= WHOLE_DICTIONARY_FALLBACK_ROWS_MIN
                        && whole_dictionary_exceeds_raw(
                            seen_valid,
                            next_distinct,
                            next_unique_bytes,
                            total_raw as usize,
                        ))
                {
                    return None;
                }
                let new_id: u32 = narrow(unique_rows.len());
                unique_rows.push(row);
                unique_bytes = next_unique_bytes;
                entry.insert(new_id);
                if row.is_empty() {
                    empty_anchor_id = Some(new_id);
                }
                new_id
            }
        };
        ids.push(anchor_id);
    }
    // Catch small-block (`seen_valid < 512`) false positives where `SampleRowKey` long-row
    // fingerprinting collided in the prefilter fast-path: abort if the exact dictionary already
    // fails to beat raw bytes.
    if whole_dictionary_exceeds_raw(
        seen_valid,
        unique_rows.len(),
        unique_bytes,
        total_raw as usize,
    ) {
        return None;
    }
    // `seen_values` drops on return, freeing dedup memory before MiniBlockIds / SymbolTable.
    Some(WholeDictionaryDedup {
        unique_rows,
        unique_bytes: narrow(unique_bytes),
        ids,
        total_raw,
    })
}

/// Owned concatenated anchor bytes and their prefix-sum offsets.
pub(in crate::block) struct AnchorBytesOwned {
    pub(in crate::block) data: Vec<u8>,
    pub(in crate::block) byte_offsets: Vec<u32>,
}

/// [`encode_stride8_prefix_anchors`] result.
pub(in crate::block) struct Stride8Anchors {
    /// One anchor per 8-row group: the group's first valid row (empty when all are NULL).
    pub(in crate::block) anchors: AnchorBytesOwned,
    /// Per-row shared prefix length with the row's group anchor (0 for NULL rows).
    pub(in crate::block) prefix_lens: Vec<u16>,
    /// Prefix-sum decoded row output offsets (`row_count + 1`).
    pub(in crate::block) row_out_offsets: Vec<u32>,
    /// Total uncompressed row bytes (`row_out_offsets[row_count]`).
    pub(in crate::block) total_raw_bytes: u64,
    /// Bytes left for the residuals after removing every row's shared prefix.
    pub(in crate::block) total_residual_bytes: u64,
    /// True iff every byte across all valid rows is ASCII (`<= 0x7F`).
    pub(in crate::block) all_ascii: bool,
}

/// Compute one row's `u16`-capped shared prefix length against its `Stride8Prefix` group anchor
/// (`anchor_cap = &anchor[..anchor.len().min(u16::MAX as usize)]`).
///
/// Prefix lengths are stored as `u16`. Clamping is lossless: a shorter shared prefix is still a
/// prefix, and any trailing bytes go to the residual.
#[inline(always)]
pub(super) fn stride8_row_prefix_len(anchor_cap: &[u8], row: &[u8], is_anchor: bool) -> usize {
    if is_anchor {
        anchor_cap.len()
    } else {
        lcp_len(anchor_cap, &row[..row.len().min(usize::from(u16::MAX))])
    }
}

/// Visit one `Stride8Prefix` group (up to [`STRIDE8_ROWS`] rows), resolving the group's first
/// valid anchor (`b""` for all-NULL groups) and passing `(slot_idx, row_opt, is_anchor,
/// prefix_len)` to `on_row` with zero allocation.
#[inline(always)]
pub(super) fn for_each_stride8_group_row<'a>(
    group_len: usize,
    mut get_row: impl FnMut(usize) -> Option<&'a [u8]>,
    on_anchor: impl FnOnce(&'a [u8]),
    mut on_row: impl FnMut(usize, Option<&'a [u8]>, bool, usize),
) {
    let mut group_rows: [Option<&'a [u8]>; STRIDE8_ROWS] = [None; STRIDE8_ROWS];
    let mut anchor_slot: Option<(usize, &'a [u8])> = None;
    for (i, slot) in group_rows.iter_mut().enumerate().take(group_len) {
        if let Some(row) = get_row(i) {
            *slot = Some(row);
            if anchor_slot.is_none() {
                anchor_slot = Some((i, row));
            }
        }
    }
    let (anchor_idx, anchor) = match anchor_slot {
        Some((i, row)) => (Some(i), row),
        // An all-NULL 8-row group uses the empty anchor "".
        None => (None, &b""[..]),
    };
    on_anchor(anchor);
    let anchor_cap = &anchor[..anchor.len().min(usize::from(u16::MAX))];
    for (i, &slot) in group_rows.iter().enumerate().take(group_len) {
        match slot {
            Some(row) => {
                let is_anchor = anchor_idx == Some(i);
                let prefix_len = stride8_row_prefix_len(anchor_cap, row, is_anchor);
                on_row(i, Some(row), is_anchor, prefix_len);
            }
            None => on_row(i, None, false, 0),
        }
    }
}

/// Pick each 8-row group's anchor, every row's shared prefix length with it, and fused
/// `row_out_offsets` in a single pass over `rows`.
pub(in crate::block) fn encode_stride8_prefix_anchors<'a, R: RowSource<'a>>(
    rows: &R,
) -> Stride8Anchors {
    let row_count = rows.len();
    let anchor_count = row_count.div_ceil(STRIDE8_ROWS);
    let mut anchor_data = Vec::with_capacity(anchor_count * 16 + DECODE_BUFFER_PADDING as usize);
    let mut anchor_offsets = Vec::with_capacity(anchor_count + 1);
    anchor_offsets.push(0u32);
    let mut prefix_lens = Vec::with_capacity(row_count);
    let mut row_out_offsets = Vec::with_capacity(row_count + 1);
    row_out_offsets.push(0u32);
    let mut running_offset = 0u32;
    let mut total_residual_bytes = 0usize;
    let mut all_ascii = true;

    for group_index in 0..anchor_count {
        let base_row = group_index * STRIDE8_ROWS;
        let group_len = (row_count - base_row).min(STRIDE8_ROWS);
        for_each_stride8_group_row(
            group_len,
            |i| rows.row_opt(base_row + i),
            |anchor| {
                anchor_data.extend_from_slice(anchor);
                anchor_offsets.push(narrow(anchor_data.len()));
            },
            |_, row_opt, _, prefix_len| {
                let Some(row) = row_opt else {
                    prefix_lens.push(0u16);
                    row_out_offsets.push(running_offset);
                    return;
                };
                running_offset += narrow::<u32, _>(row.len());
                row_out_offsets.push(running_offset);
                if all_ascii && !row.is_ascii() {
                    all_ascii = false;
                }
                prefix_lens.push(narrow(prefix_len));
                total_residual_bytes += row.len() - prefix_len;
            },
        );
    }
    assert_eq!(prefix_lens.len(), row_count, "one prefix length per row");
    assert_eq!(
        anchor_offsets.len(),
        anchor_count + 1,
        "one anchor per 8-row group plus the end offset"
    );
    Stride8Anchors {
        anchors: AnchorBytesOwned {
            data: anchor_data,
            byte_offsets: anchor_offsets,
        },
        prefix_lens,
        row_out_offsets,
        total_raw_bytes: u64::from(running_offset),
        total_residual_bytes: total_residual_bytes as u64,
        all_ascii,
    }
}

/// [`encode_prefix_dictionary_row_anchors`] result.
pub(in crate::block) struct PrefixDictRowAnchors {
    /// Per-row anchor id (`0` = no prefix or NULL, `i + 1` = `sorted_prefixes[i]`).
    pub(in crate::block) row_anchors: Vec<u8>,
    /// Prefix-sum decoded row output offsets (`row_count + 1`).
    pub(in crate::block) row_out_offsets: Vec<u32>,
    /// Total uncompressed row bytes (`row_out_offsets[row_count]`).
    pub(in crate::block) total_raw_bytes: u64,
    /// Bytes left for the residuals after removing the matched prefixes.
    pub(in crate::block) total_residual_bytes: u64,
    /// True iff every byte across all valid rows is ASCII (`<= 0x7F`).
    pub(in crate::block) all_ascii: bool,
}

/// Each row's `PrefixDictionary` anchor id (`0` = no prefix or NULL, `i + 1` =
/// `sorted_prefixes[i]`), fused `row_out_offsets`, and the residual bytes left after removing the
/// matched prefixes.
pub(in crate::block) fn encode_prefix_dictionary_row_anchors<'a, R: RowSource<'a>>(
    rows: &R,
    sorted_prefixes: &[&[u8]],
) -> PrefixDictRowAnchors {
    let buckets = prefix_first_byte_buckets(sorted_prefixes);
    let row_count = rows.len();
    let mut row_anchors = Vec::with_capacity(row_count);
    let mut row_out_offsets = Vec::with_capacity(row_count + 1);
    row_out_offsets.push(0u32);
    let mut running_offset = 0u32;
    let mut total_residual_bytes = 0usize;
    let mut all_ascii = true;
    for row_index in 0..row_count {
        let Some(row) = rows.row_opt(row_index) else {
            row_anchors.push(0u8);
            row_out_offsets.push(running_offset);
            continue;
        };
        running_offset += narrow::<u32, _>(row.len());
        row_out_offsets.push(running_offset);
        if all_ascii && !row.is_ascii() {
            all_ascii = false;
        }
        match encode_prefix_dictionary_match(row, sorted_prefixes, &buckets) {
            Some(prefix_index) => {
                row_anchors.push(narrow(prefix_index + 1));
                total_residual_bytes += row.len() - sorted_prefixes[prefix_index].len();
            }
            None => {
                row_anchors.push(0u8);
                total_residual_bytes += row.len();
            }
        }
    }
    assert_eq!(row_anchors.len(), row_count, "one anchor id per row");
    PrefixDictRowAnchors {
        row_anchors,
        row_out_offsets,
        total_raw_bytes: u64::from(running_offset),
        total_residual_bytes: total_residual_bytes as u64,
        all_ascii,
    }
}

/// Index of the longest prefix in `sorted_prefixes` that `row` starts with, looked up in the
/// row's first-byte bucket. The prefixes are prefix-free, so at most one matches.
pub(in crate::block) fn encode_prefix_dictionary_match(
    row: &[u8],
    sorted_prefixes: &[&[u8]],
    buckets: &[(u8, u8); 256],
) -> Option<usize> {
    let &first_byte = row.first()?;
    let (start, end) = buckets[usize::from(first_byte)];
    let (bucket_start, bucket_end) = (usize::from(start), usize::from(end));
    if bucket_start >= bucket_end {
        return None;
    }
    if bucket_end - bucket_start == 1 {
        return row
            .starts_with(sorted_prefixes[bucket_start])
            .then_some(bucket_start);
    }
    let bucket = &sorted_prefixes[bucket_start..bucket_end];
    let position = bucket.partition_point(|&prefix| prefix <= row);
    (position > 0 && row.starts_with(bucket[position - 1])).then(|| bucket_start + position - 1)
}

/// O(1) first-byte bucket table indexing `sorted_prefixes`: bucket `b` is the index range of the
/// prefixes starting with byte `b` (sorted prefixes sharing a first byte are contiguous).
pub(in crate::block) fn prefix_first_byte_buckets(sorted_prefixes: &[&[u8]]) -> [(u8, u8); 256] {
    // The capacity keeps every bucket bound in `u8`.
    assert!(
        sorted_prefixes.len() <= PREFIX_DICTIONARY_PREFIXES_MAX,
        "mine_frequent_prefixes keeps at most PREFIX_DICTIONARY_PREFIXES_MAX prefixes"
    );
    assert!(
        sorted_prefixes.iter().all(|prefix| !prefix.is_empty()),
        "mined prefixes are at least MINED_PREFIX_LEN_MIN bytes; anchor 0 is the only empty one"
    );
    let mut buckets = [(0u8, 0u8); 256];
    let mut covered = 0usize;
    for bucket in sorted_prefixes.chunk_by(|left, right| left[0] == right[0]) {
        let end = covered + bucket.len();
        buckets[usize::from(bucket[0][0])] = (narrow(covered), narrow(end));
        covered = end;
    }
    assert_eq!(
        covered,
        sorted_prefixes.len(),
        "chunk_by covers every prefix"
    );
    buckets
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::input::FlatRows;
    use crate::{EncodeInput, FrseCodec};

    struct SyntheticLargeRows<'a> {
        backing: &'a [u8],
        distinct: usize,
        row_len: usize,
        row_count: usize,
    }

    impl<'a> RowSource<'a> for SyntheticLargeRows<'a> {
        fn len(&self) -> usize {
            self.row_count
        }
        fn has_nulls(&self) -> bool {
            false
        }
        fn null_count(&self) -> usize {
            0
        }
        fn row(&self, index: usize) -> &'a [u8] {
            let s = index % self.distinct;
            &self.backing[s..s + self.row_len]
        }
        fn row_opt(&self, index: usize) -> Option<&'a [u8]> {
            Some(self.row(index))
        }
    }

    #[test]
    fn whole_dictionary_dedup_roundtrip_and_anchor_cap_abort() {
        let rows: &[Option<&[u8]>] = &[
            Some(b"zebra"),
            None,
            Some(b"apple"),
            Some(b""),
            Some(b"zebra"),
            None,
            Some(b"\xff\x00"),
            Some(b"apple"),
        ];
        let (mut data, mut offsets, mut val) = (Vec::new(), vec![0u32], vec![0u8; 1]);
        for (i, r) in rows.iter().enumerate() {
            if let Some(b) = r {
                data.extend_from_slice(b);
                val[i / 8] |= 1u8 << (i % 8);
            }
            offsets.push(narrow(data.len()));
        }
        let src = FlatRows::new(&data, &offsets, Some(&val)).expect("valid");
        let sorted = deduplicate_whole_dictionary_rows(&src)
            .expect("fits")
            .sort_and_materialize();
        let slices: Vec<&[u8]> = sorted
            .anchor_offsets
            .windows(2)
            .map(|w| &sorted.anchor_data[w[0] as usize..w[1] as usize])
            .collect();
        assert!(slices.windows(2).all(|p| p[0] < p[1]));

        let buf = FrseCodec::default()
            .encode_with(EncodeInput::offsets(&data, &offsets).with_validity(&val))
            .expect("encode");
        let page = buf.as_page();
        let (mut dec, mut off) = (Vec::new(), Vec::new());
        page.decode().all(&mut dec, &mut off);
        for (i, exp) in rows.iter().enumerate() {
            assert_eq!(page.rows().is_valid(narrow(i)), Ok(exp.is_some()));
            assert_eq!(
                &dec[off[i] as usize..off[i + 1] as usize],
                exp.unwrap_or(&[])
            );
        }

        // Abort once unique anchor bytes exceed WHOLE_DICTIONARY_ANCHOR_BYTES_MAX.
        let distinct = WHOLE_DICTIONARY_FALLBACK_ROWS_MIN;
        let row_len = (WHOLE_DICTIONARY_ANCHOR_BYTES_MAX / distinct) + 1;
        let backing: Vec<u8> = (0..row_len + distinct)
            .map(|i| narrow(((i * 31) ^ (i >> 4)) & 0xFF))
            .collect();
        let big = SyntheticLargeRows {
            backing: &backing,
            distinct,
            row_len,
            row_count: distinct * 2,
        };
        assert!(deduplicate_whole_dictionary_rows(&big).is_none());
    }
}
