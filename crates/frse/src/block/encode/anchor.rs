//! Stage 1 (cross-row framing) block encoders:
//! - [`AnchorMode::WholeDictionary`](crate::AnchorMode::WholeDictionary): lexicographically sorted
//!   deduplicated dictionary (encoded recursively as a framed `dict_page`) + 64-row mini-block IDs.
//! - [`AnchorMode::Delta16`](crate::AnchorMode::Delta16): in-stream 16-row front-coded prefix
//!   delta framing (`plen = lcp(prev, row)` + suffix coded directly in Stage 2 residuals).

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use crate::block::DELTA16_GROUP_SIZE;
use crate::config::{
    DECODE_BUFFER_PADDING, WHOLE_DICTIONARY_ANCHOR_BYTES_MAX, WHOLE_DICTIONARY_FALLBACK_ROWS_MIN,
};
use crate::util::bytes::lcp_len;
use crate::util::input::RowSource;
use crate::util::narrow;

/// Zero-allocation `RowSource` view stripping a verified constant prefix of length `cp_len` from
/// every valid non-empty row (`row.len() == 0` and exact `const_prefix` rows yield `b""`).
pub(in crate::block) struct ConstPrefixStripped<'b, R> {
    pub(in crate::block) rows: &'b R,
    pub(in crate::block) cp_len: u32,
}

impl<'a, 'b, R: RowSource<'a>> RowSource<'b> for ConstPrefixStripped<'b, R>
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
        let cp_len = self.cp_len as usize;
        if row.len() <= cp_len {
            Some(&[])
        } else {
            Some(&row[cp_len..])
        }
    }
    #[inline(always)]
    fn validity_bitmap(&self) -> Option<&[u8]> {
        self.rows.validity_bitmap()
    }
    #[inline(always)]
    fn row_is_head(&self, index: usize) -> bool {
        self.rows.row_is_head(index)
    }
}

/// Verified full-block global constant prefix across all non-empty valid rows.
#[derive(Clone, Copy)]
pub(in crate::block) struct ExactConstPrefix<'a> {
    pub(in crate::block) cp: &'a [u8],
    pub(in crate::block) nonempty_rows: u32,
    pub(in crate::block) has_valid_empty: bool,
}

impl ExactConstPrefix<'_> {
    pub(in crate::block) const EMPTY: Self = Self {
        cp: &[],
        nonempty_rows: 0,
        has_valid_empty: false,
    };

    /// Standard break-even threshold (4 B directory entry + `cp.len()` bytes + 16 B margin,
    /// requiring `cp.len() >= 2`).
    #[inline]
    #[must_use]
    pub(in crate::block) fn clears_standard_threshold(&self) -> bool {
        let len = self.cp.len();
        len >= 2 && (self.nonempty_rows as usize).saturating_mul(len) > 4 + len + 16
    }

    /// Whether `FLAG_CONST_PREFIX_ALLOWS_EMPTY` must be set for `rows` under `store_validity`.
    #[inline]
    #[must_use]
    pub(in crate::block) const fn allows_empty(
        &self,
        has_nulls: bool,
        store_validity: bool,
    ) -> bool {
        self.has_valid_empty || (!store_validity && has_nulls)
    }
}

/// True iff a verified global `const_prefix` of length `cp_len` clears `Delta16`'s leader
/// break-even floor (`leaders * cp_len > 4 + cp_len`), where only the
/// `ceil(nonempty_rows / DELTA16_GROUP_SIZE)` group leaders save `cp_len` bytes because
/// non-leader rows already share `const_prefix` via `Delta16` prefix lengths.
#[inline]
#[must_use]
pub(in crate::block) const fn delta16_const_prefix_worthwhile(
    nonempty_rows: usize,
    cp_len: usize,
) -> bool {
    let leaders = nonempty_rows.div_ceil(DELTA16_GROUP_SIZE);
    leaders.saturating_mul(cp_len) > 4 + cp_len
}

/// Verify and refine `candidate_cp` (from `AnchorSample::sample_const_prefix`) to the exact global
/// LCP across all valid non-empty rows in `rows`, exiting immediately if any row drops the LCP to 0.
pub(in crate::block) fn detect_exact_const_prefix<'a, R: RowSource<'a>>(
    rows: &R,
    candidate_cp: &'a [u8],
) -> ExactConstPrefix<'a> {
    if candidate_cp.is_empty() {
        return ExactConstPrefix::EMPTY;
    }
    let mut cp = candidate_cp;
    let mut nonempty_rows = 0u32;
    let mut has_valid_empty = false;
    for row_index in 0..rows.len() {
        let Some(row) = rows.row_opt(row_index) else {
            continue;
        };
        if row.is_empty() {
            has_valid_empty = true;
            continue;
        }
        nonempty_rows += 1;
        let common = lcp_len(cp, row);
        if common == 0 {
            return ExactConstPrefix::EMPTY;
        }
        cp = &cp[..common];
    }
    if nonempty_rows == 0 {
        return ExactConstPrefix::EMPTY;
    }
    ExactConstPrefix {
        cp,
        nonempty_rows,
        has_valid_empty,
    }
}

/// Zero-allocation `RowSource` view of `Delta16` residual suffixes
/// (`&rows.row(i)[cp_len + prefix_lens[i]..]`, yielding `&[]` for rows with `row.len() <= cp_len`).
pub(in crate::block) struct Delta16Residuals<'b, R> {
    pub(in crate::block) rows: &'b R,
    pub(in crate::block) prefix_lens: &'b [u32],
    pub(in crate::block) cp_len: u32,
}

impl<'a, 'b, R: RowSource<'a>> RowSource<'b> for Delta16Residuals<'b, R>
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
        let cp_len = self.cp_len as usize;
        if row.len() <= cp_len {
            Some(&[])
        } else {
            Some(&row[cp_len + self.prefix_lens[index] as usize..])
        }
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
        let row_len: u32 = narrow(row.len());
        total_raw += row_len;
        seen_valid += 1;
        let anchor_id = match seen_values.entry(row) {
            Entry::Occupied(entry) => *entry.get(),
            Entry::Vacant(entry) => {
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
    let distinct = unique_rows.len();
    let total_raw_usize = total_raw as usize;
    if whole_dictionary_exceeds_raw(seen_valid, distinct, unique_bytes, total_raw_usize)
        || (distinct * 2 > seen_valid && unique_bytes * 4 > total_raw_usize * 3)
    {
        return None;
    }
    Some(WholeDictionaryDedup {
        unique_rows,
        unique_bytes: narrow(unique_bytes),
        ids,
        total_raw,
    })
}

/// [`encode_delta16_prefix_lens`] result.
pub(in crate::block) struct Delta16Anchors {
    /// Per-row shared prefix length with the previous non-empty row in the same 16-row group
    /// (`0` for NULL, empty, and group-leader rows).
    pub(in crate::block) prefix_lens: Vec<u32>,
    /// Prefix-sum decoded row output offsets (`row_count + 1`).
    pub(in crate::block) row_out_offsets: Vec<u32>,
    /// Total uncompressed row bytes (`row_out_offsets[row_count]`).
    pub(in crate::block) total_raw_bytes: u64,
    /// Bytes left for Stage 2 residuals (`sum(row_len - plen)`).
    pub(in crate::block) total_residual_bytes: u64,
    /// True iff every byte across all valid rows is ASCII (`<= 0x7F`).
    pub(in crate::block) all_ascii: bool,
}

/// Visit one `Delta16` group (up to [`DELTA16_GROUP_SIZE`] rows), chaining `prev` across rows
/// with `body_len > 0` (`row.len() > cp_len`; NULL, empty, and exact `const_prefix` rows emit
/// `plen = 0` without updating `prev`) and passing `(slot_idx, row_opt, body_prefix_len)` to
/// `on_row` with zero allocation.
#[inline(always)]
pub(super) fn for_each_delta16_group_row_stripped<'a>(
    group_len: usize,
    cp_len: usize,
    mut get_row: impl FnMut(usize) -> Option<&'a [u8]>,
    mut on_row: impl FnMut(usize, Option<&'a [u8]>, usize),
) {
    let mut prev_body: Option<&'a [u8]> = None;
    for i in 0..group_len {
        match get_row(i) {
            Some(row) if row.len() > cp_len => {
                let body = &row[cp_len..];
                let prefix_len = match prev_body {
                    Some(prev) => lcp_len(prev, body),
                    None => 0,
                };
                prev_body = Some(body);
                on_row(i, Some(row), prefix_len);
            }
            other => {
                on_row(i, other, 0);
            }
        }
    }
}

/// Compute per-row `Delta16` shared prefix lengths (over post-`const_prefix` bodies), fused
/// `row_out_offsets` (original full decoded lengths), total residual bytes, and `all_ascii` in a
/// single pass over `rows`.
pub(in crate::block) fn encode_delta16_prefix_lens<'a, R: RowSource<'a>>(
    rows: &R,
    cp_len: usize,
) -> Delta16Anchors {
    let row_count = rows.len();
    let group_count = row_count.div_ceil(DELTA16_GROUP_SIZE);
    let mut prefix_lens = Vec::with_capacity(row_count);
    let mut row_out_offsets = Vec::with_capacity(row_count + 1);
    row_out_offsets.push(0u32);
    let mut running_offset = 0u32;
    let mut total_residual_bytes = 0usize;
    let mut all_ascii = true;

    for group_index in 0..group_count {
        let base_row = group_index * DELTA16_GROUP_SIZE;
        let group_len = (row_count - base_row).min(DELTA16_GROUP_SIZE);
        for_each_delta16_group_row_stripped(
            group_len,
            cp_len,
            |i| rows.row_opt(base_row + i),
            |_, row_opt, prefix_len| {
                let Some(row) = row_opt else {
                    prefix_lens.push(0u32);
                    row_out_offsets.push(running_offset);
                    return;
                };
                running_offset += narrow::<u32, _>(row.len());
                row_out_offsets.push(running_offset);
                if all_ascii && !row.is_ascii() {
                    all_ascii = false;
                }
                prefix_lens.push(narrow(prefix_len));
                if row.len() > cp_len {
                    total_residual_bytes += row.len() - cp_len - prefix_len;
                }
            },
        );
    }
    assert_eq!(prefix_lens.len(), row_count, "one prefix length per row");
    Delta16Anchors {
        prefix_lens,
        row_out_offsets,
        total_raw_bytes: u64::from(running_offset),
        total_residual_bytes: total_residual_bytes as u64,
        all_ascii,
    }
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

    #[test]
    fn delta16_skips_empty_and_null_rows_without_breaking_chain() {
        let rows: &[Option<&[u8]>] = &[
            None,
            Some(b""),
            Some(b"https://example.com/a"),
            None,
            Some(b""),
            Some(b"https://example.com/ab"),
            Some(b"https://example.com/abc"),
        ];
        let mut plens = Vec::new();
        for_each_delta16_group_row_stripped(
            rows.len(),
            0,
            |i| rows[i],
            |_, _, plen| plens.push(plen),
        );
        assert_eq!(plens, vec![0, 0, 0, 0, 0, 21, 22]);
    }
}
