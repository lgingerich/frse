//! Strict-`O(1)`-random-access Preset-Dictionary Row-Local LZ77 (`RowLz`) micro-codec.
//!
//! Each row is compressed independently against an optional static page-level preset dictionary
//! `dict` (`0..=32_768` bytes) using standard byte-aligned LZ4 sequences. Every back-reference
//! targets either earlier bytes within the same row (`offset <= out_pos`) or `dict`
//! (`offset > out_pos`), with zero cross-row dependencies so `decode().row(r)` remains strictly
//! `O(1)` and zero-copy random access is preserved on multi-kilobyte JSON/HTML/log blobs.
//!
//! Wire layout of `[7] RESIDUALS` under `ResidualMode::RowLz`:
//! ```text
//! [dict_len: u16 LE]                     (0..=LZ_DICT_MAX_LEN)
//! [dict_bytes: [u8; dict_len]]           (optional raw preset dictionary bytes)
//! [stream_len: u32 LE]                   (byte length of concatenated per-row LZ4 streams)
//! [lz_stream: [u8; stream_len]]          (per-row LZ4 sequences)
//! [comp_lens: IndexedPackedU32(num_rows)] (exact compressed byte length per row; sum == stream_len)
//! ```

use std::ops::Range;

use crate::errors::FrseError;
use crate::util::bytes::{FIBONACCI_HASH_MULTIPLIER, lcp_len};
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::input::RowSource;
use crate::util::narrow;
use crate::util::sample::visit_strided_rows;
use crate::util::wire::PACKED_GROUP_SIZE;

/// Maximum preset dictionary length (`32 KiB`, fitting inside a 16-bit LZ4 distance window
/// alongside up to `32 KiB` of intra-row history).
const LZ_DICT_MAX_LEN: usize = 32 * 1024;

/// Maximum LZ4 back-reference distance (`u16::MAX = 65_535` bytes).
const LZ_MAX_DIST: usize = u16::MAX as usize;

/// Minimum LZ4 match length (`4` bytes).
const LZ_MIN_MATCH: usize = 4;

/// Extra writable scratch headroom (bytes) allowing 16-byte wildcard copies through the end of a
/// decoded `RowLz` row without falling back to `memcpy` on the final 16 bytes.
pub(crate) const ROW_LZ_DECODE_PAD: usize = 16;

/// Hash table sizes for 4-byte LZ4 match lookup (2-way associative, L1d/L2-resident).
const DICT_HASH_BITS: u32 = 13;
const DICT_HASH_SIZE: usize = 1 << DICT_HASH_BITS;
const ROW_HASH_BITS: u32 = 12;
const ROW_HASH_SIZE: usize = 1 << ROW_HASH_BITS;

/// Seed table size for preset dictionary mining (`16_384` slots).
const SEED_BITS: u32 = 14;
const SEED_SIZE: usize = 1 << SEED_BITS;
const SEED_MASK: usize = SEED_SIZE - 1;
const SEED_SAMPLE_MAX_BYTES: usize = 96 * 1024;
const SEED_ROW_CAP_BYTES: usize = 4096;

#[inline(always)]
fn hash4_raw(bytes: &[u8], pos: usize) -> u32 {
    let w = u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
    w.wrapping_mul(FIBONACCI_HASH_MULTIPLIER)
}

#[inline(always)]
fn hash4_slot(h: u32, bits: u32) -> usize {
    (h >> (32 - bits)) as usize
}

#[inline(always)]
fn hash6(bytes: &[u8], pos: usize) -> (usize, u32) {
    let lo = u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
    let hi = u16::from_le_bytes([bytes[pos + 4], bytes[pos + 5]]);
    let mixed =
        lo.wrapping_mul(FIBONACCI_HASH_MULTIPLIER) ^ (u32::from(hi).wrapping_mul(2_246_822_519));
    let fp = mixed.rotate_right(13) ^ lo;
    ((mixed >> (32 - SEED_BITS)) as usize & SEED_MASK, fp)
}

/// Borrowed zero-copy view of a validated `[7] RESIDUALS` section for `ResidualMode::RowLz`.
#[derive(Clone, Copy)]
pub(crate) struct RowLzPayloadView<'a> {
    dict: &'a [u8],
    stream: &'a [u8],
    comp_lens: IndexedPackedU32<'a>,
}

impl<'a> RowLzPayloadView<'a> {
    #[inline(always)]
    pub(crate) const fn comp_lens(&self) -> IndexedPackedU32<'a> {
        self.comp_lens
    }
}

struct RowLzSectionParts<'a> {
    dict: &'a [u8],
    stream: &'a [u8],
    comp_wire: &'a [u8],
}

impl<'a> RowLzPayloadView<'a> {
    #[inline]
    fn parse_section_parts(section: &'a [u8]) -> Result<RowLzSectionParts<'a>, FrseError> {
        if section.len() < 2 {
            return Err(FrseError::Truncated {
                expected: 2,
                actual: section.len() as u64,
            });
        }
        let dict_len = usize::from(u16::from_le_bytes([section[0], section[1]]));
        if dict_len > LZ_DICT_MAX_LEN {
            return Err(FrseError::CorruptBlock {
                detail: "RowLz preset dictionary exceeds 32 KiB limit",
            });
        }
        let stream_hdr = 2 + dict_len;
        if section.len() < stream_hdr + 4 {
            return Err(FrseError::Truncated {
                expected: (stream_hdr + 4) as u64,
                actual: section.len() as u64,
            });
        }
        let dict = &section[2..stream_hdr];
        let stream_len = u32::from_le_bytes([
            section[stream_hdr],
            section[stream_hdr + 1],
            section[stream_hdr + 2],
            section[stream_hdr + 3],
        ]) as usize;
        let comp_start =
            (stream_hdr + 4)
                .checked_add(stream_len)
                .ok_or(FrseError::CorruptBlock {
                    detail: "RowLz stream length overflow",
                })?;
        if section.len() < comp_start {
            return Err(FrseError::Truncated {
                expected: comp_start as u64,
                actual: section.len() as u64,
            });
        }
        Ok(RowLzSectionParts {
            dict,
            stream: &section[stream_hdr + 4..comp_start],
            comp_wire: &section[comp_start..],
        })
    }

    /// Open in `O(1)` for trusted or already-validated pages.
    #[inline]
    pub(crate) fn open_trusted(section: &'a [u8], num_rows: u32) -> Result<Self, FrseError> {
        let parts = Self::parse_section_parts(section)?;
        let comp_lens = IndexedPackedU32::open_trusted(parts.comp_wire, num_rows)?;
        Ok(Self {
            dict: parts.dict,
            stream: parts.stream,
            comp_lens,
        })
    }

    /// Strict header + `IndexedPackedU32` validation returning a validated [`RowLzPayloadView`].
    pub(crate) fn validate_header(section: &'a [u8], num_rows: u32) -> Result<Self, FrseError> {
        let parts = Self::parse_section_parts(section)?;
        let (comp_lens, total_comp) =
            IndexedPackedU32::validate(parts.comp_wire, num_rows, u32::MAX)?;
        if total_comp as usize != parts.stream.len() {
            return Err(FrseError::CorruptBlock {
                detail: "RowLz stream length does not match sum of row compressed lengths",
            });
        }
        Ok(Self {
            dict: parts.dict,
            stream: parts.stream,
            comp_lens,
        })
    }

    /// Total byte length of the concatenated compressed LZ4 stream.
    #[inline(always)]
    #[must_use]
    pub(crate) fn stream_len(&self) -> usize {
        self.stream.len()
    }

    /// Unpack compressed row lengths for 64-row group `group_index` into cumulative stream byte
    /// offsets `comp_offs[0..=glen]`, returning `glen`.
    #[inline]
    pub(crate) fn unpack_group_offsets(
        &self,
        group_index: usize,
        comp_offs: &mut [usize; PACKED_GROUP_SIZE + 1],
    ) -> usize {
        let mut clen_buf = [0u32; PACKED_GROUP_SIZE];
        let glen = self.comp_lens.unpack_group(group_index, &mut clen_buf);
        comp_offs[0] = self.comp_lens.group_cum(group_index) as usize;
        for i in 0..glen {
            comp_offs[i + 1] = comp_offs[i] + clen_buf[i] as usize;
        }
        glen
    }

    #[inline(always)]
    fn row_comp_slice(&self, row_id: usize) -> &'a [u8] {
        let (off, len) = self.comp_lens.offset_and_len_at(row_id);
        let start = off as usize;
        &self.stream[start..start + len as usize]
    }

    /// Decode one validated row (`row_id`) into `out` (whose length MUST equal the row's decoded
    /// residual length).
    #[inline]
    pub(crate) fn decode_row(&self, row_id: usize, out: &mut [u8]) {
        decode_row_lz(self.dict, self.row_comp_slice(row_id), out);
    }

    /// Decode only the first `target.len()` bytes of one validated row (`row_id`), returning the
    /// number of bytes written.
    #[inline]
    pub(crate) fn decode_row_prefix(&self, row_id: usize, target: &mut [u8]) -> usize {
        decode_row_lz_prefix(self.dict, self.row_comp_slice(row_id), target)
    }

    /// Decode one validated row from a precomputed stream `span` (from
    /// [`Self::unpack_group_offsets`]) into `out`.
    #[inline]
    pub(crate) fn decode_span(&self, span: Range<usize>, out: &mut [u8]) {
        decode_row_lz(self.dict, &self.stream[span], out);
    }

    /// Decode one validated row from a precomputed stream `span` into `out_padded` (with at least
    /// `expected_len` bytes, plus optional [`ROW_LZ_DECODE_PAD`] headroom for 16-byte wild copies
    /// through the tail of the row).
    #[inline]
    pub(crate) fn decode_span_padded(
        &self,
        span: Range<usize>,
        out_padded: &mut [u8],
        expected_len: usize,
    ) {
        decode_row_lz_inner(self.dict, &self.stream[span], out_padded, expected_len);
    }

    /// Decode only the first `target.len()` bytes of a precomputed stream `span` (from
    /// [`Self::unpack_group_offsets`]), returning the number of bytes written.
    #[inline]
    pub(crate) fn decode_span_prefix(&self, span: Range<usize>, target: &mut [u8]) -> usize {
        decode_row_lz_prefix(self.dict, &self.stream[span], target)
    }

    /// Build an optional non-ASCII prefix-sum array over the preset dictionary (`None` when the
    /// dictionary is all ASCII or `!check_ascii`).
    pub(crate) fn build_dict_non_ascii_prefix(&self, check_ascii: bool) -> Option<Vec<u32>> {
        build_dict_non_ascii_prefix(self.dict, check_ascii)
    }

    /// Strict zero-allocation `O(span.len())` validator for one row's stream `span`.
    pub(crate) fn validate_span(
        &self,
        span: Range<usize>,
        expected_out_len: usize,
        check_ascii: bool,
        dict_non_ascii_prefix: Option<&[u32]>,
    ) -> Result<(), FrseError> {
        validate_row_lz(
            self.dict.len(),
            &self.stream[span],
            expected_out_len,
            check_ascii,
            dict_non_ascii_prefix,
        )
    }
}

// ================================================================================================
// Preset Dictionary Builder (Two-Occurrence Bidirectional Exact Substring Miner)
// ================================================================================================

#[derive(Debug, Clone, Copy)]
struct SeedSlot {
    fp: u32,
    count: u16,
    row_a: u16,
    pos_a: u16,
    row_b: u16,
    pos_b: u16,
}

impl SeedSlot {
    const EMPTY: Self = Self {
        fp: 0,
        count: 0,
        row_a: 0,
        pos_a: 0,
        row_b: 0,
        pos_b: 0,
    };
}

fn collect_dict_sample<'a>(rows: &dyn RowSource<'a>) -> Vec<&'a [u8]> {
    let valid_est = rows.len().saturating_sub(rows.null_count());
    if valid_est < 2 {
        return Vec::new();
    }
    let mut sample = Vec::with_capacity(256);
    let mut total = 0usize;
    let mut short_visits = 0usize;
    visit_strided_rows(rows, valid_est, 256, true, |_pass, _idx, row: &'a [u8]| {
        if row.len() >= 12 {
            let slice = &row[..row.len().min(SEED_ROW_CAP_BYTES)];
            sample.push(slice);
            total += slice.len();
            total >= SEED_SAMPLE_MAX_BYTES || sample.len() >= u16::MAX as usize
        } else {
            short_visits += 1;
            short_visits >= 4_096
        }
    });
    sample
}

fn extend_seed_pair<'a>(a: &'a [u8], pos_a: usize, b: &'a [u8], pos_b: usize) -> &'a [u8] {
    let mut la = pos_a;
    let mut lb = pos_b;
    let max_left = la.min(lb).min(48);
    let mut moved = 0usize;
    while moved < max_left && a[la - 1] == b[lb - 1] {
        la -= 1;
        lb -= 1;
        moved += 1;
    }
    let ext_right = lcp_len(&a[pos_a + 6..], &b[pos_b + 6..]).min(192);
    let ra = pos_a + 6 + ext_right;
    &a[la..ra]
}

fn mine_hot_seeds(sample: &[&[u8]], table: &mut Vec<SeedSlot>) -> Vec<SeedSlot> {
    if table.len() != SEED_SIZE {
        table.resize(SEED_SIZE, SeedSlot::EMPTY);
    }
    table.fill(SeedSlot::EMPTY);
    for (ri, &row) in sample.iter().enumerate() {
        let mut p = 0usize;
        while p + 6 <= row.len() {
            let (slot_idx, fp) = hash6(row, p);
            let slot = &mut table[slot_idx];
            if slot.count == 0 {
                slot.fp = fp;
                slot.count = 1;
                slot.row_a = narrow(ri);
                slot.pos_a = narrow(p);
            } else if slot.fp == fp {
                if slot.count == 1
                    && (slot.row_a as usize != ri || (p > slot.pos_a as usize + 6))
                    && sample[slot.row_a as usize][slot.pos_a as usize..slot.pos_a as usize + 6]
                        == row[p..p + 6]
                {
                    slot.row_b = narrow(ri);
                    slot.pos_b = narrow(p);
                    slot.count = 2;
                } else if slot.count >= 2 {
                    slot.count = slot.count.saturating_add(1);
                }
            }
            p += 2;
        }
    }
    let mut hot: Vec<SeedSlot> = table.iter().copied().filter(|s| s.count >= 3).collect();
    hot.sort_unstable_by(|a, b| b.count.cmp(&a.count).then_with(|| a.fp.cmp(&b.fp)));
    hot
}

/// Build a compact static preset dictionary (`<= budget.min(LZ_DICT_MAX_LEN)` bytes) of frequent
/// exact repeated substrings across `rows` in `< 0.5 ms`, ordered coldest-first so the hottest
/// phrases sit at the end of `dict` (smallest back-reference distance from `row[0]`), writing into
/// `dict_out` and reusing `seed_table` / `dict_ht`.
fn build_preset_dict_into<'a>(
    rows: &dyn RowSource<'a>,
    budget: usize,
    seed_table: &mut Vec<SeedSlot>,
    dict_ht: &mut [[u16; 2]],
    dict_out: &mut Vec<u8>,
) {
    dict_out.clear();
    let cap = budget.min(LZ_DICT_MAX_LEN);
    if cap < 64 {
        return;
    }
    let sample = collect_dict_sample(rows);
    if sample.len() < 2 {
        return;
    }
    let hot = mine_hot_seeds(&sample, seed_table);
    if hot.is_empty() {
        return;
    }
    // Extend the hottest seeds and re-rank by estimated gross byte savings `count * (len - 3)`
    // so long repeated JSON/URL schemas outrank short 6-byte fragments.
    let mut candidates: Vec<(usize, u32, &[u8])> = Vec::with_capacity(hot.len().min(1024));
    for s in hot.into_iter().take(1024) {
        let ra = sample[s.row_a as usize];
        let rb = sample[s.row_b as usize];
        let snippet = extend_seed_pair(ra, s.pos_a as usize, rb, s.pos_b as usize);
        if snippet.len() >= 6 && (snippet.len() >= 8 || s.count >= 4) {
            let score = usize::from(s.count) * (snippet.len() - 3);
            candidates.push((score, s.fp, snippet));
        }
    }
    candidates.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.2.len().cmp(&a.2.len()))
            .then_with(|| a.1.cmp(&b.1))
    });

    let mut chosen: Vec<&[u8]> = Vec::with_capacity(256);
    let mut scratch_dict = Vec::with_capacity(cap.min(8192));
    dict_ht.fill([0u16; 2]);
    for (_, _, snippet) in candidates {
        if scratch_dict.len() + snippet.len() > cap
            || is_covered_in_dict(&scratch_dict, dict_ht, snippet)
        {
            continue;
        }
        let base = scratch_dict.len();
        scratch_dict.extend_from_slice(snippet);
        chosen.push(snippet);
        for off in 0..snippet.len().saturating_sub(3) {
            let abs = base + off;
            if abs + 4 <= scratch_dict.len() {
                let b = &mut dict_ht[hash4_slot(hash4_raw(&scratch_dict, abs), DICT_HASH_BITS)];
                b[1] = b[0];
                b[0] = narrow::<u16, _>(abs + 1);
            }
        }
        if scratch_dict.len() + 16 >= cap {
            break;
        }
    }
    if scratch_dict.len() < 32 {
        return;
    }
    // Emit coldest-first so hottest snippets sit at the end of `dict` (closest to `row[0]`),
    // keeping them inside the 64 KiB LZ4 window even deep inside 32–60 KiB rows.
    dict_out.reserve(scratch_dict.len());
    for snippet in chosen.into_iter().rev() {
        dict_out.extend_from_slice(snippet);
    }
}

fn is_covered_in_dict(scratch_dict: &[u8], dict_ht: &[[u16; 2]], snippet: &[u8]) -> bool {
    let probes = (snippet.len() - 3).div_ceil(4);
    let mut hits = 0usize;
    let mut q = 0usize;
    while q + 4 <= snippet.len() {
        let bucket = dict_ht[hash4_slot(hash4_raw(snippet, q), DICT_HASH_BITS)];
        let matched = bucket.iter().any(|&entry| {
            entry != 0 && {
                let dpos = (entry - 1) as usize;
                dpos + 4 <= scratch_dict.len() && scratch_dict[dpos..dpos + 4] == snippet[q..q + 4]
            }
        });
        if matched {
            hits += 1;
        }
        q += 4;
    }
    hits * 4 >= probes * 3
}

// ================================================================================================
// Fast 2-Way Dual-Hash LZ4 Row Encoder (O(1) Per-Row Reset, Zero-Alloc Per Row)
// ================================================================================================

#[derive(Debug, Clone, Copy)]
struct RowSlot {
    epoch: u32,
    pos: u32,
}

impl RowSlot {
    const EMPTY: Self = Self { epoch: 0, pos: 0 };
}

/// Reusable hash tables for [`RowLzEncoder`] and preset dictionary mining.
#[derive(Debug)]
struct RowLzTables {
    dict_ht: Vec<[u16; 2]>,
    row_ht: Vec<[RowSlot; 2]>,
    seed_table: Vec<SeedSlot>,
    epoch: u32,
}

impl RowLzTables {
    fn new() -> Self {
        Self {
            dict_ht: vec![[0u16; 2]; DICT_HASH_SIZE],
            row_ht: vec![[RowSlot::EMPTY; 2]; ROW_HASH_SIZE],
            seed_table: Vec::new(),
            epoch: 0,
        }
    }
}

/// Caller-owned reusable workspace for `RowLz` preset dictionary mining and row encoding,
/// eliminating per-page allocation of `dict_ht` (32 KiB), `row_ht` (64 KiB), `seed_table`
/// (256 KiB), and the preset dictionary buffer.
#[derive(Debug)]
pub(crate) struct RowLzScratch {
    tables: RowLzTables,
    dict_buf: Vec<u8>,
}

/// Typestate handle returned by [`RowLzScratch::prepare_dict`], proving that the preset dictionary
/// has been mined for the current page before constructing a [`RowLzEncoder`].
#[derive(Debug)]
pub(crate) struct PreparedRowLzDict<'s> {
    scratch: &'s mut RowLzScratch,
}

impl<'s> PreparedRowLzDict<'s> {
    /// Borrow the mined preset dictionary bytes (`<= budget.min(LZ_DICT_MAX_LEN)`).
    #[inline]
    #[must_use]
    pub(crate) fn dict(&self) -> &[u8] {
        &self.scratch.dict_buf
    }

    /// Consume this handle and build a [`RowLzEncoder`] bound to the prepared dictionary,
    /// reusing `row_ht` in `O(1)` via the persistent epoch counter.
    #[must_use]
    pub(crate) fn into_encoder(self) -> RowLzEncoder<'s, 's> {
        RowLzEncoder::with_tables(&self.scratch.dict_buf, &mut self.scratch.tables)
    }
}

impl RowLzScratch {
    /// Allocate a reusable `RowLz` encoder scratch workspace.
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            tables: RowLzTables::new(),
            dict_buf: Vec::new(),
        }
    }

    /// Mine a preset dictionary (`<= budget.min(LZ_DICT_MAX_LEN)` bytes) into internal scratch
    /// storage and return a [`PreparedRowLzDict`] handle to inspect the dictionary or build an
    /// encoder.
    #[must_use]
    pub(crate) fn prepare_dict<'a>(
        &mut self,
        rows: &dyn RowSource<'a>,
        budget: usize,
    ) -> PreparedRowLzDict<'_> {
        build_preset_dict_into(
            rows,
            budget,
            &mut self.tables.seed_table,
            &mut self.tables.dict_ht,
            &mut self.dict_buf,
        );
        PreparedRowLzDict { scratch: self }
    }
}

/// Reusable encoder state for compressing all rows of a page against a static `dict`.
pub(crate) struct RowLzEncoder<'d, 's> {
    dict: &'d [u8],
    tables: &'s mut RowLzTables,
}

impl<'d, 's> RowLzEncoder<'d, 's> {
    /// Prepare encoder tables once per page against `dict` (`dict.len() <= LZ_DICT_MAX_LEN`),
    /// reusing `tables.dict_ht` and `tables.row_ht` without heap allocation.
    #[must_use]
    fn with_tables(dict: &'d [u8], tables: &'s mut RowLzTables) -> Self {
        assert!(
            dict.len() <= LZ_DICT_MAX_LEN,
            "RowLz preset dictionary exceeds 32 KiB limit"
        );
        if dict.len() >= LZ_MIN_MATCH {
            tables.dict_ht.fill([0u16; 2]);
            for pos in 0..=dict.len() - LZ_MIN_MATCH {
                let b = &mut tables.dict_ht[hash4_slot(hash4_raw(dict, pos), DICT_HASH_BITS)];
                b[1] = b[0];
                b[0] = narrow::<u16, _>(pos + 1);
            }
        }
        Self { dict, tables }
    }

    #[inline]
    fn next_row_epoch(&mut self) -> u32 {
        if self.tables.epoch == u32::MAX {
            self.tables.row_ht.fill([RowSlot::EMPTY; 2]);
            self.tables.epoch = 1;
        } else {
            self.tables.epoch += 1;
        }
        self.tables.epoch
    }

    #[inline(always)]
    fn insert_row_hashed(&mut self, h: u32, pos: usize, epoch: u32) {
        let b = &mut self.tables.row_ht[hash4_slot(h, ROW_HASH_BITS)];
        b[1] = b[0];
        b[0] = RowSlot {
            epoch,
            pos: narrow(pos),
        };
    }

    #[inline(always)]
    fn best_match_at(&self, row: &[u8], pos: usize, h: u32, epoch: u32) -> (usize, usize) {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;

        let rbucket = self.tables.row_ht[hash4_slot(h, ROW_HASH_BITS)];
        for slot in rbucket {
            if slot.epoch != epoch {
                continue;
            }
            let cand = slot.pos as usize;
            let dist = pos - cand;
            if dist <= LZ_MAX_DIST && row[cand..cand + 4] == row[pos..pos + 4] {
                let mlen = 4 + lcp_len(&row[cand + 4..], &row[pos + 4..]);
                if mlen > best_len {
                    best_len = mlen;
                    best_dist = dist;
                }
            }
        }

        if self.dict.len() >= LZ_MIN_MATCH {
            let dbucket = self.tables.dict_ht[hash4_slot(h, DICT_HASH_BITS)];
            for entry in dbucket {
                if entry == 0 {
                    continue;
                }
                let dpos = (entry - 1) as usize;
                let dist = pos + (self.dict.len() - dpos);
                if dist <= LZ_MAX_DIST && self.dict[dpos..dpos + 4] == row[pos..pos + 4] {
                    let in_dict = 4 + lcp_len(&self.dict[dpos + 4..], &row[pos + 4..]);
                    let total = if dpos + in_dict == self.dict.len() {
                        in_dict + lcp_len(row, &row[pos + in_dict..])
                    } else {
                        in_dict
                    };
                    if total > best_len {
                        best_len = total;
                        best_dist = dist;
                    }
                }
            }
        }
        (best_len, best_dist)
    }

    /// Compress a single row appending its canonical LZ4 stream directly onto `out`.
    pub(crate) fn encode_row(&mut self, row: &[u8], out: &mut Vec<u8>) {
        if row.is_empty() {
            return;
        }
        if row.len() < LZ_MIN_MATCH {
            emit_final_literals(row, out);
            return;
        }
        let epoch = self.next_row_epoch();
        let limit = row.len() - LZ_MIN_MATCH;
        let mut anchor = 0usize;
        let mut pos = 0usize;

        while pos <= limit {
            let h = hash4_raw(row, pos);
            let (mut mlen, mut mdist) = self.best_match_at(row, pos, h, epoch);
            self.insert_row_hashed(h, pos, epoch);

            if mlen < LZ_MIN_MATCH {
                // LZ4 skip-step acceleration on incompressible runs (>64 B literals).
                pos += 1 + ((pos - anchor) >> 6);
                continue;
            }
            // One-step lazy match check for medium matches (< 24 B): improves ratio ~3-5%.
            if mlen < 24 && pos < limit {
                let next_h = hash4_raw(row, pos + 1);
                let (next_len, next_dist) = self.best_match_at(row, pos + 1, next_h, epoch);
                if next_len >= mlen + 2 {
                    pos += 1;
                    self.insert_row_hashed(next_h, pos, epoch);
                    mlen = next_len;
                    mdist = next_dist;
                }
            }

            emit_sequence(&row[anchor..pos], mdist, mlen, out);
            let next_pos = pos + mlen;
            if next_pos <= limit && mlen >= 6 {
                let tail_pos = next_pos - 2;
                self.insert_row_hashed(hash4_raw(row, tail_pos), tail_pos, epoch);
            }
            pos = next_pos;
            anchor = pos;
        }

        if anchor < row.len() {
            emit_final_literals(&row[anchor..], out);
        }
    }
}

#[inline(always)]
fn push_ext_len(mut rem: usize, out: &mut Vec<u8>) {
    while rem >= 255 {
        out.push(255);
        rem -= 255;
    }
    out.push(narrow(rem));
}

#[inline(always)]
fn emit_sequence(literals: &[u8], dist: usize, match_len: usize, out: &mut Vec<u8>) {
    // Debug-only on hot LZ encode sequence emitter; matcher guarantees valid match/distance.
    debug_assert!(
        match_len >= LZ_MIN_MATCH && (1..=LZ_MAX_DIST).contains(&dist),
        "emit_sequence requires match_len >= LZ_MIN_MATCH and 1 <= dist <= LZ_MAX_DIST"
    );
    let lit_len = literals.len();
    let m_extra = match_len - LZ_MIN_MATCH;
    let tok_lit: u8 = if lit_len >= 15 { 15 } else { narrow(lit_len) };
    let tok_m: u8 = if m_extra >= 15 { 15 } else { narrow(m_extra) };
    out.push((tok_lit << 4) | tok_m);
    if lit_len >= 15 {
        push_ext_len(lit_len - 15, out);
    }
    out.extend_from_slice(literals);
    out.extend_from_slice(&narrow::<u16, _>(dist).to_le_bytes());
    if m_extra >= 15 {
        push_ext_len(m_extra - 15, out);
    }
}

#[inline(always)]
fn emit_final_literals(literals: &[u8], out: &mut Vec<u8>) {
    let lit_len = literals.len();
    let tok_lit: u8 = if lit_len >= 15 { 15 } else { narrow(lit_len) };
    out.push(tok_lit << 4);
    if lit_len >= 15 {
        push_ext_len(lit_len - 15, out);
    }
    out.extend_from_slice(literals);
}

// ================================================================================================
// Safe-Rust Fast Decoder, Prefix Decoder & Zero-Alloc Canonical Validator
// ================================================================================================

#[inline(always)]
fn copy_overlap(out: &mut [u8], dst: usize, src: usize, len: usize) {
    // Debug-only on hot LZ decode copy; validated streams guarantee in-bounds back-reference.
    debug_assert!(
        src < dst && dst + len <= out.len(),
        "copy_overlap requires src < dst and dst + len <= out.len()"
    );
    let dist = dst - src;
    if dist >= len {
        out.copy_within(src..src + len, dst);
    } else if dist == 1 {
        let b = out[src];
        out[dst..dst + len].fill(b);
    } else {
        // Seed one full `dist`-byte period at `dst`, then double the copied prefix each step
        // to tile the period across `len`.
        out.copy_within(src..src + dist, dst);
        let mut copied = dist;
        while copied < len {
            let step = copied.min(len - copied);
            out.copy_within(dst..dst + step, dst + copied);
            copied += step;
        }
    }
}

/// Safe-Rust 16B/8B/4B wildcard copy from an external slice (`comp` or `dict`) into `out`,
/// avoiding libc `memcpy` call overhead on short 1–48 B runs (including snippets at the very end
/// of the preset dictionary where `sp + 16 > src.len()`) while keeping strict bounds safety.
#[inline(always)]
fn copy_wild_external(out: &mut [u8], op: usize, src: &[u8], sp: usize, len: usize) {
    if len <= 16 {
        if op + 16 <= out.len() && sp + 16 <= src.len() {
            let chunk: [u8; 16] = src[sp..sp + 16].try_into().expect("16B headroom verified");
            out[op..op + 16].copy_from_slice(&chunk);
            return;
        }
        if len >= 8 {
            let head: [u8; 8] = src[sp..sp + 8].try_into().expect("len >= 8");
            let tail: [u8; 8] = src[sp + len - 8..sp + len].try_into().expect("len >= 8");
            out[op..op + 8].copy_from_slice(&head);
            out[op + len - 8..op + len].copy_from_slice(&tail);
            return;
        }
        if op + 8 <= out.len() && sp + 8 <= src.len() {
            let chunk: [u8; 8] = src[sp..sp + 8].try_into().expect("8B headroom verified");
            out[op..op + 8].copy_from_slice(&chunk);
            return;
        }
        if len >= 4 {
            let head: [u8; 4] = src[sp..sp + 4].try_into().expect("len >= 4");
            let tail: [u8; 4] = src[sp + len - 4..sp + len].try_into().expect("len >= 4");
            out[op..op + 4].copy_from_slice(&head);
            out[op + len - 4..op + len].copy_from_slice(&tail);
            return;
        }
    } else if len <= 48 {
        let need = len.next_multiple_of(16);
        if op + need <= out.len() && sp + need <= src.len() {
            let mut k = 0usize;
            while k < len {
                let chunk: [u8; 16] = src[sp + k..sp + k + 16]
                    .try_into()
                    .expect("16B loop headroom verified");
                out[op + k..op + k + 16].copy_from_slice(&chunk);
                k += 16;
            }
            return;
        }
    }
    out[op..op + len].copy_from_slice(&src[sp..sp + len]);
}

/// Safe-Rust 16B/8B wildcard intra-row match copy when `offset >= 16` (or `>= 8`), falling back to
/// exact overlap doubling for short-period matches or tail bytes.
#[inline(always)]
fn copy_match_intra(out: &mut [u8], op: usize, offset: usize, len: usize) {
    let src = op - offset;
    if offset >= 16 {
        if len <= 16 && op + 16 <= out.len() {
            let chunk: [u8; 16] = out[src..src + 16]
                .try_into()
                .expect("16B intra headroom verified");
            out[op..op + 16].copy_from_slice(&chunk);
            return;
        }
        if len <= 48 && op + len.next_multiple_of(16) <= out.len() {
            let mut k = 0usize;
            while k < len {
                let chunk: [u8; 16] = out[src + k..src + k + 16]
                    .try_into()
                    .expect("16B intra loop headroom verified");
                out[op + k..op + k + 16].copy_from_slice(&chunk);
                k += 16;
            }
            return;
        }
    } else if offset >= 8 && len <= 8 && op + 8 <= out.len() {
        let chunk: [u8; 8] = out[src..src + 8]
            .try_into()
            .expect("8B intra headroom verified");
        out[op..op + 8].copy_from_slice(&chunk);
        return;
    }
    copy_overlap(out, op, src, len);
}

#[inline(always)]
fn read_ext_len_trusted(comp: &[u8], ip: &mut usize, mut len: usize) -> usize {
    loop {
        let b = comp[*ip];
        *ip += 1;
        len += usize::from(b);
        if b != 255 {
            return len;
        }
    }
}

/// Decode one validated `RowLz` row (`comp`) into `out` (whose length MUST equal the exact
/// decoded row residual length) using preset dictionary `dict`.
#[inline]
fn decode_row_lz(dict: &[u8], comp: &[u8], out: &mut [u8]) {
    let expected_len = out.len();
    decode_row_lz_inner(dict, comp, out, expected_len);
}

#[inline]
fn decode_row_lz_inner(dict: &[u8], comp: &[u8], out: &mut [u8], expected_len: usize) {
    let mut comp_byte_offset = 0usize;
    let mut out_byte_offset = 0usize;
    let comp_len_bytes = comp.len();
    let dict_len_bytes = dict.len();
    while comp_byte_offset < comp_len_bytes {
        let token = comp[comp_byte_offset];
        comp_byte_offset += 1;
        let mut lit_len = usize::from(token >> 4);
        if lit_len == 15 {
            lit_len = read_ext_len_trusted(comp, &mut comp_byte_offset, lit_len);
        }
        if lit_len > 0 {
            copy_wild_external(out, out_byte_offset, comp, comp_byte_offset, lit_len);
            comp_byte_offset += lit_len;
            out_byte_offset += lit_len;
        }
        if comp_byte_offset >= comp_len_bytes {
            break;
        }
        let offset = usize::from(u16::from_le_bytes([
            comp[comp_byte_offset],
            comp[comp_byte_offset + 1],
        ]));
        comp_byte_offset += 2;
        let mut match_len = LZ_MIN_MATCH + usize::from(token & 0x0F);
        if (token & 0x0F) == 15 {
            match_len = read_ext_len_trusted(comp, &mut comp_byte_offset, match_len);
        }
        if offset <= out_byte_offset {
            copy_match_intra(out, out_byte_offset, offset, match_len);
            out_byte_offset += match_len;
        } else {
            let dict_back = offset - out_byte_offset;
            let dict_start = dict_len_bytes - dict_back;
            if match_len <= dict_back {
                copy_wild_external(out, out_byte_offset, dict, dict_start, match_len);
                out_byte_offset += match_len;
            } else {
                out[out_byte_offset..out_byte_offset + dict_back]
                    .copy_from_slice(&dict[dict_start..dict_start + dict_back]);
                out_byte_offset += dict_back;
                let rem = match_len - dict_back;
                copy_overlap(out, out_byte_offset, 0, rem);
                out_byte_offset += rem;
            }
        }
    }
    // Debug-only on hot per-row decode path; wire validation already verified exact row length.
    debug_assert_eq!(
        out_byte_offset, expected_len,
        "validated RowLz row must fill target exactly"
    );
}

/// Decode only the first `target.len()` bytes of one validated `RowLz` row (stopping as soon as
/// `target` is full). Used for early-exit prefix predicates and `Delta16` backward-skip.
#[inline]
fn decode_row_lz_prefix(dict: &[u8], comp: &[u8], target: &mut [u8]) -> usize {
    if target.is_empty() || comp.is_empty() {
        return 0;
    }
    let want = target.len();
    let mut comp_byte_offset = 0usize;
    let mut out_byte_offset = 0usize;
    let comp_len_bytes = comp.len();
    let dict_len_bytes = dict.len();
    while comp_byte_offset < comp_len_bytes && out_byte_offset < want {
        let token = comp[comp_byte_offset];
        comp_byte_offset += 1;
        let mut lit_len = usize::from(token >> 4);
        if lit_len == 15 {
            lit_len = read_ext_len_trusted(comp, &mut comp_byte_offset, lit_len);
        }
        let take_lit = lit_len.min(want - out_byte_offset);
        if take_lit > 0 {
            target[out_byte_offset..out_byte_offset + take_lit]
                .copy_from_slice(&comp[comp_byte_offset..comp_byte_offset + take_lit]);
            out_byte_offset += take_lit;
        }
        comp_byte_offset += lit_len;
        if out_byte_offset >= want || comp_byte_offset >= comp_len_bytes {
            break;
        }
        let offset = usize::from(u16::from_le_bytes([
            comp[comp_byte_offset],
            comp[comp_byte_offset + 1],
        ]));
        comp_byte_offset += 2;
        let mut match_len = LZ_MIN_MATCH + usize::from(token & 0x0F);
        if (token & 0x0F) == 15 {
            match_len = read_ext_len_trusted(comp, &mut comp_byte_offset, match_len);
        }
        let take_match = match_len.min(want - out_byte_offset);
        if offset <= out_byte_offset {
            copy_overlap(
                target,
                out_byte_offset,
                out_byte_offset - offset,
                take_match,
            );
            out_byte_offset += take_match;
        } else {
            let dict_back = offset - out_byte_offset;
            let dict_start = dict_len_bytes - dict_back;
            let from_dict = take_match.min(dict_back);
            target[out_byte_offset..out_byte_offset + from_dict]
                .copy_from_slice(&dict[dict_start..dict_start + from_dict]);
            out_byte_offset += from_dict;
            let rem = take_match - from_dict;
            if rem > 0 {
                copy_overlap(target, out_byte_offset, 0, rem);
                out_byte_offset += rem;
            }
        }
    }
    out_byte_offset
}

/// Build an optional non-ASCII prefix-sum array over `dict` (`None` when `dict` is all ASCII or
/// `!check_ascii`), allowing `O(1)` exact ASCII validation of preset-dict back-references.
fn build_dict_non_ascii_prefix(dict: &[u8], check_ascii: bool) -> Option<Vec<u32>> {
    if !check_ascii || dict.is_ascii() {
        return None;
    }
    let mut pref = Vec::with_capacity(dict.len() + 1);
    let mut acc = 0u32;
    pref.push(0);
    for &b in dict {
        acc += u32::from(b > 0x7F);
        pref.push(acc);
    }
    Some(pref)
}

#[inline]
fn read_ext_len(
    comp: &[u8],
    ip: &mut usize,
    base: usize,
    max_total: usize,
) -> Result<usize, FrseError> {
    let mut total = base;
    loop {
        if *ip >= comp.len() {
            return Err(FrseError::CorruptBlock {
                detail: "truncated RowLz extended length",
            });
        }
        let b = comp[*ip];
        *ip += 1;
        total = total
            .checked_add(usize::from(b))
            .ok_or(FrseError::CorruptBlock {
                detail: "RowLz extended length overflow",
            })?;
        if total > max_total {
            return Err(FrseError::CorruptBlock {
                detail: "RowLz sequence length exceeds row residual length",
            });
        }
        if b != 255 {
            return Ok(total);
        }
    }
}

#[inline]
fn validate_match_step(
    token: u8,
    comp: &[u8],
    ip: &mut usize,
    (op, expected_out_len): (usize, usize),
    (dict_len, dict_non_ascii_prefix): (usize, Option<&[u32]>),
) -> Result<usize, FrseError> {
    if comp.len() - *ip < 2 {
        return Err(FrseError::CorruptBlock {
            detail: "truncated RowLz match offset",
        });
    }
    let offset = usize::from(u16::from_le_bytes([comp[*ip], comp[*ip + 1]]));
    *ip += 2;
    if offset == 0 || offset > op.saturating_add(dict_len) {
        return Err(FrseError::CorruptBlock {
            detail: "RowLz match offset out of window bounds",
        });
    }
    let m_code = usize::from(token & 0x0F);
    let match_len = if m_code == 15 {
        read_ext_len(comp, ip, LZ_MIN_MATCH + 15, expected_out_len - op)?
    } else {
        LZ_MIN_MATCH + m_code
    };
    if match_len > expected_out_len - op {
        return Err(FrseError::CorruptBlock {
            detail: "RowLz match length exceeds row residual length",
        });
    }
    if offset > op
        && let Some(pref) = dict_non_ascii_prefix
    {
        let dict_back = offset - op;
        let dict_start = dict_len - dict_back;
        let from_dict = match_len.min(dict_back);
        if pref[dict_start + from_dict] != pref[dict_start] {
            return Err(FrseError::CorruptBlock {
                detail: "all_ascii flag set with non-ASCII RowLz dictionary reference",
            });
        }
    }
    Ok(match_len)
}

/// Strict zero-allocation `O(comp.len())` validator for one `RowLz` row.
fn validate_row_lz(
    dict_len: usize,
    comp: &[u8],
    expected_out_len: usize,
    check_ascii: bool,
    dict_non_ascii_prefix: Option<&[u32]>,
) -> Result<(), FrseError> {
    if expected_out_len == 0 {
        if !comp.is_empty() {
            return Err(FrseError::CorruptBlock {
                detail: "non-empty RowLz payload for empty residual",
            });
        }
        return Ok(());
    }
    let mut ip = 0usize;
    let mut op = 0usize;
    let clen = comp.len();
    while ip < clen {
        let token = comp[ip];
        ip += 1;
        let lit_code = usize::from(token >> 4);
        let lit_len = if lit_code == 15 {
            read_ext_len(comp, &mut ip, 15, expected_out_len - op)?
        } else {
            lit_code
        };
        if lit_len > clen - ip || lit_len > expected_out_len - op {
            return Err(FrseError::CorruptBlock {
                detail: "RowLz literal run exceeds stream or row bounds",
            });
        }
        if check_ascii && !comp[ip..ip + lit_len].is_ascii() {
            return Err(FrseError::CorruptBlock {
                detail: "all_ascii flag set with non-ASCII RowLz literal",
            });
        }
        ip += lit_len;
        op += lit_len;
        if ip == clen {
            if (token & 0x0F) != 0 {
                return Err(FrseError::CorruptBlock {
                    detail: "non-zero match nibble on terminal RowLz literal sequence",
                });
            }
            if lit_len == 0 {
                return Err(FrseError::CorruptBlock {
                    detail: "empty terminal RowLz literal sequence",
                });
            }
            break;
        }
        op += validate_match_step(
            token,
            comp,
            &mut ip,
            (op, expected_out_len),
            (dict_len, dict_non_ascii_prefix),
        )?;
    }
    if op != expected_out_len {
        return Err(FrseError::CorruptBlock {
            detail: "RowLz decoded length does not match row residual length",
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::input::SliceRows;

    #[test]
    fn row_lz_roundtrip_preset_dict_rle_cross_boundary_and_prefix() {
        let rows_owned: Vec<Vec<u8>> = (0..64)
            .map(|i| {
                format!(
                    concat!(
                        "{{\"repository_id\":{i},\"url\":\"https://api.github.com/repos/org-{r}/proj/commits/abcdef123456\",",
                        "\"html_url\":\"https://api.github.com/repos/org-{r}/proj/commits/abcdef123456\",",
                        "\"pad\":\"{pad}\",\"author\":{{\"email\":\"dev@org-{r}.example.com\"}}}}"
                    ),
                    i = i,
                    r = i % 7,
                    pad = "A".repeat(32 + (i % 19)),
                )
                .into_bytes()
            })
            .collect();
        let refs: Vec<&[u8]> = rows_owned.iter().map(Vec::as_slice).collect();
        let src = SliceRows::new(&refs, None).expect("slice rows");
        let mut scratch = RowLzScratch::new();
        let prepared = scratch.prepare_dict(&src, 4096);
        let dict = prepared.dict().to_vec();
        assert!(
            !dict.is_empty(),
            "repeated JSON keys should produce a preset dict"
        );

        let mut enc = prepared.into_encoder();
        let mut comp = Vec::new();
        let mut out = Vec::new();
        let mut total_raw = 0usize;
        let mut total_comp = 0usize;
        for &row in &refs {
            comp.clear();
            enc.encode_row(row, &mut comp);
            total_raw += row.len();
            total_comp += comp.len();
            validate_row_lz(dict.len(), &comp, row.len(), true, None).expect("valid row_lz");
            out.resize(row.len(), 0xAA);
            decode_row_lz(&dict, &comp, &mut out);
            assert_eq!(out.as_slice(), row);

            // Check prefix decoding at several cutoffs including mid-match and mid-literal.
            for cut in [0, 1, 5, 17, 64, row.len() / 2, row.len()] {
                let mut pbuf = vec![0x55u8; cut];
                let n = decode_row_lz_prefix(&dict, &comp, &mut pbuf);
                assert_eq!(n, cut);
                assert_eq!(&pbuf, &row[..cut]);
            }
        }
        assert!(
            total_comp * 3 < total_raw,
            "expected >3x compression on repeated JSON rows, got {total_comp} / {total_raw}"
        );
    }

    #[test]
    fn row_lz_handles_giant_100kib_row_and_rejects_corrupt_streams() {
        let mut giant = Vec::with_capacity(100_000);
        for i in 0..2000 {
            giant.extend_from_slice(
                format!(
                    "\"key_{:02}\":\"https://cdn.example.org/assets/bundle.js\",",
                    i % 16
                )
                .as_bytes(),
            );
        }
        let dict = b"https://cdn.example.org/assets/bundle.js";
        let mut tables = RowLzTables::new();
        let mut enc = RowLzEncoder::with_tables(dict, &mut tables);
        let mut comp = Vec::new();
        enc.encode_row(&giant, &mut comp);
        validate_row_lz(dict.len(), &comp, giant.len(), true, None).expect("valid giant");
        let mut out = vec![0u8; giant.len()];
        decode_row_lz(dict, &comp, &mut out);
        assert_eq!(out, giant);

        // Reject offset = 0, out-of-window offset, non-zero terminal match nibble, non-ASCII dict ref.
        assert!(validate_row_lz(0, &[0x10, b'a', 0, 0], 5, true, None).is_err());
        assert!(validate_row_lz(0, &[0x10, b'a', 5, 0], 5, true, None).is_err());
        assert!(validate_row_lz(0, &[0x11, b'a'], 1, true, None).is_err());
        // Reject non-canonical trailing 0x00 token (empty terminal literal sequence).
        assert!(validate_row_lz(4, &[0x00, 4, 0], 4, true, None).is_ok());
        assert!(matches!(
            validate_row_lz(4, &[0x00, 4, 0, 0x00], 4, true, None),
            Err(FrseError::CorruptBlock {
                detail: "empty terminal RowLz literal sequence"
            })
        ));
        let non_ascii_dict = b"caf\xC3\xA9_prefix";
        let pref = build_dict_non_ascii_prefix(non_ascii_dict, true);
        // Copy 6 bytes from dict offset 11 (includes 0xC3 0xA9): must fail check_ascii = true.
        let bad_ascii_ref = [0x02u8, 11, 0]; // 0 lits, match_len = 6, offset = 11
        assert!(
            validate_row_lz(
                non_ascii_dict.len(),
                &bad_ascii_ref,
                6,
                true,
                pref.as_deref()
            )
            .is_err()
        );
        assert!(validate_row_lz(non_ascii_dict.len(), &bad_ascii_ref, 6, false, None).is_ok());
    }

    #[test]
    fn row_lz_scratch_reuse_across_full_empty_and_short_dicts_has_no_stale_refs() {
        let mut scratch = RowLzScratch::new();
        let page1_owned: Vec<Vec<u8>> = (0..32)
            .map(|i| {
                format!("{{\"shared_schema_key\":\"value_{i:04}_payload_repeat\"}}").into_bytes()
            })
            .collect();
        let page1_refs: Vec<&[u8]> = page1_owned.iter().map(Vec::as_slice).collect();
        let src1 = SliceRows::new(&page1_refs, None).expect("page1");
        let prepared = scratch.prepare_dict(&src1, 4096);
        let dict1 = prepared.dict().to_vec();
        assert!(!dict1.is_empty());
        let mut comp = Vec::new();
        {
            let mut enc = prepared.into_encoder();
            for &row in &page1_refs {
                comp.clear();
                enc.encode_row(row, &mut comp);
                validate_row_lz(dict1.len(), &comp, row.len(), true, None).expect("page1 valid");
            }
        }
        // Reuse the exact same scratch tables with a 3-byte dict (< LZ_MIN_MATCH) and empty dict
        // on rows containing the exact bytes from page1's dict: must emit zero stale dict refs.
        for short_dict in [&b""[..], &b"abc"[..]] {
            let mut enc = RowLzEncoder::with_tables(short_dict, &mut scratch.tables);
            for &row in &page1_refs {
                comp.clear();
                enc.encode_row(row, &mut comp);
                validate_row_lz(short_dict.len(), &comp, row.len(), true, None)
                    .expect("short-dict valid without stale dict_ht refs");
                let mut out = vec![0u8; row.len()];
                decode_row_lz(short_dict, &comp, &mut out);
                assert_eq!(out.as_slice(), row);
            }
        }
    }
}
