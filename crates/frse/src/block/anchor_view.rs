//! Zero-copy borrowed anchor table views ([`AnchorView`]) supporting four wire representations:
//!
//! - [`FlatAnchorView`] (`00`): `n_anchors: u32 LE`, `offsets: [u32 LE; n_anchors + 1]`,
//!   `bytes: [u8]`. `O(1)` open, `O(1)` `&'a [u8]` borrow, zero `+64B` padding.
//! - [`FrontCoded16AnchorView`] (`01`): 16-entry restart groups: `n_anchors: u32 LE`,
//!   `group_offsets: [u32 LE; n_groups + 1]`, `payload: [u8]`. Each group starts with an
//!   uncompressed leader (`len: uvarint`, `bytes: [u8; len]`), followed by up to 15 deltas
//!   (`shared_prefix: uvarint`, `suffix_len: uvarint`, `suffix: [u8; suffix_len]`).
//! - [`SymbolFlatAnchorView`] (`10`): `n_anchors: u32 LE`, `tok_counts_wire_len: u32 LE`,
//!   `IndexedPackedU32` token counts (`n_anchors` entries), `symbol_stream: [u8]`.
//! - [`FrontCodedSymbol16AnchorView`] (`11`): `n_anchors: u32 LE`,
//!   `total_materialized_bytes: u32 LE`, `quarter_fc_bytes: [u32 LE; 4]`,
//!   `group_token_offsets: [u32 LE; n_groups + 1]`, `symbol_stream: [u8]`, where each 16-entry
//!   group's `FrontCoded16` bytes are Symbol-encoded.

use std::cmp::Ordering;
use std::ops::Range;

use fearless_simd::{Level, Simd, dispatch, prelude::*, u8x16, u8x32};

use super::layout::AnchorEncoding;
use super::page::with_page_symbol_table;
use crate::codecs::symbol::{
    SymbolTable, SymbolWidth, symbol_early_exit_compare, symbol_early_exit_eq,
};
use crate::errors::FrseError;
use crate::util::indexed_packed::{IndexedPackedU32, write_indexed_packed_u32_lens};
use crate::util::narrow;
use crate::util::wire::{PACKED_GROUP_SIZE, WireReader, WireSink};

/// Restart group size for `FrontCoded16` and `FrontCodedSymbol16` anchor tables.
pub(crate) const FRONT_CODE_GROUP_SIZE: usize = 16;
const FRONT_CODE_GROUP_SHIFT: u32 = 4;
const FRONT_CODE_GROUP_MASK: u32 = 15;

// ================================================================================================
// Wire writers
// ================================================================================================

/// Write `anchors` in the zero-copy `Flat` `AnchorView` wire format into `out` (NO `+64B`
/// trailing padding).
///
/// # Panics
/// Panics if `anchors.len()` or total anchor bytes exceed `u32::MAX`.
#[cfg(test)]
pub(crate) fn write_flat_anchors(anchors: &[&[u8]], out: &mut Vec<u8>) {
    let count = u32::try_from(anchors.len()).expect("anchor count fits in u32");
    out.extend_from_slice(&count.to_le_bytes());
    let mut offset = 0u32;
    out.extend_from_slice(&offset.to_le_bytes());
    for &entry in anchors {
        let len = u32::try_from(entry.len()).expect("anchor entry length fits in u32");
        offset = offset
            .checked_add(len)
            .expect("total anchor bytes fit in u32");
        out.extend_from_slice(&offset.to_le_bytes());
    }
    for &entry in anchors {
        out.extend_from_slice(entry);
    }
}

/// Write an anchor table represented by monotonic `offsets` (`n + 1` entries, starting at `0`) and
/// `data` in the zero-copy `Flat` `AnchorView` wire format into `out`.
///
/// # Panics
/// Panics if `offsets` is empty, `offsets[0] != 0`, or `offsets.len() - 1 > u32::MAX`.
pub(crate) fn write_flat_anchors_from_offsets(offsets: &[u32], data: &[u8], out: &mut Vec<u8>) {
    assert!(
        !offsets.is_empty(),
        "offsets must contain at least offsets[0]"
    );
    assert_eq!(offsets[0], 0, "flat anchor offsets must start at 0");
    let count = u32::try_from(offsets.len() - 1).expect("anchor count fits in u32");
    let total_bytes = *offsets.last().expect("non-empty offsets") as usize;
    assert!(
        total_bytes <= data.len(),
        "anchor offsets must lie within data"
    );
    out.extend_from_slice(&count.to_le_bytes());
    for &off in offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    out.extend_from_slice(&data[..total_bytes]);
}

/// Build `FrontCoded16` per-group offsets (`n_groups + 1` entries) and concatenated group payload
/// bytes from monotonic `offsets` and `data`.
///
/// # Panics
/// Panics if `offsets` is empty, `offsets[0] != 0`, or total encoded bytes exceed `u32::MAX`.
pub(crate) fn build_front_coded16_groups(offsets: &[u32], data: &[u8]) -> (Vec<u32>, Vec<u8>) {
    assert!(
        !offsets.is_empty(),
        "offsets must contain at least offsets[0]"
    );
    assert_eq!(offsets[0], 0, "anchor offsets must start at 0");
    let n_anchors = offsets.len() - 1;
    let n_groups = n_anchors.div_ceil(FRONT_CODE_GROUP_SIZE);
    let mut group_offsets = Vec::with_capacity(n_groups + 1);
    let mut payload = Vec::with_capacity(data.len() / 2 + n_anchors * 2);
    group_offsets.push(0u32);
    for g in 0..n_groups {
        let start_id = g * FRONT_CODE_GROUP_SIZE;
        let end_id = (start_id + FRONT_CODE_GROUP_SIZE).min(n_anchors);
        let leader = &data[offsets[start_id] as usize..offsets[start_id + 1] as usize];
        payload.write_varint_u32(narrow(leader.len()));
        payload.extend_from_slice(leader);
        let mut prev = leader;
        for id in (start_id + 1)..end_id {
            let cur = &data[offsets[id] as usize..offsets[id + 1] as usize];
            let shared = common_prefix_len(prev, cur);
            let suffix = &cur[shared..];
            payload.write_varint_u32(narrow(shared));
            payload.write_varint_u32(narrow(suffix.len()));
            payload.extend_from_slice(suffix);
            prev = cur;
        }
        group_offsets.push(narrow(payload.len()));
    }
    (group_offsets, payload)
}

/// Write a `FrontCoded16` anchor section from pre-built `group_offsets` and `payload`.
pub(crate) fn write_front_coded16_from_groups(
    n_anchors: u32,
    group_offsets: &[u32],
    payload: &[u8],
    out: &mut Vec<u8>,
) {
    out.extend_from_slice(&n_anchors.to_le_bytes());
    for &off in group_offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    out.extend_from_slice(payload);
}

/// Write a `SymbolFlat` anchor section from per-anchor `token_offsets` (`n_anchors + 1` entries)
/// and packed `symbol_stream` bytes.
pub(crate) fn write_symbol_flat_anchors(
    token_offsets: &[u32],
    symbol_stream: &[u8],
    out: &mut Vec<u8>,
) {
    assert!(
        !token_offsets.is_empty(),
        "token_offsets must contain at least token_offsets[0]"
    );
    let n_anchors = u32::try_from(token_offsets.len() - 1).expect("anchor count fits in u32");
    let mut tok_wire = Vec::new();
    write_indexed_packed_u32_lens(token_offsets, &mut tok_wire);
    out.extend_from_slice(&n_anchors.to_le_bytes());
    out.extend_from_slice(&narrow::<u32, _>(tok_wire.len()).to_le_bytes());
    out.extend_from_slice(&tok_wire);
    out.extend_from_slice(symbol_stream);
}

/// Write a `FrontCodedSymbol16` anchor section from `n_anchors`, `total_materialized_bytes`,
/// `fc_group_offsets` (`n_groups + 1` uncompressed front-coded group byte offsets),
/// `group_token_offsets` (`n_groups + 1` entries), and packed `symbol_stream` bytes.
pub(crate) fn write_front_coded_symbol16_anchors(
    n_anchors: u32,
    total_materialized_bytes: u32,
    fc_group_offsets: &[u32],
    group_token_offsets: &[u32],
    symbol_stream: &[u8],
    out: &mut Vec<u8>,
) {
    let n_groups = (n_anchors as usize).div_ceil(FRONT_CODE_GROUP_SIZE);
    assert_eq!(
        fc_group_offsets.len(),
        n_groups + 1,
        "fc_group_offsets must have n_groups + 1 entries"
    );
    assert_eq!(
        group_token_offsets.len(),
        n_groups + 1,
        "group_token_offsets must have n_groups + 1 entries"
    );
    let quarter_fc_bytes = if n_groups >= 4 {
        let g1 = n_groups / 4;
        let g2 = n_groups / 2;
        let g3 = (n_groups * 3) / 4;
        [
            fc_group_offsets[g1],
            fc_group_offsets[g2] - fc_group_offsets[g1],
            fc_group_offsets[g3] - fc_group_offsets[g2],
            fc_group_offsets[n_groups] - fc_group_offsets[g3],
        ]
    } else {
        [fc_group_offsets[n_groups], 0, 0, 0]
    };

    out.extend_from_slice(&n_anchors.to_le_bytes());
    out.extend_from_slice(&total_materialized_bytes.to_le_bytes());
    for q in quarter_fc_bytes {
        out.extend_from_slice(&q.to_le_bytes());
    }
    for &off in group_token_offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    out.extend_from_slice(symbol_stream);
}

#[inline(always)]
fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

// ================================================================================================
// Unified AnchorView enum
// ================================================================================================

/// Zero-copy borrowed view over an `[3] ANCHOR_TABLE` section (`O(1)` open, `Copy`).
#[derive(Debug, Clone, Copy)]
pub(crate) enum AnchorView<'a> {
    Flat(FlatAnchorView<'a>),
    FrontCoded16(FrontCoded16AnchorView<'a>),
    SymbolFlat(SymbolFlatAnchorView<'a>),
    FrontCodedSymbol16(FrontCodedSymbol16AnchorView<'a>),
}

impl<'a> AnchorView<'a> {
    /// Open an anchor table section in strict `O(1)` time for trusted or CRC-verified buffers.
    pub(crate) fn open_trusted(
        encoding: AnchorEncoding,
        section: &'a [u8],
        symbol_table_wire: Option<&'a [u8]>,
    ) -> Result<Self, FrseError> {
        match encoding {
            AnchorEncoding::Flat => Ok(Self::Flat(FlatAnchorView::open_trusted(section)?)),
            AnchorEncoding::FrontCoded16 => Ok(Self::FrontCoded16(
                FrontCoded16AnchorView::open_trusted(section)?,
            )),
            AnchorEncoding::SymbolFlat => {
                let sym_wire = symbol_table_wire.ok_or(FrseError::CorruptBlock {
                    detail: "SymbolFlat anchor table missing symbol table section",
                })?;
                Ok(Self::SymbolFlat(SymbolFlatAnchorView::open_trusted(
                    section, sym_wire,
                )?))
            }
            AnchorEncoding::FrontCodedSymbol16 => {
                let sym_wire = symbol_table_wire.ok_or(FrseError::CorruptBlock {
                    detail: "FrontCodedSymbol16 anchor table missing symbol table section",
                })?;
                Ok(Self::FrontCodedSymbol16(
                    FrontCodedSymbol16AnchorView::open_trusted(section, sym_wire)?,
                ))
            }
        }
    }

    /// Validate an untrusted anchor table section with bounded `O(max_group_bytes)` scratch memory.
    ///
    /// Enforces all section bounds, canonical varints, `shared_prefix <= prev.len()`, token counts
    /// and stream lengths, strict ascending order when `require_sorted` is `true`, and ASCII-only
    /// decoded anchor bytes when `check_ascii` is `true`.
    pub(crate) fn validate(
        encoding: AnchorEncoding,
        section: &'a [u8],
        symbol_table: Option<(&'a [u8], &SymbolTable)>,
        require_sorted: bool,
        check_ascii: bool,
    ) -> Result<Self, FrseError> {
        match encoding {
            AnchorEncoding::Flat => Ok(Self::Flat(FlatAnchorView::validate(
                section,
                require_sorted,
                check_ascii,
            )?)),
            AnchorEncoding::FrontCoded16 => Ok(Self::FrontCoded16(
                FrontCoded16AnchorView::validate(section, require_sorted, check_ascii)?,
            )),
            AnchorEncoding::SymbolFlat => {
                let (sym_wire, sym_table) = symbol_table.ok_or(FrseError::CorruptBlock {
                    detail: "SymbolFlat anchor table missing symbol table section",
                })?;
                Ok(Self::SymbolFlat(SymbolFlatAnchorView::validate(
                    section,
                    sym_wire,
                    sym_table,
                    require_sorted,
                    check_ascii,
                )?))
            }
            AnchorEncoding::FrontCodedSymbol16 => {
                let (sym_wire, sym_table) = symbol_table.ok_or(FrseError::CorruptBlock {
                    detail: "FrontCodedSymbol16 anchor table missing symbol table section",
                })?;
                Ok(Self::FrontCodedSymbol16(
                    FrontCodedSymbol16AnchorView::validate(
                        section,
                        sym_wire,
                        sym_table,
                        require_sorted,
                        check_ascii,
                    )?,
                ))
            }
        }
    }

    /// Number of anchor entries in this table.
    #[inline(always)]
    #[must_use]
    pub const fn len(&self) -> u32 {
        match self {
            Self::Flat(v) => v.len(),
            Self::FrontCoded16(v) => v.len(),
            Self::SymbolFlat(v) => v.len(),
            Self::FrontCodedSymbol16(v) => v.len(),
        }
    }

    /// Returns `true` iff this anchor table has zero entries.
    #[inline(always)]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow the underlying [`FlatAnchorView`] if this table is uncompressed `Flat`.
    #[inline(always)]
    #[must_use]
    pub const fn as_flat(&self) -> Option<FlatAnchorView<'a>> {
        match *self {
            Self::Flat(v) => Some(v),
            _ => None,
        }
    }

    /// Decode anchor entry `id` (`id < self.len()`) into `buf` (clearing `buf` first).
    #[inline]
    pub fn entry_into(&self, id: u32, buf: &mut Vec<u8>) {
        match *self {
            Self::Flat(v) => {
                buf.clear();
                buf.extend_from_slice(v.entry(id));
            }
            Self::FrontCoded16(v) => v.entry_into(id, buf),
            Self::SymbolFlat(v) => v.entry_into(id, buf),
            Self::FrontCodedSymbol16(v) => v.entry_into(id, buf),
        }
    }

    /// Decode anchor entry `id` into `buf`, reusing an already-loaded `SymbolTable` when
    /// available (avoids re-entering `PAGE_SYMBOL_TABLE` TLS when decoding `Stride8Prefix` +
    /// `ResidualMode::Symbol`).
    #[inline]
    pub(crate) fn entry_into_with_table(&self, id: u32, table: &SymbolTable, buf: &mut Vec<u8>) {
        match *self {
            Self::Flat(v) => {
                buf.clear();
                buf.extend_from_slice(v.entry(id));
            }
            Self::FrontCoded16(v) => v.entry_into(id, buf),
            Self::SymbolFlat(v) => v.entry_into_with_table(id, table, buf),
            Self::FrontCodedSymbol16(v) => v.entry_into_with_table(id, table, buf),
        }
    }

    /// Decode anchor entry `id` into a newly allocated `Vec<u8>`.
    #[inline]
    #[must_use]
    pub fn entry_to_vec(&self, id: u32) -> Vec<u8> {
        let mut out = Vec::new();
        self.entry_into(id, &mut out);
        out
    }

    /// Exact decoded byte length of anchor entry `id` (`id < self.len()`).
    #[inline]
    #[must_use]
    pub fn entry_len(&self, id: u32) -> u32 {
        match *self {
            Self::Flat(v) => v.entry_len(id),
            Self::FrontCoded16(v) => v.entry_len(id),
            Self::SymbolFlat(v) => v.entry_len(id),
            Self::FrontCodedSymbol16(v) => v.entry_len(id),
        }
    }

    /// Exact equality check `entry(id) == needle` without materializing when possible.
    #[inline]
    #[must_use]
    pub fn entry_eq(&self, id: u32, needle: &[u8]) -> bool {
        match *self {
            Self::Flat(v) => v.entry(id) == needle,
            Self::SymbolFlat(v) => v.entry_eq(id, needle),
            Self::FrontCoded16(v) => {
                let mut scratch = Vec::new();
                v.entry_into(id, &mut scratch);
                scratch.as_slice() == needle
            }
            Self::FrontCodedSymbol16(v) => {
                let mut scratch = Vec::new();
                v.entry_into(id, &mut scratch);
                scratch.as_slice() == needle
            }
        }
    }

    /// Binary search a strictly sorted anchor table for `needle`.
    ///
    /// Returns `Ok(id)` if found, or `Err(insert_pos)` where `needle` would be inserted.
    #[inline]
    pub fn binary_search(&self, needle: &[u8]) -> Result<u32, u32> {
        match *self {
            Self::Flat(v) => v.binary_search(needle),
            Self::FrontCoded16(v) => v.binary_search(needle),
            Self::SymbolFlat(v) => v.binary_search(needle),
            Self::FrontCodedSymbol16(v) => v.binary_search(needle),
        }
    }

    /// Return the index of the first anchor for which `pred` returns `false` (assuming `pred` is
    /// partitioned: `true` for a prefix, `false` for the suffix).
    #[inline]
    pub fn partition_point(&self, pred: impl FnMut(&[u8]) -> bool) -> u32 {
        match *self {
            Self::Flat(v) => v.partition_point(pred),
            Self::FrontCoded16(v) => v.partition_point(pred),
            Self::SymbolFlat(v) => v.partition_point(pred),
            Self::FrontCodedSymbol16(v) => v.partition_point(pred),
        }
    }

    /// Visit every `(id, entry)` in ascending ID order.
    #[inline]
    pub fn for_each_entry(&self, visit: impl FnMut(u32, &[u8])) {
        match *self {
            Self::Flat(v) => v.for_each_entry(visit),
            Self::FrontCoded16(v) => v.for_each_entry(visit),
            Self::SymbolFlat(v) => v.for_each_entry(visit),
            Self::FrontCodedSymbol16(v) => v.for_each_entry(visit),
        }
    }

    /// Materialize all entries in ascending order into `data` and `offsets` (`len() + 1` cumulative
    /// `u32` byte offsets starting at `0`), clearing both buffers first.
    pub fn materialize_all(&self, data: &mut Vec<u8>, offsets: &mut Vec<u32>) {
        data.clear();
        offsets.clear();
        let count = self.len() as usize;
        offsets.reserve(count + 1);
        offsets.push(0);
        match *self {
            Self::Flat(v) => {
                data.extend_from_slice(v.bytes());
                for i in 1..=v.len() {
                    offsets.push(v.offset(i));
                }
            }
            Self::FrontCoded16(v) => v.materialize_all_into(data, offsets),
            Self::SymbolFlat(v) => v.materialize_all_into(data, offsets),
            Self::FrontCodedSymbol16(v) => v.materialize_all_into(data, offsets),
        }
    }

    /// Materialize the byte length of every anchor entry into `lens` (clearing `lens` first).
    pub fn materialize_lens(&self, lens: &mut Vec<u32>) {
        lens.clear();
        lens.reserve(self.len() as usize);
        match *self {
            Self::Flat(v) => {
                let mut prev = v.offset(0);
                for i in 1..=v.len() {
                    let next = v.offset(i);
                    lens.push(next - prev);
                    prev = next;
                }
            }
            Self::FrontCoded16(v) => v.materialize_lens(lens),
            Self::SymbolFlat(v) => v.materialize_lens(lens),
            Self::FrontCodedSymbol16(v) => v.materialize_lens(lens),
        }
    }

    /// Returns the borrowed `[1] SYMBOL_TABLE` wire section if this anchor view uses symbol coding.
    #[inline(always)]
    pub const fn symbol_table_wire(&self) -> Option<&'a [u8]> {
        match *self {
            Self::Flat(_) | Self::FrontCoded16(_) => None,
            Self::SymbolFlat(v) => Some(v.symbol_table_wire),
            Self::FrontCodedSymbol16(v) => Some(v.symbol_table_wire),
        }
    }

    /// Restart group size (`16` for `FrontCoded16` / `FrontCodedSymbol16`, `1` for `Flat` /
    /// `SymbolFlat`).
    #[inline(always)]
    #[must_use]
    pub const fn group_size(&self) -> u32 {
        #[allow(
            clippy::cast_possible_truncation,
            reason = "FRONT_CODE_GROUP_SIZE is 16, which always fits in u32"
        )]
        const FC_GROUP_SIZE_U32: u32 = FRONT_CODE_GROUP_SIZE as u32;
        match *self {
            Self::Flat(_) | Self::SymbolFlat(_) => 1,
            Self::FrontCoded16(_) | Self::FrontCodedSymbol16(_) => FC_GROUP_SIZE_U32,
        }
    }

    /// Number of restart groups in this anchor table.
    #[inline(always)]
    #[must_use]
    pub const fn group_count(&self) -> u32 {
        match *self {
            Self::Flat(v) => v.len(),
            Self::SymbolFlat(v) => v.len(),
            Self::FrontCoded16(v) => v.n_groups,
            Self::FrontCodedSymbol16(v) => v.n_groups,
        }
    }

    /// Decode a single restart group `group_index` into `data` and `offsets` (clearing both first).
    pub fn decode_group(
        &self,
        group_index: u32,
        data: &mut Vec<u8>,
        offsets: &mut Vec<u32>,
    ) -> Result<(), FrseError> {
        if group_index >= self.group_count() {
            return Err(FrseError::id_out_of_bounds(group_index));
        }
        data.clear();
        offsets.clear();
        offsets.push(0);
        match *self {
            Self::Flat(v) => {
                data.extend_from_slice(v.entry(group_index));
                offsets.push(narrow(data.len()));
            }
            Self::SymbolFlat(v) => {
                v.entry_into(group_index, data);
                offsets.push(narrow(data.len()));
            }
            Self::FrontCoded16(v) => {
                let group_len = v.group_len(group_index);
                offsets.reserve(group_len);
                let _ =
                    fc_group_materialize_into(v.group_slice(group_index), group_len, data, offsets);
            }
            Self::FrontCodedSymbol16(v) => {
                let group_len = v.group_len(group_index);
                offsets.reserve(group_len);
                with_page_symbol_table(v.symbol_table_wire, |table| {
                    let mut group_buf = Vec::new();
                    v.decode_group_into(table, group_index, &mut group_buf);
                    let _ = fc_group_materialize_into(&group_buf, group_len, data, offsets);
                });
            }
        }
        Ok(())
    }
}

// ================================================================================================
// Variant 0 (00): FlatAnchorView
// ================================================================================================

/// Zero-copy borrowed view over a `Flat` anchor table section (`O(1)` open, `Copy`, zero heap
/// allocations, zero `+64B` trailing padding).
#[derive(Debug, Clone, Copy)]
pub(crate) struct FlatAnchorView<'a> {
    count: u32,
    offsets_raw: &'a [u8],
    bytes: &'a [u8],
    bytes_offset_in_section: usize,
}

impl<'a> FlatAnchorView<'a> {
    /// Open a `Flat` anchor table section in strict `O(1)` time, checking only the header and
    /// offset-table bounds (for trusted or CRC-verified wire buffers).
    pub(crate) fn open_trusted(section: &'a [u8]) -> Result<Self, FrseError> {
        if section.len() < size_of::<u32>() {
            return Err(FrseError::Truncated {
                expected: size_of::<u32>() as u64,
                actual: section.len() as u64,
            });
        }
        let count = u32::from_le_bytes([section[0], section[1], section[2], section[3]]);
        let offsets_count = (count as usize)
            .checked_add(1)
            .ok_or(FrseError::CorruptBlock {
                detail: "anchor offset count overflow",
            })?;
        let offsets_bytes =
            offsets_count
                .checked_mul(size_of::<u32>())
                .ok_or(FrseError::CorruptBlock {
                    detail: "anchor offset table byte length overflow",
                })?;
        let bytes_start =
            size_of::<u32>()
                .checked_add(offsets_bytes)
                .ok_or(FrseError::CorruptBlock {
                    detail: "anchor section offset overflow",
                })?;
        if section.len() < bytes_start {
            return Err(FrseError::Truncated {
                expected: bytes_start as u64,
                actual: section.len() as u64,
            });
        }
        Ok(Self {
            count,
            offsets_raw: &section[size_of::<u32>()..bytes_start],
            bytes: &section[bytes_start..],
            bytes_offset_in_section: bytes_start,
        })
    }

    /// Validate an untrusted `Flat` anchor table section with zero heap allocations.
    pub(crate) fn validate(
        section: &'a [u8],
        require_sorted: bool,
        check_ascii: bool,
    ) -> Result<Self, FrseError> {
        let view = Self::open_trusted(section)?;
        let first_offset = view.offset(0);
        if first_offset != 0 {
            return Err(FrseError::CorruptBlock {
                detail: "flat anchor table first offset must be 0",
            });
        }
        let mut prev_end = 0u32;
        let mut prev_slice: Option<&'a [u8]> = None;
        for id in 0..view.count {
            let start = prev_end;
            let end = view.offset(id + 1);
            if end < start {
                return Err(FrseError::CorruptBlock {
                    detail: "flat anchor table offsets are not monotonic",
                });
            }
            if (end as usize) > view.bytes.len() {
                return Err(FrseError::Truncated {
                    expected: (view.bytes_offset_in_section + end as usize) as u64,
                    actual: section.len() as u64,
                });
            }
            if require_sorted {
                let current = &view.bytes[start as usize..end as usize];
                if let Some(prev) = prev_slice
                    && prev >= current
                {
                    return Err(FrseError::CorruptBlock {
                        detail: "sorted flat anchor table entries are not strictly ascending",
                    });
                }
                prev_slice = Some(current);
            }
            prev_end = end;
        }
        if (prev_end as usize) != view.bytes.len() {
            return Err(FrseError::TrailingBytes {
                remaining: (view.bytes.len() - prev_end as usize) as u64,
            });
        }
        if check_ascii && !view.bytes.is_ascii() {
            return Err(FrseError::CorruptBlock {
                detail: "all_ascii flag set with non-ASCII flat anchor bytes",
            });
        }
        Ok(view)
    }

    #[inline(always)]
    #[must_use]
    pub const fn len(&self) -> u32 {
        self.count
    }

    #[inline(always)]
    #[must_use]
    pub const fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    #[inline(always)]
    pub(crate) fn offset(&self, index: u32) -> u32 {
        assert!(index <= self.count, "anchor offset index out of bounds");
        let off = (index as usize) * size_of::<u32>();
        u32::from_le_bytes([
            self.offsets_raw[off],
            self.offsets_raw[off + 1],
            self.offsets_raw[off + 2],
            self.offsets_raw[off + 3],
        ])
    }

    #[inline(always)]
    #[must_use]
    pub fn entry(&self, id: u32) -> &'a [u8] {
        assert!(id < self.count, "anchor id out of bounds");
        let start = self.offset(id) as usize;
        let end = self.offset(id + 1) as usize;
        &self.bytes[start..end]
    }

    #[inline(always)]
    #[must_use]
    pub fn entry_len(&self, id: u32) -> u32 {
        assert!(id < self.count, "anchor id out of bounds");
        self.offset(id + 1) - self.offset(id)
    }

    #[inline]
    pub fn binary_search(&self, needle: &[u8]) -> Result<u32, u32> {
        let mut lo = 0u32;
        let mut hi = self.count;
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            match self.entry(mid).cmp(needle) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => return Ok(mid),
            }
        }
        Err(lo)
    }

    #[inline]
    pub fn partition_point(&self, mut pred: impl FnMut(&[u8]) -> bool) -> u32 {
        let mut lo = 0u32;
        let mut hi = self.count;
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            if pred(self.entry(mid)) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    #[inline]
    pub fn for_each_entry(&self, mut visit: impl FnMut(u32, &'a [u8])) {
        let mut start = self.offset(0) as usize;
        for id in 0..self.count {
            let end = self.offset(id + 1) as usize;
            visit(id, &self.bytes[start..end]);
            start = end;
        }
    }

    /// Byte range of the contiguous flat `bytes` payload relative to the start of the anchor
    /// section (for zero-copy host slicing, e.g. Vortex `ByteBuffer::slice`).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn flat_bytes_offset_in_section(&self) -> Range<usize> {
        self.bytes_offset_in_section..self.bytes_offset_in_section + self.bytes.len()
    }

    /// Copy anchor `id` to `target[write_offset..]` using a `WIDTH`-byte SIMD copy (`16`, `32`, or
    /// `64`) with an explicit tail guard that falls back to an exact copy whenever
    /// `start + WIDTH > self.bytes.len()` (or `write_offset + WIDTH > target.len()`), eliminating
    /// any need for `+64B` trailing padding on the wire.
    ///
    /// Returns `write_offset + entry_len(id)`.
    #[inline(always)]
    pub(crate) fn copy_entry_simd<S: Simd, const WIDTH: usize>(
        &self,
        simd: S,
        id: u32,
        target: &mut [u8],
        write_offset: u32,
    ) -> u32 {
        let start = self.offset(id) as usize;
        let len = self.offset(id + 1) - self.offset(id);
        let len_usize = len as usize;
        let pos = write_offset as usize;
        match WIDTH {
            16 if len_usize <= 16 && start + 16 <= self.bytes.len() && pos + 16 <= target.len() => {
                u8x16::from_slice(simd, &self.bytes[start..start + 16])
                    .store_slice(&mut target[pos..pos + 16]);
            }
            32 if len_usize <= 32 && start + 32 <= self.bytes.len() && pos + 32 <= target.len() => {
                u8x32::from_slice(simd, &self.bytes[start..start + 32])
                    .store_slice(&mut target[pos..pos + 32]);
            }
            64 if len_usize <= 64 && start + 64 <= self.bytes.len() && pos + 64 <= target.len() => {
                u8x32::from_slice(simd, &self.bytes[start..start + 32])
                    .store_slice(&mut target[pos..pos + 32]);
                if len_usize > 32 {
                    u8x32::from_slice(simd, &self.bytes[start + 32..start + 64])
                        .store_slice(&mut target[pos + 32..pos + 64]);
                }
            }
            _ => {
                target[pos..pos + len_usize].copy_from_slice(&self.bytes[start..start + len_usize]);
            }
        }
        write_offset + narrow::<u32, _>(len_usize)
    }

    /// Select the smallest SIMD copy width (`16`, `32`, or `64`) that covers all entries in this
    /// table, stopping early as soon as any entry exceeds 32 bytes.
    #[inline]
    #[must_use]
    pub(crate) fn fast_copy_width(&self) -> usize {
        let mut max_len = 0u32;
        for id in 0..self.count {
            let len = self.entry_len(id);
            if len > 32 {
                return 64;
            }
            if len > max_len {
                max_len = len;
            }
        }
        if max_len <= 16 { 16 } else { 32 }
    }
}

// ================================================================================================
// Shared FrontCoded16 group helpers
// ================================================================================================

#[inline(always)]
fn read_varint_trusted(buf: &[u8], pos: &mut usize) -> usize {
    let first = buf[*pos];
    *pos += 1;
    if first < 0x80 {
        return usize::from(first);
    }
    let mut value = u32::from(first & 0x7F);
    let mut shift = 7u32;
    loop {
        let byte = buf[*pos];
        *pos += 1;
        value |= u32::from(byte & 0x7F) << shift;
        if byte < 0x80 {
            return value as usize;
        }
        shift += 7;
    }
}

/// Reconstruct entry `lane` (`0..group_len`) from a trusted `FrontCoded16` group slice into `buf`.
fn decode_fc_group_entry_into(group: &[u8], lane: usize, buf: &mut Vec<u8>) {
    let mut pos = 0usize;
    let leader_len = read_varint_trusted(group, &mut pos);
    buf.clear();
    buf.extend_from_slice(&group[pos..pos + leader_len]);
    pos += leader_len;
    for _ in 1..=lane {
        let shared = read_varint_trusted(group, &mut pos);
        let suffix_len = read_varint_trusted(group, &mut pos);
        buf.truncate(shared);
        buf.extend_from_slice(&group[pos..pos + suffix_len]);
        pos += suffix_len;
    }
}

/// Compute the byte length of entry `lane` in a trusted `FrontCoded16` group without copying bytes.
fn fc_group_entry_len(group: &[u8], lane: usize) -> u32 {
    let mut pos = 0usize;
    let mut cur_len = read_varint_trusted(group, &mut pos);
    pos += cur_len;
    for _ in 1..=lane {
        let shared = read_varint_trusted(group, &mut pos);
        let suffix_len = read_varint_trusted(group, &mut pos);
        pos += suffix_len;
        cur_len = shared + suffix_len;
    }
    narrow(cur_len)
}

/// Binary-search fallback within a single `FrontCoded16` group whose leader is known to be `< needle`.
fn fc_group_search_after_leader(
    group: &[u8],
    base_id: u32,
    group_len: usize,
    needle: &[u8],
    scratch: &mut Vec<u8>,
) -> Result<u32, u32> {
    let mut pos = 0usize;
    let leader_len = read_varint_trusted(group, &mut pos);
    scratch.clear();
    scratch.extend_from_slice(&group[pos..pos + leader_len]);
    pos += leader_len;
    for lane in 1..group_len {
        let shared = read_varint_trusted(group, &mut pos);
        let suffix_len = read_varint_trusted(group, &mut pos);
        scratch.truncate(shared);
        scratch.extend_from_slice(&group[pos..pos + suffix_len]);
        pos += suffix_len;
        match scratch.as_slice().cmp(needle) {
            Ordering::Less => {}
            Ordering::Equal => return Ok(base_id + narrow::<u32, _>(lane)),
            Ordering::Greater => return Err(base_id + narrow::<u32, _>(lane)),
        }
    }
    Err(base_id + narrow::<u32, _>(group_len))
}

/// Partition-point scan within a single `FrontCoded16` group whose leader satisfies `pred(leader) == true`.
fn fc_group_partition_after_leader(
    group: &[u8],
    base_id: u32,
    group_len: usize,
    scratch: &mut Vec<u8>,
    mut pred: impl FnMut(&[u8]) -> bool,
) -> u32 {
    let mut pos = 0usize;
    let leader_len = read_varint_trusted(group, &mut pos);
    scratch.clear();
    scratch.extend_from_slice(&group[pos..pos + leader_len]);
    pos += leader_len;
    for lane in 1..group_len {
        let shared = read_varint_trusted(group, &mut pos);
        let suffix_len = read_varint_trusted(group, &mut pos);
        scratch.truncate(shared);
        scratch.extend_from_slice(&group[pos..pos + suffix_len]);
        pos += suffix_len;
        if !pred(scratch.as_slice()) {
            return base_id + narrow::<u32, _>(lane);
        }
    }
    base_id + narrow::<u32, _>(group_len)
}

/// Visit every entry in a trusted `FrontCoded16` group.
fn fc_group_for_each(
    group: &[u8],
    base_id: u32,
    group_len: usize,
    scratch: &mut Vec<u8>,
    mut visit: impl FnMut(u32, &[u8]),
) {
    let mut pos = 0usize;
    let leader_len = read_varint_trusted(group, &mut pos);
    scratch.clear();
    scratch.extend_from_slice(&group[pos..pos + leader_len]);
    pos += leader_len;
    visit(base_id, scratch.as_slice());
    for lane in 1..group_len {
        let shared = read_varint_trusted(group, &mut pos);
        let suffix_len = read_varint_trusted(group, &mut pos);
        scratch.truncate(shared);
        scratch.extend_from_slice(&group[pos..pos + suffix_len]);
        pos += suffix_len;
        visit(base_id + narrow::<u32, _>(lane), scratch.as_slice());
    }
}

/// Reconstruct every entry in a trusted `FrontCoded16` group directly into `data` and `offsets`
/// without an intermediate per-entry scratch copy, returning the number of group bytes consumed.
fn fc_group_materialize_into(
    group: &[u8],
    group_len: usize,
    data: &mut Vec<u8>,
    offsets: &mut Vec<u32>,
) -> usize {
    let mut pos = 0usize;
    let leader_len = read_varint_trusted(group, &mut pos);
    let mut prev_start = data.len();
    data.extend_from_slice(&group[pos..pos + leader_len]);
    pos += leader_len;
    offsets.push(narrow(data.len()));
    for _ in 1..group_len {
        let shared = read_varint_trusted(group, &mut pos);
        let suffix_len = read_varint_trusted(group, &mut pos);
        let cur_start = data.len();
        if shared > 0 {
            data.extend_from_within(prev_start..prev_start + shared);
        }
        data.extend_from_slice(&group[pos..pos + suffix_len]);
        pos += suffix_len;
        offsets.push(narrow(data.len()));
        prev_start = cur_start;
    }
    pos
}

/// Push lengths of every entry in a trusted `FrontCoded16` group into `lens`, returning the number
/// of group bytes consumed.
fn fc_group_push_lens(group: &[u8], group_len: usize, lens: &mut Vec<u32>) -> usize {
    let mut pos = 0usize;
    let mut cur_len = read_varint_trusted(group, &mut pos);
    pos += cur_len;
    lens.push(narrow(cur_len));
    for _ in 1..group_len {
        let shared = read_varint_trusted(group, &mut pos);
        let suffix_len = read_varint_trusted(group, &mut pos);
        pos += suffix_len;
        cur_len = shared + suffix_len;
        lens.push(narrow(cur_len));
    }
    pos
}

/// Validate one untrusted `FrontCoded16` group, updating `prev_entry` for cross-group sorted checks
/// and returning the total materialized byte length of all entries in this group.
#[expect(
    clippy::too_many_arguments,
    reason = "internal front-coded group validator reusing caller scratch buffers"
)]
fn validate_fc_group(
    group: &[u8],
    group_len: usize,
    require_sorted: bool,
    check_ascii: bool,
    has_prev: &mut bool,
    prev_entry: &mut Vec<u8>,
    cur_entry: &mut Vec<u8>,
) -> Result<u64, FrseError> {
    let mut reader = WireReader::new(group);
    let leader_len = reader.read_varint_u32()? as usize;
    let leader = reader.read_bytes(leader_len)?;
    if check_ascii && !leader.is_ascii() {
        return Err(FrseError::CorruptBlock {
            detail: "all_ascii flag set with non-ASCII FrontCoded16 leader",
        });
    }
    if require_sorted && *has_prev && prev_entry.as_slice() >= leader {
        return Err(FrseError::CorruptBlock {
            detail: "sorted FrontCoded16 anchor table entries are not strictly ascending",
        });
    }
    prev_entry.clear();
    prev_entry.extend_from_slice(leader);
    *has_prev = true;
    let mut materialized_bytes = leader_len as u64;

    for _ in 1..group_len {
        let shared = reader.read_varint_u32()? as usize;
        if shared > prev_entry.len() {
            return Err(FrseError::CorruptBlock {
                detail: "FrontCoded16 shared_prefix exceeds previous entry length",
            });
        }
        let suffix_len = reader.read_varint_u32()? as usize;
        let suffix = reader.read_bytes(suffix_len)?;
        if check_ascii && !suffix.is_ascii() {
            return Err(FrseError::CorruptBlock {
                detail: "all_ascii flag set with non-ASCII FrontCoded16 suffix",
            });
        }
        materialized_bytes += (shared + suffix_len) as u64;
        if require_sorted {
            cur_entry.clear();
            cur_entry.extend_from_slice(&prev_entry[..shared]);
            cur_entry.extend_from_slice(suffix);
            if prev_entry.as_slice() >= cur_entry.as_slice() {
                return Err(FrseError::CorruptBlock {
                    detail: "sorted FrontCoded16 anchor table entries are not strictly ascending",
                });
            }
            std::mem::swap(prev_entry, cur_entry);
        } else {
            prev_entry.truncate(shared);
            prev_entry.extend_from_slice(suffix);
        }
    }
    reader.finish()?;
    Ok(materialized_bytes)
}

// ================================================================================================
// Variant 1 (01): FrontCoded16AnchorView
// ================================================================================================

/// Zero-copy borrowed view over a `FrontCoded16` anchor table section (`O(1)` open, `Copy`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct FrontCoded16AnchorView<'a> {
    count: u32,
    n_groups: u32,
    group_offsets_raw: &'a [u8],
    payload: &'a [u8],
    payload_offset_in_section: usize,
}

impl<'a> FrontCoded16AnchorView<'a> {
    pub(crate) fn open_trusted(section: &'a [u8]) -> Result<Self, FrseError> {
        if section.len() < size_of::<u32>() {
            return Err(FrseError::Truncated {
                expected: size_of::<u32>() as u64,
                actual: section.len() as u64,
            });
        }
        let count = u32::from_le_bytes([section[0], section[1], section[2], section[3]]);
        let n_groups_usize = (count as usize).div_ceil(FRONT_CODE_GROUP_SIZE);
        let n_groups = narrow::<u32, _>(n_groups_usize);
        let offsets_count = n_groups_usize + 1;
        let offsets_bytes =
            offsets_count
                .checked_mul(size_of::<u32>())
                .ok_or(FrseError::CorruptBlock {
                    detail: "FrontCoded16 group offset table overflow",
                })?;
        let payload_start =
            size_of::<u32>()
                .checked_add(offsets_bytes)
                .ok_or(FrseError::CorruptBlock {
                    detail: "FrontCoded16 payload offset overflow",
                })?;
        if section.len() < payload_start {
            return Err(FrseError::Truncated {
                expected: payload_start as u64,
                actual: section.len() as u64,
            });
        }
        Ok(Self {
            count,
            n_groups,
            group_offsets_raw: &section[size_of::<u32>()..payload_start],
            payload: &section[payload_start..],
            payload_offset_in_section: payload_start,
        })
    }

    pub(crate) fn validate(
        section: &'a [u8],
        require_sorted: bool,
        check_ascii: bool,
    ) -> Result<Self, FrseError> {
        let view = Self::open_trusted(section)?;
        if view.group_offset(0) != 0 {
            return Err(FrseError::CorruptBlock {
                detail: "FrontCoded16 first group offset must be 0",
            });
        }
        let mut prev_end = 0u32;
        let mut has_prev = false;
        let mut prev_entry = Vec::new();
        let mut cur_entry = Vec::new();
        for g in 0..view.n_groups {
            let start = prev_end;
            let end = view.group_offset(g + 1);
            if end < start {
                return Err(FrseError::CorruptBlock {
                    detail: "FrontCoded16 group offsets are not monotonic",
                });
            }
            if (end as usize) > view.payload.len() {
                return Err(FrseError::Truncated {
                    expected: (view.payload_offset_in_section + end as usize) as u64,
                    actual: section.len() as u64,
                });
            }
            let group_len = view.group_len(g);
            let _ = validate_fc_group(
                &view.payload[start as usize..end as usize],
                group_len,
                require_sorted,
                check_ascii,
                &mut has_prev,
                &mut prev_entry,
                &mut cur_entry,
            )?;
            prev_end = end;
        }
        if (prev_end as usize) != view.payload.len() {
            return Err(FrseError::TrailingBytes {
                remaining: (view.payload.len() - prev_end as usize) as u64,
            });
        }
        Ok(view)
    }

    #[inline(always)]
    #[must_use]
    pub const fn len(&self) -> u32 {
        self.count
    }

    #[inline(always)]
    fn group_offset(&self, group_index: u32) -> u32 {
        let off = (group_index as usize) * size_of::<u32>();
        u32::from_le_bytes([
            self.group_offsets_raw[off],
            self.group_offsets_raw[off + 1],
            self.group_offsets_raw[off + 2],
            self.group_offsets_raw[off + 3],
        ])
    }

    #[inline(always)]
    fn group_slice(&self, group_index: u32) -> &'a [u8] {
        let start = self.group_offset(group_index) as usize;
        let end = self.group_offset(group_index + 1) as usize;
        &self.payload[start..end]
    }

    #[inline(always)]
    fn group_len(&self, group_index: u32) -> usize {
        let start_id = (group_index as usize) * FRONT_CODE_GROUP_SIZE;
        (self.count as usize - start_id).min(FRONT_CODE_GROUP_SIZE)
    }

    #[inline(always)]
    fn group_leader(&self, group_index: u32) -> &'a [u8] {
        let group = self.group_slice(group_index);
        let mut pos = 0usize;
        let len = read_varint_trusted(group, &mut pos);
        &group[pos..pos + len]
    }

    #[inline]
    pub fn entry_into(&self, id: u32, buf: &mut Vec<u8>) {
        assert!(id < self.count, "anchor id out of bounds");
        let g = id >> FRONT_CODE_GROUP_SHIFT;
        let lane = (id & FRONT_CODE_GROUP_MASK) as usize;
        decode_fc_group_entry_into(self.group_slice(g), lane, buf);
    }

    #[inline]
    #[must_use]
    pub fn entry_len(&self, id: u32) -> u32 {
        assert!(id < self.count, "anchor id out of bounds");
        let g = id >> FRONT_CODE_GROUP_SHIFT;
        let lane = (id & FRONT_CODE_GROUP_MASK) as usize;
        fc_group_entry_len(self.group_slice(g), lane)
    }

    pub fn binary_search(&self, needle: &[u8]) -> Result<u32, u32> {
        if self.n_groups == 0 {
            return Err(0);
        }
        // Binary search uncompressed leaders to find first group with leader >= needle.
        let mut lo = 0u32;
        let mut hi = self.n_groups;
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            match self.group_leader(mid).cmp(needle) {
                Ordering::Less => lo = mid + 1,
                Ordering::Equal => return Ok(mid << FRONT_CODE_GROUP_SHIFT),
                Ordering::Greater => hi = mid,
            }
        }
        if lo == 0 {
            return Err(0);
        }
        let g = lo - 1;
        let mut scratch = Vec::new();
        fc_group_search_after_leader(
            self.group_slice(g),
            g << FRONT_CODE_GROUP_SHIFT,
            self.group_len(g),
            needle,
            &mut scratch,
        )
    }

    pub fn partition_point(&self, mut pred: impl FnMut(&[u8]) -> bool) -> u32 {
        if self.n_groups == 0 {
            return 0;
        }
        // Find first group where pred(leader) is false.
        let mut lo = 0u32;
        let mut hi = self.n_groups;
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            if pred(self.group_leader(mid)) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == 0 {
            return 0;
        }
        let g = lo - 1;
        let mut scratch = Vec::new();
        fc_group_partition_after_leader(
            self.group_slice(g),
            g << FRONT_CODE_GROUP_SHIFT,
            self.group_len(g),
            &mut scratch,
            pred,
        )
    }

    pub fn for_each_entry(&self, mut visit: impl FnMut(u32, &[u8])) {
        let mut scratch = Vec::new();
        for g in 0..self.n_groups {
            fc_group_for_each(
                self.group_slice(g),
                g << FRONT_CODE_GROUP_SHIFT,
                self.group_len(g),
                &mut scratch,
                &mut visit,
            );
        }
    }

    fn materialize_all_into(&self, data: &mut Vec<u8>, offsets: &mut Vec<u32>) {
        data.reserve(self.payload.len().saturating_mul(2));
        for g in 0..self.n_groups {
            let _ =
                fc_group_materialize_into(self.group_slice(g), self.group_len(g), data, offsets);
        }
    }

    fn materialize_lens(&self, lens: &mut Vec<u32>) {
        for g in 0..self.n_groups {
            let _ = fc_group_push_lens(self.group_slice(g), self.group_len(g), lens);
        }
    }
}

// ================================================================================================
// Variant 2 (10): SymbolFlatAnchorView
// ================================================================================================

/// Zero-copy borrowed view over a `SymbolFlat` anchor table section (`O(1)` open, `Copy`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct SymbolFlatAnchorView<'a> {
    count: u32,
    tok_counts: IndexedPackedU32<'a>,
    stream: &'a [u8],
    symbol_table_wire: &'a [u8],
}

impl<'a> SymbolFlatAnchorView<'a> {
    pub(crate) fn open_trusted(
        section: &'a [u8],
        symbol_table_wire: &'a [u8],
    ) -> Result<Self, FrseError> {
        let header_len = size_of::<u32>() * 2;
        if section.len() < header_len {
            return Err(FrseError::Truncated {
                expected: header_len as u64,
                actual: section.len() as u64,
            });
        }
        let count = u32::from_le_bytes([section[0], section[1], section[2], section[3]]);
        let tok_wire_len =
            u32::from_le_bytes([section[4], section[5], section[6], section[7]]) as usize;
        let stream_start = header_len
            .checked_add(tok_wire_len)
            .ok_or(FrseError::CorruptBlock {
                detail: "SymbolFlat tok_counts length overflow",
            })?;
        if section.len() < stream_start {
            return Err(FrseError::Truncated {
                expected: stream_start as u64,
                actual: section.len() as u64,
            });
        }
        let tok_counts = IndexedPackedU32::open_trusted(&section[header_len..stream_start], count)?;
        Ok(Self {
            count,
            tok_counts,
            stream: &section[stream_start..],
            symbol_table_wire,
        })
    }

    pub(crate) fn validate(
        section: &'a [u8],
        symbol_table_wire: &'a [u8],
        sym_table: &SymbolTable,
        require_sorted: bool,
        check_ascii: bool,
    ) -> Result<Self, FrseError> {
        let header_len = size_of::<u32>() * 2;
        if section.len() < header_len {
            return Err(FrseError::Truncated {
                expected: header_len as u64,
                actual: section.len() as u64,
            });
        }
        let count = u32::from_le_bytes([section[0], section[1], section[2], section[3]]);
        let tok_wire_len =
            u32::from_le_bytes([section[4], section[5], section[6], section[7]]) as usize;
        let stream_start = header_len
            .checked_add(tok_wire_len)
            .ok_or(FrseError::CorruptBlock {
                detail: "SymbolFlat tok_counts length overflow",
            })?;
        if section.len() < stream_start {
            return Err(FrseError::Truncated {
                expected: stream_start as u64,
                actual: section.len() as u64,
            });
        }
        let (tok_counts, total_tokens) =
            IndexedPackedU32::validate(&section[header_len..stream_start], count, u32::MAX)?;
        let stream = &section[stream_start..];
        let expected_stream_bytes = sym_table.checked_payload_byte_len(total_tokens as usize)?;
        if stream.len() != expected_stream_bytes {
            return Err(FrseError::CorruptBlock {
                detail: "SymbolFlat anchor stream byte length does not match total token count",
            });
        }
        if total_tokens > 0 && sym_table.symbol_count() == 0 {
            return Err(FrseError::CorruptBlock {
                detail: "SymbolFlat anchor stream present with empty symbol dictionary",
            });
        }
        if sym_table.width() == SymbolWidth::U12
            && (total_tokens & 1) == 1
            && (stream[stream.len() - 1] >> 4) != 0
        {
            return Err(FrseError::CorruptBlock {
                detail: "non-zero padding nibble after trailing U12 SymbolFlat anchor code",
            });
        }

        validate_symbol_flat_entries(
            tok_counts,
            total_tokens as usize,
            stream,
            sym_table,
            require_sorted,
            check_ascii,
        )?;

        Ok(Self {
            count,
            tok_counts,
            stream,
            symbol_table_wire,
        })
    }

    #[inline(always)]
    #[must_use]
    pub const fn len(&self) -> u32 {
        self.count
    }

    #[inline(always)]
    fn token_range(&self, id: u32) -> Range<usize> {
        let start = self.tok_counts.offset_at(id as usize) as usize;
        let len = self.tok_counts.value_at(id as usize) as usize;
        start..start + len
    }

    #[inline]
    pub fn entry_into_with_table(&self, id: u32, table: &SymbolTable, buf: &mut Vec<u8>) {
        assert!(id < self.count, "anchor id out of bounds");
        let range = self.token_range(id);
        let decoded_len = table.decoded_len_range(self.stream, range.clone());
        buf.resize(decoded_len, 0);
        if decoded_len > 0 {
            let _ = table.decode_random_access_tokens::<true>(self.stream, range, buf);
        }
    }

    #[inline]
    pub fn entry_into(&self, id: u32, buf: &mut Vec<u8>) {
        with_page_symbol_table(self.symbol_table_wire, |table| {
            self.entry_into_with_table(id, table, buf);
        });
    }

    #[inline]
    #[must_use]
    pub fn entry_len(&self, id: u32) -> u32 {
        assert!(id < self.count, "anchor id out of bounds");
        let range = self.token_range(id);
        with_page_symbol_table(self.symbol_table_wire, |table| {
            narrow(table.decoded_len_range(self.stream, range))
        })
    }

    #[inline]
    #[must_use]
    pub fn entry_eq(&self, id: u32, needle: &[u8]) -> bool {
        assert!(id < self.count, "anchor id out of bounds");
        let range = self.token_range(id);
        with_page_symbol_table(self.symbol_table_wire, |table| {
            symbol_early_exit_eq(table, self.stream, range, needle)
        })
    }

    pub fn binary_search(&self, needle: &[u8]) -> Result<u32, u32> {
        with_page_symbol_table(self.symbol_table_wire, |table| {
            let mut lo = 0u32;
            let mut hi = self.count;
            while lo < hi {
                let mid = lo + ((hi - lo) >> 1);
                let range = self.token_range(mid);
                match symbol_early_exit_compare(table, self.stream, range, needle) {
                    Ordering::Less => lo = mid + 1,
                    Ordering::Greater => hi = mid,
                    Ordering::Equal => return Ok(mid),
                }
            }
            Err(lo)
        })
    }

    pub fn partition_point(&self, mut pred: impl FnMut(&[u8]) -> bool) -> u32 {
        with_page_symbol_table(self.symbol_table_wire, |table| {
            let mut scratch = Vec::new();
            let mut lo = 0u32;
            let mut hi = self.count;
            while lo < hi {
                let mid = lo + ((hi - lo) >> 1);
                self.entry_into_with_table(mid, table, &mut scratch);
                if pred(scratch.as_slice()) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            lo
        })
    }

    pub fn for_each_entry(&self, mut visit: impl FnMut(u32, &[u8])) {
        with_page_symbol_table(self.symbol_table_wire, |table| {
            let mut scratch = Vec::new();
            let mut tcnt_buf = [0u32; PACKED_GROUP_SIZE];
            let mut id = 0u32;
            for g in 0..self.tok_counts.group_count() {
                let glen = self.tok_counts.unpack_group(g, &mut tcnt_buf);
                let mut tok_pos = self.tok_counts.group_cum(g) as usize;
                for &cnt in &tcnt_buf[..glen] {
                    let tok_end = tok_pos + cnt as usize;
                    let decoded_len = table.decoded_len_range(self.stream, tok_pos..tok_end);
                    scratch.resize(decoded_len, 0);
                    if decoded_len > 0 {
                        let _ = table.decode_random_access_tokens::<true>(
                            self.stream,
                            tok_pos..tok_end,
                            &mut scratch,
                        );
                    }
                    visit(id, scratch.as_slice());
                    id += 1;
                    tok_pos = tok_end;
                }
            }
        });
    }

    fn materialize_all_into(&self, data: &mut Vec<u8>, offsets: &mut Vec<u32>) {
        let count = self.count as usize;
        if count == 0 {
            return;
        }
        with_page_symbol_table(self.symbol_table_wire, |table| {
            table.compute_entry_lens::<true>(self.tok_counts, count, self.stream, offsets);
            let total_bytes = *offsets.last().expect("offsets has count + 1 entries") as usize;
            if total_bytes == 0 {
                return;
            }
            data.resize(total_bytes, 0);
            let total_tokens = self.tok_counts.offset_at(count) as usize;
            dispatch!(Level::new(), simd => {
                if count >= 16 && total_bytes >= 512 {
                    let q1 = count / 4;
                    let q2 = count / 2;
                    let q3 = (count * 3) / 4;
                    let o1 = offsets[q1] as usize;
                    let o2 = offsets[q2] as usize;
                    let o3 = offsets[q3] as usize;
                    let t1 = self.tok_counts.offset_at(q1) as usize;
                    let t2 = self.tok_counts.offset_at(q2) as usize;
                    let t3 = self.tok_counts.offset_at(q3) as usize;
                    let (first_half, second_half) = data.split_at_mut(o2);
                    let (out0, out1) = first_half.split_at_mut(o1);
                    let (out2, out3) = second_half.split_at_mut(o3 - o2);
                    table.decode_four_quarter(
                        simd,
                        self.stream,
                        [
                            (0..t1, out0),
                            (t1..t2, out1),
                            (t2..t3, out2),
                            (t3..total_tokens, out3),
                        ],
                    );
                } else {
                    table.decode_tokens_simd(simd, self.stream, 0..total_tokens, data);
                }
            });
        });
    }

    fn materialize_lens(&self, lens: &mut Vec<u32>) {
        with_page_symbol_table(self.symbol_table_wire, |table| {
            table.compute_entry_lens::<false>(
                self.tok_counts,
                self.count as usize,
                self.stream,
                lens,
            );
        });
    }
}

fn validate_symbol_flat_entries(
    tok_counts: IndexedPackedU32<'_>,
    total_tokens: usize,
    stream: &[u8],
    sym_table: &SymbolTable,
    require_sorted: bool,
    check_ascii: bool,
) -> Result<(), FrseError> {
    let non_ascii_bits = if check_ascii && !sym_table.all_phrases_ascii() {
        Some(sym_table.non_ascii_symbol_bitset())
    } else {
        None
    };
    sym_table.validate_all_stream_codes(stream, total_tokens, non_ascii_bits.as_ref())?;
    if !require_sorted {
        return Ok(());
    }
    let mut tcnt_buf = [0u32; PACKED_GROUP_SIZE];
    let mut has_prev = false;
    let mut prev_entry = Vec::new();
    let mut cur_entry = Vec::new();
    for g in 0..tok_counts.group_count() {
        let glen = tok_counts.unpack_group(g, &mut tcnt_buf);
        let mut tok_pos = tok_counts.group_cum(g) as usize;
        for &cnt in &tcnt_buf[..glen] {
            let tok_end = tok_pos + cnt as usize;
            let decoded_len = sym_table.decoded_len_range(stream, tok_pos..tok_end);
            cur_entry.resize(decoded_len, 0);
            if decoded_len > 0 {
                let _ = sym_table.decode_random_access_tokens::<true>(
                    stream,
                    tok_pos..tok_end,
                    &mut cur_entry,
                );
            }
            if has_prev && prev_entry.as_slice() >= cur_entry.as_slice() {
                return Err(FrseError::CorruptBlock {
                    detail: "sorted SymbolFlat anchor entries are not strictly ascending",
                });
            }
            std::mem::swap(&mut prev_entry, &mut cur_entry);
            has_prev = true;
            tok_pos = tok_end;
        }
    }
    Ok(())
}

// ================================================================================================
// Variant 3 (11): FrontCodedSymbol16AnchorView
// ================================================================================================

/// Fixed header length in bytes for `FrontCodedSymbol16`:
/// `n_anchors: u32` + `total_materialized_bytes: u32` + `quarter_fc_bytes: [u32; 4]`.
const FC_SYM16_HEADER_BYTES: usize = size_of::<u32>() * 6;

/// Zero-copy borrowed view over a `FrontCodedSymbol16` anchor table section (`O(1)` open, `Copy`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct FrontCodedSymbol16AnchorView<'a> {
    count: u32,
    n_groups: u32,
    total_materialized_bytes: u32,
    quarter_fc_bytes: [u32; 4],
    group_tok_offsets_raw: &'a [u8],
    stream: &'a [u8],
    symbol_table_wire: &'a [u8],
}

impl<'a> FrontCodedSymbol16AnchorView<'a> {
    pub(crate) fn open_trusted(
        section: &'a [u8],
        symbol_table_wire: &'a [u8],
    ) -> Result<Self, FrseError> {
        if section.len() < FC_SYM16_HEADER_BYTES {
            return Err(FrseError::Truncated {
                expected: FC_SYM16_HEADER_BYTES as u64,
                actual: section.len() as u64,
            });
        }
        let count = u32::from_le_bytes([section[0], section[1], section[2], section[3]]);
        let total_materialized_bytes =
            u32::from_le_bytes([section[4], section[5], section[6], section[7]]);
        let quarter_fc_bytes = [
            u32::from_le_bytes([section[8], section[9], section[10], section[11]]),
            u32::from_le_bytes([section[12], section[13], section[14], section[15]]),
            u32::from_le_bytes([section[16], section[17], section[18], section[19]]),
            u32::from_le_bytes([section[20], section[21], section[22], section[23]]),
        ];
        let n_groups_usize = (count as usize).div_ceil(FRONT_CODE_GROUP_SIZE);
        let n_groups = narrow::<u32, _>(n_groups_usize);
        let offsets_count = n_groups_usize + 1;
        let offsets_bytes =
            offsets_count
                .checked_mul(size_of::<u32>())
                .ok_or(FrseError::CorruptBlock {
                    detail: "FrontCodedSymbol16 group token offset table overflow",
                })?;
        let stream_start =
            FC_SYM16_HEADER_BYTES
                .checked_add(offsets_bytes)
                .ok_or(FrseError::CorruptBlock {
                    detail: "FrontCodedSymbol16 stream offset overflow",
                })?;
        if section.len() < stream_start {
            return Err(FrseError::Truncated {
                expected: stream_start as u64,
                actual: section.len() as u64,
            });
        }
        Ok(Self {
            count,
            n_groups,
            total_materialized_bytes,
            quarter_fc_bytes,
            group_tok_offsets_raw: &section[FC_SYM16_HEADER_BYTES..stream_start],
            stream: &section[stream_start..],
            symbol_table_wire,
        })
    }

    fn validate_token_stream(&self, sym_table: &SymbolTable) -> Result<(), FrseError> {
        if self.group_tok_offset(0) != 0 {
            return Err(FrseError::CorruptBlock {
                detail: "FrontCodedSymbol16 first group token offset must be 0",
            });
        }
        let mut prev_tok = 0u32;
        for g in 0..self.n_groups {
            let next_tok = self.group_tok_offset(g + 1);
            if next_tok < prev_tok {
                return Err(FrseError::CorruptBlock {
                    detail: "FrontCodedSymbol16 group token offsets are not monotonic",
                });
            }
            prev_tok = next_tok;
        }
        let total_tokens = prev_tok;
        let expected_stream_bytes = sym_table.checked_payload_byte_len(total_tokens as usize)?;
        if self.stream.len() != expected_stream_bytes {
            return Err(FrseError::CorruptBlock {
                detail: "FrontCodedSymbol16 stream byte length does not match total token count",
            });
        }
        if total_tokens > 0 && sym_table.symbol_count() == 0 {
            return Err(FrseError::CorruptBlock {
                detail: "FrontCodedSymbol16 stream present with empty symbol dictionary",
            });
        }
        if sym_table.width() == SymbolWidth::U12
            && (total_tokens & 1) == 1
            && (self.stream[self.stream.len() - 1] >> 4) != 0
        {
            return Err(FrseError::CorruptBlock {
                detail: "non-zero padding nibble after trailing U12 FrontCodedSymbol16 code",
            });
        }
        sym_table.validate_all_stream_codes(self.stream, total_tokens as usize, None)
    }

    pub(crate) fn validate(
        section: &'a [u8],
        symbol_table_wire: &'a [u8],
        sym_table: &SymbolTable,
        require_sorted: bool,
        check_ascii: bool,
    ) -> Result<Self, FrseError> {
        let view = Self::open_trusted(section, symbol_table_wire)?;
        view.validate_token_stream(sym_table)?;
        let fc_check_ascii = check_ascii && !sym_table.all_phrases_ascii();
        let mut group_buf = Vec::new();
        let mut has_prev = false;
        let mut prev_entry = Vec::new();
        let mut cur_entry = Vec::new();
        let mut actual_materialized_bytes = 0u64;
        let mut actual_quarter_fc_bytes = [0u64; 4];
        let g1 = view.n_groups / 4;
        let g2 = view.n_groups / 2;
        let g3 = (view.n_groups * 3) / 4;
        dispatch!(Level::new(), simd => {
            for g in 0..view.n_groups {
                view.decode_group_into_simd(simd, sym_table, g, &mut group_buf);
                let q = if view.n_groups < 4 || g < g1 {
                    0
                } else if g < g2 {
                    1
                } else if g < g3 {
                    2
                } else {
                    3
                };
                actual_quarter_fc_bytes[q] += group_buf.len() as u64;
                actual_materialized_bytes += validate_fc_group(
                    &group_buf,
                    view.group_len(g),
                    require_sorted,
                    fc_check_ascii,
                    &mut has_prev,
                    &mut prev_entry,
                    &mut cur_entry,
                )?;
            }
            Ok::<(), FrseError>(())
        })?;
        if actual_materialized_bytes != u64::from(view.total_materialized_bytes) {
            return Err(FrseError::CorruptBlock {
                detail: "FrontCodedSymbol16 total_materialized_bytes does not match decoded entries",
            });
        }
        for q in 0..4 {
            if actual_quarter_fc_bytes[q] != u64::from(view.quarter_fc_bytes[q]) {
                return Err(FrseError::CorruptBlock {
                    detail: "FrontCodedSymbol16 quarter_fc_bytes does not match decoded group lengths",
                });
            }
        }
        Ok(view)
    }

    #[inline(always)]
    #[must_use]
    pub const fn len(&self) -> u32 {
        self.count
    }

    #[inline(always)]
    fn group_tok_offset(&self, group_index: u32) -> u32 {
        let off = (group_index as usize) * size_of::<u32>();
        u32::from_le_bytes([
            self.group_tok_offsets_raw[off],
            self.group_tok_offsets_raw[off + 1],
            self.group_tok_offsets_raw[off + 2],
            self.group_tok_offsets_raw[off + 3],
        ])
    }

    #[inline(always)]
    fn group_len(&self, group_index: u32) -> usize {
        let start_id = (group_index as usize) * FRONT_CODE_GROUP_SIZE;
        (self.count as usize - start_id).min(FRONT_CODE_GROUP_SIZE)
    }

    #[inline]
    fn decode_group_into_simd<S: Simd>(
        &self,
        simd: S,
        table: &SymbolTable,
        group_index: u32,
        group_buf: &mut Vec<u8>,
    ) {
        let tok_start = self.group_tok_offset(group_index) as usize;
        let tok_end = self.group_tok_offset(group_index + 1) as usize;
        let decoded_len = table.decoded_len_range(self.stream, tok_start..tok_end);
        group_buf.resize(decoded_len, 0);
        if decoded_len > 0 {
            table.decode_tokens_simd(simd, self.stream, tok_start..tok_end, group_buf);
        }
    }

    fn decode_group_into(&self, table: &SymbolTable, group_index: u32, group_buf: &mut Vec<u8>) {
        dispatch!(Level::new(), simd => {
            self.decode_group_into_simd(simd, table, group_index, group_buf);
        });
    }

    /// Decode ONLY enough tokens of `group_index` to recover its uncompressed leader bytes,
    /// returning the byte range of the leader inside `group_buf`.
    fn decode_group_leader_into(
        &self,
        table: &SymbolTable,
        group_index: u32,
        group_buf: &mut Vec<u8>,
    ) -> Range<usize> {
        let tok_start = self.group_tok_offset(group_index) as usize;
        let tok_end = self.group_tok_offset(group_index + 1) as usize;
        group_buf.clear();
        let mut header: Option<(usize, usize)> = None;
        for tok_idx in tok_start..tok_end {
            let code = table.token_at(self.stream, tok_idx);
            group_buf.extend_from_slice(table.phrase(code));
            if header.is_none()
                && let Some(end_varint) = group_buf.iter().position(|&b| b < 0x80)
            {
                let mut pos = 0usize;
                let leader_len = read_varint_trusted(group_buf, &mut pos);
                debug_assert_eq!(pos, end_varint + 1);
                header = Some((pos, pos + leader_len));
            }
            if let Some((start, end)) = header
                && group_buf.len() >= end
            {
                return start..end;
            }
        }
        let (start, end) = header.expect("trusted FrontCodedSymbol16 group has valid leader");
        start..end
    }

    pub fn entry_into_with_table(&self, id: u32, table: &SymbolTable, buf: &mut Vec<u8>) {
        assert!(id < self.count, "anchor id out of bounds");
        let g = id >> FRONT_CODE_GROUP_SHIFT;
        let lane = (id & FRONT_CODE_GROUP_MASK) as usize;
        let mut group_buf = Vec::new();
        if lane == 0 {
            let leader_range = self.decode_group_leader_into(table, g, &mut group_buf);
            buf.clear();
            buf.extend_from_slice(&group_buf[leader_range]);
            return;
        }
        self.decode_group_into(table, g, &mut group_buf);
        decode_fc_group_entry_into(&group_buf, lane, buf);
    }

    pub fn entry_into(&self, id: u32, buf: &mut Vec<u8>) {
        with_page_symbol_table(self.symbol_table_wire, |table| {
            self.entry_into_with_table(id, table, buf);
        });
    }

    #[must_use]
    pub fn entry_len(&self, id: u32) -> u32 {
        assert!(id < self.count, "anchor id out of bounds");
        let g = id >> FRONT_CODE_GROUP_SHIFT;
        let lane = (id & FRONT_CODE_GROUP_MASK) as usize;
        with_page_symbol_table(self.symbol_table_wire, |table| {
            let mut group_buf = Vec::new();
            if lane == 0 {
                let leader_range = self.decode_group_leader_into(table, g, &mut group_buf);
                return narrow(leader_range.len());
            }
            self.decode_group_into(table, g, &mut group_buf);
            fc_group_entry_len(&group_buf, lane)
        })
    }

    pub fn binary_search(&self, needle: &[u8]) -> Result<u32, u32> {
        if self.n_groups == 0 {
            return Err(0);
        }
        with_page_symbol_table(self.symbol_table_wire, |table| {
            let mut group_buf = Vec::new();
            let mut lo = 0u32;
            let mut hi = self.n_groups;
            while lo < hi {
                let mid = lo + ((hi - lo) >> 1);
                let leader_range = self.decode_group_leader_into(table, mid, &mut group_buf);
                match group_buf[leader_range].cmp(needle) {
                    Ordering::Less => lo = mid + 1,
                    Ordering::Equal => return Ok(mid << FRONT_CODE_GROUP_SHIFT),
                    Ordering::Greater => hi = mid,
                }
            }
            if lo == 0 {
                return Err(0);
            }
            let g = lo - 1;
            self.decode_group_into(table, g, &mut group_buf);
            let mut scratch = Vec::new();
            fc_group_search_after_leader(
                &group_buf,
                g << FRONT_CODE_GROUP_SHIFT,
                self.group_len(g),
                needle,
                &mut scratch,
            )
        })
    }

    pub fn partition_point(&self, mut pred: impl FnMut(&[u8]) -> bool) -> u32 {
        if self.n_groups == 0 {
            return 0;
        }
        with_page_symbol_table(self.symbol_table_wire, |table| {
            let mut group_buf = Vec::new();
            let mut lo = 0u32;
            let mut hi = self.n_groups;
            while lo < hi {
                let mid = lo + ((hi - lo) >> 1);
                let leader_range = self.decode_group_leader_into(table, mid, &mut group_buf);
                if pred(&group_buf[leader_range]) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            if lo == 0 {
                return 0;
            }
            let g = lo - 1;
            self.decode_group_into(table, g, &mut group_buf);
            let mut scratch = Vec::new();
            fc_group_partition_after_leader(
                &group_buf,
                g << FRONT_CODE_GROUP_SHIFT,
                self.group_len(g),
                &mut scratch,
                pred,
            )
        })
    }

    pub fn for_each_entry(&self, mut visit: impl FnMut(u32, &[u8])) {
        if self.n_groups == 0 {
            return;
        }
        with_page_symbol_table(self.symbol_table_wire, |table| {
            dispatch!(Level::new(), simd => {
                let mut group_buf = Vec::new();
                let mut scratch = Vec::new();
                for g in 0..self.n_groups {
                    self.decode_group_into_simd(simd, table, g, &mut group_buf);
                    fc_group_for_each(
                        &group_buf,
                        g << FRONT_CODE_GROUP_SHIFT,
                        self.group_len(g),
                        &mut scratch,
                        &mut visit,
                    );
                }
            });
        });
    }

    /// Decode all `n_groups` symbol-encoded front-coded payloads into one contiguous buffer using
    /// the 4-way interleaved SIMD path (`decode_four_quarter`) when large enough, using pre-stored
    /// `quarter_fc_bytes` with zero `decoded_len_range` pre-passes.
    fn decode_all_groups(&self, table: &SymbolTable) -> Vec<u8> {
        let total_tokens = self.group_tok_offset(self.n_groups) as usize;
        if total_tokens == 0 {
            return Vec::new();
        }
        if self.n_groups >= 4 {
            let g1 = self.n_groups / 4;
            let g2 = self.n_groups / 2;
            let g3 = (self.n_groups * 3) / 4;
            let t1 = self.group_tok_offset(g1) as usize;
            let t2 = self.group_tok_offset(g2) as usize;
            let t3 = self.group_tok_offset(g3) as usize;
            let b0 = self.quarter_fc_bytes[0] as usize;
            let b1 = self.quarter_fc_bytes[1] as usize;
            let b2 = self.quarter_fc_bytes[2] as usize;
            let b3 = self.quarter_fc_bytes[3] as usize;
            let total_bytes = b0 + b1 + b2 + b3;
            let mut decoded = vec![0u8; total_bytes];
            if total_bytes >= 512 {
                let (first_half, second_half) = decoded.split_at_mut(b0 + b1);
                let (out0, out1) = first_half.split_at_mut(b0);
                let (out2, out3) = second_half.split_at_mut(b2);
                dispatch!(Level::new(), simd => {
                    table.decode_four_quarter(
                        simd,
                        self.stream,
                        [
                            (0..t1, out0),
                            (t1..t2, out1),
                            (t2..t3, out2),
                            (t3..total_tokens, out3),
                        ],
                    );
                });
            } else if total_bytes > 0 {
                dispatch!(Level::new(), simd => {
                    table.decode_tokens_simd(simd, self.stream, 0..total_tokens, &mut decoded);
                });
            }
            return decoded;
        }
        let total_bytes = self.quarter_fc_bytes[0] as usize;
        let mut decoded = vec![0u8; total_bytes];
        if total_bytes > 0 {
            dispatch!(Level::new(), simd => {
                table.decode_tokens_simd(simd, self.stream, 0..total_tokens, &mut decoded);
            });
        }
        decoded
    }

    fn materialize_all_into(&self, data: &mut Vec<u8>, offsets: &mut Vec<u32>) {
        if self.n_groups == 0 {
            return;
        }
        with_page_symbol_table(self.symbol_table_wire, |table| {
            let decoded = self.decode_all_groups(table);
            data.reserve(self.total_materialized_bytes as usize);
            let mut pos = 0usize;
            for g in 0..self.n_groups {
                pos += fc_group_materialize_into(&decoded[pos..], self.group_len(g), data, offsets);
            }
            debug_assert_eq!(pos, decoded.len());
        });
    }

    fn materialize_lens(&self, lens: &mut Vec<u32>) {
        if self.n_groups == 0 {
            return;
        }
        with_page_symbol_table(self.symbol_table_wire, |table| {
            let decoded = self.decode_all_groups(table);
            let mut pos = 0usize;
            for g in 0..self.n_groups {
                pos += fc_group_push_lens(&decoded[pos..], self.group_len(g), lens);
            }
            debug_assert_eq!(pos, decoded.len());
        });
    }
}

#[cfg(test)]
mod tests {
    use fearless_simd::{Level, dispatch};

    use super::*;
    use crate::block::encode::residual::select_symbol_table;
    use crate::config::CodecConfig;
    use crate::util::input::FlatRows;

    fn offsets_from_slices(entries: &[&[u8]]) -> (Vec<u32>, Vec<u8>) {
        let mut offsets = Vec::with_capacity(entries.len() + 1);
        let mut data = Vec::new();
        offsets.push(0u32);
        for &e in entries {
            data.extend_from_slice(e);
            offsets.push(narrow(data.len()));
        }
        (offsets, data)
    }

    #[test]
    fn empty_anchor_table_roundtrip() {
        let mut wire = Vec::new();
        write_flat_anchors(&[], &mut wire);
        assert_eq!(wire.len(), 8); // n_anchors (4) + offsets[0] (4)

        let view = FlatAnchorView::validate(&wire, true, true).expect("validate empty");
        assert_eq!(view.len(), 0);
        assert_eq!(view.binary_search(b"a"), Err(0));
        assert_eq!(view.partition_point(|_| true), 0);
        assert_eq!(view.flat_bytes_offset_in_section(), 8..8);
        let mut visited = 0usize;
        view.for_each_entry(|_, _| visited += 1);
        assert_eq!(visited, 0);
    }

    fn assert_anchor_view_queries(
        view: AnchorView<'_>,
        entries: &[&[u8]],
        data: &[u8],
        offsets: &[u32],
    ) {
        assert_eq!(view.len() as usize, entries.len());
        let mut buf = Vec::new();
        for (i, &expected) in entries.iter().enumerate() {
            let id = narrow::<u32, _>(i);
            view.entry_into(id, &mut buf);
            assert_eq!(buf.as_slice(), expected);
            assert_eq!(view.entry_len(id) as usize, expected.len());
            assert!(view.entry_eq(id, expected));
            assert!(!view.entry_eq(id, b"not-present"));
            assert_eq!(view.binary_search(expected), Ok(id));
        }
        assert_eq!(view.binary_search(b"a"), Err(0));
        assert_eq!(view.binary_search(b"zzzz"), Err(narrow(entries.len())));
        let mid_probe = b"https://example.com/path/segment/0020/item?q=alpha&v=20!";
        assert_eq!(view.binary_search(mid_probe), Err(21));

        assert_eq!(view.partition_point(|e| e < entries[16]), 16);
        assert_eq!(view.partition_point(|e| e <= entries[16]), 17);
        assert_eq!(view.partition_point(|e| e < entries[31]), 31);
        assert_eq!(view.partition_point(|_| false), 0);
        assert_eq!(view.partition_point(|_| true), narrow(entries.len()));

        let mut mat_data = Vec::new();
        let mut mat_offsets = Vec::new();
        view.materialize_all(&mut mat_data, &mut mat_offsets);
        assert_eq!(mat_data, data);
        assert_eq!(mat_offsets, offsets);

        let mut mat_lens = Vec::new();
        view.materialize_lens(&mut mat_lens);
        for (i, &expected) in entries.iter().enumerate() {
            assert_eq!(mat_lens[i] as usize, expected.len());
        }
    }

    #[test]
    fn sorted_binary_search_partition_point_and_for_each_all_four_modes() {
        let owned: Vec<String> = (0..53)
            .map(|i| format!("https://example.com/path/segment/{i:04}/item?q=alpha&v={i}"))
            .collect();
        let entries: Vec<&[u8]> = owned.iter().map(String::as_bytes).collect();
        let (offsets, data) = offsets_from_slices(&entries);
        let cfg = CodecConfig::default();

        let mut flat_wire = Vec::new();
        write_flat_anchors_from_offsets(&offsets, &data, &mut flat_wire);
        let flat =
            AnchorView::validate(AnchorEncoding::Flat, &flat_wire, None, true, true).expect("flat");

        let (fc_offsets, fc_payload) = build_front_coded16_groups(&offsets, &data);
        let mut fc_wire = Vec::new();
        write_front_coded16_from_groups(
            narrow(entries.len()),
            &fc_offsets,
            &fc_payload,
            &mut fc_wire,
        );
        let fc = AnchorView::validate(AnchorEncoding::FrontCoded16, &fc_wire, None, true, true)
            .expect("fc16");

        let empty: &[&[u8]] = &[];
        let build_sym_wire =
            |rows: &FlatRows<'_, u32>, scratch: &mut crate::codecs::symbol::EncodeScratch| {
                let (table, enc) = select_symbol_table(rows, &empty, &cfg, scratch);
                let (mut offs, mut stream, mut tbl_wire) = (Vec::new(), Vec::new(), Vec::new());
                enc.encode_rows_uniform(rows, scratch.short2_mut(), &mut offs, &mut stream);
                table.write_wire(&mut tbl_wire);
                (table, tbl_wire, offs, stream)
            };

        let flat_rows = FlatRows::new_at(&data, &offsets, None, 0).expect("flat_rows");
        let mut scratch = crate::codecs::symbol::EncodeScratch::default();
        let (sym_table, sym_table_wire, tok_offsets, sym_stream) =
            build_sym_wire(&flat_rows, &mut scratch);
        let mut sym_flat_wire = Vec::new();
        write_symbol_flat_anchors(&tok_offsets, &sym_stream, &mut sym_flat_wire);
        let sym_flat = AnchorView::validate(
            AnchorEncoding::SymbolFlat,
            &sym_flat_wire,
            Some((&sym_table_wire, &sym_table)),
            true,
            true,
        )
        .expect("sym_flat");

        let fc_rows = FlatRows::new_at(&fc_payload, &fc_offsets, None, 0).expect("fc_rows");
        let (fc_table, fc_sym_table_wire, fc_tok_offsets, fc_sym_stream) =
            build_sym_wire(&fc_rows, &mut scratch);
        let mut fc_sym_wire = Vec::new();
        write_front_coded_symbol16_anchors(
            narrow(entries.len()),
            narrow(data.len()),
            &fc_offsets,
            &fc_tok_offsets,
            &fc_sym_stream,
            &mut fc_sym_wire,
        );
        let fc_sym = AnchorView::validate(
            AnchorEncoding::FrontCodedSymbol16,
            &fc_sym_wire,
            Some((&fc_sym_table_wire, &fc_table)),
            true,
            true,
        )
        .expect("fc_sym16");

        for view in [flat, fc, sym_flat, fc_sym] {
            assert_anchor_view_queries(view, &entries, &data, &offsets);
        }
    }

    #[test]
    fn unsorted_prefix_dict_allowed_when_require_sorted_false() {
        let entries: [&[u8]; 3] = [b"", b"https://z.example/", b"https://a.example/"];
        let mut wire = Vec::new();
        write_flat_anchors(&entries, &mut wire);

        assert!(FlatAnchorView::validate(&wire, true, true).is_err());
        let view = FlatAnchorView::validate(&wire, false, true).expect("unsorted allowed");
        assert_eq!(view.entry(0), b"");
        assert_eq!(view.entry(1), b"https://z.example/");
        assert_eq!(view.entry(2), b"https://a.example/");
    }

    #[test]
    fn simd_copy_final_64_byte_anchors_with_zero_trailing_padding() {
        let entries: Vec<Vec<u8>> = vec![
            b"short".to_vec(),
            b"medium-entry-len-20!".to_vec(),
            vec![b'x'; 45],
            vec![b'y'; 80],
            b"tail".to_vec(),
        ];
        let slices: Vec<&[u8]> = entries.iter().map(Vec::as_slice).collect();
        let mut wire = Vec::new();
        write_flat_anchors(&slices, &mut wire);

        let view = FlatAnchorView::validate(&wire, false, true).expect("validate");
        let total_bytes: usize = entries.iter().map(Vec::len).sum();

        for width in [0usize, 16, 32, 64] {
            let mut target = vec![0u8; total_bytes];
            let end_offset = dispatch!(Level::new(), simd => {
                let mut write_offset = 0u32;
                for id in 0..view.len() {
                    write_offset = match width {
                        16 => view.copy_entry_simd::<_, 16>(simd, id, &mut target, write_offset),
                        32 => view.copy_entry_simd::<_, 32>(simd, id, &mut target, write_offset),
                        64 => view.copy_entry_simd::<_, 64>(simd, id, &mut target, write_offset),
                        _ => view.copy_entry_simd::<_, 0>(simd, id, &mut target, write_offset),
                    };
                }
                write_offset
            });
            assert_eq!(end_offset as usize, total_bytes);
            let mut pos = 0usize;
            for entry in &entries {
                assert_eq!(&target[pos..pos + entry.len()], entry.as_slice());
                pos += entry.len();
            }
        }
    }

    #[test]
    fn untrusted_rejects_corrupt_offsets_sorting_and_trailing_bytes() {
        let entries: [&[u8]; 2] = [b"aaa", b"bbb"];
        let mut wire = Vec::new();
        write_flat_anchors(&entries, &mut wire);

        assert!(matches!(
            FlatAnchorView::validate(&wire[..3], true, true),
            Err(FrseError::Truncated { .. })
        ));

        let mut bad_first = wire.clone();
        bad_first[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert!(matches!(
            FlatAnchorView::validate(&bad_first, true, true),
            Err(FrseError::CorruptBlock { .. })
        ));

        let mut non_mono = wire.clone();
        non_mono[12..16].copy_from_slice(&2u32.to_le_bytes());
        assert!(matches!(
            FlatAnchorView::validate(&non_mono, false, true),
            Err(FrseError::CorruptBlock { .. })
        ));

        let mut oob = wire.clone();
        oob[12..16].copy_from_slice(&99u32.to_le_bytes());
        assert!(matches!(
            FlatAnchorView::validate(&oob, false, true),
            Err(FrseError::Truncated { .. })
        ));

        let mut trailing = wire.clone();
        trailing.push(0xFF);
        assert!(matches!(
            FlatAnchorView::validate(&trailing, true, true),
            Err(FrseError::TrailingBytes { remaining: 1 })
        ));

        let dup_entries: [&[u8]; 2] = [b"same", b"same"];
        let mut dup_wire = Vec::new();
        write_flat_anchors(&dup_entries, &mut dup_wire);
        assert!(matches!(
            FlatAnchorView::validate(&dup_wire, true, true),
            Err(FrseError::CorruptBlock { .. })
        ));
        assert!(FlatAnchorView::validate(&dup_wire, false, true).is_ok());
    }

    #[test]
    fn untrusted_rejects_corrupt_front_coded16() {
        let entries: [&[u8]; 3] = [b"alpha", b"alpine", b"beta"];
        let (offsets, data) = offsets_from_slices(&entries);
        let (fc_offsets, fc_payload) = build_front_coded16_groups(&offsets, &data);
        let mut wire = Vec::new();
        write_front_coded16_from_groups(3, &fc_offsets, &fc_payload, &mut wire);

        assert!(FrontCoded16AnchorView::validate(&wire, true, true).is_ok());

        // Corrupt shared_prefix of entry 1 to exceed leader length (5 -> 99).
        let mut bad_prefix = wire.clone();
        // Header: 4 (count) + 8 (2 group offsets) = 12; leader: 1 (len=5) + 5 ("alpha") = 6 => pos 18
        bad_prefix[18] = 99;
        assert!(matches!(
            FrontCoded16AnchorView::validate(&bad_prefix, true, true),
            Err(FrseError::CorruptBlock { .. })
        ));

        // Truncated payload.
        assert!(FrontCoded16AnchorView::validate(&wire[..wire.len() - 1], true, true).is_err());

        // Unsorted entries rejected when require_sorted = true.
        let unsorted: [&[u8]; 2] = [b"bbb", b"aaa"];
        let (u_off, u_data) = offsets_from_slices(&unsorted);
        let (u_goff, u_pay) = build_front_coded16_groups(&u_off, &u_data);
        let mut u_wire = Vec::new();
        write_front_coded16_from_groups(2, &u_goff, &u_pay, &mut u_wire);
        assert!(matches!(
            FrontCoded16AnchorView::validate(&u_wire, true, true),
            Err(FrseError::CorruptBlock { .. })
        ));
    }

    fn build_custom_symbol_table(width: SymbolWidth, phrases: &[&[u8]]) -> (SymbolTable, Vec<u8>) {
        use crate::codecs::symbol::symbol_table_capacity;
        let cap = symbol_table_capacity(width, phrases.len());
        let mut lens_pad = vec![0u8; cap];
        let mut table16 = vec![[0u8; 16]; cap];
        let mut len_max = 0u8;
        for (i, &p) in phrases.iter().enumerate() {
            lens_pad[i] = narrow(p.len());
            table16[i][..p.len()].copy_from_slice(p);
            len_max = len_max.max(lens_pad[i]);
        }
        let table = SymbolTable::new(width, lens_pad, table16, narrow(phrases.len()), len_max);
        let mut wire = Vec::new();
        table.write_wire(&mut wire);
        (table, wire)
    }

    fn pack_tokens(width: SymbolWidth, codes: &[usize]) -> Vec<u8> {
        match width {
            SymbolWidth::U8 => codes.iter().map(|&c| narrow::<u8, _>(c)).collect(),
            SymbolWidth::U12 => {
                let mut out = Vec::with_capacity(codes.len() * 3 / 2 + 2);
                let mut it = codes.iter().copied();
                while let Some(c0) = it.next() {
                    if let Some(c1) = it.next() {
                        out.push(narrow::<u8, _>(c0 & 0xFF));
                        out.push(narrow::<u8, _>(((c0 >> 8) & 0x0F) | ((c1 & 0x0F) << 4)));
                        out.push(narrow::<u8, _>(c1 >> 4));
                    } else {
                        out.push(narrow::<u8, _>(c0 & 0xFF));
                        out.push(narrow::<u8, _>((c0 >> 8) & 0x0F));
                    }
                }
                out
            }
        }
    }

    fn assert_anchor_view_parity(
        view: AnchorView<'_>,
        entries: &[&[u8]],
        data: &[u8],
        offsets: &[u32],
    ) {
        let mut mat_data = Vec::new();
        let mut mat_offsets = Vec::new();
        view.materialize_all(&mut mat_data, &mut mat_offsets);
        assert_eq!(mat_data, data);
        assert_eq!(mat_offsets, offsets);

        let mut mat_lens = Vec::new();
        view.materialize_lens(&mut mat_lens);
        assert_eq!(mat_lens.len(), entries.len());
        for (i, &expected) in entries.iter().enumerate() {
            assert_eq!(mat_lens[i] as usize, expected.len());
        }

        let mut visited = Vec::with_capacity(entries.len());
        view.for_each_entry(|id, bytes| {
            assert_eq!(id as usize, visited.len());
            visited.push(bytes.to_vec());
        });
        assert_eq!(visited.len(), entries.len());
        for (got, &expected) in visited.iter().zip(entries) {
            assert_eq!(got.as_slice(), expected);
        }
    }

    fn check_symbol_anchor_parity(entries: &[&[u8]], require_sorted: bool, check_ascii: bool) {
        let (offsets, data) = offsets_from_slices(entries);
        let cfg = CodecConfig::default();

        // SymbolFlat via trained encoder
        let flat_rows = FlatRows::new_at(&data, &offsets, None, 0).expect("flat_rows");
        let empty: &[&[u8]] = &[];
        let mut scratch = crate::codecs::symbol::EncodeScratch::default();
        let (sym_table, sym_enc) = select_symbol_table(&flat_rows, &empty, &cfg, &mut scratch);
        let mut tok_offsets = Vec::new();
        let mut sym_stream = Vec::new();
        sym_enc.encode_rows_uniform(
            &flat_rows,
            scratch.short2_mut(),
            &mut tok_offsets,
            &mut sym_stream,
        );
        let mut sym_table_wire = Vec::new();
        sym_table.write_wire(&mut sym_table_wire);
        let mut sym_flat_wire = Vec::new();
        write_symbol_flat_anchors(&tok_offsets, &sym_stream, &mut sym_flat_wire);
        let sym_flat = AnchorView::validate(
            AnchorEncoding::SymbolFlat,
            &sym_flat_wire,
            Some((&sym_table_wire, &sym_table)),
            require_sorted,
            check_ascii,
        )
        .expect("validate SymbolFlat");

        // FrontCodedSymbol16 via trained encoder
        let (fc_offsets, fc_payload) = build_front_coded16_groups(&offsets, &data);
        let fc_rows = FlatRows::new_at(&fc_payload, &fc_offsets, None, 0).expect("fc_rows");
        let (fc_table, fc_enc) = select_symbol_table(&fc_rows, &empty, &cfg, &mut scratch);
        let mut fc_tok_offsets = Vec::new();
        let mut fc_sym_stream = Vec::new();
        fc_enc.encode_rows_uniform(
            &fc_rows,
            scratch.short2_mut(),
            &mut fc_tok_offsets,
            &mut fc_sym_stream,
        );
        let mut fc_sym_table_wire = Vec::new();
        fc_table.write_wire(&mut fc_sym_table_wire);
        let mut fc_sym_wire = Vec::new();
        write_front_coded_symbol16_anchors(
            narrow(entries.len()),
            narrow(data.len()),
            &fc_offsets,
            &fc_tok_offsets,
            &fc_sym_stream,
            &mut fc_sym_wire,
        );
        let fc_sym = AnchorView::validate(
            AnchorEncoding::FrontCodedSymbol16,
            &fc_sym_wire,
            Some((&fc_sym_table_wire, &fc_table)),
            require_sorted,
            check_ascii,
        )
        .expect("validate FrontCodedSymbol16");

        for view in [sym_flat, fc_sym] {
            assert_anchor_view_parity(view, entries, &data, &offsets);
        }
    }

    #[test]
    fn symbol_flat_and_fc_symbol16_materialize_all_simd_parity() {
        // 1. Empty table
        check_symbol_anchor_parity(&[], true, true);

        // 2. Single empty entry and single non-empty entry
        check_symbol_anchor_parity(&[b""], true, true);
        check_symbol_anchor_parity(&[b"single-entry-value"], true, true);

        // 3. Small table (< 16 entries / < 512 bytes) with mixed lengths
        check_symbol_anchor_parity(&[b"", b"a", b"ab", b"hello-world-1234567890"], true, true);

        // 4. Long ASCII entries (> 128 bytes so FrontCoded16 varint headers have bytes >= 0x80)
        let long_owned: Vec<String> = (0..25)
            .map(|i| format!("prefix/{i:04}/{}", "abcdefghij".repeat(16)))
            .collect();
        let long_refs: Vec<&[u8]> = long_owned.iter().map(String::as_bytes).collect();
        check_symbol_anchor_parity(&long_refs, true, true);

        // 5. Large table (> 4096 entries) triggering 4-quarter SIMD path
        let large_owned: Vec<String> = (0..4117)
            .map(|i| {
                let tail = "x".repeat(i % 23);
                format!("0x{i:08x}:block/tx/{tail}")
            })
            .collect();
        let large_refs: Vec<&[u8]> = large_owned.iter().map(String::as_bytes).collect();
        check_symbol_anchor_parity(&large_refs, true, true);

        // 6. Non-ASCII entries (UTF-8 and raw high bytes)
        let non_ascii: Vec<Vec<u8>> = (0..64)
            .map(|i| {
                let mut v = format!("row-{i:03}-").into_bytes();
                v.extend_from_slice("café-🚀-".as_bytes());
                v.push(0x80 + narrow::<u8, _>(i % 120));
                v
            })
            .collect();
        let non_ascii_refs: Vec<&[u8]> = non_ascii.iter().map(Vec::as_slice).collect();
        check_symbol_anchor_parity(&non_ascii_refs, true, false);

        // 7. Explicit odd U12 token count across both small and 4-quarter paths
        let phrases_owned: Vec<Vec<u8>> = (0..300usize)
            .map(|i| format!("p{i:03}_").into_bytes())
            .collect();
        let phrase_refs: Vec<&[u8]> = phrases_owned.iter().map(Vec::as_slice).collect();
        let (u12_table, u12_wire) = build_custom_symbol_table(SymbolWidth::U12, &phrase_refs);

        for n_entries in [1usize, 3, 17, 131] {
            let mut codes = Vec::new();
            let mut tok_offsets = Vec::with_capacity(n_entries + 1);
            tok_offsets.push(0u32);
            let mut expected_data = Vec::new();
            let mut expected_offsets = Vec::with_capacity(n_entries + 1);
            expected_offsets.push(0u32);
            for e in 0..n_entries {
                // Choose odd total token count on odd n_entries (3 tokens each -> odd total).
                for k in 0..3 {
                    let code = (e * 7 + k * 53) % phrase_refs.len();
                    codes.push(code);
                    expected_data.extend_from_slice(phrase_refs[code]);
                }
                tok_offsets.push(narrow(codes.len()));
                expected_offsets.push(narrow(expected_data.len()));
            }
            assert_eq!(codes.len() & 1, 1, "test requires odd U12 token count");
            let stream = pack_tokens(SymbolWidth::U12, &codes);
            let mut sf_wire = Vec::new();
            write_symbol_flat_anchors(&tok_offsets, &stream, &mut sf_wire);
            let view = AnchorView::validate(
                AnchorEncoding::SymbolFlat,
                &sf_wire,
                Some((&u12_wire, &u12_table)),
                false,
                true,
            )
            .expect("validate odd U12 SymbolFlat");
            let mut mat_data = Vec::new();
            let mut mat_offsets = Vec::new();
            view.materialize_all(&mut mat_data, &mut mat_offsets);
            assert_eq!(mat_data, expected_data);
            assert_eq!(mat_offsets, expected_offsets);
        }
    }

    #[test]
    fn validate_untrusted_all_ascii_unused_and_used_non_ascii_phrases() {
        for width in [SymbolWidth::U8, SymbolWidth::U12] {
            // Table with all-ASCII phrases -> accepted.
            let (ascii_table, ascii_wire) = build_custom_symbol_table(width, &[b"abc", b"def"]);
            let codes = [0usize, 1, 0];
            let stream = pack_tokens(width, &codes);
            let mut sf_wire = Vec::new();
            write_symbol_flat_anchors(&[0, 1, 3], &stream, &mut sf_wire);
            assert!(
                AnchorView::validate(
                    AnchorEncoding::SymbolFlat,
                    &sf_wire,
                    Some((&ascii_wire, &ascii_table)),
                    false,
                    true,
                )
                .is_ok()
            );

            // Table with an UNUSED non-ASCII phrase (code 2) when all referenced tokens are ASCII -> accepted!
            let (mixed_table, mixed_wire) =
                build_custom_symbol_table(width, &[b"abc", b"def", &[0xC3, 0xA9]]);
            assert!(!mixed_table.all_phrases_ascii());
            assert!(
                AnchorView::validate(
                    AnchorEncoding::SymbolFlat,
                    &sf_wire,
                    Some((&mixed_wire, &mixed_table)),
                    false,
                    true,
                )
                .is_ok()
            );

            // Table with a USED non-ASCII phrase (code 2) when check_ascii is true -> rejected!
            let used_codes = [0usize, 2, 1];
            let used_stream = pack_tokens(width, &used_codes);
            let mut used_sf_wire = Vec::new();
            write_symbol_flat_anchors(&[0, 1, 3], &used_stream, &mut used_sf_wire);
            assert!(matches!(
                AnchorView::validate(
                    AnchorEncoding::SymbolFlat,
                    &used_sf_wire,
                    Some((&mixed_wire, &mixed_table)),
                    false,
                    true,
                ),
                Err(FrseError::CorruptBlock { .. })
            ));
            // Same stream accepted when check_ascii is false.
            assert!(
                AnchorView::validate(
                    AnchorEncoding::SymbolFlat,
                    &used_sf_wire,
                    Some((&mixed_wire, &mixed_table)),
                    false,
                    false,
                )
                .is_ok()
            );
        }
    }

    fn assert_corrupt_fc_symbol16_header_rejected(
        wire: &[u8],
        sym_table_wire: &[u8],
        sym_table: &SymbolTable,
    ) {
        // Truncated header (< 24 bytes) rejected.
        assert!(matches!(
            AnchorView::validate(
                AnchorEncoding::FrontCodedSymbol16,
                &wire[..FC_SYM16_HEADER_BYTES - 1],
                Some((sym_table_wire, sym_table)),
                true,
                true,
            ),
            Err(FrseError::Truncated { .. })
        ));

        // Corrupt total_materialized_bytes (bytes 4..8) rejected.
        let mut bad_mat = wire.to_vec();
        let orig_mat = u32::from_le_bytes([bad_mat[4], bad_mat[5], bad_mat[6], bad_mat[7]]);
        bad_mat[4..8].copy_from_slice(&(orig_mat + 1).to_le_bytes());
        assert!(matches!(
            AnchorView::validate(
                AnchorEncoding::FrontCodedSymbol16,
                &bad_mat,
                Some((sym_table_wire, sym_table)),
                true,
                true,
            ),
            Err(FrseError::CorruptBlock { .. })
        ));

        // Corrupt each of quarter_fc_bytes[0..4] (bytes 8..24) rejected.
        for q in 0..4usize {
            let mut bad_q = wire.to_vec();
            let off = 8 + q * 4;
            let orig =
                u32::from_le_bytes([bad_q[off], bad_q[off + 1], bad_q[off + 2], bad_q[off + 3]]);
            bad_q[off..off + 4].copy_from_slice(&(orig + 1).to_le_bytes());
            assert!(matches!(
                AnchorView::validate(
                    AnchorEncoding::FrontCodedSymbol16,
                    &bad_q,
                    Some((sym_table_wire, sym_table)),
                    true,
                    true,
                ),
                Err(FrseError::CorruptBlock { .. })
            ));
        }
    }

    #[test]
    fn untrusted_rejects_corrupt_front_coded_symbol16_header_and_decode_group() {
        let cfg = CodecConfig::default();
        let empty: &[&[u8]] = &[];

        for n_entries in [25usize, 73usize] {
            let owned: Vec<String> = (0..n_entries)
                .map(|i| format!("https://example.com/v1/resource/{i:04}/item?tag=alpha&k={i}"))
                .collect();
            let entries: Vec<&[u8]> = owned.iter().map(String::as_bytes).collect();
            let (offsets, data) = offsets_from_slices(&entries);
            let (fc_offsets, fc_payload) = build_front_coded16_groups(&offsets, &data);

            let fc_rows = FlatRows::new_at(&fc_payload, &fc_offsets, None, 0).expect("fc_rows");
            let mut scratch = crate::codecs::symbol::EncodeScratch::default();
            let (fc_table, fc_enc) = select_symbol_table(&fc_rows, &empty, &cfg, &mut scratch);
            let mut fc_tok_offsets = Vec::new();
            let mut fc_sym_stream = Vec::new();
            fc_enc.encode_rows_uniform(
                &fc_rows,
                scratch.short2_mut(),
                &mut fc_tok_offsets,
                &mut fc_sym_stream,
            );
            let mut fc_sym_table_wire = Vec::new();
            fc_table.write_wire(&mut fc_sym_table_wire);

            let mut wire = Vec::new();
            write_front_coded_symbol16_anchors(
                narrow(entries.len()),
                narrow(data.len()),
                &fc_offsets,
                &fc_tok_offsets,
                &fc_sym_stream,
                &mut wire,
            );

            // Valid wire passes and decode_group matches every group.
            let view = AnchorView::validate(
                AnchorEncoding::FrontCodedSymbol16,
                &wire,
                Some((&fc_sym_table_wire, &fc_table)),
                true,
                true,
            )
            .expect("valid FrontCodedSymbol16");
            assert_eq!(view.group_size(), 16);
            let n_groups = n_entries.div_ceil(16);
            assert_eq!(view.group_count() as usize, n_groups);

            let mut g_data = Vec::new();
            let mut g_offsets = Vec::new();
            for g in 0..n_groups {
                view.decode_group(narrow(g), &mut g_data, &mut g_offsets)
                    .expect("decode_group");
                let start_id = g * 16;
                let end_id = (start_id + 16).min(n_entries);
                assert_eq!(g_offsets.len(), (end_id - start_id) + 1);
                assert_eq!(g_offsets[0], 0);
                for (lane, id) in (start_id..end_id).enumerate() {
                    let s = g_offsets[lane] as usize;
                    let e = g_offsets[lane + 1] as usize;
                    assert_eq!(&g_data[s..e], entries[id]);
                }
            }
            assert!(matches!(
                view.decode_group(narrow(n_groups), &mut g_data, &mut g_offsets),
                Err(FrseError::IdOutOfBounds { .. })
            ));

            assert_corrupt_fc_symbol16_header_rejected(&wire, &fc_sym_table_wire, &fc_table);
        }
    }
}
