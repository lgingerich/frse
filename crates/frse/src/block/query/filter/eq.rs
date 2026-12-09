//! Equality, inequality, and set membership filters (`=`, `!=`, `IN`).

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::OnceLock;

use super::whole_dictionary::{
    broadcast_whole_dictionary_hits, filter_eq_whole_dictionary,
    filter_in_whole_dictionary_binary_search,
};
use super::{PrefixFramed, patch_filter_exceptions};
use crate::block::query::{STACK_ROW_CAPACITY, STACK_ROW_LEN_MAX};
use crate::block::{
    AnchorTable, BlockData, FrseBlock, PackedResidual, PrefixIndex, RadixResidual, ResidualData,
    ResidualMode, SkeletonResidual, Sorted, raw_row_span, row_len, skeleton_row_span,
};
use crate::codecs::mini_block::MiniBlockIds;
use crate::codecs::radix::PackedAlphabet;
use crate::codecs::symbol::{
    NeedleHeads, SymbolStream, TokenVerdicts, VERDICT_SCRATCH, Verdict, scan_symbol_verdicts,
    symbol_early_exit_eq, symbol_early_exit_eq_ignore_ascii_case,
};
use crate::config::DECODE_BUFFER_PADDING;
use crate::errors::RowError;
use crate::util::bitmap::{ActiveRows, set_bit};
use crate::util::bytes::{FastBuildHasher, ascii_starts_with_ignore_case, lcp_len};
use crate::util::scratch::{with_query_scratch, with_scratch};
use crate::util::{narrow, u64_to_usize};

/// Maximum needle count for linear `IN` membership probing before building a `HashSet`.
const LINEAR_IN_NEEDLES_MAX: usize = 8;
/// Maximum needle count for packing `IN` needles into a `Direct + Radix` alphabet/skeleton
/// instead of decoding the block.
const PACKED_RADIX_IN_NEEDLES_MAX: usize = 256;

/// Membership lookup for an `IN` list: linear scan for tiny lists (zero heap allocation) and a
/// fast non-cryptographic `HashSet` above that.
#[derive(Debug, Clone)]
enum NeedleLookup<'a> {
    Linear(&'a [&'a [u8]]),
    Hash(HashSet<&'a [u8], FastBuildHasher>),
}

impl<'a> NeedleLookup<'a> {
    fn new(needles: &'a [&'a [u8]]) -> Self {
        if needles.len() <= LINEAR_IN_NEEDLES_MAX {
            Self::Linear(needles)
        } else {
            let mut set =
                HashSet::with_capacity_and_hasher(needles.len(), FastBuildHasher::default());
            set.extend(needles.iter().copied());
            Self::Hash(set)
        }
    }

    #[inline]
    fn contains(&self, value: &[u8]) -> bool {
        match self {
            Self::Linear(slice) => slice.contains(&value),
            Self::Hash(set) => set.contains(value),
        }
    }
}

/// Length filter for an `IN` needle set: an exact 256-bit mask for lengths `< 256` plus a
/// `len_min..=len_max` range for longer rows, rejecting impossible lengths before decoding or
/// hashing.
#[derive(Debug, Clone, Copy)]
struct NeedleLenBounds {
    len_min: u64,
    len_max: u64,
    /// Bit `len` is set iff the needle set contains a needle of length `len` (`len < 256`).
    len_mask: [u64; 4],
}

impl NeedleLenBounds {
    const fn empty() -> Self {
        Self {
            len_min: u64::MAX,
            len_max: 0,
            len_mask: [0u64; 4],
        }
    }

    #[inline]
    fn insert_len(&mut self, len: usize) {
        if len < 256 {
            self.len_mask[len >> 6] |= 1u64 << (len & 63);
        }
        let needle_len = narrow(len);
        self.len_min = self.len_min.min(needle_len);
        self.len_max = self.len_max.max(needle_len);
    }

    fn new(needles: &[&[u8]]) -> Self {
        let mut bounds = Self::empty();
        for &needle in needles {
            bounds.insert_len(needle.len());
        }
        if !needles.is_empty() {
            assert!(
                bounds.len_min <= bounds.len_max,
                "a non-empty set's shortest needle is no longer than its longest"
            );
        }
        bounds
    }

    #[inline(always)]
    fn has_empty(self) -> bool {
        (self.len_mask[0] & 1) != 0
    }

    #[inline(always)]
    fn contains_len(self, len: usize) -> bool {
        if len < 256 {
            (self.len_mask[len >> 6] >> (len & 63)) & 1 != 0
        } else {
            len >= u64_to_usize(self.len_min) && len <= u64_to_usize(self.len_max)
        }
    }
}

/// Strided 64-row sample estimating whether at least 25% of rows survive per-row prefilters, in
/// which case L1-batched SIMD range decoding beats scalar per-row decoding.
#[inline]
fn sample_favors_batched_decode(row_count: usize, mut survives: impl FnMut(usize) -> bool) -> bool {
    const SAMPLE_ROWS: usize = 64;
    if row_count < SAMPLE_ROWS {
        return false;
    }
    // Odd step avoids aliasing power-of-2 row periods while keeping `(SAMPLE_ROWS - 1) * step < row_count`.
    let step = (row_count / SAMPLE_ROWS).saturating_sub(1) | 1;
    let mut survived = 0usize;
    let mut row_index = 0usize;
    for _ in 0..SAMPLE_ROWS {
        if survives(row_index) {
            survived += 1;
        }
        row_index += step;
    }
    survived * 4 >= SAMPLE_ROWS
}

/// A prepared `IN` list for [`BlockFilter::in_set`](crate::BlockFilter::in_set), built once per
/// query and reused for every block it filters.
///
/// [`BlockFilter::in_values`](crate::BlockFilter::in_values) prepares its needles on every call:
/// on small blocks with long lists that preparation (a sorted copy or a hash set of the needles,
/// and the needle heads that symbol-compressed blocks reject rows with) can cost more than the
/// filter itself. Build an `InSet` once and pass it to
/// [`BlockFilter::in_set`](crate::BlockFilter::in_set) for each block instead; the result is
/// identical. The set borrows the needles, and it is `Send + Sync`, so one set can serve blocks
/// filtered on several threads.
///
/// # Example
///
/// ```
/// use frse::{FrseCodec, InSet};
///
/// let codec = FrseCodec::default();
/// let blocks = [
///     codec.encode(&[b"apple".as_slice(), b"kiwi", b"pear"])?,
///     codec.encode(&[b"plum".as_slice(), b"kiwi", b"fig"])?,
/// ];
/// let needles: [&[u8]; 2] = [b"kiwi", b"fig"];
/// let in_set = InSet::new(&needles);
///
/// let mut bitmap = Vec::new();
/// blocks[0].filter().in_set(&in_set, &mut bitmap)?;
/// assert_eq!(bitmap, [0b010]);
/// blocks[1].filter().in_set(&in_set, &mut bitmap)?;
/// assert_eq!(bitmap, [0b110]);
/// # Ok::<(), frse::CodecError>(())
/// ```
#[derive(Debug, Clone)]
pub struct InSet<'a> {
    needles: &'a [&'a [u8]],
    lookup: NeedleLookup<'a>,
    len_bounds: NeedleLenBounds,
    /// The needle heads `Symbol` blocks reject rows with, built on the first such block (a cache:
    /// it changes speed, not results).
    symbol_heads: OnceLock<NeedleHeads>,
    /// Lexicographically sorted, deduplicated needles for `O(A log K)` `PrefixDictionary` anchor
    /// pruning, built lazily on the first such block with `needles.len() > LINEAR_IN_NEEDLES_MAX`.
    sorted_needles: OnceLock<Box<[&'a [u8]]>>,
}

impl<'a> InSet<'a> {
    /// Prepare `needles` for [`BlockFilter::in_set`](crate::BlockFilter::in_set). Duplicate
    /// needles are allowed and change nothing.
    #[must_use]
    pub fn new(needles: &'a [&'a [u8]]) -> Self {
        Self {
            needles,
            lookup: NeedleLookup::new(needles),
            len_bounds: NeedleLenBounds::new(needles),
            symbol_heads: OnceLock::new(),
            sorted_needles: OnceLock::new(),
        }
    }

    /// The needles this set was built from, in the order given.
    #[must_use]
    pub fn needles(&self) -> &'a [&'a [u8]] {
        self.needles
    }

    fn symbol_heads(&self) -> &NeedleHeads {
        self.symbol_heads
            .get_or_init(|| NeedleHeads::new(self.needles))
    }

    fn sorted_needles(&self) -> &[&'a [u8]] {
        self.sorted_needles.get_or_init(|| {
            let mut sorted: Vec<&'a [u8]> = self.needles.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            sorted.into_boxed_slice()
        })
    }
}

impl FrseBlock {
    /// Vectorized compressed-domain equality filter (`row == needle`) with optional selection-mask
    /// pushdown `selection_mask` and SQL `NULL` exclusion.
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words.
    pub(in crate::block) fn filter_eq_impl(
        &self,
        needle: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        let Some(active_rows) = self.begin_filter(selection_mask, output_bitmap)? else {
            return Ok(());
        };
        if let Some((value_min, value_max)) = self.cached_zone_map_bounds()
            && (needle < value_min || needle > value_max)
        {
            return Ok(());
        }
        let (prefix, row_out_offsets, residuals) = match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                filter_eq_whole_dictionary(anchors, ids, needle, active_rows, output_bitmap);
                return Ok(());
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => (prefix, row_out_offsets, residuals),
        };
        match prefix {
            Some(prefix_frame) => {
                self.filter_eq_prefix::<false>(
                    PrefixFramed {
                        prefix: prefix_frame,
                        row_out_offsets,
                        residuals,
                    },
                    needle,
                    active_rows,
                    output_bitmap,
                );
            }
            None => {
                self.filter_eq_direct(
                    row_out_offsets,
                    residuals,
                    needle,
                    active_rows,
                    output_bitmap,
                );
            }
        }
        Ok(())
    }

    pub(super) fn filter_eq_prefix<const IGNORE_ASCII_CASE: bool>(
        &self,
        framed: PrefixFramed<'_>,
        needle: &[u8],
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        match &framed.prefix.index {
            PrefixIndex::Dictionary { row_anchors } => {
                self.filter_eq_prefix_dictionary::<IGNORE_ASCII_CASE>(
                    framed,
                    row_anchors,
                    needle,
                    active_rows,
                    output_bitmap,
                );
            }
            PrefixIndex::Stride8 { prefix_lens } => {
                self.filter_eq_stride8::<IGNORE_ASCII_CASE>(
                    framed,
                    prefix_lens,
                    needle,
                    active_rows,
                    output_bitmap,
                );
            }
        }
    }

    pub(super) fn filter_eq_stride8<const IGNORE_ASCII_CASE: bool>(
        &self,
        framed: PrefixFramed<'_>,
        prefix_lens: &[u16],
        needle: &[u8],
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        let PrefixFramed {
            prefix: prefix_frame,
            row_out_offsets,
            residuals,
        } = framed;
        super::scan_stride8_groups(
            prefix_frame,
            prefix_lens,
            active_rows,
            output_bitmap,
            |anchor_slice| {
                if IGNORE_ASCII_CASE {
                    anchor_slice
                        .iter()
                        .zip(needle.iter())
                        .take_while(|&(a, b)| a.eq_ignore_ascii_case(b))
                        .count()
                } else {
                    lcp_len(anchor_slice, needle)
                }
            },
            |&mut anchor_lcp, row_index, prefix_len| {
                row_len(row_out_offsets, row_index) == needle.len()
                    && prefix_len <= anchor_lcp
                    && self.residual_eq_inner::<IGNORE_ASCII_CASE>(
                        residuals,
                        row_out_offsets,
                        row_index,
                        &needle[prefix_len..],
                    )
            },
        );
    }

    pub(super) fn filter_eq_prefix_dictionary<const IGNORE_ASCII_CASE: bool>(
        &self,
        framed: PrefixFramed<'_>,
        row_anchors: &[u8],
        needle: &[u8],
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        let PrefixFramed {
            prefix: prefix_frame,
            row_out_offsets,
            residuals,
        } = framed;
        let anchors = &prefix_frame.anchors;
        let no_residuals = self.residual_mode() == ResidualMode::Empty;
        let mut anchor_verdicts = [Verdict::Reject; 256];
        assert!(
            anchors.count() <= anchor_verdicts.len(),
            "a PrefixDictionary row stores its anchor id in one byte"
        );
        let mut any_possible = false;
        for (anchor_index, slot) in anchor_verdicts.iter_mut().take(anchors.count()).enumerate() {
            let anchor_slice = anchors.slice(anchor_index);
            let anchor_matches = if IGNORE_ASCII_CASE {
                ascii_starts_with_ignore_case(needle, anchor_slice)
            } else {
                needle.starts_with(anchor_slice)
            };
            *slot = if !anchor_matches {
                Verdict::Reject
            } else if anchor_slice.len() == needle.len() {
                any_possible = true;
                Verdict::Accept
            } else if no_residuals {
                Verdict::Reject
            } else {
                any_possible = true;
                Verdict::Undecided
            };
        }
        if !any_possible {
            return;
        }
        active_rows.filter_into(output_bitmap, |row_index| {
            let anchor_id = usize::from(row_anchors[row_index]);
            match anchor_verdicts[anchor_id] {
                Verdict::Reject => false,
                Verdict::Accept => row_len(row_out_offsets, row_index) == needle.len(),
                Verdict::Undecided => {
                    row_len(row_out_offsets, row_index) == needle.len()
                        && self.residual_eq_inner::<IGNORE_ASCII_CASE>(
                            residuals,
                            row_out_offsets,
                            row_index,
                            &needle[anchors.len_of(anchor_id)..],
                        )
                }
            }
        });
    }

    /// Compressed-domain `Direct` equality fast paths covering every [`ResidualData`] variant.
    fn filter_eq_direct(
        &self,
        row_out_offsets: &[u32],
        residuals: &ResidualData,
        needle: &[u8],
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        match residuals {
            ResidualData::Empty => {
                if needle.is_empty() {
                    active_rows.fill(output_bitmap);
                }
            }
            ResidualData::Raw {
                byte_offsets,
                payload,
            } => {
                let offsets = byte_offsets.as_deref();
                let needle_len = needle.len();
                active_rows.filter_into(output_bitmap, |row_index| {
                    let (start, end) = raw_row_span(offsets, row_out_offsets, row_index);
                    end - start == needle_len && &payload[start..end] == needle
                });
            }
            ResidualData::Symbol {
                symbol_table,
                token_offsets,
                payload,
            } => {
                filter_eq_direct_symbol::<false>(
                    SymbolStream::new(symbol_table, token_offsets, payload),
                    row_out_offsets,
                    needle,
                    active_rows,
                    output_bitmap,
                );
            }
            ResidualData::Radix(RadixResidual::SkeletonNibble16(residual)) => {
                filter_eq_direct_skeleton(residual, needle, active_rows, output_bitmap);
            }
            ResidualData::Radix(RadixResidual::Nibble16(residual)) => {
                filter_eq_direct_packed(
                    row_out_offsets,
                    residual,
                    needle,
                    active_rows,
                    output_bitmap,
                );
            }
            ResidualData::Radix(RadixResidual::Radix64(residual)) => {
                filter_eq_direct_packed(
                    row_out_offsets,
                    residual,
                    needle,
                    active_rows,
                    output_bitmap,
                );
            }
        }
    }

    /// Vectorized compressed-domain inequality filter (`row != needle`) with SQL three-valued
    /// `NULL` semantics (`NULL != needle` evaluates to `false`).
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words.
    pub(in crate::block) fn filter_ne_impl(
        &self,
        needle: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        if needle.is_empty()
            && let BlockData::WholeDictionary { anchors, .. } = &self.data
            && !anchors.first_anchor_is_empty()
        {
            if let Some(active_rows) = self.begin_filter(selection_mask, output_bitmap)? {
                active_rows.fill(output_bitmap);
            }
            return Ok(());
        }
        let active_rows = self.active_rows(selection_mask)?;
        self.filter_eq_impl(needle, selection_mask, output_bitmap)?;
        active_rows.invert_within(output_bitmap);
        Ok(())
    }

    /// Vectorized compressed-domain set-membership filter (`row IN needles`) with optional
    /// selection-mask pushdown `selection_mask` and SQL `NULL` exclusion.
    ///
    /// Prepares `needles` on every call; to filter many blocks with one list, build an [`InSet`]
    /// once and call [`Self::filter_in_set`] instead (same result).
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words.
    pub(in crate::block) fn filter_in_impl(
        &self,
        needles: &[&[u8]],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        self.filter_in_set_impl(&InSet::new(needles), selection_mask, output_bitmap)
    }

    /// [`Self::filter_in`] with needles prepared once by [`InSet::new`], for filtering many
    /// blocks with the same list.
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words.
    pub(in crate::block) fn filter_in_set_impl(
        &self,
        in_set: &InSet<'_>,
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        let Some(active_rows) = self.begin_filter(selection_mask, output_bitmap)? else {
            return Ok(());
        };
        let needles = in_set.needles;
        if needles.is_empty() {
            return Ok(());
        }
        if needles.len() == 1 {
            return self.filter_eq_impl(needles[0], selection_mask, output_bitmap);
        }
        let (prefix, row_out_offsets, residuals) = match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                filter_in_whole_dictionary(anchors.get(), ids, in_set, active_rows, output_bitmap);
                return Ok(());
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => (prefix.as_ref(), row_out_offsets, residuals),
        };
        self.filter_in_framed(
            (prefix, row_out_offsets, residuals),
            in_set,
            active_rows,
            output_bitmap,
        );
        Ok(())
    }

    fn filter_in_framed(
        &self,
        (prefix, row_out_offsets, residuals): (
            Option<&crate::block::PrefixFrame>,
            &[u32],
            &ResidualData,
        ),
        in_set: &InSet<'_>,
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        if prefix.is_none() {
            match residuals {
                ResidualData::Empty => {
                    if in_set.len_bounds.has_empty() {
                        active_rows.fill(output_bitmap);
                    }
                    return;
                }
                ResidualData::Symbol {
                    symbol_table,
                    token_offsets,
                    payload,
                } => {
                    self.filter_in_direct_symbol(
                        SymbolStream::new(symbol_table, token_offsets, payload),
                        row_out_offsets,
                        in_set,
                        active_rows,
                        output_bitmap,
                    );
                    return;
                }
                ResidualData::Raw {
                    byte_offsets,
                    payload,
                } => {
                    filter_in_direct_raw(
                        RawRows {
                            byte_offsets: byte_offsets.as_deref(),
                            row_out_offsets,
                            payload,
                        },
                        in_set,
                        active_rows,
                        output_bitmap,
                    );
                    return;
                }
                ResidualData::Radix(radix) => {
                    if filter_in_direct_radix(
                        radix,
                        row_out_offsets,
                        in_set,
                        active_rows,
                        output_bitmap,
                    ) {
                        return;
                    }
                }
            }
        }
        if let Some(prefix_frame) = prefix
            && let PrefixIndex::Dictionary { row_anchors } = &prefix_frame.index
            && !(active_rows.is_masked()
                && active_rows
                    .count_ones_up_to(prefix_frame.anchors.count() / 2)
                    .is_some())
        {
            self.filter_in_prefix_dictionary(
                (prefix_frame, row_anchors),
                row_out_offsets,
                in_set,
                active_rows,
                output_bitmap,
            );
            return;
        }
        self.filter_in_decoded(row_out_offsets, in_set, active_rows, output_bitmap);
    }

    /// `PrefixDictionary` `IN` prefilter: rejects anchors that are not a prefix of any needle
    /// (`O(A log K)` via sorted needles for `K > LINEAR_IN_NEEDLES_MAX`) and dispatches surviving
    /// rows to L1-batched SIMD decoding when dense or per-row decoding when heavily pruned.
    fn filter_in_prefix_dictionary(
        &self,
        (prefix_frame, row_anchors): (&crate::block::PrefixFrame, &[u8]),
        row_out_offsets: &[u32],
        in_set: &InSet<'_>,
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        let anchors = &prefix_frame.anchors;
        let anchor_count = anchors.count();
        let mut anchor_possible = [false; 256];
        let mut any_possible = false;
        let mut all_possible = true;
        if in_set.needles.len() <= LINEAR_IN_NEEDLES_MAX {
            for (anchor_index, slot) in anchor_possible.iter_mut().take(anchor_count).enumerate() {
                let anchor_slice = anchors.slice(anchor_index);
                let possible = in_set.needles.iter().any(|&n| n.starts_with(anchor_slice));
                *slot = possible;
                any_possible |= possible;
                all_possible &= possible;
            }
        } else {
            let sorted = in_set.sorted_needles();
            for (anchor_index, slot) in anchor_possible.iter_mut().take(anchor_count).enumerate() {
                let anchor_slice = anchors.slice(anchor_index);
                let pos = sorted.partition_point(|&n| n < anchor_slice);
                let possible = sorted
                    .get(pos)
                    .is_some_and(|&n| n.starts_with(anchor_slice));
                *slot = possible;
                any_possible |= possible;
                all_possible &= possible;
            }
        }
        if !any_possible {
            return;
        }
        if all_possible {
            self.filter_in_decoded(row_out_offsets, in_set, active_rows, output_bitmap);
            return;
        }
        let len_bounds = in_set.len_bounds;
        let has_empty = len_bounds.has_empty();
        if sample_favors_batched_decode(active_rows.row_count(), |row_index| {
            anchor_possible[usize::from(row_anchors[row_index])]
                && len_bounds.contains_len(row_len(row_out_offsets, row_index))
        }) && self.try_filter_framed_batched(
            row_out_offsets,
            active_rows,
            output_bitmap,
            |row_index, decoded| {
                anchor_possible[usize::from(row_anchors[row_index])]
                    && len_bounds.contains_len(decoded.len())
                    && if decoded.is_empty() {
                        has_empty
                    } else {
                        in_set.lookup.contains(decoded)
                    }
            },
        ) {
            return;
        }
        active_rows.filter_into(output_bitmap, |row_index| {
            if !anchor_possible[usize::from(row_anchors[row_index])] {
                return false;
            }
            let row_byte_len = row_len(row_out_offsets, row_index);
            if !len_bounds.contains_len(row_byte_len) {
                return false;
            }
            if row_byte_len == 0 {
                return has_empty;
            }
            self.with_decoded_valid_row(row_index, |decoded| in_set.lookup.contains(decoded))
        });
    }

    /// `IN` over decoded rows: uses L1-batched SIMD range decoding when dense, and per-row
    /// decoding with length pre-filtering when sparse.
    fn filter_in_decoded(
        &self,
        row_out_offsets: &[u32],
        in_set: &InSet<'_>,
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        let len_bounds = in_set.len_bounds;
        let has_empty = len_bounds.has_empty();
        self.filter_framed_rows(
            row_out_offsets,
            active_rows,
            output_bitmap,
            |len| len_bounds.contains_len(len),
            |decoded| {
                if decoded.is_empty() {
                    has_empty
                } else {
                    in_set.lookup.contains(decoded)
                }
            },
        );
    }

    fn filter_in_direct_symbol(
        &self,
        stream: SymbolStream<'_>,
        row_out_offsets: &[u32],
        in_set: &InSet<'_>,
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        let SymbolStream {
            symbol_table,
            token_offsets,
            payload,
        } = stream;
        let len_bounds = in_set.len_bounds;
        let has_empty = len_bounds.has_empty();
        let heads = in_set.symbol_heads();
        let use_batched = with_scratch(&VERDICT_SCRATCH, |verdict_buffer| {
            let verdicts = symbol_table.build_in_verdicts(heads, verdict_buffer);
            if !has_empty && symbol_table.all_verdicts_rejected(verdicts) {
                return false;
            }
            let row_count = active_rows.row_count();
            let dense_active = !active_rows.is_masked()
                || active_rows
                    .count_ones_up_to(row_count.saturating_sub(1) / 4)
                    .is_none();
            if dense_active
                && sample_favors_batched_decode(row_count, |row_index| {
                    let len = row_len(row_out_offsets, row_index);
                    if len == 0 {
                        return has_empty;
                    }
                    if !len_bounds.contains_len(len) {
                        return false;
                    }
                    let first_token = token_offsets[row_index] as usize;
                    verdicts[symbol_table.token_at(payload, first_token)] != Verdict::Reject
                })
            {
                return true;
            }
            scan_direct_symbol_in_verdicts(
                stream,
                row_out_offsets,
                verdicts,
                in_set,
                active_rows,
                output_bitmap,
            );
            false
        });
        if use_batched {
            self.filter_in_decoded(row_out_offsets, in_set, active_rows, output_bitmap);
        }
    }
}

/// `Direct` `Nibble16` / `Radix64` equality: packs the needle into the block's alphabet (exiting
/// early if a byte is outside it) and compares packed bytes.
///
/// Out of line so the thread-local scratch access stays out of `filter_eq`: inlined, it cost the
/// `PrefixDictionary` equality loop there 4% (7_Utf8Multibyte, 1 MiB blocks).
#[inline(never)]
fn filter_eq_direct_packed<A: PackedAlphabet>(
    row_out_offsets: &[u32],
    residual: &PackedResidual<A>,
    needle: &[u8],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let PackedResidual {
        alphabet,
        byte_offsets,
        payload,
        exceptions,
    } = residual;
    let payload = payload.as_slice();
    let byte_offsets = byte_offsets.as_slice();
    let exceptions = exceptions.as_deref();
    with_query_scratch(
        |scratch| &scratch.packed_needle,
        |packed_needle| {
            packed_needle.clear();
            if !alphabet.try_pack_needle(needle, packed_needle) {
                return;
            }
            if needle.is_empty() {
                active_rows.for_each(|row_index| {
                    if row_len(row_out_offsets, row_index) == 0 {
                        set_bit(output_bitmap, row_index);
                    }
                });
            } else {
                active_rows.for_each(|row_index| {
                    let (payload_start, payload_end) = (
                        byte_offsets[row_index] as usize,
                        byte_offsets[row_index + 1] as usize,
                    );
                    // Deliberate short-circuit: the length rejects most rows, and an empty span (a
                    // NULL or exception row) is skipped before the byte compare.
                    if row_len(row_out_offsets, row_index) == needle.len()
                        && payload_start < payload_end
                        && payload[payload_start..payload_end] == **packed_needle
                    {
                        set_bit(output_bitmap, row_index);
                    }
                });
            }
        },
    );
    patch_filter_exceptions(exceptions, active_rows, output_bitmap, |raw| raw == needle);
}

/// Out-of-line long-row (`> STACK_ROW_LEN_MAX`) fallback for `filter_in_direct_symbol` so TLS
/// scratch access never pollutes the hot short-row loop.
#[cold]
#[inline(never)]
fn filter_in_direct_symbol_long(
    symbol_table: &crate::codecs::symbol::SymbolTable,
    payload: &[u8],
    tokens: std::ops::Range<usize>,
    row_byte_len: usize,
    lookup: &NeedleLookup<'_>,
) -> bool {
    with_query_scratch(
        |scratch| &scratch.row,
        |heap_buffer| {
            // Cannot overflow: a `u32` row length plus padding (`config.rs` const assert).
            let needed_capacity = row_byte_len + DECODE_BUFFER_PADDING as usize;
            if heap_buffer.len() < needed_capacity {
                heap_buffer.resize(needed_capacity, 0);
            }
            let decoded_len =
                symbol_table.decode_random_access_tokens::<false>(payload, tokens, heap_buffer);
            lookup.contains(&heap_buffer[..decoded_len])
        },
    )
}

/// `WholeDictionary` `IN`: binary-search `AnchorTable<Sorted>` in `O(K log D)` when the needle
/// set is small relative to the dictionary, otherwise scan anchors once and broadcast hits.
fn filter_in_whole_dictionary(
    anchors: &AnchorTable<Sorted>,
    ids: &MiniBlockIds,
    in_set: &InSet<'_>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let needle_count = in_set.needles.len();
    let anchor_count = anchors.count();
    let use_binary_search = if needle_count <= 64 {
        anchor_count > needle_count * 4
    } else {
        anchor_count > 0
            && needle_count.saturating_mul(anchor_count.ilog2() as usize + 1) < anchor_count
    };
    if use_binary_search {
        if active_rows.is_masked() && active_rows.count_ones_up_to(needle_count).is_some() {
            active_rows.filter_into(output_bitmap, |row_index| {
                in_set
                    .lookup
                    .contains(anchors.slice(ids.get(row_index) as usize))
            });
            return;
        }
        filter_in_whole_dictionary_binary_search(
            anchors,
            ids,
            in_set.needles,
            active_rows,
            output_bitmap,
        );
        return;
    }
    let lookup = &in_set.lookup;
    // The linear tier probes its list directly: matching on the tier inside the per-anchor
    // predicate cost tiny lists ~8% on 4 KiB blocks.
    if let NeedleLookup::Linear(list) = lookup {
        broadcast_whole_dictionary_hits(anchors, ids, active_rows, output_bitmap, |anchor| {
            list.contains(&anchor)
        });
    } else {
        broadcast_whole_dictionary_hits(anchors, ids, active_rows, output_bitmap, |anchor| {
            lookup.contains(anchor)
        });
    }
}

/// The raw rows of a `Direct` `Raw` block: each row's payload span comes from `offsets`, or from
/// `row_out_offsets` when rows are stored back to back.
#[derive(Clone, Copy)]
struct RawRows<'a> {
    byte_offsets: Option<&'a [u32]>,
    row_out_offsets: &'a [u32],
    payload: &'a [u8],
}

/// `IN` over `Direct` `Raw` rows: rows whose length matches the needle set look their bytes up
/// in place.
fn filter_in_direct_raw(
    rows: RawRows<'_>,
    in_set: &InSet<'_>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let len_bounds = in_set.len_bounds;
    active_rows.for_each(|row_index| {
        let row_byte_len = row_len(rows.row_out_offsets, row_index);
        if len_bounds.contains_len(row_byte_len) {
            let (payload_start, payload_end) =
                raw_row_span(rows.byte_offsets, rows.row_out_offsets, row_index);
            if in_set
                .lookup
                .contains(&rows.payload[payload_start..payload_end])
            {
                set_bit(output_bitmap, row_index);
            }
        }
    });
}

/// Per-row `Direct + Symbol` `IN` verdict scan with a single hoisted stack buffer for undecided
/// rows.
fn scan_direct_symbol_in_verdicts(
    stream: SymbolStream<'_>,
    row_out_offsets: &[u32],
    verdicts: &[Verdict],
    in_set: &InSet<'_>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let SymbolStream {
        symbol_table,
        payload,
        ..
    } = stream;
    let len_bounds = in_set.len_bounds;
    let has_empty = len_bounds.has_empty();
    let lookup = &in_set.lookup;
    let current_row_len = Cell::new(0usize);
    let mut stack_buffer = [0u8; STACK_ROW_CAPACITY];
    scan_symbol_verdicts(
        stream,
        TokenVerdicts::first(verdicts),
        active_rows,
        output_bitmap,
        |row_index| {
            let row_byte_len = row_len(row_out_offsets, row_index);
            if row_byte_len == 0 {
                Some(has_empty)
            } else if len_bounds.contains_len(row_byte_len) {
                current_row_len.set(row_byte_len);
                None
            } else {
                Some(false)
            }
        },
        |tokens| {
            // Single-token fast path: compare the phrase slice directly without copying bytes.
            if tokens.end - tokens.start == 1 {
                let code = symbol_table.token_at(payload, tokens.start);
                return lookup.contains(symbol_table.phrase(code));
            }
            let row_byte_len = current_row_len.get();
            if row_byte_len <= STACK_ROW_LEN_MAX {
                let decoded_len = symbol_table.decode_random_access_tokens::<false>(
                    payload,
                    tokens,
                    &mut stack_buffer,
                );
                lookup.contains(&stack_buffer[..decoded_len])
            } else {
                filter_in_direct_symbol_long(symbol_table, payload, tokens, row_byte_len, lookup)
            }
        },
    );
}

/// `Direct + Radix` `IN` fast path: returns `true` if handled via block pruning or packed-needle
/// comparison without decoding, or `false` to fall back to decoded filtering.
fn filter_in_direct_radix(
    radix: &RadixResidual,
    row_out_offsets: &[u32],
    in_set: &InSet<'_>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) -> bool {
    if radix.exceptions().is_none()
        && !in_set
            .needles
            .iter()
            .any(|&n| radix.might_contain_needle(n))
    {
        return true;
    }
    let needle_count = in_set.needles.len();
    if needle_count > PACKED_RADIX_IN_NEEDLES_MAX
        || needle_count * 2 > active_rows.row_count()
        || (active_rows.is_masked() && active_rows.count_ones_up_to(needle_count).is_some())
    {
        return false;
    }
    match radix {
        RadixResidual::SkeletonNibble16(residual) => {
            filter_in_direct_skeleton(residual, in_set, active_rows, output_bitmap);
        }
        RadixResidual::Nibble16(residual) => {
            filter_in_direct_packed(
                row_out_offsets,
                residual,
                in_set,
                active_rows,
                output_bitmap,
            );
        }
        RadixResidual::Radix64(residual) => {
            filter_in_direct_packed(
                row_out_offsets,
                residual,
                in_set,
                active_rows,
                output_bitmap,
            );
        }
    }
    true
}

#[inline(always)]
fn scan_packed_radix_rows<A: PackedAlphabet>(
    row_out_offsets: &[u32],
    residual: &PackedResidual<A>,
    len_bounds: NeedleLenBounds,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
    mut contains_packed: impl FnMut(usize, &[u8]) -> bool,
) {
    let byte_offsets = residual.byte_offsets.as_slice();
    let payload = residual.payload.as_slice();
    active_rows.for_each(|row_index| {
        let raw_len = row_len(row_out_offsets, row_index);
        if !len_bounds.contains_len(raw_len) {
            return;
        }
        if raw_len == 0 {
            set_bit(output_bitmap, row_index);
            return;
        }
        let (start, end) = (
            byte_offsets[row_index] as usize,
            byte_offsets[row_index + 1] as usize,
        );
        if start < end && contains_packed(raw_len, &payload[start..end]) {
            set_bit(output_bitmap, row_index);
        }
    });
}

/// `Direct` `Nibble16` / `Radix64` `IN`: packs matching needles once into the block's alphabet
/// and probes packed row slices directly without decoding the block.
#[inline(never)]
fn filter_in_direct_packed<A: PackedAlphabet>(
    row_out_offsets: &[u32],
    residual: &PackedResidual<A>,
    in_set: &InSet<'_>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let has_empty = in_set.len_bounds.has_empty();
    with_query_scratch(
        |scratch| &scratch.packed_needle,
        |packed_buf| {
            packed_buf.clear();
            let mut spans: Vec<(usize, usize, usize)> = Vec::with_capacity(in_set.needles.len());
            let mut packed_len_bounds = NeedleLenBounds::empty();
            for &needle in in_set.needles {
                if needle.is_empty() {
                    continue;
                }
                let start = packed_buf.len();
                if residual.alphabet.try_pack_needle(needle, packed_buf) {
                    let raw_len = needle.len();
                    spans.push((raw_len, start, packed_buf.len()));
                    packed_len_bounds.insert_len(raw_len);
                }
            }
            if has_empty {
                packed_len_bounds.insert_len(0);
            }
            if spans.is_empty() {
                if has_empty {
                    active_rows.for_each(|row_index| {
                        if row_len(row_out_offsets, row_index) == 0 {
                            set_bit(output_bitmap, row_index);
                        }
                    });
                }
                return;
            }
            let packed_slice = packed_buf.as_slice();
            if spans.len() <= LINEAR_IN_NEEDLES_MAX {
                let needles: Vec<(usize, &[u8])> = spans
                    .iter()
                    .map(|&(raw_len, s, e)| (raw_len, &packed_slice[s..e]))
                    .collect();
                scan_packed_radix_rows(
                    row_out_offsets,
                    residual,
                    packed_len_bounds,
                    active_rows,
                    output_bitmap,
                    |raw_len, packed| needles.contains(&(raw_len, packed)),
                );
            } else {
                let mut packed_set: HashSet<(usize, &[u8]), FastBuildHasher> =
                    HashSet::with_capacity_and_hasher(spans.len(), FastBuildHasher::default());
                for &(raw_len, s, e) in &spans {
                    packed_set.insert((raw_len, &packed_slice[s..e]));
                }
                scan_packed_radix_rows(
                    row_out_offsets,
                    residual,
                    packed_len_bounds,
                    active_rows,
                    output_bitmap,
                    |raw_len, packed| packed_set.contains(&(raw_len, packed)),
                );
            }
        },
    );
    patch_filter_exceptions(
        residual.exceptions.as_deref(),
        active_rows,
        output_bitmap,
        |raw| in_set.lookup.contains(raw),
    );
}

/// `Direct` `SkeletonNibble16` `IN`: packs matching needles once into variable-position nibbles
/// and probes packed row slices directly without decoding the block.
#[inline(never)]
fn filter_in_direct_skeleton(
    residual: &SkeletonResidual,
    in_set: &InSet<'_>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let SkeletonResidual {
        alphabet,
        skeleton,
        byte_offsets,
        payload,
        exceptions,
    } = residual;
    let alphabet = &**alphabet;
    let skeleton = &**skeleton;
    let payload = payload.as_slice();
    let byte_offsets = byte_offsets.as_deref();
    let exceptions = exceptions.as_deref();
    let packed_variable_len = usize::from(skeleton.variable_len()).div_ceil(2);
    with_query_scratch(
        |scratch| &scratch.packed_needle,
        |packed_buf| {
            packed_buf.clear();
            let mut packed_count = 0usize;
            for &needle in in_set.needles {
                if skeleton.matches_row(needle, alphabet) {
                    skeleton.encode(needle, alphabet, packed_buf);
                    packed_count += 1;
                }
            }
            if packed_count == 0 {
                return;
            }
            assert_eq!(
                packed_buf.len(),
                packed_count * packed_variable_len,
                "every skeleton-matching needle packs to packed_variable_len bytes"
            );
            let packed_slice = packed_buf.as_slice();
            if packed_count <= LINEAR_IN_NEEDLES_MAX {
                active_rows.for_each(|row_index| {
                    let (start, end) =
                        skeleton_row_span(byte_offsets, packed_variable_len, row_index);
                    if start < end {
                        let row_packed = &payload[start..end];
                        if packed_slice
                            .chunks_exact(packed_variable_len)
                            .any(|needle| needle == row_packed)
                        {
                            set_bit(output_bitmap, row_index);
                        }
                    }
                });
            } else {
                let mut packed_set: HashSet<&[u8], FastBuildHasher> =
                    HashSet::with_capacity_and_hasher(packed_count, FastBuildHasher::default());
                for chunk in packed_slice.chunks_exact(packed_variable_len) {
                    packed_set.insert(chunk);
                }
                active_rows.for_each(|row_index| {
                    let (start, end) =
                        skeleton_row_span(byte_offsets, packed_variable_len, row_index);
                    if start < end && packed_set.contains(&payload[start..end]) {
                        set_bit(output_bitmap, row_index);
                    }
                });
            }
        },
    );
    patch_filter_exceptions(exceptions, active_rows, output_bitmap, |raw| {
        in_set.lookup.contains(raw)
    });
}

/// `Direct` `Symbol` equality: per-token first-symbol verdicts with an early-exit compare for
/// undecided rows.
#[inline]
pub(super) fn filter_eq_direct_symbol<const IGNORE_ASCII_CASE: bool>(
    stream: SymbolStream<'_>,
    row_out_offsets: &[u32],
    needle: &[u8],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let SymbolStream {
        symbol_table,
        payload,
        ..
    } = stream;
    if needle.is_empty() {
        active_rows.for_each(|row_index| {
            if row_len(row_out_offsets, row_index) == 0 {
                set_bit(output_bitmap, row_index);
            }
        });
        return;
    }
    with_scratch(&VERDICT_SCRATCH, |verdict_buffer| {
        let verdicts = if IGNORE_ASCII_CASE {
            symbol_table.build_eq_ignore_ascii_case_verdicts(needle, verdict_buffer)
        } else {
            symbol_table.build_eq_verdicts(needle, verdict_buffer)
        };
        if symbol_table.all_verdicts_rejected(verdicts) {
            return;
        }
        scan_symbol_verdicts(
            stream,
            TokenVerdicts::first(verdicts),
            active_rows,
            output_bitmap,
            |row_index| (row_len(row_out_offsets, row_index) != needle.len()).then_some(false),
            |tokens| {
                if IGNORE_ASCII_CASE {
                    symbol_early_exit_eq_ignore_ascii_case(symbol_table, payload, tokens, needle)
                } else {
                    symbol_early_exit_eq(symbol_table, payload, tokens, needle)
                }
            },
        );
    });
}

/// `Direct` `SkeletonNibble16` equality on packed variable bytes; out of line for the same reason
/// as [`filter_eq_direct_packed`].
#[inline(never)]
fn filter_eq_direct_skeleton(
    residual: &SkeletonResidual,
    needle: &[u8],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let SkeletonResidual {
        alphabet,
        skeleton,
        byte_offsets,
        payload,
        exceptions,
    } = residual;
    let alphabet = &**alphabet;
    let skeleton = &**skeleton;
    let payload = payload.as_slice();
    let byte_offsets = byte_offsets.as_deref();
    let exceptions = exceptions.as_deref();
    if skeleton.matches_row(needle, alphabet) {
        let packed_variable_len = usize::from(skeleton.variable_len()).div_ceil(2);
        with_query_scratch(
            |scratch| &scratch.packed_needle,
            |packed| {
                packed.clear();
                skeleton.encode(needle, alphabet, packed);
                assert_eq!(
                    packed.len(),
                    packed_variable_len,
                    "the skeleton packs a row's variable bytes the same way, so equal rows match bytes"
                );
                active_rows.for_each(|row_index| {
                    let (payload_start, payload_end) =
                        skeleton_row_span(byte_offsets, packed_variable_len, row_index);
                    // An empty span is a NULL or exception row (patched below): a skeleton has a
                    // variable position (`SkeletonTemplate::from_parts`), so every other row packs.
                    if payload_start < payload_end
                        && payload[payload_start..payload_end] == **packed
                    {
                        set_bit(output_bitmap, row_index);
                    }
                });
            },
        );
    }
    patch_filter_exceptions(exceptions, active_rows, output_bitmap, |raw| raw == needle);
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::{AnchorMode, EncodeInput, EncodeOptions, FrseCodec, ResidualMode};

    /// Needles from a two-letter head and one of three tails, so that duplicates, equal lengths,
    /// and equal sort keys (same length and last 8 bytes, different head) are common.
    fn needle() -> impl Strategy<Value = Vec<u8>> {
        (
            prop::collection::vec(b'a'..=b'b', 0..4),
            prop::sample::select(vec![&b""[..], b"-suffix8", b"-suffix9"]),
        )
            .prop_map(|(head, tail)| [head.as_slice(), tail].concat())
    }

    fn encode_opt(rows: &[Option<Vec<u8>>]) -> FrseBlock {
        let mut val = vec![0u8; rows.len().div_ceil(8)];
        let slices: Vec<&[u8]> = rows
            .iter()
            .enumerate()
            .map(|(i, r)| match r {
                Some(b) => {
                    val[i / 8] |= 1u8 << (i % 8);
                    b.as_slice()
                }
                None => b"",
            })
            .collect();
        let inp = if rows.iter().any(Option::is_none) {
            EncodeInput::slices(&slices).with_validity(&val)
        } else {
            EncodeInput::slices(&slices)
        };
        FrseCodec::default()
            .encode_with(inp, EncodeOptions::new())
            .expect("encode")
    }

    fn expected_in_bitmap(
        rows: &[Option<Vec<u8>>],
        needles: &[&[u8]],
        mask: Option<&[u64]>,
    ) -> Vec<u64> {
        let mut out = vec![0u64; rows.len().div_ceil(64)];
        for (i, row) in rows.iter().enumerate() {
            let active = mask.is_none_or(|m| (m[i / 64] >> (i % 64)) & 1 != 0);
            if active && row.as_deref().is_some_and(|r| needles.contains(&r)) {
                out[i / 64] |= 1u64 << (i % 64);
            }
        }
        out
    }

    fn assert_in_set_all_sizes(
        block: &FrseBlock,
        rows: &[Option<Vec<u8>>],
        expected_mode: (AnchorMode, ResidualMode),
    ) {
        assert_eq!((block.anchor_mode(), block.residual_mode()), expected_mode);
        let n = rows.len();
        let non_null: Vec<&[u8]> = rows.iter().filter_map(|r| r.as_deref()).collect();
        let mut sparse_mask = vec![0u64; n.div_ceil(64)];
        for i in (0..n).step_by(37) {
            sparse_mask[i / 64] |= 1u64 << (i % 64);
        }
        let mut dense_mask = vec![0u64; n.div_ceil(64)];
        for i in 0..n {
            if i % 3 != 0 {
                dense_mask[i / 64] |= 1u64 << (i % 64);
            }
        }
        let masks: [Option<&[u64]>; 3] = [None, Some(&sparse_mask), Some(&dense_mask)];

        let mut out_set = Vec::new();
        let mut out_val = Vec::new();
        for k in [0usize, 1, 4, 16, 64, 256] {
            let mut owned: Vec<Vec<u8>> = Vec::with_capacity(k);
            for i in 0..k {
                if i % 5 == 0 && !non_null.is_empty() {
                    // Include duplicates to exercise deduplication across every tier.
                    owned.push(non_null[(i / 5 * 7) % non_null.len()].to_vec());
                } else if i % 2 == 0 && !non_null.is_empty() {
                    owned.push(non_null[(i * 13 + 3) % non_null.len()].to_vec());
                } else {
                    owned.push(format!("__miss_{i:04}__").into_bytes());
                }
            }
            let needle_refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
            let in_set = InSet::new(&needle_refs);
            for mask in masks {
                let want = expected_in_bitmap(rows, &needle_refs, mask);
                block
                    .filter()
                    .with_optional_selection_mask(mask)
                    .in_set(&in_set, &mut out_set)
                    .expect("in_set");
                block
                    .filter()
                    .with_optional_selection_mask(mask)
                    .in_values(&needle_refs, &mut out_val)
                    .expect("in_values");
                assert_eq!(
                    out_set,
                    want,
                    "in_set mismatch for mode={expected_mode:?} k={k} masked={}",
                    mask.is_some()
                );
                assert_eq!(
                    out_val,
                    want,
                    "in_values mismatch for mode={expected_mode:?} k={k} masked={}",
                    mask.is_some()
                );
            }
        }
    }

    #[test]
    fn filter_in_set_exact_for_whole_dict_and_direct_symbol() {
        let n = 600usize;
        let wd_rows: Vec<Option<Vec<u8>>> = (0..n)
            .map(|i| {
                (i % 29 != 0).then(|| {
                    if i % 41 == 0 {
                        Vec::new()
                    } else {
                        format!("env/prod/service-{:02}/region-{}", i % 19, i % 5).into_bytes()
                    }
                })
            })
            .collect();
        assert_in_set_all_sizes(
            &encode_opt(&wd_rows),
            &wd_rows,
            (AnchorMode::WholeDictionary, ResidualMode::Empty),
        );

        let sym_rows: Vec<Option<Vec<u8>>> = (0..n)
            .map(|i| {
                (i % 23 != 0).then(|| {
                    if i % 53 == 0 {
                        Vec::new()
                    } else if i == 11 {
                        format!(
                            "Z9-{{\"ts\":\"2026-01-01\",\"big\":\"{}\"}}",
                            "a".repeat(280)
                        )
                        .into_bytes()
                    } else {
                        format!(
                            "{}{}{}-{{\"ts\":\"2026-01-01T00:{:02}:{:02}Z\",\"lvl\":\"INFO\",\"msg\":\"request_{i:05}_{}\"}}",
                            char::from(b'A' + u8::try_from(i % 26).expect("u8")),
                            char::from(b'a' + u8::try_from((i * 7) % 26).expect("u8")),
                            char::from(b'0' + u8::try_from((i * 3) % 10).expect("u8")),
                            i % 60,
                            (i * 7) % 60,
                            "x".repeat(i % 17)
                        )
                        .into_bytes()
                    }
                })
            })
            .collect();
        assert_in_set_all_sizes(
            &encode_opt(&sym_rows),
            &sym_rows,
            (AnchorMode::Direct, ResidualMode::Symbol),
        );
    }

    #[test]
    fn filter_in_set_exact_for_prefix_dict_and_stride8() {
        let n = 600usize;
        let pdict_rows: Vec<Option<Vec<u8>>> = (0..n)
            .map(|i| {
                (i % 19 != 0).then(|| {
                    let prefix = match i % 4 {
                        0 => "https://alpha.example.com/api/v1/users/",
                        1 => "https://beta.example.com/api/v2/orders/",
                        2 => "https://gamma.example.com/api/v3/items/",
                        _ => "https://delta.example.com/api/v4/events/",
                    };
                    format!("{prefix}record-{i:05}/detail-{}", i % 29).into_bytes()
                })
            })
            .collect();
        assert_in_set_all_sizes(
            &encode_opt(&pdict_rows),
            &pdict_rows,
            (AnchorMode::PrefixDictionary, ResidualMode::Symbol),
        );

        let stride8_rows: Vec<Option<Vec<u8>>> = (0..n)
            .map(|i| {
                (i % 31 != 0).then(|| {
                    format!(
                        "https://service-{:03}.example.com/v1/item-{i:05}/payload-{}",
                        i / 8,
                        i % 13
                    )
                    .into_bytes()
                })
            })
            .collect();
        assert_in_set_all_sizes(
            &encode_opt(&stride8_rows),
            &stride8_rows,
            (AnchorMode::Stride8Prefix, ResidualMode::Symbol),
        );
    }

    #[test]
    fn filter_in_set_exact_for_nibble16_and_skeleton() {
        let n = 600usize;
        let nibble_rows: Vec<Option<Vec<u8>>> = (0..n)
            .map(|i| {
                (i % 17 != 0).then(|| {
                    if i == 5 {
                        b"NOT_HEX_EXCEPTION!".to_vec()
                    } else if i == 19 {
                        Vec::new()
                    } else {
                        let h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                        let tail = match i % 3 {
                            0 => "a",
                            1 => "bc",
                            _ => "",
                        };
                        format!("{h:016x}deadbeef{tail}").into_bytes()
                    }
                })
            })
            .collect();
        assert_in_set_all_sizes(
            &encode_opt(&nibble_rows),
            &nibble_rows,
            (AnchorMode::Direct, ResidualMode::Nibble16),
        );

        let uuid_rows: Vec<Option<Vec<u8>>> = (0..n)
            .map(|i| {
                (i % 23 != 0).then(|| {
                    if i == 7 {
                        b"not-a-uuid-exception".to_vec()
                    } else {
                        let a = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                        let b = (i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                        format!(
                            "{:08x}-{:04x}-{:04x}-{:04x}-{:012x}",
                            a >> 32,
                            (a >> 16) & 0xFFFF,
                            a & 0xFFFF,
                            b >> 48,
                            b & 0xFFFF_FFFF_FFFF
                        )
                        .into_bytes()
                    }
                })
            })
            .collect();
        assert_in_set_all_sizes(
            &encode_opt(&uuid_rows),
            &uuid_rows,
            (AnchorMode::Direct, ResidualMode::SkeletonNibble16),
        );
    }

    #[test]
    fn filter_in_set_exact_for_radix64_and_raw() {
        let n = 600usize;
        const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
        let r64_rows: Vec<Option<Vec<u8>>> = (0..n)
            .map(|i| {
                (i % 29 != 0).then(|| {
                    if i == 9 {
                        b"exception!@#".to_vec()
                    } else {
                        let len = 24 + (i % 5);
                        let mut x = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                        (0..len)
                            .map(|_| {
                                x ^= x >> 12;
                                x ^= x << 25;
                                x ^= x >> 27;
                                let idx = usize::from(
                                    u8::try_from(x.wrapping_mul(0x2545_F491_4F6C_DD1D) & 63)
                                        .expect("masked to 6 bits"),
                                );
                                B64[idx]
                            })
                            .collect()
                    }
                })
            })
            .collect();
        assert_in_set_all_sizes(
            &encode_opt(&r64_rows),
            &r64_rows,
            (AnchorMode::Direct, ResidualMode::Radix64),
        );

        let raw_rows: Vec<Option<Vec<u8>>> = (0..n)
            .map(|i| {
                (i % 23 != 0).then(|| {
                    let mut x = (i as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03);
                    let len = 16 + (i % 9);
                    (0..len)
                        .map(|_| {
                            x ^= x >> 12;
                            x ^= x << 25;
                            x ^= x >> 27;
                            u8::try_from(x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56)
                                .expect("top 8 bits")
                        })
                        .collect()
                })
            })
            .collect();
        assert_in_set_all_sizes(
            &encode_opt(&raw_rows),
            &raw_rows,
            (AnchorMode::Direct, ResidualMode::Raw),
        );
    }

    proptest! {
        /// Every tier (linear and hashed) answers membership exactly like a linear scan,
        /// for each needle count from empty up past the linear tier's limit.
        #[test]
        fn needle_lookup_tiers_agree_with_a_linear_scan(
            needles in prop::collection::vec(needle(), 0..LINEAR_IN_NEEDLES_MAX + 24),
            probes in prop::collection::vec(needle(), 0..16),
        ) {
            let needle_refs: Vec<&[u8]> = needles.iter().map(Vec::as_slice).collect();
            for count in 0..=needle_refs.len() {
                let subset = &needle_refs[..count];
                let lookup = NeedleLookup::new(subset);
                for probe in probes.iter().map(Vec::as_slice).chain(needle_refs.iter().copied()) {
                    prop_assert_eq!(lookup.contains(probe), subset.contains(&probe));
                }
            }
        }
    }
}
