//! Equality, inequality, and set membership filters (`=`, `!=`, `IN`).

use std::cell::Cell;
use std::cmp::Ordering;
use std::collections::HashSet;
use std::ops::RangeInclusive;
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
use crate::util::bytes::{ascii_starts_with_ignore_case, lcp_len};
use crate::util::scratch::{with_query_scratch, with_scratch};
use crate::util::{narrow, u64_to_usize};

/// Maximum needle count for linear `IN` membership probing before sorting the needles.
const LINEAR_IN_NEEDLES_MAX: usize = 8;
/// Maximum needle count for the sorted binary-search tier before building a `HashSet`.
///
/// Measured with `cargo bench --bench frse -- apis` (P10.09): against SipHash, the sorted tier is
/// +6% to +131% at 16, 32, and 64 needles on every synthetic regime at 1 MiB and 4 KiB blocks,
/// except 3_UnsortedUrls at 64 needles and 1 MiB (-2%, noise). The P10.02 measurement put a
/// sorted lookup 24-37% behind hashing at 200 needles, so larger lists keep the `HashSet`.
const SORTED_IN_NEEDLES_MAX: usize = 64;

/// A needle in the sorted tier, ordered by `key` (its length, then its last 8 bytes) and then by
/// its bytes, so most probes end at one integer compare. The key takes the last bytes because
/// rows often share a prefix (URLs, paths, keys) and their tails tell them apart; it measured
/// up to 36% faster than the first 8 bytes on such regimes, and either one beats comparing
/// slices (up to 50% on equal-length hex ids).
#[derive(Debug, Clone, Copy)]
struct SortedNeedle<'a> {
    key: u128,
    bytes: &'a [u8],
}

impl<'a> SortedNeedle<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        let mut tail = [0u8; 8];
        let tail_len = bytes.len().min(tail.len());
        tail[..tail_len].copy_from_slice(&bytes[bytes.len() - tail_len..]);
        let len: u64 = narrow(bytes.len());
        Self {
            key: (u128::from(len) << 64) | u128::from(u64::from_be_bytes(tail)),
            bytes,
        }
    }

    /// A total order consistent with byte equality: equal bytes give equal keys.
    fn order(&self, other: &Self) -> Ordering {
        self.key
            .cmp(&other.key)
            .then_with(|| self.bytes.cmp(other.bytes))
    }
}

/// Membership lookup for an `IN` list, by size: a linear probe for tiny lists, binary search
/// over the sorted needles for mid-size lists, and a `HashSet` above that.
#[derive(Debug, Clone)]
enum NeedleLookup<'a> {
    Linear(&'a [&'a [u8]]),
    Sorted(Box<[SortedNeedle<'a>]>),
    Hash(HashSet<&'a [u8]>),
}

impl<'a> NeedleLookup<'a> {
    fn new(needles: &'a [&'a [u8]]) -> Self {
        if needles.len() <= LINEAR_IN_NEEDLES_MAX {
            Self::Linear(needles)
        } else if needles.len() <= SORTED_IN_NEEDLES_MAX {
            let mut sorted: Box<[SortedNeedle<'a>]> = needles
                .iter()
                .map(|&needle| SortedNeedle::new(needle))
                .collect();
            sorted.sort_unstable_by(SortedNeedle::order);
            Self::Sorted(sorted)
        } else {
            Self::Hash(needles.iter().copied().collect())
        }
    }

    #[inline]
    fn contains(&self, value: &[u8]) -> bool {
        match self {
            Self::Linear(slice) => slice.contains(&value),
            Self::Sorted(sorted) => {
                let probe = SortedNeedle::new(value);
                sorted
                    .binary_search_by(|needle| needle.order(&probe))
                    .is_ok()
            }
            Self::Hash(set) => set.contains(value),
        }
    }
}

/// Length range of an `IN` needle set, for rejecting rows by length before decoding.
#[derive(Debug, Clone, Copy)]
struct NeedleLenBounds {
    len_min: u64,
    len_max: u64,
    /// Whether the set contains the empty needle.
    has_empty: bool,
}

impl NeedleLenBounds {
    fn new(needles: &[&[u8]]) -> Self {
        let mut bounds = Self {
            len_min: u64::MAX,
            len_max: 0,
            has_empty: false,
        };
        for &needle in needles {
            if needle.is_empty() {
                bounds.has_empty = true;
            }
            let needle_len = narrow(needle.len());
            bounds.len_min = bounds.len_min.min(needle_len);
            bounds.len_max = bounds.len_max.max(needle_len);
        }
        if bounds.has_empty {
            assert_eq!(bounds.len_min, 0, "the empty needle is the shortest one");
        }
        if !needles.is_empty() {
            assert!(
                bounds.len_min <= bounds.len_max,
                "a non-empty set's shortest needle is no longer than its longest"
            );
        }
        bounds
    }

    /// `len_min..=len_max` widened once for per-row length checks; empty (`len_min > len_max`)
    /// for an empty set, so every row falls outside.
    fn len_range(self) -> RangeInclusive<usize> {
        u64_to_usize(self.len_min)..=u64_to_usize(self.len_max)
    }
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
                filter_in_whole_dictionary(anchors, ids, in_set, active_rows, output_bitmap);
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
                    if in_set.len_bounds.has_empty {
                        active_rows.fill(output_bitmap);
                    }
                    return;
                }
                ResidualData::Symbol {
                    symbol_table,
                    token_offsets,
                    payload,
                } => {
                    Self::filter_in_direct_symbol(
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
                ResidualData::Radix(radix)
                    if radix.exceptions().is_none()
                        && !in_set
                            .needles
                            .iter()
                            .any(|&n| radix.might_contain_needle(n)) =>
                {
                    return;
                }
                ResidualData::Radix(_) => {}
            }
        }
        if let Some(prefix_frame) = prefix
            && let PrefixIndex::Dictionary { row_anchors } = &prefix_frame.index
            && in_set.needles.len() <= 64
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
    /// before decoding surviving rows.
    fn filter_in_prefix_dictionary(
        &self,
        (prefix_frame, row_anchors): (&crate::block::PrefixFrame, &[u8]),
        row_out_offsets: &[u32],
        in_set: &InSet<'_>,
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        let anchors = &prefix_frame.anchors;
        let mut anchor_possible = [false; 256];
        let mut any_possible = false;
        for (anchor_index, slot) in anchor_possible.iter_mut().take(anchors.count()).enumerate() {
            let anchor_slice = anchors.slice(anchor_index);
            let possible = in_set.needles.iter().any(|&n| n.starts_with(anchor_slice));
            *slot = possible;
            any_possible |= possible;
        }
        if !any_possible {
            return;
        }
        let NeedleLenBounds { has_empty, .. } = in_set.len_bounds;
        let len_range = in_set.len_bounds.len_range();
        active_rows.filter_into(output_bitmap, |row_index| {
            if !anchor_possible[usize::from(row_anchors[row_index])] {
                return false;
            }
            let row_byte_len = row_len(row_out_offsets, row_index);
            if !len_range.contains(&row_byte_len) {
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
        let NeedleLenBounds { has_empty, .. } = in_set.len_bounds;
        let len_range = in_set.len_bounds.len_range();
        self.filter_framed_rows(
            row_out_offsets,
            active_rows,
            output_bitmap,
            |len| len_range.contains(&len),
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
        stream: SymbolStream<'_>,
        row_out_offsets: &[u32],
        in_set: &InSet<'_>,
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        let SymbolStream {
            symbol_table,
            payload,
            ..
        } = stream;
        let NeedleLenBounds { has_empty, .. } = in_set.len_bounds;
        let len_range = in_set.len_bounds.len_range();
        let lookup = &in_set.lookup;
        let heads = in_set.symbol_heads();
        with_scratch(&VERDICT_SCRATCH, |verdict_buffer| {
            let verdicts = symbol_table.build_in_verdicts(heads, verdict_buffer);
            if !has_empty && symbol_table.all_verdicts_rejected(verdicts) {
                return;
            }
            let current_row_len = Cell::new(0usize);
            scan_symbol_verdicts(
                stream,
                TokenVerdicts::first(verdicts),
                active_rows,
                output_bitmap,
                |row_index| {
                    let row_byte_len = row_len(row_out_offsets, row_index);
                    if row_byte_len == 0 {
                        Some(has_empty)
                    } else if len_range.contains(&row_byte_len) {
                        current_row_len.set(row_byte_len);
                        None
                    } else {
                        Some(false)
                    }
                },
                |tokens| {
                    // Single-token fast path: compare the phrase slice directly without zeroing
                    // a 320B stack buffer or copying bytes.
                    if tokens.end - tokens.start == 1 {
                        let code = symbol_table.token_at(payload, tokens.start);
                        return lookup.contains(symbol_table.phrase(code));
                    }
                    let row_byte_len = current_row_len.get();
                    if row_byte_len <= STACK_ROW_LEN_MAX {
                        let mut stack_buffer = [0u8; STACK_ROW_CAPACITY];
                        let decoded_len = symbol_table.decode_random_access_tokens::<false>(
                            payload,
                            tokens,
                            &mut stack_buffer,
                        );
                        lookup.contains(&stack_buffer[..decoded_len])
                    } else {
                        filter_in_direct_symbol_long(
                            symbol_table,
                            payload,
                            tokens,
                            row_byte_len,
                            lookup,
                        )
                    }
                },
            );
        });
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

/// `IN` over `Direct` `Raw` rows: rows in the needle length range look their bytes up in place.
fn filter_in_direct_raw(
    rows: RawRows<'_>,
    in_set: &InSet<'_>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let len_range = in_set.len_bounds.len_range();
    active_rows.for_each(|row_index| {
        let row_byte_len = row_len(rows.row_out_offsets, row_index);
        if len_range.contains(&row_byte_len) {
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

    /// Needles from a two-letter head and one of three tails, so that duplicates, equal lengths,
    /// and equal sort keys (same length and last 8 bytes, different head) are common.
    fn needle() -> impl Strategy<Value = Vec<u8>> {
        (
            prop::collection::vec(b'a'..=b'b', 0..4),
            prop::sample::select(vec![&b""[..], b"-suffix8", b"-suffix9"]),
        )
            .prop_map(|(head, tail)| [head.as_slice(), tail].concat())
    }

    proptest! {
        /// Every tier (linear, sorted, hashed) answers membership exactly like a linear scan,
        /// for each needle count from empty up past the sorted tier's limit.
        #[test]
        fn needle_lookup_tiers_agree_with_a_linear_scan(
            needles in prop::collection::vec(needle(), 0..SORTED_IN_NEEDLES_MAX + 8),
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
