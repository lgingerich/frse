//! Ordered lexicographic comparisons and range filters (`<`, `<=`, `>`, `>=`, `BETWEEN`).

use std::cmp::Ordering;
use std::ops::Bound;

use fearless_simd::{Level, dispatch};

use super::whole_dictionary::filter_id_range_whole_dictionary;
use super::{PrefixFramed, patch_filter_exceptions};
use crate::block::query::prune::{anchor_id_range, interval_is_empty, zone_map_excludes};
use crate::block::{
    BlockData, FrseBlock, PackedResidual, PrefixFrame, PrefixIndex, RadixResidual, ResidualData,
    SkeletonResidual, raw_row_span, row_len, skeleton_row_span,
};
use crate::codecs::radix::{
    NIBBLE_DIGIT_MASK, NibbleSimdRegisters, PackedAlphabet, RadixExceptions, SkeletonSimdRegisters,
};
use crate::codecs::symbol::{
    SymbolStream, TokenVerdicts, VERDICT_SCRATCH, Verdict, scan_symbol_verdicts,
    symbol_early_exit_compare,
};
use crate::errors::RowError;
use crate::util::bitmap::{ActiveRows, clear_bit, set_bit};
use crate::util::bytes::lcp_len;
use crate::util::narrow;
use crate::util::scratch::with_scratch;

/// The four ordered comparisons the range engine evaluates (`Eq`/`Ne` take the equality filters).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RangeOp {
    Lt,
    Le,
    Gt,
    Ge,
}

impl RangeOp {
    #[inline(always)]
    const fn matches(self, ord: Ordering) -> bool {
        match self {
            Self::Lt => matches!(ord, Ordering::Less),
            Self::Le => matches!(ord, Ordering::Less | Ordering::Equal),
            Self::Gt => matches!(ord, Ordering::Greater),
            Self::Ge => matches!(ord, Ordering::Greater | Ordering::Equal),
        }
    }
}

/// One ordered comparison `row <op> bound`.
#[derive(Debug, Clone, Copy)]
struct RangeQuery<'a> {
    op: RangeOp,
    bound: &'a [u8],
}

impl<'a> RangeQuery<'a> {
    /// The comparison one side of an interval imposes: `inclusive_op` for `Included`,
    /// `exclusive_op` for `Excluded`, and `None` for an unbounded side.
    fn from_bound(
        bound: Bound<&'a [u8]>,
        inclusive_op: RangeOp,
        exclusive_op: RangeOp,
    ) -> Option<Self> {
        match bound {
            Bound::Included(bound) => Some(Self {
                op: inclusive_op,
                bound,
            }),
            Bound::Excluded(bound) => Some(Self {
                op: exclusive_op,
                bound,
            }),
            Bound::Unbounded => None,
        }
    }
}

/// Pair of bounded lower and upper range queries for fused single-pass `BETWEEN`.
#[derive(Clone, Copy)]
struct BetweenBounds<'a> {
    lower: RangeQuery<'a>,
    upper: RangeQuery<'a>,
}

impl BetweenBounds<'_> {
    #[inline(always)]
    fn matches(self, row: &[u8]) -> bool {
        self.lower.op.matches(row.cmp(self.lower.bound))
            && self.upper.op.matches(row.cmp(self.upper.bound))
    }
}

/// How a `Stride8Prefix` group's anchor compares with a range query's bound, given their LCP.
#[derive(Debug, Clone, Copy)]
enum AnchorBoundOrder {
    /// The bound is a prefix of the anchor (`lcp == bound.len()`).
    BoundIsPrefix,
    /// The anchor and bound first differ at `lcp`, where both have a byte. Every row whose shared
    /// prefix reaches past `lcp` orders the same way, so it gets this precomputed `op` verdict.
    DiffersAt(bool),
    /// The anchor is a proper prefix of the bound.
    AnchorIsPrefix,
}

impl AnchorBoundOrder {
    /// Classify `anchor` against `query.bound`, where `lcp = lcp_len(anchor, query.bound)`.
    fn new(anchor: &[u8], query: RangeQuery<'_>, lcp: usize) -> Self {
        let RangeQuery { op, bound } = query;
        if lcp == bound.len() {
            Self::BoundIsPrefix
        } else if lcp < anchor.len() {
            Self::DiffersAt(op.matches(anchor[lcp].cmp(&bound[lcp])))
        } else {
            Self::AnchorIsPrefix
        }
    }
}

/// Check whether cached block zone-map bounds `(value_min, value_max)` decisively resolve
/// `row <op> bound`.
#[inline]
fn zone_map_compare_verdict(
    op: RangeOp,
    bound: &[u8],
    value_min: &[u8],
    value_max: &[u8],
) -> Verdict {
    match op {
        RangeOp::Lt => {
            if value_min >= bound {
                Verdict::Reject
            } else if value_max < bound {
                Verdict::Accept
            } else {
                Verdict::Undecided
            }
        }
        RangeOp::Le => {
            if value_min > bound {
                Verdict::Reject
            } else if value_max <= bound {
                Verdict::Accept
            } else {
                Verdict::Undecided
            }
        }
        RangeOp::Gt => {
            if value_max <= bound {
                Verdict::Reject
            } else if value_min > bound {
                Verdict::Accept
            } else {
                Verdict::Undecided
            }
        }
        RangeOp::Ge => {
            if value_max < bound {
                Verdict::Reject
            } else if value_min >= bound {
                Verdict::Accept
            } else {
                Verdict::Undecided
            }
        }
    }
}

impl FrseBlock {
    /// Vectorized compressed-domain range filter (`row < bound`) with optional selection-mask
    /// pushdown `selection_mask` and SQL `NULL` exclusion.
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words.
    pub(in crate::block) fn filter_lt_impl(
        &self,
        bound: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        self.filter_compare_inner(
            RangeQuery {
                op: RangeOp::Lt,
                bound,
            },
            selection_mask,
            output_bitmap,
        )
    }

    /// Vectorized compressed-domain range filter (`row <= bound`) with optional selection-mask
    /// pushdown `selection_mask` and SQL `NULL` exclusion.
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words.
    pub(in crate::block) fn filter_le_impl(
        &self,
        bound: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        self.filter_compare_inner(
            RangeQuery {
                op: RangeOp::Le,
                bound,
            },
            selection_mask,
            output_bitmap,
        )
    }

    /// Vectorized compressed-domain range filter (`row > bound`) with optional selection-mask
    /// pushdown `selection_mask` and SQL `NULL` exclusion.
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words.
    pub(in crate::block) fn filter_gt_impl(
        &self,
        bound: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        self.filter_compare_inner(
            RangeQuery {
                op: RangeOp::Gt,
                bound,
            },
            selection_mask,
            output_bitmap,
        )
    }

    /// Vectorized compressed-domain range filter (`row >= bound`) with optional selection-mask
    /// pushdown `selection_mask` and SQL `NULL` exclusion.
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words.
    pub(in crate::block) fn filter_ge_impl(
        &self,
        bound: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        self.filter_compare_inner(
            RangeQuery {
                op: RangeOp::Ge,
                bound,
            },
            selection_mask,
            output_bitmap,
        )
    }

    /// Vectorized compressed-domain interval filter (rows between `lower` and `upper`, each side
    /// `Included`, `Excluded`, or `Unbounded`) with optional selection-mask pushdown
    /// `selection_mask` and SQL `NULL` exclusion.
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words.
    pub(in crate::block) fn filter_between_impl(
        &self,
        lower: Bound<&[u8]>,
        upper: Bound<&[u8]>,
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        let Some(active_rows) = self.begin_filter(selection_mask, output_bitmap)? else {
            return Ok(());
        };
        if interval_is_empty(lower, upper) {
            return Ok(());
        }
        if let (Bound::Included(low), Bound::Included(high)) = (lower, upper)
            && low == high
        {
            return self.filter_eq_impl(low, selection_mask, output_bitmap);
        }
        let mut lower_query = RangeQuery::from_bound(lower, RangeOp::Ge, RangeOp::Gt);
        let mut upper_query = RangeQuery::from_bound(upper, RangeOp::Le, RangeOp::Lt);
        // O(1) zone-map reject or bound-tightening when bounds are already cached (never on wire).
        if let Some((value_min, value_max)) = self.cached_zone_map_bounds() {
            if zone_map_excludes(value_min, value_max, lower, upper) {
                return Ok(());
            }
            if let Some(lq) = lower_query
                && lq.op.matches(value_min.cmp(lq.bound))
            {
                lower_query = None;
            }
            if let Some(uq) = upper_query
                && uq.op.matches(value_max.cmp(uq.bound))
            {
                upper_query = None;
            }
        }
        if let BlockData::WholeDictionary { anchors, ids, .. } = &self.data {
            filter_id_range_whole_dictionary(
                ids,
                anchors.count(),
                anchor_id_range(anchors, lower, upper),
                active_rows,
                output_bitmap,
            );
            return Ok(());
        }
        match (lower_query, upper_query) {
            (None, None) => {
                active_rows.fill(output_bitmap);
                Ok(())
            }
            (Some(query), None) | (None, Some(query)) => {
                self.filter_compare_inner(query, selection_mask, output_bitmap)
            }
            (Some(lower_query), Some(upper_query)) => {
                if self.filter_between_fused(lower_query, upper_query, active_rows, output_bitmap) {
                    return Ok(());
                }
                // One allocation per call, kept on purpose: a reused thread-local mask measured
                // 4-8% slower on prefix-frame blocks than this fresh `Vec` (P10.02).
                let mut lower_mask = Vec::new();
                self.filter_compare_inner(lower_query, selection_mask, &mut lower_mask)?;
                if lower_mask.iter().all(|&word| word == 0) {
                    return Ok(());
                }
                self.filter_compare_inner(upper_query, Some(&lower_mask), output_bitmap)
            }
        }
    }

    /// Single-pass fused `BETWEEN` for framed blocks, avoiding allocating an intermediate
    /// `lower_mask` and scanning/decoding rows twice.
    fn filter_between_fused(
        &self,
        lower_query: RangeQuery<'_>,
        upper_query: RangeQuery<'_>,
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) -> bool {
        let bounds = BetweenBounds {
            lower: lower_query,
            upper: upper_query,
        };
        let BlockData::Framed {
            prefix,
            row_out_offsets,
            residuals,
        } = &self.data
        else {
            return false;
        };
        match prefix {
            None => filter_between_direct(
                residuals,
                row_out_offsets,
                bounds,
                active_rows,
                output_bitmap,
            ),
            Some(prefix_frame) => {
                let framed = PrefixFramed {
                    prefix: prefix_frame,
                    row_out_offsets,
                    residuals,
                };
                match &prefix_frame.index {
                    PrefixIndex::Dictionary { row_anchors } => {
                        self.filter_between_prefix_dictionary(
                            framed,
                            row_anchors,
                            bounds,
                            active_rows,
                            output_bitmap,
                        );
                    }
                    PrefixIndex::Stride8 { prefix_lens } => {
                        self.filter_between_stride8(
                            framed,
                            prefix_lens,
                            bounds,
                            active_rows,
                            output_bitmap,
                        );
                    }
                }
                true
            }
        }
    }

    fn filter_between_prefix_dictionary(
        &self,
        framed: PrefixFramed<'_>,
        row_anchors: &[u8],
        bounds: BetweenBounds<'_>,
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        let PrefixFramed {
            prefix: prefix_frame,
            row_out_offsets,
            residuals,
        } = framed;
        let lower_v = filter_compare_prefix_verdicts(prefix_frame, bounds.lower);
        let upper_v = filter_compare_prefix_verdicts(prefix_frame, bounds.upper);
        let any_possible = (0..prefix_frame.anchors.count()).any(|idx| {
            lower_v[idx] != ANCHOR_VERDICT_REJECT && upper_v[idx] != ANCHOR_VERDICT_REJECT
        });
        if !any_possible {
            return;
        }
        let eval = |verdict: u8, query: RangeQuery<'_>, anchor_id: usize, row_index: usize| {
            match verdict {
                ANCHOR_VERDICT_REJECT => false,
                ANCHOR_VERDICT_ACCEPT => true,
                ANCHOR_VERDICT_LENGTH_DECIDES => query
                    .op
                    .matches(row_len(row_out_offsets, row_index).cmp(&query.bound.len())),
                _ => {
                    let prefix_len = prefix_frame.anchors.len_of(anchor_id);
                    query.op.matches(self.residual_compare(
                        residuals,
                        row_out_offsets,
                        row_index,
                        prefix_len,
                        query.bound,
                    ))
                }
            }
        };
        active_rows.filter_into(output_bitmap, |row_index| {
            let anchor_id = usize::from(row_anchors[row_index]);
            eval(lower_v[anchor_id], bounds.lower, anchor_id, row_index)
                && eval(upper_v[anchor_id], bounds.upper, anchor_id, row_index)
        });
    }

    /// Unified compressed-domain range engine powering `filter_lt`, `filter_le`, `filter_gt`,
    /// `filter_ge`, and `filter_between`.
    fn filter_compare_inner(
        &self,
        query: RangeQuery<'_>,
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        let RangeQuery { op, bound } = query;
        let Some(active_rows) = self.begin_filter(selection_mask, output_bitmap)? else {
            return Ok(());
        };
        if bound.is_empty() {
            match op {
                RangeOp::Lt => {}
                RangeOp::Le => {
                    self.filter_eq_impl(b"", selection_mask, output_bitmap)?;
                }
                RangeOp::Ge => active_rows.fill(output_bitmap),
                RangeOp::Gt => {
                    self.filter_ne_impl(b"", selection_mask, output_bitmap)?;
                }
            }
            return Ok(());
        }
        if let Some((value_min, value_max)) = self.cached_zone_map_bounds() {
            match zone_map_compare_verdict(op, bound, value_min, value_max) {
                Verdict::Reject => return Ok(()),
                Verdict::Accept => {
                    active_rows.fill(output_bitmap);
                    return Ok(());
                }
                Verdict::Undecided => {}
            }
        }
        let (prefix, row_out_offsets, residuals) = match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                let (lower, upper) = match op {
                    RangeOp::Lt => (Bound::Unbounded, Bound::Excluded(bound)),
                    RangeOp::Le => (Bound::Unbounded, Bound::Included(bound)),
                    RangeOp::Gt => (Bound::Excluded(bound), Bound::Unbounded),
                    RangeOp::Ge => (Bound::Included(bound), Bound::Unbounded),
                };
                filter_id_range_whole_dictionary(
                    ids,
                    anchors.count(),
                    anchor_id_range(anchors, lower, upper),
                    active_rows,
                    output_bitmap,
                );
                return Ok(());
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => (prefix, row_out_offsets, residuals),
        };
        if let Some(prefix) = prefix {
            let framed = PrefixFramed {
                prefix,
                row_out_offsets,
                residuals,
            };
            self.filter_compare_prefix(framed, query, active_rows, output_bitmap);
        } else {
            self.filter_compare_direct(
                row_out_offsets,
                residuals,
                query,
                active_rows,
                output_bitmap,
            );
        }
        Ok(())
    }

    fn filter_compare_prefix(
        &self,
        framed: PrefixFramed<'_>,
        query: RangeQuery<'_>,
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        match &framed.prefix.index {
            PrefixIndex::Stride8 { prefix_lens } => {
                self.filter_compare_stride8(framed, prefix_lens, query, active_rows, output_bitmap);
            }
            PrefixIndex::Dictionary { row_anchors } => {
                self.filter_compare_prefix_dictionary(
                    framed,
                    row_anchors,
                    query,
                    active_rows,
                    output_bitmap,
                );
            }
        }
    }

    fn eval_stride8_bound(
        &self,
        framed: PrefixFramed<'_>,
        query: RangeQuery<'_>,
        anchor: (usize, AnchorBoundOrder),
        row_index: usize,
        prefix_len: usize,
    ) -> bool {
        let (anchor_lcp, anchor_order) = anchor;
        let total_len = row_len(framed.row_out_offsets, row_index);
        match anchor_order {
            AnchorBoundOrder::DiffersAt(matched) if prefix_len > anchor_lcp => matched,
            AnchorBoundOrder::BoundIsPrefix if prefix_len >= query.bound.len() => {
                query.op.matches(total_len.cmp(&query.bound.len()))
            }
            _ if total_len == prefix_len => query.op.matches(Ordering::Less),
            _ => query.op.matches(self.residual_compare(
                framed.residuals,
                framed.row_out_offsets,
                row_index,
                prefix_len,
                query.bound,
            )),
        }
    }

    fn filter_between_stride8(
        &self,
        framed: PrefixFramed<'_>,
        prefix_lens: &[u16],
        bounds: BetweenBounds<'_>,
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        super::scan_stride8_groups(
            framed.prefix,
            prefix_lens,
            active_rows,
            output_bitmap,
            |anchor_slice| {
                let lower_lcp = lcp_len(anchor_slice, bounds.lower.bound);
                let lower_anchor = (
                    lower_lcp,
                    AnchorBoundOrder::new(anchor_slice, bounds.lower, lower_lcp),
                );
                (anchor_slice, lower_anchor, None)
            },
            |(anchor_slice, lower_anchor, upper_slot), row_index, prefix_len| {
                if !self.eval_stride8_bound(
                    framed,
                    bounds.lower,
                    *lower_anchor,
                    row_index,
                    prefix_len,
                ) {
                    return false;
                }
                let upper_anchor = *upper_slot.get_or_insert_with(|| {
                    let upper_lcp = lcp_len(anchor_slice, bounds.upper.bound);
                    (
                        upper_lcp,
                        AnchorBoundOrder::new(anchor_slice, bounds.upper, upper_lcp),
                    )
                });
                self.eval_stride8_bound(framed, bounds.upper, upper_anchor, row_index, prefix_len)
            },
        );
    }

    fn filter_compare_stride8(
        &self,
        framed: PrefixFramed<'_>,
        prefix_lens: &[u16],
        query: RangeQuery<'_>,
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        super::scan_stride8_groups(
            framed.prefix,
            prefix_lens,
            active_rows,
            output_bitmap,
            |anchor_slice| {
                let anchor_lcp = lcp_len(anchor_slice, query.bound);
                (
                    anchor_lcp,
                    AnchorBoundOrder::new(anchor_slice, query, anchor_lcp),
                )
            },
            |&mut anchor, row_index, prefix_len| {
                self.eval_stride8_bound(framed, query, anchor, row_index, prefix_len)
            },
        );
    }

    fn filter_compare_prefix_dictionary(
        &self,
        framed: PrefixFramed<'_>,
        row_anchors: &[u8],
        query: RangeQuery<'_>,
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        let PrefixFramed {
            prefix: prefix_frame,
            row_out_offsets,
            residuals,
        } = framed;
        let RangeQuery { op, bound } = query;
        let anchor_verdicts = filter_compare_prefix_verdicts(prefix_frame, query);
        if anchor_verdicts[..prefix_frame.anchors.count()]
            .iter()
            .all(|&verdict| verdict == ANCHOR_VERDICT_REJECT)
        {
            return;
        }
        active_rows.filter_into(output_bitmap, |row_index| {
            let anchor_id = usize::from(row_anchors[row_index]);
            match anchor_verdicts[anchor_id] {
                ANCHOR_VERDICT_REJECT => false,
                ANCHOR_VERDICT_ACCEPT => true,
                ANCHOR_VERDICT_LENGTH_DECIDES => {
                    op.matches(row_len(row_out_offsets, row_index).cmp(&bound.len()))
                }
                // `ANCHOR_VERDICT_UNDECIDED`, the only other code.
                _ => {
                    let prefix_len = prefix_frame.anchors.len_of(anchor_id);
                    op.matches(self.residual_compare(
                        residuals,
                        row_out_offsets,
                        row_index,
                        prefix_len,
                        bound,
                    ))
                }
            }
        });
    }

    fn filter_compare_direct(
        &self,
        row_out_offsets: &[u32],
        residuals: &ResidualData,
        query: RangeQuery<'_>,
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        let RangeQuery { op, bound } = query;
        let less_matches = op.matches(Ordering::Less);
        match residuals {
            ResidualData::Empty => {
                if less_matches {
                    active_rows.fill(output_bitmap);
                }
            }
            ResidualData::Raw {
                byte_offsets,
                payload,
            } => {
                let offsets_ref = byte_offsets.as_deref();
                active_rows.for_each(|row_index| {
                    let (payload_start, payload_end) =
                        raw_row_span(offsets_ref, row_out_offsets, row_index);
                    if op.matches(payload[payload_start..payload_end].cmp(bound)) {
                        set_bit(output_bitmap, row_index);
                    }
                });
            }
            ResidualData::Symbol {
                symbol_table,
                token_offsets,
                payload,
            } => filter_compare_direct_symbol(
                SymbolStream::new(symbol_table, token_offsets, payload),
                row_out_offsets,
                query,
                active_rows,
                output_bitmap,
            ),
            ResidualData::Radix(RadixResidual::Nibble16(residual)) => {
                self.filter_compare_direct_radix_first_byte(
                    row_out_offsets,
                    residual,
                    query,
                    active_rows,
                    output_bitmap,
                );
            }
            ResidualData::Radix(RadixResidual::Radix64(residual)) => {
                self.filter_compare_direct_radix_first_byte(
                    row_out_offsets,
                    residual,
                    query,
                    active_rows,
                    output_bitmap,
                );
            }
            ResidualData::Radix(RadixResidual::SkeletonNibble16(residual)) => {
                filter_compare_direct_skeleton(
                    residual,
                    row_out_offsets,
                    query,
                    active_rows,
                    output_bitmap,
                );
            }
        }
    }

    fn filter_compare_direct_radix_first_byte<A: PackedAlphabet>(
        &self,
        row_out_offsets: &[u32],
        residual: &PackedResidual<A>,
        query: RangeQuery<'_>,
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        let RangeQuery { op, bound } = query;
        let PackedResidual {
            alphabet,
            byte_offsets,
            payload,
            exceptions,
        } = residual;
        let alphabet = &**alphabet;
        let payload = payload.as_slice();
        let byte_offsets = byte_offsets.as_slice();
        let exceptions = exceptions.as_deref();
        let first_byte = |first_packed_byte| alphabet.first_decoded_byte(first_packed_byte);
        assert!(
            !bound.is_empty(),
            "filter_compare_inner answers an empty bound before scanning rows"
        );
        let first_bound_byte = bound[0];
        let less_matches = op.matches(Ordering::Less);
        let greater_matches = op.matches(Ordering::Greater);
        active_rows.filter_into(output_bitmap, |row_index| {
            let row_byte_len = row_len(row_out_offsets, row_index);
            if row_byte_len == 0 {
                return less_matches;
            }
            let (payload_start, payload_end) = (
                byte_offsets[row_index] as usize,
                byte_offsets[row_index + 1] as usize,
            );
            if payload_start == payload_end {
                return false;
            }
            match first_byte(payload[payload_start]).cmp(&first_bound_byte) {
                Ordering::Less => less_matches,
                Ordering::Greater => greater_matches,
                Ordering::Equal => compare_packed_tail(
                    alphabet,
                    &payload[payload_start..payload_end],
                    row_byte_len,
                    query,
                ),
            }
        });
        patch_filter_exceptions(exceptions, active_rows, output_bitmap, |raw| {
            op.matches(raw.cmp(bound))
        });
    }
}

fn filter_compare_direct_skeleton(
    residual: &SkeletonResidual,
    row_out_offsets: &[u32],
    query: RangeQuery<'_>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let RangeQuery { op, bound } = query;
    let exceptions = residual.exceptions.as_deref();
    assert!(
        !bound.is_empty(),
        "filter_compare_inner answers an empty bound before scanning rows"
    );
    let first_is_constant = (residual.skeleton.constant_mask() & 1) != 0;
    let constant_first_byte = residual.skeleton.template_bytes()[0];
    if first_is_constant && constant_first_byte != bound[0] {
        filter_compare_direct_skeleton_constant_first(
            constant_first_byte,
            query,
            exceptions,
            active_rows,
            output_bitmap,
        );
        return;
    }
    filter_compare_direct_skeleton_scan(
        residual,
        row_out_offsets,
        query,
        active_rows,
        output_bitmap,
    );
    patch_filter_exceptions(exceptions, active_rows, output_bitmap, |raw| {
        op.matches(raw.cmp(bound))
    });
}

/// Skeleton range filter row scan: a row's first byte decides it unless it equals the bound's
/// first byte, in which case the row is decoded and compared whole.
fn filter_compare_direct_skeleton_scan(
    residual: &SkeletonResidual,
    row_out_offsets: &[u32],
    query: RangeQuery<'_>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let RangeQuery { op, bound } = query;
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
    let less_matches = op.matches(Ordering::Less);
    let greater_matches = op.matches(Ordering::Greater);
    let first_bound_byte = bound[0];
    let first_is_constant = (skeleton.constant_mask() & 1) != 0;
    let constant_first_byte = skeleton.template_bytes()[0];
    let mut row_buffer = [0u8; 64];
    assert!(
        usize::from(skeleton.total_len()) <= row_buffer.len(),
        "skeleton rows are at most 64 bytes, so one stack buffer holds a decoded row"
    );
    let total_len = usize::from(skeleton.total_len());
    let packed_variable_len = usize::from(skeleton.variable_len()).div_ceil(2);
    dispatch!(Level::new(), simd => {
        let nibble_registers = NibbleSimdRegisters::load(simd, alphabet);
        let skeleton_registers = SkeletonSimdRegisters::load(simd, skeleton);
        active_rows.for_each(|row_index| {
            let (payload_start, payload_end) =
                skeleton_row_span(byte_offsets, packed_variable_len, row_index);
            if payload_start == payload_end {
                // `packed_variable_len == 0` is never true (`SkeletonTemplate::from_parts` keeps a
                // variable position), so this sets no bit: an unpacked row is NULL or an exception
                // patched afterwards. Deleting the branch, as the other skeleton filters did, cost
                // `3_UnsortedUrls` `lt` 8-9% through code layout (P6.15), so it stays.
                if packed_variable_len == 0
                    && row_len(row_out_offsets, row_index) == total_len
                    && exceptions
                        .and_then(|exception_store| exception_store.get(narrow(row_index)))
                        .is_none()
                    && op.matches(skeleton.template_bytes()[..total_len].cmp(bound))
                {
                    set_bit(output_bitmap, row_index);
                }
                return;
            }
            let first_row_byte = if first_is_constant {
                constant_first_byte
            } else {
                alphabet.digit_bytes()[usize::from(payload[payload_start] & NIBBLE_DIGIT_MASK)]
            };
            let matched = match first_row_byte.cmp(&first_bound_byte) {
                Ordering::Less => less_matches,
                Ordering::Greater => greater_matches,
                Ordering::Equal => {
                    skeleton.decode_row_simd(
                        simd,
                        &payload[payload_start..],
                        nibble_registers,
                        skeleton_registers,
                        &mut row_buffer,
                    );
                    op.matches(row_buffer[..total_len].cmp(bound))
                }
            };
            if matched {
                set_bit(output_bitmap, row_index);
            }
        });
    });
}

// Per-anchor range verdict codes of `filter_compare_prefix_verdicts`. Plain `u8` codes rather than
// an enum: an enum version measured 5-7% slower on the `PrefixDictionary` `lt` filter
// (5_NaturalText), so the codes stay bytes. `u8::from(bool)` yields REJECT or ACCEPT.
/// No row with this anchor matches.
const ANCHOR_VERDICT_REJECT: u8 = 0;
/// Every row with this anchor matches.
const ANCHOR_VERDICT_ACCEPT: u8 = 1;
/// The residual decides: compare the decoded row.
const ANCHOR_VERDICT_UNDECIDED: u8 = 2;
/// The anchor equals the bound, so the row length decides (`Le` / `Gt`): a row with nothing
/// past the anchor equals the bound, and any longer row sorts after it.
const ANCHOR_VERDICT_LENGTH_DECIDES: u8 = 3;
const _: () = assert!(ANCHOR_VERDICT_REJECT == 0 && ANCHOR_VERDICT_ACCEPT == 1);

/// Per-anchor range verdicts of a `PrefixDictionary` frame, indexed by anchor id: one of the
/// `ANCHOR_VERDICT_*` codes.
#[inline]
fn filter_compare_prefix_verdicts(prefix_frame: &PrefixFrame, query: RangeQuery<'_>) -> [u8; 256] {
    let RangeQuery { op, bound } = query;
    let mut anchor_verdicts = [ANCHOR_VERDICT_UNDECIDED; 256];
    assert!(
        prefix_frame.anchors.count() <= anchor_verdicts.len(),
        "a PrefixDictionary row stores its anchor id in one byte"
    );
    for (anchor_index, slot) in anchor_verdicts
        .iter_mut()
        .take(prefix_frame.anchors.count())
        .enumerate()
    {
        let anchor_slice = prefix_frame.anchors.slice(anchor_index);
        let common_len = anchor_slice.len().min(bound.len());
        *slot = match anchor_slice[..common_len].cmp(&bound[..common_len]) {
            Ordering::Less => u8::from(op.matches(Ordering::Less)),
            Ordering::Greater => u8::from(op.matches(Ordering::Greater)),
            Ordering::Equal if anchor_slice.len() > bound.len() => {
                u8::from(op.matches(Ordering::Greater))
            }
            Ordering::Equal if anchor_slice.len() == bound.len() => match op {
                RangeOp::Lt => ANCHOR_VERDICT_REJECT,
                RangeOp::Ge => ANCHOR_VERDICT_ACCEPT,
                RangeOp::Le | RangeOp::Gt => ANCHOR_VERDICT_LENGTH_DECIDES,
            },
            Ordering::Equal => ANCHOR_VERDICT_UNDECIDED,
        };
    }
    anchor_verdicts
}

fn filter_between_direct(
    residuals: &ResidualData,
    row_out_offsets: &[u32],
    bounds: BetweenBounds<'_>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) -> bool {
    match residuals {
        ResidualData::Empty => {
            if bounds.matches(b"") {
                active_rows.fill(output_bitmap);
            }
            true
        }
        ResidualData::Raw {
            byte_offsets,
            payload,
        } => {
            let offsets = byte_offsets.as_deref();
            active_rows.filter_into(output_bitmap, |row_index| {
                let (start, end) = raw_row_span(offsets, row_out_offsets, row_index);
                bounds.matches(&payload[start..end])
            });
            true
        }
        ResidualData::Symbol {
            symbol_table,
            token_offsets,
            payload,
        } => {
            filter_between_direct_symbol(
                SymbolStream {
                    symbol_table,
                    token_offsets,
                    payload,
                },
                row_out_offsets,
                bounds,
                active_rows,
                output_bitmap,
            );
            true
        }
        ResidualData::Radix(RadixResidual::Nibble16(packed))
            if !bounds.lower.bound.is_empty() && !bounds.upper.bound.is_empty() =>
        {
            filter_between_direct_packed(
                packed,
                row_out_offsets,
                bounds,
                active_rows,
                output_bitmap,
            );
            true
        }
        ResidualData::Radix(RadixResidual::Radix64(packed))
            if !bounds.lower.bound.is_empty() && !bounds.upper.bound.is_empty() =>
        {
            filter_between_direct_packed(
                packed,
                row_out_offsets,
                bounds,
                active_rows,
                output_bitmap,
            );
            true
        }
        ResidualData::Radix(RadixResidual::SkeletonNibble16(residual))
            if !bounds.lower.bound.is_empty() && !bounds.upper.bound.is_empty() =>
        {
            filter_between_direct_skeleton(residual, bounds, active_rows, output_bitmap);
            true
        }
        _ => false,
    }
}

/// Single-pass fused `Direct + Symbol` `BETWEEN`: intersects `lower` and `upper` first-token
/// verdicts in place, then scans the token stream once.
fn filter_between_direct_symbol(
    stream: SymbolStream<'_>,
    row_out_offsets: &[u32],
    bounds: BetweenBounds<'_>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let empty_matches = bounds
        .lower
        .op
        .matches(b"".as_slice().cmp(bounds.lower.bound))
        && bounds
            .upper
            .op
            .matches(b"".as_slice().cmp(bounds.upper.bound));
    let SymbolStream {
        symbol_table,
        payload,
        ..
    } = stream;
    with_scratch(&VERDICT_SCRATCH, |verdict_buffer| {
        match bounds.lower.op {
            RangeOp::Ge => {
                let _ = symbol_table.build_ge_verdicts(bounds.lower.bound, verdict_buffer);
            }
            RangeOp::Gt => {
                let _ = symbol_table.build_gt_verdicts(bounds.lower.bound, verdict_buffer);
            }
            RangeOp::Lt | RangeOp::Le => unreachable!("lower_query is always Ge or Gt"),
        }
        symbol_table.intersect_upper_verdicts(
            bounds.upper.bound,
            matches!(bounds.upper.op, RangeOp::Le),
            verdict_buffer,
        );
        if !empty_matches && symbol_table.all_verdicts_rejected(verdict_buffer) {
            return;
        }
        scan_symbol_verdicts(
            stream,
            TokenVerdicts::first(verdict_buffer),
            active_rows,
            output_bitmap,
            |row_index| (row_len(row_out_offsets, row_index) == 0).then_some(empty_matches),
            |tokens| {
                bounds.lower.op.matches(symbol_early_exit_compare(
                    symbol_table,
                    payload,
                    tokens.clone(),
                    bounds.lower.bound,
                )) && bounds.upper.op.matches(symbol_early_exit_compare(
                    symbol_table,
                    payload,
                    tokens,
                    bounds.upper.bound,
                ))
            },
        );
    });
}

/// Compare bytes `1..` of a packed radix row whose first byte already matched `query.bound[0]`.
#[inline(always)]
fn compare_packed_tail<A: PackedAlphabet>(
    alphabet: &A,
    compressed: &[u8],
    row_byte_len: usize,
    query: RangeQuery<'_>,
) -> bool {
    let compare_len = row_byte_len.min(query.bound.len());
    for (byte_index, &bound_byte) in query.bound[1..compare_len].iter().enumerate() {
        let order = alphabet
            .byte_at_index(compressed, byte_index + 1)
            .cmp(&bound_byte);
        if order != Ordering::Equal {
            return query.op.matches(order);
        }
    }
    query.op.matches(row_byte_len.cmp(&query.bound.len()))
}

/// Single-pass fused `Direct + Nibble16/Radix64` `BETWEEN`: compares byte 0 against both bounds
/// and patches PFOR exceptions once.
fn filter_between_direct_packed<A: PackedAlphabet>(
    residual: &PackedResidual<A>,
    row_out_offsets: &[u32],
    bounds: BetweenBounds<'_>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let alphabet = &*residual.alphabet;
    let byte_offsets = residual.byte_offsets.as_slice();
    let payload = residual.payload.as_slice();
    let exceptions = residual.exceptions.as_deref();
    let lower_b0 = bounds.lower.bound[0];
    let upper_b0 = bounds.upper.bound[0];
    active_rows.filter_into(output_bitmap, |row_index| {
        let row_byte_len = row_len(row_out_offsets, row_index);
        if row_byte_len == 0 {
            return false;
        }
        let (payload_start, payload_end) = (
            byte_offsets[row_index] as usize,
            byte_offsets[row_index + 1] as usize,
        );
        if payload_start == payload_end {
            return false;
        }
        let compressed = &payload[payload_start..payload_end];
        let first_byte = alphabet.first_decoded_byte(compressed[0]);
        if first_byte < lower_b0 || first_byte > upper_b0 {
            return false;
        }
        if first_byte > lower_b0 && first_byte < upper_b0 {
            return true;
        }
        let lower_ok = first_byte > lower_b0
            || compare_packed_tail(alphabet, compressed, row_byte_len, bounds.lower);
        lower_ok
            && (first_byte < upper_b0
                || compare_packed_tail(alphabet, compressed, row_byte_len, bounds.upper))
    });
    patch_filter_exceptions(exceptions, active_rows, output_bitmap, |raw| {
        bounds.lower.op.matches(raw.cmp(bounds.lower.bound))
            && bounds.upper.op.matches(raw.cmp(bounds.upper.bound))
    });
}

/// Single-pass fused `Direct + SkeletonNibble16` `BETWEEN`: decides rows from their first byte
/// when possible, decodes undecided rows at most once, and patches PFOR exceptions once.
fn filter_between_direct_skeleton(
    residual: &SkeletonResidual,
    bounds: BetweenBounds<'_>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let exceptions = residual.exceptions.as_deref();
    let lower_b0 = bounds.lower.bound[0];
    let upper_b0 = bounds.upper.bound[0];
    let first_is_constant = (residual.skeleton.constant_mask() & 1) != 0;
    let constant_first_byte = residual.skeleton.template_bytes()[0];
    if first_is_constant {
        if constant_first_byte < lower_b0 || constant_first_byte > upper_b0 {
            patch_filter_exceptions(exceptions, active_rows, output_bitmap, |raw| {
                bounds.matches(raw)
            });
            return;
        }
        if constant_first_byte > lower_b0 && constant_first_byte < upper_b0 {
            active_rows.fill(output_bitmap);
            if let Some(exception_store) = exceptions {
                for (row_index, raw) in exception_store.iter() {
                    if active_rows.contains(row_index) && !bounds.matches(raw) {
                        clear_bit(output_bitmap, row_index);
                    }
                }
            }
            return;
        }
    }
    filter_between_direct_skeleton_scan(residual, bounds, active_rows, output_bitmap);
    patch_filter_exceptions(exceptions, active_rows, output_bitmap, |raw| {
        bounds.matches(raw)
    });
}

/// Row scan for fused `Direct + SkeletonNibble16` `BETWEEN`: each row is decoded at most once
/// (only when its first byte equals `lower_b0` or `upper_b0`).
fn filter_between_direct_skeleton_scan(
    residual: &SkeletonResidual,
    bounds: BetweenBounds<'_>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let SkeletonResidual {
        alphabet,
        skeleton,
        byte_offsets,
        payload,
        ..
    } = residual;
    let alphabet = &**alphabet;
    let skeleton = &**skeleton;
    let payload = payload.as_slice();
    let byte_offsets = byte_offsets.as_deref();
    let lower_b0 = bounds.lower.bound[0];
    let upper_b0 = bounds.upper.bound[0];
    let first_is_constant = (skeleton.constant_mask() & 1) != 0;
    let constant_first_byte = skeleton.template_bytes()[0];
    let mut row_buffer = [0u8; 64];
    assert!(
        usize::from(skeleton.total_len()) <= row_buffer.len(),
        "skeleton rows are at most 64 bytes, so one stack buffer holds a decoded row"
    );
    let total_len = usize::from(skeleton.total_len());
    let packed_variable_len = usize::from(skeleton.variable_len()).div_ceil(2);
    dispatch!(Level::new(), simd => {
        let nibble_registers = NibbleSimdRegisters::load(simd, alphabet);
        let skeleton_registers = SkeletonSimdRegisters::load(simd, skeleton);
        active_rows.filter_into(output_bitmap, |row_index| {
            let (payload_start, payload_end) =
                skeleton_row_span(byte_offsets, packed_variable_len, row_index);
            if payload_start == payload_end {
                return false;
            }
            let first_row_byte = if first_is_constant {
                constant_first_byte
            } else {
                alphabet.digit_bytes()[usize::from(payload[payload_start] & NIBBLE_DIGIT_MASK)]
            };
            if first_row_byte < lower_b0 || first_row_byte > upper_b0 {
                return false;
            }
            if first_row_byte > lower_b0 && first_row_byte < upper_b0 {
                return true;
            }
            skeleton.decode_row_simd(
                simd,
                &payload[payload_start..],
                nibble_registers,
                skeleton_registers,
                &mut row_buffer,
            );
            let decoded = &row_buffer[..total_len];
            let lower_ok = first_row_byte > lower_b0
                || bounds.lower.op.matches(decoded.cmp(bounds.lower.bound));
            lower_ok
                && (first_row_byte < upper_b0
                    || bounds.upper.op.matches(decoded.cmp(bounds.upper.bound)))
        });
    });
}

/// `Direct` `Symbol` range filter: per-symbol verdicts decide most rows from their first token.
fn filter_compare_direct_symbol(
    stream: SymbolStream<'_>,
    row_out_offsets: &[u32],
    query: RangeQuery<'_>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let RangeQuery { op, bound } = query;
    let less_matches = op.matches(Ordering::Less);
    let SymbolStream {
        symbol_table,
        payload,
        ..
    } = stream;
    with_scratch(&VERDICT_SCRATCH, |verdict_buffer| {
        let verdicts = match op {
            RangeOp::Lt => symbol_table.build_lt_verdicts(bound, verdict_buffer),
            RangeOp::Le => symbol_table.build_le_verdicts(bound, verdict_buffer),
            RangeOp::Gt => symbol_table.build_gt_verdicts(bound, verdict_buffer),
            RangeOp::Ge => symbol_table.build_ge_verdicts(bound, verdict_buffer),
        };
        if !less_matches && symbol_table.all_verdicts_rejected(verdicts) {
            return;
        }
        scan_symbol_verdicts(
            stream,
            TokenVerdicts::first(verdicts),
            active_rows,
            output_bitmap,
            |row_index| (row_len(row_out_offsets, row_index) == 0).then_some(less_matches),
            |tokens| {
                op.matches(symbol_early_exit_compare(
                    symbol_table,
                    payload,
                    tokens,
                    bound,
                ))
            },
        );
    });
}

/// Skeleton range filter when every row's first byte is the same constant and differs from the
/// bound's first byte: that byte decides every row, and only exception rows can differ.
fn filter_compare_direct_skeleton_constant_first(
    constant_first_byte: u8,
    query: RangeQuery<'_>,
    exceptions: Option<&RadixExceptions>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let RangeQuery { op, bound } = query;
    let first_bound_byte = bound[0];
    if op.matches(constant_first_byte.cmp(&first_bound_byte)) {
        active_rows.fill(output_bitmap);
        if let Some(exception_store) = exceptions {
            for (row_index, raw) in exception_store.iter() {
                if active_rows.contains(row_index) && !op.matches(raw.cmp(bound)) {
                    clear_bit(output_bitmap, row_index);
                }
            }
        }
    } else {
        patch_filter_exceptions(exceptions, active_rows, output_bitmap, |raw| {
            op.matches(raw.cmp(bound))
        });
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Bound;

    use crate::{AnchorMode, EncodeInput, EncodeOptions, FrseCodec, ResidualMode};

    fn xorshift(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    type ByteInterval<'a> = (Bound<&'a [u8]>, Bound<&'a [u8]>);

    const TEST_MASK: [u64; 4] = [
        0xAAAA_5555_AAAA_5555,
        0x0F0F_F0F0_3333_CCCC,
        0x5555_AAAA_00FF_FF00,
        0xFFFF_0000_F0F0_0F0F,
    ];

    fn verify_between_cases(
        block: &crate::FrseBlock,
        rows: &[Option<Vec<u8>>],
        intervals: &[ByteInterval<'_>],
        masks: &[Option<&[u64]>],
    ) {
        let mut bm = Vec::new();
        for &sel in masks {
            let mut filter = block.filter();
            if let Some(m) = sel {
                filter = filter.with_selection_mask(m);
            }
            for &(lower, upper) in intervals {
                filter.between(lower, upper, &mut bm).unwrap();
                let mut expected = vec![0u64; rows.len().div_ceil(64)];
                for (i, r) in rows.iter().enumerate() {
                    let active = sel.is_none_or(|m| (m[i / 64] >> (i % 64)) & 1 != 0);
                    if active
                        && r.as_deref().is_some_and(|row| {
                            let lo_ok = match lower {
                                Bound::Included(b) => row >= b,
                                Bound::Excluded(b) => row > b,
                                Bound::Unbounded => true,
                            };
                            let hi_ok = match upper {
                                Bound::Included(b) => row <= b,
                                Bound::Excluded(b) => row < b,
                                Bound::Unbounded => true,
                            };
                            lo_ok && hi_ok
                        })
                    {
                        expected[i / 64] |= 1u64 << (i % 64);
                    }
                }
                assert_eq!(
                    bm,
                    expected,
                    "between({lower:?}, {upper:?}) sel={}",
                    sel.is_some()
                );
            }
        }
    }

    fn encode_optional(rows: &[Option<Vec<u8>>]) -> crate::FrseBlock {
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
        FrseCodec::default()
            .encode_with(
                EncodeInput::slices(&slices).with_validity(&val),
                EncodeOptions::new(),
            )
            .expect("encode")
    }

    #[test]
    fn direct_skeleton_nibble16_between_variable_first_byte() {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let masks = [None, Some(TEST_MASK.as_slice())];
        let lo = b"40000000-0000-0000-0000-000000000000".as_slice();
        let hi = b"bfffffff-ffff-ffff-ffff-ffffffffffff".as_slice();
        let narrow_lo = b"84000000-0000-0000-0000-000000000000".as_slice();
        let narrow_hi = b"87ffffff-ffff-ffff-ffff-ffffffffffff".as_slice();

        for with_exceptions in [false, true] {
            let mut rng = 0x1234_5678_9abc_def0u64;
            let mut uuids: Vec<Option<Vec<u8>>> = (0..256usize)
                .map(|i| {
                    if i % 19 == 0 {
                        return None;
                    }
                    let mut s = [0u8; 36];
                    let mut pos = 0;
                    for _ in 0..32 {
                        if matches!(pos, 8 | 13 | 18 | 23) {
                            s[pos] = b'-';
                            pos += 1;
                        }
                        s[pos] = HEX[(xorshift(&mut rng) & 0xF) as usize];
                        pos += 1;
                    }
                    Some(s.to_vec())
                })
                .collect();
            uuids[5] = Some(lo.to_vec());
            uuids[6] = Some(hi.to_vec());
            uuids[7] = Some(narrow_lo.to_vec());
            if with_exceptions {
                uuids[10] = Some(b"".to_vec());
                uuids[20] = Some(b"5555-exception-in-range".to_vec());
                uuids[30] = Some(b"84000000-exception-narrow".to_vec());
                uuids[40] = Some(b"zzzz-exception-high".to_vec());
            }
            let block = encode_optional(&uuids);
            assert_eq!(block.anchor_mode(), AnchorMode::Direct);
            assert_eq!(block.residual_mode(), ResidualMode::SkeletonNibble16);
            verify_between_cases(
                &block,
                &uuids,
                &[
                    (Bound::Included(lo), Bound::Included(hi)),
                    (Bound::Excluded(lo), Bound::Included(hi)),
                    (Bound::Included(lo), Bound::Excluded(hi)),
                    (Bound::Excluded(lo), Bound::Excluded(hi)),
                    (Bound::Included(narrow_lo), Bound::Included(narrow_hi)),
                    (Bound::Excluded(narrow_lo), Bound::Excluded(narrow_hi)),
                    (Bound::Included(lo), Bound::Included(lo)),
                    (Bound::Excluded(lo), Bound::Included(lo)),
                    (Bound::Included(hi), Bound::Included(lo)),
                    (Bound::Included(b"".as_slice()), Bound::Included(lo)),
                    (Bound::Excluded(b"".as_slice()), Bound::Included(lo)),
                    (Bound::Unbounded, Bound::Included(lo)),
                    (Bound::Included(hi), Bound::Unbounded),
                    (Bound::Unbounded, Bound::Unbounded),
                    (
                        Bound::Included(b"0".as_slice()),
                        Bound::Included(b"z".as_slice()),
                    ),
                    (
                        Bound::Included(b"x".as_slice()),
                        Bound::Included(b"z".as_slice()),
                    ),
                ],
                &masks,
            );
        }
    }

    #[test]
    fn direct_skeleton_nibble16_between_constant_first_byte() {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let masks = [None, Some(TEST_MASK.as_slice())];

        for with_exceptions in [false, true] {
            let mut rng = 0xfeed_face_dead_beefu64;
            let mut prefixed: Vec<Option<Vec<u8>>> = (0..256usize)
                .map(|i| {
                    if i % 23 == 0 {
                        return None;
                    }
                    let mut s = [0u8; 20];
                    s[0] = b'#';
                    for (pos, slot) in s.iter_mut().enumerate().skip(1) {
                        *slot = if pos == 9 || pos == 14 {
                            b'-'
                        } else {
                            HEX[(xorshift(&mut rng) & 0xF) as usize]
                        };
                    }
                    Some(s.to_vec())
                })
                .collect();
            prefixed[4] = Some(b"#40000000-0000-00000".to_vec());
            if with_exceptions {
                prefixed[11] = Some(b"!low-exception".to_vec());
                prefixed[22] = Some(b"#50000000-exc".to_vec());
                prefixed[33] = Some(b"~high-exception".to_vec());
            }
            let const_block = encode_optional(&prefixed);
            assert_eq!(const_block.anchor_mode(), AnchorMode::Direct);
            assert_eq!(const_block.residual_mode(), ResidualMode::SkeletonNibble16);
            verify_between_cases(
                &const_block,
                &prefixed,
                &[
                    (
                        Bound::Included(b"!".as_slice()),
                        Bound::Included(b"~".as_slice()),
                    ),
                    (
                        Bound::Excluded(b"!".as_slice()),
                        Bound::Excluded(b"~".as_slice()),
                    ),
                    (
                        Bound::Included(b"a".as_slice()),
                        Bound::Included(b"z".as_slice()),
                    ),
                    (
                        Bound::Included(b" ".as_slice()),
                        Bound::Included(b"\"".as_slice()),
                    ),
                    (
                        Bound::Included(b"#40000000-0000-00000".as_slice()),
                        Bound::Included(b"#bfffffff-ffff-fffff".as_slice()),
                    ),
                    (
                        Bound::Excluded(b"#40000000-0000-00000".as_slice()),
                        Bound::Excluded(b"#bfffffff-ffff-fffff".as_slice()),
                    ),
                ],
                &masks,
            );
        }
    }
}
