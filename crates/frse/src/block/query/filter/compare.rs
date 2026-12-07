//! Ordered lexicographic comparisons and range filters (`<`, `<=`, `>`, `>=`, `BETWEEN`).

use std::cmp::Ordering;

use fearless_simd::{Level, dispatch};

use super::patch_filter_exceptions;
use super::whole_dictionary::filter_id_range_whole_dictionary;
use crate::block::{
    BlockData, FrseBlock, PackedResidual, PrefixFrame, PrefixIndex, RadixResidual, ResidualData,
    STRIDE8_ROWS, SkeletonResidual, raw_row_span, row_len, skeleton_row_span,
};
use crate::codecs::radix::{NibbleSimdRegisters, PackedAlphabet, SkeletonSimdRegisters};
use crate::codecs::symbol::{
    SymbolStream, Verdict, scan_symbol_verdicts, symbol_early_exit_compare,
};
use crate::errors::RowError;
use crate::util::bitmap::{ActiveRows, clear_bit, init_bitmap, set_bit};
use crate::util::bytes::lcp_len;
use crate::util::narrow;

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

/// Check whether cached block zone-map bounds `(min_val, max_val)` decisively resolve
/// `row <op> bound`.
#[inline]
fn zone_map_compare_verdict(op: RangeOp, bound: &[u8], min_val: &[u8], max_val: &[u8]) -> Verdict {
    match op {
        RangeOp::Lt => {
            if min_val >= bound {
                Verdict::Reject
            } else if max_val < bound {
                Verdict::Accept
            } else {
                Verdict::Undecided
            }
        }
        RangeOp::Le => {
            if min_val > bound {
                Verdict::Reject
            } else if max_val <= bound {
                Verdict::Accept
            } else {
                Verdict::Undecided
            }
        }
        RangeOp::Gt => {
            if max_val <= bound {
                Verdict::Reject
            } else if min_val > bound {
                Verdict::Accept
            } else {
                Verdict::Undecided
            }
        }
        RangeOp::Ge => {
            if max_val < bound {
                Verdict::Reject
            } else if min_val >= bound {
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
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(num_rows / 64)` words.
    pub fn filter_lt(
        &self,
        bound: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        self.filter_compare_inner(RangeOp::Lt, bound, selection_mask, output_bitmap)
    }

    /// Vectorized compressed-domain range filter (`row <= bound`) with optional selection-mask
    /// pushdown `selection_mask` and SQL `NULL` exclusion.
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(num_rows / 64)` words.
    pub fn filter_le(
        &self,
        bound: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        self.filter_compare_inner(RangeOp::Le, bound, selection_mask, output_bitmap)
    }

    /// Vectorized compressed-domain range filter (`row > bound`) with optional selection-mask
    /// pushdown `selection_mask` and SQL `NULL` exclusion.
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(num_rows / 64)` words.
    pub fn filter_gt(
        &self,
        bound: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        self.filter_compare_inner(RangeOp::Gt, bound, selection_mask, output_bitmap)
    }

    /// Vectorized compressed-domain range filter (`row >= bound`) with optional selection-mask
    /// pushdown `selection_mask` and SQL `NULL` exclusion.
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(num_rows / 64)` words.
    pub fn filter_ge(
        &self,
        bound: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        self.filter_compare_inner(RangeOp::Ge, bound, selection_mask, output_bitmap)
    }

    /// Vectorized compressed-domain interval filter (`lower <=/< row <=/< upper`) with optional
    /// selection-mask pushdown `selection_mask` and SQL `NULL` exclusion.
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(num_rows / 64)` words.
    pub fn filter_between(
        &self,
        lower: &[u8],
        upper: &[u8],
        inclusive_lower: bool,
        inclusive_upper: bool,
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        let active_rows = self.active_rows(selection_mask)?;
        if !init_bitmap(output_bitmap, self.num_rows as usize) || self.valid_count() == 0 {
            return Ok(());
        }
        match lower.cmp(upper) {
            Ordering::Greater => return Ok(()),
            Ordering::Equal => {
                if inclusive_lower && inclusive_upper {
                    self.filter_eq(lower, selection_mask, output_bitmap)?;
                }
                return Ok(());
            }
            Ordering::Less => {}
        }
        // O(1) zone-map reject if bounds are already cached or wire-loaded.
        if let Some((min_val, max_val)) = self.cached_zone_map_bounds() {
            if max_val < lower || (!inclusive_lower && max_val == lower) {
                return Ok(());
            }
            if min_val > upper || (!inclusive_upper && min_val == upper) {
                return Ok(());
            }
        }
        if let BlockData::WholeDictionary { anchors, ids, .. } = &self.data {
            let lo = anchors.partition_point(|anchor_slice| {
                if inclusive_lower {
                    anchor_slice < lower
                } else {
                    anchor_slice <= lower
                }
            });
            let hi = anchors.partition_point(|anchor_slice| {
                if inclusive_upper {
                    anchor_slice <= upper
                } else {
                    anchor_slice < upper
                }
            });
            filter_id_range_whole_dictionary(
                ids,
                anchors.count(),
                lo,
                hi,
                active_rows,
                output_bitmap,
            );
            return Ok(());
        }
        let mut lower_mask = Vec::new();
        if inclusive_lower {
            self.filter_ge(lower, selection_mask, &mut lower_mask)?;
        } else {
            self.filter_gt(lower, selection_mask, &mut lower_mask)?;
        }
        if inclusive_upper {
            self.filter_le(upper, Some(&lower_mask), output_bitmap)
        } else {
            self.filter_lt(upper, Some(&lower_mask), output_bitmap)
        }
    }

    /// Unified compressed-domain range engine powering `filter_lt`, `filter_le`, `filter_gt`,
    /// and `filter_ge`.
    fn filter_compare_inner(
        &self,
        op: RangeOp,
        bound: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        let active_rows = self.active_rows(selection_mask)?;
        if !init_bitmap(output_bitmap, self.num_rows as usize) || self.valid_count() == 0 {
            return Ok(());
        }
        if bound.is_empty() {
            match op {
                RangeOp::Lt => {}
                RangeOp::Le => {
                    self.filter_eq(b"", selection_mask, output_bitmap)?;
                }
                RangeOp::Ge => active_rows.fill(output_bitmap),
                RangeOp::Gt => {
                    self.filter_ne(b"", selection_mask, output_bitmap)?;
                }
            }
            return Ok(());
        }
        if let Some((min_val, max_val)) = self.cached_zone_map_bounds() {
            match zone_map_compare_verdict(op, bound, min_val, max_val) {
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
                let (lo, hi) = match op {
                    RangeOp::Lt => (
                        0,
                        anchors.partition_point(|anchor_slice| anchor_slice < bound),
                    ),
                    RangeOp::Le => (
                        0,
                        anchors.partition_point(|anchor_slice| anchor_slice <= bound),
                    ),
                    RangeOp::Gt => (
                        anchors.partition_point(|anchor_slice| anchor_slice <= bound),
                        anchors.count(),
                    ),
                    RangeOp::Ge => (
                        anchors.partition_point(|anchor_slice| anchor_slice < bound),
                        anchors.count(),
                    ),
                };
                filter_id_range_whole_dictionary(
                    ids,
                    anchors.count(),
                    lo,
                    hi,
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
        if let Some(prefix_frame) = prefix {
            self.filter_compare_prefix(
                prefix_frame,
                row_out_offsets,
                op,
                bound,
                active_rows,
                output_bitmap,
            );
        } else {
            self.filter_compare_direct(
                row_out_offsets,
                residuals,
                op,
                bound,
                active_rows,
                output_bitmap,
            );
        }
        Ok(())
    }

    fn filter_compare_prefix(
        &self,
        prefix_frame: &PrefixFrame,
        row_out_offsets: &[u32],
        op: RangeOp,
        bound: &[u8],
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        let mut row_buf = Vec::new();
        match &prefix_frame.index {
            PrefixIndex::Stride8 { prefix_lens } => {
                for group_idx in 0..prefix_frame.anchors.count() {
                    let anchor_slice = prefix_frame.anchors.slice(group_idx);
                    let anchor_lcp = lcp_len(anchor_slice, bound);
                    let base_row = group_idx * STRIDE8_ROWS;
                    let end_row = (base_row + STRIDE8_ROWS).min(self.num_rows as usize);
                    for (row_offset, &row_prefix_len) in
                        prefix_lens[base_row..end_row].iter().enumerate()
                    {
                        let row_idx = base_row + row_offset;
                        if !active_rows.contains(row_idx) {
                            continue;
                        }
                        let prefix_len = usize::from(row_prefix_len);
                        let matched = if anchor_lcp < anchor_slice.len() && anchor_lcp < bound.len()
                        {
                            if prefix_len > anchor_lcp {
                                op.matches(anchor_slice[anchor_lcp].cmp(&bound[anchor_lcp]))
                            } else if row_len(row_out_offsets, row_idx) == prefix_len {
                                op.matches(Ordering::Less)
                            } else {
                                op.matches(self.compare_bound_valid_buffer(
                                    row_idx,
                                    bound,
                                    &mut row_buf,
                                ))
                            }
                        } else if anchor_lcp == bound.len() && prefix_len >= bound.len() {
                            op.matches(row_len(row_out_offsets, row_idx).cmp(&bound.len()))
                        } else if row_len(row_out_offsets, row_idx) == prefix_len {
                            op.matches(Ordering::Less)
                        } else {
                            op.matches(self.compare_bound_valid_buffer(
                                row_idx,
                                bound,
                                &mut row_buf,
                            ))
                        };
                        if matched {
                            set_bit(output_bitmap, row_idx);
                        }
                    }
                }
            }
            PrefixIndex::Dictionary { row_anchors } => {
                // 0 = Reject, 1 = Accept, 2 = Undecided, 3 = CheckLenEqBound (for Le/Gt when anchor == bound).
                let mut anchor_verdicts = [2u8; 256];
                assert!(
                    prefix_frame.anchors.count() <= anchor_verdicts.len(),
                    "a PrefixDictionary row stores its anchor id in one byte"
                );
                for (anchor_idx, slot) in anchor_verdicts
                    .iter_mut()
                    .take(prefix_frame.anchors.count())
                    .enumerate()
                {
                    let anchor_slice = prefix_frame.anchors.slice(anchor_idx);
                    let common_len = anchor_slice.len().min(bound.len());
                    *slot = match anchor_slice[..common_len].cmp(&bound[..common_len]) {
                        Ordering::Less => u8::from(op.matches(Ordering::Less)),
                        Ordering::Greater => u8::from(op.matches(Ordering::Greater)),
                        Ordering::Equal if anchor_slice.len() > bound.len() => {
                            u8::from(op.matches(Ordering::Greater))
                        }
                        Ordering::Equal if anchor_slice.len() == bound.len() => match op {
                            RangeOp::Lt => 0,
                            RangeOp::Ge => 1,
                            RangeOp::Le | RangeOp::Gt => 3,
                        },
                        Ordering::Equal => 2,
                    };
                }
                let bound_len = bound.len();
                active_rows.for_each(|row_idx| {
                    match anchor_verdicts[usize::from(row_anchors[row_idx])] {
                        0 => {}
                        1 => set_bit(output_bitmap, row_idx),
                        3 => {
                            if op.matches(row_len(row_out_offsets, row_idx).cmp(&bound_len)) {
                                set_bit(output_bitmap, row_idx);
                            }
                        }
                        _ => {
                            if op.matches(self.compare_bound_valid_buffer(
                                row_idx,
                                bound,
                                &mut row_buf,
                            )) {
                                set_bit(output_bitmap, row_idx);
                            }
                        }
                    }
                });
            }
        }
    }

    fn filter_compare_direct(
        &self,
        row_out_offsets: &[u32],
        residuals: &ResidualData,
        op: RangeOp,
        bound: &[u8],
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        let less_matches = op.matches(Ordering::Less);
        match residuals {
            ResidualData::Empty => {
                if less_matches {
                    active_rows.fill(output_bitmap);
                }
            }
            ResidualData::Raw { offsets, payload } => {
                let offsets_ref = offsets.as_deref();
                active_rows.for_each(|row_idx| {
                    let (payload_start, payload_end) =
                        raw_row_span(offsets_ref, row_out_offsets, row_idx);
                    if op.matches(payload[payload_start..payload_end].cmp(bound)) {
                        set_bit(output_bitmap, row_idx);
                    }
                });
            }
            ResidualData::Symbol {
                symbol_table,
                token_offsets,
                payload,
            } => {
                let verdicts = match op {
                    RangeOp::Lt => symbol_table.build_lt_verdicts(bound),
                    RangeOp::Le => symbol_table.build_le_verdicts(bound),
                    RangeOp::Gt => symbol_table.build_gt_verdicts(bound),
                    RangeOp::Ge => symbol_table.build_ge_verdicts(bound),
                };
                scan_symbol_verdicts(
                    SymbolStream::new(symbol_table, token_offsets, payload),
                    &verdicts,
                    active_rows,
                    false,
                    output_bitmap,
                    |row_idx| (row_len(row_out_offsets, row_idx) == 0).then_some(less_matches),
                    |token_start, token_end| {
                        op.matches(symbol_early_exit_compare(
                            symbol_table,
                            payload,
                            token_start,
                            token_end,
                            bound,
                        ))
                    },
                );
            }
            ResidualData::Radix(RadixResidual::Nibble16(residual)) => {
                self.filter_compare_direct_radix_first_byte(
                    row_out_offsets,
                    residual,
                    op,
                    bound,
                    active_rows,
                    output_bitmap,
                );
            }
            ResidualData::Radix(RadixResidual::Radix64(residual)) => {
                self.filter_compare_direct_radix_first_byte(
                    row_out_offsets,
                    residual,
                    op,
                    bound,
                    active_rows,
                    output_bitmap,
                );
            }
            ResidualData::Radix(RadixResidual::SkeletonNibble16(residual)) => {
                filter_compare_direct_skeleton(
                    residual,
                    row_out_offsets,
                    op,
                    bound,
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
        op: RangeOp,
        bound: &[u8],
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        let PackedResidual {
            alphabet,
            offsets,
            payload,
            exceptions,
        } = residual;
        let alphabet = &**alphabet;
        let payload = payload.as_slice();
        let offsets = offsets.as_slice();
        let exceptions = exceptions.as_deref();
        let first_byte = |first_packed_byte| alphabet.first_decoded_byte(first_packed_byte);
        assert!(
            !bound.is_empty(),
            "filter_compare_inner answers an empty bound before scanning rows"
        );
        let first_bound_byte = bound[0];
        let less_matches = op.matches(Ordering::Less);
        let greater_matches = op.matches(Ordering::Greater);
        let mut row_buf = Vec::new();
        active_rows.for_each(|row_idx| {
            if row_len(row_out_offsets, row_idx) == 0 {
                if less_matches {
                    set_bit(output_bitmap, row_idx);
                }
                return;
            }
            let (payload_start, payload_end) =
                (offsets[row_idx] as usize, offsets[row_idx + 1] as usize);
            if payload_start == payload_end {
                return;
            }
            let matched = match first_byte(payload[payload_start]).cmp(&first_bound_byte) {
                Ordering::Less => less_matches,
                Ordering::Greater => greater_matches,
                Ordering::Equal => {
                    op.matches(self.compare_bound_valid_buffer(row_idx, bound, &mut row_buf))
                }
            };
            if matched {
                set_bit(output_bitmap, row_idx);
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
    op: RangeOp,
    bound: &[u8],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let SkeletonResidual {
        alphabet,
        skeleton,
        offsets,
        payload,
        exceptions,
    } = residual;
    let alphabet = &**alphabet;
    let skeleton = &**skeleton;
    let payload = payload.as_slice();
    let offsets = offsets.as_deref();
    let exceptions = exceptions.as_deref();
    let less_matches = op.matches(Ordering::Less);
    let greater_matches = op.matches(Ordering::Greater);
    assert!(
        !bound.is_empty(),
        "filter_compare_inner answers an empty bound before scanning rows"
    );
    let first_bound_byte = bound[0];
    let first_is_const = (skeleton.constant_mask & 1) != 0;
    let const_first_byte = skeleton.template_bytes[0];
    if first_is_const && const_first_byte != first_bound_byte {
        if op.matches(const_first_byte.cmp(&first_bound_byte)) {
            active_rows.fill(output_bitmap);
            if let Some(exc_store) = exceptions {
                for (row_idx, raw) in exc_store.iter() {
                    if active_rows.contains(row_idx) && !op.matches(raw.cmp(bound)) {
                        clear_bit(output_bitmap, row_idx);
                    }
                }
            }
        } else {
            patch_filter_exceptions(exceptions, active_rows, output_bitmap, |raw| {
                op.matches(raw.cmp(bound))
            });
        }
        return;
    }
    let mut row_buf = [0u8; 64];
    assert!(
        usize::from(skeleton.total_len) <= row_buf.len(),
        "skeleton rows are at most 64 bytes, so one stack buffer holds a decoded row"
    );
    let total_len = usize::from(skeleton.total_len);
    let packed_var_len = usize::from(skeleton.variable_len).div_ceil(2);
    dispatch!(Level::new(), simd => {
        let nibble_regs = NibbleSimdRegisters::load(simd, alphabet);
        let skeleton_regs = SkeletonSimdRegisters::load(simd, skeleton);
        active_rows.for_each(|row_idx| {
            let (payload_start, payload_end) =
                skeleton_row_span(offsets, packed_var_len, row_idx);
            if payload_start == payload_end {
                if packed_var_len == 0
                    && row_len(row_out_offsets, row_idx) == total_len
                    && exceptions.and_then(|exc_store| exc_store.get(narrow(row_idx))).is_none()
                    && op.matches(skeleton.template_bytes[..total_len].cmp(bound))
                {
                    set_bit(output_bitmap, row_idx);
                }
                return;
            }
            let first_row_byte = if first_is_const {
                const_first_byte
            } else {
                alphabet.digit_bytes[usize::from(payload[payload_start] & 0x0F)]
            };
            let matched = match first_row_byte.cmp(&first_bound_byte) {
                Ordering::Less => less_matches,
                Ordering::Greater => greater_matches,
                Ordering::Equal => {
                    skeleton.decode_row_simd(
                        simd,
                        &payload[payload_start..],
                        nibble_regs,
                        skeleton_regs,
                        alphabet,
                        &mut row_buf,
                    );
                    op.matches(row_buf[..total_len].cmp(bound))
                }
            };
            if matched {
                set_bit(output_bitmap, row_idx);
            }
        });
    });
    patch_filter_exceptions(exceptions, active_rows, output_bitmap, |raw| {
        op.matches(raw.cmp(bound))
    });
}
