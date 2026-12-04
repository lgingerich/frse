//! Ordered lexicographic comparisons and range filters (`<`, `<=`, `>`, `>=`, `BETWEEN`).

use std::cmp::Ordering;

use fearless_simd::{Level, dispatch};

use super::whole_dictionary::filter_id_range_whole_dictionary;
use super::{for_each_active_row, patch_filter_exceptions};
use crate::block::{
    BlockData, CompareOp, FrseBlock, PrefixFrame, PrefixIndex, RadixResidual, ResidualData,
    raw_row_span, row_len, skeleton_row_span,
};
use crate::codecs::radix::{
    Alphabet16, NibbleSimdRegisters, PackedAlphabet, RadixExceptions, SkeletonSimdRegisters,
    SkeletonTemplate,
};
use crate::codecs::symbol::{Verdict, scan_symbol_verdicts, symbol_early_exit_compare};
use crate::util::bitmap::{clear_bit, fill_active_bits, init_bitmap, is_row_active, set_bit};
use crate::util::bytes::lcp_len;

/// Check whether cached block zone-map bounds `(min_val, max_val)` decisively resolve
/// `row <op> bound`.
#[inline]
fn zone_map_compare_verdict(
    op: CompareOp,
    bound: &[u8],
    min_val: &[u8],
    max_val: &[u8],
) -> Verdict {
    match op {
        CompareOp::Lt => {
            if min_val >= bound {
                Verdict::Reject
            } else if max_val < bound {
                Verdict::Accept
            } else {
                Verdict::Undecided
            }
        }
        CompareOp::Le => {
            if min_val > bound {
                Verdict::Reject
            } else if max_val <= bound {
                Verdict::Accept
            } else {
                Verdict::Undecided
            }
        }
        CompareOp::Gt => {
            if max_val <= bound {
                Verdict::Reject
            } else if min_val > bound {
                Verdict::Accept
            } else {
                Verdict::Undecided
            }
        }
        CompareOp::Ge => {
            if max_val < bound {
                Verdict::Reject
            } else if min_val >= bound {
                Verdict::Accept
            } else {
                Verdict::Undecided
            }
        }
        CompareOp::Eq | CompareOp::Ne => Verdict::Undecided,
    }
}

impl FrseBlock {
    /// Vectorized compressed-domain range filter (`row < bound`) with optional selection-mask
    /// pushdown `selection_mask` and SQL `NULL` exclusion.
    pub fn filter_lt(
        &self,
        bound: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) {
        self.filter_compare_inner(CompareOp::Lt, bound, selection_mask, output_bitmap);
    }

    /// Vectorized compressed-domain range filter (`row <= bound`) with optional selection-mask
    /// pushdown `selection_mask` and SQL `NULL` exclusion.
    pub fn filter_le(
        &self,
        bound: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) {
        self.filter_compare_inner(CompareOp::Le, bound, selection_mask, output_bitmap);
    }

    /// Vectorized compressed-domain range filter (`row > bound`) with optional selection-mask
    /// pushdown `selection_mask` and SQL `NULL` exclusion.
    pub fn filter_gt(
        &self,
        bound: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) {
        self.filter_compare_inner(CompareOp::Gt, bound, selection_mask, output_bitmap);
    }

    /// Vectorized compressed-domain range filter (`row >= bound`) with optional selection-mask
    /// pushdown `selection_mask` and SQL `NULL` exclusion.
    pub fn filter_ge(
        &self,
        bound: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) {
        self.filter_compare_inner(CompareOp::Ge, bound, selection_mask, output_bitmap);
    }

    /// Vectorized compressed-domain interval filter (`lower <=/< row <=/< upper`) with optional
    /// selection-mask pushdown `selection_mask` and SQL `NULL` exclusion.
    pub fn filter_between(
        &self,
        lower: &[u8],
        upper: &[u8],
        inclusive_lower: bool,
        inclusive_upper: bool,
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) {
        if !init_bitmap(output_bitmap, self.num_rows) || self.valid_count() == 0 {
            return;
        }
        match lower.cmp(upper) {
            Ordering::Greater => return,
            Ordering::Equal => {
                if inclusive_lower && inclusive_upper {
                    self.filter_eq(lower, selection_mask, output_bitmap);
                }
                return;
            }
            Ordering::Less => {}
        }
        // O(1) zone-map reject if bounds are already cached or wire-loaded.
        if let Some((min_val, max_val)) = self.cached_zone_map_bounds() {
            if max_val < lower || (!inclusive_lower && max_val == lower) {
                return;
            }
            if min_val > upper || (!inclusive_upper && min_val == upper) {
                return;
            }
        }
        let validity = self.validity.as_deref();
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
                self.num_rows,
                anchors.count(),
                lo as u32,
                hi as u32,
                selection_mask,
                validity,
                output_bitmap,
            );
            return;
        }
        let mut lower_mask = Vec::new();
        if inclusive_lower {
            self.filter_ge(lower, selection_mask, &mut lower_mask);
        } else {
            self.filter_gt(lower, selection_mask, &mut lower_mask);
        }
        if inclusive_upper {
            self.filter_le(upper, Some(&lower_mask), output_bitmap);
        } else {
            self.filter_lt(upper, Some(&lower_mask), output_bitmap);
        }
    }

    /// Unified compressed-domain range engine powering `filter_lt`, `filter_le`, `filter_gt`,
    /// and `filter_ge`.
    fn filter_compare_inner(
        &self,
        op: CompareOp,
        bound: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) {
        if !init_bitmap(output_bitmap, self.num_rows) || self.valid_count() == 0 {
            return;
        }
        let validity = self.validity.as_deref();
        if bound.is_empty() {
            match op {
                CompareOp::Lt => {}
                CompareOp::Le | CompareOp::Eq => self.filter_eq(b"", selection_mask, output_bitmap),
                CompareOp::Ge => {
                    fill_active_bits(output_bitmap, selection_mask, validity, self.num_rows)
                }
                CompareOp::Gt | CompareOp::Ne => self.filter_ne(b"", selection_mask, output_bitmap),
            }
            return;
        }
        if let Some((min_val, max_val)) = self.cached_zone_map_bounds() {
            match zone_map_compare_verdict(op, bound, min_val, max_val) {
                Verdict::Reject => return,
                Verdict::Accept => {
                    fill_active_bits(output_bitmap, selection_mask, validity, self.num_rows);
                    return;
                }
                Verdict::Undecided => {}
            }
        }
        if let BlockData::WholeDictionary { anchors, ids, .. } = &self.data {
            let (lo, hi) = match op {
                CompareOp::Lt => (
                    0,
                    anchors.partition_point(|anchor_slice| anchor_slice < bound),
                ),
                CompareOp::Le => (
                    0,
                    anchors.partition_point(|anchor_slice| anchor_slice <= bound),
                ),
                CompareOp::Gt => (
                    anchors.partition_point(|anchor_slice| anchor_slice <= bound),
                    anchors.count(),
                ),
                CompareOp::Ge => (
                    anchors.partition_point(|anchor_slice| anchor_slice < bound),
                    anchors.count(),
                ),
                CompareOp::Eq => match anchors.binary_search(bound) {
                    Ok(idx) => (idx, idx + 1),
                    Err(_) => (0, 0),
                },
                CompareOp::Ne => {
                    self.filter_ne(bound, selection_mask, output_bitmap);
                    return;
                }
            };
            filter_id_range_whole_dictionary(
                ids,
                self.num_rows,
                anchors.count(),
                lo as u32,
                hi as u32,
                selection_mask,
                validity,
                output_bitmap,
            );
            return;
        }
        let BlockData::Framed {
            prefix,
            row_out_offsets,
            residuals,
        } = &self.data
        else {
            unreachable!()
        };
        if let Some(prefix_frame) = prefix {
            self.filter_compare_prefix(
                prefix_frame,
                row_out_offsets,
                op,
                bound,
                selection_mask,
                validity,
                output_bitmap,
            );
        } else {
            self.filter_compare_direct(
                row_out_offsets,
                residuals,
                op,
                bound,
                selection_mask,
                validity,
                output_bitmap,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn filter_compare_prefix(
        &self,
        prefix_frame: &PrefixFrame,
        row_out_offsets: &[u32],
        op: CompareOp,
        bound: &[u8],
        selection_mask: Option<&[u64]>,
        validity: Option<&[u8]>,
        output_bitmap: &mut [u64],
    ) {
        let mut row_buf = Vec::new();
        match &prefix_frame.index {
            PrefixIndex::Stride8 { prefix_lens } => {
                for group_idx in 0..prefix_frame.anchors.count() {
                    let anchor_slice = prefix_frame.anchors.slice(group_idx);
                    let anchor_lcp = lcp_len(anchor_slice, bound);
                    let base_row = group_idx * 8;
                    let end_row = (base_row + 8).min(self.num_rows);
                    for (row_offset, &prefix_len_u8) in
                        prefix_lens[base_row..end_row].iter().enumerate()
                    {
                        let row_idx = base_row + row_offset;
                        if !is_row_active(selection_mask, validity, row_idx) {
                            continue;
                        }
                        let prefix_len = usize::from(prefix_len_u8);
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
                            CompareOp::Lt => 0,
                            CompareOp::Ge => 1,
                            CompareOp::Le | CompareOp::Gt => 3,
                            CompareOp::Eq | CompareOp::Ne => 2,
                        },
                        Ordering::Equal => 2,
                    };
                }
                let bound_len = bound.len();
                for_each_active_row(selection_mask, validity, self.num_rows, |row_idx| {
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

    #[allow(clippy::too_many_arguments)]
    fn filter_compare_direct(
        &self,
        row_out_offsets: &[u32],
        residuals: &ResidualData,
        op: CompareOp,
        bound: &[u8],
        selection_mask: Option<&[u64]>,
        validity: Option<&[u8]>,
        output_bitmap: &mut [u64],
    ) {
        let less_matches = op.matches(Ordering::Less);
        let greater_matches = op.matches(Ordering::Greater);
        match residuals {
            ResidualData::Empty => {
                if less_matches {
                    fill_active_bits(output_bitmap, selection_mask, validity, self.num_rows);
                }
            }
            ResidualData::Raw { offsets, payload } => {
                let offsets_ref = offsets.as_deref();
                for_each_active_row(selection_mask, validity, self.num_rows, |row_idx| {
                    let (payload_start, payload_end) =
                        raw_row_span(offsets_ref, row_out_offsets, row_idx);
                    if op.matches(payload[payload_start..payload_end].cmp(bound)) {
                        set_bit(output_bitmap, row_idx);
                    }
                });
            }
            ResidualData::Symbol {
                dict,
                offsets,
                payload,
            } => {
                let verdicts = match op {
                    CompareOp::Lt => dict.build_lt_verdicts(bound),
                    CompareOp::Le => dict.build_le_verdicts(bound),
                    CompareOp::Gt => dict.build_gt_verdicts(bound),
                    CompareOp::Ge => dict.build_ge_verdicts(bound),
                    CompareOp::Eq | CompareOp::Ne => unreachable!(),
                };
                scan_symbol_verdicts(
                    dict,
                    &verdicts,
                    offsets,
                    payload,
                    self.num_rows,
                    selection_mask,
                    validity,
                    false,
                    output_bitmap,
                    |row_idx| (row_len(row_out_offsets, row_idx) == 0).then_some(less_matches),
                    |token_start, token_end| {
                        op.matches(symbol_early_exit_compare(
                            dict,
                            payload,
                            token_start,
                            token_end,
                            bound,
                        ))
                    },
                );
            }
            ResidualData::Radix(RadixResidual::Nibble16 {
                alphabet,
                offsets,
                payload,
                exceptions,
            }) => {
                self.filter_compare_direct_radix_first_byte(
                    row_out_offsets,
                    offsets,
                    payload,
                    exceptions.as_deref(),
                    op,
                    bound,
                    selection_mask,
                    validity,
                    output_bitmap,
                    |first_packed_byte| alphabet.first_decoded_byte(first_packed_byte),
                );
            }
            ResidualData::Radix(RadixResidual::Radix64 {
                alphabet,
                offsets,
                payload,
                exceptions,
            }) => {
                self.filter_compare_direct_radix_first_byte(
                    row_out_offsets,
                    offsets,
                    payload,
                    exceptions.as_deref(),
                    op,
                    bound,
                    selection_mask,
                    validity,
                    output_bitmap,
                    |first_packed_byte| alphabet.first_decoded_byte(first_packed_byte),
                );
            }
            ResidualData::Radix(RadixResidual::SkeletonNibble16 {
                alphabet,
                skeleton,
                offsets,
                payload,
                exceptions,
            }) => {
                filter_compare_direct_skeleton(
                    alphabet,
                    skeleton,
                    offsets.as_deref(),
                    payload,
                    exceptions.as_deref(),
                    row_out_offsets,
                    op,
                    bound,
                    less_matches,
                    greater_matches,
                    self.num_rows,
                    selection_mask,
                    validity,
                    output_bitmap,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn filter_compare_direct_radix_first_byte(
        &self,
        row_out_offsets: &[u32],
        offsets: &[u32],
        payload: &[u8],
        exceptions: Option<&RadixExceptions>,
        op: CompareOp,
        bound: &[u8],
        selection_mask: Option<&[u64]>,
        validity: Option<&[u8]>,
        output_bitmap: &mut [u64],
        first_byte: impl Fn(u8) -> u8,
    ) {
        let first_bound_byte = bound[0];
        let less_matches = op.matches(Ordering::Less);
        let greater_matches = op.matches(Ordering::Greater);
        let mut row_buf = Vec::new();
        for_each_active_row(selection_mask, validity, self.num_rows, |row_idx| {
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
        patch_filter_exceptions(exceptions, selection_mask, validity, output_bitmap, |raw| {
            op.matches(raw.cmp(bound))
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_compare_direct_skeleton(
    alphabet: &Alphabet16,
    skeleton: &SkeletonTemplate,
    offsets: Option<&[u32]>,
    payload: &[u8],
    exceptions: Option<&RadixExceptions>,
    row_out_offsets: &[u32],
    op: CompareOp,
    bound: &[u8],
    less_matches: bool,
    greater_matches: bool,
    num_rows: usize,
    selection_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    output_bitmap: &mut [u64],
) {
    let first_bound_byte = bound[0];
    let first_is_const = (skeleton.const_mask & 1) != 0;
    let const_first_byte = skeleton.template_bytes[0];
    if first_is_const && const_first_byte != first_bound_byte {
        if op.matches(const_first_byte.cmp(&first_bound_byte)) {
            fill_active_bits(output_bitmap, selection_mask, validity, num_rows);
            if let Some(exc_store) = exceptions {
                for (row_idx, raw) in exc_store.iter() {
                    if is_row_active(selection_mask, validity, row_idx)
                        && !op.matches(raw.cmp(bound))
                    {
                        clear_bit(output_bitmap, row_idx);
                    }
                }
            }
        } else {
            patch_filter_exceptions(exceptions, selection_mask, validity, output_bitmap, |raw| {
                op.matches(raw.cmp(bound))
            });
        }
        return;
    }
    let mut row_buf = [0u8; 64];
    let total_len = usize::from(skeleton.total_len);
    let packed_var_len = usize::from(skeleton.var_len).div_ceil(2);
    dispatch!(Level::new(), simd => {
        let nibble_regs = NibbleSimdRegisters::load(simd, alphabet);
        let skeleton_regs = SkeletonSimdRegisters::load(simd, skeleton);
        for_each_active_row(selection_mask, validity, num_rows, |row_idx| {
            let (payload_start, payload_end) =
                skeleton_row_span(offsets, packed_var_len, row_idx);
            if payload_start == payload_end {
                if packed_var_len == 0
                    && row_len(row_out_offsets, row_idx) == total_len
                    && exceptions.and_then(|exc_store| exc_store.get(row_idx)).is_none()
                    && op.matches(skeleton.template_bytes[..total_len].cmp(bound))
                {
                    set_bit(output_bitmap, row_idx);
                }
                return;
            }
            let first_row_byte = if first_is_const {
                const_first_byte
            } else {
                alphabet.table[usize::from(payload[payload_start] & 0x0F)]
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
    patch_filter_exceptions(exceptions, selection_mask, validity, output_bitmap, |raw| {
        op.matches(raw.cmp(bound))
    });
}
