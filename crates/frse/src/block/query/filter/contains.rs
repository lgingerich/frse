//! Compressed-domain substring search bitmap filter (`contains`).

use fearless_simd::{Level, dispatch};

use super::whole_dictionary::filter_contains_whole_dictionary;
use super::{patch_filter_exceptions, scan_stride8_groups};
use crate::block::{
    BlockData, FrseBlock, PackedResidual, PrefixFrame, PrefixIndex, RadixResidual, ResidualData,
    SkeletonResidual, raw_row_span, row_len, skeleton_row_span,
};
use crate::codecs::radix::{
    Alphabet16, Alphabet64, NibbleNeedleSimd, NibbleSimdRegisters, Radix64SimdRegisters,
    SkeletonSimdRegisters, decode_radix64_simd, nibble16_compressed_contains_simd,
};
use crate::codecs::symbol::query::{
    NFA_PATTERN_LEN_MAX, NfaFilter, NfaRowScanner, NfaScanAction, dispatch_nfa_scanner,
};
use crate::codecs::symbol::{SymbolStream, SymbolTable, filter_contains_direct_symbol};
use crate::config::DECODE_BUFFER_PADDING;
use crate::errors::RowError;
use crate::util::bitmap::{ActiveRows, BITMAP_WORD_BITS, set_bit};
use crate::util::bytes::{PreparedAsciiCiNeedle, PreparedNeedle};
use crate::util::scratch::with_query_scratch;

/// True when `active_rows` is masked and sparse enough that decoding the few active rows directly
/// beats building the `O(|symbol_table|)` Shift-And NFA transition table.
#[inline]
pub(super) fn skip_symbol_nfa(active_rows: ActiveRows<'_>, symbol_table: &SymbolTable) -> bool {
    let limit = (usize::from(symbol_table.symbol_count()) / 8).clamp(32, 128);
    active_rows.is_masked() && active_rows.count_ones_up_to(limit).is_some()
}

/// Borrow both thread-local `NfaFilter` scratch buffers (`nfa_mask` and `nfa_start`) together.
#[inline]
fn with_nfa_scratch<R>(body: impl FnOnce(&mut Vec<u64>, &mut Vec<u8>) -> R) -> R {
    with_query_scratch(
        |scratch| &scratch.nfa_mask,
        |nfa_masks| {
            with_query_scratch(
                |scratch| &scratch.nfa_start,
                |nfa_starts| body(nfa_masks, nfa_starts),
            )
        },
    )
}

/// Match end for an anchor that does not contain the pattern. It exceeds every prefix length, so
/// the per-row `end <= prefix_len` test fails without unwrapping an `Option` in the row loop.
const NO_MATCH_END: usize = usize::MAX;

/// Substring matcher abstraction shared between exact (`contains`) and ASCII case-insensitive
/// (`contains_ignore_ascii_case`) prefix-frame scans.
pub(super) trait ContainsNeedle<'a>: Copy {
    fn from_bytes(needle: &'a [u8]) -> Self;
    fn bytes(self) -> &'a [u8];
    fn find(self, haystack: &[u8]) -> Option<usize>;
    fn contains(self, haystack: &[u8]) -> bool;
    fn might_contain(self, symbol_table: &SymbolTable) -> bool;
    fn build_nfa<'m>(
        self,
        symbol_table: &SymbolTable,
        masks: &'m mut Vec<u64>,
        start_flags: &'m mut Vec<u8>,
    ) -> NfaFilter<'m>;
}

impl<'a> ContainsNeedle<'a> for PreparedNeedle<'a> {
    #[inline]
    fn from_bytes(needle: &'a [u8]) -> Self {
        Self::new(needle)
    }

    #[inline]
    fn bytes(self) -> &'a [u8] {
        self.as_bytes()
    }

    #[inline]
    fn find(self, haystack: &[u8]) -> Option<usize> {
        Self::find(&self, haystack)
    }

    #[inline]
    fn contains(self, haystack: &[u8]) -> bool {
        Self::contains(&self, haystack)
    }

    #[inline]
    fn might_contain(self, symbol_table: &SymbolTable) -> bool {
        symbol_table.might_contain_bytes(self.bytes())
    }

    #[inline]
    fn build_nfa<'m>(
        self,
        symbol_table: &SymbolTable,
        masks: &'m mut Vec<u64>,
        start_flags: &'m mut Vec<u8>,
    ) -> NfaFilter<'m> {
        symbol_table.build_nfa_filter(self.bytes(), masks, start_flags)
    }
}

impl<'a> ContainsNeedle<'a> for PreparedAsciiCiNeedle<'a> {
    #[inline]
    fn from_bytes(needle: &'a [u8]) -> Self {
        Self::new(needle)
    }

    #[inline]
    fn bytes(self) -> &'a [u8] {
        self.as_bytes()
    }

    #[inline]
    fn find(self, haystack: &[u8]) -> Option<usize> {
        Self::find(&self, haystack)
    }

    #[inline]
    fn contains(self, haystack: &[u8]) -> bool {
        Self::contains(&self, haystack)
    }

    #[inline]
    fn might_contain(self, symbol_table: &SymbolTable) -> bool {
        symbol_table.might_contain_bytes_ignore_ascii_case(self.bytes())
    }

    #[inline]
    fn build_nfa<'m>(
        self,
        symbol_table: &SymbolTable,
        masks: &'m mut Vec<u64>,
        start_flags: &'m mut Vec<u8>,
    ) -> NfaFilter<'m> {
        symbol_table.build_nfa_filter_ignore_ascii_case(self.bytes(), masks, start_flags)
    }
}

/// A framed block's row ends and residual stage, borrowed together for the prefix-frame scan.
#[derive(Clone, Copy)]
pub(super) struct FramedRows<'a> {
    pub(super) row_out_offsets: &'a [u32],
    pub(super) residuals: &'a ResidualData,
}

impl FrseBlock {
    /// Vectorized exact compressed-domain `CONTAINS(needle)` filter with optional selection-mask
    /// pushdown `selection_mask` and SQL `NULL` exclusion:
    /// - `WholeDictionary`: anchor table pre-scan + 64-row mini-block broadcast.
    /// - `Symbol`: homomorphic compressed-symbol Shift-And NFA (`NfaFilter`) with 64-row
    ///   super-block monotonic skipping (`U8` and continuous `U12`).
    /// - `Nibble16` / `SkeletonNibble16` / `Radix64`: alphabet rejection + SIMD compressed scan
    ///   plus `O(|exceptions|)` PFOR patch scan.
    /// - 100% exact (zero false positives, zero false negatives, arbitrary needle).
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words.
    pub(in crate::block) fn filter_contains_impl(
        &self,
        needle: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        let Some(active_rows) = self.begin_filter(selection_mask, output_bitmap)? else {
            return Ok(());
        };
        if needle.is_empty() {
            active_rows.fill(output_bitmap);
            return Ok(());
        }
        let (prefix, row_out_offsets, residuals) = match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                filter_contains_whole_dictionary::<false>(
                    anchors.get(),
                    ids,
                    needle,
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
        let prepared_needle = PreparedNeedle::new(needle);
        if let Some(prefix_frame) = prefix {
            self.filter_contains_prefix(
                prefix_frame,
                FramedRows {
                    row_out_offsets,
                    residuals,
                },
                prepared_needle,
                active_rows,
                output_bitmap,
            );
        } else {
            self.filter_contains_direct(
                row_out_offsets,
                residuals,
                prepared_needle,
                active_rows,
                output_bitmap,
            );
        }
        Ok(())
    }

    pub(super) fn filter_contains_prefix<'a, N: ContainsNeedle<'a>>(
        &self,
        prefix_frame: &PrefixFrame,
        framed_rows: FramedRows<'_>,
        needle: N,
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        match &prefix_frame.index {
            PrefixIndex::Stride8 { prefix_lens } => self.filter_contains_stride8(
                (prefix_frame, prefix_lens),
                framed_rows,
                needle,
                active_rows,
                output_bitmap,
            ),
            PrefixIndex::Dictionary { row_anchors } => self.filter_contains_prefix_dict(
                (prefix_frame, row_anchors),
                framed_rows,
                needle,
                active_rows,
                output_bitmap,
            ),
        }
    }

    /// Lazy per-active-group `Stride8Prefix` `contains`: computes anchor match-end and NFA tail
    /// state on demand for each active 8-row group instead of eagerly scanning all `N / 8` anchors.
    fn filter_contains_stride8<'a, N: ContainsNeedle<'a>>(
        &self,
        (prefix_frame, prefix_lens): (&PrefixFrame, &[u16]),
        framed_rows: FramedRows<'_>,
        needle: N,
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        if let ResidualData::Symbol {
            symbol_table,
            token_offsets,
            payload,
        } = framed_rows.residuals
            && !skip_symbol_nfa(active_rows, symbol_table)
        {
            with_nfa_scratch(|nfa_masks, nfa_starts| {
                let nfa_filter = needle.build_nfa(symbol_table, nfa_masks, nfa_starts);
                self.filter_contains_stride8_symbol(
                    (prefix_frame, prefix_lens, framed_rows.row_out_offsets),
                    (
                        SymbolStream::new(symbol_table, token_offsets, payload),
                        &nfa_filter,
                    ),
                    needle,
                    active_rows,
                    output_bitmap,
                );
            });
            return;
        }
        self.filter_contains_stride8_decoded(
            (prefix_frame, prefix_lens, framed_rows.row_out_offsets),
            needle,
            active_rows,
            output_bitmap,
        );
    }

    fn filter_contains_stride8_symbol<'a, N: ContainsNeedle<'a>>(
        &self,
        (prefix_frame, prefix_lens, row_out_offsets): (&PrefixFrame, &[u16], &[u32]),
        (stream, nfa_filter): (SymbolStream<'_>, &NfaFilter<'_>),
        needle: N,
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        dispatch_nfa_scanner(
            stream.symbol_table.width(),
            nfa_filter,
            Stride8SymbolAction {
                block: self,
                prefix_frame,
                prefix_lens,
                row_out_offsets,
                stream,
                nfa_filter,
                needle,
                active_rows,
                output_bitmap,
            },
        );
    }

    fn filter_contains_stride8_decoded<'a, N: ContainsNeedle<'a>>(
        &self,
        (prefix_frame, prefix_lens, row_out_offsets): (&PrefixFrame, &[u16], &[u32]),
        needle: N,
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        let needle_len = needle.bytes().len();
        let mut cached_group = usize::MAX;
        let mut cached_match_end = NO_MATCH_END;
        if self.try_filter_framed_batched(
            row_out_offsets,
            active_rows,
            output_bitmap,
            |row_index, decoded| {
                if decoded.len() < needle_len {
                    return false;
                }
                let group_index = prefix_frame.anchor_id(row_index);
                if group_index != cached_group {
                    cached_group = group_index;
                    cached_match_end = needle
                        .find(prefix_frame.anchors.slice(group_index))
                        .map_or(NO_MATCH_END, |position| position + needle_len);
                }
                cached_match_end <= usize::from(prefix_lens[row_index]) || needle.contains(decoded)
            },
        ) {
            return;
        }
        scan_stride8_groups(
            prefix_frame,
            prefix_lens,
            active_rows,
            output_bitmap,
            |anchor_slice| {
                needle
                    .find(anchor_slice)
                    .map_or(NO_MATCH_END, |position| position + needle_len)
            },
            |&mut anchor_match_end, row_index, prefix_len| {
                if row_len(row_out_offsets, row_index) < needle_len {
                    return false;
                }
                if anchor_match_end <= prefix_len {
                    return true;
                }
                self.with_decoded_valid_row(row_index, |decoded| needle.contains(decoded))
            },
        );
    }

    /// `PrefixDictionary` (`A <= 256`) `contains`: evaluates sparse selections directly without
    /// scanning all anchors, and pre-scans the dictionary once when dense.
    fn filter_contains_prefix_dict<'a, N: ContainsNeedle<'a>>(
        &self,
        (prefix_frame, row_anchors): (&PrefixFrame, &[u8]),
        framed_rows: FramedRows<'_>,
        needle: N,
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        let needle_len = needle.bytes().len();
        if active_rows.is_masked()
            && active_rows
                .count_ones_up_to(prefix_frame.anchors.count() / 2)
                .is_some()
        {
            self.filter_framed_rows_sparse(
                framed_rows.row_out_offsets,
                active_rows,
                output_bitmap,
                |len| len >= needle_len,
                |decoded| needle.contains(decoded),
            );
            return;
        }
        with_nfa_scratch(|nfa_masks, nfa_starts| {
            let symbol_nfa = match framed_rows.residuals {
                ResidualData::Symbol {
                    symbol_table,
                    token_offsets,
                    payload,
                } => Some((
                    SymbolStream::new(symbol_table, token_offsets, payload),
                    needle.build_nfa(symbol_table, nfa_masks, nfa_starts),
                )),
                _ => None,
            };
            with_query_scratch(
                |scratch| &scratch.anchor_state,
                |anchor_states| {
                    with_query_scratch(
                        |scratch| &scratch.anchor_end,
                        |anchor_ends| {
                            filter_contains_prefix_anchor_ends(
                                prefix_frame,
                                needle,
                                symbol_nfa.as_ref().map(|(_, nfa_filter)| nfa_filter),
                                anchor_states,
                                anchor_ends,
                            );
                            self.filter_contains_prefix_dict_rows(
                                &PrefixDictContainsState {
                                    prefix_frame,
                                    row_anchors,
                                    row_out_offsets: framed_rows.row_out_offsets,
                                    symbol_nfa: symbol_nfa.as_ref(),
                                    anchor_states,
                                    anchor_ends,
                                },
                                needle,
                                active_rows,
                                output_bitmap,
                            );
                        },
                    );
                },
            );
        });
    }

    fn filter_contains_prefix_dict_rows<'a, N: ContainsNeedle<'a>>(
        &self,
        state: &PrefixDictContainsState<'_>,
        needle: N,
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        let needle_len = needle.bytes().len();
        let (anchor_match_ends, _) = state
            .anchor_ends
            .split_at(state.prefix_frame.anchors.count());
        if state.symbol_nfa.is_none()
            && self.try_filter_framed_batched(
                state.row_out_offsets,
                active_rows,
                output_bitmap,
                |row_index, decoded| {
                    if decoded.len() < needle_len {
                        return false;
                    }
                    let anchor_id = usize::from(state.row_anchors[row_index]);
                    let prefix_len = state.prefix_frame.anchors.len_of(anchor_id);
                    anchor_match_ends[anchor_id] <= prefix_len || needle.contains(decoded)
                },
            )
        {
            return;
        }
        if let Some(&(stream, ref nfa_filter)) = state.symbol_nfa {
            self.filter_contains_prefix_dict_symbol_rows(
                state,
                (stream, nfa_filter),
                needle,
                active_rows,
                output_bitmap,
            );
            return;
        }
        active_rows.filter_into(output_bitmap, |row_index| {
            if row_len(state.row_out_offsets, row_index) < needle_len {
                return false;
            }
            let anchor_id = usize::from(state.row_anchors[row_index]);
            let prefix_len = state.prefix_frame.anchors.len_of(anchor_id);
            if anchor_match_ends[anchor_id] <= prefix_len {
                return true;
            }
            self.with_decoded_valid_row(row_index, |decoded| needle.contains(decoded))
        });
    }

    fn filter_contains_prefix_dict_symbol_rows<'a, N: ContainsNeedle<'a>>(
        &self,
        state: &PrefixDictContainsState<'_>,
        (stream, nfa_filter): (SymbolStream<'_>, &NfaFilter<'_>),
        needle: N,
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        dispatch_nfa_scanner(
            stream.symbol_table.width(),
            nfa_filter,
            PrefixDictSymbolAction {
                block: self,
                state,
                stream,
                needle,
                active_rows,
                output_bitmap,
            },
        );
    }

    fn filter_contains_direct(
        &self,
        row_out_offsets: &[u32],
        residuals: &ResidualData,
        needle: PreparedNeedle<'_>,
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        let needle_len = needle.as_ref().len();
        assert!(
            needle_len > 0,
            "filter_contains answers an empty needle before dispatch"
        );
        match residuals {
            ResidualData::Empty => {}
            ResidualData::Raw {
                byte_offsets,
                payload,
            } => {
                let offsets_ref = byte_offsets.as_deref();
                active_rows.for_each(|row_index| {
                    if row_len(row_out_offsets, row_index) >= needle_len {
                        let (payload_start, payload_end) =
                            raw_row_span(offsets_ref, row_out_offsets, row_index);
                        if needle.contains(&payload[payload_start..payload_end]) {
                            set_bit(output_bitmap, row_index);
                        }
                    }
                });
            }
            ResidualData::Symbol {
                symbol_table,
                token_offsets,
                payload,
            } => {
                self.filter_contains_direct_symbol_or_sparse(
                    (
                        SymbolStream::new(symbol_table, token_offsets, payload),
                        row_out_offsets,
                    ),
                    needle,
                    active_rows,
                    output_bitmap,
                    filter_contains_direct_symbol,
                );
            }
            ResidualData::Radix(RadixResidual::Nibble16(residual)) => {
                filter_contains_direct_nibble16(
                    residual,
                    row_out_offsets,
                    needle,
                    active_rows,
                    output_bitmap,
                );
            }
            ResidualData::Radix(RadixResidual::Radix64(residual)) => {
                filter_contains_direct_radix64(
                    residual,
                    row_out_offsets,
                    needle,
                    active_rows,
                    output_bitmap,
                );
            }
            ResidualData::Radix(RadixResidual::SkeletonNibble16(residual)) => {
                filter_contains_direct_skeleton(residual, needle, active_rows, output_bitmap);
            }
        }
    }

    /// Cardinality-aware `Direct + Symbol` `contains` dispatch shared by exact and ASCII
    /// case-insensitive paths: skips NFA construction on ultra-sparse masks.
    pub(super) fn filter_contains_direct_symbol_or_sparse<'a, N: ContainsNeedle<'a>>(
        &self,
        (stream, row_out_offsets): (SymbolStream<'_>, &[u32]),
        needle: N,
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
        run_nfa: impl FnOnce(SymbolStream<'_>, &NfaFilter<'_>, &[u32], N, ActiveRows<'_>, &mut [u64]),
    ) {
        if !needle.might_contain(stream.symbol_table) {
            return;
        }
        if skip_symbol_nfa(active_rows, stream.symbol_table) {
            let needle_len = needle.bytes().len();
            self.filter_framed_rows_sparse(
                row_out_offsets,
                active_rows,
                output_bitmap,
                |len| len >= needle_len,
                |decoded| needle.contains(decoded),
            );
            return;
        }
        with_nfa_scratch(|nfa_masks, nfa_starts| {
            run_nfa(
                stream,
                &needle.build_nfa(stream.symbol_table, nfa_masks, nfa_starts),
                row_out_offsets,
                needle,
                active_rows,
                output_bitmap,
            );
        });
    }
}

struct Stride8SymbolAction<'a, N> {
    block: &'a FrseBlock,
    prefix_frame: &'a PrefixFrame,
    prefix_lens: &'a [u16],
    row_out_offsets: &'a [u32],
    stream: SymbolStream<'a>,
    nfa_filter: &'a NfaFilter<'a>,
    needle: N,
    active_rows: ActiveRows<'a>,
    output_bitmap: &'a mut [u64],
}

impl<'n, N: ContainsNeedle<'n>> NfaScanAction for Stride8SymbolAction<'_, N> {
    #[inline(always)]
    fn run<S: NfaRowScanner>(self, scanner: S) {
        let needle_bytes = self.needle.bytes();
        let needle_len = needle_bytes.len();
        let tail_pattern = &needle_bytes[needle_len.saturating_sub(NFA_PATTERN_LEN_MAX)..];
        let prepared_tail = (tail_pattern.len() != needle_len).then(|| N::from_bytes(tail_pattern));
        let token_offsets = self.stream.token_offsets;
        let payload = self.stream.payload;
        let nfa_exact = scanner.is_exact();
        scan_stride8_groups(
            self.prefix_frame,
            self.prefix_lens,
            self.active_rows,
            self.output_bitmap,
            |anchor_slice| {
                let match_end = self
                    .needle
                    .find(anchor_slice)
                    .map_or(NO_MATCH_END, |position| position + needle_len);
                let pattern_end = match prepared_tail {
                    None => match_end,
                    Some(tail) => tail
                        .find(anchor_slice)
                        .map_or(NO_MATCH_END, |position| position + tail_pattern.len()),
                };
                (anchor_slice, match_end, pattern_end)
            },
            |&mut (anchor_slice, match_end, pattern_end), row_index, prefix_len| {
                if row_len(self.row_out_offsets, row_index) < needle_len {
                    return false;
                }
                if match_end <= prefix_len {
                    return true;
                }
                if pattern_end > prefix_len {
                    let token_start = token_offsets[row_index] as usize;
                    let token_end = token_offsets[row_index + 1] as usize;
                    if token_start == token_end {
                        return false;
                    }
                    let initial_state = if prefix_len == 0 {
                        0
                    } else {
                        self.nfa_filter.eval_tail_state(&anchor_slice[..prefix_len])
                    };
                    if !scanner.scan_row(payload, token_start..token_end, initial_state) {
                        return false;
                    }
                    if nfa_exact {
                        return true;
                    }
                }
                self.block
                    .with_decoded_valid_row(row_index, |decoded| self.needle.contains(decoded))
            },
        );
    }
}

struct PrefixDictSymbolAction<'a, N> {
    block: &'a FrseBlock,
    state: &'a PrefixDictContainsState<'a>,
    stream: SymbolStream<'a>,
    needle: N,
    active_rows: ActiveRows<'a>,
    output_bitmap: &'a mut [u64],
}

impl<'n, N: ContainsNeedle<'n>> PrefixDictSymbolAction<'_, N> {
    #[inline(always)]
    fn run_super_block<S: NfaRowScanner>(self, scanner: S) {
        let needle_len = self.needle.bytes().len();
        let token_offsets = self.stream.token_offsets;
        let payload = self.stream.payload;
        let nfa_exact = scanner.is_exact();
        let row_count = self.active_rows.row_count();
        let word_count = row_count.div_ceil(BITMAP_WORD_BITS);
        for (group_index, out_word) in self.output_bitmap.iter_mut().enumerate().take(word_count) {
            let mut active = self.active_rows.word(group_index);
            if active == 0 {
                continue;
            }
            let group_start = group_index * BITMAP_WORD_BITS;
            let mut first_hit_token = 0usize;
            if active.count_ones() > 4 {
                let group_end = (group_start + BITMAP_WORD_BITS).min(row_count);
                let (group_token_start, group_token_end) = (
                    token_offsets[group_start] as usize,
                    token_offsets[group_end] as usize,
                );
                if group_token_start == group_token_end {
                    continue;
                }
                let Some(hit_token) =
                    scanner.scan_super(payload, group_token_start..group_token_end)
                else {
                    continue;
                };
                first_hit_token = hit_token;
            }
            let mut bits = 0u64;
            while active != 0 {
                let bit = active.trailing_zeros() as usize;
                active &= active - 1;
                let row_index = group_start + bit;
                if row_len(self.state.row_out_offsets, row_index) < needle_len {
                    continue;
                }
                let (token_start, token_end) = (
                    token_offsets[row_index] as usize,
                    token_offsets[row_index + 1] as usize,
                );
                if token_end <= first_hit_token {
                    continue;
                }
                if scanner.scan_row(payload, token_start..token_end, 0)
                    && (nfa_exact
                        || self.block.with_decoded_valid_row(row_index, |decoded| {
                            self.needle.contains(decoded)
                        }))
                {
                    bits |= 1u64 << bit;
                }
            }
            *out_word = bits;
        }
    }
}

impl<'n, N: ContainsNeedle<'n>> NfaScanAction for PrefixDictSymbolAction<'_, N> {
    #[inline(always)]
    fn run<S: NfaRowScanner>(self, scanner: S) {
        let needle_len = self.needle.bytes().len();
        let (anchor_match_ends, anchor_pattern_ends) = self
            .state
            .anchor_ends
            .split_at(self.state.prefix_frame.anchors.count());
        // When no anchor contains the needle/tail-pattern and no anchor ends with a non-zero NFA
        // prefix state, every row starts its residual scan at `state = 0`, enabling 64-row
        // super-block monotonic skipping identical to `Direct + Symbol`.
        let super_block_eligible = self.state.anchor_states.iter().all(|&s| s == 0)
            && anchor_match_ends.iter().all(|&e| e == NO_MATCH_END)
            && anchor_pattern_ends.iter().all(|&e| e == NO_MATCH_END);
        if super_block_eligible {
            self.run_super_block(scanner);
            return;
        }

        let token_offsets = self.stream.token_offsets;
        let payload = self.stream.payload;
        let nfa_exact = scanner.is_exact();
        self.active_rows
            .filter_into(self.output_bitmap, |row_index| {
                if row_len(self.state.row_out_offsets, row_index) < needle_len {
                    return false;
                }
                let anchor_id = usize::from(self.state.row_anchors[row_index]);
                let prefix_len = self.state.prefix_frame.anchors.len_of(anchor_id);
                if anchor_match_ends[anchor_id] <= prefix_len {
                    return true;
                }
                if anchor_pattern_ends[anchor_id] > prefix_len {
                    let initial_state = self.state.anchor_states[anchor_id];
                    let token_start = token_offsets[row_index] as usize;
                    let token_end = token_offsets[row_index + 1] as usize;
                    if !scanner.scan_row(payload, token_start..token_end, initial_state) {
                        return false;
                    }
                    if nfa_exact {
                        return true;
                    }
                }
                self.block
                    .with_decoded_valid_row(row_index, |decoded| self.needle.contains(decoded))
            });
    }
}

struct PrefixDictContainsState<'a> {
    prefix_frame: &'a PrefixFrame,
    row_anchors: &'a [u8],
    row_out_offsets: &'a [u32],
    symbol_nfa: Option<&'a (SymbolStream<'a>, NfaFilter<'a>)>,
    anchor_states: &'a [u32],
    anchor_ends: &'a [usize],
}

fn filter_contains_direct_skeleton(
    residual: &SkeletonResidual,
    needle: PreparedNeedle<'_>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let SkeletonResidual {
        alphabet,
        skeleton,
        exceptions,
        ..
    } = residual;
    if skeleton.might_contain_substring(needle.as_ref(), alphabet) {
        filter_contains_direct_skeleton_scan(residual, needle, active_rows, output_bitmap);
    }
    patch_filter_exceptions(exceptions.as_deref(), active_rows, output_bitmap, |raw| {
        needle.contains(raw)
    });
}

/// Scans a skeleton block's rows for `needle`, which only alphabet digits and skeleton constants
/// can spell: a nibble-only needle first rejects rows by a compressed scan, the rest decode.
fn filter_contains_direct_skeleton_scan(
    residual: &SkeletonResidual,
    needle: PreparedNeedle<'_>,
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
    let needle_bytes = needle.as_ref();
    let alphabet = &**alphabet;
    let skeleton = &**skeleton;
    let payload = payload.as_slice();
    let byte_offsets = byte_offsets.as_deref();
    let total_len = usize::from(skeleton.total_len());
    let has_delim = needle_bytes
        .iter()
        .any(|&byte| skeleton.has_constant_byte(byte));
    let nibble_covered = alphabet.covers(needle_bytes);
    // A needle of alphabet digits only can be ruled out on the packed nibbles before decoding.
    let compressed_prefilter = !has_delim && nibble_covered;
    let mut row_buffer = [0u8; 64];
    assert!(
        usize::from(skeleton.total_len()) <= row_buffer.len(),
        "skeleton rows are at most 64 bytes, so one stack buffer holds a decoded row"
    );
    let variable_len = usize::from(skeleton.variable_len());
    let packed_variable_len = variable_len.div_ceil(2);
    dispatch!(Level::new(), simd => {
        let nibble_registers = NibbleSimdRegisters::load(simd, alphabet);
        let skeleton_registers = SkeletonSimdRegisters::load(simd, skeleton);
        let needle_simd = NibbleNeedleSimd::prepare(simd, needle_bytes, alphabet, nibble_covered);
        active_rows.for_each(|row_index| {
            let (payload_start, payload_end) =
                skeleton_row_span(byte_offsets, packed_variable_len, row_index);
            // No packed bytes: a NULL row, or an exception patched afterwards. Every other
            // skeleton row packs (`SkeletonTemplate::from_parts` keeps a variable position).
            if payload_start == payload_end {
                return;
            }
            if compressed_prefilter
                && !nibble16_compressed_contains_simd(
                    simd,
                    &payload[payload_start..payload_end],
                    variable_len,
                    needle_bytes,
                    alphabet,
                    needle_simd,
                )
            {
                return;
            }
            skeleton.decode_row_simd(
                simd,
                &payload[payload_start..],
                nibble_registers,
                skeleton_registers,
                &mut row_buffer,
            );
            if needle.contains(&row_buffer[..total_len]) {
                set_bit(output_bitmap, row_index);
            }
        });
    });
}

fn filter_contains_direct_radix64(
    residual: &PackedResidual<Alphabet64>,
    row_out_offsets: &[u32],
    needle: PreparedNeedle<'_>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let PackedResidual {
        alphabet,
        byte_offsets,
        payload,
        exceptions,
    } = residual;
    let needle_bytes = needle.as_ref();
    let alphabet = &**alphabet;
    let payload = payload.as_slice();
    let byte_offsets = byte_offsets.as_slice();
    let exceptions = exceptions.as_deref();
    let needle_len = needle_bytes.len();
    if alphabet.covers(needle_bytes) {
        with_query_scratch(
            |scratch| &scratch.row,
            |heap_buffer| {
                dispatch!(Level::new(), simd => {
                    let radix_registers = Radix64SimdRegisters::load(simd, alphabet);
                    active_rows.for_each(|row_index| {
                        let row_byte_len = row_len(row_out_offsets, row_index);
                        let (payload_start, payload_end) =
                            (byte_offsets[row_index] as usize, byte_offsets[row_index + 1] as usize);
                        if row_byte_len < needle_len || payload_start == payload_end {
                            return;
                        }
                        // Cannot overflow: a `u32` row length plus padding (`config.rs` const
                        // assert).
                        let needed_capacity = row_byte_len + DECODE_BUFFER_PADDING as usize;
                        if heap_buffer.len() < needed_capacity {
                            heap_buffer.resize(needed_capacity, 0);
                        }
                        decode_radix64_simd(
                            payload,
                            payload_start..payload_end,
                            row_byte_len,
                            radix_registers,
                            alphabet,
                            heap_buffer,
                        );
                        if needle.contains(&heap_buffer[..row_byte_len]) {
                            set_bit(output_bitmap, row_index);
                        }
                    });
                });
            },
        );
    }
    patch_filter_exceptions(exceptions, active_rows, output_bitmap, |raw| {
        needle.contains(raw)
    });
}

/// Per-anchor scan state for [`FrseBlock::filter_contains_prefix`], written into reused buffers:
/// `anchor_states` gets each anchor's NFA tail state, and `anchor_ends` gets the end of each
/// anchor's first needle match followed by the end of its first NFA-tail-pattern match
/// (`NO_MATCH_END` when absent), `anchor_count` of each.
fn filter_contains_prefix_anchor_ends<'a, N: ContainsNeedle<'a>>(
    prefix_frame: &PrefixFrame,
    needle: N,
    nfa: Option<&NfaFilter<'_>>,
    anchor_states: &mut Vec<u32>,
    anchor_ends: &mut Vec<usize>,
) {
    let needle_bytes = needle.bytes();
    let needle_len = needle_bytes.len();
    assert!(
        needle_len > 0,
        "filter_contains answers an empty needle before scanning anchors"
    );
    let anchor_count = prefix_frame.anchors.count();
    anchor_states.clear();
    anchor_ends.clear();
    if let Some(nfa_filter) = nfa {
        // Mirrors `build_nfa_filter`: the NFA tracks at most the needle's last
        // `NFA_PATTERN_LEN_MAX` bytes, and a shorter needle is used whole.
        let tail_pattern = &needle_bytes[needle_len.saturating_sub(NFA_PATTERN_LEN_MAX)..];
        let prepared_tail = (tail_pattern.len() != needle_len).then(|| N::from_bytes(tail_pattern));
        anchor_states.reserve(anchor_count);
        anchor_ends.resize(2 * anchor_count, NO_MATCH_END);
        let (anchor_match_ends, anchor_pattern_ends) = anchor_ends.split_at_mut(anchor_count);
        for anchor_index in 0..anchor_count {
            let anchor_slice = prefix_frame.anchors.slice(anchor_index);
            anchor_states.push(nfa_filter.eval_tail_state(anchor_slice));
            let match_end = needle
                .find(anchor_slice)
                .map_or(NO_MATCH_END, |position| position + needle_len);
            anchor_match_ends[anchor_index] = match_end;
            anchor_pattern_ends[anchor_index] = match prepared_tail {
                None => match_end,
                Some(tail) => tail
                    .find(anchor_slice)
                    .map_or(NO_MATCH_END, |position| position + tail_pattern.len()),
            };
        }
    } else {
        // Non-Symbol prefix blocks never read `anchor_states` or `anchor_pattern_ends`; skip
        // allocating `anchor_states` and skip the second Two-Way tail scan per anchor.
        anchor_ends.resize(2 * anchor_count, NO_MATCH_END);
        for (anchor_index, slot) in anchor_ends[..anchor_count].iter_mut().enumerate() {
            let anchor_slice = prefix_frame.anchors.slice(anchor_index);
            *slot = needle
                .find(anchor_slice)
                .map_or(NO_MATCH_END, |position| position + needle_len);
        }
    }
}

/// `Direct` `Nibble16` `contains`: SIMD scan of each row's packed nibbles for the packed needle.
fn filter_contains_direct_nibble16(
    residual: &PackedResidual<Alphabet16>,
    row_out_offsets: &[u32],
    needle: PreparedNeedle<'_>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let PackedResidual {
        alphabet,
        byte_offsets,
        payload,
        exceptions,
    } = residual;
    let needle_bytes = needle.as_ref();
    let needle_len = needle_bytes.len();
    if alphabet.covers(needle_bytes) {
        dispatch!(Level::new(), simd => {
            let needle_simd = NibbleNeedleSimd::prepare(simd, needle_bytes, alphabet, true);
            active_rows.for_each(|row_index| {
                let row_byte_len = row_len(row_out_offsets, row_index);
                let (payload_start, payload_end) =
                    (byte_offsets[row_index] as usize, byte_offsets[row_index + 1] as usize);
                if row_byte_len < needle_len || payload_start == payload_end {
                    return;
                }
                if nibble16_compressed_contains_simd(
                    simd,
                    &payload[payload_start..payload_end],
                    row_byte_len,
                    needle_bytes,
                    alphabet,
                    needle_simd,
                ) {
                    set_bit(output_bitmap, row_index);
                }
            });
        });
    }
    patch_filter_exceptions(exceptions.as_deref(), active_rows, output_bitmap, |raw| {
        needle.contains(raw)
    });
}

#[cfg(test)]
mod tests {
    use crate::block::{AnchorMode, ResidualMode};
    use crate::util::bytes::PreparedAsciiCiNeedle;
    use crate::{CodecConfig, EncodeInput, EncodeOptions, FrseBlock, FrseCodec};

    fn encode_optional(codec: &FrseCodec, rows: &[Option<&[u8]>]) -> FrseBlock {
        let slices: Vec<&[u8]> = rows.iter().map(|row| row.unwrap_or(b"")).collect();
        let mut validity = vec![0u8; rows.len().div_ceil(8)];
        for (index, row) in rows.iter().enumerate() {
            if row.is_some() {
                validity[index >> 3] |= 1u8 << (index & 7);
            }
        }
        codec
            .encode_with(
                EncodeInput::slices(&slices).with_validity(&validity),
                EncodeOptions::new(),
            )
            .unwrap()
    }

    fn assert_contains_parity(
        block: &FrseBlock,
        rows: &[Option<&[u8]>],
        needles: &[&[u8]],
        masks: &[Option<Vec<u64>>],
    ) {
        let mut bitmap = Vec::new();
        for &needle in needles {
            let ci = PreparedAsciiCiNeedle::new(needle);
            for mask in masks {
                // Exact `contains`
                let filter = match mask.as_deref() {
                    Some(m) => block.filter().with_selection_mask(m),
                    None => block.filter(),
                };
                filter.contains(needle, &mut bitmap).unwrap();
                for (row_index, row) in rows.iter().enumerate() {
                    let masked_in = mask
                        .as_deref()
                        .is_none_or(|m| (m[row_index >> 6] >> (row_index & 63)) & 1 != 0);
                    let expected = masked_in
                        && row.is_some_and(|bytes| {
                            needle.is_empty()
                                || bytes.windows(needle.len()).any(|window| window == needle)
                        });
                    let actual = (bitmap[row_index >> 6] >> (row_index & 63)) & 1 != 0;
                    assert_eq!(
                        actual,
                        expected,
                        "exact contains mismatch row={row_index} mode={:?}/{:?} needle={:?} masked={}",
                        block.anchor_mode(),
                        block.residual_mode(),
                        String::from_utf8_lossy(needle),
                        mask.is_some()
                    );
                }

                // ASCII case-insensitive `contains`
                let ci_filter = match mask.as_deref() {
                    Some(m) => block.filter().with_selection_mask(m).ignore_ascii_case(),
                    None => block.filter().ignore_ascii_case(),
                };
                ci_filter.contains(needle, &mut bitmap).unwrap();
                for (row_index, row) in rows.iter().enumerate() {
                    let masked_in = mask
                        .as_deref()
                        .is_none_or(|m| (m[row_index >> 6] >> (row_index & 63)) & 1 != 0);
                    let expected = masked_in && row.is_some_and(|bytes| ci.contains(bytes));
                    let actual = (bitmap[row_index >> 6] >> (row_index & 63)) & 1 != 0;
                    assert_eq!(
                        actual,
                        expected,
                        "ascii_ci contains mismatch row={row_index} mode={:?}/{:?} needle={:?} masked={}",
                        block.anchor_mode(),
                        block.residual_mode(),
                        String::from_utf8_lossy(needle),
                        mask.is_some()
                    );
                }
            }
        }
    }

    fn build_masks(row_count: usize) -> Vec<Option<Vec<u64>>> {
        let words = row_count.div_ceil(64);
        let mut sparse = vec![0u64; words];
        for i in (0..row_count).step_by(97) {
            sparse[i >> 6] |= 1u64 << (i & 63);
        }
        let mut medium = vec![0u64; words];
        for i in (0..row_count).step_by(3) {
            medium[i >> 6] |= 1u64 << (i & 63);
        }
        let mut dense = vec![0u64; words];
        for i in 0..row_count {
            dense[i >> 6] |= 1u64 << (i & 63);
        }
        vec![None, Some(sparse), Some(medium), Some(dense)]
    }

    type OwnedRows = Vec<Option<Vec<u8>>>;

    fn build_symbol_contains_datasets(row_count: usize) -> (OwnedRows, OwnedRows, OwnedRows) {
        let direct_owned: OwnedRows = (0..row_count)
            .map(|i| {
                (i % 29 != 0).then(|| {
                    let marker = match i % 7 {
                        0 => "canary",
                        1 => "exact_16_byte_ok",
                        2 => "long_needle_exceeding_16_bytes_boundary",
                        _ => "plain",
                    };
                    format!(
                        "{:08x}|payload|{marker}|/v2/orders/item_{i:04}",
                        i.wrapping_mul(2_654_435_761)
                    )
                    .into_bytes()
                })
            })
            .collect();

        let prefixes = [
            "https://api.example.com/v2/orders/",
            "https://cdn.example.com/assets/v2/",
            "https://logs.internal.net/streams/",
            "https://auth.identity.io/sessions/",
        ];
        let pdict_owned: OwnedRows = (0..row_count)
            .map(|i| {
                (i % 31 != 0).then(|| {
                    let p = prefixes[(i * 7 + 3) % prefixes.len()];
                    let extra = match i {
                        _ if i % 11 == 0 => "long_needle_exceeding_16_bytes_boundary",
                        _ if i % 5 == 0 => "exact_16_byte_ok",
                        _ if i % 3 == 0 => "canary",
                        _ => "item_00",
                    };
                    format!("{p}{extra}_{i:04}_{:06x}", i.wrapping_mul(1_000_003)).into_bytes()
                })
            })
            .collect();

        let mut stride_raw: Vec<Vec<u8>> = (0..row_count)
            .map(|i| {
                let shard = i / 16;
                let extra = match i {
                    _ if i % 13 == 0 => "long_needle_exceeding_16_bytes_boundary",
                    _ if i % 6 == 0 => "exact_16_byte_ok",
                    _ if i % 4 == 0 => "canary",
                    _ => "tail",
                };
                format!("https://sorted.example.org/shard_{shard:02}/v2/orders/item_{i:04}_{extra}")
                    .into_bytes()
            })
            .collect();
        stride_raw.sort();
        let stride_owned: OwnedRows = stride_raw
            .into_iter()
            .enumerate()
            .map(|(i, row)| (i % 37 != 0).then_some(row))
            .collect();

        (direct_owned, pdict_owned, stride_owned)
    }

    #[test]
    fn symbol_contains_parity_u8_u12_direct_prefix_dict_and_stride8() {
        let row_count = 320usize;
        let masks = build_masks(row_count);
        let needles: &[&[u8]] = &[
            b"",
            b"/",
            b"Z",
            b"v2",
            b"canary",
            b"CANARY",
            b"orders/item_00",
            b"exact_16_byte_ok",
            b"long_needle_exceeding_16_bytes_boundary",
            b"LONG_NEEDLE_EXCEEDING_16_BYTES_BOUNDARY",
            b"definitely_not_present_xyz",
            b"q",
        ];

        let (direct_owned, pdict_owned, stride_owned) = build_symbol_contains_datasets(row_count);
        let direct_refs: Vec<Option<&[u8]>> = direct_owned.iter().map(|o| o.as_deref()).collect();
        let pdict_refs: Vec<Option<&[u8]>> = pdict_owned.iter().map(|o| o.as_deref()).collect();
        let stride_refs: Vec<Option<&[u8]>> = stride_owned.iter().map(|o| o.as_deref()).collect();

        for symbols_max in [256u16, 4096u16] {
            let config = CodecConfig::default()
                .with_symbols_max(symbols_max)
                .unwrap()
                .with_whole_dictionary(false);
            let codec = FrseCodec::with_config(config);

            for (label, rows, expected_anchor) in [
                ("direct", &direct_refs, AnchorMode::Direct),
                ("prefix_dict", &pdict_refs, AnchorMode::PrefixDictionary),
                ("stride8", &stride_refs, AnchorMode::Stride8Prefix),
            ] {
                let block = encode_optional(&codec, rows);
                assert_eq!(
                    block.anchor_mode(),
                    expected_anchor,
                    "{label} (symbols_max={symbols_max}) selected unexpected anchor mode"
                );
                assert_eq!(
                    block.residual_mode(),
                    ResidualMode::Symbol,
                    "{label} (symbols_max={symbols_max}) selected unexpected residual mode"
                );
                assert_contains_parity(&block, rows, needles, &masks);
            }
        }
    }
}
