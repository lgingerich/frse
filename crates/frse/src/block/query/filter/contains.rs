//! Compressed-domain substring search bitmap filter (`contains`).

use fearless_simd::{Level, dispatch};

use super::patch_filter_exceptions;
use super::whole_dictionary::broadcast_whole_dictionary_hits;
use crate::block::query::{STACK_ROW_CAPACITY, STACK_ROW_LEN_MAX};
use crate::block::{
    BlockData, FrseBlock, PackedResidual, PrefixFrame, RadixResidual, ResidualData,
    SkeletonResidual, raw_row_span, row_len, skeleton_row_span,
};
use crate::codecs::radix::{
    Alphabet16, Alphabet64, NibbleNeedleSimd, NibbleSimdRegisters, Radix64SimdRegisters,
    SkeletonSimdRegisters, decode_radix64_simd, nibble16_compressed_contains_simd,
};
use crate::codecs::symbol::query::{NFA_PATTERN_LEN_MAX, NfaFilter};
use crate::codecs::symbol::{
    SymbolStream, SymbolTable, SymbolWidth, filter_contains_direct_symbol,
};
use crate::config::DECODE_BUFFER_PADDING;
use crate::errors::RowError;
use crate::util::bitmap::{ActiveRows, set_bit};
use crate::util::bytes::{PreparedAsciiCiNeedle, PreparedNeedle};
use crate::util::scratch::with_query_scratch;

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
    fn build_nfa<'m>(self, symbol_table: &SymbolTable, masks: &'m mut Vec<u64>) -> NfaFilter<'m>;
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
    fn build_nfa<'m>(self, symbol_table: &SymbolTable, masks: &'m mut Vec<u64>) -> NfaFilter<'m> {
        symbol_table.build_nfa_filter(self.bytes(), masks)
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
    fn build_nfa<'m>(self, symbol_table: &SymbolTable, masks: &'m mut Vec<u64>) -> NfaFilter<'m> {
        symbol_table.build_nfa_filter_ignore_ascii_case(self.bytes(), masks)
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
        let prepared_needle = PreparedNeedle::new(needle);
        let (prefix, row_out_offsets, residuals) = match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                broadcast_whole_dictionary_hits(
                    anchors,
                    ids,
                    active_rows,
                    output_bitmap,
                    |anchor_slice| prepared_needle.contains(anchor_slice),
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
            filter_contains_direct(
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
        with_query_scratch(
            |scratch| &scratch.nfa_mask,
            |nfa_masks| {
                let symbol_nfa = match framed_rows.residuals {
                    ResidualData::Symbol {
                        symbol_table,
                        token_offsets,
                        payload,
                    } => Some((
                        SymbolStream::new(symbol_table, token_offsets, payload),
                        needle.build_nfa(symbol_table, nfa_masks),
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
                                self.filter_contains_prefix_rows(
                                    &PrefixContainsState {
                                        prefix_frame,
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
            },
        );
    }

    fn filter_contains_prefix_rows<'a, N: ContainsNeedle<'a>>(
        &self,
        state: &PrefixContainsState<'_>,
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
                    let anchor_id = state.prefix_frame.anchor_id(row_index);
                    let prefix_len = state.prefix_frame.prefix_len(row_index);
                    anchor_match_ends[anchor_id] <= prefix_len || needle.contains(decoded)
                },
            )
        {
            return;
        }
        if let Some(&(stream, ref nfa_filter)) = state.symbol_nfa {
            self.filter_contains_prefix_symbol_rows(
                state,
                stream,
                nfa_filter,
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
            let anchor_id = state.prefix_frame.anchor_id(row_index);
            let prefix_len = state.prefix_frame.prefix_len(row_index);
            if anchor_match_ends[anchor_id] <= prefix_len {
                return true;
            }
            self.with_decoded_valid_row(row_index, |decoded| needle.contains(decoded))
        });
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal helper hoisting SymbolWidth and PrefixIndex out of filter_contains_prefix_rows"
    )]
    fn filter_contains_prefix_symbol_rows<'a, N: ContainsNeedle<'a>>(
        &self,
        state: &PrefixContainsState<'_>,
        stream: SymbolStream<'_>,
        nfa_filter: &NfaFilter<'_>,
        needle: N,
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        let needle_len = needle.bytes().len();
        let (anchor_match_ends, anchor_pattern_ends) = state
            .anchor_ends
            .split_at(state.prefix_frame.anchors.count());
        let is_dict = matches!(
            state.prefix_frame.index,
            crate::block::PrefixIndex::Dictionary { .. }
        );
        let is_u8 = stream.symbol_table.width() == SymbolWidth::U8;
        let token_offsets = stream.token_offsets;
        let payload = stream.payload;
        let nfa_exact = nfa_filter.is_exact();
        active_rows.filter_into(output_bitmap, |row_index| {
            if row_len(state.row_out_offsets, row_index) < needle_len {
                return false;
            }
            let anchor_id = state.prefix_frame.anchor_id(row_index);
            let prefix_len = if is_dict {
                state.prefix_frame.anchors.len_of(anchor_id)
            } else {
                state.prefix_frame.prefix_len(row_index)
            };
            if anchor_match_ends[anchor_id] <= prefix_len {
                return true;
            }
            if anchor_pattern_ends[anchor_id] > prefix_len {
                let initial_state = if is_dict {
                    state.anchor_states[anchor_id]
                } else {
                    filter_contains_prefix_initial_state(
                        state.prefix_frame,
                        nfa_filter,
                        state.anchor_states[anchor_id],
                        anchor_id,
                        prefix_len,
                    )
                };
                let token_start = token_offsets[row_index] as usize;
                let token_end = token_offsets[row_index + 1] as usize;
                let matched = if is_u8 {
                    nfa_filter.scan_u8(&payload[token_start..token_end], initial_state)
                } else {
                    nfa_filter.scan_u12(payload, token_start..token_end, initial_state)
                };
                if !matched {
                    return false;
                }
                if nfa_exact {
                    return true;
                }
            }
            self.with_decoded_valid_row(row_index, |decoded| needle.contains(decoded))
        });
    }
}

struct PrefixContainsState<'a> {
    prefix_frame: &'a PrefixFrame,
    row_out_offsets: &'a [u32],
    symbol_nfa: Option<&'a (SymbolStream<'a>, NfaFilter<'a>)>,
    anchor_states: &'a [u32],
    anchor_ends: &'a [usize],
}

fn filter_contains_direct(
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
            with_query_scratch(
                |scratch| &scratch.nfa_mask,
                |nfa_masks| {
                    filter_contains_direct_symbol(
                        SymbolStream::new(symbol_table, token_offsets, payload),
                        &symbol_table.build_nfa_filter(needle.as_ref(), nfa_masks),
                        row_out_offsets,
                        needle,
                        active_rows,
                        output_bitmap,
                    );
                },
            );
        }
        ResidualData::Radix(RadixResidual::Nibble16(residual)) => filter_contains_direct_nibble16(
            residual,
            row_out_offsets,
            needle,
            active_rows,
            output_bitmap,
        ),
        ResidualData::Radix(RadixResidual::Radix64(residual)) => filter_contains_direct_radix64(
            residual,
            row_out_offsets,
            needle,
            active_rows,
            output_bitmap,
        ),
        ResidualData::Radix(RadixResidual::SkeletonNibble16(residual)) => {
            filter_contains_direct_skeleton(residual, needle, active_rows, output_bitmap);
        }
    }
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
                let mut stack_buffer = [0u8; STACK_ROW_CAPACITY];
                dispatch!(Level::new(), simd => {
                    let radix_registers = Radix64SimdRegisters::load(simd, alphabet);
                    active_rows.for_each(|row_index| {
                        let row_byte_len = row_len(row_out_offsets, row_index);
                        let (payload_start, payload_end) =
                            (byte_offsets[row_index] as usize, byte_offsets[row_index + 1] as usize);
                        if row_byte_len < needle_len || payload_start == payload_end {
                            return;
                        }
                        let target: &mut [u8] = if row_byte_len <= STACK_ROW_LEN_MAX {
                            &mut stack_buffer
                        } else {
                            // Cannot overflow: a `u32` row length plus padding (`config.rs` const
                            // assert).
                            let needed_capacity = row_byte_len + DECODE_BUFFER_PADDING as usize;
                            if heap_buffer.len() < needed_capacity {
                                heap_buffer.resize(needed_capacity, 0);
                            }
                            heap_buffer
                        };
                        decode_radix64_simd(
                            payload,
                            payload_start..payload_end,
                            row_byte_len,
                            radix_registers,
                            alphabet,
                            target,
                        );
                        if needle.contains(&target[..row_byte_len]) {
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

/// NFA state after a row's `prefix_len`-byte shared prefix: the cached whole-anchor state when the
/// row shares the full anchor, else a fresh scan of the shared bytes.
#[inline]
fn filter_contains_prefix_initial_state(
    prefix_frame: &PrefixFrame,
    nfa_filter: &NfaFilter<'_>,
    anchor_state: u32,
    anchor_id: usize,
    prefix_len: usize,
) -> u32 {
    if prefix_len == 0 {
        0
    } else {
        let anchor_offset = prefix_frame.anchors.byte_offsets[anchor_id] as usize;
        let anchor_full_len =
            prefix_frame.anchors.byte_offsets[anchor_id + 1] as usize - anchor_offset;
        if prefix_len == anchor_full_len {
            anchor_state
        } else {
            nfa_filter.eval_tail_state(
                &prefix_frame.anchors.data[anchor_offset..anchor_offset + prefix_len],
            )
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
