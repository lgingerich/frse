//! Unified bounded-alphabet SIMD radix residual family (`SkeletonNibble16`, `Nibble16`, `Radix64`).
//!
//! All three radix residual modes share PFOR-style sparse exception tables ([`RadixExceptions`]),
//! `O(1)` alphabet/template block pruning, preloaded-register `fearless_simd` decoding, and (for
//! `Nibble16` / `Radix64`) identical packed-alphabet scalar query logic via [`PackedAlphabet`].

use std::cmp::Ordering;

use fearless_simd::{Level, dispatch};

use crate::codecs::radix::{
    Alphabet16, Alphabet64, NibbleSimdRegisters, PackedAlphabet, Radix64SimdRegisters,
    RadixExceptions, SkeletonSimdRegisters, SkeletonTemplate, decode_nibble16_scalar,
    decode_nibble16_simd, decode_radix64_scalar, decode_radix64_simd,
};

use super::{ResidualMode, skeleton_row_span};
use crate::util::narrow;

/// Bounded-alphabet SIMD bit-packing residual payload (`SkeletonNibble16`, `Nibble16`, `Radix64`).
#[derive(Debug, Clone)]
pub(crate) enum RadixResidual {
    SkeletonNibble16(SkeletonResidual),
    Nibble16(PackedResidual<Alphabet16>),
    Radix64(PackedResidual<Alphabet64>),
}

/// `SkeletonNibble16` residual: fixed-length constant-delimiter template + 4-bit variable
/// positions.
#[derive(Debug, Clone)]
pub(crate) struct SkeletonResidual {
    pub(crate) alphabet: Box<Alphabet16>,
    pub(crate) skeleton: Box<SkeletonTemplate>,
    /// `None` when `exceptions.is_none()` and the block has no `NULL`s (constant packed stride
    /// `ceil(variable_len / 2)`).
    pub(crate) byte_offsets: Option<Vec<u32>>,
    /// 4-bit packed variable-position stream (padded `+32B` for SIMD loads).
    pub(crate) payload: Vec<u8>,
    /// Optional PFOR-style sparse exception patch table (`None` for clean blocks).
    pub(crate) exceptions: Option<Box<RadixExceptions>>,
}

/// Variable-length packed-alphabet residual: `Nibble16` (`A = Alphabet16`, 4-bit) or `Radix64`
/// (`A = Alphabet64`, 6-bit).
#[derive(Debug, Clone)]
pub(crate) struct PackedResidual<A> {
    pub(crate) alphabet: Box<A>,
    pub(crate) byte_offsets: Vec<u32>,
    /// Packed stream (padded `+32B` for SIMD loads).
    pub(crate) payload: Vec<u8>,
    /// Optional PFOR-style sparse exception patch table (`None` for clean blocks).
    pub(crate) exceptions: Option<Box<RadixExceptions>>,
}

/// Packed payload bytes of two rows being compared.
struct PackedRowPair<'a> {
    left: &'a [u8],
    right: &'a [u8],
    has_exceptions: bool,
}

/// Where a suffix needle must sit in a row's residual (`row_matches_suffix`).
#[derive(Debug, Clone, Copy)]
pub(crate) enum SuffixPlacement {
    /// The whole residual equals the target.
    Whole,
    /// The residual ends with the target, which starts at residual byte `start_offset`.
    Tail { start_offset: u32 },
}

/// Who restores PFOR exception rows (`packed_start == packed_end`) during a radix row decode.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ExceptionRows {
    /// The row decode copies each exception's raw bytes inline.
    CopyInline,
    /// The caller patches exception rows in a batch pass after the scan loop.
    CallerPatches,
}

impl RadixResidual {
    /// Wire-format residual mode tag for this radix variant.
    #[inline(always)]
    pub(super) const fn mode(&self) -> ResidualMode {
        match self {
            Self::SkeletonNibble16(SkeletonResidual { .. }) => ResidualMode::SkeletonNibble16,
            Self::Nibble16(PackedResidual { .. }) => ResidualMode::Nibble16,
            Self::Radix64(PackedResidual { .. }) => ResidualMode::Radix64,
        }
    }

    /// Optional PFOR sparse exception table (`None` for clean radix blocks).
    #[inline(always)]
    pub(super) fn exceptions(&self) -> Option<&RadixExceptions> {
        match self {
            Self::SkeletonNibble16(SkeletonResidual { exceptions, .. })
            | Self::Nibble16(PackedResidual { exceptions, .. })
            | Self::Radix64(PackedResidual { exceptions, .. }) => exceptions.as_deref(),
        }
    }

    /// Zero-false-negative block pruning check for exact equality against `needle` on `Direct`
    /// blocks.
    #[inline]
    pub(super) fn might_contain_needle(&self, needle: &[u8]) -> bool {
        match self {
            Self::Nibble16(PackedResidual {
                alphabet,
                exceptions: None,
                ..
            }) => alphabet.covers(needle),
            Self::Radix64(PackedResidual {
                alphabet,
                exceptions: None,
                ..
            }) => alphabet.covers(needle),
            Self::SkeletonNibble16(SkeletonResidual {
                alphabet,
                skeleton,
                exceptions: None,
                ..
            }) => skeleton.matches_row(needle, alphabet),
            // Exception rows may hold any bytes, so the alphabet cannot reject.
            Self::Nibble16(PackedResidual {
                exceptions: Some(_),
                ..
            })
            | Self::Radix64(PackedResidual {
                exceptions: Some(_),
                ..
            })
            | Self::SkeletonNibble16(SkeletonResidual {
                exceptions: Some(_),
                ..
            }) => true,
        }
    }

    /// Zero-false-negative block pruning check for prefix `prefix` on `Direct` blocks.
    #[inline]
    pub(super) fn might_start_with(&self, prefix: &[u8]) -> bool {
        match self {
            Self::Nibble16(PackedResidual {
                alphabet,
                exceptions: None,
                ..
            }) => alphabet.covers(prefix),
            Self::Radix64(PackedResidual {
                alphabet,
                exceptions: None,
                ..
            }) => alphabet.covers(prefix),
            Self::SkeletonNibble16(SkeletonResidual {
                alphabet,
                skeleton,
                exceptions: None,
                ..
            }) => skeleton.matches_prefix(prefix, alphabet),
            // Exception rows may hold any bytes, so the alphabet cannot reject.
            Self::Nibble16(PackedResidual {
                exceptions: Some(_),
                ..
            })
            | Self::Radix64(PackedResidual {
                exceptions: Some(_),
                ..
            })
            | Self::SkeletonNibble16(SkeletonResidual {
                exceptions: Some(_),
                ..
            }) => true,
        }
    }

    /// Zero-false-negative block pruning check for substring `needle` on `Direct` blocks.
    #[inline]
    pub(super) fn might_contain_substring(&self, needle: &[u8]) -> bool {
        match self {
            Self::Nibble16(PackedResidual {
                alphabet,
                exceptions: None,
                ..
            }) => alphabet.covers(needle),
            Self::Radix64(PackedResidual {
                alphabet,
                exceptions: None,
                ..
            }) => alphabet.covers(needle),
            Self::SkeletonNibble16(SkeletonResidual {
                alphabet,
                skeleton,
                exceptions: None,
                ..
            }) => skeleton.might_contain_substring(needle, alphabet),
            // Exception rows may hold any bytes, so the alphabet cannot reject.
            Self::Nibble16(PackedResidual {
                exceptions: Some(_),
                ..
            })
            | Self::Radix64(PackedResidual {
                exceptions: Some(_),
                ..
            })
            | Self::SkeletonNibble16(SkeletonResidual {
                exceptions: Some(_),
                ..
            }) => true,
        }
    }

    /// Zero-false-negative clean-row check: true iff every byte of `needle` can appear in a
    /// non-exception row under ASCII case-insensitive matching (for `SkeletonNibble16`, also
    /// requires `needle.len() <= skeleton.total_len()`). Callers must still patch
    /// [`Self::exceptions`] when this returns `false`.
    #[inline]
    pub(super) fn covers_ignore_ascii_case(&self, needle: &[u8]) -> bool {
        match self {
            Self::Nibble16(PackedResidual { alphabet, .. }) => {
                alphabet.covers_ignore_ascii_case(needle)
            }
            Self::Radix64(PackedResidual { alphabet, .. }) => {
                alphabet.covers_ignore_ascii_case(needle)
            }
            Self::SkeletonNibble16(SkeletonResidual {
                alphabet, skeleton, ..
            }) => skeleton.covers_ignore_ascii_case(needle, alphabet),
        }
    }

    /// Clean-row check for ASCII case-insensitive equality on `Direct` blocks. Callers must still
    /// patch [`Self::exceptions`] when this returns `false`.
    #[inline]
    pub(super) fn might_eq_ignore_ascii_case(&self, needle: &[u8]) -> bool {
        match self {
            Self::SkeletonNibble16(SkeletonResidual {
                alphabet, skeleton, ..
            }) => skeleton.matches_row_ignore_ascii_case(needle, alphabet),
            Self::Nibble16(_) | Self::Radix64(_) => self.covers_ignore_ascii_case(needle),
        }
    }

    /// Clean-row check for ASCII case-insensitive `starts_with` on `Direct` blocks. Callers must
    /// still patch [`Self::exceptions`] when this returns `false`.
    #[inline]
    pub(super) fn might_start_with_ignore_ascii_case(&self, prefix: &[u8]) -> bool {
        match self {
            Self::SkeletonNibble16(SkeletonResidual {
                alphabet, skeleton, ..
            }) => skeleton.matches_prefix_ignore_ascii_case(prefix, alphabet),
            Self::Nibble16(_) | Self::Radix64(_) => self.covers_ignore_ascii_case(prefix),
        }
    }

    /// Clean-row check for ASCII case-insensitive `ends_with` on `Direct` blocks. Callers must
    /// still patch [`Self::exceptions`] when this returns `false`.
    #[inline]
    pub(super) fn might_end_with_ignore_ascii_case(&self, suffix: &[u8]) -> bool {
        match self {
            Self::SkeletonNibble16(SkeletonResidual {
                alphabet, skeleton, ..
            }) => skeleton.matches_suffix_ignore_ascii_case(suffix, alphabet),
            Self::Nibble16(_) | Self::Radix64(_) => self.covers_ignore_ascii_case(suffix),
        }
    }

    /// Fills `target` for a row with no packed bytes: an inline-copied PFOR exception, else
    /// nothing (an empty row, or an exception the caller patches).
    #[inline(always)]
    pub(super) fn decode_row_simd_unpacked(
        &self,
        row_id: usize,
        residual_len: usize,
        target: &mut [u8],
        exception_rows: ExceptionRows,
    ) {
        let copy_exception = exception_rows == ExceptionRows::CopyInline;
        if copy_exception
            && let Some(raw) = self
                .exceptions()
                .and_then(|exception| exception.get(narrow(row_id)))
        {
            target[..raw.len()].copy_from_slice(raw);
        } else {
            assert!(
                residual_len == 0 || !copy_exception,
                "an empty packed row is an empty row, or an exception the caller patches"
            );
        }
    }

    /// Decode a single row (`O(1)` random access) into `target`, copying PFOR exceptions directly
    /// and bypassing SIMD dispatch when `target.len() < 16` or for tiny non-skeleton residuals.
    #[inline]
    pub(super) fn decode_single_row(&self, row_id: usize, residual_len: usize, target: &mut [u8]) {
        assert!(
            target.len() >= residual_len,
            "the caller sized target for this row's residual"
        );
        let (packed_start, packed_end) = self.packed_row_span(row_id);
        if packed_start == packed_end {
            self.decode_row_simd_unpacked(row_id, residual_len, target, ExceptionRows::CopyInline);
            return;
        }
        if target.len() < 16 || (!matches!(self, Self::SkeletonNibble16(_)) && residual_len <= 8) {
            self.decode_packed_row_scalar(packed_start, packed_end, residual_len, target);
        } else {
            self.decode_packed_row_simd(packed_start, packed_end, residual_len, target);
        }
    }

    #[inline(always)]
    fn packed_row_span(&self, row_id: usize) -> (usize, usize) {
        match self {
            Self::Nibble16(residual) => residual.row_span(row_id),
            Self::Radix64(residual) => residual.row_span(row_id),
            Self::SkeletonNibble16(residual) => {
                let packed_len = usize::from(residual.skeleton.variable_len()).div_ceil(2);
                skeleton_row_span(residual.byte_offsets.as_deref(), packed_len, row_id)
            }
        }
    }

    #[inline(always)]
    fn decode_packed_row_scalar(
        &self,
        packed_start: usize,
        packed_end: usize,
        residual_len: usize,
        target: &mut [u8],
    ) {
        match self {
            Self::Nibble16(residual) => decode_nibble16_scalar(
                &residual.payload[packed_start..packed_end],
                residual_len,
                &residual.alphabet,
                target,
            ),
            Self::Radix64(residual) => decode_radix64_scalar(
                &residual.payload[packed_start..packed_end],
                residual_len,
                &residual.alphabet,
                target,
            ),
            Self::SkeletonNibble16(residual) => residual.skeleton.decode_row_scalar(
                &residual.payload[packed_start..packed_end],
                &residual.alphabet,
                target,
            ),
        }
    }

    #[inline(always)]
    fn decode_packed_row_simd(
        &self,
        packed_start: usize,
        packed_end: usize,
        residual_len: usize,
        target: &mut [u8],
    ) {
        match self {
            Self::Nibble16(residual) => dispatch!(Level::new(), simd => {
                let registers = NibbleSimdRegisters::load(simd, &residual.alphabet);
                decode_nibble16_simd(
                    simd,
                    &residual.payload[packed_start..],
                    residual_len,
                    registers,
                    target,
                );
            }),
            Self::Radix64(residual) => dispatch!(Level::new(), simd => {
                let registers = Radix64SimdRegisters::load(simd, &residual.alphabet);
                decode_radix64_simd(
                    &residual.payload,
                    packed_start..packed_end,
                    residual_len,
                    registers,
                    &residual.alphabet,
                    target,
                );
            }),
            Self::SkeletonNibble16(residual) => dispatch!(Level::new(), simd => {
                let nibble = NibbleSimdRegisters::load(simd, &residual.alphabet);
                let skeleton_regs = SkeletonSimdRegisters::load(simd, &residual.skeleton);
                residual.skeleton.decode_row_simd(
                    simd,
                    &residual.payload[packed_start..],
                    nibble,
                    skeleton_regs,
                    target,
                );
            }),
        }
    }

    /// Compressed-domain row-to-row lexicographic compare when both rows are non-exception packed
    /// payloads (`Nibble16` / `Radix64`). Returns `None` when either row may be a PFOR exception
    /// or for `SkeletonNibble16`.
    #[inline]
    pub(super) fn row_pair_cmp(
        &self,
        left_row_id: usize,
        left_len: usize,
        right_row_id: usize,
        right_len: usize,
    ) -> Option<Ordering> {
        match self {
            Self::Nibble16(residual) => {
                residual.row_pair_cmp(left_row_id, left_len, right_row_id, right_len)
            }
            Self::Radix64(residual) => {
                residual.row_pair_cmp(left_row_id, left_len, right_row_id, right_len)
            }
            Self::SkeletonNibble16(_) => None,
        }
    }

    /// Compressed-domain row-to-row equality when both rows are non-exception packed payloads.
    /// Returns `None` when either row may be a PFOR exception and must fall back to decoded
    /// compare.
    #[inline]
    pub(super) fn row_pair_eq(&self, left_row_id: usize, right_row_id: usize) -> Option<bool> {
        let PackedRowPair {
            left,
            right,
            has_exceptions,
        } = match self {
            Self::SkeletonNibble16(SkeletonResidual {
                skeleton,
                byte_offsets,
                payload,
                exceptions,
                ..
            }) => {
                let packed_variable_len = usize::from(skeleton.variable_len()).div_ceil(2);
                let (left_start, left_end) =
                    skeleton_row_span(byte_offsets.as_deref(), packed_variable_len, left_row_id);
                let (right_start, right_end) =
                    skeleton_row_span(byte_offsets.as_deref(), packed_variable_len, right_row_id);
                PackedRowPair {
                    left: &payload[left_start..left_end],
                    right: &payload[right_start..right_end],
                    has_exceptions: exceptions.is_some(),
                }
            }
            Self::Nibble16(PackedResidual {
                byte_offsets,
                payload,
                exceptions,
                ..
            })
            | Self::Radix64(PackedResidual {
                byte_offsets,
                payload,
                exceptions,
                ..
            }) => PackedRowPair {
                left: &payload
                    [byte_offsets[left_row_id] as usize..byte_offsets[left_row_id + 1] as usize],
                right: &payload
                    [byte_offsets[right_row_id] as usize..byte_offsets[right_row_id + 1] as usize],
                has_exceptions: exceptions.is_some(),
            },
        };
        // With exceptions, an empty packed span may be an exception row whose bytes live in the
        // exception table, so only two packed rows compare in place.
        let both_packed = !left.is_empty() && !right.is_empty();
        if has_exceptions && !both_packed {
            None
        } else {
            Some(left == right)
        }
    }

    /// Scalar compressed-domain residual equality for `Nibble16` and `Radix64` (`None` for
    /// Scalar compressed-domain residual equality across all radix variants (avoids SIMD dispatch
    /// and prefix re-copy on `PrefixFrame + SkeletonNibble16`).
    #[inline]
    pub(super) fn row_eq(&self, row_id: usize, remaining: &[u8]) -> bool {
        match self {
            Self::Nibble16(packed) => packed.row_eq(row_id, remaining),
            Self::Radix64(packed) => packed.row_eq(row_id, remaining),
            Self::SkeletonNibble16(skel) => skel.row_eq(row_id, remaining),
        }
    }

    /// Scalar compressed-domain residual prefix match across all radix variants.
    #[inline]
    pub(super) fn row_starts_with(&self, row_id: usize, remaining: &[u8]) -> bool {
        match self {
            Self::Nibble16(packed) => packed.row_starts_with(row_id, remaining),
            Self::Radix64(packed) => packed.row_starts_with(row_id, remaining),
            Self::SkeletonNibble16(skel) => skel.row_starts_with(row_id, remaining),
        }
    }

    /// Scalar compressed-domain residual suffix match across all radix variants.
    #[inline]
    pub(super) fn row_matches_suffix(
        &self,
        row_id: usize,
        target: &[u8],
        placement: SuffixPlacement,
    ) -> bool {
        match self {
            Self::Nibble16(packed) => packed.row_matches_suffix(row_id, target, placement),
            Self::Radix64(packed) => packed.row_matches_suffix(row_id, target, placement),
            Self::SkeletonNibble16(skel) => skel.row_matches_suffix(row_id, target, placement),
        }
    }

    /// Scalar compressed-domain lexicographic comparison across all radix variants.
    #[inline]
    pub(super) fn row_compare(
        &self,
        row_id: usize,
        residual_len: usize,
        remaining_bound: &[u8],
    ) -> Option<Ordering> {
        match self {
            Self::Nibble16(packed) => packed.row_compare(row_id, residual_len, remaining_bound),
            Self::Radix64(packed) => packed.row_compare(row_id, residual_len, remaining_bound),
            Self::SkeletonNibble16(skel) => skel.row_compare(row_id, remaining_bound),
        }
    }
}

impl SkeletonResidual {
    #[inline(always)]
    fn with_row_slice<R>(&self, row_id: usize, f: impl FnOnce(&[u8]) -> R) -> R {
        let packed_len = usize::from(self.skeleton.variable_len()).div_ceil(2);
        let (start, end) = skeleton_row_span(self.byte_offsets.as_deref(), packed_len, row_id);
        if start == end {
            let raw = self
                .exceptions
                .as_deref()
                .and_then(|ex| ex.get(narrow(row_id)))
                .expect("a valid SkeletonNibble16 row with empty packed span is a PFOR exception");
            return f(raw);
        }
        let mut buf = [0u8; 64];
        let total_len = usize::from(self.skeleton.total_len());
        self.skeleton.decode_row_scalar(
            &self.payload[start..end],
            &self.alphabet,
            &mut buf[..total_len],
        );
        f(&buf[..total_len])
    }

    #[inline(always)]
    pub(crate) fn row_eq(&self, row_id: usize, remaining: &[u8]) -> bool {
        self.with_row_slice(row_id, |row| row == remaining)
    }

    #[inline(always)]
    pub(crate) fn row_starts_with(&self, row_id: usize, remaining: &[u8]) -> bool {
        self.with_row_slice(row_id, |row| row.starts_with(remaining))
    }

    #[inline(always)]
    pub(crate) fn row_matches_suffix(
        &self,
        row_id: usize,
        target: &[u8],
        placement: SuffixPlacement,
    ) -> bool {
        self.with_row_slice(row_id, |row| match placement {
            SuffixPlacement::Whole => row == target,
            SuffixPlacement::Tail { .. } => row.ends_with(target),
        })
    }

    #[inline(always)]
    pub(crate) fn row_compare(&self, row_id: usize, remaining_bound: &[u8]) -> Option<Ordering> {
        Some(self.with_row_slice(row_id, |row| row.cmp(remaining_bound)))
    }
}

impl<A: PackedAlphabet> PackedResidual<A> {
    /// `row_id`'s packed byte span in `payload`; empty for an empty row or a PFOR exception.
    #[inline(always)]
    pub(crate) fn row_span(&self, row_id: usize) -> (usize, usize) {
        (
            self.byte_offsets[row_id] as usize,
            self.byte_offsets[row_id + 1] as usize,
        )
    }

    #[inline(always)]
    pub(crate) fn row_eq(&self, row_id: usize, remaining: &[u8]) -> bool {
        let (payload_start, payload_end) = self.row_span(row_id);
        if payload_start == payload_end {
            self.exceptions
                .as_deref()
                .and_then(|exception_store| exception_store.get(narrow(row_id)))
                .is_some_and(|raw| raw == remaining)
        } else {
            let compressed = &self.payload[payload_start..payload_end];
            assert!(
                A::packed_len(remaining.len()) <= compressed.len(),
                "callers check the row's residual length before comparing its packed bytes"
            );
            remaining.iter().enumerate().all(|(byte_index, &byte)| {
                self.alphabet.byte_at_index(compressed, byte_index) == byte
            })
        }
    }

    #[inline(always)]
    pub(crate) fn row_starts_with(&self, row_id: usize, remaining: &[u8]) -> bool {
        let (payload_start, payload_end) = self.row_span(row_id);
        if payload_start == payload_end {
            self.exceptions
                .as_deref()
                .and_then(|exception_store| exception_store.get(narrow(row_id)))
                .is_some_and(|raw| raw.starts_with(remaining))
        } else {
            let compressed = &self.payload[payload_start..payload_end];
            assert!(
                A::packed_len(remaining.len()) <= compressed.len(),
                "callers check the row's residual length before comparing its packed bytes"
            );
            remaining.iter().enumerate().all(|(byte_index, &byte)| {
                self.alphabet.byte_at_index(compressed, byte_index) == byte
            })
        }
    }

    #[inline(always)]
    pub(crate) fn row_matches_suffix(
        &self,
        row_id: usize,
        target: &[u8],
        placement: SuffixPlacement,
    ) -> bool {
        let (payload_start, payload_end) = self.row_span(row_id);
        if payload_start == payload_end {
            self.exceptions
                .as_deref()
                .and_then(|exception_store| exception_store.get(narrow(row_id)))
                .is_some_and(|raw| match placement {
                    SuffixPlacement::Whole => raw == target,
                    SuffixPlacement::Tail { .. } => raw.ends_with(target),
                })
        } else {
            let start_offset = match placement {
                SuffixPlacement::Whole => 0,
                SuffixPlacement::Tail { start_offset } => start_offset as usize,
            };
            let compressed = &self.payload[payload_start..payload_end];
            assert!(
                A::packed_len(start_offset + target.len()) <= compressed.len(),
                "callers check that the suffix ends inside the row's residual"
            );
            target.iter().enumerate().all(|(byte_index, &byte)| {
                self.alphabet
                    .byte_at_index(compressed, start_offset + byte_index)
                    == byte
            })
        }
    }

    #[inline(always)]
    pub(crate) fn row_compare(
        &self,
        row_id: usize,
        residual_len: usize,
        remaining_bound: &[u8],
    ) -> Option<Ordering> {
        let (payload_start, payload_end) = self.row_span(row_id);
        if payload_start == payload_end {
            return self
                .exceptions
                .as_deref()
                .and_then(|exception_store| exception_store.get(narrow(row_id)))
                .map(|raw| raw.cmp(remaining_bound));
        }
        let compressed = &self.payload[payload_start..payload_end];
        assert_eq!(
            A::packed_len(residual_len),
            compressed.len(),
            "a clean radix row packs exactly its residual length"
        );
        let compare_len = residual_len.min(remaining_bound.len());
        for (byte_index, &bound_byte) in remaining_bound[..compare_len].iter().enumerate() {
            let byte_order = self
                .alphabet
                .byte_at_index(compressed, byte_index)
                .cmp(&bound_byte);
            if byte_order != Ordering::Equal {
                return Some(byte_order);
            }
        }
        Some(residual_len.cmp(&remaining_bound.len()))
    }

    #[inline(always)]
    pub(crate) fn row_pair_cmp(
        &self,
        left_row_id: usize,
        left_len: usize,
        right_row_id: usize,
        right_len: usize,
    ) -> Option<Ordering> {
        let (left_start, left_end) = self.row_span(left_row_id);
        let (right_start, right_end) = self.row_span(right_row_id);
        if (left_start == left_end && left_len > 0) || (right_start == right_end && right_len > 0) {
            return None;
        }
        let left_compressed = &self.payload[left_start..left_end];
        let right_compressed = &self.payload[right_start..right_end];
        let compare_len = left_len.min(right_len);
        for byte_index in 0..compare_len {
            let order = self
                .alphabet
                .byte_at_index(left_compressed, byte_index)
                .cmp(&self.alphabet.byte_at_index(right_compressed, byte_index));
            if order != Ordering::Equal {
                return Some(order);
            }
        }
        Some(left_len.cmp(&right_len))
    }
}
