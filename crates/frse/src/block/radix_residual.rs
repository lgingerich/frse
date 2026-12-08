//! Unified bounded-alphabet SIMD radix residual family (`SkeletonNibble16`, `Nibble16`, `Radix64`).
//!
//! All three radix residual modes share PFOR-style sparse exception tables ([`RadixExceptions`]),
//! `O(1)` alphabet/template block pruning, preloaded-register `fearless_simd` decoding, and (for
//! `Nibble16` / `Radix64`) identical packed-alphabet scalar query logic via [`PackedAlphabet`].

use std::cmp::Ordering;

use fearless_simd::{Level, Simd, dispatch};

use crate::codecs::radix::{
    Alphabet16, Alphabet64, NibbleSimdRegisters, PackedAlphabet, Radix64SimdRegisters,
    RadixExceptions, RadixSimdRegisters, SkeletonSimdRegisters, SkeletonTemplate,
    decode_nibble16_scalar, decode_nibble16_simd, decode_radix64_scalar, decode_radix64_simd,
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

    /// Preload the `fearless_simd` LUT/scatter registers for this radix variant once per scan.
    #[inline(always)]
    pub(super) fn load_simd_registers<S: Simd>(&self, simd: S) -> RadixSimdRegisters<S> {
        match self {
            Self::Nibble16(PackedResidual { alphabet, .. }) => {
                RadixSimdRegisters::Nibble16(NibbleSimdRegisters::load(simd, alphabet))
            }
            Self::Radix64(PackedResidual { alphabet, .. }) => {
                RadixSimdRegisters::Radix64(Radix64SimdRegisters::load(simd, alphabet))
            }
            Self::SkeletonNibble16(SkeletonResidual {
                alphabet, skeleton, ..
            }) => RadixSimdRegisters::Skeleton {
                nibble: NibbleSimdRegisters::load(simd, alphabet),
                skeleton: SkeletonSimdRegisters::load(simd, skeleton),
                packed_len: skeleton.variable_len().div_ceil(2),
            },
        }
    }

    /// Decode `row_id`'s residual (`residual_len` output bytes) into `target` using preloaded
    /// `registers`. `target` must hold at least `residual_len` bytes; `residual_len + 32` keeps the
    /// row on the SIMD store path.
    ///
    /// `exception_rows` says whether PFOR exception rows are copied inline from `exceptions` or
    /// patched by the caller. The SIMD token is the one `registers` were loaded with (every
    /// `fearless_simd` vector carries its token).
    #[inline(always)]
    pub(super) fn decode_row_simd<S: Simd>(
        &self,
        registers: RadixSimdRegisters<S>,
        row_id: usize,
        residual_len: usize,
        target: &mut [u8],
        exception_rows: ExceptionRows,
    ) {
        assert!(
            target.len() >= residual_len,
            "the caller sized target for this row's residual"
        );
        // Each arm decodes a packed row and returns; an unpacked row falls through.
        match (self, registers) {
            (Self::Nibble16(residual), RadixSimdRegisters::Nibble16(nibble_registers)) => {
                let (packed_start, packed_end) = residual.row_span(row_id);
                if packed_start < packed_end {
                    decode_nibble16_simd(
                        nibble_registers.lut.simd,
                        &residual.payload[packed_start..],
                        residual_len,
                        nibble_registers,
                        target,
                    );
                    return;
                }
            }
            (Self::Radix64(residual), RadixSimdRegisters::Radix64(radix_registers)) => {
                let (packed_start, packed_end) = residual.row_span(row_id);
                if packed_start < packed_end {
                    decode_radix64_simd(
                        &residual.payload,
                        packed_start..packed_end,
                        residual_len,
                        radix_registers,
                        &residual.alphabet,
                        target,
                    );
                    return;
                }
            }
            (
                Self::SkeletonNibble16(residual),
                RadixSimdRegisters::Skeleton {
                    nibble: nibble_registers,
                    skeleton: skeleton_registers,
                    packed_len,
                },
            ) => {
                let skeleton = &residual.skeleton;
                let (packed_start, packed_end) = skeleton_row_span(
                    residual.byte_offsets.as_deref(),
                    usize::from(packed_len),
                    row_id,
                );
                if packed_start < packed_end {
                    skeleton.decode_row_simd(
                        nibble_registers.lut.simd,
                        &residual.payload[packed_start..],
                        nibble_registers,
                        skeleton_registers,
                        target,
                    );
                    return;
                }
                // A skeleton has at least one variable position (`SkeletonTemplate::from_parts`),
                // so every unpacked skeleton row is an exception or NULL.
            }
            _ => unreachable!("RadixSimdRegisters always matches its RadixResidual variant"),
        }
        self.decode_row_simd_unpacked(row_id, residual_len, target, exception_rows);
    }

    /// Fills `target` for a row with no packed bytes: an inline-copied PFOR exception, else
    /// nothing (an empty row, or an exception the caller patches).
    #[inline(always)]
    fn decode_row_simd_unpacked(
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
    /// and bypassing SIMD dispatch when `target.len() < 16`.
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
        if target.len() < 16 {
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
    /// `SkeletonNibble16`, which falls back to SIMD row decode).
    #[inline]
    pub(super) fn row_eq(&self, row_id: usize, remaining: &[u8]) -> Option<bool> {
        match self {
            Self::Nibble16(packed) => Some(packed.row_eq(row_id, remaining)),
            Self::Radix64(packed) => Some(packed.row_eq(row_id, remaining)),
            Self::SkeletonNibble16(_) => None,
        }
    }

    /// Scalar compressed-domain residual prefix match for `Nibble16` and `Radix64`.
    #[inline]
    pub(super) fn row_starts_with(&self, row_id: usize, remaining: &[u8]) -> Option<bool> {
        match self {
            Self::Nibble16(packed) => Some(packed.row_starts_with(row_id, remaining)),
            Self::Radix64(packed) => Some(packed.row_starts_with(row_id, remaining)),
            Self::SkeletonNibble16(_) => None,
        }
    }

    /// Scalar compressed-domain residual suffix match for `Nibble16` and `Radix64`.
    #[inline]
    pub(super) fn row_matches_suffix(
        &self,
        row_id: usize,
        target: &[u8],
        placement: SuffixPlacement,
    ) -> Option<bool> {
        match self {
            Self::Nibble16(packed) => Some(packed.row_matches_suffix(row_id, target, placement)),
            Self::Radix64(packed) => Some(packed.row_matches_suffix(row_id, target, placement)),
            Self::SkeletonNibble16(_) => None,
        }
    }

    /// Scalar compressed-domain lexicographic comparison for `Nibble16` and `Radix64`.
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
            Self::SkeletonNibble16(_) => None,
        }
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
}
