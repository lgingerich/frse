//! Unified bounded-alphabet SIMD radix residual family (`SkeletonNibble16`, `Nibble16`, `Radix64`).
//!
//! All three radix residual modes share PFOR-style sparse exception tables ([`RadixExceptions`]),
//! `O(1)` alphabet/template block pruning, preloaded-register `fearless_simd` decoding, and
//! (for `Nibble16` / `Radix64`) identical packed-alphabet scalar query logic via [`PackedAlphabet`].

use std::cmp::Ordering;
use std::ops::Range;

use fearless_simd::{Level, Simd, dispatch};

use crate::codecs::radix::{
    Alphabet16, Alphabet64, NibbleSimdRegisters, PackedAlphabet, Radix64SimdRegisters,
    RadixExceptions, RadixSimdRegisters, SkeletonSimdRegisters, SkeletonTemplate,
    decode_nibble16_simd, decode_radix64_simd,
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

/// `SkeletonNibble16` residual: fixed-length constant-delimiter template + 4-bit variable positions.
#[derive(Debug, Clone)]
pub(crate) struct SkeletonResidual {
    pub(crate) alphabet: Box<Alphabet16>,
    pub(crate) skeleton: Box<SkeletonTemplate>,
    /// `None` when `exceptions.is_none()` and the block has no `NULL`s (constant packed stride
    /// `ceil(variable_len / 2)`).
    pub(crate) offsets: Option<Vec<u32>>,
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
    pub(crate) offsets: Vec<u32>,
    /// Packed stream (padded `+32B` for SIMD loads).
    pub(crate) payload: Vec<u8>,
    /// Optional PFOR-style sparse exception patch table (`None` for clean blocks).
    pub(crate) exceptions: Option<Box<RadixExceptions>>,
}

/// Packed payload byte spans of two rows being compared.
struct PackedRowPair<'a> {
    left: Range<usize>,
    right: Range<usize>,
    payload: &'a [u8],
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

    /// Zero-false-negative block pruning check for exact equality against `needle` on `Direct` blocks.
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
                total_len: skeleton.total_len(),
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
        let copy_exception = exception_rows == ExceptionRows::CopyInline;
        assert!(
            target.len() >= residual_len,
            "the caller sized target for this row's residual"
        );
        match (self, registers) {
            (
                Self::Nibble16(PackedResidual {
                    offsets,
                    payload,
                    exceptions,
                    ..
                }),
                RadixSimdRegisters::Nibble16(nibble_registers),
            ) => {
                let (packed_start, packed_end) =
                    (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                if packed_start < packed_end {
                    decode_nibble16_simd(
                        nibble_registers.lut.simd,
                        &payload[packed_start..],
                        residual_len,
                        nibble_registers,
                        target,
                    );
                } else if copy_exception
                    && let Some(raw) = exceptions
                        .as_deref()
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
            (
                Self::Radix64(PackedResidual {
                    alphabet,
                    offsets,
                    payload,
                    exceptions,
                }),
                RadixSimdRegisters::Radix64(radix_registers),
            ) => {
                let (packed_start, packed_end) =
                    (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                if packed_start < packed_end {
                    decode_radix64_simd(
                        payload,
                        packed_start..packed_end,
                        residual_len,
                        radix_registers,
                        alphabet,
                        target,
                    );
                } else if copy_exception
                    && let Some(raw) = exceptions
                        .as_deref()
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
            (
                Self::SkeletonNibble16(SkeletonResidual {
                    skeleton,
                    offsets,
                    payload,
                    exceptions,
                    ..
                }),
                RadixSimdRegisters::Skeleton {
                    nibble: nibble_registers,
                    skeleton: skeleton_registers,
                    packed_len,
                    total_len,
                },
            ) => {
                let packed_len = usize::from(packed_len);
                let total_len = usize::from(total_len);
                let (packed_start, packed_end) =
                    skeleton_row_span(offsets.as_deref(), packed_len, row_id);
                if packed_start < packed_end {
                    skeleton.decode_row_simd(
                        nibble_registers.lut.simd,
                        &payload[packed_start..],
                        nibble_registers,
                        skeleton_registers,
                        target,
                    );
                } else if copy_exception
                    && let Some(raw) = exceptions
                        .as_deref()
                        .and_then(|exception| exception.get(narrow(row_id)))
                {
                    target[..raw.len()].copy_from_slice(raw);
                } else if packed_len == 0 && residual_len == total_len {
                    target[..total_len].copy_from_slice(&skeleton.template_bytes()[..total_len]);
                } else {
                    assert!(
                        residual_len == 0 || !copy_exception,
                        "an empty packed row is an empty row, or an exception the caller patches"
                    );
                }
            }
            _ => unreachable!("RadixSimdRegisters always matches its RadixResidual variant"),
        }
    }

    /// Decode a single row (`O(1)` random access) into `target` (pre-padded `+32B`), copying PFOR
    /// exceptions directly without dispatching SIMD.
    #[inline]
    pub(super) fn decode_single_row(&self, row_id: usize, residual_len: usize, target: &mut [u8]) {
        if let Some(exception_store) = self.exceptions() {
            let is_empty_packed = match self {
                Self::SkeletonNibble16(SkeletonResidual {
                    skeleton, offsets, ..
                }) => {
                    let packed_len = usize::from(skeleton.variable_len()).div_ceil(2);
                    let (start, end) = skeleton_row_span(offsets.as_deref(), packed_len, row_id);
                    start == end
                }
                Self::Nibble16(PackedResidual { offsets, .. })
                | Self::Radix64(PackedResidual { offsets, .. }) => {
                    offsets[row_id] == offsets[row_id + 1]
                }
            };
            if is_empty_packed && let Some(raw) = exception_store.get(narrow(row_id)) {
                target[..raw.len()].copy_from_slice(raw);
                return;
            }
        }
        dispatch!(Level::new(), simd => {
            let registers = self.load_simd_registers(simd);
            self.decode_row_simd(
                registers,
                row_id,
                residual_len,
                target,
                ExceptionRows::CallerPatches,
            );
        });
    }

    /// Compressed-domain row-to-row equality when both rows are non-exception packed payloads.
    /// Returns `None` when either row may be a PFOR exception and must fall back to decoded compare.
    #[inline]
    pub(super) fn row_pair_eq(&self, left_row_id: usize, right_row_id: usize) -> Option<bool> {
        let PackedRowPair {
            left:
                Range {
                    start: left_start,
                    end: left_end,
                },
            right:
                Range {
                    start: right_start,
                    end: right_end,
                },
            payload,
            has_exceptions,
        } = match self {
            Self::SkeletonNibble16(SkeletonResidual {
                skeleton,
                offsets,
                payload,
                exceptions,
                ..
            }) => {
                let packed_variable_len = usize::from(skeleton.variable_len()).div_ceil(2);
                let (left_start, left_end) =
                    skeleton_row_span(offsets.as_deref(), packed_variable_len, left_row_id);
                let (right_start, right_end) =
                    skeleton_row_span(offsets.as_deref(), packed_variable_len, right_row_id);
                PackedRowPair {
                    left: left_start..left_end,
                    right: right_start..right_end,
                    payload: payload.as_slice(),
                    has_exceptions: exceptions.is_some(),
                }
            }
            Self::Nibble16(PackedResidual {
                offsets,
                payload,
                exceptions,
                ..
            })
            | Self::Radix64(PackedResidual {
                offsets,
                payload,
                exceptions,
                ..
            }) => PackedRowPair {
                left: offsets[left_row_id] as usize..offsets[left_row_id + 1] as usize,
                right: offsets[right_row_id] as usize..offsets[right_row_id + 1] as usize,
                payload: payload.as_slice(),
                has_exceptions: exceptions.is_some(),
            },
        };
        if !has_exceptions || (left_start < left_end && right_start < right_end) {
            Some(payload[left_start..left_end] == payload[right_start..right_end])
        } else {
            None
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
    #[inline(always)]
    pub(crate) fn row_eq(&self, row_id: usize, remaining: &[u8]) -> bool {
        let (payload_start, payload_end) = (
            self.offsets[row_id] as usize,
            self.offsets[row_id + 1] as usize,
        );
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
        let (payload_start, payload_end) = (
            self.offsets[row_id] as usize,
            self.offsets[row_id + 1] as usize,
        );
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
        let (payload_start, payload_end) = (
            self.offsets[row_id] as usize,
            self.offsets[row_id + 1] as usize,
        );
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
        let (payload_start, payload_end) = (
            self.offsets[row_id] as usize,
            self.offsets[row_id + 1] as usize,
        );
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
