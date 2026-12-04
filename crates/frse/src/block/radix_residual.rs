//! Unified bounded-alphabet SIMD radix residual family (`SkeletonNibble16`, `Nibble16`, `Radix64`).
//!
//! All three radix residual modes share PFOR-style sparse exception tables ([`RadixExceptions`]),
//! `O(1)` alphabet/template block pruning, preloaded-register `fearless_simd` decoding, and
//! (for `Nibble16` / `Radix64`) identical packed-alphabet scalar query logic via [`PackedAlphabet`].

use std::cmp::Ordering;

use fearless_simd::{Level, Simd, dispatch};

use crate::codecs::radix::{
    Alphabet16, Alphabet64, NibbleSimdRegisters, PackedAlphabet, Radix64SimdRegisters,
    RadixExceptions, RadixSimdRegisters, SkeletonSimdRegisters, SkeletonTemplate,
    decode_nibble16_simd, decode_radix64_simd,
};

use super::{ResidualMode, skeleton_row_span};

/// Bounded-alphabet SIMD bit-packing residual payload (`SkeletonNibble16`, `Nibble16`, `Radix64`).
#[derive(Debug, Clone)]
pub(crate) enum RadixResidual {
    SkeletonNibble16 {
        alphabet: Box<Alphabet16>,
        skeleton: Box<SkeletonTemplate>,
        /// `None` when `exceptions.is_none()` and the block has no `NULL`s (constant packed stride
        /// `ceil(var_len / 2)`).
        offsets: Option<Vec<u32>>,
        /// 4-bit packed variable-position stream (padded `+32B` for SIMD loads).
        payload: Vec<u8>,
        /// Optional PFOR-style sparse exception patch table (`None` for clean blocks).
        exceptions: Option<Box<RadixExceptions>>,
    },
    Nibble16 {
        alphabet: Box<Alphabet16>,
        offsets: Vec<u32>,
        /// 4-bit packed nibble stream (padded `+32B` for SIMD loads).
        payload: Vec<u8>,
        /// Optional PFOR-style sparse exception patch table (`None` for clean blocks).
        exceptions: Option<Box<RadixExceptions>>,
    },
    Radix64 {
        alphabet: Box<Alphabet64>,
        offsets: Vec<u32>,
        /// 6-bit packed radix stream (padded `+32B` for SIMD loads).
        payload: Vec<u8>,
        /// Optional PFOR-style sparse exception patch table (`None` for clean blocks).
        exceptions: Option<Box<RadixExceptions>>,
    },
}

impl RadixResidual {
    /// Wire-format residual mode tag for this radix variant.
    #[inline(always)]
    pub(super) const fn mode(&self) -> ResidualMode {
        match self {
            Self::SkeletonNibble16 { .. } => ResidualMode::SkeletonNibble16,
            Self::Nibble16 { .. } => ResidualMode::Nibble16,
            Self::Radix64 { .. } => ResidualMode::Radix64,
        }
    }

    /// Optional PFOR sparse exception table (`None` for clean radix blocks).
    #[inline(always)]
    pub(super) fn exceptions(&self) -> Option<&RadixExceptions> {
        match self {
            Self::SkeletonNibble16 { exceptions, .. }
            | Self::Nibble16 { exceptions, .. }
            | Self::Radix64 { exceptions, .. } => exceptions.as_deref(),
        }
    }

    /// Zero-false-negative block pruning check for exact equality against `needle` on `Direct` blocks.
    #[inline]
    pub(super) fn might_contain_needle(&self, needle: &[u8]) -> bool {
        match self {
            Self::Nibble16 {
                alphabet,
                exceptions: None,
                ..
            } => alphabet.covers(needle),
            Self::Radix64 {
                alphabet,
                exceptions: None,
                ..
            } => alphabet.covers(needle),
            Self::SkeletonNibble16 {
                alphabet,
                skeleton,
                exceptions: None,
                ..
            } => skeleton.matches_row(needle, alphabet),
            _ => true,
        }
    }

    /// Zero-false-negative block pruning check for prefix `prefix` on `Direct` blocks.
    #[inline]
    pub(super) fn might_start_with(&self, prefix: &[u8]) -> bool {
        match self {
            Self::Nibble16 {
                alphabet,
                exceptions: None,
                ..
            } => alphabet.covers(prefix),
            Self::Radix64 {
                alphabet,
                exceptions: None,
                ..
            } => alphabet.covers(prefix),
            Self::SkeletonNibble16 {
                alphabet,
                skeleton,
                exceptions: None,
                ..
            } => skeleton.matches_prefix(prefix, alphabet),
            _ => true,
        }
    }

    /// Zero-false-negative block pruning check for substring `needle` on `Direct` blocks.
    #[inline]
    pub(super) fn might_contain_substring(&self, needle: &[u8]) -> bool {
        match self {
            Self::Nibble16 {
                alphabet,
                exceptions: None,
                ..
            } => alphabet.covers(needle),
            Self::Radix64 {
                alphabet,
                exceptions: None,
                ..
            } => alphabet.covers(needle),
            Self::SkeletonNibble16 {
                alphabet,
                skeleton,
                exceptions: None,
                ..
            } => skeleton.might_contain_substring(needle, alphabet),
            _ => true,
        }
    }

    /// Preload the `fearless_simd` LUT/scatter registers for this radix variant once per scan.
    #[inline(always)]
    pub(super) fn load_simd_regs<S: Simd>(&self, simd: S) -> RadixSimdRegisters<S> {
        match self {
            Self::Nibble16 { alphabet, .. } => {
                RadixSimdRegisters::Nibble16(NibbleSimdRegisters::load(simd, alphabet))
            }
            Self::Radix64 { alphabet, .. } => {
                RadixSimdRegisters::Radix64(Radix64SimdRegisters::load(simd, alphabet))
            }
            Self::SkeletonNibble16 {
                alphabet, skeleton, ..
            } => RadixSimdRegisters::Skeleton {
                nibble: NibbleSimdRegisters::load(simd, alphabet),
                skeleton: SkeletonSimdRegisters::load(simd, skeleton),
                packed_len: usize::from(skeleton.var_len).div_ceil(2),
                total_len: usize::from(skeleton.total_len),
            },
        }
    }

    /// Decode `row_idx`'s residual (`residual_len` output bytes) into `dst` (which must have at
    /// least `residual_len + 32` writable bytes for SIMD stores) using preloaded `regs`.
    ///
    /// When `copy_exception` is `true`, PFOR exception rows (`packed_start == packed_end`) are
    /// copied inline from `exceptions`; when `false`, the caller patches exceptions in a batch
    /// pass after the scan loop.
    #[inline(always)]
    pub(super) fn decode_row_simd<S: Simd>(
        &self,
        simd: S,
        regs: RadixSimdRegisters<S>,
        row_idx: usize,
        residual_len: usize,
        dst: &mut [u8],
        copy_exception: bool,
    ) {
        match (self, regs) {
            (
                Self::Nibble16 {
                    alphabet,
                    offsets,
                    payload,
                    exceptions,
                },
                RadixSimdRegisters::Nibble16(nib_regs),
            ) => {
                let (packed_start, packed_end) =
                    (offsets[row_idx] as usize, offsets[row_idx + 1] as usize);
                if packed_start < packed_end {
                    decode_nibble16_simd(
                        simd,
                        &payload[packed_start..],
                        residual_len,
                        nib_regs,
                        alphabet,
                        dst,
                    );
                } else if copy_exception
                    && let Some(raw) = exceptions.as_deref().and_then(|exc| exc.get(row_idx))
                {
                    dst[..raw.len()].copy_from_slice(raw);
                }
            }
            (
                Self::Radix64 {
                    alphabet,
                    offsets,
                    payload,
                    exceptions,
                },
                RadixSimdRegisters::Radix64(radix_regs),
            ) => {
                let (packed_start, packed_end) =
                    (offsets[row_idx] as usize, offsets[row_idx + 1] as usize);
                if packed_start < packed_end {
                    decode_radix64_simd(
                        simd,
                        &payload[packed_start..],
                        packed_end - packed_start,
                        residual_len,
                        radix_regs,
                        alphabet,
                        dst,
                    );
                } else if copy_exception
                    && let Some(raw) = exceptions.as_deref().and_then(|exc| exc.get(row_idx))
                {
                    dst[..raw.len()].copy_from_slice(raw);
                }
            }
            (
                Self::SkeletonNibble16 {
                    alphabet,
                    skeleton,
                    offsets,
                    payload,
                    exceptions,
                },
                RadixSimdRegisters::Skeleton {
                    nibble: nib_regs,
                    skeleton: skel_regs,
                    packed_len,
                    total_len,
                },
            ) => {
                let (packed_start, packed_end) =
                    skeleton_row_span(offsets.as_deref(), packed_len, row_idx);
                if packed_start < packed_end {
                    skeleton.decode_row_simd(
                        simd,
                        &payload[packed_start..],
                        nib_regs,
                        skel_regs,
                        alphabet,
                        dst,
                    );
                } else if copy_exception
                    && let Some(raw) = exceptions.as_deref().and_then(|exc| exc.get(row_idx))
                {
                    dst[..raw.len()].copy_from_slice(raw);
                } else if packed_len == 0 && residual_len == total_len {
                    dst[..total_len].copy_from_slice(&skeleton.template_bytes[..total_len]);
                }
            }
            _ => unreachable!("RadixSimdRegisters always matches its RadixResidual variant"),
        }
    }

    /// Decode a single row (`O(1)` random access) into `dst` (pre-padded `+32B`), copying PFOR
    /// exceptions directly without dispatching SIMD.
    #[inline]
    pub(super) fn decode_single_row(&self, row_id: usize, residual_len: usize, dst: &mut [u8]) {
        if let Some(exc_store) = self.exceptions() {
            let is_empty_packed = match self {
                Self::SkeletonNibble16 {
                    skeleton, offsets, ..
                } => {
                    let packed_len = usize::from(skeleton.var_len).div_ceil(2);
                    let (start, end) = skeleton_row_span(offsets.as_deref(), packed_len, row_id);
                    start == end
                }
                Self::Nibble16 { offsets, .. } | Self::Radix64 { offsets, .. } => {
                    offsets[row_id] == offsets[row_id + 1]
                }
            };
            if is_empty_packed && let Some(raw) = exc_store.get(row_id) {
                dst[..raw.len()].copy_from_slice(raw);
                return;
            }
        }
        dispatch!(Level::new(), simd => {
            let regs = self.load_simd_regs(simd);
            self.decode_row_simd(simd, regs, row_id, residual_len, dst, false);
        });
    }

    /// Compressed-domain row-to-row equality when both rows are non-exception packed payloads.
    /// Returns `None` when either row may be a PFOR exception and must fall back to decoded compare.
    #[inline]
    pub(super) fn row_pair_eq(&self, left_row_id: usize, right_row_id: usize) -> Option<bool> {
        let (start_a, end_a, start_b, end_b, payload, has_exceptions) = match self {
            Self::SkeletonNibble16 {
                skeleton,
                offsets,
                payload,
                exceptions,
                ..
            } => {
                let packed_var_len = usize::from(skeleton.var_len).div_ceil(2);
                let (start_a, end_a) =
                    skeleton_row_span(offsets.as_deref(), packed_var_len, left_row_id);
                let (start_b, end_b) =
                    skeleton_row_span(offsets.as_deref(), packed_var_len, right_row_id);
                (
                    start_a,
                    end_a,
                    start_b,
                    end_b,
                    payload.as_slice(),
                    exceptions.is_some(),
                )
            }
            Self::Nibble16 {
                offsets,
                payload,
                exceptions,
                ..
            }
            | Self::Radix64 {
                offsets,
                payload,
                exceptions,
                ..
            } => (
                offsets[left_row_id] as usize,
                offsets[left_row_id + 1] as usize,
                offsets[right_row_id] as usize,
                offsets[right_row_id + 1] as usize,
                payload.as_slice(),
                exceptions.is_some(),
            ),
        };
        if !has_exceptions || (start_a < end_a && start_b < end_b) {
            Some(payload[start_a..end_a] == payload[start_b..end_b])
        } else {
            None
        }
    }

    /// Scalar compressed-domain residual equality for `Nibble16` and `Radix64` (`None` for
    /// `SkeletonNibble16`, which falls back to SIMD row decode).
    #[inline]
    pub(super) fn row_eq(&self, row_id: usize, remaining: &[u8]) -> Option<bool> {
        match self {
            Self::Nibble16 {
                alphabet,
                offsets,
                payload,
                exceptions,
            } => Some(packed_row_eq(
                alphabet.as_ref(),
                offsets,
                payload,
                exceptions.as_deref(),
                row_id,
                remaining,
            )),
            Self::Radix64 {
                alphabet,
                offsets,
                payload,
                exceptions,
            } => Some(packed_row_eq(
                alphabet.as_ref(),
                offsets,
                payload,
                exceptions.as_deref(),
                row_id,
                remaining,
            )),
            Self::SkeletonNibble16 { .. } => None,
        }
    }

    /// Scalar compressed-domain residual prefix match for `Nibble16` and `Radix64`.
    #[inline]
    pub(super) fn row_starts_with(&self, row_id: usize, remaining: &[u8]) -> Option<bool> {
        match self {
            Self::Nibble16 {
                alphabet,
                offsets,
                payload,
                exceptions,
            } => Some(packed_row_starts_with(
                alphabet.as_ref(),
                offsets,
                payload,
                exceptions.as_deref(),
                row_id,
                remaining,
            )),
            Self::Radix64 {
                alphabet,
                offsets,
                payload,
                exceptions,
            } => Some(packed_row_starts_with(
                alphabet.as_ref(),
                offsets,
                payload,
                exceptions.as_deref(),
                row_id,
                remaining,
            )),
            Self::SkeletonNibble16 { .. } => None,
        }
    }

    /// Scalar compressed-domain residual suffix match for `Nibble16` and `Radix64`.
    #[inline]
    pub(super) fn row_matches_suffix(
        &self,
        row_id: usize,
        start_offset: usize,
        target: &[u8],
        exact: bool,
    ) -> Option<bool> {
        match self {
            Self::Nibble16 {
                alphabet,
                offsets,
                payload,
                exceptions,
            } => Some(packed_row_matches_suffix(
                alphabet.as_ref(),
                offsets,
                payload,
                exceptions.as_deref(),
                row_id,
                start_offset,
                target,
                exact,
            )),
            Self::Radix64 {
                alphabet,
                offsets,
                payload,
                exceptions,
            } => Some(packed_row_matches_suffix(
                alphabet.as_ref(),
                offsets,
                payload,
                exceptions.as_deref(),
                row_id,
                start_offset,
                target,
                exact,
            )),
            Self::SkeletonNibble16 { .. } => None,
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
            Self::Nibble16 {
                alphabet,
                offsets,
                payload,
                exceptions,
            } => packed_row_compare(
                alphabet.as_ref(),
                offsets,
                payload,
                exceptions.as_deref(),
                row_id,
                residual_len,
                remaining_bound,
            ),
            Self::Radix64 {
                alphabet,
                offsets,
                payload,
                exceptions,
            } => packed_row_compare(
                alphabet.as_ref(),
                offsets,
                payload,
                exceptions.as_deref(),
                row_id,
                residual_len,
                remaining_bound,
            ),
            Self::SkeletonNibble16 { .. } => None,
        }
    }
}

#[inline(always)]
fn packed_row_eq<A: PackedAlphabet>(
    alphabet: &A,
    offsets: &[u32],
    payload: &[u8],
    exceptions: Option<&RadixExceptions>,
    row_id: usize,
    remaining: &[u8],
) -> bool {
    let (payload_start, payload_end) = (offsets[row_id] as usize, offsets[row_id + 1] as usize);
    if payload_start == payload_end {
        exceptions
            .and_then(|exc_store| exc_store.get(row_id))
            .is_some_and(|raw| raw == remaining)
    } else {
        let compressed = &payload[payload_start..payload_end];
        remaining
            .iter()
            .enumerate()
            .all(|(byte_idx, &byte)| alphabet.byte_at_index(compressed, byte_idx) == byte)
    }
}

#[inline(always)]
fn packed_row_starts_with<A: PackedAlphabet>(
    alphabet: &A,
    offsets: &[u32],
    payload: &[u8],
    exceptions: Option<&RadixExceptions>,
    row_id: usize,
    remaining: &[u8],
) -> bool {
    let (payload_start, payload_end) = (offsets[row_id] as usize, offsets[row_id + 1] as usize);
    if payload_start == payload_end {
        exceptions
            .and_then(|exc_store| exc_store.get(row_id))
            .is_some_and(|raw| raw.starts_with(remaining))
    } else {
        let compressed = &payload[payload_start..payload_end];
        remaining
            .iter()
            .enumerate()
            .all(|(byte_idx, &byte)| alphabet.byte_at_index(compressed, byte_idx) == byte)
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn packed_row_matches_suffix<A: PackedAlphabet>(
    alphabet: &A,
    offsets: &[u32],
    payload: &[u8],
    exceptions: Option<&RadixExceptions>,
    row_id: usize,
    start_offset: usize,
    target: &[u8],
    exact: bool,
) -> bool {
    let (payload_start, payload_end) = (offsets[row_id] as usize, offsets[row_id + 1] as usize);
    if payload_start == payload_end {
        exceptions
            .and_then(|exc_store| exc_store.get(row_id))
            .is_some_and(|raw| {
                if exact {
                    raw == target
                } else {
                    raw.ends_with(target)
                }
            })
    } else {
        let compressed = &payload[payload_start..payload_end];
        target.iter().enumerate().all(|(byte_idx, &byte)| {
            alphabet.byte_at_index(compressed, start_offset + byte_idx) == byte
        })
    }
}

#[inline(always)]
fn packed_row_compare<A: PackedAlphabet>(
    alphabet: &A,
    offsets: &[u32],
    payload: &[u8],
    exceptions: Option<&RadixExceptions>,
    row_id: usize,
    residual_len: usize,
    remaining_bound: &[u8],
) -> Option<Ordering> {
    let (payload_start, payload_end) = (offsets[row_id] as usize, offsets[row_id + 1] as usize);
    if payload_start == payload_end {
        return exceptions
            .and_then(|exc_store| exc_store.get(row_id))
            .map(|raw| raw.cmp(remaining_bound));
    }
    let compressed = &payload[payload_start..payload_end];
    let compare_len = residual_len.min(remaining_bound.len());
    for (byte_idx, &bound_byte) in remaining_bound[..compare_len].iter().enumerate() {
        let byte_order = alphabet
            .byte_at_index(compressed, byte_idx)
            .cmp(&bound_byte);
        if byte_order != Ordering::Equal {
            return Some(byte_order);
        }
    }
    Some(residual_len.cmp(&remaining_bound.len()))
}
