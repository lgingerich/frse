//! Bounded-alphabet SIMD radix residual structs (`SkeletonNibble16`, `Nibble16`, `Radix64`)
//! produced by Stage 2 encoding before wire emission.

use super::ResidualMode;
use crate::codecs::radix::{Alphabet16, Alphabet64, RadixExceptions, SkeletonTemplate};

/// Bounded-alphabet SIMD bit-packing residual payload (`SkeletonNibble16`, `Nibble16`, `Radix64`).
#[derive(Debug, Clone)]
pub(crate) enum RadixResidual {
    SkeletonNibble16(SkeletonResidual),
    Nibble16(PackedResidual<Alphabet16>),
    Radix64(PackedResidual<Alphabet64>),
}

impl RadixResidual {
    #[inline(always)]
    pub(super) const fn mode(&self) -> ResidualMode {
        match self {
            Self::SkeletonNibble16(SkeletonResidual { .. }) => ResidualMode::SkeletonNibble16,
            Self::Nibble16(PackedResidual { .. }) => ResidualMode::Nibble16,
            Self::Radix64(PackedResidual { .. }) => ResidualMode::Radix64,
        }
    }

    #[inline(always)]
    pub(super) fn exceptions(&self) -> Option<&RadixExceptions> {
        match self {
            Self::SkeletonNibble16(SkeletonResidual { exceptions, .. })
            | Self::Nibble16(PackedResidual { exceptions, .. })
            | Self::Radix64(PackedResidual { exceptions, .. }) => exceptions.as_deref(),
        }
    }
}

/// `SkeletonNibble16` residual: fixed-length constant-delimiter template + 4-bit variable
/// positions.
#[derive(Debug, Clone)]
pub(crate) struct SkeletonResidual {
    pub(crate) alphabet: Box<Alphabet16>,
    pub(crate) skeleton: Box<SkeletonTemplate>,
    /// 64-row packed payload group offsets (`len == group_count + 1`).
    pub(crate) group_offsets: Vec<u32>,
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
    /// 64-row packed payload group offsets (`len == group_count + 1`).
    pub(crate) group_offsets: Vec<u32>,
    /// Packed stream (padded `+32B` for SIMD loads).
    pub(crate) payload: Vec<u8>,
    /// Optional PFOR-style sparse exception patch table (`None` for clean blocks).
    pub(crate) exceptions: Option<Box<RadixExceptions>>,
}
