//! Reusable self-contained micro-codecs shared by [`crate::page`].
//!
//! Each engine is independent of block framing and depends only on [`crate::util`],
//! [`crate::config`], and [`crate::errors`]:
//! - [`mini_block`]: 64-row `O(1)` RLE / bit-packed dictionary ID arrays.
//! - [`radix`]: 4-bit (`Nibble16`, `SkeletonNibble16`) and 6-bit (`Radix64`) portable-SIMD
//!   alphabets with optional PFOR sparse exception patching.
//! - [`row_lz`]: Strict-`O(1)`-random-access preset-dictionary row-local LZ4 micro-codec.
//! - [`symbol`]: Zero-escape `U8` / `U12` phrase dictionary engine ([`symbol::SymbolTable`]).

pub(crate) mod mini_block;
pub(crate) mod radix;
pub(crate) mod row_lz;
pub(crate) mod symbol;

/// Three-way first-token / first-byte verdict for O(1) compressed-domain equality, prefix, suffix,
/// and range filtering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Verdict {
    Reject = 0,
    Accept = 1,
    Undecided = 2,
}

/// Five-way first-token verdict for two-sided `BETWEEN` queries on `Direct + Symbol` pages so
/// boundary rows only compare against the bound(s) left undecided by token 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum BetweenVerdict {
    Reject = 0,
    Accept = 1,
    CheckLower = 2,
    CheckUpper = 3,
    CheckBoth = 4,
}
