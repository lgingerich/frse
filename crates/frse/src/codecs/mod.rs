//! Reusable self-contained micro-codecs shared by [`crate::block`].
//!
//! Each engine is independent of block framing and depends only on [`crate::util`],
//! [`crate::config`], and [`crate::errors`]:
//! - [`mini_block`]: 64-row `O(1)` RLE / bit-packed dictionary ID arrays.
//! - [`radix`]: 4-bit (`Nibble16`, `SkeletonNibble16`) and 6-bit (`Radix64`) portable-SIMD
//!   alphabets with optional PFOR sparse exception patching.
//! - [`symbol`]: Zero-escape `U8` / `U12` phrase dictionary engine ([`symbol::SymbolTable`]).

pub(crate) mod mini_block;
pub(crate) mod radix;
pub(crate) mod row_lz;
pub(crate) mod symbol;
