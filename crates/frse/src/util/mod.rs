//! Shared leaf utilities with zero dependencies on codec engines or block framing.
//!
//! Submodules:
//! - [`bytes`]: Pure byte primitives (`lcp_len`, `coprime_stride`, FNV-1a, SipHash-2-4-128,
//!   substring search, ASCII case-insensitive helpers).
//! - [`bitmap`]: 64-bit output selection bitmap and Arrow-compatible validity bitmap helpers.
//! - [`crc32c`]: Pure safe-Rust slicing-by-8 CRC32C (Castagnoli) checksum.
//! - [`input`]: Zero-copy columnar row input sources (`SliceRows`, `FlatRows<O>`).
//! - [`wire`]: Checked `WireReader`, `WireSink`/`CountingSink`, and compact `u16`/`u32` array I/O.

pub(crate) mod bitmap;
pub(crate) mod bytes;
pub(crate) mod crc32c;
pub(crate) mod input;
pub(crate) mod wire;

use std::fmt::Debug;

use crate::config::VEC_SHRINK_SLACK_BYTES;

/// Widen a `u64` to `usize`.
///
/// Lossless: the crate requires a 64-bit `usize` (const assert in `config.rs`), so the check
/// compiles away.
#[inline(always)]
pub(crate) fn u64_to_usize(value: u64) -> usize {
    usize::try_from(value).expect("usize is at least 64 bits (config.rs const assert)")
}

/// Narrow an integer to `T`, panicking if it does not fit.
///
/// For values an internal invariant keeps in range: lengths and counts bounded by the block
/// limits checked at the encode and wire boundaries, masked bit fields, and fixed table sizes.
/// Caller or wire input that may not fit returns a typed error with `T::try_from(..)?` instead.
/// When the bound is visible to the optimizer (a mask, a `min`), the check compiles away.
#[inline(always)]
#[track_caller]
pub(crate) fn narrow<T: TryFrom<S>, S: Copy + Debug>(value: S) -> T {
    match T::try_from(value) {
        Ok(narrowed) => narrowed,
        Err(_) => narrow_failed(value),
    }
}

#[cold]
#[inline(never)]
#[track_caller]
fn narrow_failed<S: Debug>(value: S) -> ! {
    panic!("{value:?} does not fit the narrower integer type its invariant promises")
}

/// Reclaim excess heap capacity from a finished `Vec` when slack exceeds `max(len/8, 256B)`.
#[inline]
pub(crate) fn shrink_if_oversized<T>(vec: &mut Vec<T>) {
    const { assert!(size_of::<T>() > 0, "zero-sized vectors never allocate") };
    let elem_size = size_of::<T>();
    let slack = (vec.len() >> 3).max(VEC_SHRINK_SLACK_BYTES / elem_size);
    // Cannot overflow: a non-zero-sized `Vec` holds at most `isize::MAX` elements.
    if vec.capacity() > vec.len() + slack {
        vec.shrink_to_fit();
    }
}
