//! Shared leaf utilities with zero dependencies on codec engines or block framing.
//!
//! Submodules:
//! - [`bytes`]: Pure byte primitives (`lcp_len`, `coprime_stride`, FNV-1a, substring search,
//!   ASCII case-insensitive helpers).
//! - [`bitmap`]: 64-bit output selection bitmap and Arrow-compatible validity bitmap helpers.
//! - [`indexed_packed`]: Zero-copy directory-indexed 64-element FoR packed `u32` view and writer.
//! - [`input`]: Zero-copy columnar row input sources (`SliceRows`, `FlatRows<O>`, `ViewRows`).
//! - [`like`]: SQL `LIKE` / `ILIKE` pattern parser, pre-filter planner, and linear-time matcher.
//! - [`sample`]: Deterministic strided row sampling and byte-proportional long-row tiling.
//! - [`wire`]: Checked `WireReader`, `WireSink`/`CountingSink`, and compact `u32` array I/O.

pub(crate) mod bitmap;
pub(crate) mod bytes;
pub(crate) mod indexed_packed;
pub(crate) mod input;
pub(crate) mod like;
pub(crate) mod sample;
pub(crate) mod wire;

use std::fmt::Debug;

use crate::config::VEC_SHRINK_SLACK_BYTES;

/// Keep the low 32 bits of `value`.
///
/// The one deliberate `u64 -> u32` truncation, for bit-unpacking loops where a field mask
/// applied afterwards bounds the result; it compiles to a plain register move.
#[inline(always)]
pub(crate) const fn low_u32(value: u64) -> u32 {
    (value & 0xFFFF_FFFF) as u32
}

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

/// Convert a size estimate to `usize`, truncating toward zero like `as`.
///
/// Estimates are products of counts and positive scale factors, so a negative, NaN, or
/// out-of-range value is a programmer error and panics instead of saturating. This is the one
/// float-to-integer conversion in the crate (`std` has no checked one), hence the `allow`.
#[inline]
#[track_caller]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the asserts above the cast check sign and range"
)]
pub(crate) fn f64_to_usize(estimate: f64) -> usize {
    assert!(
        estimate >= 0.0,
        "size estimates are non-negative (and not NaN)"
    );
    // `u64::MAX as f64` rounds up to 2^64, the first value that no longer fits.
    assert!(estimate < u64::MAX as f64, "size estimates fit in 64 bits");
    estimate as usize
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
    let element_size = size_of::<T>();
    // Allow 1/8 slack (floor), but never less than `VEC_SHRINK_SLACK_BYTES`.
    let slack = (vec.len() / 8).max(VEC_SHRINK_SLACK_BYTES / element_size);
    // Cannot overflow: a non-zero-sized `Vec` holds at most `isize::MAX` elements.
    if vec.capacity() > vec.len() + slack {
        vec.shrink_to_fit();
    }
}
