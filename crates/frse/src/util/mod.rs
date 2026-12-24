//! Shared leaf utilities with zero dependencies on codec engines or block framing.
//!
//! Submodules:
//! - [`bytes`]: Pure byte primitives (`lcp_len`, `coprime_stride`, FNV-1a, substring search,
//!   ASCII case-insensitive helpers).
//! - [`bitmap`]: 64-bit output selection bitmap and Arrow-compatible validity bitmap helpers.
//! - [`indexed_packed`]: Zero-copy directory-indexed 64-element FoR packed `u32` view and writer.
//! - [`input`]: Zero-copy columnar row input sources (`SliceRows`, `FlatRows<O>`, `ViewRows`).
//! - [`sample`]: Deterministic strided row sampling and byte-proportional long-row tiling.
//! - [`slop`]: Safe SIMD tail-slop `Vec<u8>` guard and zero-padded stack tail copy.
//! - [`wire`]: Checked `WireReader`, `WireSink`/`CountingSink`, and compact `u32` array I/O.

pub(crate) mod bitmap;
pub(crate) mod bytes;
pub(crate) mod indexed_packed;
pub(crate) mod input;
pub(crate) mod sample;
pub(crate) mod slop;
pub(crate) mod tok_index;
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

/// Precomputed reciprocal divider for exact `u32` unsigned division (`n / d`) using a single
/// 64×64→128 high-half multiply (`umulh` on AArch64 / `mul` on x86-64) with zero hardware `udiv`.
///
/// Derivation: for any `d in 2..=u32::MAX`, let `m = floor((2^64 - 1) / d) + 1 = ceil(2^64 / d)`.
/// Then `m * d = 2^64 + r` with `0 <= r < d <= 2^32 - 1`. For every `n in 0..=u32::MAX`,
/// `n * r <= (2^32 - 1)(2^32 - 2) = 2^64 - 3 * 2^32 + 2 < 2^64`, so
/// `floor(n * m / 2^64) = floor(n / d + n * r / (d * 2^64)) = floor(n / d)` holds identically.
/// For `d == 1`, `magic == 0` acts as a loop-invariant sentinel returning `n`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FastDivU32 {
    magic: u64,
}

impl FastDivU32 {
    #[inline]
    pub(crate) const fn new(divisor: u32) -> Self {
        assert!(divisor != 0, "FastDivU32 divisor must be non-zero");
        let magic = if divisor == 1 {
            0
        } else {
            (u64::MAX / (divisor as u64)) + 1
        };
        Self { magic }
    }

    #[inline(always)]
    pub(crate) fn div(self, n: u32) -> u32 {
        if self.magic == 0 {
            return n;
        }
        // `n <= 2^32 - 1` and `magic <= 2^63`, so `(n * magic) >> 64 < 2^31 <= u32::MAX`.
        let hi = (u128::from(n) * u128::from(self.magic)) >> 64;
        narrow::<u32, u128>(hi)
    }

    #[inline(always)]
    pub(crate) fn div_usize(self, n: usize) -> usize {
        self.div(narrow::<u32, usize>(n)) as usize
    }
}

/// First index in `lo..=hi` where `pred(mid)` becomes `false` (monotonic predicate on `lo..hi`).
#[inline(always)]
pub(crate) fn partition_point_usize(
    mut lo: usize,
    mut hi: usize,
    mut pred: impl FnMut(usize) -> bool,
) -> usize {
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        if pred(mid) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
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

#[cfg(test)]
mod tests {
    use super::FastDivU32;

    const EDGE_DIVISORS: &[u32] = &[
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        12,
        15,
        16,
        17,
        24,
        31,
        32,
        33,
        48,
        63,
        64,
        65,
        100,
        127,
        128,
        255,
        256,
        257,
        1000,
        4095,
        4096,
        65_535,
        65_536,
        65_537,
        1 << 20,
        (1 << 20) + 1,
        (1 << 31) - 1,
        1 << 31,
        (1 << 31) + 1,
        u32::MAX - 1,
        u32::MAX,
    ];

    const EDGE_NUMERATORS: &[u32] = &[
        0,
        1,
        2,
        3,
        7,
        15,
        16,
        31,
        32,
        63,
        64,
        255,
        256,
        65_535,
        65_536,
        (1 << 24) - 1,
        1 << 24,
        (1 << 31) - 2,
        (1 << 31) - 1,
        1 << 31,
        (1 << 31) + 1,
        u32::MAX - 2,
        u32::MAX - 1,
        u32::MAX,
    ];

    #[test]
    fn fast_div_u32_exact_boundaries_and_ranges() {
        for &d in EDGE_DIVISORS {
            let fd = FastDivU32::new(d);
            for &n in EDGE_NUMERATORS {
                assert_eq!(fd.div(n), n / d, "n={n}, d={d}");
            }
            let max_q = u32::MAX / d;
            for q in [0, 1, 2, max_q / 2, max_q.saturating_sub(1), max_q] {
                let base = q.saturating_mul(d);
                for delta in [0u32, 1, d.saturating_sub(1), d] {
                    if let Some(n) = base.checked_add(delta) {
                        assert_eq!(fd.div(n), n / d, "n={n}, d={d}");
                    }
                    let n = base.saturating_sub(delta);
                    assert_eq!(fd.div(n), n / d, "n={n}, d={d}");
                }
            }
        }
        for d in 1u32..=256 {
            let fd = FastDivU32::new(d);
            for n in 0u32..=4096 {
                assert_eq!(fd.div(n), n / d, "n={n}, d={d}");
            }
        }
    }
}
