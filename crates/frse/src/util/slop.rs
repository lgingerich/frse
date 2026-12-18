//! Safe SIMD tail-slop helpers for `Vec<u8>` decode buffers and tiny zero-copy wire inputs.
//!
//! Fixed-width 16..64-byte SIMD stores and loads need trailing headroom past the exact decoded or
//! packed length so hot loops stay branch-free without writing out of bounds. [`with_slop_vec`]
//! temporarily extends a caller's `Vec<u8>` by [`SIMD_SLOP`] bytes and restores its exact length
//! via a `Drop` guard; [`padded_tail_copy`] copies a short wire tail into a zeroed stack array so
//! tiny pages and final rows stay on SIMD paths instead of falling back to scalar loops.

/// Trailing SIMD tail-padding bytes temporarily appended to `Vec<u8>` decode buffers (`64 B`).
///
/// Checked in `config.rs` not to overflow `usize` when added to `u32::MAX`.
pub(crate) const SIMD_SLOP: usize = crate::config::DECODE_BUFFER_PADDING as usize;

struct TruncateGuard<'a> {
    vec: &'a mut Vec<u8>,
    len: u64,
}

impl Drop for TruncateGuard<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        self.vec.truncate(crate::util::u64_to_usize(self.len));
    }
}

/// Resize `vec` to `base + exact_len + SIMD_SLOP`, run `f(&mut vec[base..])`, and always truncate
/// `vec` back to `base + exact_len` before returning (including on early `Err` return or unwind).
///
/// # Panics
/// Panics if `base + exact_len + SIMD_SLOP` overflows `usize`. Callers with an unbounded `base`
/// should check overflow first and return a typed error.
#[inline(always)]
pub(crate) fn with_slop_vec<R>(
    vec: &mut Vec<u8>,
    base: usize,
    exact_len: usize,
    f: impl FnOnce(&mut [u8]) -> R,
) -> R {
    let target_len = base
        .checked_add(exact_len)
        .expect("with_slop_vec: base + exact_len overflows usize");
    let padded_len = target_len
        .checked_add(SIMD_SLOP)
        .expect("with_slop_vec: base + exact_len + SIMD_SLOP overflows usize");
    if base == 0 && vec.capacity() == 0 {
        // `Vec::new()` + `.resize(n, 0)` invokes `alloc` + explicit `memset(0)`, whereas
        // `vec![0u8; n]` uses `alloc_zeroed` (`calloc` / OS demand-zero pages on large buffers),
        // avoiding the full-buffer write pass on every fresh decode while keeping `resize` when
        // `base > 0 || vec.capacity() > 0` to preserve caller buffer reuse.
        *vec = vec![0u8; padded_len];
    } else {
        vec.resize(padded_len, 0);
    }
    let guard = TruncateGuard {
        vec,
        len: crate::util::narrow(target_len),
    };
    f(&mut guard.vec[base..])
}

/// Copy `src[..src.len().min(N)]` into a zero-initialized `[u8; N]` stack buffer.
///
/// Keeps tiny zero-copy wire inputs (`< 64 B`) and final page rows on fixed-width SIMD paths
/// instead of dropping to scalar fallback loops.
#[inline(always)]
pub(crate) fn padded_tail_copy<const N: usize>(src: &[u8]) -> [u8; N] {
    let mut buf = [0u8; N];
    let take = src.len().min(N);
    buf[..take].copy_from_slice(&src[..take]);
    buf
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use super::{SIMD_SLOP, padded_tail_copy, with_slop_vec};

    #[test]
    fn with_slop_vec_provides_slop_and_truncates_exact() {
        let mut buf = b"prefix:".to_vec();
        let base = buf.len();
        let out = with_slop_vec(&mut buf, base, 10, |dst| {
            assert_eq!(dst.len(), 10 + SIMD_SLOP);
            dst[..10].copy_from_slice(b"0123456789");
            // Writing into the trailing slop region is safe and discarded on return.
            dst[10..10 + SIMD_SLOP].fill(0xFE);
            42usize
        });
        assert_eq!(out, 42);
        assert_eq!(buf, b"prefix:0123456789");
    }

    #[test]
    fn with_slop_vec_fresh_and_reused_buffers() {
        let mut fresh = Vec::new();
        assert_eq!(fresh.capacity(), 0);
        with_slop_vec(&mut fresh, 0, 12, |dst| {
            assert_eq!(dst.len(), 12 + SIMD_SLOP);
            assert!(dst.iter().all(|&b| b == 0));
            dst[..12].copy_from_slice(b"hello world!");
            dst[12..12 + SIMD_SLOP].fill(0xAB);
        });
        assert_eq!(fresh, b"hello world!");
        let reused_ptr = fresh.as_ptr();
        let reused_cap = fresh.capacity();
        fresh.clear();
        with_slop_vec(&mut fresh, 0, 5, |dst| {
            assert_eq!(dst.len(), 5 + SIMD_SLOP);
            dst[..5].copy_from_slice(b"reuse");
        });
        assert_eq!(fresh, b"reuse");
        assert_eq!(fresh.as_ptr(), reused_ptr);
        assert_eq!(fresh.capacity(), reused_cap);
    }

    #[test]
    fn with_slop_vec_truncates_on_unwind() {
        let mut buf = b"keep".to_vec();
        let res = catch_unwind(AssertUnwindSafe(|| {
            with_slop_vec(&mut buf, 4, 8, |dst| {
                dst[..8].fill(b'x');
                panic!("boom");
            });
        }));
        assert!(res.is_err());
        assert_eq!(buf.len(), 12);
        assert_eq!(&buf[..4], b"keep");
    }

    #[test]
    fn padded_tail_copy_handles_all_lengths() {
        assert_eq!(padded_tail_copy::<8>(b""), [0u8; 8]);
        assert_eq!(padded_tail_copy::<8>(b"abc"), *b"abc\0\0\0\0\0");
        assert_eq!(padded_tail_copy::<8>(b"abcdefgh"), *b"abcdefgh");
        assert_eq!(padded_tail_copy::<8>(b"abcdefghijk"), *b"abcdefgh");
    }
}
