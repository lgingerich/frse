//! Safe SIMD tail-slop helpers for `Vec<u8>` decode buffers and tiny zero-copy wire inputs.
//!
//! Fixed-width 16..64-byte SIMD stores and loads need trailing headroom past the exact decoded or
//! packed length so hot loops stay branch-free without writing out of bounds. [`with_slop_vec`]
//! temporarily extends a caller's `Vec<u8>` by [`SIMD_SLOP`] bytes and restores its exact length
//! via a `Drop` guard; [`padded_tail_copy`] copies a short wire tail into a zeroed stack array so
//! tiny pages and final rows stay on SIMD paths instead of falling back to scalar loops.

use std::sync::OnceLock;

use fearless_simd::{Level, Simd, prelude::*, u8x16};

use crate::config::DECODE_BUFFER_PADDING;

/// Cached runtime SIMD [`Level`] (single atomic load after first init), avoiding repeated CPU
/// feature probes when leaf kernels dispatch per tile.
#[inline(always)]
pub(crate) fn simd_level() -> Level {
    static LEVEL: OnceLock<Level> = OnceLock::new();
    *LEVEL.get_or_init(Level::new)
}

/// Trailing SIMD tail-padding bytes temporarily appended to `Vec<u8>` decode buffers (`64 B`).
///
/// Checked in `config.rs` not to overflow `usize` when added to `u32::MAX`.
pub(crate) const SIMD_SLOP: usize = DECODE_BUFFER_PADDING as usize;

/// Maximum byte length for inline 32B/16B `u8x16` slice copies (`copy_simd_inline`) before
/// delegating to libc `memcpy`. Covers L1d-hot prefixes, `LongPrefix` entries (`<= 272 B`), and
/// medium `Delta16`/prefixed bodies without `memcpy` PLT/dispatch overhead.
pub(crate) const SIMD_INLINE_COPY_MAX: usize = 512;

/// Inline 32B/16B `u8x16` copy for non-overlapping `src` -> `dst` slices, avoiding libc `memcpy`
/// call/PLT overhead and integer GPR pressure on short and medium runs (`16..=SIMD_INLINE_COPY_MAX`).
#[inline(always)]
pub(crate) fn copy_simd_inline<S: Simd>(simd: S, src: &[u8], dst: &mut [u8]) {
    let len = src.len();
    // Debug-only on hot inline decode copy; callers guarantee `dst.len() >= src.len()`.
    debug_assert!(dst.len() >= len, "copy_simd_inline dst shorter than src");
    if len < 16 {
        dst[..len].copy_from_slice(src);
        return;
    }
    let mut off = 0usize;
    // Strict `<` leaves 1..=16 bytes for the final overlapping 16B tail store (even when `len` is
    // a multiple of 16).
    while off + 32 < len {
        let v0 = u8x16::from_slice(simd, &src[off..off + 16]);
        let v1 = u8x16::from_slice(simd, &src[off + 16..off + 32]);
        v0.store_slice(&mut dst[off..off + 16]);
        v1.store_slice(&mut dst[off + 16..off + 32]);
        off += 32;
    }
    if off + 16 < len {
        u8x16::from_slice(simd, &src[off..off + 16]).store_slice(&mut dst[off..off + 16]);
    }
    let tail = len - 16;
    u8x16::from_slice(simd, &src[tail..len]).store_slice(&mut dst[tail..len]);
}

/// Preloaded `u8x16` SIMD registers for inline `const_prefix` writes (`1..=16 B` or `17..=32 B`),
/// keeping prefix data in vector registers rather than integer GPRs.
#[derive(Clone, Copy)]
pub(crate) enum PreloadedPrefix<S: Simd> {
    /// Empty prefix (`0 B`) or long prefix (`> 32 B`, emitted via `copy_simd_inline` / `memcpy`).
    None,
    /// `1..=16 B` prefix zero-padded into one `u8x16` register.
    One(u8x16<S>),
    /// `17..=32 B` prefix split across two `u8x16` registers (`[0..16]` and zero-padded `[16..]`).
    Two(u8x16<S>, u8x16<S>),
}

impl<S: Simd> PreloadedPrefix<S> {
    #[inline(always)]
    pub(crate) fn new(simd: S, cp: &[u8]) -> Self {
        let len = cp.len();
        if (1..=16).contains(&len) {
            let mut pad = [0u8; 16];
            pad[..len].copy_from_slice(cp);
            Self::One(u8x16::from_slice(simd, &pad))
        } else if (17..=32).contains(&len) {
            let mut pad1 = [0u8; 16];
            pad1[..len - 16].copy_from_slice(&cp[16..]);
            Self::Two(
                u8x16::from_slice(simd, &cp[..16]),
                u8x16::from_slice(simd, &pad1),
            )
        } else {
            Self::None
        }
    }

    #[inline(always)]
    pub(crate) fn write(self, simd: S, cp: &[u8], dst: &mut [u8], pos: usize) {
        match self {
            Self::One(v0) => {
                if pos + 16 <= dst.len() {
                    v0.store_slice(&mut dst[pos..pos + 16]);
                } else {
                    dst[pos..pos + cp.len()].copy_from_slice(cp);
                }
            }
            Self::Two(v0, v1) => {
                if pos + 32 <= dst.len() {
                    v0.store_slice(&mut dst[pos..pos + 16]);
                    v1.store_slice(&mut dst[pos + 16..pos + 32]);
                } else {
                    copy_simd_inline(simd, cp, &mut dst[pos..pos + cp.len()]);
                }
            }
            Self::None => {
                if !cp.is_empty() {
                    if cp.len() <= SIMD_INLINE_COPY_MAX {
                        copy_simd_inline(simd, cp, &mut dst[pos..pos + cp.len()]);
                    } else {
                        dst[pos..pos + cp.len()].copy_from_slice(cp);
                    }
                }
            }
        }
    }
}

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
