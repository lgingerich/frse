//! Reusable self-contained micro-codecs shared by [`crate::page`].
//!
//! Each engine is independent of block framing and depends only on [`crate::util`],
//! [`crate::config`], and [`crate::errors`]:
//! - [`mini_block`]: 64-row `O(1)` RLE / bit-packed dictionary ID arrays.
//! - [`radix`]: 4-bit (`Nibble16`, `SkeletonNibble16`) and 6-bit (`Radix64`) portable-SIMD
//!   alphabets with optional PFOR sparse exception patching.
//! - [`row_lz`]: Strict-`O(1)`-random-access preset-dictionary row-local LZ4 micro-codec.
//! - [`symbol`]: Zero-escape `U8` / `U12` phrase dictionary engine ([`symbol::SymbolTable`]).

use std::cmp::Ordering;
use std::ops::Bound;

use crate::util::bytes::slices_eq_case;

pub(crate) mod mini_block;
pub(crate) mod radix;
pub(crate) mod row_lz;
pub(crate) mod symbol;

/// Three-way first-token / first-byte verdict for O(1) compressed-domain equality, prefix, suffix,
/// and range filtering.
///
/// The discriminant bit layout (`Reject = 0`, `Accept = 1`, `Undecided = 2`) is relied upon by
/// [`Verdict::accept_undecided_bits`] for branchless bit-mask accumulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Verdict {
    Reject = 0,
    Accept = 1,
    Undecided = 2,
}

impl Verdict {
    /// Returns `(accept_bit, undecided_bit)` as `0`/`1` `u64` values without branches.
    #[inline(always)]
    pub(crate) const fn accept_undecided_bits(self) -> (u64, u64) {
        let code = self as u64;
        (code & 1, code >> 1)
    }
}

#[inline]
fn eval_prefix_bound(
    pref: &[u8],
    exact_len: bool,
    strictly_longer: bool,
    bound: Bound<&[u8]>,
    is_upper: bool,
) -> Verdict {
    let (target, incl) = match bound {
        Bound::Unbounded => return Verdict::Accept,
        Bound::Included(b) => (b, true),
        Bound::Excluded(b) => (b, false),
    };
    let (on_lt, on_gt) = if is_upper {
        (Verdict::Accept, Verdict::Reject)
    } else {
        (Verdict::Reject, Verdict::Accept)
    };
    let m = pref.len().min(target.len());
    match pref[..m].cmp(&target[..m]) {
        Ordering::Less => on_lt,
        Ordering::Greater => on_gt,
        Ordering::Equal => match pref.len().cmp(&target.len()) {
            Ordering::Greater => on_gt,
            Ordering::Less => {
                if exact_len {
                    on_lt
                } else {
                    Verdict::Undecided
                }
            }
            Ordering::Equal if exact_len => {
                if incl {
                    Verdict::Accept
                } else {
                    Verdict::Reject
                }
            }
            Ordering::Equal if strictly_longer || (is_upper != incl) => on_gt,
            Ordering::Equal => Verdict::Undecided,
        },
    }
}

/// Evaluate a row prefix `pref` against lexicographic `(lower, upper)` bounds.
#[inline]
#[must_use]
pub(crate) fn eval_prefix_between(
    pref: &[u8],
    exact_len: bool,
    strictly_longer: bool,
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
) -> Verdict {
    let lo_v = eval_prefix_bound(pref, exact_len, strictly_longer, lower, false);
    if lo_v == Verdict::Reject {
        return Verdict::Reject;
    }
    match (
        lo_v,
        eval_prefix_bound(pref, exact_len, strictly_longer, upper, true),
    ) {
        (_, Verdict::Reject) => Verdict::Reject,
        (Verdict::Accept, Verdict::Accept) => Verdict::Accept,
        _ => Verdict::Undecided,
    }
}

#[inline(always)]
fn eval_affix<const SUFFIX: bool, const IGNORE_ASCII_CASE: bool>(
    part: &[u8],
    is_full_row: bool,
    target: &[u8],
) -> Verdict {
    let m = part.len().min(target.len());
    let (lhs, rhs) = if SUFFIX {
        (&part[part.len() - m..], &target[target.len() - m..])
    } else {
        (&part[..m], &target[..m])
    };
    if !slices_eq_case::<IGNORE_ASCII_CASE>(lhs, rhs) {
        Verdict::Reject
    } else if part.len() >= target.len() {
        Verdict::Accept
    } else if is_full_row {
        Verdict::Reject
    } else {
        Verdict::Undecided
    }
}

/// Evaluate a row prefix `pref` against `starts_with(prefix)` (exact or ASCII-CI).
#[inline]
#[must_use]
pub(crate) fn eval_prefix_starts_with<const IGNORE_ASCII_CASE: bool>(
    pref: &[u8],
    exact_len: bool,
    prefix: &[u8],
) -> Verdict {
    eval_affix::<false, IGNORE_ASCII_CASE>(pref, exact_len, prefix)
}

/// Evaluate a row suffix `tail` against `ends_with(suffix)` (exact or ASCII-CI).
#[inline]
#[must_use]
pub(crate) fn eval_suffix_ends_with<const IGNORE_ASCII_CASE: bool>(
    tail: &[u8],
    is_full_row: bool,
    suffix: &[u8],
) -> Verdict {
    eval_affix::<true, IGNORE_ASCII_CASE>(tail, is_full_row, suffix)
}
