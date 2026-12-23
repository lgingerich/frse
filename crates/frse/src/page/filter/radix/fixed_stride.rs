use super::fold_alphabet_needle;
use crate::codecs::Verdict;
use crate::codecs::radix::{Alphabet64, NO_DIGIT, RadixByteProbe};
use crate::page::filter::scan::FramedScan;
use crate::page::repr::{PageValidity, ParsedRadixMeta, RadixGroupCtx};
use crate::util::bytes::fast_slice_eq;
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::wire::PACKED_GROUP_SIZE;

#[inline(always)]
fn scan_fixed_stride_groups_with_inner(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    step: usize,
    out: &mut [u64],
    mut pred: impl FnMut(&[u8]) -> bool,
) {
    let payload = ctx.radix_view.payload;
    for (g, out_word) in scan.groups(out) {
        let mut active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let base = ctx.radix_view.group_packed_offset(g);
        let mut bits = 0u64;
        if active == u64::MAX {
            let group_slice = &payload[base..base + PACKED_GROUP_SIZE * step];
            for (lane, row) in group_slice.chunks_exact(step).enumerate() {
                if pred(row) {
                    bits |= 1u64 << lane;
                }
            }
        } else {
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                let s = base + lane * step;
                if pred(&payload[s..s + step]) {
                    bits |= 1u64 << lane;
                }
            }
        }
        *out_word = bits;
    }
}

#[inline(never)]
pub(super) fn scan_fixed_stride_groups_with(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    step: usize,
    out: &mut [u64],
    pred: impl FnMut(&[u8]) -> bool,
) {
    scan_fixed_stride_groups_with_inner(scan, ctx, step, out, pred);
}

#[inline(never)]
pub(super) fn scan_fixed_stride_groups_with_simd<S: fearless_simd::Simd>(
    simd: S,
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    step: usize,
    out: &mut [u64],
    pred: impl FnMut(&[u8]) -> bool,
) {
    simd.vectorize(
        #[inline(always)]
        || scan_fixed_stride_groups_with_inner(scan, ctx, step, out, pred),
    );
}

#[inline(always)]
pub(super) fn scan_fixed_stride_group_eq(
    payload: &[u8],
    base: usize,
    mut active: u64,
    packed: &[u8],
) -> u64 {
    let step = packed.len();
    let mut bits = 0u64;
    while active != 0 {
        let lane = active.trailing_zeros() as usize;
        active &= active - 1;
        let off = base + lane * step;
        if fast_slice_eq(&payload[off..off + step], packed) {
            bits |= 1u64 << lane;
        }
    }
    bits
}

pub(super) fn scan_fixed_stride_eq_groups(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    packed: &[u8],
    out: &mut [u64],
) {
    let step = packed.len();
    if let Some((&head_bytes, rest)) = packed.split_first_chunk::<16>() {
        let head = u128::from_ne_bytes(head_bytes);
        if rest.is_empty() {
            scan_fixed_stride_groups_with(scan, ctx, 16, out, |s| {
                u128::from_ne_bytes(*s.first_chunk::<16>().expect("row len == 16")) == head
            });
        } else if step <= 32 {
            let tail_off = step - 16;
            let tail =
                u128::from_ne_bytes(*packed[tail_off..].first_chunk::<16>().expect("tail >= 16"));
            scan_fixed_stride_groups_with(scan, ctx, step, out, |s| {
                u128::from_ne_bytes(*s.first_chunk::<16>().expect("row len >= 17")) == head
                    && u128::from_ne_bytes(*s[tail_off..].first_chunk::<16>().expect("tail >= 16"))
                        == tail
            });
        } else {
            scan_fixed_stride_groups_with(scan, ctx, step, out, |s| {
                let (&c, r) = s.split_first_chunk::<16>().expect("row len > 32");
                u128::from_ne_bytes(c) == head && r == rest
            });
        }
    } else {
        scan_fixed_stride_groups_with(scan, ctx, step, out, |s| fast_slice_eq(s, packed));
    }
}

#[inline(never)]
fn scan_fixed_stride_lut_groups(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    step: usize,
    out: &mut [u64],
    mut lookup: impl FnMut(&[u8]) -> Verdict,
    mut verify_undecided: impl FnMut(&[u8]) -> bool,
) {
    let payload = ctx.radix_view.payload;
    for (g, out_word) in scan.groups(out) {
        let mut active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let base = ctx.radix_view.group_packed_offset(g);
        let (mut bits, mut undecided) = (0u64, 0u64);
        if active == u64::MAX {
            let group_slice = &payload[base..base + PACKED_GROUP_SIZE * step];
            let (step2, step3) = (step * 2, step * 3);
            for (chunk_idx, quad) in group_slice.chunks_exact(step * 4).enumerate() {
                let (a0, u0) = lookup(&quad[..step]).accept_undecided_bits();
                let (a1, u1) = lookup(&quad[step..step2]).accept_undecided_bits();
                let (a2, u2) = lookup(&quad[step2..step3]).accept_undecided_bits();
                let (a3, u3) = lookup(&quad[step3..]).accept_undecided_bits();
                let shift = chunk_idx * 4;
                bits |= (a0 | (a1 << 1) | (a2 << 2) | (a3 << 3)) << shift;
                undecided |= (u0 | (u1 << 1) | (u2 << 2) | (u3 << 3)) << shift;
            }
        } else {
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                let s = base + lane * step;
                let (acc, und) = lookup(&payload[s..s + step]).accept_undecided_bits();
                bits |= acc << lane;
                undecided |= und << lane;
            }
        }
        while undecided != 0 {
            let lane = undecided.trailing_zeros() as usize;
            undecided &= undecided - 1;
            let s = base + lane * step;
            if verify_undecided(&payload[s..s + step]) {
                bits |= 1u64 << lane;
            }
        }
        *out_word = bits;
    }
}

#[inline(always)]
fn scan_fixed_stride_cand_groups(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    step: usize,
    out: &mut [u64],
    mut quick_pass: impl FnMut(&[u8]) -> bool,
    verify: impl FnMut(&[u8]) -> bool,
) {
    scan_fixed_stride_lut_groups(
        scan,
        ctx,
        step,
        out,
        move |row| {
            if quick_pass(row) {
                Verdict::Undecided
            } else {
                Verdict::Reject
            }
        },
        verify,
    );
}

pub(super) fn scan_fixed_stride_probe_groups<const IS_LAST: bool>(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    probe: &RadixByteProbe,
    (step, res_len): (usize, usize),
    out: &mut [u64],
    verify: impl FnMut(&[u8]) -> bool,
) {
    let idx = if IS_LAST { step - 1 } else { 0 };
    match probe {
        RadixByteProbe::All(Verdict::Reject) => {}
        RadixByteProbe::All(Verdict::Accept) => scan.fill_all_active(out),
        RadixByteProbe::All(Verdict::Undecided) => {
            scan_fixed_stride_groups_with(scan, ctx, step, out, verify);
        }
        RadixByteProbe::Nibble16 { single, .. }
            if (!IS_LAST && res_len == 1) || (IS_LAST && (res_len & 1) == 1) =>
        {
            scan_fixed_stride_lut_groups(
                scan,
                ctx,
                step,
                out,
                |r| single[usize::from(r[idx] & 0x0F)],
                verify,
            );
        }
        RadixByteProbe::Nibble16 { pair: lut, .. } | RadixByteProbe::Skeleton { lut } => {
            scan_fixed_stride_lut_groups(
                scan,
                ctx,
                step,
                out,
                |r| lut[usize::from(r[idx])],
                verify,
            );
        }
        RadixByteProbe::Radix64 { lut } if !IS_LAST => {
            scan_fixed_stride_lut_groups(
                scan,
                ctx,
                step,
                out,
                |r| lut[usize::from(r[0] & 0x3F)],
                verify,
            );
        }
        RadixByteProbe::Radix64 { lut } => {
            assert!(step >= 1, "Radix64 last probe requires non-empty stride");
            let (prev, shr, pmask, mask, shl) = match res_len & 3 {
                0 => (idx, 2, 0x3F, 0, 0),
                1 => (idx, 0, 0x3F, 0, 0),
                2 => {
                    assert!(step >= 2, "Radix64 res_len % 4 == 2 requires stride >= 2");
                    (step - 2, 6, 0x03, 0x0F, 2)
                }
                _ => {
                    assert!(step >= 2, "Radix64 res_len % 4 == 3 requires stride >= 2");
                    (step - 2, 4, 0x0F, 0x03, 4)
                }
            };
            scan_fixed_stride_lut_groups(
                scan,
                ctx,
                step,
                out,
                |r| lut[usize::from(((r[prev] >> shr) & pmask) | ((r[idx] & mask) << shl))],
                verify,
            );
        }
    }
}

/// Returns `(d_lo, d_hi)` of the 1 or 2 `Alphabet64` digits matching `byte` under ASCII CI,
/// or `None` if no digit matches.
#[inline]
fn radix64_ci_digit_pair(alphabet: &Alphabet64, byte: u8) -> Option<(u8, u8)> {
    let inv = alphabet.inverse();
    let d0 = inv[usize::from(byte)];
    let d1 = if byte.is_ascii_alphabetic() {
        inv[usize::from(byte ^ 0x20)]
    } else {
        NO_DIGIT
    };
    match (d0 != NO_DIGIT, d1 != NO_DIGIT) {
        (true, true) => Some((d0, d1)),
        (true, false) => Some((d0, d0)),
        (false, true) => Some((d1, d1)),
        (false, false) => None,
    }
}

pub(super) fn scan_fixed_stride_ambiguous_ci_groups(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    (probe, step, res_len, needle): (&RadixByteProbe, usize, usize, &[u8]),
    out: &mut [u64],
) {
    if let ParsedRadixMeta::Radix64 { alphabet } = ctx.meta
        && needle.len() >= 2
        && step >= 2
    {
        let (Some((d0a, d0b)), Some((d1a, d1b))) = (
            radix64_ci_digit_pair(alphabet, needle[0]),
            radix64_ci_digit_pair(alphabet, needle[1]),
        ) else {
            return;
        };
        // LSB-first 6-bit Radix64 packing: byte0 = d0 | (d1[1:0] << 6), byte1[3:0] = d1[5:2].
        let (v0, v1, v2, v3) = (
            d0a | ((d1a & 0x03) << 6),
            d0b | ((d1a & 0x03) << 6),
            d0a | ((d1b & 0x03) << 6),
            d0b | ((d1b & 0x03) << 6),
        );
        let (h0, h1) = (d1a >> 2, d1b >> 2);
        scan_fixed_stride_cand_groups(
            scan,
            ctx,
            step,
            out,
            |row| {
                let b = row[0];
                (b == v0) | (b == v1) | (b == v2) | (b == v3)
            },
            |row| {
                let h = row[1] & 0x0F;
                (h == h0 || h == h1) && ctx.meta.clean_row_starts_with_case::<true>(row, needle)
            },
        );
        return;
    }
    scan_fixed_stride_probe_groups::<false>(scan, ctx, probe, (step, res_len), out, |row| {
        ctx.meta.clean_row_starts_with_case::<true>(row, needle)
    });
}

/// Fast 2-byte (`u16`) fixed-stride prefilter for `starts_with` (`IS_SUFFIX = false`) or
/// `ends_with` (`IS_SUFFIX = true`) on clean constant-length `Radix64` (`>= 3` B) or `Nibble16`
/// (`>= 4` B) when the affix folds uniquely into the alphabet.
pub(super) fn try_scan_fixed_stride_affix_u16<
    const IS_SUFFIX: bool,
    const IGNORE_ASCII_CASE: bool,
>(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    (step, res_len, affix): (usize, usize, &[u8]),
    out: &mut [u64],
) -> bool {
    if step < 2 {
        return false;
    }
    let mut folded = Vec::new();
    let (exp, exact_only) = match ctx.meta {
        ParsedRadixMeta::Radix64 { alphabet }
            if affix.len() >= 3 && (!IS_SUFFIX || res_len.is_multiple_of(4)) =>
        {
            let Some(t) =
                fold_alphabet_needle::<64, IGNORE_ASCII_CASE>(alphabet, affix, &mut folded)
            else {
                return false;
            };
            let inv = alphabet.inverse();
            let base = if IS_SUFFIX { t.len() - 3 } else { 0 };
            let (d0, d1, d2) = (
                inv[usize::from(t[base])],
                inv[usize::from(t[base + 1])],
                inv[usize::from(t[base + 2])],
            );
            // LSB-first 6-bit packing: head 2 bytes pack d0 | d1[1:0]<<6, d1[5:2] | d2[3:0]<<4;
            // 4-aligned tail 2 bytes pack d0[5:2] | d1[3:0]<<4, d1[5:4] | d2<<2.
            let bytes = if IS_SUFFIX {
                [(d0 >> 2) | ((d1 & 0x0F) << 4), (d1 >> 4) | (d2 << 2)]
            } else {
                [d0 | ((d1 & 0x03) << 6), (d1 >> 2) | ((d2 & 0x0F) << 4)]
            };
            (u16::from_ne_bytes(bytes), false)
        }
        ParsedRadixMeta::Nibble16 { alphabet }
            if affix.len() >= 4 && (!IS_SUFFIX || res_len.is_multiple_of(2)) =>
        {
            let Some(t) =
                fold_alphabet_needle::<16, IGNORE_ASCII_CASE>(alphabet, affix, &mut folded)
            else {
                return false;
            };
            let inv = alphabet.inverse();
            let base = if IS_SUFFIX { t.len() - 4 } else { 0 };
            let bytes = [
                inv[usize::from(t[base])] | (inv[usize::from(t[base + 1])] << 4),
                inv[usize::from(t[base + 2])] | (inv[usize::from(t[base + 3])] << 4),
            ];
            (u16::from_ne_bytes(bytes), affix.len() == 4)
        }
        _ => return false,
    };
    let off = if IS_SUFFIX { step - 2 } else { 0 };
    let quick =
        |row: &[u8]| u16::from_ne_bytes(*row[off..].first_chunk::<2>().expect("step >= 2")) == exp;
    if exact_only {
        scan_fixed_stride_groups_with(scan, ctx, step, out, quick);
    } else {
        scan_fixed_stride_cand_groups(scan, ctx, step, out, quick, |row| {
            if IS_SUFFIX {
                ctx.meta
                    .clean_row_ends_with_case::<IGNORE_ASCII_CASE>(row, res_len, affix)
            } else {
                ctx.meta
                    .clean_row_starts_with_case::<IGNORE_ASCII_CASE>(row, affix)
            }
        });
    }
    true
}

#[inline]
pub(super) fn clean_radix_const_res_len(
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
) -> Option<(usize, usize)> {
    if ctx.exceptions.is_some() || !matches!(ctx.validity, PageValidity::AllValid) {
        return None;
    }
    let const_len = lens.constant_value()? as usize;
    let res_len = const_len.checked_sub(ctx.cp_len() as usize)?;
    if res_len == 0 {
        return None;
    }
    Some((res_len, ctx.meta.packed_len_for_clean_row(res_len)))
}

/// Decompose a `(mask, expected)` `u128` pair into `(use_hi, mask64, exp64)` when it lies wholly
/// inside either the low or high 64-bit half of the 16-byte packed skeleton row.
#[inline]
const fn split_half_u64_pair((mask, exp): (u128, u128)) -> Option<(bool, u64, u64)> {
    let mb = mask.to_le_bytes();
    let eb = exp.to_le_bytes();
    let m_lo = u64::from_le_bytes([mb[0], mb[1], mb[2], mb[3], mb[4], mb[5], mb[6], mb[7]]);
    let m_hi = u64::from_le_bytes([mb[8], mb[9], mb[10], mb[11], mb[12], mb[13], mb[14], mb[15]]);
    let e_lo = u64::from_le_bytes([eb[0], eb[1], eb[2], eb[3], eb[4], eb[5], eb[6], eb[7]]);
    let e_hi = u64::from_le_bytes([eb[8], eb[9], eb[10], eb[11], eb[12], eb[13], eb[14], eb[15]]);
    if m_hi == 0 && e_hi == 0 {
        Some((false, m_lo, e_lo))
    } else if m_lo == 0 && e_lo == 0 {
        Some((true, m_hi, e_hi))
    } else {
        None
    }
}

#[inline(never)]
fn scan_fixed_stride_16(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    out: &mut [u64],
    mut pred: impl FnMut(&[u8; 16]) -> bool,
) {
    let payload = ctx.radix_view.payload;
    for (g, out_word) in scan.groups(out) {
        let mut active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let base = ctx.radix_view.group_packed_offset(g);
        let mut bits = 0u64;
        if active == u64::MAX {
            let group_slice = &payload[base..base + PACKED_GROUP_SIZE * 16];
            for (chunk_idx, quad) in group_slice.as_chunks::<64>().0.iter().enumerate() {
                let c0 = u64::from(pred(quad[0..16].first_chunk::<16>().expect("len 16")));
                let c1 = u64::from(pred(quad[16..32].first_chunk::<16>().expect("len 16")));
                let c2 = u64::from(pred(quad[32..48].first_chunk::<16>().expect("len 16")));
                let c3 = u64::from(pred(quad[48..64].first_chunk::<16>().expect("len 16")));
                bits |= (c0 | (c1 << 1) | (c2 << 2) | (c3 << 3)) << (chunk_idx * 4);
            }
        } else {
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                let s = base + lane * 16;
                if pred(payload[s..s + 16].first_chunk::<16>().expect("len 16")) {
                    bits |= 1u64 << lane;
                }
            }
        }
        *out_word = bits;
    }
}

pub(super) fn scan_fixed_stride_skeleton_u128(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    pairs: &[(u128, u128)],
    out: &mut [u64],
) {
    #[inline(always)]
    fn load_halves(row: &[u8; 16]) -> (u64, u64) {
        (
            u64::from_le_bytes(*row[0..8].first_chunk::<8>().expect("len 8")),
            u64::from_le_bytes(*row[8..16].first_chunk::<8>().expect("len 8")),
        )
    }
    #[inline(always)]
    fn check_half((lo, hi): (u64, u64), (use_hi, m, e): (bool, u64, u64)) -> bool {
        (if use_hi { hi } else { lo } & m) == e
    }
    macro_rules! scan_skeleton_arms {
        ($($p:ident),+) => {{
            if let ($(Some($p)),+) = ($(split_half_u64_pair(*$p)),+) {
                scan_fixed_stride_16(scan, ctx, out, |row| {
                    let h = load_halves(row);
                    false $(| check_half(h, $p))+
                });
            } else {
                let ($($p),+) = ($(*$p),+);
                scan_fixed_stride_16(scan, ctx, out, |row| {
                    let w = u128::from_le_bytes(*row);
                    false $(| ((w & $p.0) == $p.1))+
                });
            }
        }};
    }
    match pairs {
        [p0] => {
            if let Some((use_hi, m0, e0)) = split_half_u64_pair(*p0) {
                let off = if use_hi { 8 } else { 0 };
                scan_fixed_stride_16(scan, ctx, out, |row| {
                    (u64::from_le_bytes(*row[off..off + 8].first_chunk::<8>().expect("len 8")) & m0)
                        == e0
                });
            } else {
                let (m0, e0) = *p0;
                scan_fixed_stride_16(scan, ctx, out, |row| (u128::from_le_bytes(*row) & m0) == e0);
            }
        }
        [p0, p1] => scan_skeleton_arms!(p0, p1),
        [p0, p1, p2] => scan_skeleton_arms!(p0, p1, p2),
        [p0, p1, p2, p3] => scan_skeleton_arms!(p0, p1, p2, p3),
        _ => {
            scan_fixed_stride_16(scan, ctx, out, |row| {
                let w = u128::from_le_bytes(*row);
                pairs.iter().any(|&(m, e)| (w & m) == e)
            });
        }
    }
}
