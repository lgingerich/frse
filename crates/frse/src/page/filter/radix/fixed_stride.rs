use crate::codecs::Verdict;
use crate::codecs::radix::RadixByteProbe;
use crate::page::filter::scan::FramedScan;
use crate::page::repr::{PageValidity, RadixGroupCtx};
use crate::util::bytes::fast_slice_eq;
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::wire::PACKED_GROUP_SIZE;

#[inline(always)]
fn scan_fixed_stride_groups_with_inner<const FIXED_STEP: usize>(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    step_arg: usize,
    out: &mut [u64],
    mut pred: impl FnMut(&[u8]) -> bool,
) {
    let step = if FIXED_STEP > 0 { FIXED_STEP } else { step_arg };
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
            if FIXED_STEP == 16 {
                for (chunk_idx, quad) in group_slice.as_chunks::<64>().0.iter().enumerate() {
                    let c0 = u64::from(pred(&quad[0..16]));
                    let c1 = u64::from(pred(&quad[16..32]));
                    let c2 = u64::from(pred(&quad[32..48]));
                    let c3 = u64::from(pred(&quad[48..64]));
                    bits |= (c0 | (c1 << 1) | (c2 << 2) | (c3 << 3)) << (chunk_idx * 4);
                }
            } else {
                for (lane, row) in group_slice.chunks_exact(step).enumerate() {
                    if pred(row) {
                        bits |= 1u64 << lane;
                    }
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
pub(super) fn scan_fixed_stride_groups_with<const FIXED_STEP: usize>(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    step: usize,
    out: &mut [u64],
    pred: impl FnMut(&[u8]) -> bool,
) {
    scan_fixed_stride_groups_with_inner::<FIXED_STEP>(scan, ctx, step, out, pred);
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
        || scan_fixed_stride_groups_with_inner::<0>(scan, ctx, step, out, pred),
    );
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
            scan_fixed_stride_groups_with::<16>(scan, ctx, 16, out, |s| {
                u128::from_ne_bytes(*s.first_chunk::<16>().expect("row len == 16")) == head
            });
        } else if step <= 32 {
            let tail_off = step - 16;
            let tail =
                u128::from_ne_bytes(*packed[tail_off..].first_chunk::<16>().expect("tail >= 16"));
            scan_fixed_stride_groups_with::<0>(scan, ctx, step, out, |s| {
                u128::from_ne_bytes(*s.first_chunk::<16>().expect("row len >= 17")) == head
                    && u128::from_ne_bytes(*s[tail_off..].first_chunk::<16>().expect("tail >= 16"))
                        == tail
            });
        } else {
            scan_fixed_stride_groups_with::<0>(scan, ctx, step, out, |s| {
                let (&c, r) = s.split_first_chunk::<16>().expect("row len > 32");
                u128::from_ne_bytes(c) == head && r == rest
            });
        }
    } else {
        scan_fixed_stride_groups_with::<0>(scan, ctx, step, out, |s| fast_slice_eq(s, packed));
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
            scan_fixed_stride_groups_with::<0>(scan, ctx, step, out, verify);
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

#[inline]
const fn split_half_u64_pair((mask, exp): (u128, u128)) -> Option<(bool, u64, u64)> {
    let (m_lo, m_hi) = (mask.to_le_bytes(), exp.to_le_bytes());
    let lo_m = u64::from_le_bytes([
        m_lo[0], m_lo[1], m_lo[2], m_lo[3], m_lo[4], m_lo[5], m_lo[6], m_lo[7],
    ]);
    let hi_m = u64::from_le_bytes([
        m_lo[8], m_lo[9], m_lo[10], m_lo[11], m_lo[12], m_lo[13], m_lo[14], m_lo[15],
    ]);
    let lo_e = u64::from_le_bytes([
        m_hi[0], m_hi[1], m_hi[2], m_hi[3], m_hi[4], m_hi[5], m_hi[6], m_hi[7],
    ]);
    let hi_e = u64::from_le_bytes([
        m_hi[8], m_hi[9], m_hi[10], m_hi[11], m_hi[12], m_hi[13], m_hi[14], m_hi[15],
    ]);
    if hi_m == 0 && hi_e == 0 {
        Some((false, lo_m, lo_e))
    } else if lo_m == 0 && lo_e == 0 {
        Some((true, hi_m, hi_e))
    } else {
        None
    }
}

pub(super) fn scan_fixed_stride_skeleton_u128(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    pairs: &[(u128, u128)],
    out: &mut [u64],
) {
    let load128 = |row: &[u8]| u128::from_le_bytes(*row.first_chunk::<16>().expect("step == 16"));
    let load64 =
        |row: &[u8], off: usize| u64::from_le_bytes(*row[off..].first_chunk::<8>().expect("len 8"));
    if let &[p0] = pairs {
        if let Some((use_hi, m0, e0)) = split_half_u64_pair(p0) {
            let off = usize::from(use_hi) * 8;
            scan_fixed_stride_groups_with::<16>(scan, ctx, 16, out, |r| {
                (load64(r, off) & m0) == e0
            });
        } else {
            scan_fixed_stride_groups_with::<16>(scan, ctx, 16, out, |r| {
                (load128(r) & p0.0) == p0.1
            });
        }
        return;
    }
    if pairs.len() <= 4 {
        let mut halves = [(false, 0u64, 0u64); 4];
        if pairs
            .iter()
            .zip(&mut halves)
            .all(|(&pair, slot)| match split_half_u64_pair(pair) {
                Some(h) => {
                    *slot = h;
                    true
                }
                None => false,
            })
        {
            let first = halves[0];
            halves[pairs.len()..].fill(first);
            let [h0, h1, h2, h3] = halves;
            let check = |lo: u64, hi: u64, (use_hi, m, e): (bool, u64, u64)| {
                ((if use_hi { hi } else { lo }) & m) == e
            };
            scan_fixed_stride_groups_with::<16>(scan, ctx, 16, out, |r| {
                let (lo, hi) = (load64(r, 0), load64(r, 8));
                check(lo, hi, h0) | check(lo, hi, h1) | check(lo, hi, h2) | check(lo, hi, h3)
            });
            return;
        }
        let mut p = [pairs[0]; 4];
        p[..pairs.len()].copy_from_slice(pairs);
        scan_fixed_stride_groups_with::<16>(scan, ctx, 16, out, |r| {
            let w = load128(r);
            ((w & p[0].0) == p[0].1)
                | ((w & p[1].0) == p[1].1)
                | ((w & p[2].0) == p[2].1)
                | ((w & p[3].0) == p[3].1)
        });
        return;
    }
    scan_fixed_stride_groups_with::<16>(scan, ctx, 16, out, |r| {
        let w = load128(r);
        pairs.iter().any(|&(m, e)| (w & m) == e)
    });
}
