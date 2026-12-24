use crate::codecs::Verdict;
use crate::codecs::radix::RadixByteProbe;
use crate::page::filter::scan::{FramedScan, eval_lanes};
use crate::page::repr::{PageValidity, ParsedRadixMeta, RadixGroupCtx};
use crate::util::bytes::fast_slice_eq;
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::wire::PACKED_GROUP_SIZE;

/// Non-empty clean fixed-stride radix row geometry (`res_len >= 1`, `step >= 1`).
#[derive(Clone, Copy)]
pub(in crate::page::filter) struct FixedStride {
    res_len: u32,
    step: u32,
}

impl FixedStride {
    #[inline(always)]
    pub(in crate::page::filter) const fn res_len_u32(self) -> u32 {
        self.res_len
    }

    #[inline(always)]
    pub(in crate::page::filter) const fn res_len(self) -> usize {
        self.res_len as usize
    }

    #[inline(always)]
    pub(in crate::page::filter) const fn step(self) -> usize {
        self.step as usize
    }
}

#[inline(always)]
pub(in crate::page::filter) fn scan_fixed_stride_groups_with<const FIXED_STEP: usize>(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    step_arg: usize,
    out: &mut [u64],
    pred: impl FnMut(&[u8]) -> bool,
) {
    scan_fixed_stride_groups_core::<FIXED_STEP, false>(scan, ctx, step_arg, out, pred);
}

#[inline(never)]
fn scan_fixed_stride_groups_core<const FIXED_STEP: usize, const BRANCHLESS_16: bool>(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    step_arg: usize,
    out: &mut [u64],
    mut pred: impl FnMut(&[u8]) -> bool,
) {
    let step = if FIXED_STEP > 0 { FIXED_STEP } else { step_arg };
    assert!(step >= 1, "fixed-stride scan requires step >= 1");
    let payload = ctx.radix_view.payload;
    for (g, out_word) in scan.groups(out) {
        let active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let base = ctx.radix_view.group_packed_offset(g);
        *out_word = if active == u64::MAX {
            let mut bits = 0u64;
            let group_slice = &payload[base..base + PACKED_GROUP_SIZE * step];
            if BRANCHLESS_16 && FIXED_STEP == 16 {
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
            bits
        } else {
            eval_lanes(active, |lane| {
                let s = base + lane * step;
                pred(&payload[s..s + step])
            })
        };
    }
}

#[inline(never)]
fn scan_fixed_stride_cand_groups(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    step: usize,
    out: &mut [u64],
    mut quick_pass: impl FnMut(&[u8]) -> bool,
    mut verify: impl FnMut(&[u8]) -> bool,
) {
    let payload = ctx.radix_view.payload;
    let (step2, step3) = (step * 2, step * 3);
    for (g, out_word) in scan.groups(out) {
        let active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let base = ctx.radix_view.group_packed_offset(g);
        let cand = if active == u64::MAX {
            let mut c = 0u64;
            let group_slice = &payload[base..base + PACKED_GROUP_SIZE * step];
            for (chunk_idx, quad) in group_slice.chunks_exact(step * 4).enumerate() {
                let c0 = u64::from(quick_pass(&quad[..step]));
                let c1 = u64::from(quick_pass(&quad[step..step2]));
                let c2 = u64::from(quick_pass(&quad[step2..step3]));
                let c3 = u64::from(quick_pass(&quad[step3..]));
                c |= (c0 | (c1 << 1) | (c2 << 2) | (c3 << 3)) << (chunk_idx * 4);
            }
            c
        } else {
            eval_lanes(active, |lane| {
                let s = base + lane * step;
                quick_pass(&payload[s..s + step])
            })
        };
        *out_word = eval_lanes(cand, |lane| {
            let s = base + lane * step;
            verify(&payload[s..s + step])
        });
    }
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
        } else if step == 32 {
            let tail = u128::from_ne_bytes(*packed[16..].first_chunk::<16>().expect("len == 32"));
            scan_fixed_stride_groups_with::<32>(scan, ctx, 32, out, |s| {
                u128::from_ne_bytes(*s.first_chunk::<16>().expect("row len == 32")) == head
                    && u128::from_ne_bytes(*s[16..].first_chunk::<16>().expect("row len == 32"))
                        == tail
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
        *out_word = bits
            | eval_lanes(undecided, |lane| {
                let s = base + lane * step;
                verify_undecided(&payload[s..s + step])
            });
    }
}

pub(super) fn scan_fixed_stride_probe_groups<const IS_LAST: bool>(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    probe: &RadixByteProbe,
    stride: FixedStride,
    out: &mut [u64],
    verify: impl FnMut(&[u8]) -> bool,
) {
    let (step, res_len) = (stride.step(), stride.res_len());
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
            scan_fixed_stride_radix64_last_probe(scan, ctx, lut, stride, out, verify);
        }
    }
}

fn scan_fixed_stride_radix64_last_probe(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    lut: &[Verdict; 64],
    stride: FixedStride,
    out: &mut [u64],
    verify: impl FnMut(&[u8]) -> bool,
) {
    let (step, res_len) = (stride.step(), stride.res_len());
    assert!(step >= 1, "Radix64 last probe requires non-empty stride");
    let idx = step - 1;
    match res_len & 3 {
        0 => scan_fixed_stride_lut_groups(
            scan,
            ctx,
            step,
            out,
            |r| lut[usize::from(r[idx] >> 2)],
            verify,
        ),
        1 => scan_fixed_stride_lut_groups(
            scan,
            ctx,
            step,
            out,
            |r| lut[usize::from(r[idx] & 0x3F)],
            verify,
        ),
        2 => {
            assert!(step >= 2, "Radix64 res_len % 4 == 2 requires stride >= 2");
            let prev = step - 2;
            scan_fixed_stride_lut_groups(
                scan,
                ctx,
                step,
                out,
                |r| lut[usize::from((r[prev] >> 6) | ((r[idx] & 0x0F) << 2))],
                verify,
            );
        }
        _ => {
            assert!(step >= 2, "Radix64 res_len % 4 == 3 requires stride >= 2");
            let prev = step - 2;
            scan_fixed_stride_lut_groups(
                scan,
                ctx,
                step,
                out,
                |r| lut[usize::from((r[prev] >> 4) | ((r[idx] & 0x03) << 4))],
                verify,
            );
        }
    }
}

/// Fast 10–16 bit masked `u16` prefix/suffix scan for clean fixed-stride `Radix64` pages
/// (`affix.len() >= 2`, `step >= 2`, case-sensitive). Cuts false-positive verification ~1000x
/// compared to a single 6-bit digit LUT probe.
pub(super) fn try_scan_fixed_stride_radix64_affix_u16<const IS_LAST: bool>(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    stride: FixedStride,
    affix: &[u8],
    out: &mut [u64],
    mut verify: impl FnMut(&[u8]) -> bool,
) -> bool {
    let (res_len, step) = (stride.res_len(), stride.step());
    let ParsedRadixMeta::Radix64 { alphabet } = ctx.meta else {
        return false;
    };
    if step < 2 || affix.len() < 2 || affix.len() > res_len {
        return false;
    }
    let inv = alphabet.inverse();
    if affix.iter().any(|&b| inv[usize::from(b)] == 0xFF) {
        return true;
    }
    let (off, mask, want, exact) = if !IS_LAST {
        let d0 = u16::from(inv[usize::from(affix[0])]);
        let d1 = u16::from(inv[usize::from(affix[1])]);
        if affix.len() == 2 {
            (0usize, 0x0FFFu16, d0 | (d1 << 6), true)
        } else {
            let d2 = u16::from(inv[usize::from(affix[2])]);
            (
                0usize,
                0xFFFFu16,
                d0 | (d1 << 6) | ((d2 & 0x0F) << 12),
                false,
            )
        }
    } else {
        let k = affix.len().min(3);
        let mut packed_tail = 0u32;
        for (i, &b) in affix[affix.len() - k..].iter().enumerate() {
            packed_tail |= u32::from(inv[usize::from(b)]) << (i * 6);
        }
        let end_bit = res_len * 6;
        let start_bit = end_bit - k * 6;
        let base_bit = (step - 2) * 8;
        let overlap_lo = start_bit.max(base_bit);
        let check_bits = end_bit - overlap_lo;
        let shift_in_tail = overlap_lo - start_bit;
        let shift_in_u16 = overlap_lo - base_bit;
        let mask = crate::util::narrow::<u16, _>(((1u32 << check_bits) - 1) << shift_in_u16);
        let want = crate::util::narrow::<u16, _>(
            ((packed_tail >> shift_in_tail) << shift_in_u16) & u32::from(mask),
        );
        (step - 2, mask, want, affix.len() == 2 && check_bits == 12)
    };
    let read_u16 = |r: &[u8]| u16::from_le_bytes(*r[off..].first_chunk::<2>().expect("step >= 2"));
    if mask == u16::MAX {
        scan_fixed_stride_cand_groups(
            scan,
            ctx,
            step,
            out,
            |r| read_u16(r) == want,
            |r| exact || verify(r),
        );
    } else {
        scan_fixed_stride_cand_groups(
            scan,
            ctx,
            step,
            out,
            |r| (read_u16(r) & mask) == want,
            |r| exact || verify(r),
        );
    }
    true
}

#[inline]
pub(in crate::page::filter) fn clean_radix_const_res_len(
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
) -> Option<FixedStride> {
    if ctx.exceptions.is_some() || !matches!(ctx.validity, PageValidity::AllValid) {
        return None;
    }
    let const_len = lens.constant_value()?;
    let res_len = const_len.checked_sub(ctx.cp_len())?;
    let step = ctx.meta.packed_len_for_clean_row(res_len as usize);
    if res_len == 0 || step == 0 {
        return None;
    }
    Some(FixedStride {
        res_len,
        step: crate::util::narrow(step),
    })
}

#[inline]
const fn split_u128(v: u128) -> (u64, u64) {
    let b = v.to_le_bytes();
    (
        u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
        u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
    )
}

#[inline]
const fn split_half_u64_pair((mask, exp): (u128, u128)) -> Option<(bool, u64, u64)> {
    let ((lo_m, hi_m), (lo_e, hi_e)) = (split_u128(mask), split_u128(exp));
    if hi_m == 0 && hi_e == 0 {
        Some((false, lo_m, lo_e))
    } else if lo_m == 0 && lo_e == 0 {
        Some((true, hi_m, hi_e))
    } else {
        None
    }
}

fn try_scan_fixed_stride_skeleton_halves(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    pairs: &[(u128, u128)],
    out: &mut [u64],
) -> bool {
    assert!(
        (2..=4).contains(&pairs.len()),
        "try_scan_fixed_stride_skeleton_halves expects 2..=4 pairs"
    );
    let mut halves = [(false, 0u64, 0u64); 4];
    if !pairs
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
        return false;
    }
    let load64 =
        |row: &[u8], off: usize| u64::from_le_bytes(*row[off..].first_chunk::<8>().expect("len 8"));
    let check = |lo: u64, hi: u64, (use_hi, m, e): (bool, u64, u64)| {
        ((if use_hi { hi } else { lo }) & m) == e
    };
    match pairs.len() {
        2 => {
            let (h0, h1) = (halves[0], halves[1]);
            scan_fixed_stride_groups_core::<16, true>(scan, ctx, 16, out, |r| {
                let (lo, hi) = (load64(r, 0), load64(r, 8));
                check(lo, hi, h0) | check(lo, hi, h1)
            });
        }
        3 => {
            let (h0, h1, h2) = (halves[0], halves[1], halves[2]);
            scan_fixed_stride_groups_core::<16, true>(scan, ctx, 16, out, |r| {
                let (lo, hi) = (load64(r, 0), load64(r, 8));
                check(lo, hi, h0) | check(lo, hi, h1) | check(lo, hi, h2)
            });
        }
        _ => {
            let [h0, h1, h2, h3] = halves;
            scan_fixed_stride_groups_core::<16, true>(scan, ctx, 16, out, |r| {
                let (lo, hi) = (load64(r, 0), load64(r, 8));
                check(lo, hi, h0) | check(lo, hi, h1) | check(lo, hi, h2) | check(lo, hi, h3)
            });
        }
    }
    true
}

pub(super) fn scan_fixed_stride_skeleton_u128(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    pairs: &[(u128, u128)],
    out: &mut [u64],
) {
    if pairs.is_empty() {
        return;
    }
    let load128 = |row: &[u8]| u128::from_le_bytes(*row.first_chunk::<16>().expect("step == 16"));
    let load64 =
        |row: &[u8], off: usize| u64::from_le_bytes(*row[off..].first_chunk::<8>().expect("len 8"));
    if let &[p0] = pairs {
        if let Some((use_hi, m0, e0)) = split_half_u64_pair(p0) {
            let off = usize::from(use_hi) * 8;
            scan_fixed_stride_groups_core::<16, true>(scan, ctx, 16, out, |r| {
                (load64(r, off) & m0) == e0
            });
        } else {
            scan_fixed_stride_groups_core::<16, false>(scan, ctx, 16, out, |r| {
                (load128(r) & p0.0) == p0.1
            });
        }
        return;
    }
    if pairs.len() <= 4 {
        if try_scan_fixed_stride_skeleton_halves(scan, ctx, pairs, out) {
            return;
        }
        match pairs {
            [p0, p1] => {
                let (p0, p1) = (*p0, *p1);
                scan_fixed_stride_groups_core::<16, true>(scan, ctx, 16, out, |r| {
                    let w = load128(r);
                    ((w & p0.0) == p0.1) | ((w & p1.0) == p1.1)
                });
            }
            [p0, p1, p2] => {
                let (p0, p1, p2) = (*p0, *p1, *p2);
                scan_fixed_stride_groups_core::<16, true>(scan, ctx, 16, out, |r| {
                    let w = load128(r);
                    ((w & p0.0) == p0.1) | ((w & p1.0) == p1.1) | ((w & p2.0) == p2.1)
                });
            }
            _ => {
                let [p0, p1, p2, p3] = [pairs[0], pairs[1], pairs[2], pairs[3]];
                scan_fixed_stride_groups_core::<16, true>(scan, ctx, 16, out, |r| {
                    let w = load128(r);
                    ((w & p0.0) == p0.1)
                        | ((w & p1.0) == p1.1)
                        | ((w & p2.0) == p2.1)
                        | ((w & p3.0) == p3.1)
                });
            }
        }
        return;
    }
    scan_fixed_stride_groups_core::<16, true>(scan, ctx, 16, out, |r| {
        let w = load128(r);
        pairs.iter().any(|&(m, e)| (w & m) == e)
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FrseCodec;
    use crate::page::filter::scan::FilterScope;
    use crate::page::layout::ResidualMode;
    use crate::page::repr::PageKind;

    fn collect_bits(bitmap: &[u64], n: usize) -> Vec<bool> {
        (0..n)
            .map(|i| ((bitmap[i / 64] >> (i % 64)) & 1) != 0)
            .collect()
    }

    #[test]
    fn skeleton_u128_empty_pairs_emits_zero_matches() {
        let owned: Vec<String> = (0..128u64)
            .map(|i| {
                format!(
                    "{:08x}-{:04x}-4{:03x}-8{:03x}-{:012x}",
                    i.wrapping_mul(0x9E37_79B9) & 0xFFFF_FFFF,
                    (i * 17) & 0xFFFF,
                    (i * 31) & 0x0FFF,
                    (i * 13) & 0x0FFF,
                    i.wrapping_mul(0xBF58_476D_1CE4) & 0xFFFF_FFFF_FFFF,
                )
            })
            .collect();
        let rows: Vec<&[u8]> = owned.iter().map(String::as_bytes).collect();
        let buf = FrseCodec::default().encode(&rows).expect("encode skeleton");
        let page = buf.as_page();
        assert_eq!(page.residual_mode(), ResidualMode::SkeletonNibble16);
        let PageKind::Framed(fp) = page.kind() else {
            panic!("expected framed page");
        };
        let mut out = vec![0u64; 2];
        fp.with_radix_ctx(|ctx| {
            let scan = FramedScan {
                fp,
                scope: FilterScope {
                    selection_mask: None,
                    start: 0,
                    end: 128,
                },
            };
            scan_fixed_stride_skeleton_u128(scan, ctx, &[], &mut out);
        })
        .expect("radix ctx");
        assert_eq!(out, vec![0u64, 0u64]);
    }

    #[test]
    fn radix64_affix_and_len2_contains_across_all_mod4_alignments() {
        const ALPH: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_";
        for res_len in 12..=15usize {
            let mut owned: Vec<Vec<u8>> = Vec::with_capacity(140);
            let mut st = 0x1234_5678_9ABC_DEF0u64 ^ (res_len as u64);
            for i in 0..140usize {
                let mut row = Vec::with_capacity(res_len);
                for _ in 0..res_len {
                    st ^= st << 13;
                    st ^= st >> 7;
                    st ^= st << 17;
                    row.push(ALPH[crate::util::u64_to_usize(st & 63)]);
                }
                // Inject cross-row straddle pair: row i ends with 'Z', row i+1 starts with 'Q'.
                if i == 10 {
                    row[res_len - 1] = b'Z';
                } else if i == 11 {
                    row[0] = b'Q';
                } else if i == 135 {
                    row[res_len - 2..].copy_from_slice(b"ZQ");
                }
                owned.push(row);
            }
            let rows: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
            let buf = FrseCodec::default().encode(&rows).expect("encode radix64");
            let page = buf.as_page();
            assert_eq!(page.residual_mode(), ResidualMode::Radix64);
            let mut bm = Vec::new();
            let sample = &owned[3];
            for k in [2usize, 3, 5] {
                let pfx = &sample[..k];
                page.filter().starts_with(pfx, &mut bm).expect("sw");
                let want_sw: Vec<bool> = owned.iter().map(|r| r.starts_with(pfx)).collect();
                assert_eq!(
                    collect_bits(&bm, owned.len()),
                    want_sw,
                    "sw res={res_len} k={k}"
                );

                let sfx = &sample[res_len - k..];
                page.filter().ends_with(sfx, &mut bm).expect("ew");
                let want_ew: Vec<bool> = owned.iter().map(|r| r.ends_with(sfx)).collect();
                assert_eq!(
                    collect_bits(&bm, owned.len()),
                    want_ew,
                    "ew res={res_len} k={k}"
                );
            }
            for needle in [b"ZQ".as_slice(), &sample[4..6], b"!!"] {
                page.filter().contains(needle, &mut bm).expect("contains");
                let want: Vec<bool> = owned
                    .iter()
                    .map(|r| r.windows(needle.len()).any(|w| w == needle))
                    .collect();
                assert_eq!(
                    collect_bits(&bm, owned.len()),
                    want,
                    "contains res={res_len} needle={needle:?}"
                );
            }
        }
    }

    #[test]
    fn nibble16_len2_flat_contains_rejects_cross_row_straddle_and_checks_tail() {
        let mut owned: Vec<Vec<u8>> = (0..140u64)
            .map(|i| {
                let mut s = format!("{:016x}", i.wrapping_mul(0x9E37_79B9_7F4A_7C15)).into_bytes();
                for b in &mut s {
                    if *b == b'f' {
                        *b = b'0';
                    }
                }
                s
            })
            .collect();
        // Force a cross-row straddle ("fe" spanning end of row 12 and start of row 13)
        // plus a real match in the tail (row 139).
        owned[12][15] = b'f';
        owned[13][0] = b'e';
        owned[139][14..16].copy_from_slice(b"fe");
        let rows: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let buf = FrseCodec::default().encode(&rows).expect("encode nibble16");
        assert_eq!(buf.as_page().residual_mode(), ResidualMode::Nibble16);
        let mut bm = Vec::new();
        buf.as_page()
            .filter()
            .contains(b"fe", &mut bm)
            .expect("contains");
        let want: Vec<bool> = owned
            .iter()
            .map(|r| r.windows(2).any(|w| w == b"fe"))
            .collect();
        assert_eq!(collect_bits(&bm, owned.len()), want);
    }
}
