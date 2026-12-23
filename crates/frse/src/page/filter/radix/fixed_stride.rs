use super::fold_alphabet_needle;
use crate::codecs::Verdict;
use crate::codecs::radix::{Alphabet64, NO_DIGIT, RadixFirstProbe, RadixLastProbe};
use crate::page::filter::scan::FramedScan;
use crate::page::repr::{PageValidity, ParsedRadixMeta, RadixGroupCtx};
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::wire::PACKED_GROUP_SIZE;

#[inline(always)]
pub(super) fn packed_slice_eq(a: &[u8], b: &[u8]) -> bool {
    let len = b.len();
    if a.len() != len {
        return false;
    }
    match len {
        16 => {
            u128::from_ne_bytes(*a.first_chunk::<16>().expect("len == 16"))
                == u128::from_ne_bytes(*b.first_chunk::<16>().expect("len == 16"))
        }
        17..=32 => {
            let tail = len - 16;
            u128::from_ne_bytes(*a.first_chunk::<16>().expect("len >= 17"))
                == u128::from_ne_bytes(*b.first_chunk::<16>().expect("len >= 17"))
                && u128::from_ne_bytes(*a[tail..].first_chunk::<16>().expect("tail >= 16"))
                    == u128::from_ne_bytes(*b[tail..].first_chunk::<16>().expect("tail >= 16"))
        }
        8..=15 => {
            let tail = len - 8;
            u64::from_ne_bytes(*a.first_chunk::<8>().expect("len >= 8"))
                == u64::from_ne_bytes(*b.first_chunk::<8>().expect("len >= 8"))
                && u64::from_ne_bytes(*a[tail..].first_chunk::<8>().expect("tail >= 8"))
                    == u64::from_ne_bytes(*b[tail..].first_chunk::<8>().expect("tail >= 8"))
        }
        4..=7 => {
            let tail = len - 4;
            u32::from_ne_bytes(*a.first_chunk::<4>().expect("len >= 4"))
                == u32::from_ne_bytes(*b.first_chunk::<4>().expect("len >= 4"))
                && u32::from_ne_bytes(*a[tail..].first_chunk::<4>().expect("tail >= 4"))
                    == u32::from_ne_bytes(*b[tail..].first_chunk::<4>().expect("tail >= 4"))
        }
        _ if len > 32 => {
            let (&ah, ar) = a.split_first_chunk::<16>().expect("len > 32");
            let (&bh, br) = b.split_first_chunk::<16>().expect("len > 32");
            u128::from_ne_bytes(ah) == u128::from_ne_bytes(bh) && ar == br
        }
        _ => a == b,
    }
}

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
        if packed_slice_eq(&payload[off..off + step], packed) {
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
    match step {
        16 => {
            let target = u128::from_ne_bytes(*packed.first_chunk::<16>().expect("len == 16"));
            scan_fixed_stride_groups_with(scan, ctx, 16, out, |s| {
                u128::from_ne_bytes(*s.first_chunk::<16>().expect("row len == 16")) == target
            });
        }
        17..=32 => {
            let head = u128::from_ne_bytes(*packed.first_chunk::<16>().expect("len >= 17"));
            let tail_off = step - 16;
            let tail =
                u128::from_ne_bytes(*packed[tail_off..].first_chunk::<16>().expect("tail >= 16"));
            scan_fixed_stride_groups_with(scan, ctx, step, out, |s| {
                u128::from_ne_bytes(*s.first_chunk::<16>().expect("row len >= 17")) == head
                    && u128::from_ne_bytes(
                        *s[tail_off..].first_chunk::<16>().expect("row tail >= 16"),
                    ) == tail
            });
        }
        8..=15 => {
            let head = u64::from_ne_bytes(*packed.first_chunk::<8>().expect("len >= 8"));
            let tail_off = step - 8;
            let tail =
                u64::from_ne_bytes(*packed[tail_off..].first_chunk::<8>().expect("tail >= 8"));
            scan_fixed_stride_groups_with(scan, ctx, step, out, |s| {
                u64::from_ne_bytes(*s.first_chunk::<8>().expect("row len >= 8")) == head
                    && u64::from_ne_bytes(*s[tail_off..].first_chunk::<8>().expect("row tail >= 8"))
                        == tail
            });
        }
        4..=7 => {
            let head = u32::from_ne_bytes(*packed.first_chunk::<4>().expect("len >= 4"));
            let tail_off = step - 4;
            let tail =
                u32::from_ne_bytes(*packed[tail_off..].first_chunk::<4>().expect("tail >= 4"));
            scan_fixed_stride_groups_with(scan, ctx, step, out, |s| {
                u32::from_ne_bytes(*s.first_chunk::<4>().expect("row len >= 4")) == head
                    && u32::from_ne_bytes(*s[tail_off..].first_chunk::<4>().expect("row tail >= 4"))
                        == tail
            });
        }
        _ if step > 32 => {
            let (&head_bytes, rest) = packed.split_first_chunk::<16>().expect("len > 32");
            let head = u128::from_ne_bytes(head_bytes);
            scan_fixed_stride_groups_with(scan, ctx, step, out, |s| {
                let (&c, r) = s.split_first_chunk::<16>().expect("row len > 32");
                u128::from_ne_bytes(c) == head && r == rest
            });
        }
        _ => {
            scan_fixed_stride_groups_with(scan, ctx, step, out, |s| s == packed);
        }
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
            let step2 = step * 2;
            let step3 = step * 3;
            for (chunk_idx, quad) in group_slice.chunks_exact(step * 4).enumerate() {
                let (a0, u0) = lookup(&quad[..step]).accept_undecided_bits();
                let (a1, u1) = lookup(&quad[step..step2]).accept_undecided_bits();
                let (a2, u2) = lookup(&quad[step2..step3]).accept_undecided_bits();
                let (a3, u3) = lookup(&quad[step3..]).accept_undecided_bits();
                let acc4 = a0 | (a1 << 1) | (a2 << 2) | (a3 << 3);
                let und4 = u0 | (u1 << 1) | (u2 << 2) | (u3 << 3);
                let shift = chunk_idx * 4;
                bits |= acc4 << shift;
                undecided |= und4 << shift;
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

pub(super) fn scan_fixed_stride_first_probe_groups(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    probe: &RadixFirstProbe,
    (step, res_len): (usize, usize),
    out: &mut [u64],
    verify_undecided: impl FnMut(&[u8]) -> bool,
) {
    match probe {
        RadixFirstProbe::All(Verdict::Reject) => {}
        RadixFirstProbe::All(Verdict::Accept) => {
            scan.fill_all_active(out);
        }
        RadixFirstProbe::All(Verdict::Undecided) => {
            scan_fixed_stride_lut_groups(
                scan,
                ctx,
                step,
                out,
                |_| Verdict::Undecided,
                verify_undecided,
            );
        }
        RadixFirstProbe::Nibble16 { single, .. } if res_len == 1 => {
            scan_fixed_stride_lut_groups(
                scan,
                ctx,
                step,
                out,
                |row| single[usize::from(row[0] & 0x0F)],
                verify_undecided,
            );
        }
        RadixFirstProbe::Nibble16 { pair: lut, .. } | RadixFirstProbe::Skeleton { lut } => {
            scan_fixed_stride_lut_groups(
                scan,
                ctx,
                step,
                out,
                |row| lut[usize::from(row[0])],
                verify_undecided,
            );
        }
        RadixFirstProbe::Radix64 { lut } => {
            scan_fixed_stride_lut_groups(
                scan,
                ctx,
                step,
                out,
                |row| lut[usize::from(row[0] & 0x3F)],
                verify_undecided,
            );
        }
    }
}

fn scan_fixed_stride_radix64_last_probe(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    lut: &[Verdict; 64],
    (step, res_len): (usize, usize),
    out: &mut [u64],
    verify_undecided: impl FnMut(&[u8]) -> bool,
) {
    assert!(
        step >= 1,
        "Radix64 last probe requires non-empty packed row stride"
    );
    let last = step - 1;
    // 4x6-bit-in-3-bytes LSB-first tail alignment: res_len % 4 == 0 -> byte2[7:2],
    // 1 -> byte0[5:0], 2 -> byte0[7:6] | byte1[3:0]<<2, 3 -> byte1[7:4] | byte2[1:0]<<4.
    match res_len & 3 {
        0 => scan_fixed_stride_lut_groups(
            scan,
            ctx,
            step,
            out,
            |row| lut[usize::from(row[last] >> 2)],
            verify_undecided,
        ),
        1 => scan_fixed_stride_lut_groups(
            scan,
            ctx,
            step,
            out,
            |row| lut[usize::from(row[last] & 0x3F)],
            verify_undecided,
        ),
        2 => {
            assert!(
                step >= 2,
                "Radix64 res_len % 4 == 2 requires packed stride >= 2"
            );
            let prev = step - 2;
            scan_fixed_stride_lut_groups(
                scan,
                ctx,
                step,
                out,
                |row| lut[usize::from((row[prev] >> 6) | ((row[last] & 0x0F) << 2))],
                verify_undecided,
            );
        }
        _ => {
            assert!(
                step >= 2,
                "Radix64 res_len % 4 == 3 requires packed stride >= 2"
            );
            let prev = step - 2;
            scan_fixed_stride_lut_groups(
                scan,
                ctx,
                step,
                out,
                |row| lut[usize::from((row[prev] >> 4) | ((row[last] & 0x03) << 4))],
                verify_undecided,
            );
        }
    }
}

pub(super) fn scan_fixed_stride_last_probe_groups(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    probe: &RadixLastProbe,
    (step, res_len): (usize, usize),
    out: &mut [u64],
    verify_undecided: impl FnMut(&[u8]) -> bool,
) {
    match probe {
        RadixLastProbe::All(Verdict::Reject) => {}
        RadixLastProbe::All(Verdict::Accept) => scan.fill_all_active(out),
        RadixLastProbe::All(Verdict::Undecided) => {
            scan_fixed_stride_lut_groups(
                scan,
                ctx,
                step,
                out,
                |_| Verdict::Undecided,
                verify_undecided,
            );
        }
        RadixLastProbe::Nibble16 { even, .. } if (res_len & 1) == 0 => {
            let last = step - 1;
            scan_fixed_stride_lut_groups(
                scan,
                ctx,
                step,
                out,
                |row| even[usize::from(row[last])],
                verify_undecided,
            );
        }
        RadixLastProbe::Nibble16 { odd, .. } => {
            let last = step - 1;
            scan_fixed_stride_lut_groups(
                scan,
                ctx,
                step,
                out,
                |row| odd[usize::from(row[last] & 0x0F)],
                verify_undecided,
            );
        }
        RadixLastProbe::Skeleton { lut } => {
            let last = step - 1;
            scan_fixed_stride_lut_groups(
                scan,
                ctx,
                step,
                out,
                |row| lut[usize::from(row[last])],
                verify_undecided,
            );
        }
        RadixLastProbe::Radix64 { lut } => {
            scan_fixed_stride_radix64_last_probe(
                scan,
                ctx,
                lut,
                (step, res_len),
                out,
                verify_undecided,
            );
        }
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
    for (g, out_word) in scan.groups(out) {
        let mut active = scan.active_word(g);
        if active == 0 {
            continue;
        }
        let base = ctx.radix_view.group_packed_offset(g);
        let mut cand = 0u64;
        if active == u64::MAX {
            let group_slice = &payload[base..base + PACKED_GROUP_SIZE * step];
            let step2 = step * 2;
            let step3 = step * 3;
            for (chunk_idx, quad) in group_slice.chunks_exact(step * 4).enumerate() {
                let c0 = u64::from(quick_pass(&quad[..step]));
                let c1 = u64::from(quick_pass(&quad[step..step2]));
                let c2 = u64::from(quick_pass(&quad[step2..step3]));
                let c3 = u64::from(quick_pass(&quad[step3..]));
                cand |= (c0 | (c1 << 1) | (c2 << 2) | (c3 << 3)) << (chunk_idx * 4);
            }
        } else {
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                let s = base + lane * step;
                if quick_pass(&payload[s..s + step]) {
                    cand |= 1u64 << lane;
                }
            }
        }
        let mut bits = 0u64;
        while cand != 0 {
            let lane = cand.trailing_zeros() as usize;
            cand &= cand - 1;
            let s = base + lane * step;
            if verify(&payload[s..s + step]) {
                bits |= 1u64 << lane;
            }
        }
        *out_word = bits;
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
    (probe, step, res_len, needle): (&RadixFirstProbe, usize, usize, &[u8]),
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
        let v0 = d0a | ((d1a & 0x03) << 6);
        let v1 = d0b | ((d1a & 0x03) << 6);
        let v2 = d0a | ((d1b & 0x03) << 6);
        let v3 = d0b | ((d1b & 0x03) << 6);
        let h0 = d1a >> 2;
        let h1 = d1b >> 2;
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
    scan_fixed_stride_groups_with(scan, ctx, step, out, |row| {
        match probe.probe(row, res_len) {
            Verdict::Reject => false,
            Verdict::Accept => true,
            Verdict::Undecided => ctx.meta.clean_row_starts_with_case::<true>(row, needle),
        }
    });
}

/// Fast 2-byte (`u16`) fixed-stride prefilter for `starts_with` on clean constant-length
/// `Radix64` (`prefix.len() >= 3`) or `Nibble16` (`prefix.len() >= 4`) when the prefix folds
/// uniquely into the alphabet (exact or single-case ASCII-CI).
pub(super) fn try_scan_fixed_stride_starts_with_u16<const IGNORE_ASCII_CASE: bool>(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    (step, body_prefix): (usize, &[u8]),
    out: &mut [u64],
) -> bool {
    let mut folded = Vec::new();
    match ctx.meta {
        ParsedRadixMeta::Radix64 { alphabet } if body_prefix.len() >= 3 && step >= 2 => {
            let Some(target) =
                fold_alphabet_needle::<64, IGNORE_ASCII_CASE>(alphabet, body_prefix, &mut folded)
            else {
                return false;
            };
            let inv = alphabet.inverse();
            let (d0, d1, d2) = (
                inv[usize::from(target[0])],
                inv[usize::from(target[1])],
                inv[usize::from(target[2])],
            );
            // LSB-first 6-bit Radix64 packing: byte0 = d0 | (d1[1:0] << 6),
            // byte1 = d1[5:2] | (d2[3:0] << 4).
            let exp = u16::from_ne_bytes([d0 | ((d1 & 0x03) << 6), (d1 >> 2) | ((d2 & 0x0F) << 4)]);
            scan_fixed_stride_cand_groups(
                scan,
                ctx,
                step,
                out,
                |row| u16::from_ne_bytes(*row.first_chunk::<2>().expect("step >= 2")) == exp,
                |row| {
                    ctx.meta
                        .clean_row_starts_with_case::<IGNORE_ASCII_CASE>(row, body_prefix)
                },
            );
            true
        }
        ParsedRadixMeta::Nibble16 { alphabet } if body_prefix.len() >= 4 && step >= 2 => {
            let Some(target) =
                fold_alphabet_needle::<16, IGNORE_ASCII_CASE>(alphabet, body_prefix, &mut folded)
            else {
                return false;
            };
            let inv = alphabet.inverse();
            let exp = u16::from_ne_bytes([
                inv[usize::from(target[0])] | (inv[usize::from(target[1])] << 4),
                inv[usize::from(target[2])] | (inv[usize::from(target[3])] << 4),
            ]);
            if body_prefix.len() == 4 {
                scan_fixed_stride_groups_with(scan, ctx, step, out, |row| {
                    u16::from_ne_bytes(*row.first_chunk::<2>().expect("step >= 2")) == exp
                });
            } else {
                scan_fixed_stride_cand_groups(
                    scan,
                    ctx,
                    step,
                    out,
                    |row| u16::from_ne_bytes(*row.first_chunk::<2>().expect("step >= 2")) == exp,
                    |row| {
                        ctx.meta
                            .clean_row_starts_with_case::<IGNORE_ASCII_CASE>(row, body_prefix)
                    },
                );
            }
            true
        }
        _ => false,
    }
}

/// Fast 2-byte (`u16`) fixed-stride prefilter for `ends_with` on clean constant-length
/// `Radix64` (`res_len % 4 == 0`, `suffix.len() >= 3`) or `Nibble16` (`res_len % 2 == 0`,
/// `suffix.len() >= 4`) when the suffix folds uniquely into the alphabet.
pub(super) fn try_scan_fixed_stride_ends_with_u16<const IGNORE_ASCII_CASE: bool>(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    (step, res_len, suffix): (usize, usize, &[u8]),
    out: &mut [u64],
) -> bool {
    if step < 2 {
        return false;
    }
    let mut folded = Vec::new();
    let tail_off = step - 2;
    let read_tail =
        |row: &[u8]| u16::from_ne_bytes(*row[tail_off..].first_chunk::<2>().expect("step >= 2"));
    let verify = |row: &[u8]| {
        ctx.meta
            .clean_row_ends_with_case::<IGNORE_ASCII_CASE>(row, res_len, suffix)
    };
    match ctx.meta {
        ParsedRadixMeta::Radix64 { alphabet } if res_len.is_multiple_of(4) && suffix.len() >= 3 => {
            let Some(t) =
                fold_alphabet_needle::<64, IGNORE_ASCII_CASE>(alphabet, suffix, &mut folded)
            else {
                return false;
            };
            let inv = alphabet.inverse();
            let n = t.len();
            let (s0, s1, s2) = (
                inv[usize::from(t[n - 3])],
                inv[usize::from(t[n - 2])],
                inv[usize::from(t[n - 1])],
            );
            // Final 3 digits of a 4-aligned Radix64 group pack into the last 2 bytes:
            // byte1 = s0[5:2] | (s1[3:0] << 4), byte2 = s1[5:4] | (s2 << 2).
            let exp = u16::from_ne_bytes([(s0 >> 2) | ((s1 & 0x0F) << 4), (s1 >> 4) | (s2 << 2)]);
            scan_fixed_stride_cand_groups(scan, ctx, step, out, |r| read_tail(r) == exp, verify);
            true
        }
        ParsedRadixMeta::Nibble16 { alphabet }
            if res_len.is_multiple_of(2) && suffix.len() >= 4 =>
        {
            let Some(t) =
                fold_alphabet_needle::<16, IGNORE_ASCII_CASE>(alphabet, suffix, &mut folded)
            else {
                return false;
            };
            let inv = alphabet.inverse();
            let n = t.len();
            let exp = u16::from_ne_bytes([
                inv[usize::from(t[n - 4])] | (inv[usize::from(t[n - 3])] << 4),
                inv[usize::from(t[n - 2])] | (inv[usize::from(t[n - 1])] << 4),
            ]);
            if suffix.len() == 4 {
                scan_fixed_stride_groups_with(scan, ctx, step, out, |r| read_tail(r) == exp);
            } else {
                scan_fixed_stride_cand_groups(
                    scan,
                    ctx,
                    step,
                    out,
                    |r| read_tail(r) == exp,
                    verify,
                );
            }
            true
        }
        _ => false,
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

#[inline(never)]
fn scan_fixed_stride_bytes16_chunks(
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

pub(super) fn try_scan_fixed_stride_skeleton_halves(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    pairs: &[(u128, u128)],
    out: &mut [u64],
) -> bool {
    #[inline(always)]
    fn load_halves(row: &[u8; 16]) -> (u64, u64) {
        (
            u64::from_le_bytes(*row[0..8].first_chunk::<8>().expect("len 8")),
            u64::from_le_bytes(*row[8..16].first_chunk::<8>().expect("len 8")),
        )
    }
    #[inline(always)]
    fn check((lo, hi): (u64, u64), (use_hi, m, e): (bool, u64, u64)) -> bool {
        (if use_hi { hi } else { lo } & m) == e
    }
    match pairs {
        [p0] => {
            let Some((use_hi, m0, e0)) = split_half_u64_pair(*p0) else {
                return false;
            };
            let off = if use_hi { 8 } else { 0 };
            scan_fixed_stride_bytes16_chunks(scan, ctx, out, |row| {
                (u64::from_le_bytes(*row[off..off + 8].first_chunk::<8>().expect("len 8")) & m0)
                    == e0
            });
            true
        }
        [p0, p1] => {
            let (Some(h0), Some(h1)) = (split_half_u64_pair(*p0), split_half_u64_pair(*p1)) else {
                return false;
            };
            scan_fixed_stride_bytes16_chunks(scan, ctx, out, |row| {
                let h = load_halves(row);
                check(h, h0) | check(h, h1)
            });
            true
        }
        [p0, p1, p2] => {
            let (Some(h0), Some(h1), Some(h2)) = (
                split_half_u64_pair(*p0),
                split_half_u64_pair(*p1),
                split_half_u64_pair(*p2),
            ) else {
                return false;
            };
            scan_fixed_stride_bytes16_chunks(scan, ctx, out, |row| {
                let h = load_halves(row);
                check(h, h0) | check(h, h1) | check(h, h2)
            });
            true
        }
        [p0, p1, p2, p3] => {
            let (Some(h0), Some(h1), Some(h2), Some(h3)) = (
                split_half_u64_pair(*p0),
                split_half_u64_pair(*p1),
                split_half_u64_pair(*p2),
                split_half_u64_pair(*p3),
            ) else {
                return false;
            };
            scan_fixed_stride_bytes16_chunks(scan, ctx, out, |row| {
                let h = load_halves(row);
                check(h, h0) | check(h, h1) | check(h, h2) | check(h, h3)
            });
            true
        }
        _ => false,
    }
}

pub(super) fn scan_fixed_stride_skeleton_u128(
    scan: FramedScan<'_>,
    ctx: RadixGroupCtx<'_>,
    pairs: &[(u128, u128)],
    out: &mut [u64],
) {
    if try_scan_fixed_stride_skeleton_halves(scan, ctx, pairs, out) {
        return;
    }
    match pairs {
        [(m0, e0)] => {
            let (m0, e0) = (*m0, *e0);
            scan_fixed_stride_groups_with(scan, ctx, 16, out, |row| {
                (u128::from_le_bytes(*row.first_chunk::<16>().expect("fixed stride is 16")) & m0)
                    == e0
            });
        }
        [(m0, e0), (m1, e1)] => {
            let ((m0, e0), (m1, e1)) = ((*m0, *e0), (*m1, *e1));
            scan_fixed_stride_bytes16_chunks(scan, ctx, out, |row| {
                let w = u128::from_le_bytes(*row);
                ((w & m0) == e0) | ((w & m1) == e1)
            });
        }
        [(m0, e0), (m1, e1), (m2, e2)] => {
            let ((m0, e0), (m1, e1), (m2, e2)) = ((*m0, *e0), (*m1, *e1), (*m2, *e2));
            scan_fixed_stride_bytes16_chunks(scan, ctx, out, |row| {
                let w = u128::from_le_bytes(*row);
                ((w & m0) == e0) | ((w & m1) == e1) | ((w & m2) == e2)
            });
        }
        [(m0, e0), (m1, e1), (m2, e2), (m3, e3)] => {
            let ((m0, e0), (m1, e1), (m2, e2), (m3, e3)) =
                ((*m0, *e0), (*m1, *e1), (*m2, *e2), (*m3, *e3));
            scan_fixed_stride_bytes16_chunks(scan, ctx, out, |row| {
                let w = u128::from_le_bytes(*row);
                ((w & m0) == e0) | ((w & m1) == e1) | ((w & m2) == e2) | ((w & m3) == e3)
            });
        }
        _ => {
            scan_fixed_stride_bytes16_chunks(scan, ctx, out, |row| {
                let w = u128::from_le_bytes(*row);
                pairs.iter().any(|&(m, e)| (w & m) == e)
            });
        }
    }
}
