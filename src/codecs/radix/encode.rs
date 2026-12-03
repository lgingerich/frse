//! Radix sample telemetry, alphabet/skeleton discovery, bit-packing encoders, and shared PFOR
//! sparse exception collection.

use super::{Alpha16, Alpha64, RadixExceptions, SkeletonTemplate};
use crate::util::bytes::{coprime_stride, mask_popcount};
use crate::util::input::RowSource;
use crate::util::shrink_if_oversized;
use crate::util::wire::{compact_u32_lens_wire_bytes_for, compact_width};

impl Alpha16 {
    /// Pack bytes into 4-bit nibbles (2 chars -> 1 byte, 2.0x compression).
    #[inline]
    pub(crate) fn encode(&self, src: &[u8], out: &mut Vec<u8>) {
        let mut i = 0usize;
        while i + 1 < src.len() {
            out.push(self.inv[usize::from(src[i])] | (self.inv[usize::from(src[i + 1])] << 4));
            i += 2;
        }
        if i < src.len() {
            out.push(self.inv[usize::from(src[i])]);
        }
    }
}

impl Alpha64 {
    /// Pack bytes into 6-bit triples (4 chars -> 3 bytes, 1.333x compression).
    #[inline]
    pub(crate) fn encode(&self, src: &[u8], out: &mut Vec<u8>) {
        let (chunks, rem) = src.as_chunks::<4>();
        for ch in chunks {
            let w = u32::from(self.inv[usize::from(ch[0])])
                | (u32::from(self.inv[usize::from(ch[1])]) << 6)
                | (u32::from(self.inv[usize::from(ch[2])]) << 12)
                | (u32::from(self.inv[usize::from(ch[3])]) << 18);
            out.push((w & 0xFF) as u8);
            out.push(((w >> 8) & 0xFF) as u8);
            out.push(((w >> 16) & 0xFF) as u8);
        }
        if !rem.is_empty() {
            let mut w = 0u32;
            let mut bits = 0u32;
            for &b in rem {
                w |= u32::from(self.inv[usize::from(b)]) << bits;
                bits += 6;
                while bits >= 8 {
                    out.push((w & 0xFF) as u8);
                    w >>= 8;
                    bits -= 8;
                }
            }
            if bits > 0 {
                out.push((w & 0xFF) as u8);
            }
        }
    }
}

impl SkeletonTemplate {
    /// Pack variable bytes of `row` into 4-bit nibbles.
    #[inline]
    pub(crate) fn encode(&self, row: &[u8], alpha: &Alpha16, out: &mut Vec<u8>) {
        let vl = usize::from(self.var_len);
        let mut k = 0usize;
        while k + 1 < vl {
            let n0 = alpha.inv[usize::from(row[usize::from(self.var_positions[k])])];
            let n1 = alpha.inv[usize::from(row[usize::from(self.var_positions[k + 1])])];
            out.push(n0 | (n1 << 4));
            k += 2;
        }
        if k < vl {
            out.push(alpha.inv[usize::from(row[usize::from(self.var_positions[k])])]);
        }
    }
}

/// Encoded radix row payload (`+32B` padded) plus optional PFOR sparse exception table.
pub(crate) struct RadixEncoded {
    pub(crate) offsets: Vec<u32>,
    pub(crate) payload: Vec<u8>,
    pub(crate) exceptions: Option<Box<RadixExceptions>>,
}

/// Zero-allocation exact wire-byte check determining whether `Radix64` with `alpha` fits within
/// the PFOR exception budget and strictly beats `ceiling_bytes`.
pub(crate) fn radix64_beats_ceiling<'a, R: RowSource<'a>>(
    rows: &R,
    total_raw_bytes: usize,
    ceiling_bytes: usize,
    alpha: &Alpha64,
) -> bool {
    let valid_count = rows.len() - rows.null_count();
    let max_ex_rows = valid_count / 16;
    let max_ex_bytes = total_raw_bytes / 10;
    let mut payload_bytes = 0usize;
    let mut ex_count = 0usize;
    let mut ex_data_bytes = 0usize;
    let mut max_ex_row_id = 0u32;
    let mut max_ex_len = 0u32;

    for r_idx in 0..rows.len() {
        if !rows.is_valid(r_idx) {
            continue;
        }
        let r = rows.row(r_idx);
        if alpha.covers(r) {
            payload_bytes += ((r.len() as u64) * 6).div_ceil(8) as usize;
        } else {
            if ex_count >= max_ex_rows || ex_data_bytes + r.len() > max_ex_bytes {
                return false;
            }
            ex_count += 1;
            ex_data_bytes += r.len();
            max_ex_row_id = r_idx as u32;
            max_ex_len = max_ex_len.max(r.len() as u32);
        }
    }
    let ex_wire = if ex_count == 0 {
        0
    } else {
        4 + (1 + ex_count * compact_width(max_ex_row_id))
            + compact_u32_lens_wire_bytes_for(ex_count, max_ex_len)
            + ex_data_bytes
    };
    payload_bytes + 64 + ex_wire < ceiling_bytes
}

/// Encode `rows` into a uniform radix payload with optional PFOR sparse exceptions.
///
/// `NULL` rows emit 0 payload bytes, are never placed in `RadixExceptions`, and never consume
/// the 6.25% PFOR exception budget (`max_ex_rows = valid_count / 16`).
///
/// Returns `None` if exceptions exceed budget (`<= 6.25%` valid rows and `<= 10%` raw bytes) or if
/// total wire bytes (`payload + meta_bytes + exceptions`) fail to strictly beat `ceiling_bytes`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_with_pfor_exceptions<'a, R: RowSource<'a>>(
    rows: &R,
    total_raw_bytes: usize,
    est_payload: usize,
    meta_bytes: usize,
    ceiling_bytes: usize,
    matches: impl Fn(&[u8]) -> bool,
    encode_row: impl Fn(&[u8], &mut Vec<u8>),
) -> Option<RadixEncoded> {
    let valid_count = rows.len() - rows.null_count();
    let max_ex_rows = valid_count / 16;
    let max_ex_bytes = total_raw_bytes / 10;

    let mut offsets = Vec::with_capacity(rows.len() + 1);
    let mut payload = Vec::with_capacity(est_payload + 32);
    let mut ex_ids = Vec::new();
    let mut ex_offs = Vec::new();
    let mut ex_data = Vec::new();

    for r_idx in 0..rows.len() {
        offsets.push(payload.len() as u32);
        if !rows.is_valid(r_idx) {
            continue;
        }
        let r = rows.row(r_idx);
        if matches(r) {
            encode_row(r, &mut payload);
        } else {
            if ex_ids.len() >= max_ex_rows || ex_data.len() + r.len() > max_ex_bytes {
                return None;
            }
            if ex_offs.is_empty() {
                ex_offs.push(0u32);
            }
            ex_ids.push(r_idx as u32);
            ex_data.extend_from_slice(r);
            ex_offs.push(ex_data.len() as u32);
        }
    }
    offsets.push(payload.len() as u32);

    let exceptions = if ex_ids.is_empty() {
        None
    } else {
        shrink_if_oversized(&mut ex_ids);
        shrink_if_oversized(&mut ex_offs);
        shrink_if_oversized(&mut ex_data);
        Some(Box::new(RadixExceptions {
            row_ids: ex_ids,
            offsets: ex_offs,
            data: ex_data,
        }))
    };
    let ex_wire = exceptions.as_deref().map_or(0, RadixExceptions::wire_bytes);
    if payload.len() + meta_bytes + ex_wire >= ceiling_bytes {
        return None;
    }
    payload.resize(payload.len() + 32, 0);
    shrink_if_oversized(&mut payload);
    Some(RadixEncoded {
        offsets,
        payload,
        exceptions,
    })
}

/// Fused sample telemetry reused across anchor selection and radix discovery (zero redundant
/// sampling passes). Samples exclusively non-null rows so high-NULL columns still discover
/// algebraic radix formats cleanly.
pub(crate) struct RadixSample<'a> {
    pub(crate) rows: Vec<&'a [u8]>,
    pub(crate) byte_mask: [u64; 4],
    pub(crate) distinct_bytes: u32,
    pub(crate) len_hist: [u16; 65],
}

impl<'a> RadixSample<'a> {
    /// Collect a coprime-strided sample of up to 512 valid rows with byte-presence and length
    /// telemetry.
    #[must_use]
    pub(crate) fn from_source<R: RowSource<'a>>(rows: &R) -> Self {
        let valid_count = rows.len() - rows.null_count();
        if valid_count == 0 {
            return Self {
                rows: Vec::new(),
                byte_mask: [0u64; 4],
                distinct_bytes: 0,
                len_hist: [0u16; 65],
            };
        }
        let sample_n = valid_count.min(512);
        let step = coprime_stride((rows.len() / sample_n.max(1)).max(1));
        let mut sample_rows = Vec::with_capacity(sample_n + 1);
        let mut byte_mask = [0u64; 4];
        let mut len_hist = [0u16; 65];
        #[inline]
        fn push_sample<'a>(
            r: &'a [u8],
            sample_rows: &mut Vec<&'a [u8]>,
            len_hist: &mut [u16; 65],
            byte_mask: &mut [u64; 4],
        ) {
            sample_rows.push(r);
            if r.len() <= 64 {
                len_hist[r.len()] += 1;
            }
            for &b in r {
                byte_mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
            }
        }
        for idx in (0..rows.len()).step_by(step) {
            if rows.is_valid(idx) {
                push_sample(
                    rows.row(idx),
                    &mut sample_rows,
                    &mut len_hist,
                    &mut byte_mask,
                );
            }
        }
        // On very sparse-valid blocks (>90% NULLs), the strided pass may hit mostly NULLs; fall
        // back to scanning linearly for up to `sample_n` valid rows so discovery stays accurate.
        if sample_rows.is_empty() || (rows.has_nulls() && sample_rows.len() < sample_n.min(64)) {
            sample_rows.clear();
            byte_mask = [0u64; 4];
            len_hist = [0u16; 65];
            let valid_step = coprime_stride((valid_count / sample_n.max(1)).max(1));
            let mut seen_valid = 0usize;
            for idx in 0..rows.len() {
                if !rows.is_valid(idx) {
                    continue;
                }
                if seen_valid.is_multiple_of(valid_step) {
                    push_sample(
                        rows.row(idx),
                        &mut sample_rows,
                        &mut len_hist,
                        &mut byte_mask,
                    );
                    if sample_rows.len() >= sample_n {
                        break;
                    }
                }
                seen_valid += 1;
            }
        }
        let distinct_bytes = mask_popcount(byte_mask);
        Self {
            rows: sample_rows,
            byte_mask,
            distinct_bytes,
            len_hist,
        }
    }

    /// Convenience wrapper for unit tests over non-null slices.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn from_rows(rows: &[&'a [u8]]) -> Self {
        Self::from_source(&rows)
    }
}

/// Candidate 4-bit algebraic radix encoding discovered from a block (clean or PFOR-patched).
pub(crate) enum Radix4Candidate {
    SkeletonNibble16 {
        alpha: Box<Alpha16>,
        skeleton: Box<SkeletonTemplate>,
    },
    Nibble16 {
        alpha: Box<Alpha16>,
    },
}

/// Sample-discovered 6-bit (`Radix64`) candidate (zero full-block scan until committed).
pub(crate) struct Radix64Candidate {
    pub(crate) alpha: Box<Alpha64>,
    pub(crate) high_entropy: bool,
    pub(crate) sample_mask: [u64; 4],
    pub(crate) sample_exact: bool,
}

impl Radix4Candidate {
    /// Discover a 4-bit (`SkeletonNibble16` or `Nibble16`) candidate using fused sample telemetry.
    ///
    /// Supports both clean 100%-matching blocks (`exceptions == None`) and dirty columns where
    /// `>= 95%` of sampled valid rows match the skeleton/alphabet (outliers isolated in
    /// `RadixExceptions`).
    #[must_use]
    pub(crate) fn discover<'a, R: RowSource<'a>>(
        sample: &RadixSample<'_>,
        rows: &R,
    ) -> Option<Self> {
        let valid_count = rows.len() - rows.null_count();
        if valid_count == 0 || sample.rows.is_empty() {
            return None;
        }
        let n_sample = sample.rows.len();

        // Check whether a single length in `12..=64` accounts for >= 92% of sampled rows.
        let mut best_len = 0usize;
        let mut best_cnt = 0usize;
        for (len, &cnt) in sample.len_hist.iter().enumerate().skip(12) {
            let c = usize::from(cnt);
            if c > best_cnt {
                best_cnt = c;
                best_len = len;
            }
        }
        let skel_viable = best_cnt * 100 >= n_sample * 92;

        // Fast O(1) reject for prose/JSON/UTF-8 columns with wide byte alphabets and no skeleton.
        if !skel_viable && sample.distinct_bytes > 48 {
            return None;
        }

        if skel_viable
            && let Some((alpha, skeleton)) = discover_skeleton(&sample.rows, rows, best_len)
        {
            return Some(Self::SkeletonNibble16 {
                alpha: Box::new(alpha),
                skeleton: Box::new(skeleton),
            });
        }

        if sample.distinct_bytes <= 16 {
            // Fast exact path: try to cover 100% of valid rows within <= 16 bytes so clean blocks
            // get zero exceptions even when a rare alphabet digit was absent from the sample.
            let mut full_mask = sample.byte_mask;
            let mut all_fit = true;
            for i in 0..rows.len() {
                if !rows.is_valid(i) {
                    continue;
                }
                for &b in rows.row(i) {
                    full_mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
                }
                if mask_popcount(full_mask) > 16 {
                    all_fit = false;
                    break;
                }
            }
            if all_fit {
                return Some(Self::Nibble16 {
                    alpha: Box::new(Alpha16::from_mask(full_mask)),
                });
            }
        }

        // Dirty-column PFOR fallback (17..=48 distinct sample bytes, or a clean sample with rare
        // dirty rows): take top-16 bytes from the sample and require >= 95% valid-row coverage.
        if sample.distinct_bytes <= 48 && valid_count >= 16 {
            let mut counts = [0u32; 256];
            for &r in &sample.rows {
                for &b in r {
                    counts[usize::from(b)] += 1;
                }
            }
            let alpha = Alpha16::from_mask(top_k_mask::<16>(&counts));
            let covered = sample.rows.iter().filter(|&&r| alpha.covers(r)).count();
            if covered * 100 >= n_sample * 95 {
                return Some(Self::Nibble16 {
                    alpha: Box::new(alpha),
                });
            }
        }

        None
    }
}

/// Sample-only `Radix64` discovery (zero full-block byte scan).
///
/// Fast-rejects in `O(1)` when `sample.distinct_bytes > 96`, estimates bigram entropy on the
/// already-collected sample rows, and builds either an exact `<= 64`-byte alphabet or a PFOR
/// top-64 alphabet covering `>= 95%` of sampled rows.
#[must_use]
pub(crate) fn discover_radix64_sample(sample: &RadixSample<'_>) -> Option<Radix64Candidate> {
    if sample.rows.is_empty() || sample.distinct_bytes > 96 {
        return None;
    }

    let (alpha, sample_exact, alpha_size) = if sample.distinct_bytes <= 64 {
        (
            Alpha64::from_mask(sample.byte_mask),
            true,
            sample.distinct_bytes,
        )
    } else {
        let mut counts = [0u32; 256];
        for &r in &sample.rows {
            for &b in r {
                counts[usize::from(b)] += 1;
            }
        }
        let alpha = Alpha64::from_mask(top_k_mask::<64>(&counts));
        let covered = sample.rows.iter().filter(|&&r| alpha.covers(r)).count();
        if covered * 100 < sample.rows.len() * 95 {
            return None;
        }
        (alpha, false, 64)
    };

    // 4096-bit hashed bigram bloom filter for entropy check (Base64/Base62/ULID vs ASCII prose).
    let mut seen_bi = [0u64; 64];
    let mut bi_total = 0usize;
    let mut bi_distinct = 0usize;
    for &r in &sample.rows {
        for w in r.windows(2) {
            let h = ((usize::from(w[0]) * 131) ^ usize::from(w[1])) & 4095;
            let bit = 1u64 << (h & 63);
            if (seen_bi[h >> 6] & bit) == 0 {
                seen_bi[h >> 6] |= bit;
                bi_distinct += 1;
            }
            bi_total += 1;
        }
    }
    if bi_total == 0 {
        return None;
    }
    let high_entropy =
        alpha_size >= 24 && bi_total >= 256 && bi_distinct * 100 >= bi_total.min(3000) * 55;
    Some(Radix64Candidate {
        alpha: Box::new(alpha),
        high_entropy,
        sample_mask: sample.byte_mask,
        sample_exact,
    })
}

/// Before encoding a committed `Radix64` candidate whose sample saw `< 64` distinct bytes,
/// absorb any remaining valid alphabet characters up to 64 so clean columns with a rare 63rd
/// character stay zero-exception.
#[must_use]
pub(crate) fn refine_radix64_alpha<'a, R: RowSource<'a>>(
    cand: Radix64Candidate,
    rows: &R,
) -> Box<Alpha64> {
    if !cand.sample_exact || mask_popcount(cand.sample_mask) >= 64 {
        return cand.alpha;
    }
    let mut full_mask = cand.sample_mask;
    for i in 0..rows.len() {
        if !rows.is_valid(i) {
            continue;
        }
        let mut next_mask = full_mask;
        for &b in rows.row(i) {
            next_mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
        }
        if mask_popcount(next_mask) <= 64 {
            full_mask = next_mask;
            if mask_popcount(full_mask) == 64 {
                break;
            }
        }
    }
    Box::new(Alpha64::from_mask(full_mask))
}

#[inline]
fn matches_const_mask(row: &[u8], template_bytes: &[u8; 64], mut const_mask: u64) -> bool {
    while const_mask != 0 {
        let pos = const_mask.trailing_zeros() as usize;
        if row[pos] != template_bytes[pos] {
            return false;
        }
        const_mask &= const_mask - 1;
    }
    true
}

/// Absorb any rare valid variable bytes up to 16 from clean skeleton-matching valid rows so
/// clean columns never suffer spurious exceptions. Returns `false` if outliers exceed budget.
fn absorb_skeleton_var_bytes<'a, R: RowSource<'a>>(
    rows: &R,
    skeleton: &SkeletonTemplate,
    len: usize,
    valid_count: usize,
    vmask: &mut [u64; 4],
) -> bool {
    let max_scan_outliers = valid_count / 16;
    let mut outliers = 0usize;
    let var_positions = &skeleton.var_positions[..usize::from(skeleton.var_len)];
    for i in 0..rows.len() {
        if !rows.is_valid(i) {
            continue;
        }
        let r = rows.row(i);
        if r.len() != len || !matches_const_mask(r, &skeleton.template_bytes, skeleton.const_mask) {
            outliers += 1;
            if outliers > max_scan_outliers {
                return false;
            }
            continue;
        }
        let mut next_mask = *vmask;
        for &vp in var_positions {
            let b = r[usize::from(vp)];
            next_mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
        }
        if mask_popcount(next_mask) <= 16 {
            *vmask = next_mask;
            if mask_popcount(*vmask) == 16 {
                break;
            }
        } else {
            outliers += 1;
            if outliers > max_scan_outliers {
                return false;
            }
        }
    }
    true
}

fn discover_skeleton<'a, R: RowSource<'a>>(
    sample: &[&[u8]],
    rows: &R,
    len: usize,
) -> Option<(Alpha16, SkeletonTemplate)> {
    let matching_len: Vec<&[u8]> = sample.iter().copied().filter(|r| r.len() == len).collect();
    if matching_len.is_empty() {
        return None;
    }
    let min_const_match = (matching_len.len() * 98).div_ceil(100);

    let mut const_mask = 0u64;
    let mut template_bytes = [0u8; 64];
    let mut const_cnt = 0usize;
    for pos in 0..len {
        // Test candidate constant bytes from up to the first 3 length-matching rows so a dirty
        // row 0 never breaks delimiter detection.
        let found = matching_len.iter().take(3).find_map(|probe_row| {
            let cand = probe_row[pos];
            (matching_len.iter().filter(|r| r[pos] == cand).count() >= min_const_match)
                .then_some(cand)
        });
        if let Some(b0) = found {
            const_mask |= 1u64 << pos;
            template_bytes[pos] = b0;
            const_cnt += 1;
        }
    }
    if const_cnt < 3 || const_cnt >= len - 4 {
        return None;
    }

    let skeleton = SkeletonTemplate::from_parts(len as u8, template_bytes, const_mask);

    // Collect variable-position byte frequencies across delimiter-matching sampled rows.
    let mut vmask = [0u64; 4];
    let mut vcounts = [0u32; 256];
    let mut delim_matches = 0usize;
    let var_positions = &skeleton.var_positions[..usize::from(skeleton.var_len)];
    for &r in &matching_len {
        if !matches_const_mask(r, &template_bytes, const_mask) {
            continue;
        }
        delim_matches += 1;
        for &vp in var_positions {
            let b = r[usize::from(vp)];
            vmask[usize::from(b >> 6)] |= 1u64 << (b & 63);
            vcounts[usize::from(b)] += 1;
        }
    }
    if delim_matches * 100 < sample.len() * 92 {
        return None;
    }

    let valid_count = rows.len() - rows.null_count();
    let v_distinct = mask_popcount(vmask);
    if v_distinct <= 16 {
        if v_distinct < 16
            && !absorb_skeleton_var_bytes(rows, &skeleton, len, valid_count, &mut vmask)
        {
            return None;
        }
        return Some((Alpha16::from_mask(vmask), skeleton));
    }

    if v_distinct <= 48 && valid_count >= 16 {
        let alpha = Alpha16::from_mask(top_k_mask::<16>(&vcounts));
        let covered = sample
            .iter()
            .filter(|&&r| skeleton.matches_row(r, &alpha))
            .count();
        if covered * 100 >= sample.len() * 95 {
            return Some((alpha, skeleton));
        }
    }

    None
}

/// Build a 256-bit mask of the `K` most frequent non-zero bytes (deterministic tie-break by byte).
fn top_k_mask<const K: usize>(counts: &[u32; 256]) -> [u64; 4] {
    let mut pairs: [(u32, u8); 256] = std::array::from_fn(|i| (counts[i], i as u8));
    pairs.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut mask = [0u64; 4];
    for &(cnt, b) in pairs.iter().take(K) {
        if cnt == 0 {
            break;
        }
        mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
    }
    mask
}
