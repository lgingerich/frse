//! Radix sample telemetry, alphabet/skeleton discovery, bit-packing encoders, and shared PFOR
//! sparse exception collection.

use super::{Alpha16, Alpha64, RadixExceptions, SkeletonTemplate};
use crate::util::bytes::{coprime_stride, mask_popcount};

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

/// Encode `rows` into a uniform radix payload with optional PFOR sparse exceptions.
///
/// Returns `None` if exceptions exceed budget (`<= 6.25%` rows and `<= 10%` raw bytes) or if total
/// wire bytes (`payload + meta_bytes + exceptions`) fail to strictly beat `ceiling_bytes`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_with_pfor_exceptions(
    rows: &[&[u8]],
    total_raw_bytes: usize,
    est_payload: usize,
    meta_bytes: usize,
    ceiling_bytes: usize,
    matches: impl Fn(&[u8]) -> bool,
    encode_row: impl Fn(&[u8], &mut Vec<u8>),
) -> Option<RadixEncoded> {
    let max_ex_rows = rows.len() / 16;
    let max_ex_bytes = total_raw_bytes / 10;

    let mut offsets = Vec::with_capacity(rows.len() + 1);
    let mut payload = Vec::with_capacity(est_payload + 32);
    let mut ex_ids = Vec::new();
    let mut ex_offs = Vec::new();
    let mut ex_data = Vec::new();

    for (r_idx, &r) in rows.iter().enumerate() {
        offsets.push(payload.len() as u32);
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
    Some(RadixEncoded {
        offsets,
        payload,
        exceptions,
    })
}

/// Fused sample telemetry reused across anchor selection and radix discovery (zero redundant
/// sampling passes).
pub(crate) struct RadixSample<'a> {
    pub(crate) rows: Vec<&'a [u8]>,
    pub(crate) byte_mask: [u64; 4],
    pub(crate) distinct_bytes: u32,
    pub(crate) len_hist: [u16; 65],
}

impl<'a> RadixSample<'a> {
    /// Collect a coprime-strided sample of up to 512 rows with byte-presence and length telemetry.
    #[must_use]
    pub(crate) fn from_rows(rows: &[&'a [u8]]) -> Self {
        let sample_n = rows.len().min(512);
        let step = coprime_stride((rows.len() / sample_n.max(1)).max(1));
        let mut sample_rows = Vec::with_capacity(sample_n + 1);
        let mut byte_mask = [0u64; 4];
        let mut len_hist = [0u16; 65];
        for idx in (0..rows.len()).step_by(step) {
            let r = rows[idx];
            sample_rows.push(r);
            if r.len() <= 64 {
                len_hist[r.len()] += 1;
            }
            for &b in r {
                byte_mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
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
    /// `>= 95%` of sampled rows match the skeleton/alphabet (outliers isolated in `RadixExceptions`).
    #[must_use]
    pub(crate) fn discover(sample: &RadixSample<'_>, rows: &[&[u8]]) -> Option<Self> {
        if rows.is_empty() || sample.rows.is_empty() {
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
            // Fast exact path: try to cover 100% of rows within <= 16 bytes so clean blocks get
            // zero exceptions even when a rare alphabet digit was absent from the 512-row sample.
            let mut full_mask = sample.byte_mask;
            let mut all_fit = true;
            for &r in rows {
                for &b in r {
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
        // dirty rows): take top-16 bytes from the sample and require >= 95% row coverage.
        if sample.distinct_bytes <= 48 && rows.len() >= 16 {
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
pub(crate) fn refine_radix64_alpha(cand: Radix64Candidate, rows: &[&[u8]]) -> Box<Alpha64> {
    if !cand.sample_exact || mask_popcount(cand.sample_mask) >= 64 {
        return cand.alpha;
    }
    let mut full_mask = cand.sample_mask;
    for &r in rows {
        let mut next_mask = full_mask;
        for &b in r {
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

fn discover_skeleton(
    sample: &[&[u8]],
    rows: &[&[u8]],
    len: usize,
) -> Option<(Alpha16, SkeletonTemplate)> {
    let matching_len: Vec<&[u8]> = sample.iter().copied().filter(|r| r.len() == len).collect();
    if matching_len.is_empty() {
        return None;
    }
    let n_ml = matching_len.len();
    let min_const_match = (n_ml * 98).div_ceil(100);

    let mut const_mask = 0u64;
    let mut template_bytes = [0u8; 64];
    let mut const_cnt = 0usize;
    for pos in 0..len {
        // Test candidate constant bytes from up to the first 3 length-matching rows so a dirty
        // row 0 never breaks delimiter detection.
        let mut found = None;
        for &probe_row in matching_len.iter().take(3) {
            let cand = probe_row[pos];
            if matching_len.iter().filter(|r| r[pos] == cand).count() >= min_const_match {
                found = Some(cand);
                break;
            }
        }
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
    for &r in &matching_len {
        let mut m = const_mask;
        let mut ok = true;
        while m != 0 {
            let pos = m.trailing_zeros() as usize;
            if r[pos] != template_bytes[pos] {
                ok = false;
                break;
            }
            m &= m - 1;
        }
        if !ok {
            continue;
        }
        delim_matches += 1;
        for &vp in &skeleton.var_positions[..usize::from(skeleton.var_len)] {
            let b = r[usize::from(vp)];
            vmask[usize::from(b >> 6)] |= 1u64 << (b & 63);
            vcounts[usize::from(b)] += 1;
        }
    }
    if delim_matches * 100 < sample.len() * 92 {
        return None;
    }

    let v_distinct = mask_popcount(vmask);
    if v_distinct <= 16 {
        // Absorb any rare valid variable bytes up to 16 from clean skeleton-matching rows so
        // clean columns never suffer spurious exceptions.
        if v_distinct < 16 {
            let max_scan_outliers = rows.len() / 16;
            let mut outliers = 0usize;
            for &r in rows {
                if r.len() != len {
                    outliers += 1;
                    if outliers > max_scan_outliers {
                        return None;
                    }
                    continue;
                }
                let mut m = const_mask;
                let mut ok = true;
                while m != 0 {
                    let pos = m.trailing_zeros() as usize;
                    if r[pos] != template_bytes[pos] {
                        ok = false;
                        break;
                    }
                    m &= m - 1;
                }
                if !ok {
                    outliers += 1;
                    if outliers > max_scan_outliers {
                        return None;
                    }
                    continue;
                }
                let mut next_mask = vmask;
                for &vp in &skeleton.var_positions[..usize::from(skeleton.var_len)] {
                    let b = r[usize::from(vp)];
                    next_mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
                }
                if mask_popcount(next_mask) <= 16 {
                    vmask = next_mask;
                    if mask_popcount(vmask) == 16 {
                        break;
                    }
                } else {
                    outliers += 1;
                    if outliers > max_scan_outliers {
                        return None;
                    }
                }
            }
        }
        return Some((Alpha16::from_mask(vmask), skeleton));
    }

    if v_distinct <= 48 && rows.len() >= 16 {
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
