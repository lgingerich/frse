//! Homomorphic Compressed-Symbol Shift-And NFA (`NfaFilter`) for exact compressed-domain
//! `CONTAINS(needle)` directly on `U8` and continuous `U12` symbol streams.

use super::{MAX_SYMS, SymDict, read_u12_token};
use crate::bytes::slice_contains;

/// Homomorphic compressed-symbol Shift-And NFA for compressed-domain `CONTAINS(needle)`.
///
/// Packs each symbol's complete Shift-And transition
/// `(emit, cont_mask, finish_mask, shift, hit_inside)` into one `u64` (fixed-width padded,
/// zero bounds checks):
/// - For `needle.len() <= 16`: **100% exact** (`is_exact == true`, zero false positives, zero decoding).
/// - For `needle.len() > 16`: exact filter on the last 16 bytes of `needle`.
/// - 4-way/8-way chunk fast-skip: `(e0 | ... | e7) == 0` skips 8 whole phrases in one check.
#[derive(Debug, Clone)]
pub(crate) struct NfaFilter {
    table: Vec<u64>,
    char_mask: [u32; 256],
    pat_len: usize,
    state_mask: u32,
    is_exact: bool,
}

impl NfaFilter {
    /// True iff `needle.len() <= 16` (meaning an NFA hit guarantees an exact match without decoding).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn is_exact(&self) -> bool {
        self.is_exact
    }

    /// Compute exact `end_state` for a prefix known not to already contain `pat`
    /// (scans at most 15 tail bytes).
    #[inline(always)]
    #[must_use]
    pub(crate) fn eval_tail_state(&self, prefix: &[u8]) -> u32 {
        if self.pat_len <= 1 || prefix.is_empty() {
            return 0;
        }
        let start = prefix.len().saturating_sub(self.pat_len - 1);
        let mut st = 0u32;
        for &b in &prefix[start..] {
            st = ((st << 1) | 1) & self.char_mask[usize::from(b)];
        }
        st & self.state_mask
    }

    #[inline(always)]
    fn step(e: u64, st: &mut u32, hit: &mut u32) {
        *hit |= ((e >> 56) as u32) | (*st & ((e >> 32) as u32) & 0xFFFF);
        *st = (((*st << ((e >> 48) & 15)) & ((e >> 16) as u32)) | (e as u32)) & 0xFFFF;
    }

    /// 8-way super-block monotonic fast-skipping `U8` NFA scan (for 64-row group pre-filter).
    #[inline(always)]
    #[must_use]
    pub(crate) fn scan_u8_super(&self, comp: &[u8]) -> bool {
        let Some(tbl) = self.table.first_chunk::<256>() else {
            return true;
        };
        let mut st = 0u32;
        let mut hit = 0u32;
        let (chunks8, rem8) = comp.as_chunks::<8>();
        for ch in chunks8 {
            let e0 = tbl[usize::from(ch[0])];
            let e1 = tbl[usize::from(ch[1])];
            let e2 = tbl[usize::from(ch[2])];
            let e3 = tbl[usize::from(ch[3])];
            let e4 = tbl[usize::from(ch[4])];
            let e5 = tbl[usize::from(ch[5])];
            let e6 = tbl[usize::from(ch[6])];
            let e7 = tbl[usize::from(ch[7])];
            if (e0 | e1 | e2 | e3 | e4 | e5 | e6 | e7) == 0 {
                st = 0;
                continue;
            }
            Self::step(e0, &mut st, &mut hit);
            Self::step(e1, &mut st, &mut hit);
            Self::step(e2, &mut st, &mut hit);
            Self::step(e3, &mut st, &mut hit);
            Self::step(e4, &mut st, &mut hit);
            Self::step(e5, &mut st, &mut hit);
            Self::step(e6, &mut st, &mut hit);
            Self::step(e7, &mut st, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        for &c in rem8 {
            let e = tbl[usize::from(c)];
            if e == 0 {
                st = 0;
                continue;
            }
            Self::step(e, &mut st, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        hit != 0
    }

    /// 4-way fast-skipping compressed-code `U8` NFA scan (zero bounds checks).
    #[inline(always)]
    #[must_use]
    pub(crate) fn scan_u8(&self, comp: &[u8], mut st: u32) -> bool {
        let Some(tbl) = self.table.first_chunk::<256>() else {
            return true;
        };
        let mut hit = 0u32;
        let (chunks, rem) = comp.as_chunks::<4>();
        for ch in chunks {
            let e0 = tbl[usize::from(ch[0])];
            let e1 = tbl[usize::from(ch[1])];
            let e2 = tbl[usize::from(ch[2])];
            let e3 = tbl[usize::from(ch[3])];
            if (e0 | e1 | e2 | e3) == 0 {
                st = 0;
                continue;
            }
            Self::step(e0, &mut st, &mut hit);
            Self::step(e1, &mut st, &mut hit);
            Self::step(e2, &mut st, &mut hit);
            Self::step(e3, &mut st, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        for &c in rem {
            let e = tbl[usize::from(c)];
            if e == 0 {
                st = 0;
                continue;
            }
            Self::step(e, &mut st, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        hit != 0
    }

    /// 4-way fast-skipping compressed-code continuous `U12` NFA scan over token range `[ts..te)`
    /// (zero table bounds checks and zero parity branches; supports arbitrary even/odd token
    /// offsets and 64-row super-block scans).
    #[inline(always)]
    #[must_use]
    pub(crate) fn scan_u12(&self, payload: &[u8], mut ts: usize, te: usize, mut st: u32) -> bool {
        let Some(tbl) = self.table.first_chunk::<MAX_SYMS>() else {
            return true;
        };
        let mut hit = 0u32;
        let sh = (ts & 1) * 4;
        let mut b = (ts * 3) >> 1;
        while ts + 4 <= te
            && let Some(chunk) = payload.get(b..).and_then(|s| s.first_chunk::<8>())
        {
            let w = u64::from_le_bytes(*chunk) >> sh;
            let e0 = tbl[(w & 0xFFF) as usize];
            let e1 = tbl[((w >> 12) & 0xFFF) as usize];
            let e2 = tbl[((w >> 24) & 0xFFF) as usize];
            let e3 = tbl[((w >> 36) & 0xFFF) as usize];
            b += 6;
            ts += 4;
            if (e0 | e1 | e2 | e3) == 0 {
                st = 0;
                continue;
            }
            Self::step(e0, &mut st, &mut hit);
            Self::step(e1, &mut st, &mut hit);
            Self::step(e2, &mut st, &mut hit);
            Self::step(e3, &mut st, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        while ts + 2 <= te
            && let Some(chunk) = payload.get(b..).and_then(|s| s.first_chunk::<4>())
        {
            let w = u32::from_le_bytes(*chunk) >> sh;
            let e0 = tbl[(w & 0xFFF) as usize];
            let e1 = tbl[((w >> 12) & 0xFFF) as usize];
            b += 3;
            ts += 2;
            if (e0 | e1) == 0 {
                st = 0;
                continue;
            }
            Self::step(e0, &mut st, &mut hit);
            Self::step(e1, &mut st, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        while ts < te {
            let e = tbl[read_u12_token(payload, ts)];
            if e != 0 {
                Self::step(e, &mut st, &mut hit);
                if hit != 0 {
                    return true;
                }
            } else {
                st = 0;
            }
            ts += 1;
        }
        hit != 0
    }
}

impl SymDict {
    /// Build a homomorphic compressed-symbol Shift-And NFA for compressed-domain `CONTAINS(needle)`.
    #[must_use]
    pub(crate) fn build_nfa_filter(&self, needle: &[u8]) -> NfaFilter {
        let mut table = vec![0u64; self.table_cap()];
        let pat = &needle[needle.len().saturating_sub(16)..];
        let m = pat.len();
        let is_exact = needle.len() <= 16;

        let mut char_mask = [0u32; 256];
        for (j, &b) in pat.iter().enumerate() {
            char_mask[usize::from(b)] |= 1u32 << j;
        }
        let state_mask = if m <= 1 { 0 } else { (1u32 << (m - 1)) - 1 };

        if m == 0 {
            return NfaFilter {
                table,
                char_mask,
                pat_len: 0,
                state_mask,
                is_exact: true,
            };
        }

        for (s, slot) in table.iter_mut().enumerate().take(self.n_syms) {
            let phrase = self.phrase(s);
            let l = phrase.len();
            let hit_inside = u64::from(l >= m && slice_contains(phrase, pat));

            let mut emit = 0u16;
            let mut finish_mask = 0u16;
            let mut cont_mask = 0u16;
            let mut shift = 0u8;

            if m > 1 {
                let max_k = (m - 1).min(l);
                for k in 0..max_k {
                    let plen = k + 1;
                    if phrase[l - plen..] == pat[..plen] {
                        emit |= 1u16 << k;
                    }
                }
                for p in 0..(m - 1) {
                    let rem = m - (p + 1);
                    if l >= rem && phrase[..rem] == pat[p + 1..m] {
                        finish_mask |= 1u16 << p;
                    }
                }
                if l < m - 1 {
                    for k in l..(m - 1) {
                        if phrase == &pat[k + 1 - l..k + 1] {
                            cont_mask |= 1u16 << k;
                        }
                    }
                    if cont_mask != 0 {
                        shift = l as u8;
                    }
                }
            }

            *slot = u64::from(emit)
                | (u64::from(cont_mask) << 16)
                | (u64::from(finish_mask) << 32)
                | (u64::from(shift) << 48)
                | (hit_inside << 56);
        }

        NfaFilter {
            table,
            char_mask,
            pat_len: m,
            state_mask,
            is_exact,
        }
    }
}
