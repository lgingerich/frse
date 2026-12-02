//! Homomorphic Compressed-Symbol Shift-And NFA (`NfaFilter`) for exact compressed-domain
//! `CONTAINS(needle)` directly on `U8`, `U12`, and `U16` symbol streams.

use super::SymDict;

/// Homomorphic compressed-symbol Shift-And NFA for compressed-domain `CONTAINS(needle)`.
///
/// Packs each symbol's complete Shift-And transition
/// `(emit, cont_mask, finish_mask, shift, hit_inside)` into one `u64` (power-of-2 padded,
/// zero bounds checks):
/// - For `needle.len() <= 16`: **100% exact** (`is_exact == true`, zero false positives, zero decoding).
/// - For `needle.len() > 16`: exact filter on the last 16 bytes of `needle`.
/// - 4-way/8-way chunk fast-skip: `(e0 | ... | e7) == 0` skips 8 whole phrases in one check.
#[derive(Debug, Clone)]
pub(crate) struct NfaFilter {
    table: Vec<u64>,
    cap_mask: usize,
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
        let Some(tbl): Option<&[u64; 256]> = self.table.get(..256).and_then(|s| s.try_into().ok())
        else {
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
        let Some(tbl): Option<&[u64; 256]> = self.table.get(..256).and_then(|s| s.try_into().ok())
        else {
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

    /// 4-way fast-skipping compressed-code `U16` NFA scan (zero bounds checks).
    #[inline(always)]
    #[must_use]
    pub(crate) fn scan_u16(&self, comp: &[u8], mut st: u32) -> bool {
        let mask = self.cap_mask;
        let tbl = &self.table;
        let mut hit = 0u32;
        let (chunks, rem) = comp.as_chunks::<8>();
        for ch in chunks {
            let e0 = tbl[(u16::from_le_bytes([ch[0], ch[1]]) as usize) & mask];
            let e1 = tbl[(u16::from_le_bytes([ch[2], ch[3]]) as usize) & mask];
            let e2 = tbl[(u16::from_le_bytes([ch[4], ch[5]]) as usize) & mask];
            let e3 = tbl[(u16::from_le_bytes([ch[6], ch[7]]) as usize) & mask];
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
        for pair in rem.as_chunks::<2>().0 {
            let e = tbl[(u16::from_le_bytes(*pair) as usize) & mask];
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

    /// 4-way fast-skipping compressed-code `U12` (`BitPacked { bit_width: 12 }`) NFA scan.
    #[inline(always)]
    #[must_use]
    pub(crate) fn scan_u12(&self, comp: &[u8], mut st: u32) -> bool {
        let mask = self.cap_mask;
        let tbl = &self.table;
        let mut hit = 0u32;
        let (chunks6, rem6) = comp.as_chunks::<6>();
        for ch in chunks6 {
            let b0 = usize::from(ch[0]);
            let b1 = usize::from(ch[1]);
            let b2 = usize::from(ch[2]);
            let b3 = usize::from(ch[3]);
            let b4 = usize::from(ch[4]);
            let b5 = usize::from(ch[5]);
            let e0 = tbl[(b0 | ((b1 & 0x0F) << 8)) & mask];
            let e1 = tbl[((b1 >> 4) | (b2 << 4)) & mask];
            let e2 = tbl[(b3 | ((b4 & 0x0F) << 8)) & mask];
            let e3 = tbl[((b4 >> 4) | (b5 << 4)) & mask];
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
        let (triples, tail) = rem6.as_chunks::<3>();
        for ch in triples {
            let b0 = usize::from(ch[0]);
            let b1 = usize::from(ch[1]);
            let b2 = usize::from(ch[2]);
            let e0 = tbl[(b0 | ((b1 & 0x0F) << 8)) & mask];
            let e1 = tbl[((b1 >> 4) | (b2 << 4)) & mask];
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
        if tail.len() >= 2 {
            let b0 = usize::from(tail[0]);
            let b1 = usize::from(tail[1]);
            let e0 = tbl[(b0 | ((b1 & 0x0F) << 8)) & mask];
            if e0 != 0 {
                Self::step(e0, &mut st, &mut hit);
            }
        }
        hit != 0
    }
}

impl SymDict {
    /// Build a homomorphic compressed-symbol Shift-And NFA for compressed-domain `CONTAINS(needle)`.
    #[must_use]
    pub(crate) fn build_nfa_filter(&self, needle: &[u8]) -> NfaFilter {
        let cap = self.cap_mask + 1;
        let mut table = vec![0u64; cap];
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
                cap_mask: self.cap_mask,
                char_mask,
                pat_len: 0,
                state_mask,
                is_exact: true,
            };
        }

        for (s, slot) in table.iter_mut().enumerate().take(self.n_syms) {
            let phrase = self.phrase(s);
            let l = phrase.len();
            let hit_inside = u64::from(l >= m && phrase_contains(phrase, pat));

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
            cap_mask: self.cap_mask,
            char_mask,
            pat_len: m,
            state_mask,
            is_exact,
        }
    }
}

#[inline]
fn phrase_contains(hay: &[u8], needle: &[u8]) -> bool {
    if needle.len() > hay.len() {
        return false;
    }
    if needle.len() == 1 {
        return hay.contains(&needle[0]);
    }
    let first = needle[0];
    let last = needle[needle.len() - 1];
    let max_i = hay.len() - needle.len();
    for i in 0..=max_i {
        if hay[i] == first
            && hay[i + needle.len() - 1] == last
            && hay[i..i + needle.len()] == *needle
        {
            return true;
        }
    }
    false
}
