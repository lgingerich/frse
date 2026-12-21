//! Homomorphic Shift-And NFA ([`NfaFilter`]) and SIMD `U8`/`U12` token scanners for compressed
//! `CONTAINS(needle)` over `SymbolTable` streams.

use std::ops::Range;

use fearless_simd::{Simd, SimdBase, SimdMask, mask8x16, mask16x8, prelude::*, u8x16, u16x8};

use crate::codecs::symbol::decode::{read_u12_token, unpack_u12_pair};
use crate::codecs::symbol::{SymbolTable, SymbolWidth, u12_byte_offset};
use crate::util::slop::padded_tail_copy;
use crate::util::{narrow, u64_to_usize};

/// Pattern bytes the Shift-And [`NfaFilter`] tracks: a symbol's `emit`, `cont`, and `finish`
/// state masks are 16-bit fields packed into one `u64` entry, one bit per pattern byte.
pub(crate) const NFA_PATTERN_LEN_MAX: usize = 16;

/// Per-symbol fast-skip class stored in `start_flags[code]`:
/// - Low 2 bits (`START_MASK`): start class when `state == 0`:
///   - `START_NONE (0)`: `emit == 0 && hit_inside == 0` (complete no-op from `state == 0`).
///   - `START_EMIT (1)`: `emit != 0 && hit_inside == 0` (enters a partial match state).
///   - `START_HIT (2)`: `hit_inside != 0` (immediate match regardless of incoming state).
/// - Bit 2 (`ANCHOR_FLAG = 4`): set iff the symbol can cover byte `anchor_pos` of a valid match.
/// - Bit 3 (`EXIT_NONZERO_FLAG = 8`): set iff `(emit | cont_mask) != 0` (symbol can leave `state != 0`).
/// - Bit 4 (`FINISH_FLAG = 16`): set iff `finish_mask != 0` (symbol can complete an incoming partial match).
pub(super) const START_NONE: u8 = 0;
pub(super) const START_EMIT: u8 = 1;
pub(super) const START_HIT: u8 = 2;
pub(super) const START_MASK: u8 = 0b11;
pub(super) const ANCHOR_FLAG: u8 = 0b00100;
pub(super) const EXIT_NONZERO_FLAG: u8 = 0b01000;
pub(super) const FINISH_FLAG: u8 = 0b10000;

/// Bit 57 of `nfa_masks[code]`: set iff at least one byte of the symbol's phrase matches
/// `pattern[0]` (`(char_mask[byte] & 1) != 0`). When clear and `state == 0`, stepping through
/// the entire phrase leaves `state == 0` at every interior byte with zero matches.
const PHRASE_HAS_FIRST_BYTE_BIT: u64 = 1u64 << 57;

/// Preloaded `fearless_simd` anchor-symbol matcher for `U8` [`NfaFilter`] scans when `state == 0`.
///
/// Built once per page scan inside `dispatch!` and reused across every group and row.
#[derive(Clone, Copy)]
pub(crate) enum U8NfaSimd<S: Simd> {
    /// Zero anchor symbols (`no_start_symbols == true`): never called from `state == 0`.
    Empty,
    /// Single anchor symbol (`1` `simd_eq` per 16 tokens).
    One(u8x16<S>),
    /// Two anchor symbols (`2` `simd_eq` + `1` OR per 16 tokens).
    Two(u8x16<S>, u8x16<S>),
    /// Three or four anchor symbols (`4` `simd_eq` + `3` ORs per 16 tokens).
    Four(u8x16<S>, u8x16<S>, u8x16<S>, u8x16<S>),
    /// General 256-bit anchor bitset (`concat_swizzle_dyn` + `swizzle_dyn` bit lookup per 16 tokens).
    Bitset {
        tbl_lo: u8x16<S>,
        tbl_hi: u8x16<S>,
        bit_lut: u8x16<S>,
        mask_7: u8x16<S>,
        zero: u8x16<S>,
    },
}

/// Preloaded 256-bit SIMD Bloom registers for [`U12NfaKind::Bloom`].
#[derive(Clone, Copy)]
pub(crate) struct U12BloomRegs<S: Simd> {
    tbl_lo0: u8x16<S>,
    tbl_lo1: u8x16<S>,
    tbl_hi0: u8x16<S>,
    tbl_hi1: u8x16<S>,
    bit_lut: u8x16<S>,
    mask_7: u8x16<S>,
}

/// Preloaded `fearless_simd` anchor-symbol predicate for `U12` [`NfaFilter`] scans when
/// `state == 0`.
#[derive(Clone, Copy)]
pub(super) enum U12NfaKind<S: Simd> {
    /// Zero anchor symbols (`no_start_symbols == true`): never matches from `state == 0`.
    Empty,
    /// Single anchor symbol (`1` `u16x8::simd_eq` per 8 unpacked tokens).
    One(u16x8<S>),
    /// Two anchor symbols (`2` `u16x8::simd_eq` + `1` OR per 8 unpacked tokens).
    Two(u16x8<S>, u16x8<S>),
    /// Three or four anchor symbols (`4` `u16x8::simd_eq` + `3` ORs per 8 unpacked tokens).
    Four(u16x8<S>, u16x8<S>, u16x8<S>, u16x8<S>),
    /// Two-projection 256-bit SIMD Bloom filter (`code & 0xFF` and `code >> 4`) over 16 in-flight
    /// `U12` tokens at a time. Used only when `pop_lo * pop_hi <= U12_BLOOM_MAX_PRODUCT`.
    Bloom(U12BloomRegs<S>),
    /// Too many anchors for the 2-projection Bloom filter; 8-way unrolled `start_flags`
    /// OR-reduction directly over paired `U12` tokens (zero stack tile).
    Scalar,
}

/// Preloaded `fearless_simd` anchor-symbol matcher for `U12` [`NfaFilter`] scans when `state == 0`.
///
/// Built once per page scan inside `dispatch!` and reused across every group and row.
#[derive(Clone, Copy)]
pub(crate) struct U12NfaSimd<S: Simd> {
    pub(super) kind: U12NfaKind<S>,
}

#[cfg(test)]
pub(super) const U12_TILE_TOKENS: usize = 64;

/// Tier-specialized constants for unpacking 8 even-aligned `U12` tokens (12 bytes) directly into a
/// `& (N - 1)` masked `u16x8<S>` register without a stack tile buffer.
#[derive(Clone, Copy)]
struct U12TierUnpack<S: Simd> {
    shuf: u8x16<S>,
    even_mask: u16x8<S>,
    odd_mask: u16x8<S>,
}

impl<S: Simd> U12TierUnpack<S> {
    #[inline(always)]
    fn new<const N: usize>(simd: S) -> Self {
        const U12_SHUF: [u8; 16] = [0, 1, 1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10, 10, 11];
        let m: u16 = narrow(N - 1);
        let even_mask = [m, 0, m, 0, m, 0, m, 0];
        let odd_mask = [0, m, 0, m, 0, m, 0, m];
        Self {
            shuf: u8x16::from_slice(simd, &U12_SHUF),
            even_mask: u16x8::from_slice(simd, &even_mask),
            odd_mask: u16x8::from_slice(simd, &odd_mask),
        }
    }

    /// Unpack 8 even-aligned `U12` tokens from a 16-byte load (`chunk[0..12]` used) into a masked
    /// `u16x8<S>` (`< N`).
    #[inline(always)]
    fn unpack8(self, simd: S, chunk: &[u8; 16]) -> u16x8<S> {
        let words: u16x8<S> = u8x16::from_slice(simd, chunk)
            .swizzle_dyn(self.shuf)
            .bitcast();
        (words & self.even_mask) | ((words >> 4) & self.odd_mask)
    }
}

/// Maximum `popcount(bloom_lo) * popcount(bloom_hi)` for [`U12NfaKind::Bloom`]:
/// `512 / 65536 = 0.78%` per-token pass rate -> `>= 88%` of 16-token chunks skip with zero scalar
/// table lookups (`FP_16 = 1 - (1 - 512/65536)^16 = 11.8%`, roughly `<= 22` random anchors).
pub(super) const U12_BLOOM_MAX_PRODUCT: u32 = 512;

/// Homomorphic compressed-symbol Shift-And NFA for compressed-domain `CONTAINS(needle)`.
///
/// Packs each symbol's complete Shift-And transition
/// `(emit, cont_mask, finish_mask, shift, hit_inside)` into one `u64` (fixed-width padded,
/// zero bounds checks) alongside a compact L1-resident `start_flags` byte per symbol:
/// - For `needle.len() <= 16`: **100% exact** (`is_exact == true`, zero false positives, zero
///   decoding).
/// - For `needle.len() > 16`: exact filter on the last 16 bytes of `needle`.
/// - Picks the rarest pattern position `anchor_pos in 0..pattern_len` across the symbol table so
///   `state == 0` scans skip 32 `U8` tokens at a time via `fearless_simd` ([`U8NfaSimd`]) or 16
///   `U12` tokens (24 bytes) at a time via [`U12NfaSimd`], running the exact Shift-And transition
///   only across the tiny `<= pattern_len`-token window around each anchor hit.
/// - Owns its `nfa_masks` / `start_flags` buffers so [`SymbolTable::rebuild_nfa_filter`] can
///   rebuild cached instances in-place with zero heap allocation and zero per-hit metadata copy.
#[derive(Debug, Clone)]
pub(crate) struct NfaFilter {
    pub(super) nfa_masks: Vec<u64>,
    pub(super) start_flags: Vec<u8>,
    /// Per-byte bitmask of matching positions in the tracked `<= 16`-byte pattern (used by
    /// [`Self::eval_tail_state`] for `const_prefix` boundary crossings).
    pub(super) char_mask: [u32; 256],
    /// 256-bit bitset of `code & 0xFF` for anchor symbols (exact for `U8`, low projection for
    /// `U12`).
    pub(super) anchor_bloom_lo: [u8; 32],
    /// 256-bit bitset of `code >> 4` for `U12` anchor symbols (high projection for `U12` Bloom).
    pub(super) u12_bloom_hi: [u8; 32],
    /// First up to 4 anchor codes (valid when `anchor_count <= 4`).
    pub(super) anchors: [u16; 4],
    /// Number of symbols with `(start_flags[c] & ANCHOR_FLAG) != 0` (`0..=4096`).
    pub(super) anchor_count: u16,
    /// Mask of non-accepting active suffix bits (`(1 << (pattern_len - 1)) - 1`).
    pub(super) state_mask: u32,
    /// Bytes of the tracked pattern: the needle's last `<= 16` bytes.
    pub(super) pattern_len: u8,
    /// Pattern byte position (`0..pattern_len`) with the fewest covering symbols.
    pub(super) anchor_pos: u8,
    /// True when no valid match can occur from `state == 0` (either no starter symbol or some
    /// pattern position has zero covering symbols).
    pub(super) no_start_symbols: bool,
    /// True when the `U12` 2-projection Bloom filter clears [`U12_BLOOM_MAX_PRODUCT`].
    pub(super) u12_bloom_eligible: bool,
}

impl NfaFilter {
    /// Construct an empty, reusable [`NfaFilter`] ready for [`SymbolTable::rebuild_nfa_filter`].
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            nfa_masks: Vec::new(),
            start_flags: Vec::new(),
            char_mask: [0u32; 256],
            anchor_bloom_lo: [0u8; 32],
            u12_bloom_hi: [0u8; 32],
            anchors: [0u16; 4],
            anchor_count: 0,
            state_mask: 0,
            pattern_len: 0,
            anchor_pos: 0,
            no_start_symbols: false,
            u12_bloom_eligible: false,
        }
    }

    pub(super) fn reset_empty(&mut self, char_mask: [u32; 256]) {
        self.char_mask = char_mask;
        self.anchor_bloom_lo = [0u8; 32];
        self.u12_bloom_hi = [0u8; 32];
        self.anchors = [0u16; 4];
        self.anchor_count = 0;
        self.state_mask = 0;
        self.pattern_len = 0;
        self.anchor_pos = 0;
        self.no_start_symbols = false;
        self.u12_bloom_eligible = false;
    }

    /// Length in bytes of the tracked pattern (`0..=16`).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn pattern_len(&self) -> usize {
        self.pattern_len as usize
    }

    /// True when no match can occur from `state == 0` (either no starter symbol or some pattern
    /// byte has zero covering symbols in the dictionary).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn no_start_symbols(&self) -> bool {
        self.no_start_symbols
    }

    /// Returns `true` iff symbol `code` contains the full tracked pattern within itself
    /// (`START_HIT`), independent of incoming NFA state.
    #[inline(always)]
    #[must_use]
    pub(crate) fn is_start_hit(&self, code: usize) -> bool {
        self.start_flags
            .get(code)
            .is_some_and(|&f| (f & START_MASK) >= START_HIT)
    }

    /// Preload `fearless_simd` anchor-symbol registers for `U8` scans.
    #[inline(always)]
    #[must_use]
    pub(crate) fn u8_simd<S: Simd>(&self, simd: S) -> U8NfaSimd<S> {
        const BIT_LUT: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        match self.anchor_count {
            0 => U8NfaSimd::Empty,
            1 => U8NfaSimd::One(u8x16::splat(simd, narrow(self.anchors[0]))),
            2 => U8NfaSimd::Two(
                u8x16::splat(simd, narrow(self.anchors[0])),
                u8x16::splat(simd, narrow(self.anchors[1])),
            ),
            3 => U8NfaSimd::Four(
                u8x16::splat(simd, narrow(self.anchors[0])),
                u8x16::splat(simd, narrow(self.anchors[1])),
                u8x16::splat(simd, narrow(self.anchors[2])),
                u8x16::splat(simd, narrow(self.anchors[2])),
            ),
            4 => U8NfaSimd::Four(
                u8x16::splat(simd, narrow(self.anchors[0])),
                u8x16::splat(simd, narrow(self.anchors[1])),
                u8x16::splat(simd, narrow(self.anchors[2])),
                u8x16::splat(simd, narrow(self.anchors[3])),
            ),
            _ => U8NfaSimd::Bitset {
                tbl_lo: u8x16::from_slice(simd, &self.anchor_bloom_lo[0..16]),
                tbl_hi: u8x16::from_slice(simd, &self.anchor_bloom_lo[16..32]),
                bit_lut: u8x16::from_slice(simd, &BIT_LUT),
                mask_7: u8x16::splat(simd, 7),
                zero: u8x16::splat(simd, 0),
            },
        }
    }

    /// Preload `fearless_simd` anchor-symbol registers and `U12` unpack constants for `U12` scans.
    #[inline(always)]
    #[must_use]
    pub(crate) fn u12_simd<S: Simd>(&self, simd: S) -> U12NfaSimd<S> {
        const BIT_LUT: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let kind = match self.anchor_count {
            0 => U12NfaKind::Empty,
            1 => U12NfaKind::One(u16x8::splat(simd, self.anchors[0])),
            2 => U12NfaKind::Two(
                u16x8::splat(simd, self.anchors[0]),
                u16x8::splat(simd, self.anchors[1]),
            ),
            3 => U12NfaKind::Four(
                u16x8::splat(simd, self.anchors[0]),
                u16x8::splat(simd, self.anchors[1]),
                u16x8::splat(simd, self.anchors[2]),
                u16x8::splat(simd, self.anchors[2]),
            ),
            4 => U12NfaKind::Four(
                u16x8::splat(simd, self.anchors[0]),
                u16x8::splat(simd, self.anchors[1]),
                u16x8::splat(simd, self.anchors[2]),
                u16x8::splat(simd, self.anchors[3]),
            ),
            _ if self.u12_bloom_eligible => U12NfaKind::Bloom(U12BloomRegs {
                tbl_lo0: u8x16::from_slice(simd, &self.anchor_bloom_lo[0..16]),
                tbl_lo1: u8x16::from_slice(simd, &self.anchor_bloom_lo[16..32]),
                tbl_hi0: u8x16::from_slice(simd, &self.u12_bloom_hi[0..16]),
                tbl_hi1: u8x16::from_slice(simd, &self.u12_bloom_hi[16..32]),
                bit_lut: u8x16::from_slice(simd, &BIT_LUT),
                mask_7: u8x16::splat(simd, 7),
            }),
            _ => U12NfaKind::Scalar,
        };
        U12NfaSimd { kind }
    }

    /// Advance the Shift-And NFA byte-by-byte through `prefix` starting from state `0`, returning
    /// the resulting suffix state (`& state_mask`) to pass as `init_state` to
    /// [`Self::scan_tokens_find`] / [`Self::scan_tokens`].
    ///
    /// Callers must check whether `prefix` itself contains the full needle (or tracked pattern)
    /// before calling this helper; `eval_tail_state` only tracks active partial matches crossing
    /// out of `prefix`.
    #[inline]
    #[must_use]
    pub(crate) fn eval_tail_state(&self, prefix: &[u8]) -> u32 {
        if self.pattern_len <= 1 || prefix.is_empty() {
            return 0;
        }
        let tail_start = prefix
            .len()
            .saturating_sub(usize::from(self.pattern_len) - 1);
        let mut state = 0u32;
        for &byte in &prefix[tail_start..] {
            state = (((state << 1) | 1) & self.char_mask[usize::from(byte)]) & self.state_mask;
        }
        state
    }

    #[inline(always)]
    fn step(transition: u64, state: &mut u32, hit: &mut u32) {
        *hit |= (((transition >> 56) as u32) & 1) | (*state & ((transition >> 32) as u32) & 0xFFFF);
        // The result keeps 16 state bits, so only the low 16 bits of each field matter.
        *state = (((*state << ((transition >> 48) & 15)) & (((transition >> 16) & 0xFFFF) as u32))
            | ((transition & 0xFFFF) as u32))
            & 0xFFFF;
    }

    /// Verify a candidate anchor token at `anchor_idx` in `compressed` (`U8`), returning the exact
    /// token offset where a match completes if one exists in its `[anchor - k .. anchor + m - k)`
    /// window.
    #[cold]
    #[inline(never)]
    fn verify_u8_anchor(
        &self,
        nfa_masks: &[u64; 256],
        start_flags: &[u8; 256],
        compressed: &[u8],
        anchor_idx: usize,
    ) -> Option<usize> {
        let code = usize::from(compressed[anchor_idx]);
        let anchor_flags = start_flags[code];
        if (anchor_flags & START_MASK) >= START_HIT {
            return Some(anchor_idx);
        }
        // L1d neighbor pruning: if `anchor_code` cannot start a match from state 0 (`START_NONE`)
        // and the preceding token cannot exit with non-zero state, no match can pass through here.
        if (anchor_flags & START_MASK) == START_NONE
            && (anchor_idx == 0
                || (start_flags[usize::from(compressed[anchor_idx - 1])] & EXIT_NONZERO_FLAG) == 0)
        {
            return None;
        }
        if (anchor_flags & FINISH_FLAG) == 0 && anchor_idx + 1 >= compressed.len() {
            return None;
        }
        let k = usize::from(self.anchor_pos);
        let m = usize::from(self.pattern_len);
        let floor = anchor_idx.saturating_sub(k);
        let mut win_start = anchor_idx;
        while win_start > floor
            && (start_flags[usize::from(compressed[win_start - 1])] & EXIT_NONZERO_FLAG) != 0
        {
            win_start -= 1;
        }
        let win_end = (anchor_idx + m - k).min(compressed.len());
        let mut state = 0u32;
        let mut hit = 0u32;
        for (rel, &b) in compressed[win_start..win_end].iter().enumerate() {
            Self::step(nfa_masks[usize::from(b)], &mut state, &mut hit);
            if hit != 0 {
                return Some(win_start + rel);
            }
            if win_start + rel >= anchor_idx && state == 0 {
                return None;
            }
        }
        None
    }

    /// Verify a candidate anchor token at `anchor_idx` in `payload` (`U12`), returning the exact
    /// token index where a match completes if one exists in its `[anchor - k .. anchor + m - k)`
    /// window clamped to `token_start..token_end`.
    #[cold]
    #[inline(never)]
    fn verify_u12_anchor<const N: usize>(
        &self,
        (nfa_masks, start_flags): (&[u64; N], &[u8; N]),
        payload: &[u8],
        (token_start, token_end): (usize, usize),
        (anchor_idx, anchor_code): (usize, usize),
    ) -> Option<usize> {
        let mask = N - 1;
        let anchor_flags = start_flags[anchor_code];
        if (anchor_flags & START_MASK) >= START_HIT {
            return Some(anchor_idx);
        }
        // L1d neighbor pruning: reject in 1 byte load when `anchor_code` needs an incoming state
        // that `anchor_idx - 1` cannot produce, or needs a following token that does not exist.
        if (anchor_flags & START_MASK) == START_NONE
            && (anchor_idx == token_start
                || (start_flags[read_u12_token(payload, anchor_idx - 1) & mask]
                    & EXIT_NONZERO_FLAG)
                    == 0)
        {
            return None;
        }
        if (anchor_flags & FINISH_FLAG) == 0 && anchor_idx + 1 >= token_end {
            return None;
        }
        let k = usize::from(self.anchor_pos);
        let m = usize::from(self.pattern_len);
        let floor = anchor_idx.saturating_sub(k).max(token_start);
        let mut win_start = anchor_idx;
        while win_start > floor
            && (start_flags[read_u12_token(payload, win_start - 1) & mask] & EXIT_NONZERO_FLAG) != 0
        {
            win_start -= 1;
        }
        let win_end = (anchor_idx + m - k).min(token_end);
        let mut state = 0u32;
        let mut hit = 0u32;
        for ti in win_start..win_end {
            let code = read_u12_token(payload, ti) & mask;
            Self::step(nfa_masks[code], &mut state, &mut hit);
            if hit != 0 {
                return Some(ti);
            }
            if ti >= anchor_idx && state == 0 {
                return None;
            }
        }
        None
    }

    /// Core 32B/16B SIMD anchor-skip loop for `U8`, specialized on `anchor_mask` so there is zero
    /// enum dispatch inside the hot SIMD loop and zero scalar tail when `len >= 16`.
    #[inline(always)]
    fn scan_u8_anchor_loop<S: Simd>(
        &self,
        simd: S,
        (nfa_masks, start_flags): (&[u64; 256], &[u8; 256]),
        compressed: &[u8],
        mut pos: usize,
        mut anchor_mask: impl FnMut(u8x16<S>) -> mask8x16<S>,
    ) -> Option<usize> {
        let len = compressed.len();
        while pos + 32 <= len {
            let m0 = anchor_mask(u8x16::from_slice(simd, &compressed[pos..pos + 16]));
            let m1 = anchor_mask(u8x16::from_slice(simd, &compressed[pos + 16..pos + 32]));
            if !(m0 | m1).any_true() {
                pos += 32;
                continue;
            }
            let mut bits = (m0.to_bitmask() & 0xFFFF) | ((m1.to_bitmask() & 0xFFFF) << 16);
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if let Some(hit) =
                    self.verify_u8_anchor(nfa_masks, start_flags, compressed, pos + tz)
                {
                    return Some(hit);
                }
            }
            pos += 32;
        }
        if pos + 16 <= len {
            let m0 = anchor_mask(u8x16::from_slice(simd, &compressed[pos..pos + 16]));
            if m0.any_true() {
                let mut bits = m0.to_bitmask() & 0xFFFF;
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    if let Some(hit) =
                        self.verify_u8_anchor(nfa_masks, start_flags, compressed, pos + tz)
                    {
                        return Some(hit);
                    }
                }
            }
            pos += 16;
        }
        // Overlapping final 16-byte SIMD check: eliminates the scalar tail for any slice `>= 16` B.
        if pos < len && len >= 16 {
            let tail_start = len - 16;
            let skip = pos - tail_start;
            let m0 = anchor_mask(u8x16::from_slice(simd, &compressed[tail_start..len]));
            if m0.any_true() {
                let mut bits = (m0.to_bitmask() & 0xFFFF) & (u64::MAX << skip);
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    if let Some(hit) =
                        self.verify_u8_anchor(nfa_masks, start_flags, compressed, tail_start + tz)
                    {
                        return Some(hit);
                    }
                }
            }
            return None;
        }
        while pos < len {
            if (start_flags[usize::from(compressed[pos])] & ANCHOR_FLAG) != 0
                && let Some(hit) = self.verify_u8_anchor(nfa_masks, start_flags, compressed, pos)
            {
                return Some(hit);
            }
            pos += 1;
        }
        None
    }

    #[inline(always)]
    fn drain_u8_nonzero_state(
        nfa_masks: &[u64; 256],
        compressed: &[u8],
        mut state: u32,
    ) -> Result<usize, usize> {
        let mut pos = 0usize;
        let mut hit = 0u32;
        while pos < compressed.len() && state != 0 {
            Self::step(
                nfa_masks[usize::from(compressed[pos])],
                &mut state,
                &mut hit,
            );
            if hit != 0 {
                return Err(pos);
            }
            pos += 1;
        }
        Ok(pos)
    }

    /// SIMD-accelerated `U8` NFA scan returning the **exact** token offset (relative to
    /// `compressed`) where a match completes, or `None` if no match occurs.
    #[inline(never)]
    #[must_use]
    pub(crate) fn scan_u8_find_simd<S: Simd>(
        &self,
        simd: S,
        matcher: &U8NfaSimd<S>,
        compressed: &[u8],
        state: u32,
    ) -> Option<usize> {
        simd.vectorize(
            #[inline(always)]
            || {
                if self.pattern_len == 0 {
                    return Some(0);
                }
                if compressed.is_empty()
                    || self.nfa_masks.is_empty()
                    || (state == 0 && self.no_start_symbols)
                {
                    return None;
                }
                let (Some(nfa_masks), Some(start_flags)) = (
                    self.nfa_masks.first_chunk::<256>(),
                    self.start_flags.first_chunk::<256>(),
                ) else {
                    unreachable!("a non-empty U8 NFA table has exactly 256 entries");
                };
                let pos = if state != 0 {
                    match Self::drain_u8_nonzero_state(nfa_masks, compressed, state) {
                        Err(hit_pos) => return Some(hit_pos),
                        Ok(p) if p >= compressed.len() || self.no_start_symbols => return None,
                        Ok(p) => p,
                    }
                } else {
                    0
                };
                match *matcher {
                    U8NfaSimd::Empty => None,
                    U8NfaSimd::One(s0) => self.scan_u8_anchor_loop(
                        simd,
                        (nfa_masks, start_flags),
                        compressed,
                        pos,
                        |v| v.simd_eq(s0),
                    ),
                    U8NfaSimd::Two(s0, s1) => self.scan_u8_anchor_loop(
                        simd,
                        (nfa_masks, start_flags),
                        compressed,
                        pos,
                        |v| v.simd_eq(s0) | v.simd_eq(s1),
                    ),
                    U8NfaSimd::Four(s0, s1, s2, s3) => self.scan_u8_anchor_loop(
                        simd,
                        (nfa_masks, start_flags),
                        compressed,
                        pos,
                        |v| (v.simd_eq(s0) | v.simd_eq(s1)) | (v.simd_eq(s2) | v.simd_eq(s3)),
                    ),
                    U8NfaSimd::Bitset {
                        tbl_lo,
                        tbl_hi,
                        bit_lut,
                        mask_7,
                        zero,
                    } => self.scan_u8_anchor_loop(
                        simd,
                        (nfa_masks, start_flags),
                        compressed,
                        pos,
                        |v| {
                            let byte_val = tbl_lo.concat_swizzle_dyn(tbl_hi, v >> 3);
                            let bit_mask = bit_lut.swizzle_dyn(v & mask_7);
                            !(byte_val & bit_mask).simd_eq(zero)
                        },
                    ),
                }
            },
        )
    }

    #[inline(always)]
    fn step_codes<const N: usize, const K: usize>(
        nfa_masks: &[u64; N],
        start_flags: &[u8; N],
        codes: [usize; K],
        state: &mut u32,
        hit: &mut u32,
    ) -> bool {
        if *state == 0 {
            let mut flags = 0u8;
            for c in codes {
                flags |= start_flags[c];
            }
            flags &= START_MASK;
            if flags == START_NONE {
                return false;
            }
            if flags >= START_HIT {
                return true;
            }
        }
        for c in codes {
            Self::step(nfa_masks[c], state, hit);
        }
        *hit != 0
    }

    /// Fast-skipping scalar `U8` NFA scan (used by `Delta16` per-row tails) returning the offset
    /// (relative to `compressed`) of the first chunk/token where a match occurs, or `None`.
    #[inline(always)]
    #[must_use]
    pub(crate) fn scan_u8_find(&self, compressed: &[u8], mut state: u32) -> Option<usize> {
        if self.pattern_len == 0 {
            return Some(0);
        }
        if compressed.is_empty()
            || self.nfa_masks.is_empty()
            || (state == 0 && self.no_start_symbols)
        {
            return None;
        }
        let (Some(nfa_masks), Some(start_flags)) = (
            self.nfa_masks.first_chunk::<256>(),
            self.start_flags.first_chunk::<256>(),
        ) else {
            unreachable!("a non-empty U8 NFA table has exactly 256 entries");
        };
        let mut hit = 0u32;
        let mut offset = 0usize;
        let (chunks8, remainder8) = compressed.as_chunks::<8>();
        for chunk in chunks8 {
            if Self::step_codes(
                nfa_masks,
                start_flags,
                chunk.map(usize::from),
                &mut state,
                &mut hit,
            ) {
                return Some(offset);
            }
            offset += 8;
        }
        let (chunks4, tail) = remainder8.as_chunks::<4>();
        for chunk in chunks4 {
            if Self::step_codes(
                nfa_masks,
                start_flags,
                chunk.map(usize::from),
                &mut state,
                &mut hit,
            ) {
                return Some(offset);
            }
            offset += 4;
        }
        for &code in tail {
            if Self::step_codes(
                nfa_masks,
                start_flags,
                [usize::from(code)],
                &mut state,
                &mut hit,
            ) {
                return Some(offset);
            }
            offset += 1;
        }
        None
    }

    /// Verify every candidate anchor bit set in `bits` (relative to `tok_base`).
    #[inline(always)]
    fn verify_u12_bits<const N: usize, const CHECK_FLAG: bool>(
        &self,
        tables: (&[u64; N], &[u8; N]),
        payload: &[u8],
        bounds: (usize, usize),
        tok_base: usize,
        mut bits: u64,
    ) -> Option<usize> {
        let mask = N - 1;
        let start_flags = tables.1;
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let ti = tok_base + tz;
            let code = read_u12_token(payload, ti) & mask;
            if (!CHECK_FLAG || (start_flags[code] & ANCHOR_FLAG) != 0)
                && let Some(hit) = self.verify_u12_anchor(tables, payload, bounds, (ti, code))
            {
                return Some(hit);
            }
        }
        None
    }

    /// Scalar anchor tail over `tok..bounds.1`.
    #[inline(always)]
    fn scan_u12_scalar_tail<const N: usize>(
        &self,
        tables: (&[u64; N], &[u8; N]),
        payload: &[u8],
        bounds: (usize, usize),
        start_tok: usize,
    ) -> Option<usize> {
        let mask = N - 1;
        let start_flags = tables.1;
        for ti in start_tok..bounds.1 {
            let code = read_u12_token(payload, ti) & mask;
            if (start_flags[code] & ANCHOR_FLAG) != 0
                && let Some(hit) = self.verify_u12_anchor(tables, payload, bounds, (ti, code))
            {
                return Some(hit);
            }
        }
        None
    }

    /// Direct-register SIMD `u16x8` anchor-skip scan over packed `U12` tokens (`1..=4` anchor
    /// codes), unpacking 16 tokens per iteration into two `u16x8` registers with zero stack tile.
    #[inline(always)]
    fn scan_u12_stream_eq<S: Simd, const N: usize>(
        &self,
        simd: S,
        tables: (&[u64; N], &[u8; N]),
        payload: &[u8],
        bounds: (usize, usize),
        mut anchor_eq: impl FnMut(u16x8<S>) -> mask16x8<S>,
    ) -> Option<usize> {
        let unpack = U12TierUnpack::new::<N>(simd);
        let mask = N - 1;
        let mut tok = bounds.0;
        let tok_end = bounds.1;
        if tok < tok_end && (tok & 1) != 0 {
            let code = read_u12_token(payload, tok) & mask;
            if (tables.1[code] & ANCHOR_FLAG) != 0
                && let Some(hit) = self.verify_u12_anchor(tables, payload, bounds, (tok, code))
            {
                return Some(hit);
            }
            tok += 1;
        }
        let mut byte_off = u12_byte_offset(tok);
        while tok + 16 <= tok_end && byte_off + 28 <= payload.len() {
            let c0: &[u8; 16] = payload[byte_off..byte_off + 16]
                .try_into()
                .expect("byte_off + 16 <= payload.len()");
            let c1: &[u8; 16] = payload[byte_off + 12..byte_off + 28]
                .try_into()
                .expect("byte_off + 28 <= payload.len()");
            let m0 = anchor_eq(unpack.unpack8(simd, c0));
            let m1 = anchor_eq(unpack.unpack8(simd, c1));
            if (m0 | m1).any_true() {
                let bits = (m0.to_bitmask() & 0xFF) | ((m1.to_bitmask() & 0xFF) << 8);
                if let Some(hit) =
                    self.verify_u12_bits::<N, false>(tables, payload, bounds, tok, bits)
                {
                    return Some(hit);
                }
            }
            tok += 16;
            byte_off += 24;
        }
        while tok + 8 <= tok_end {
            let v0 = if byte_off + 16 <= payload.len() {
                let c0: &[u8; 16] = payload[byte_off..byte_off + 16]
                    .try_into()
                    .expect("byte_off + 16 <= payload.len()");
                unpack.unpack8(simd, c0)
            } else {
                let pad = padded_tail_copy::<16>(&payload[byte_off..]);
                unpack.unpack8(simd, &pad)
            };
            let m0 = anchor_eq(v0);
            if m0.any_true()
                && let Some(hit) = self.verify_u12_bits::<N, false>(
                    tables,
                    payload,
                    bounds,
                    tok,
                    m0.to_bitmask() & 0xFF,
                )
            {
                return Some(hit);
            }
            tok += 8;
            byte_off += 12;
        }
        self.scan_u12_scalar_tail(tables, payload, bounds, tok)
    }

    #[inline(never)]
    fn scan_u12_tier_one<S: Simd, const N: usize>(
        &self,
        simd: S,
        s0: u16x8<S>,
        tables: (&[u64; N], &[u8; N]),
        payload: &[u8],
        bounds: (usize, usize),
    ) -> Option<usize> {
        simd.vectorize(
            #[inline(always)]
            || self.scan_u12_stream_eq(simd, tables, payload, bounds, |v| v.simd_eq(s0)),
        )
    }

    #[inline(never)]
    fn scan_u12_tier_two<S: Simd, const N: usize>(
        &self,
        simd: S,
        (s0, s1): (u16x8<S>, u16x8<S>),
        tables: (&[u64; N], &[u8; N]),
        payload: &[u8],
        bounds: (usize, usize),
    ) -> Option<usize> {
        simd.vectorize(
            #[inline(always)]
            || {
                self.scan_u12_stream_eq(simd, tables, payload, bounds, |v| {
                    v.simd_eq(s0) | v.simd_eq(s1)
                })
            },
        )
    }

    #[inline(never)]
    fn scan_u12_tier_four<S: Simd, const N: usize>(
        &self,
        simd: S,
        (s0, s1, s2, s3): (u16x8<S>, u16x8<S>, u16x8<S>, u16x8<S>),
        tables: (&[u64; N], &[u8; N]),
        payload: &[u8],
        bounds: (usize, usize),
    ) -> Option<usize> {
        simd.vectorize(
            #[inline(always)]
            || {
                self.scan_u12_stream_eq(simd, tables, payload, bounds, |v| {
                    (v.simd_eq(s0) | v.simd_eq(s1)) | (v.simd_eq(s2) | v.simd_eq(s3))
                })
            },
        )
    }

    /// Out-of-line direct-register two-projection 256-bit SIMD Bloom anchor-skip scan for `U12`.
    #[inline(never)]
    fn scan_u12_tier_bloom<S: Simd, const N: usize>(
        &self,
        simd: S,
        bloom: U12BloomRegs<S>,
        tables: (&[u64; N], &[u8; N]),
        payload: &[u8],
        bounds: (usize, usize),
    ) -> Option<usize> {
        simd.vectorize(
            #[inline(always)]
            || {
                let unpack = U12TierUnpack::new::<N>(simd);
                let zero = u8x16::splat(simd, 0);
                let (mut tok, tok_end) = bounds;
                if tok < tok_end && (tok & 1) != 0 {
                    let code = read_u12_token(payload, tok) & (N - 1);
                    if (tables.1[code] & ANCHOR_FLAG) != 0
                        && let Some(hit) =
                            self.verify_u12_anchor(tables, payload, bounds, (tok, code))
                    {
                        return Some(hit);
                    }
                    tok += 1;
                }
                let probe16 = |v0: u16x8<S>, v1: u16x8<S>| -> mask8x16<S> {
                    let (lo16, hi16) = (v0.narrow(v1), (v0 >> 4).narrow(v1 >> 4));
                    let b_lo = bloom.tbl_lo0.concat_swizzle_dyn(bloom.tbl_lo1, lo16 >> 3)
                        & bloom.bit_lut.swizzle_dyn(lo16 & bloom.mask_7);
                    let b_hi = bloom.tbl_hi0.concat_swizzle_dyn(bloom.tbl_hi1, hi16 >> 3)
                        & bloom.bit_lut.swizzle_dyn(hi16 & bloom.mask_7);
                    (!b_lo.simd_eq(zero)) & (!b_hi.simd_eq(zero))
                };
                let mut byte_off = u12_byte_offset(tok);
                while tok + 16 <= tok_end && byte_off + 28 <= payload.len() {
                    let c0 = payload[byte_off..byte_off + 16]
                        .try_into()
                        .expect("in bounds");
                    let c1 = payload[byte_off + 12..byte_off + 28]
                        .try_into()
                        .expect("in bounds");
                    let cand = probe16(unpack.unpack8(simd, c0), unpack.unpack8(simd, c1));
                    if cand.any_true()
                        && let Some(hit) = self.verify_u12_bits::<N, true>(
                            tables,
                            payload,
                            bounds,
                            tok,
                            cand.to_bitmask() & 0xFFFF,
                        )
                    {
                        return Some(hit);
                    }
                    tok += 16;
                    byte_off += 24;
                }
                if tok + 16 <= tok_end {
                    let pad = padded_tail_copy::<32>(&payload[byte_off..]);
                    let c0 = pad[0..16].try_into().expect("32 >= 16");
                    let c1 = pad[12..28].try_into().expect("32 >= 28");
                    let cand = probe16(unpack.unpack8(simd, c0), unpack.unpack8(simd, c1));
                    if cand.any_true()
                        && let Some(hit) = self.verify_u12_bits::<N, true>(
                            tables,
                            payload,
                            bounds,
                            tok,
                            cand.to_bitmask() & 0xFFFF,
                        )
                    {
                        return Some(hit);
                    }
                    tok += 16;
                }
                self.scan_u12_scalar_tail(tables, payload, bounds, tok)
            },
        )
    }

    /// Out-of-line 8-way unrolled `start_flags` OR-reduction directly over paired `U12` tokens
    /// (zero stack tile, zero SIMD register pressure).
    #[inline(never)]
    fn scan_u12_tier_scalar<const N: usize>(
        &self,
        tables: (&[u64; N], &[u8; N]),
        payload: &[u8],
        bounds: (usize, usize),
    ) -> Option<usize> {
        let mask = N - 1;
        let start_flags = tables.1;
        let mut tok = bounds.0;
        let tok_end = bounds.1;
        if tok < tok_end && (tok & 1) != 0 {
            let code = read_u12_token(payload, tok) & mask;
            if (start_flags[code] & ANCHOR_FLAG) != 0
                && let Some(hit) = self.verify_u12_anchor(tables, payload, bounds, (tok, code))
            {
                return Some(hit);
            }
            tok += 1;
        }
        let mut byte_off = u12_byte_offset(tok);
        while tok + 8 <= tok_end {
            let s = &payload[byte_off..byte_off + 12];
            let (c0, c1) = unpack_u12_pair([s[0], s[1], s[2]]);
            let (c2, c3) = unpack_u12_pair([s[3], s[4], s[5]]);
            let (c4, c5) = unpack_u12_pair([s[6], s[7], s[8]]);
            let (c6, c7) = unpack_u12_pair([s[9], s[10], s[11]]);
            let codes = [
                c0 & mask,
                c1 & mask,
                c2 & mask,
                c3 & mask,
                c4 & mask,
                c5 & mask,
                c6 & mask,
                c7 & mask,
            ];
            let flags = start_flags[codes[0]]
                | start_flags[codes[1]]
                | start_flags[codes[2]]
                | start_flags[codes[3]]
                | start_flags[codes[4]]
                | start_flags[codes[5]]
                | start_flags[codes[6]]
                | start_flags[codes[7]];
            if (flags & ANCHOR_FLAG) != 0 {
                for (j, &code) in codes.iter().enumerate() {
                    if (start_flags[code] & ANCHOR_FLAG) != 0
                        && let Some(hit) =
                            self.verify_u12_anchor(tables, payload, bounds, (tok + j, code))
                    {
                        return Some(hit);
                    }
                }
            }
            tok += 8;
            byte_off += 12;
        }
        self.scan_u12_scalar_tail(tables, payload, bounds, tok)
    }

    #[inline(always)]
    fn drain_u12_nonzero_state<const N: usize>(
        nfa_masks: &[u64; N],
        payload: &[u8],
        tokens: Range<usize>,
        mut state: u32,
    ) -> Result<usize, usize> {
        let mask = N - 1;
        let mut pos = tokens.start;
        let mut hit = 0u32;
        while pos < tokens.end && state != 0 {
            Self::step(
                nfa_masks[read_u12_token(payload, pos) & mask],
                &mut state,
                &mut hit,
            );
            if hit != 0 {
                return Err(pos);
            }
            pos += 1;
        }
        Ok(pos)
    }

    /// SIMD-accelerated `U12` NFA scan with direct in-register unpack (zero stack tile) and
    /// outlined per-strategy kernels, returning the **exact** token index (relative to `payload`
    /// token 0) where a match completes, or `None`.
    #[inline(never)]
    #[must_use]
    pub(crate) fn scan_u12_tier_find_simd<S: Simd, const N: usize>(
        &self,
        simd: S,
        matcher: &U12NfaSimd<S>,
        payload: &[u8],
        tokens: Range<usize>,
        state: u32,
    ) -> Option<usize> {
        if self.pattern_len == 0 {
            return Some(tokens.start);
        }
        if tokens.is_empty() || (state == 0 && self.no_start_symbols) {
            return None;
        }
        let (Some(nfa_masks), Some(start_flags)) = (
            self.nfa_masks.first_chunk::<N>(),
            self.start_flags.first_chunk::<N>(),
        ) else {
            unreachable!("the U12 NFA table size matches its dispatched power-of-two tier");
        };
        let tables = (nfa_masks, start_flags);
        let tile_base = if state != 0 {
            match Self::drain_u12_nonzero_state(nfa_masks, payload, tokens.clone(), state) {
                Err(hit_pos) => return Some(hit_pos),
                Ok(p) if p >= tokens.end || self.no_start_symbols => return None,
                Ok(p) => p,
            }
        } else {
            tokens.start
        };
        if tokens.end - tile_base < 8 {
            return Self::scan_u12_tier_short(tables, payload, (tile_base, tokens.end), 0);
        }
        let bounds = (tile_base, tokens.end);
        match matcher.kind {
            U12NfaKind::Empty => None,
            U12NfaKind::One(s0) => self.scan_u12_tier_one(simd, s0, tables, payload, bounds),
            U12NfaKind::Two(s0, s1) => {
                self.scan_u12_tier_two(simd, (s0, s1), tables, payload, bounds)
            }
            U12NfaKind::Four(s0, s1, s2, s3) => {
                self.scan_u12_tier_four(simd, (s0, s1, s2, s3), tables, payload, bounds)
            }
            U12NfaKind::Bloom(bloom) => {
                self.scan_u12_tier_bloom(simd, bloom, tables, payload, bounds)
            }
            U12NfaKind::Scalar => self.scan_u12_tier_scalar(tables, payload, bounds),
        }
    }

    /// Branchless 4/2/1-token `U12` NFA scan for short per-row suffix tails (used by `Delta16`).
    #[inline(always)]
    #[must_use]
    pub(crate) fn scan_u12_tier_short_find<const N: usize>(
        &self,
        payload: &[u8],
        Range {
            start: token_index,
            end: token_end,
        }: Range<usize>,
        state: u32,
    ) -> Option<usize> {
        if self.pattern_len == 0 {
            return Some(token_index);
        }
        if token_index >= token_end || (state == 0 && self.no_start_symbols) {
            return None;
        }
        let (Some(nfa_masks), Some(start_flags)) = (
            self.nfa_masks.first_chunk::<N>(),
            self.start_flags.first_chunk::<N>(),
        ) else {
            unreachable!("the U12 NFA table size matches its dispatched power-of-two tier");
        };
        Self::scan_u12_tier_short(
            (nfa_masks, start_flags),
            payload,
            (token_index, token_end),
            state,
        )
    }

    /// Branchless 4/2/1-token scan for short `U12` slices (`< 32` tokens, e.g. `Delta16` tails).
    #[inline(always)]
    fn scan_u12_tier_short<const N: usize>(
        (nfa_masks, start_flags): (&[u64; N], &[u8; N]),
        payload: &[u8],
        (mut token_index, token_end): (usize, usize),
        mut state: u32,
    ) -> Option<usize> {
        let mask = N - 1;
        let mut hit = 0u32;
        let bit_shift = (token_index & 1) * 4;
        let mut byte_offset = u12_byte_offset(token_index);
        while token_index + 4 <= token_end
            && let Some(chunk) = payload
                .get(byte_offset..)
                .and_then(|slice| slice.first_chunk::<8>())
        {
            let word = u64::from_le_bytes(*chunk) >> bit_shift;
            let codes = [
                u64_to_usize(word) & mask,
                u64_to_usize(word >> 12) & mask,
                u64_to_usize(word >> 24) & mask,
                u64_to_usize(word >> 36) & mask,
            ];
            let chunk_start = token_index;
            let prev_state = state;
            byte_offset += 6;
            token_index += 4;
            if Self::step_codes(nfa_masks, start_flags, codes, &mut state, &mut hit) {
                let mut s = prev_state;
                let mut h = 0u32;
                for (j, code) in codes.into_iter().enumerate() {
                    Self::step(nfa_masks[code], &mut s, &mut h);
                    if h != 0 {
                        return Some(chunk_start + j);
                    }
                }
                return Some(chunk_start);
            }
        }
        while token_index + 2 <= token_end
            && let Some(chunk) = payload
                .get(byte_offset..)
                .and_then(|slice| slice.first_chunk::<4>())
        {
            let word = u32::from_le_bytes(*chunk) >> bit_shift;
            let codes = [word as usize & mask, (word >> 12) as usize & mask];
            let chunk_start = token_index;
            let prev_state = state;
            byte_offset += 3;
            token_index += 2;
            if Self::step_codes(nfa_masks, start_flags, codes, &mut state, &mut hit) {
                let mut s = prev_state;
                let mut h = 0u32;
                Self::step(nfa_masks[codes[0]], &mut s, &mut h);
                return Some(chunk_start + usize::from(h == 0));
            }
        }
        while token_index < token_end {
            let code = read_u12_token(payload, token_index) & mask;
            if Self::step_codes(nfa_masks, start_flags, [code], &mut state, &mut hit) {
                return Some(token_index);
            }
            token_index += 1;
        }
        None
    }

    /// 4-tokens-per-`u64`-load `Huff12` token-domain Shift-And NFA scan returning the bit offset
    /// of the first hit inside `bits`, or `None` if no hit occurs.
    #[inline]
    #[must_use]
    pub(crate) fn scan_huff12_tier_find<const N: usize>(
        &self,
        symbol_table: &SymbolTable,
        payload: &[u8],
        bits: Range<usize>,
        mut state: u32,
    ) -> Option<usize> {
        if self.pattern_len == 0 {
            return Some(bits.start);
        }
        if bits.is_empty() || (state == 0 && self.no_start_symbols) {
            return None;
        }
        let (Some(nfa_masks), Some(start_flags)) = (
            self.nfa_masks.first_chunk::<N>(),
            self.start_flags.first_chunk::<N>(),
        ) else {
            unreachable!("the Huff12 NFA table size matches its dispatched power-of-two tier");
        };
        let huff = symbol_table.huff_tables();
        let lut = huff.lut();
        let mask = N - 1;
        let safe_stream_bits = payload.len().saturating_sub(8) * 8;
        let mut bit_pos = bits.start;
        let bit_end = bits.end;
        let mut hit = 0u32;

        while bit_pos + 48 <= bit_end && bit_pos < safe_stream_bits {
            let (codes, lens) = Self::decode_huff12_nfa_quad(lut, mask, payload, bit_pos);
            let chunk_start = bit_pos;
            let prev_state = state;
            bit_pos += lens[0] + lens[1] + lens[2] + lens[3];

            if Self::step_codes(nfa_masks, start_flags, codes, &mut state, &mut hit) {
                let mut s = prev_state;
                let mut h = 0u32;
                let mut cur_bit = chunk_start;
                for (code, blen) in codes.into_iter().zip(lens) {
                    Self::step(nfa_masks[code], &mut s, &mut h);
                    if h != 0 {
                        return Some(cur_bit);
                    }
                    cur_bit += blen;
                }
                return Some(chunk_start);
            }
        }

        while bit_pos < bit_end {
            let (sym, blen) = huff.decode_one(payload, bit_pos);
            let code = usize::from(sym) & mask;
            if Self::step_codes(nfa_masks, start_flags, [code], &mut state, &mut hit) {
                return Some(bit_pos);
            }
            bit_pos += blen;
        }
        None
    }

    #[inline(always)]
    fn decode_huff12_nfa_quad(
        lut: &[u16; 4096],
        mask: usize,
        payload: &[u8],
        bit_pos: usize,
    ) -> ([usize; 4], [usize; 4]) {
        let (codes, lens, _) =
            crate::codecs::symbol::huff12::Huff12Tables::decode_quad(lut, mask, payload, bit_pos);
        (codes, lens)
    }

    /// Scan compressed symbol token range `tokens` starting from `init_state` and return the
    /// token offset of the first hit (relative to `payload` token 0), or `None` if no hit occurs.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn scan_tokens_find(
        &self,
        symbol_table: &SymbolTable,
        payload: &[u8],
        tokens: Range<usize>,
        init_state: u32,
    ) -> Option<usize> {
        match symbol_table.width {
            SymbolWidth::U8 => self
                .scan_u8_find(&payload[tokens.start..tokens.end], init_state)
                .map(|rel| tokens.start + rel),
            SymbolWidth::U12 => dispatch_u12_tier!(symbol_table.table_capacity(), N => {
                self.scan_u12_tier_short_find::<N>(payload, tokens, init_state)
            }),
            SymbolWidth::Huff12 => dispatch_u12_tier!(symbol_table.table_capacity(), N => {
                self.scan_huff12_tier_find::<N>(symbol_table, payload, tokens, init_state)
            }),
        }
    }

    /// Advance the Shift-And NFA byte-by-byte across leading tokens of `tokens` until at least
    /// `target_pos` bytes (starting from `start_pos`) have been recorded into `state_at`, updating
    /// `*match_end` with the earliest 1-based match end position `<= target_pos`.
    ///
    /// Returns `(next_token_idx, state_after_consumed_tokens, matched_during_consumed_tokens)`.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn step_tokens_prefix(
        &self,
        symbol_table: &SymbolTable,
        payload: &[u8],
        tokens: Range<usize>,
        (start_pos, target_pos): (usize, usize),
        (state, state_at, match_end): (u32, &mut [u32], &mut usize),
    ) -> (usize, u32, bool) {
        let mut dirty_hi = target_pos;
        match symbol_table.width {
            SymbolWidth::U8 => self.step_tokens_prefix_width::<{ SymbolWidth::TAG_U8 }, 256>(
                symbol_table,
                payload,
                tokens,
                (start_pos, target_pos, 0),
                (state, state_at, &mut dirty_hi, match_end),
            ),
            SymbolWidth::U12 => dispatch_u12_tier!(symbol_table.table_capacity(), N => {
                self.step_tokens_prefix_width::<{ SymbolWidth::TAG_U12 }, N>(
                    symbol_table,
                    payload,
                    tokens,
                    (start_pos, target_pos, 0),
                    (state, state_at, &mut dirty_hi, match_end),
                )
            }),
            SymbolWidth::Huff12 => dispatch_u12_tier!(symbol_table.table_capacity(), N => {
                self.step_tokens_prefix_width::<{ SymbolWidth::TAG_HUFF12 }, N>(
                    symbol_table,
                    payload,
                    tokens,
                    (start_pos, target_pos, 0),
                    (state, state_at, &mut dirty_hi, match_end),
                )
            }),
        }
    }

    #[inline(always)]
    fn step_phrase_bytes(
        &self,
        phrase: &[u8],
        (pos, target_pos): (&mut usize, usize),
        (state, state_at, dirty_hi, match_end): (&mut u32, &mut [u32], &mut usize, &mut usize),
    ) -> bool {
        let accept_bit = 1u32 << (self.pattern_len - 1);
        let mut matched = false;
        for &byte in phrase {
            let next = ((*state << 1) | 1) & self.char_mask[usize::from(byte)];
            let hit = (next & accept_bit) != 0;
            *state = next & self.state_mask;
            *pos += 1;
            if hit {
                matched = true;
                if *pos <= target_pos && *match_end == usize::MAX {
                    *match_end = *pos;
                }
            }
            if *pos <= target_pos {
                state_at[*pos] = *state;
                if *state != 0 && *pos > *dirty_hi {
                    *dirty_hi = *pos;
                }
            }
        }
        matched
    }

    /// Width- and tier-specialized (`TAG_U8` -> `U8`, `TAG_U12` -> `U12`, `TAG_HUFF12` ->
    /// `Huff12`) prefix stepper with homomorphic fast-stepping below `min_read_pos`,
    /// `PHRASE_HAS_FIRST_BYTE_BIT` dead-phrase skipping, trusted-stream code masking (`& (N - 1)`),
    /// and `dirty_hi` zero-write elision.
    ///
    /// Tokens that finish at `pos + phrase_len <= min_read_pos` are stepped in O(1) via
    /// [`Self::step`] without writing `state_at` (no later row in the quarter reads below
    /// `min_read_pos`). If a hit occurs in such a token, `*match_end` is set to `<= min_read_pos`.
    #[inline]
    #[must_use]
    pub(crate) fn step_tokens_prefix_width<const WIDTH: u8, const N: usize>(
        &self,
        symbol_table: &SymbolTable,
        payload: &[u8],
        tokens: Range<usize>,
        (start_pos, target_pos, min_read_pos): (usize, usize, usize),
        (mut state, state_at, dirty_hi, match_end): (u32, &mut [u32], &mut usize, &mut usize),
    ) -> (usize, u32, bool) {
        let Some(nfa_masks) = self.nfa_masks.first_chunk::<N>() else {
            unreachable!("NFA table size matches dispatched power-of-two tier");
        };
        let code_mask = N - 1;
        let mut pos = start_pos;
        let mut tok_idx = tokens.start;
        let mut matched_any = false;
        while tok_idx < tokens.end && pos < target_pos {
            let (code, adv) = if WIDTH == SymbolWidth::TAG_U8 {
                (usize::from(payload[tok_idx]) & code_mask, 1)
            } else if WIDTH == SymbolWidth::TAG_U12 {
                (read_u12_token(payload, tok_idx) & code_mask, 1)
            } else {
                let (sym, blen) = symbol_table.huff_tables().decode_one(payload, tok_idx);
                (usize::from(sym) & code_mask, blen)
            };
            let mask = nfa_masks[code];
            let plen = if WIDTH == SymbolWidth::TAG_U8 {
                symbol_table.any_phrase_len_width::<true>(code)
            } else {
                symbol_table.any_phrase_len_width::<false>(code)
            };
            let new_pos = pos + plen;
            if new_pos <= min_read_pos {
                if state != 0 || (mask & PHRASE_HAS_FIRST_BYTE_BIT) != 0 {
                    let mut hit = 0u32;
                    Self::step(mask, &mut state, &mut hit);
                    if hit != 0 {
                        matched_any = true;
                        if *match_end == usize::MAX {
                            *match_end = new_pos;
                        }
                    }
                }
                if new_pos == min_read_pos {
                    state_at[new_pos] = state;
                    if state != 0 && new_pos > *dirty_hi {
                        *dirty_hi = new_pos;
                    }
                }
                pos = new_pos;
                tok_idx += adv;
                continue;
            }
            if state == 0 && (mask & PHRASE_HAS_FIRST_BYTE_BIT) == 0 {
                if *dirty_hi > pos {
                    let clear_end = new_pos.min(target_pos).min(*dirty_hi);
                    state_at[pos + 1..=clear_end].fill(0);
                }
                pos = new_pos;
                tok_idx += adv;
                continue;
            }
            matched_any |= self.step_phrase_bytes(
                symbol_table.phrase(code),
                (&mut pos, target_pos),
                (&mut state, state_at, dirty_hi, match_end),
            );
            tok_idx += adv;
        }
        (tok_idx, state, matched_any)
    }

    /// Return `true` iff the compressed symbol token range `tokens` triggers a match starting from
    /// `init_state`.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn scan_tokens(
        &self,
        symbol_table: &SymbolTable,
        payload: &[u8],
        tokens: Range<usize>,
        init_state: u32,
    ) -> bool {
        self.scan_tokens_find(symbol_table, payload, tokens, init_state)
            .is_some()
    }
}
