//! First-class compressed-domain operations: `byte_len`, `eq`, `row_eq`, `hash_row`,
//! `starts_with`, `cmp_bound`, `lt`, `gt`, `cmp_rows`, `contains`, and vectorized bitmap filters
//! (`filter_eq`, `filter_starts_with`, `filter_lt`, `filter_contains`).

use std::cmp::Ordering;
use std::ops::ControlFlow;

use fearless_simd::{Level, dispatch, prelude::*, u8x16};

use super::{
    AnchorMode, ResidualMode, VectraBlock, find_substring_pos, fnv1a_64, lcp_len, slice_contains,
};
use crate::mini_block::{MiniBlockIds, PACKED_GROUP};
use crate::radix::{
    NibbleNeedleSimd, RadixSimdRegs, decode_radix64_simd, nibble16_compressed_contains_simd,
    pack_nibble16, pack_radix64,
};
use crate::sym::{NfaFilter, SymWidth};

/// Stack buffer size for zero-allocation scalar row fallback (`256B` row + `64B` SIMD tail pad).
const STACK_ROW_CAP: usize = 320;
const STACK_ROW_MAX: usize = STACK_ROW_CAP - 64;

#[inline(always)]
fn set_bit(bitmap: &mut [u64], row_id: usize) {
    bitmap[row_id >> 6] |= 1u64 << (row_id & 63);
}

#[inline(always)]
fn set_all_bits(bitmap: &mut [u64], num_rows: usize) {
    let full_words = num_rows / 64;
    for w in bitmap.iter_mut().take(full_words) {
        *w = u64::MAX;
    }
    let rem = num_rows & 63;
    if rem > 0 {
        bitmap[full_words] = (1u64 << rem) - 1;
    }
}

impl VectraBlock {
    // ============================================================================================
    // SCALAR COMPRESSED-DOMAIN OPERATIONS
    // ============================================================================================

    /// Exact uncompressed byte length of `row_id` in strict `O(1)` time.
    #[inline(always)]
    #[must_use]
    pub fn byte_len(&self, row_id: usize) -> usize {
        self.row_lens[row_id] as usize
    }

    /// Exact equality check `row == needle` with `O(1)` length reject, 1-hop anchor prefix
    /// short-circuit, and token-level early exit.
    #[inline]
    #[must_use]
    pub fn eq(&self, row_id: usize, needle: &[u8]) -> bool {
        if self.row_lens[row_id] as usize != needle.len() {
            return false;
        }
        if needle.is_empty() {
            return true;
        }
        if self.anchor_mode == AnchorMode::WholeDict {
            return self.whole_dict_slice(row_id) == Some(needle);
        }
        let plen = if let Some(p) = self.prefix_slice(row_id) {
            if !needle.starts_with(p) {
                return false;
            }
            p.len()
        } else {
            0
        };
        let rem = &needle[plen..];
        if rem.is_empty() {
            return true;
        }
        let mode = self.row_mode(row_id);
        let ps = self.row_payload_offsets[row_id] as usize;
        let pe = self.row_payload_offsets[row_id + 1] as usize;
        let comp = &self.payload[ps..pe];

        if mode == ResidualMode::Raw as u8 {
            return comp == rem;
        }
        if mode == ResidualMode::Sym as u8 && self.sym_dict.ra_self_delimited() {
            return self.sym_early_exit_eq(comp, rem);
        }
        self.with_decoded_row(row_id, |decoded| decoded == needle)
    }

    /// Exact row-to-row equality (`WholeDict` ID compare or canonical compressed-slice compare).
    #[inline]
    #[must_use]
    pub fn row_eq(&self, id_a: usize, id_b: usize) -> bool {
        if id_a == id_b {
            return true;
        }
        if self.row_lens[id_a] != self.row_lens[id_b] {
            return false;
        }
        if self.anchor_mode == AnchorMode::WholeDict {
            return self
                .whole_ids
                .as_ref()
                .is_some_and(|m| m.get(id_a) == m.get(id_b));
        }
        let pa = self.prefix_slice(id_a).unwrap_or(&[]);
        let pb = self.prefix_slice(id_b).unwrap_or(&[]);
        if pa.len() == pb.len() && self.row_mode(id_a) == self.row_mode(id_b) && pa == pb {
            let sa = self.row_payload_offsets[id_a] as usize;
            let ea = self.row_payload_offsets[id_a + 1] as usize;
            let sb = self.row_payload_offsets[id_b] as usize;
            let eb = self.row_payload_offsets[id_b + 1] as usize;
            return self.payload[sa..ea] == self.payload[sb..eb];
        }
        self.with_decoded_row(id_a, |a| self.with_decoded_row(id_b, |b| a == b))
    }

    /// 64-bit FNV-1a hash of `row_id` (`O(1)` precomputed anchor hash in `WholeDict`).
    #[inline]
    #[must_use]
    pub fn hash_row(&self, row_id: usize) -> u64 {
        if self.anchor_mode == AnchorMode::WholeDict
            && let Some(mini) = &self.whole_ids
        {
            return self.anchor_hashes[mini.get(row_id) as usize];
        }
        self.with_decoded_row(row_id, fnv1a_64)
    }

    /// Exact prefix check `row.starts_with(prefix)` with anchor short-circuit and early exit.
    #[inline]
    #[must_use]
    pub fn starts_with(&self, row_id: usize, prefix: &[u8]) -> bool {
        if prefix.is_empty() {
            return true;
        }
        if (self.row_lens[row_id] as usize) < prefix.len() {
            return false;
        }
        if self.anchor_mode == AnchorMode::WholeDict {
            return self
                .whole_dict_slice(row_id)
                .is_some_and(|s| s.starts_with(prefix));
        }
        let pslice = self.prefix_slice(row_id).unwrap_or(&[]);
        let check = pslice.len().min(prefix.len());
        if pslice[..check] != prefix[..check] {
            return false;
        }
        if prefix.len() <= pslice.len() {
            return true;
        }
        let rem = &prefix[pslice.len()..];
        let mode = self.row_mode(row_id);
        let ps = self.row_payload_offsets[row_id] as usize;
        let pe = self.row_payload_offsets[row_id + 1] as usize;
        let comp = &self.payload[ps..pe];

        if mode == ResidualMode::Raw as u8 {
            return comp.starts_with(rem);
        }
        if mode == ResidualMode::Sym as u8 && self.sym_dict.ra_self_delimited() {
            return self.sym_early_exit_starts_with(comp, rem);
        }
        self.with_decoded_row(row_id, |decoded| decoded.starts_with(prefix))
    }

    /// Lexicographic comparison `row.cmp(bound)` with anchor short-circuit and token early exit.
    #[inline]
    #[must_use]
    pub fn cmp_bound(&self, row_id: usize, bound: &[u8]) -> Ordering {
        if self.anchor_mode == AnchorMode::WholeDict {
            return self
                .whole_dict_slice(row_id)
                .map_or(Ordering::Equal, |s| s.cmp(bound));
        }
        let pslice = self.prefix_slice(row_id).unwrap_or(&[]);
        let common = pslice.len().min(bound.len());
        let ord = pslice[..common].cmp(&bound[..common]);
        if ord != Ordering::Equal {
            return ord;
        }
        if bound.len() <= pslice.len() {
            return (self.row_lens[row_id] as usize).cmp(&bound.len());
        }
        let rem_bound = &bound[pslice.len()..];
        let mode = self.row_mode(row_id);
        let ps = self.row_payload_offsets[row_id] as usize;
        let pe = self.row_payload_offsets[row_id + 1] as usize;
        let comp = &self.payload[ps..pe];

        if mode == ResidualMode::Raw as u8 {
            return comp.cmp(rem_bound);
        }
        if mode == ResidualMode::Sym as u8 && self.sym_dict.ra_self_delimited() {
            return self.sym_early_exit_cmp(comp, rem_bound);
        }
        self.with_decoded_row(row_id, |decoded| decoded.cmp(bound))
    }

    /// Exact lexicographic less-than check `row < bound`.
    #[inline]
    #[must_use]
    pub fn lt(&self, row_id: usize, bound: &[u8]) -> bool {
        self.cmp_bound(row_id, bound) == Ordering::Less
    }

    /// Exact lexicographic greater-than check `row > bound`.
    #[inline]
    #[must_use]
    pub fn gt(&self, row_id: usize, bound: &[u8]) -> bool {
        self.cmp_bound(row_id, bound) == Ordering::Greater
    }

    /// Exact lexicographic comparison between two rows in this block.
    #[inline]
    #[must_use]
    pub fn cmp_rows(&self, id_a: usize, id_b: usize) -> Ordering {
        if id_a == id_b {
            return Ordering::Equal;
        }
        if self.anchor_mode == AnchorMode::WholeDict
            && let Some(mini) = &self.whole_ids
        {
            let ia = mini.get(id_a) as usize;
            let ib = mini.get(id_b) as usize;
            if ia == ib {
                return Ordering::Equal;
            }
            let sa = &self.anchor_data
                [self.anchor_offsets[ia] as usize..self.anchor_offsets[ia + 1] as usize];
            let sb = &self.anchor_data
                [self.anchor_offsets[ib] as usize..self.anchor_offsets[ib + 1] as usize];
            return sa.cmp(sb);
        }
        self.with_decoded_row(id_a, |a| self.with_decoded_row(id_b, |b| a.cmp(b)))
    }

    /// Exact single-row substring check `row.contains(needle)`.
    #[inline]
    #[must_use]
    pub fn contains(&self, row_id: usize, needle: &[u8]) -> bool {
        if needle.is_empty() {
            return true;
        }
        if (self.row_lens[row_id] as usize) < needle.len() {
            return false;
        }
        if self.anchor_mode == AnchorMode::WholeDict {
            return self
                .whole_dict_slice(row_id)
                .is_some_and(|s| slice_contains(s, needle));
        }
        self.with_decoded_row(row_id, |decoded| slice_contains(decoded, needle))
    }

    // ============================================================================================
    // VECTORIZED COMPRESSED-DOMAIN BITMAP FILTERS
    // ============================================================================================

    /// Vectorized compressed-domain equality filter (`row == needle`) writing 64-bit mask words.
    pub fn filter_eq(&self, needle: &[u8], out_bitmap: &mut Vec<u64>) {
        let n_words = self.num_rows.div_ceil(64);
        out_bitmap.clear();
        out_bitmap.resize(n_words, 0);
        if self.num_rows == 0 {
            return;
        }
        if self.anchor_mode == AnchorMode::WholeDict {
            if let Some(mini) = &self.whole_ids {
                let distinct = self.anchor_offsets.len() - 1;
                let mut target_id = None;
                for i in 0..distinct {
                    let s = self.anchor_offsets[i] as usize;
                    let e = self.anchor_offsets[i + 1] as usize;
                    if &self.anchor_data[s..e] == needle {
                        target_id = Some(i as u32);
                        break;
                    }
                }
                let Some(tid) = target_id else {
                    return;
                };
                if mini.bit_width() == 8 {
                    let t8 = tid as u8;
                    dispatch!(Level::new(), simd => {
                        let vt = u8x16::splat(simd, t8);
                        for (g, &c) in mini.group_consts().iter().enumerate() {
                            let count = (self.num_rows - g * 64).min(64);
                            if c != PACKED_GROUP {
                                if c == tid {
                                    out_bitmap[g] = if count == 64 { u64::MAX } else { (1u64 << count) - 1 };
                                }
                            } else if count == 64 {
                                let d = mini.packed_u8_group(g, 64);
                                let m0 = u64::from(u8x16::from_slice(simd, &d[0..16]).simd_eq(vt).to_bitmask() as u16);
                                let m1 = u64::from(u8x16::from_slice(simd, &d[16..32]).simd_eq(vt).to_bitmask() as u16);
                                let m2 = u64::from(u8x16::from_slice(simd, &d[32..48]).simd_eq(vt).to_bitmask() as u16);
                                let m3 = u64::from(u8x16::from_slice(simd, &d[48..64]).simd_eq(vt).to_bitmask() as u16);
                                out_bitmap[g] = m0 | (m1 << 16) | (m2 << 32) | (m3 << 48);
                            } else {
                                let d = mini.packed_u8_group(g, count);
                                let mut bits = 0u64;
                                for (lane, &b) in d.iter().enumerate() {
                                    if b == t8 {
                                        bits |= 1u64 << lane;
                                    }
                                }
                                out_bitmap[g] = bits;
                            }
                        }
                    });
                    return;
                }
                let mut grp_ids = [0u32; 64];
                for (g, &c) in mini.group_consts().iter().enumerate() {
                    let count = (self.num_rows - g * 64).min(64);
                    if c != PACKED_GROUP {
                        if c == tid {
                            out_bitmap[g] = if count == 64 {
                                u64::MAX
                            } else {
                                (1u64 << count) - 1
                            };
                        }
                    } else {
                        mini.unpack_group(g, count, &mut grp_ids);
                        let mut bits = 0u64;
                        for (lane, &id) in grp_ids.iter().take(count).enumerate() {
                            if id == tid {
                                bits |= 1u64 << lane;
                            }
                        }
                        out_bitmap[g] = bits;
                    }
                }
            }
            return;
        }

        // Direct Radix compressed-domain equality (pre-pack needle once and compare packed bytes).
        let nlen = needle.len() as u32;
        if self.anchor_mode == AnchorMode::Direct && self.sym_dict.n_syms == 0 && !needle.is_empty()
        {
            let mut packed_skel = Vec::new();
            let skel_ok = self.radix.skeleton.active
                && self.radix.skeleton.matches(needle, &self.radix.inv16);
            if skel_ok {
                self.radix
                    .skeleton
                    .encode(needle, &self.radix.inv16, &mut packed_skel);
            }
            let mut packed_nib = Vec::new();
            let nib_ok = self.radix.has_alpha16
                && needle
                    .iter()
                    .all(|&b| self.radix.inv16[usize::from(b)] != 255);
            if nib_ok {
                pack_nibble16(needle, &self.radix.inv16, &mut packed_nib);
            }
            let mut packed_r64 = Vec::new();
            let r64_ok = self.radix.has_alpha64
                && needle
                    .iter()
                    .all(|&b| self.radix.inv64[usize::from(b)] != 255);
            if r64_ok {
                pack_radix64(needle, &self.radix.inv64, &mut packed_r64);
            }
            for r in 0..self.num_rows {
                if self.row_lens[r] != nlen {
                    continue;
                }
                let ps = self.row_payload_offsets[r] as usize;
                let pe = self.row_payload_offsets[r + 1] as usize;
                let comp = &self.payload[ps..pe];
                let m = self.row_mode(r);
                let hit = if m == ResidualMode::SkeletonNibble16 as u8 {
                    skel_ok && comp == packed_skel.as_slice()
                } else if m == ResidualMode::Nibble16 as u8 {
                    nib_ok && comp == packed_nib.as_slice()
                } else if m == ResidualMode::Radix64 as u8 {
                    r64_ok && comp == packed_r64.as_slice()
                } else {
                    comp == needle
                };
                if hit {
                    set_bit(out_bitmap, r);
                }
            }
            return;
        }

        for r in 0..self.num_rows {
            if self.row_lens[r] == nlen && self.eq(r, needle) {
                set_bit(out_bitmap, r);
            }
        }
    }

    /// Vectorized compressed-domain prefix filter (`row.starts_with(prefix)`).
    pub fn filter_starts_with(&self, prefix: &[u8], out_bitmap: &mut Vec<u64>) {
        let n_words = self.num_rows.div_ceil(64);
        out_bitmap.clear();
        out_bitmap.resize(n_words, 0);
        if self.num_rows == 0 {
            return;
        }
        if prefix.is_empty() {
            set_all_bits(out_bitmap, self.num_rows);
            return;
        }
        if self.anchor_mode == AnchorMode::WholeDict {
            if let Some(mini) = &self.whole_ids {
                self.broadcast_whole_dict_hits(mini, out_bitmap, |s| s.starts_with(prefix));
            }
            return;
        }
        if self.anchor_mode == AnchorMode::MinedPrefix {
            let n_anc = self.anchor_offsets.len() - 1;
            let mut anc_state = vec![0u8; n_anc];
            for (i, slot) in anc_state.iter_mut().enumerate() {
                let p = &self.anchor_data
                    [self.anchor_offsets[i] as usize..self.anchor_offsets[i + 1] as usize];
                let c = p.len().min(prefix.len());
                *slot = if p[..c] != prefix[..c] {
                    0
                } else if prefix.len() <= p.len() {
                    1
                } else {
                    2
                };
            }
            for r in 0..self.num_rows {
                let aid = self.row_anchor_id[r];
                if aid != u8::MAX {
                    match anc_state[usize::from(aid)] {
                        0 => continue,
                        1 => {
                            set_bit(out_bitmap, r);
                            continue;
                        }
                        _ => {}
                    }
                }
                if self.starts_with(r, prefix) {
                    set_bit(out_bitmap, r);
                }
            }
            return;
        }
        if self.anchor_mode == AnchorMode::Stride8Prefix {
            let n_anc = self.anchor_offsets.len() - 1;
            for g in 0..n_anc {
                let anchor = &self.anchor_data
                    [self.anchor_offsets[g] as usize..self.anchor_offsets[g + 1] as usize];
                let anc_lcp = lcp_len(anchor, prefix);
                let base = g * 8;
                let end = (base + 8).min(self.num_rows);
                for r in base..end {
                    let plen = usize::from(self.row_prefix_len[r]);
                    if anc_lcp >= prefix.len() && plen >= prefix.len() {
                        set_bit(out_bitmap, r);
                    } else if anc_lcp < plen && anc_lcp < prefix.len() {
                        continue;
                    } else if self.starts_with(r, prefix) {
                        set_bit(out_bitmap, r);
                    }
                }
            }
            return;
        }
        // Direct Pure-Radix fast prefix check (direct nibble/6-bit compare).
        if self.anchor_mode == AnchorMode::Direct && self.sym_dict.n_syms == 0 {
            let plen = prefix.len();
            let b0 = prefix[0];
            let nib0 = self.radix.inv16[usize::from(b0)];
            let r64_0 = self.radix.inv64[usize::from(b0)];
            let mut nib_pref = Vec::new();
            let nib_ok = self.radix.has_alpha16
                && prefix
                    .iter()
                    .all(|&b| self.radix.inv16[usize::from(b)] != 255);
            if nib_ok {
                pack_nibble16(prefix, &self.radix.inv16, &mut nib_pref);
            }
            let skel_first_ok = self.radix.skeleton.active
                && plen <= usize::from(self.radix.skeleton.total_len)
                && (0..plen).all(|pos| {
                    if ((self.radix.skeleton.const_mask >> pos) & 1) != 0 {
                        self.radix.skeleton.template_bytes[pos] == prefix[pos]
                    } else {
                        self.radix.inv16[usize::from(prefix[pos])] != 255
                    }
                });
            let mut row_buf = [0u8; 128];
            dispatch!(Level::new(), simd => {
                let regs = RadixSimdRegs::load(simd, &self.radix);
                for r in 0..self.num_rows {
                    let rlen = self.row_lens[r] as usize;
                    if rlen < plen {
                        continue;
                    }
                    let ps = self.row_payload_offsets[r] as usize;
                    let pe = self.row_payload_offsets[r + 1] as usize;
                    let comp = &self.payload[ps..pe];
                    let m = self.row_mode(r);
                    if m == ResidualMode::Nibble16 as u8 {
                        if !nib_ok || (comp[0] & 0x0F) != nib0 {
                            continue;
                        }
                        let full_bytes = plen / 2;
                        if comp[..full_bytes] == nib_pref[..full_bytes]
                            && (plen & 1 == 0
                                || (comp[full_bytes] & 0x0F) == (nib_pref[full_bytes] & 0x0F))
                        {
                            set_bit(out_bitmap, r);
                        }
                    } else if m == ResidualMode::SkeletonNibble16 as u8 {
                        if !skel_first_ok {
                            continue;
                        }
                        if (self.radix.skeleton.const_mask & 1) == 0 && (comp[0] & 0x0F) != nib0 {
                            continue;
                        }
                        self.radix.skeleton.decode_simd(
                            simd,
                            comp,
                            regs.nib_lut,
                            regs.mask_lo,
                            &self.radix.alpha16,
                            &mut row_buf,
                        );
                        if row_buf[..plen] == *prefix {
                            set_bit(out_bitmap, r);
                        }
                    } else if m == ResidualMode::Radix64 as u8 {
                        if r64_0 == 255 || (comp[0] & 0x3F) != r64_0 {
                            continue;
                        }
                        if rlen <= 96 {
                            decode_radix64_simd(
                                simd,
                                &self.payload[ps..],
                                pe - ps,
                                rlen,
                                regs.r64_lo,
                                regs.r64_hi,
                                &self.radix.alpha64,
                                &mut row_buf,
                            );
                            if row_buf[..plen] == *prefix {
                                set_bit(out_bitmap, r);
                            }
                        } else if self.starts_with(r, prefix) {
                            set_bit(out_bitmap, r);
                        }
                    } else if comp.starts_with(prefix) {
                        set_bit(out_bitmap, r);
                    }
                }
            });
            return;
        }
        // Direct Sym8 / Sym12 / Sym16 O(1) first-token state-table fast path.
        if self.anchor_mode == AnchorMode::Direct
            && self.sym_dict.n_syms > 0
            && self.sym_dict.ra_self_delimited()
        {
            let st_tbl = self.sym_dict.build_prefix_state_table(prefix);
            let plen = prefix.len() as u32;
            for r in 0..self.num_rows {
                if self.row_lens[r] < plen {
                    continue;
                }
                if self.row_mode(r) == ResidualMode::Sym as u8 {
                    let sym0 = self.first_sym_code(self.row_payload_offsets[r] as usize);
                    match st_tbl[sym0] {
                        0 => continue,
                        1 => {
                            set_bit(out_bitmap, r);
                            continue;
                        }
                        _ => {}
                    }
                }
                if self.starts_with(r, prefix) {
                    set_bit(out_bitmap, r);
                }
            }
            return;
        }
        for r in 0..self.num_rows {
            if self.starts_with(r, prefix) {
                set_bit(out_bitmap, r);
            }
        }
    }

    /// Vectorized compressed-domain range filter (`row < bound`).
    pub fn filter_lt(&self, bound: &[u8], out_bitmap: &mut Vec<u64>) {
        let n_words = self.num_rows.div_ceil(64);
        out_bitmap.clear();
        out_bitmap.resize(n_words, 0);
        if self.num_rows == 0 || bound.is_empty() {
            return;
        }
        if self.anchor_mode == AnchorMode::WholeDict {
            if let Some(mini) = &self.whole_ids {
                self.broadcast_whole_dict_hits(mini, out_bitmap, |s| s < bound);
            }
            return;
        }
        // Direct Pure-Radix: compare first byte in O(1) directly from packed bits.
        if self.anchor_mode == AnchorMode::Direct && self.sym_dict.n_syms == 0 {
            let b0 = bound[0];
            let mut row_buf = [0u8; 128];
            dispatch!(Level::new(), simd => {
                let regs = RadixSimdRegs::load(simd, &self.radix);
                for r in 0..self.num_rows {
                    let rlen = self.row_lens[r] as usize;
                    if rlen == 0 {
                        set_bit(out_bitmap, r);
                        continue;
                    }
                    let ps = self.row_payload_offsets[r] as usize;
                    let pe = self.row_payload_offsets[r + 1] as usize;
                    let comp = &self.payload[ps..pe];
                    let m = self.row_mode(r);
                    let first_byte = if m == ResidualMode::Nibble16 as u8 {
                        self.radix.alpha16[usize::from(comp[0] & 0x0F)]
                    } else if m == ResidualMode::SkeletonNibble16 as u8 {
                        if (self.radix.skeleton.const_mask & 1) != 0 {
                            self.radix.skeleton.template_bytes[0]
                        } else {
                            self.radix.alpha16[usize::from(comp[0] & 0x0F)]
                        }
                    } else if m == ResidualMode::Radix64 as u8 {
                        self.radix.alpha64[usize::from(comp[0] & 0x3F)]
                    } else {
                        comp[0]
                    };
                    if first_byte < b0 {
                        set_bit(out_bitmap, r);
                    } else if first_byte == b0 {
                        if rlen <= 96 {
                            self.decode_row_into(simd, r, &mut row_buf, rlen, regs);
                            if &row_buf[..rlen] < bound {
                                set_bit(out_bitmap, r);
                            }
                        } else if self.lt(r, bound) {
                            set_bit(out_bitmap, r);
                        }
                    }
                }
            });
            return;
        }
        // Direct Sym8 / Sym12 / Sym16 O(1) first-token state-table fast path.
        if self.anchor_mode == AnchorMode::Direct
            && self.sym_dict.n_syms > 0
            && self.sym_dict.ra_self_delimited()
        {
            let st_tbl = self.sym_dict.build_lt_state_table(bound);
            for r in 0..self.num_rows {
                if self.row_lens[r] == 0 {
                    set_bit(out_bitmap, r);
                    continue;
                }
                if self.row_mode(r) == ResidualMode::Sym as u8 {
                    let sym0 = self.first_sym_code(self.row_payload_offsets[r] as usize);
                    match st_tbl[sym0] {
                        0 => continue,
                        1 => {
                            set_bit(out_bitmap, r);
                            continue;
                        }
                        _ => {}
                    }
                }
                if self.lt(r, bound) {
                    set_bit(out_bitmap, r);
                }
            }
            return;
        }
        for r in 0..self.num_rows {
            if self.lt(r, bound) {
                set_bit(out_bitmap, r);
            }
        }
    }

    /// Vectorized exact compressed-domain `CONTAINS(needle)` filter:
    /// - `WholeDict`: anchor table pre-scan + 64-row mini-block broadcast.
    /// - `SymDict`: homomorphic compressed-symbol Shift-And NFA (`NfaFilter`) with 64-row
    ///   super-block monotonic skipping.
    /// - `Nibble16` / `SkeletonNibble16`: direct compressed-nibble SIMD search.
    /// - 100% exact (zero false positives, zero false negatives, arbitrary needle).
    pub fn filter_contains(&self, needle: &[u8], out_bitmap: &mut Vec<u64>) {
        let n_words = self.num_rows.div_ceil(64);
        out_bitmap.clear();
        out_bitmap.resize(n_words, 0);
        if self.num_rows == 0 {
            return;
        }
        if needle.is_empty() {
            set_all_bits(out_bitmap, self.num_rows);
            return;
        }

        // Level 1: WholeDict -> scan anchor table once and broadcast.
        if self.anchor_mode == AnchorMode::WholeDict {
            if let Some(mini) = &self.whole_ids {
                self.broadcast_whole_dict_hits(mini, out_bitmap, |s| slice_contains(s, needle));
            }
            return;
        }

        // Ablation fallback: decode-and-scan.
        if !self.config.ablations.enable_compressed_queries {
            let mut full = Vec::new();
            let mut offs = Vec::new();
            self.decode_all(&mut full, &mut offs);
            for r in 0..self.num_rows {
                if slice_contains(&full[offs[r] as usize..offs[r + 1] as usize], needle) {
                    set_bit(out_bitmap, r);
                }
            }
            return;
        }

        // Build Homomorphic Compressed-Symbol Shift-And NFA once per query (< 5 us).
        let nfa: Option<NfaFilter> = if self.sym_dict.n_syms > 0 {
            Some(self.sym_dict.build_nfa_filter(needle))
        } else {
            None
        };

        // Level 1b: 64-row super-block monotonic NFA skipping for Direct + Uniform Sym.
        if self.anchor_mode == AnchorMode::Direct
            && self.uniform_mode == Some(ResidualMode::Sym)
            && let Some(f) = &nfa
            && self.filter_contains_direct_sym(f, needle, out_bitmap)
        {
            return;
        }

        // Pre-scan MinedPrefix / Stride8Prefix anchors once.
        let pat = &needle[needle.len().saturating_sub(16)..];
        let n_anc = self.anchor_offsets.len().saturating_sub(1);
        let mut anc_state = Vec::new();
        let mut anc_match_end = Vec::new();
        let mut anc_pat_end = Vec::new();
        if matches!(
            self.anchor_mode,
            AnchorMode::MinedPrefix | AnchorMode::Stride8Prefix
        ) {
            anc_state.reserve(n_anc);
            anc_match_end.reserve(n_anc);
            anc_pat_end.reserve(n_anc);
            for i in 0..n_anc {
                let s = &self.anchor_data
                    [self.anchor_offsets[i] as usize..self.anchor_offsets[i + 1] as usize];
                anc_state.push(nfa.as_ref().map_or(0, |f| f.eval_tail_state(s)));
                let me = find_substring_pos(s, needle).map_or(usize::MAX, |p| p + needle.len());
                anc_match_end.push(me);
                let pe = if pat.len() == needle.len() {
                    me
                } else {
                    find_substring_pos(s, pat).map_or(usize::MAX, |p| p + pat.len())
                };
                anc_pat_end.push(pe);
            }
        }

        let nib16_possible = self.radix.has_alpha16
            && needle
                .iter()
                .all(|&b| self.radix.inv16[usize::from(b)] != 255);
        let skel_has_delim_in_needle = self.radix.skeleton.active
            && needle
                .iter()
                .any(|&b| self.radix.skeleton.has_const_byte(b));
        let skel_possible = self.radix.skeleton.active
            && needle.iter().all(|&b| {
                self.radix.inv16[usize::from(b)] != 255 || self.radix.skeleton.has_const_byte(b)
            });
        let r64_possible = self.radix.has_alpha64
            && needle
                .iter()
                .all(|&b| self.radix.inv64[usize::from(b)] != 255);

        let nlen = needle.len();
        let mut row_buf = vec![0u8; 512];

        // Hoist `dispatch!` once outside the row loop.
        dispatch!(Level::new(), simd => {
            let regs = RadixSimdRegs::load(simd, &self.radix);
            let nib_pat = NibbleNeedleSimd::prepare(simd, needle, &self.radix.inv16, nib16_possible);
            let v_nb0 = u8x16::splat(simd, needle[0]);
            let v_nb_last = u8x16::splat(simd, needle[nlen - 1]);

            for r in 0..self.num_rows {
                let rlen = self.row_lens[r] as usize;
                if rlen < nlen {
                    continue;
                }
                let mut init_st = 0u32;
                let mut prefix_has_pat = false;

                match self.anchor_mode {
                    AnchorMode::MinedPrefix => {
                        let aid = self.row_anchor_id[r];
                        if aid != u8::MAX {
                            let ai = usize::from(aid);
                            let plen = usize::from(self.row_prefix_len[r]);
                            if anc_match_end[ai] <= plen {
                                set_bit(out_bitmap, r);
                                continue;
                            }
                            prefix_has_pat = anc_pat_end[ai] <= plen;
                            init_st = anc_state[ai];
                        }
                    }
                    AnchorMode::Stride8Prefix => {
                        let ai = r >> 3;
                        let plen = usize::from(self.row_prefix_len[r]);
                        if anc_match_end[ai] <= plen {
                            set_bit(out_bitmap, r);
                            continue;
                        }
                        prefix_has_pat = anc_pat_end[ai] <= plen;
                        if plen > 0 && !prefix_has_pat {
                            let a_off = self.anchor_offsets[ai] as usize;
                            let a_full_len = (self.anchor_offsets[ai + 1] as usize) - a_off;
                            if plen == a_full_len {
                                init_st = anc_state[ai];
                            } else if let Some(f) = &nfa {
                                init_st = f.eval_tail_state(&self.anchor_data[a_off..a_off + plen]);
                            }
                        }
                    }
                    AnchorMode::WholeDict | AnchorMode::Direct => {}
                }

                let mode = self.row_mode(r);
                let ps = self.row_payload_offsets[r] as usize;
                let pe = self.row_payload_offsets[r + 1] as usize;
                let comp = &self.payload[ps..pe];

                match mode {
                    m if m == ResidualMode::Empty as u8 => continue,
                    m if m == ResidualMode::Nibble16 as u8 && self.anchor_mode == AnchorMode::Direct => {
                        if nib16_possible
                            && nibble16_compressed_contains_simd(
                                simd, comp, rlen, needle, &self.radix.inv16, nib_pat,
                            )
                        {
                            set_bit(out_bitmap, r);
                        }
                        continue;
                    }
                    m if m == ResidualMode::SkeletonNibble16 as u8 && self.anchor_mode == AnchorMode::Direct => {
                        if !skel_possible {
                            continue;
                        }
                        if !skel_has_delim_in_needle
                            && nib16_possible
                            && !nibble16_compressed_contains_simd(
                                simd,
                                comp,
                                usize::from(self.radix.skeleton.var_len),
                                needle,
                                &self.radix.inv16,
                                nib_pat,
                            )
                        {
                            continue;
                        }
                    }
                    m if m == ResidualMode::Radix64 as u8 && self.anchor_mode == AnchorMode::Direct => {
                        if !r64_possible {
                            continue;
                        }
                        if rlen <= 32 {
                            decode_radix64_simd(
                                simd,
                                &self.payload[ps..],
                                pe - ps,
                                rlen,
                                regs.r64_lo,
                                regs.r64_hi,
                                &self.radix.alpha64,
                                &mut row_buf,
                            );
                            let v0 = u8x16::from_slice(simd, &row_buf[0..16]);
                            let v1 = u8x16::from_slice(simd, &row_buf[16..32]);
                            if (v0.simd_eq(v_nb0) | v1.simd_eq(v_nb0)).to_bitmask() == 0 {
                                continue;
                            }
                            if nlen >= 2
                                && (v0.simd_eq(v_nb_last) | v1.simd_eq(v_nb_last)).to_bitmask() == 0
                            {
                                continue;
                            }
                            if slice_contains(&row_buf[..rlen], needle) {
                                set_bit(out_bitmap, r);
                            }
                            continue;
                        }
                    }
                    m if m == ResidualMode::Raw as u8 && self.anchor_mode == AnchorMode::Direct => {
                        if slice_contains(comp, needle) {
                            set_bit(out_bitmap, r);
                        }
                        continue;
                    }
                    m if m == ResidualMode::Sym as u8 => {
                        if !prefix_has_pat
                            && let Some(f) = &nfa
                            && let Some(matched) = self.nfa_scan_row(f, comp, init_st)
                        {
                            if !matched {
                                continue;
                            }
                            if f.is_exact() {
                                set_bit(out_bitmap, r);
                                continue;
                            }
                        }
                    }
                    _ => {}
                }

                if row_buf.len() < rlen + 64 {
                    row_buf.resize(rlen + 64, 0);
                }
                self.decode_row_into(simd, r, &mut row_buf, rlen, regs);
                if slice_contains(&row_buf[..rlen], needle) {
                    set_bit(out_bitmap, r);
                }
            }
        });
    }

    // ============================================================================================
    // INTERNAL QUERY HELPERS
    // ============================================================================================

    #[inline(always)]
    fn whole_dict_slice(&self, row_id: usize) -> Option<&[u8]> {
        let mini = self.whole_ids.as_ref()?;
        let id = mini.get(row_id) as usize;
        let s = self.anchor_offsets[id] as usize;
        let e = self.anchor_offsets[id + 1] as usize;
        Some(&self.anchor_data[s..e])
    }

    /// Decode `row_id` into a stack buffer for rows `<= 256B` (zero heap allocation), falling
    /// back to a `Vec` only for long rows.
    #[inline]
    fn with_decoded_row<R>(&self, row_id: usize, f: impl FnOnce(&[u8]) -> R) -> R {
        let rlen = self.row_lens[row_id] as usize;
        if rlen <= STACK_ROW_MAX {
            let mut stack = [0u8; STACK_ROW_CAP];
            let len = self.decode_row_into_slice(row_id, &mut stack);
            f(&stack[..len])
        } else {
            let mut heap = Vec::with_capacity(rlen + 64);
            self.decode_row(row_id, &mut heap);
            f(&heap)
        }
    }

    /// Evaluate `pred` once per distinct `WholeDict` anchor and broadcast to all 64-row groups.
    fn broadcast_whole_dict_hits(
        &self,
        mini: &MiniBlockIds,
        out_bitmap: &mut [u64],
        mut pred: impl FnMut(&[u8]) -> bool,
    ) {
        let distinct = self.anchor_offsets.len() - 1;
        let mut hit = vec![false; distinct];
        for (i, slot) in hit.iter_mut().enumerate() {
            let s = self.anchor_offsets[i] as usize;
            let e = self.anchor_offsets[i + 1] as usize;
            *slot = pred(&self.anchor_data[s..e]);
        }
        let mut grp_ids = [0u32; 64];
        for (g, &c) in mini.group_consts().iter().enumerate() {
            let count = (self.num_rows - g * 64).min(64);
            if c != PACKED_GROUP {
                if hit[c as usize] {
                    out_bitmap[g] = if count == 64 {
                        u64::MAX
                    } else {
                        (1u64 << count) - 1
                    };
                }
            } else {
                mini.unpack_group(g, count, &mut grp_ids);
                let mut bits = 0u64;
                for (lane, &id) in grp_ids.iter().take(count).enumerate() {
                    if hit[id as usize] {
                        bits |= 1u64 << lane;
                    }
                }
                out_bitmap[g] = bits;
            }
        }
    }

    #[inline(always)]
    fn first_sym_code(&self, ps: usize) -> usize {
        let mask = self.sym_dict.cap_mask;
        match self.sym_dict.width {
            SymWidth::U8 => usize::from(self.payload[ps]),
            SymWidth::BitPacked { bit_width: 12 } => {
                (usize::from(self.payload[ps]) | ((usize::from(self.payload[ps + 1]) & 0x0F) << 8))
                    & mask
            }
            SymWidth::U16 | SymWidth::BitPacked { .. } => {
                (u16::from_le_bytes([self.payload[ps], self.payload[ps + 1]]) as usize) & mask
            }
        }
    }

    #[inline(always)]
    fn nfa_scan_row(&self, f: &NfaFilter, comp: &[u8], init_st: u32) -> Option<bool> {
        match self.sym_dict.width {
            SymWidth::U8 => Some(f.scan_u8(comp, init_st)),
            SymWidth::U16 => Some(f.scan_u16(comp, init_st)),
            SymWidth::BitPacked { bit_width: 12 } => Some(f.scan_u12(comp, init_st)),
            SymWidth::BitPacked { .. } => None,
        }
    }

    /// 64-row super-block monotonic NFA fast path for Direct + Uniform `Sym` (`U8`/`U16`/`U12`).
    /// Returns `true` if handled.
    fn filter_contains_direct_sym(
        &self,
        f: &NfaFilter,
        needle: &[u8],
        out_bitmap: &mut [u64],
    ) -> bool {
        let nlen = needle.len();
        let n_words = out_bitmap.len();
        let mut row_buf = vec![0u8; 512];
        match self.sym_dict.width {
            SymWidth::U8 | SymWidth::U16 => {
                let is_u8 = self.sym_dict.width == SymWidth::U8;
                for (g, out_w) in out_bitmap.iter_mut().enumerate().take(n_words) {
                    let gs = g * 64;
                    let ge = (gs + 64).min(self.num_rows);
                    let ps_g = self.row_payload_offsets[gs] as usize;
                    let pe_g = self.row_payload_offsets[ge] as usize;
                    if ps_g == pe_g {
                        continue;
                    }
                    let super_hit = if is_u8 {
                        f.scan_u8_super(&self.payload[ps_g..pe_g])
                    } else {
                        f.scan_u16(&self.payload[ps_g..pe_g], 0)
                    };
                    if !super_hit {
                        continue;
                    }
                    let mut bits = 0u64;
                    for r in gs..ge {
                        let rlen = self.row_lens[r] as usize;
                        if rlen < nlen {
                            continue;
                        }
                        let ps = self.row_payload_offsets[r] as usize;
                        let pe = self.row_payload_offsets[r + 1] as usize;
                        let row_hit = if is_u8 {
                            f.scan_u8(&self.payload[ps..pe], 0)
                        } else {
                            f.scan_u16(&self.payload[ps..pe], 0)
                        };
                        if !row_hit {
                            continue;
                        }
                        if f.is_exact() {
                            bits |= 1u64 << (r - gs);
                        } else {
                            if row_buf.len() < rlen + 64 {
                                row_buf.resize(rlen + 64, 0);
                            }
                            let len = self.sym_dict.decode_ra_slice(
                                &self.payload[ps..pe],
                                rlen,
                                &mut row_buf,
                            );
                            if slice_contains(&row_buf[..len], needle) {
                                bits |= 1u64 << (r - gs);
                            }
                        }
                    }
                    *out_w = bits;
                }
                true
            }
            SymWidth::BitPacked { bit_width: 12 } => {
                for r in 0..self.num_rows {
                    let rlen = self.row_lens[r] as usize;
                    if rlen < nlen {
                        continue;
                    }
                    let ps = self.row_payload_offsets[r] as usize;
                    let pe = self.row_payload_offsets[r + 1] as usize;
                    if !f.scan_u12(&self.payload[ps..pe], 0) {
                        continue;
                    }
                    if f.is_exact() {
                        set_bit(out_bitmap, r);
                    } else {
                        if row_buf.len() < rlen + 64 {
                            row_buf.resize(rlen + 64, 0);
                        }
                        let len = self.sym_dict.decode_ra_slice(
                            &self.payload[ps..pe],
                            rlen,
                            &mut row_buf,
                        );
                        if slice_contains(&row_buf[..len], needle) {
                            set_bit(out_bitmap, r);
                        }
                    }
                }
                true
            }
            SymWidth::BitPacked { .. } => false,
        }
    }

    /// Iterate over decoded phrase slices in a self-delimited `Sym` payload (`U8`/`U16`/`U12`)
    /// with zero allocations and early exit via `ControlFlow`.
    #[inline(always)]
    fn try_for_each_sym_phrase<T>(
        &self,
        comp: &[u8],
        mut f: impl FnMut(&[u8]) -> ControlFlow<T>,
    ) -> ControlFlow<T> {
        let mask = self.sym_dict.cap_mask;
        match self.sym_dict.width {
            SymWidth::U8 => {
                for &c in comp {
                    f(self.sym_dict.phrase(usize::from(c)))?;
                }
            }
            SymWidth::U16 => {
                for pair in comp.as_chunks::<2>().0 {
                    let idx = (usize::from(u16::from_le_bytes(*pair))) & mask;
                    f(self.sym_dict.phrase(idx))?;
                }
            }
            SymWidth::BitPacked { bit_width: 12 } => {
                let (triples, rem) = comp.as_chunks::<3>();
                for ch in triples {
                    let b0 = usize::from(ch[0]);
                    let b1 = usize::from(ch[1]);
                    let b2 = usize::from(ch[2]);
                    let c0 = (b0 | ((b1 & 0x0F) << 8)) & mask;
                    let c1 = ((b1 >> 4) | (b2 << 4)) & mask;
                    f(self.sym_dict.phrase(c0))?;
                    f(self.sym_dict.phrase(c1))?;
                }
                if rem.len() == 2 {
                    let c0 = (usize::from(rem[0]) | ((usize::from(rem[1]) & 0x0F) << 8)) & mask;
                    f(self.sym_dict.phrase(c0))?;
                }
            }
            SymWidth::BitPacked { .. } => {}
        }
        ControlFlow::Continue(())
    }

    #[inline]
    fn sym_early_exit_eq(&self, comp: &[u8], target: &[u8]) -> bool {
        let mut tpos = 0usize;
        let flow = self.try_for_each_sym_phrase(comp, |phrase| {
            let len = phrase.len();
            if tpos + len > target.len() || phrase != &target[tpos..tpos + len] {
                return ControlFlow::Break(false);
            }
            tpos += len;
            ControlFlow::Continue(())
        });
        match flow {
            ControlFlow::Break(res) => res,
            ControlFlow::Continue(()) => tpos == target.len(),
        }
    }

    #[inline]
    fn sym_early_exit_starts_with(&self, comp: &[u8], prefix: &[u8]) -> bool {
        let mut tpos = 0usize;
        let flow = self.try_for_each_sym_phrase(comp, |phrase| {
            let cmp_len = phrase.len().min(prefix.len() - tpos);
            if phrase[..cmp_len] != prefix[tpos..tpos + cmp_len] {
                return ControlFlow::Break(false);
            }
            tpos += cmp_len;
            if tpos >= prefix.len() {
                return ControlFlow::Break(true);
            }
            ControlFlow::Continue(())
        });
        match flow {
            ControlFlow::Break(res) => res,
            ControlFlow::Continue(()) => tpos >= prefix.len(),
        }
    }

    #[inline]
    fn sym_early_exit_cmp(&self, comp: &[u8], bound: &[u8]) -> Ordering {
        let mut tpos = 0usize;
        let flow = self.try_for_each_sym_phrase(comp, |phrase| {
            let rem = bound.len().saturating_sub(tpos);
            let cmp_len = phrase.len().min(rem);
            let ord = phrase[..cmp_len].cmp(&bound[tpos..tpos + cmp_len]);
            if ord != Ordering::Equal {
                return ControlFlow::Break(ord);
            }
            tpos += phrase.len();
            if tpos > bound.len() {
                return ControlFlow::Break(Ordering::Greater);
            }
            ControlFlow::Continue(())
        });
        match flow {
            ControlFlow::Break(ord) => ord,
            ControlFlow::Continue(()) => tpos.cmp(&bound.len()),
        }
    }
}
