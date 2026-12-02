//! Block-level sequential batch decoding and strict `O(1)` (`<= 1` hop) random access.
//!
//! Submodules:
//! - [`whole_dict`]: 4-quarter SIMD `WholeDict` decoder (writes output bytes and row offsets in
//!   one pass).
//! - [`framed`]: 4-quarter ILP decoders for `Direct`, `Stride8Prefix`, and `PrefixDict` blocks
//!   across all residual codecs, including L1-batched two-pass `Prefix + Sym`.

mod framed;
mod whole_dict;

use fearless_simd::{Level, dispatch};

use super::{BlockData, FrseBlock, PrefixFrame, ResidualData};
use crate::codecs::radix::{
    NibbleSimdRegs, Radix64SimdRegs, decode_nibble16_simd, decode_radix64_simd,
};

#[inline(always)]
pub(super) fn split_quarters<T>(
    slice: &mut [T],
    o1: usize,
    o2: usize,
    o3: usize,
) -> (&mut [T], &mut [T], &mut [T], &mut [T]) {
    let (left, right) = slice.split_at_mut(o2);
    let (q0, q1) = left.split_at_mut(o1);
    let (q2, q3) = right.split_at_mut(o3 - o2);
    (q0, q1, q2, q3)
}

impl FrseBlock {
    // ============================================================================================
    // SEQUENTIAL DECODE (4-QUARTER ILP + PURE `fearless_simd` FAST PATHS)
    // ============================================================================================

    /// Decode the entire block sequentially into reusable `out` and `row_offsets`.
    pub fn decode_all(&self, out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        if self.num_rows == 0 {
            out.clear();
            row_offsets.clear();
            row_offsets.push(0);
            return;
        }
        let needed = self.total_raw_bytes + 64;
        if out.len() < needed {
            out.resize(needed, 0);
        }

        match &self.data {
            BlockData::WholeDict {
                anchors,
                ids,
                group_out_offsets,
            } => {
                row_offsets.resize(self.num_rows + 1, 0);
                row_offsets[self.num_rows] = self.total_raw_bytes as u32;
                dispatch!(Level::new(), simd => {
                    whole_dict::decode_whole_dict_simd(
                        simd,
                        anchors,
                        ids,
                        group_out_offsets,
                        self.num_rows,
                        out,
                        &mut row_offsets[..self.num_rows],
                    );
                });
            }
            BlockData::Framed {
                prefix,
                row_lens,
                row_out_offsets,
                residuals,
            } => {
                row_offsets.clear();
                row_offsets.extend_from_slice(row_out_offsets);
                dispatch!(Level::new(), simd => {
                    framed::decode_framed_simd(
                        simd,
                        prefix.as_ref(),
                        row_lens,
                        row_out_offsets,
                        residuals,
                        self.num_rows,
                        self.total_raw_bytes,
                        out,
                    );
                });
            }
        }
        out.truncate(self.total_raw_bytes);
    }

    // ============================================================================================
    // STRICT O(1) RANDOM ACCESS (`<= 1 HOP`)
    // ============================================================================================

    /// Strict `O(|row_i|)` zero-allocation random-access decode directly into pre-allocated `dst`.
    ///
    /// Returns the exact decoded byte length; bytes of `dst` past it are scratch space for
    /// fixed-width SIMD stores.
    ///
    /// # Panics
    ///
    /// Panics if `dst.len() < self.byte_len(row_id) + 64` or `row_id >= self.num_rows()`.
    #[inline(always)]
    pub fn decode_row_into_slice(&self, row_id: usize, dst: &mut [u8]) -> usize {
        match &self.data {
            BlockData::WholeDict { anchors, ids, .. } => {
                let id = ids.get(row_id) as usize;
                let s = anchors.offsets[id] as usize;
                let len = anchors.offsets[id + 1] as usize - s;
                copy_padded_slice(&anchors.data[s..], len, dst);
                len
            }
            BlockData::Framed {
                prefix: None,
                residuals:
                    ResidualData::Sym {
                        dict,
                        offsets,
                        payload,
                    },
                ..
            } => {
                // Ultra-fast 1-hop Direct+Sym path: zero `row_lens` load.
                let ts = offsets[row_id] as usize;
                let te = offsets[row_id + 1] as usize;
                dict.decode_ra_tokens(payload, ts, te, dst)
            }
            BlockData::Framed {
                prefix,
                row_lens,
                residuals,
                ..
            } => {
                let total_len = row_lens[row_id] as usize;
                if total_len == 0 {
                    return 0;
                }
                let plen = prefix
                    .as_ref()
                    .map_or(0, |p| copy_prefix_fast(p, row_id, dst));
                let rlen = total_len - plen;
                if rlen == 0 {
                    return total_len;
                }
                let rdst = &mut dst[plen..];
                match residuals {
                    ResidualData::Empty => {}
                    ResidualData::Sym {
                        dict,
                        offsets,
                        payload,
                    } => {
                        let ts = offsets[row_id] as usize;
                        let te = offsets[row_id + 1] as usize;
                        dict.decode_ra_tokens(payload, ts, te, rdst);
                    }
                    ResidualData::Raw { offsets, payload } => {
                        let ps = offsets[row_id] as usize;
                        let pe = offsets[row_id + 1] as usize;
                        rdst[..rlen].copy_from_slice(&payload[ps..pe]);
                    }
                    ResidualData::Nibble16 {
                        alpha,
                        offsets,
                        payload,
                        exceptions,
                    } => {
                        let (ps, pe) = (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                        if ps == pe
                            && let Some(raw) = exceptions.as_deref().and_then(|e| e.get(row_id))
                        {
                            rdst[..raw.len()].copy_from_slice(raw);
                        } else {
                            dispatch!(Level::new(), simd => {
                                let regs = NibbleSimdRegs::load(simd, alpha);
                                decode_nibble16_simd(simd, &payload[ps..], rlen, regs, alpha, rdst);
                            });
                        }
                    }
                    ResidualData::SkeletonNibble16 {
                        alpha,
                        skeleton,
                        offsets,
                        payload,
                        exceptions,
                    } => {
                        let (ps, pe) = (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                        if ps == pe
                            && let Some(raw) = exceptions.as_deref().and_then(|e| e.get(row_id))
                        {
                            rdst[..raw.len()].copy_from_slice(raw);
                        } else {
                            dispatch!(Level::new(), simd => {
                                let regs = NibbleSimdRegs::load(simd, alpha);
                                skeleton.decode_simd(simd, &payload[ps..pe], regs, alpha, rdst);
                            });
                        }
                    }
                    ResidualData::Radix64 {
                        alpha,
                        offsets,
                        payload,
                        exceptions,
                    } => {
                        let (ps, pe) = (offsets[row_id] as usize, offsets[row_id + 1] as usize);
                        if ps == pe
                            && let Some(raw) = exceptions.as_deref().and_then(|e| e.get(row_id))
                        {
                            rdst[..raw.len()].copy_from_slice(raw);
                        } else {
                            dispatch!(Level::new(), simd => {
                                let regs = Radix64SimdRegs::load(simd, alpha);
                                decode_radix64_simd(
                                    simd,
                                    &payload[ps..],
                                    pe - ps,
                                    rlen,
                                    regs,
                                    alpha,
                                    rdst,
                                );
                            });
                        }
                    }
                }
                total_len
            }
        }
    }

    /// Strict `O(|row_i|)` random-access decode of a single row into a reusable `Vec<u8>`.
    #[inline]
    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        if let BlockData::WholeDict { anchors, ids, .. } = &self.data {
            out.clear();
            out.extend_from_slice(anchors.slice(ids.get(row_id) as usize));
            return;
        }
        let total_len = self.byte_len(row_id);
        if total_len == 0 {
            out.clear();
            return;
        }
        let needed = total_len + 64;
        if out.len() < needed {
            out.resize(needed, 0);
        }
        let len = self.decode_row_into_slice(row_id, out);
        out.truncate(len);
    }
}

#[inline(always)]
fn copy_prefix_fast(prefix: &PrefixFrame, r: usize, dst: &mut [u8]) -> usize {
    let (a_off, plen) = prefix.anchor_off_and_len(r);
    if plen == 0 {
        return 0;
    }
    copy_padded_slice(&prefix.anchors.data[a_off..], plen, dst);
    plen
}

/// Fixed-width copy helper when both `src` and `dst` have at least `+64B` tail padding.
#[inline(always)]
fn copy_padded_slice(src: &[u8], len: usize, dst: &mut [u8]) {
    if len <= 16 {
        dst[..16].copy_from_slice(&src[..16]);
    } else if len <= 32 {
        dst[..32].copy_from_slice(&src[..32]);
    } else if len <= 64 {
        dst[..64].copy_from_slice(&src[..64]);
    } else {
        dst[..len].copy_from_slice(&src[..len]);
    }
}
