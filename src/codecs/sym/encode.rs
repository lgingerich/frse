//! Greedy O(1) zero-escape `U8` / `U12` encoder built on the shared [`PhraseIndex`].
//!
//! Uses a single generic greedy encoder parameterized by the 2-byte lookup strategy:
//! - single-slice encoding uses an L1d open-addressed [`Short2Map`];
//! - batch uniform row encoding reuses the unified [`SymScratch`] 64K direct `[u16; 65536]` LUT
//!   with sparse setup/teardown, emitting a continuous bit-packed token stream for `U12`.

use std::sync::Arc;

use super::index::{PhraseIndex, Short2Map, read_le_prefix8};
use super::train::{SymScratchSlot, with_sym_scratch};
use super::{SymDict, SymWidth};
use crate::util::input::RowSource;

/// Zero-cost abstraction over the 2-byte symbol lookup table (`Short2Map` vs 64K direct LUT).
trait Short2Lookup {
    fn lookup(&self, key16: u16) -> u16;
}

impl Short2Lookup for Short2Map {
    #[inline(always)]
    fn lookup(&self, key16: u16) -> u16 {
        self.get(u32::from(key16))
    }
}

impl Short2Lookup for [u16] {
    #[inline(always)]
    fn lookup(&self, key16: u16) -> u16 {
        self[usize::from(key16)]
    }
}

/// O(1) lossless 4-way cache-line `Hash3` (+ overflow) + `Short2` zero-escape encoder.
#[derive(Debug, Clone)]
pub(crate) struct SymEncoder {
    dict: Arc<SymDict>,
    /// Single-byte direct map (`byte -> code`). Valid for every byte present in the block.
    single: [u16; 256],
    /// Compact L1d-resident 2-byte LUT (`key16 -> code`, `u16::MAX` if absent).
    short2: Short2Map,
    /// Raw 2-byte symbol list `(key16, code)` for sparse setup/teardown of the 64K LUT.
    short2_entries: Vec<(u16, u16)>,
    index: PhraseIndex,
}

impl SymEncoder {
    #[must_use]
    pub(crate) fn empty() -> Self {
        Self {
            dict: Arc::new(SymDict::empty()),
            single: [u16::MAX; 256],
            short2: Short2Map::empty(),
            short2_entries: Vec::new(),
            index: PhraseIndex::empty(),
        }
    }

    /// Build a [`SymEncoder`] sharing an [`Arc<SymDict>`] (zero phrase-buffer duplication).
    #[must_use]
    pub(crate) fn from_dict(dict: Arc<SymDict>) -> Self {
        if dict.n_syms == 0 {
            return Self {
                dict,
                single: [u16::MAX; 256],
                short2: Short2Map::empty(),
                short2_entries: Vec::new(),
                index: PhraseIndex::empty(),
            };
        }
        let mut single = [u16::MAX; 256];
        let mut short2_entries: Vec<(u16, u16)> = Vec::with_capacity(dict.n_syms.min(512));
        let mut long_syms: Vec<(u8, u16)> = Vec::with_capacity(dict.n_syms);

        for id in 0..dict.n_syms {
            let len = dict.lens_pad[id];
            let entry = &dict.table16[id];
            if len == 1 {
                single[usize::from(entry[0])] = id as u16;
            } else if len == 2 {
                let key = u16::from(entry[0]) | (u16::from(entry[1]) << 8);
                short2_entries.push((key, id as u16));
            } else if len >= 3 {
                long_syms.push((len, id as u16));
            }
        }

        let short2 = Short2Map::build(&short2_entries);
        let index = PhraseIndex::build_from_dict(&dict, &mut long_syms);
        Self {
            dict,
            single,
            short2,
            short2_entries,
            index,
        }
    }

    /// True if no dictionary symbols were trained for this encoder.
    #[inline]
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.dict.n_syms == 0
    }

    /// True iff every byte in `src` has a single-byte fallback code in this encoder.
    #[inline]
    #[must_use]
    pub(crate) fn covers_all_bytes(&self, src: &[u8]) -> bool {
        src.iter().all(|&b| self.single[usize::from(b)] != u16::MAX)
    }

    /// True iff every byte in every valid row of `rows` has a single-byte fallback code.
    #[inline]
    #[must_use]
    pub(crate) fn covers_all_source<'a, R: RowSource<'a>>(&self, rows: &R) -> bool {
        for i in 0..rows.len() {
            if rows.is_valid(i) && !self.covers_all_bytes(rows.row(i)) {
                return false;
            }
        }
        true
    }

    /// Encode a single contiguous slice `src` into `out` (clears `out` first).
    #[inline]
    pub(crate) fn encode(&self, src: &[u8], out: &mut Vec<u8>) {
        out.clear();
        match self.dict.width {
            SymWidth::U8 => self.encode_u8_with(src, &self.short2, out),
            SymWidth::U12 => {
                let mut pending = u16::MAX;
                let mut total_tokens = 0u32;
                self.encode_u12_stream(src, &self.short2, out, &mut pending, &mut total_tokens);
                if pending != u16::MAX {
                    push_u12_single(pending, out);
                }
            }
        }
    }

    /// Batch-encode all rows of a uniform `Sym` block using the unified 1-load direct
    /// `[u16; 65536]` 2-byte LUT (zero heap alloc, sparse setup/teardown).
    ///
    /// When `scratch` is `Some`, uses the caller-provided [`SymScratch`] with zero TLS access.
    ///
    /// Records **token offsets** (`num_rows + 1` entries) in `row_token_offsets`:
    /// - for `SymWidth::U8`, 1 token == 1 byte (`payload.len() == total_tokens`);
    /// - for `SymWidth::U12`, tokens are packed continuously across row boundaries with zero
    ///   per-row alignment padding (`payload.len() == (total_tokens * 3).div_ceil(2)`).
    pub(crate) fn encode_rows_uniform<'a, R: RowSource<'a>>(
        &self,
        rows: &R,
        row_token_offsets: &mut Vec<u32>,
        payload: &mut Vec<u8>,
        scratch: Option<&mut SymScratchSlot>,
    ) {
        struct Short2Guard<'a> {
            lut: &'a mut [u16],
            entries: &'a [(u16, u16)],
        }
        impl Drop for Short2Guard<'_> {
            #[inline]
            fn drop(&mut self) {
                for &(k, _) in self.entries {
                    self.lut[usize::from(k)] = u16::MAX;
                }
            }
        }

        with_sym_scratch(scratch, |sc| {
            let lut: &mut [u16] = &mut sc.idx_scratch.short2;
            for &(k, code) in &self.short2_entries {
                lut[usize::from(k)] = code;
            }
            // RAII guard ensures `short2` is restored to all `u16::MAX` even if encoding unwinds.
            let guard = Short2Guard {
                lut,
                entries: &self.short2_entries,
            };
            let lut: &[u16] = guard.lut;
            match self.dict.width {
                SymWidth::U8 => {
                    for i in 0..rows.len() {
                        row_token_offsets.push(payload.len() as u32);
                        if rows.is_valid(i) {
                            self.encode_u8_with(rows.row(i), lut, payload);
                        }
                    }
                    row_token_offsets.push(payload.len() as u32);
                }
                SymWidth::U12 => {
                    let mut pending = u16::MAX;
                    let mut total_tokens = 0u32;
                    for i in 0..rows.len() {
                        row_token_offsets.push(total_tokens);
                        if rows.is_valid(i) {
                            self.encode_u12_stream(
                                rows.row(i),
                                lut,
                                payload,
                                &mut pending,
                                &mut total_tokens,
                            );
                        }
                    }
                    row_token_offsets.push(total_tokens);
                    if pending != u16::MAX {
                        push_u12_single(pending, payload);
                    }
                }
            }
        });
    }

    #[inline(always)]
    fn encode_u8_with<L: Short2Lookup + ?Sized>(&self, src: &[u8], short2: &L, out: &mut Vec<u8>) {
        if src.is_empty() {
            return;
        }
        let n = src.len();
        let mut pos = 0usize;
        while pos + 8 <= n {
            let (len, code) = self.match_fast8(src, pos, short2);
            out.push(code as u8);
            pos += len;
        }
        while pos < n {
            let (len, code) = self.match_tail(src, pos, short2);
            out.push(code as u8);
            pos += len;
        }
    }

    #[inline(always)]
    fn encode_u12_stream<L: Short2Lookup + ?Sized>(
        &self,
        src: &[u8],
        short2: &L,
        out: &mut Vec<u8>,
        pending: &mut u16,
        total_tokens: &mut u32,
    ) {
        if src.is_empty() {
            return;
        }
        let n = src.len();
        let mut pos = 0usize;
        let mut pend = *pending;
        let mut toks = *total_tokens;

        if pend != u16::MAX {
            let (len, code) = if pos + 8 <= n {
                self.match_fast8(src, pos, short2)
            } else {
                self.match_tail(src, pos, short2)
            };
            pos += len;
            push_u12_pair(pend, code, out);
            pend = u16::MAX;
            toks += 1;
        }

        while pos + 8 <= n {
            let (l0, c0) = self.match_fast8(src, pos, short2);
            pos += l0;
            if pos + 8 <= n {
                let (l1, c1) = self.match_fast8(src, pos, short2);
                pos += l1;
                push_u12_pair(c0, c1, out);
                toks += 2;
            } else {
                pend = c0;
                toks += 1;
                break;
            }
        }

        while pos < n {
            let (len, code) = self.match_tail(src, pos, short2);
            pos += len;
            toks += 1;
            if pend == u16::MAX {
                pend = code;
            } else {
                push_u12_pair(pend, code, out);
                pend = u16::MAX;
            }
        }

        *pending = pend;
        *total_tokens = toks;
    }

    #[inline(always)]
    fn match_fast8<L: Short2Lookup + ?Sized>(
        &self,
        src: &[u8],
        pos: usize,
        short2: &L,
    ) -> (usize, u16) {
        let w = u64::from_le_bytes([
            src[pos],
            src[pos + 1],
            src[pos + 2],
            src[pos + 3],
            src[pos + 4],
            src[pos + 5],
            src[pos + 6],
            src[pos + 7],
        ]);
        if let Some(hit) = self.index.match_fast8(w, src, pos, &self.dict.table16[..]) {
            return hit;
        }
        let c2 = short2.lookup((w & 0xFFFF) as u16);
        if c2 != u16::MAX {
            return (2, c2);
        }
        (1, self.single[(w & 0xFF) as usize])
    }

    #[inline(always)]
    fn match_tail<L: Short2Lookup + ?Sized>(
        &self,
        src: &[u8],
        pos: usize,
        short2: &L,
    ) -> (usize, u16) {
        let rem = src.len() - pos;
        if rem >= 3 {
            let w = read_le_prefix8(&src[pos..]);
            if let Some(hit) = self.index.match_tail(w, rem) {
                return hit;
            }
            let c2 = short2.lookup((w & 0xFFFF) as u16);
            if c2 != u16::MAX {
                return (2, c2);
            }
        } else if rem == 2 {
            let key = u16::from(src[pos]) | (u16::from(src[pos + 1]) << 8);
            let c2 = short2.lookup(key);
            if c2 != u16::MAX {
                return (2, c2);
            }
        }
        (1, self.single[usize::from(src[pos])])
    }
}

#[inline(always)]
fn push_u12_pair(c0: u16, c1: u16, out: &mut Vec<u8>) {
    out.push(c0 as u8);
    out.push(((c0 >> 8) as u8) | ((c1 as u8) << 4));
    out.push((c1 >> 4) as u8);
}

#[inline(always)]
fn push_u12_single(c0: u16, out: &mut Vec<u8>) {
    out.push(c0 as u8);
    out.push((c0 >> 8) as u8);
}
