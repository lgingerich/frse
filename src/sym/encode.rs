//! O(1) Lossless 4-Way Cache-Line Direct Hash3 (+ overflow) + L1d Short2 Zero-Escape Encoder.
//!
//! Supports greedy matching (`effort <= 1`), optimal DP/Viterbi segmentation (`effort >= 2`),
//! and batch uniform encoding using a thread-local direct 64K 2-byte LUT.

use std::cell::RefCell;

use super::{HashSlot, LEN_MASK, SymWidth, hash3_bucket, read_le_prefix8};

thread_local! {
    static ENC_SHORT2: RefCell<Vec<u16>> = RefCell::new(vec![u16::MAX; 65_536]);
}

/// Compact L1d-resident open-addressed 2-byte LUT (`(key16 << 16) | code16`, `u32::MAX` = empty).
#[derive(Debug, Clone)]
pub(super) struct Short2Map {
    table: Vec<u32>,
    mask: usize,
    shift: u32,
}

impl Short2Map {
    pub(super) fn empty() -> Self {
        Self {
            table: vec![u32::MAX],
            mask: 0,
            shift: 0,
        }
    }

    pub(super) fn build(entries: &[(u16, u16)]) -> Self {
        if entries.is_empty() {
            return Self::empty();
        }
        let cap = (entries.len() * 4).next_power_of_two().clamp(64, 8192);
        let mask = cap - 1;
        let shift = 32 - cap.trailing_zeros();
        let mut table = vec![u32::MAX; cap];
        for &(key16, code) in entries {
            let k = u32::from(key16);
            let mut h = ((k.wrapping_mul(0x9E37_79B1) >> shift) as usize) & mask;
            loop {
                let cur = table[h];
                if cur == u32::MAX || (cur >> 16) == k {
                    table[h] = (k << 16) | u32::from(code);
                    break;
                }
                h = (h + 1) & mask;
            }
        }
        Self { table, mask, shift }
    }

    #[inline(always)]
    fn get(&self, key16: u32) -> u16 {
        let mut h = ((key16.wrapping_mul(0x9E37_79B1) >> self.shift) as usize) & self.mask;
        loop {
            let e = self.table[h];
            if e == u32::MAX {
                return u16::MAX;
            }
            if (e >> 16) == key16 {
                return (e & 0xFFFF) as u16;
            }
            h = (h + 1) & self.mask;
        }
    }
}

/// O(1) lossless 4-way cache-line direct Hash3 (+ overflow) + L1d Short2 zero-escape encoder.
#[derive(Debug, Clone)]
pub(crate) struct SymEncoder {
    pub(super) width: SymWidth,
    pub(super) bytes: Vec<u8>,
    /// Single-byte direct map (`byte -> code`). Valid for every byte present in the block.
    pub(super) single: [u16; 256],
    /// Compact L1d-resident 2-byte LUT (`key16 -> code`, `u16::MAX` if absent).
    pub(super) short2: Short2Map,
    /// Raw 2-byte symbol list `(key16, code)` for sparse setup/teardown of thread-local LUT.
    pub(super) short2_entries: Vec<(u16, u16)>,
    /// L1d occupancy bitmap (`1 bit/bucket`, 64B-512B) to skip empty `hash3` buckets in 1 cycle.
    pub(super) bkt_nonempty: Vec<u64>,
    /// O(1) 4-way cache-line direct hash table keyed by first 3 bytes (`len >= 3`, longest-first).
    pub(super) hash3: Vec<[HashSlot; 4]>,
    /// Lossless overflow spans `(start, count)` per bucket (touched only when `slots[3].has_ovf != 0`).
    pub(super) ovf_span: Vec<(u16, u16)>,
    /// Flat overflow slots sorted longest-first within each bucket span.
    pub(super) overflow: Vec<HashSlot>,
    pub(super) hash_mask: usize,
    pub(super) hash_shift: u32,
}

impl SymEncoder {
    #[must_use]
    pub(crate) fn empty() -> Self {
        Self {
            width: SymWidth::U8,
            bytes: Vec::new(),
            single: [u16::MAX; 256],
            short2: Short2Map::empty(),
            short2_entries: Vec::new(),
            bkt_nonempty: vec![0u64; 1],
            hash3: vec![[HashSlot::default(); 4]; 1],
            ovf_span: vec![(0, 0); 1],
            overflow: Vec::new(),
            hash_mask: 0,
            hash_shift: 24,
        }
    }

    /// True if no dictionary symbols were trained for this encoder.
    #[inline]
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    #[inline]
    #[must_use]
    pub(crate) fn covers_all_bytes(&self, src: &[u8]) -> bool {
        src.iter().all(|&b| self.single[usize::from(b)] != u16::MAX)
    }

    /// Encode `src` into `out` (clears `out` first).
    #[inline]
    pub(crate) fn encode(&self, src: &[u8], effort: u8, out: &mut Vec<u8>) {
        out.clear();
        self.encode_append(src, effort, out);
    }

    /// Encode `src` and append compressed bytes directly into `out`.
    #[inline]
    pub(crate) fn encode_append(&self, src: &[u8], effort: u8, out: &mut Vec<u8>) {
        if src.is_empty() {
            return;
        }
        match self.width {
            SymWidth::U8 => {
                if effort >= 2 && src.len() <= 2048 {
                    self.encode_dp_u8_append(src, out);
                } else {
                    self.encode_u8_append(src, out);
                }
            }
            SymWidth::U16 => {
                if effort >= 2 && src.len() <= 2048 {
                    self.encode_dp_u16_append(src, out);
                } else {
                    self.encode_u16_append(src, out);
                }
            }
            SymWidth::BitPacked { bit_width: 12 } => {
                if effort >= 2 && src.len() <= 2048 {
                    let mut codes = Vec::with_capacity(src.len() / 2 + 4);
                    self.collect_dp_codes(src, &mut codes);
                    pack_codes_12_append(&codes, out);
                } else {
                    self.encode_u12_append(src, out);
                }
            }
            SymWidth::BitPacked { bit_width } => {
                let mut codes = Vec::with_capacity(src.len() / 2 + 4);
                if effort >= 2 && src.len() <= 2048 {
                    self.collect_dp_codes(src, &mut codes);
                } else {
                    self.collect_greedy_codes(src, &mut codes);
                }
                pack_codes_bitwidth_append(&codes, bit_width, out);
            }
        }
    }

    /// Batch-encode all rows of a uniform `Sym` block using the thread-local 1-load direct
    /// `[u16; 65536]` 2-byte LUT (zero heap alloc, sparse setup/teardown) + L1d `bkt_nonempty`
    /// filter + 2-token unrolled U12.
    pub(crate) fn encode_rows_uniform(
        &self,
        rows: &[&[u8]],
        effort: u8,
        row_payload_offsets: &mut Vec<u32>,
        payload: &mut Vec<u8>,
    ) {
        if effort >= 2 || matches!(self.width, SymWidth::BitPacked { bit_width } if bit_width != 12)
        {
            for &res in rows {
                row_payload_offsets.push(payload.len() as u32);
                if !res.is_empty() {
                    self.encode_append(res, effort, payload);
                }
            }
            row_payload_offsets.push(payload.len() as u32);
            return;
        }

        ENC_SHORT2.with(|cell| {
            let mut lut_guard = cell.borrow_mut();
            let lut: &mut [u16] = &mut lut_guard;
            for &(k, code) in &self.short2_entries {
                lut[usize::from(k)] = code;
            }

            match self.width {
                SymWidth::U8 => {
                    for &src in rows {
                        row_payload_offsets.push(payload.len() as u32);
                        let n = src.len();
                        let mut pos = 0usize;
                        while pos + 8 <= n {
                            let (len, code) = self.match_fast8_lut(src, pos, lut);
                            payload.push(code as u8);
                            pos += len;
                        }
                        while pos < n {
                            let (len, code) = self.match_tail_lut(src, pos, lut);
                            payload.push(code as u8);
                            pos += len;
                        }
                    }
                }
                SymWidth::U16 => {
                    for &src in rows {
                        row_payload_offsets.push(payload.len() as u32);
                        let n = src.len();
                        let mut pos = 0usize;
                        while pos + 8 <= n {
                            let (len, code) = self.match_fast8_lut(src, pos, lut);
                            payload.extend_from_slice(&code.to_le_bytes());
                            pos += len;
                        }
                        while pos < n {
                            let (len, code) = self.match_tail_lut(src, pos, lut);
                            payload.extend_from_slice(&code.to_le_bytes());
                            pos += len;
                        }
                    }
                }
                SymWidth::BitPacked { bit_width: 12 } => {
                    for &src in rows {
                        row_payload_offsets.push(payload.len() as u32);
                        let n = src.len();
                        let mut pos = 0usize;
                        let mut pending: u16 = u16::MAX;
                        while pos + 8 <= n {
                            let (l0, c0) = self.match_fast8_lut(src, pos, lut);
                            pos += l0;
                            if pos + 8 <= n {
                                let (l1, c1) = self.match_fast8_lut(src, pos, lut);
                                pos += l1;
                                push_u12_pair(c0, c1, payload);
                            } else {
                                pending = c0;
                                break;
                            }
                        }
                        while pos < n {
                            let (len, code) = self.match_tail_lut(src, pos, lut);
                            pos += len;
                            if pending == u16::MAX {
                                pending = code;
                            } else {
                                push_u12_pair(pending, code, payload);
                                pending = u16::MAX;
                            }
                        }
                        if pending != u16::MAX {
                            push_u12_single(pending, payload);
                        }
                    }
                }
                SymWidth::BitPacked { .. } => {}
            }
            row_payload_offsets.push(payload.len() as u32);

            for &(k, _) in &self.short2_entries {
                lut[usize::from(k)] = u16::MAX;
            }
        });
    }

    #[inline(never)]
    fn match_overflow_fast8(
        &self,
        bkt: usize,
        w: u64,
        src: &[u8],
        pos: usize,
        rem: usize,
    ) -> Option<(usize, u16)> {
        let (os, oc) = self.ovf_span[bkt];
        for slot in &self.overflow[usize::from(os)..usize::from(os) + usize::from(oc)] {
            let l = usize::from(slot.len);
            if l <= 8 {
                if ((w ^ slot.word) & LEN_MASK[l]) == 0 {
                    return Some((l, slot.code));
                }
            } else if l <= rem && w == slot.word {
                let off = slot.off as usize;
                if self.bytes[off + 8..off + l] == src[pos + 8..pos + l] {
                    return Some((l, slot.code));
                }
            }
        }
        None
    }

    #[inline(never)]
    fn match_overflow_tail(&self, bkt: usize, w: u64, rem: usize) -> Option<(usize, u16)> {
        let (os, oc) = self.ovf_span[bkt];
        for slot in &self.overflow[usize::from(os)..usize::from(os) + usize::from(oc)] {
            let l = usize::from(slot.len);
            if l <= rem && ((w ^ slot.word) & LEN_MASK[l]) == 0 {
                return Some((l, slot.code));
            }
        }
        None
    }

    #[inline(always)]
    fn match_hash3_fast8(&self, w: u64, src: &[u8], pos: usize) -> Option<(usize, u16)> {
        let bkt = hash3_bucket((w & 0x00FF_FFFF) as u32, self.hash_shift, self.hash_mask);
        if ((self.bkt_nonempty[bkt >> 6] >> (bkt & 63)) & 1) == 0 {
            return None;
        }
        let rem = src.len() - pos;
        let slots = &self.hash3[bkt];
        for slot in slots {
            let l = usize::from(slot.len);
            if l == 0 {
                break;
            }
            if l <= 8 {
                if ((w ^ slot.word) & LEN_MASK[l]) == 0 {
                    return Some((l, slot.code));
                }
            } else if l <= rem && w == slot.word {
                let off = slot.off as usize;
                if self.bytes[off + 8..off + l] == src[pos + 8..pos + l] {
                    return Some((l, slot.code));
                }
            }
        }
        if slots[3].has_ovf != 0 {
            return self.match_overflow_fast8(bkt, w, src, pos, rem);
        }
        None
    }

    #[inline(always)]
    fn match_hash3_tail(&self, w: u64, rem: usize) -> Option<(usize, u16)> {
        let bkt = hash3_bucket((w & 0x00FF_FFFF) as u32, self.hash_shift, self.hash_mask);
        if ((self.bkt_nonempty[bkt >> 6] >> (bkt & 63)) & 1) == 0 {
            return None;
        }
        let slots = &self.hash3[bkt];
        for slot in slots {
            let l = usize::from(slot.len);
            if l == 0 {
                break;
            }
            if l <= rem && ((w ^ slot.word) & LEN_MASK[l]) == 0 {
                return Some((l, slot.code));
            }
        }
        if slots[3].has_ovf != 0 {
            return self.match_overflow_tail(bkt, w, rem);
        }
        None
    }

    #[inline(always)]
    fn match_fast8_lut(&self, src: &[u8], pos: usize, short2_lut: &[u16]) -> (usize, u16) {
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
        if let Some(hit) = self.match_hash3_fast8(w, src, pos) {
            return hit;
        }
        let c2 = short2_lut[(w & 0xFFFF) as usize];
        if c2 != u16::MAX {
            return (2, c2);
        }
        (1, self.single[(w & 0xFF) as usize])
    }

    #[inline(always)]
    fn match_tail_lut(&self, src: &[u8], pos: usize, short2_lut: &[u16]) -> (usize, u16) {
        let rem = src.len() - pos;
        if rem >= 3 {
            let w = read_le_prefix8(&src[pos..]);
            if let Some(hit) = self.match_hash3_tail(w, rem) {
                return hit;
            }
            let c2 = short2_lut[(w & 0xFFFF) as usize];
            if c2 != u16::MAX {
                return (2, c2);
            }
        } else if rem == 2 {
            let key = usize::from(src[pos]) | (usize::from(src[pos + 1]) << 8);
            let c2 = short2_lut[key];
            if c2 != u16::MAX {
                return (2, c2);
            }
        }
        (1, self.single[usize::from(src[pos])])
    }

    #[inline(always)]
    fn match_fast8(&self, src: &[u8], pos: usize) -> (usize, u16) {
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
        if let Some(hit) = self.match_hash3_fast8(w, src, pos) {
            return hit;
        }
        let c2 = self.short2.get((w & 0xFFFF) as u32);
        if c2 != u16::MAX {
            return (2, c2);
        }
        (1, self.single[(w & 0xFF) as usize])
    }

    #[inline(always)]
    fn match_tail(&self, src: &[u8], pos: usize) -> (usize, u16) {
        let rem = src.len() - pos;
        if rem >= 3 {
            let w = read_le_prefix8(&src[pos..]);
            if let Some(hit) = self.match_hash3_tail(w, rem) {
                return hit;
            }
            let c2 = self.short2.get((w & 0xFFFF) as u32);
            if c2 != u16::MAX {
                return (2, c2);
            }
        } else if rem == 2 {
            let key = u32::from(src[pos]) | (u32::from(src[pos + 1]) << 8);
            let c2 = self.short2.get(key);
            if c2 != u16::MAX {
                return (2, c2);
            }
        }
        (1, self.single[usize::from(src[pos])])
    }

    #[inline(always)]
    fn encode_u8_append(&self, src: &[u8], out: &mut Vec<u8>) {
        let n = src.len();
        let mut pos = 0usize;
        while pos + 8 <= n {
            let (len, code) = self.match_fast8(src, pos);
            out.push(code as u8);
            pos += len;
        }
        while pos < n {
            let (len, code) = self.match_tail(src, pos);
            out.push(code as u8);
            pos += len;
        }
    }

    #[inline(always)]
    fn encode_u16_append(&self, src: &[u8], out: &mut Vec<u8>) {
        let n = src.len();
        let mut pos = 0usize;
        while pos + 8 <= n {
            let (len, code) = self.match_fast8(src, pos);
            out.extend_from_slice(&code.to_le_bytes());
            pos += len;
        }
        while pos < n {
            let (len, code) = self.match_tail(src, pos);
            out.extend_from_slice(&code.to_le_bytes());
            pos += len;
        }
    }

    /// Direct-to-output 12-bit packing (2 codes -> 3 bytes, zero intermediate `Vec<u16>`).
    #[inline(always)]
    fn encode_u12_append(&self, src: &[u8], out: &mut Vec<u8>) {
        let n = src.len();
        let mut pos = 0usize;
        let mut pending: u16 = u16::MAX;
        while pos + 8 <= n {
            let (len, code) = self.match_fast8(src, pos);
            pos += len;
            if pending == u16::MAX {
                pending = code;
            } else {
                push_u12_pair(pending, code, out);
                pending = u16::MAX;
            }
        }
        while pos < n {
            let (len, code) = self.match_tail(src, pos);
            pos += len;
            if pending == u16::MAX {
                pending = code;
            } else {
                push_u12_pair(pending, code, out);
                pending = u16::MAX;
            }
        }
        if pending != u16::MAX {
            push_u12_single(pending, out);
        }
    }

    #[inline]
    fn collect_greedy_codes(&self, src: &[u8], codes: &mut Vec<u16>) {
        codes.clear();
        let n = src.len();
        let mut pos = 0usize;
        while pos + 8 <= n {
            let (len, code) = self.match_fast8(src, pos);
            codes.push(code);
            pos += len;
        }
        while pos < n {
            let (len, code) = self.match_tail(src, pos);
            codes.push(code);
            pos += len;
        }
    }

    fn collect_dp_codes(&self, src: &[u8], codes: &mut Vec<u16>) {
        codes.clear();
        let n = src.len();
        let mut dp = vec![u32::MAX / 2; n + 1];
        let mut choice: Vec<(u8, u16)> = vec![(1, 0); n];
        dp[n] = 0;

        for pos in (0..n).rev() {
            let mut best_cost = 1 + dp[pos + 1];
            let mut best_len = 1u8;
            let mut best_code = self.single[usize::from(src[pos])];

            let rem = n - pos;
            if rem >= 2 {
                let key = u32::from(src[pos]) | (u32::from(src[pos + 1]) << 8);
                let c2 = self.short2.get(key);
                if c2 != u16::MAX {
                    let cand = 1 + dp[pos + 2];
                    if cand < best_cost {
                        best_cost = cand;
                        best_len = 2;
                        best_code = c2;
                    }
                }
            }
            if rem >= 3 {
                let w = read_le_prefix8(&src[pos..n.min(pos + 8)]);
                let bkt = hash3_bucket((w & 0x00FF_FFFF) as u32, self.hash_shift, self.hash_mask);
                if ((self.bkt_nonempty[bkt >> 6] >> (bkt & 63)) & 1) != 0 {
                    let slots = &self.hash3[bkt];
                    let check_slot = |slot: &HashSlot,
                                      best_cost: &mut u32,
                                      best_len: &mut u8,
                                      best_code: &mut u16| {
                        let l = usize::from(slot.len);
                        if l <= rem {
                            let matched = if l <= 8 {
                                ((w ^ slot.word) & LEN_MASK[l]) == 0
                            } else {
                                let off = slot.off as usize;
                                w == slot.word
                                    && self.bytes[off + 8..off + l] == src[pos + 8..pos + l]
                            };
                            if matched {
                                let cand = 1 + dp[pos + l];
                                if cand < *best_cost {
                                    *best_cost = cand;
                                    *best_len = slot.len;
                                    *best_code = slot.code;
                                }
                            }
                        }
                    };
                    for slot in slots {
                        if slot.len == 0 {
                            break;
                        }
                        check_slot(slot, &mut best_cost, &mut best_len, &mut best_code);
                    }
                    if slots[3].has_ovf != 0 {
                        let (os, oc) = self.ovf_span[bkt];
                        for slot in
                            &self.overflow[usize::from(os)..usize::from(os) + usize::from(oc)]
                        {
                            check_slot(slot, &mut best_cost, &mut best_len, &mut best_code);
                        }
                    }
                }
            }
            dp[pos] = best_cost;
            choice[pos] = (best_len, best_code);
        }

        let mut pos = 0usize;
        while pos < n {
            let (len, code) = choice[pos];
            codes.push(code);
            pos += usize::from(len);
        }
    }

    fn encode_dp_u8_append(&self, src: &[u8], out: &mut Vec<u8>) {
        let mut codes = Vec::with_capacity(src.len() / 2 + 4);
        self.collect_dp_codes(src, &mut codes);
        out.extend(codes.into_iter().map(|c| c as u8));
    }

    fn encode_dp_u16_append(&self, src: &[u8], out: &mut Vec<u8>) {
        let mut codes = Vec::with_capacity(src.len() / 2 + 4);
        self.collect_dp_codes(src, &mut codes);
        for c in codes {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
}

#[inline(always)]
fn push_u12_pair(c0: u16, c1: u16, out: &mut Vec<u8>) {
    out.extend_from_slice(&[
        (c0 & 0xFF) as u8,
        (((c0 >> 8) & 0x0F) | ((c1 & 0x0F) << 4)) as u8,
        (c1 >> 4) as u8,
    ]);
}

#[inline(always)]
fn push_u12_single(c0: u16, out: &mut Vec<u8>) {
    out.extend_from_slice(&[(c0 & 0xFF) as u8, ((c0 >> 8) & 0x0F) as u8]);
}

fn pack_codes_12_append(codes: &[u16], out: &mut Vec<u8>) {
    let (pairs, rem) = codes.as_chunks::<2>();
    for &[c0, c1] in pairs {
        push_u12_pair(c0, c1, out);
    }
    if let &[c0] = rem {
        push_u12_single(c0, out);
    }
}

fn pack_codes_bitwidth_append(codes: &[u16], bit_width: u8, out: &mut Vec<u8>) {
    let bw = usize::from(bit_width);
    let mut bit_buf = 0u64;
    let mut bits = 0usize;
    for &c in codes {
        bit_buf |= u64::from(c) << bits;
        bits += bw;
        while bits >= 8 {
            out.push((bit_buf & 0xFF) as u8);
            bit_buf >>= 8;
            bits -= 8;
        }
    }
    if bits > 0 {
        out.push((bit_buf & 0xFF) as u8);
    }
}
