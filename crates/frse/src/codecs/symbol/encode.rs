//! Greedy O(1) zero-escape `U8` / `U12` encoder built on the shared [`PhraseIndex`].
//!
//! Both single-slice and batch uniform row encoding reuse the caller-owned [`Short2Scratch`] 64K
//! direct `[u16; 65536]` 2-byte LUT with sparse setup/teardown, emitting a continuous bit-packed
//! token stream for `U12`.

use std::sync::Arc;

use super::index::{IndexBuildScratch, PhraseIndex, Short2Scratch};
use super::{LONG_PREFIX_LEN_MIN, SYMBOLS_MAX, SymbolTable, SymbolWidth};
use crate::util::input::RowSource;
use crate::util::narrow;

/// Hash a 4-byte row head (`u32`) into a bucket index (Knuth multiplicative mix).
#[inline(always)]
const fn mix_head8(head8: u64) -> u32 {
    let bytes = head8.to_le_bytes();
    let head4 = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    head4.wrapping_mul(0x9E37_79B1) >> 16
}

/// Zero-allocation longest-prefix matcher for token-0 `LongPrefix` entries (`17..=272 B`).
///
/// Buckets are chained in descending prefix length order so the first match is guaranteed to be
/// the longest matching `LongPrefix` (including across nested prefixes).
#[derive(Debug, Clone, Default)]
struct LongPrefixMatcher {
    buckets: Vec<u16>,
    mask: u32,
    next: Vec<u16>,
    head8: Vec<u64>,
}

impl LongPrefixMatcher {
    fn build(table: &SymbolTable) -> Self {
        let prefix_count = usize::from(table.prefix_count());
        if prefix_count == 0 {
            return Self::default();
        }
        let num_buckets = (prefix_count * 4).next_power_of_two().max(64);
        let mask: u32 = narrow(num_buckets - 1);
        let mut buckets = vec![u16::MAX; num_buckets];
        let mut next = vec![u16::MAX; prefix_count];
        let mut head8 = Vec::with_capacity(prefix_count);
        let mut order: Vec<usize> = (0..prefix_count).collect();
        for pi in 0..prefix_count {
            let p = table.long_prefix(pi);
            let h8 = u64::from_le_bytes(
                *p.first_chunk::<8>()
                    .expect("long prefix length is at least 17 bytes"),
            );
            head8.push(h8);
        }
        // Insert shortest first so prepending to each bucket leaves longest prefixes at the head.
        order.sort_unstable_by_key(|&pi| table.long_prefix(pi).len());
        for pi in order {
            let slot = (mix_head8(head8[pi]) & mask) as usize;
            next[pi] = buckets[slot];
            buckets[slot] = narrow(pi);
        }
        Self {
            buckets,
            mask,
            next,
            head8,
        }
    }

    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.buckets.is_empty()
    }

    #[inline(always)]
    fn match_row(&self, table: &SymbolTable, row: &[u8]) -> Option<(usize, u16)> {
        if row.len() < LONG_PREFIX_LEN_MIN {
            return None;
        }
        let h8 = u64::from_le_bytes(
            *row.first_chunk::<8>()
                .expect("row.len() >= LONG_PREFIX_LEN_MIN >= 8"),
        );
        let slot = (mix_head8(h8) & self.mask) as usize;
        let mut idx = self.buckets[slot];
        if idx == u16::MAX {
            return None;
        }
        let body_count = table.body_count();
        while idx != u16::MAX {
            let pi = usize::from(idx);
            if self.head8[pi] == h8 {
                let p = table.long_prefix(pi);
                if row.len() >= p.len() && row[8..p.len()] == p[8..] {
                    return Some((p.len(), body_count + idx));
                }
            }
            idx = self.next[pi];
        }
        None
    }
}

/// O(1) lossless 4-way cache-line `PhraseIndex` (+ overflow) zero-escape encoder, plus an optional
/// token-0 `LongPrefix` matcher when `symbol_table.has_long_prefixes()`.
#[derive(Debug, Clone)]
pub(crate) struct SymbolEncoder {
    symbol_table: Arc<SymbolTable>,
    /// Single-byte direct map (`byte -> code`). Valid for every byte present in the block.
    single: [u16; 256],
    /// Raw 2-byte symbol list `(key16, code)` for sparse setup/teardown of the 64K LUT.
    short2_entries: Vec<(u16, u16)>,
    index: PhraseIndex,
    long_prefixes: LongPrefixMatcher,
}

impl SymbolEncoder {
    #[must_use]
    pub(crate) fn empty() -> Self {
        Self {
            symbol_table: Arc::new(SymbolTable::empty()),
            single: [u16::MAX; 256],
            short2_entries: Vec::new(),
            index: PhraseIndex::empty(),
            long_prefixes: LongPrefixMatcher::default(),
        }
    }

    /// Build a [`SymbolEncoder`] sharing an [`Arc<SymbolTable>`] (zero phrase-buffer duplication).
    #[must_use]
    pub(crate) fn from_symbol_table(symbol_table: Arc<SymbolTable>) -> Self {
        if symbol_table.body_count() == 0 {
            return Self {
                symbol_table,
                single: [u16::MAX; 256],
                short2_entries: Vec::new(),
                index: PhraseIndex::empty(),
                long_prefixes: LongPrefixMatcher::default(),
            };
        }
        let body_count_u16 = symbol_table.body_count();
        let body_count = usize::from(body_count_u16);
        let mut single = [u16::MAX; 256];
        let mut short2_entries: Vec<(u16, u16)> = if symbol_table.len_max > 1 {
            Vec::with_capacity(body_count.min(512))
        } else {
            Vec::new()
        };

        for symbol_id in 0..body_count_u16 {
            let len = symbol_table.lens_pad[usize::from(symbol_id)];
            let entry = &symbol_table.table16[usize::from(symbol_id)];
            match len {
                1 => {
                    let byte = entry[0];
                    single[usize::from(byte)] = symbol_id;
                }
                2 => {
                    let key = u16::from(entry[0]) | (u16::from(entry[1]) << 8);
                    short2_entries.push((key, symbol_id));
                }
                3.. => {}
                0 => unreachable!("SymbolTable body phrases are at least one byte long"),
            }
        }

        // Skip allocating and populating `PhraseIndex` when no 3+-byte body phrases exist
        // (including single-byte-only tables from the incompressible binary fast-reject).
        let index = if symbol_table.len_max <= 2 {
            PhraseIndex::empty()
        } else {
            // About two 4-way buckets per phrase for small and medium tables and one for the
            // largest, which keeps most phrases in their home bucket. Lookups stay lossless at
            // any size (full buckets spill to `overflow`), so this only trades memory for probe
            // length.
            let bucket_count: usize = if body_count_u16 <= 256 {
                512
            } else if body_count_u16 <= 1024 {
                2048
            } else {
                SYMBOLS_MAX
            };
            let mut index = PhraseIndex::with_buckets(bucket_count);
            let mut build_scratch = IndexBuildScratch::with_capacity(body_count);
            index.rebuild_from_phrases(
                &mut build_scratch,
                None,
                (0..body_count_u16)
                    .map(|code| (code, 0u32, symbol_table.phrase(usize::from(code)))),
                symbol_table.table16.as_slice(),
            );
            index
        };
        let long_prefixes = LongPrefixMatcher::build(&symbol_table);
        Self {
            symbol_table,
            single,
            short2_entries,
            index,
            long_prefixes,
        }
    }

    /// True if no dictionary symbols were trained for this encoder.
    #[inline]
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.symbol_table.body_count() == 0
    }

    /// Encode a single contiguous slice `source` into `out` (clears `out` first), reusing
    /// `short2` with zero heap allocation.
    #[cfg(test)]
    #[inline]
    pub(crate) fn encode(&self, source: &[u8], short2: &mut Short2Scratch, out: &mut Vec<u8>) {
        out.clear();
        let guard = short2.load_short2(&self.short2_entries);
        let lut: &[u16] = guard.lut();
        match self.symbol_table.width {
            SymbolWidth::U8 => {
                if !self.long_prefixes.is_empty()
                    && let Some((plen, lp_code)) =
                        self.long_prefixes.match_row(&self.symbol_table, source)
                {
                    out.push(narrow(self.checked_any_code(lp_code)));
                    self.encode_u8_with(&source[plen..], lut, out);
                } else {
                    self.encode_u8_with(source, lut, out);
                }
            }
            SymbolWidth::U12 => {
                let mut pending = None;
                let mut total_tokens = 0u32;
                let tail = if !self.long_prefixes.is_empty()
                    && let Some((plen, lp_code)) =
                        self.long_prefixes.match_row(&self.symbol_table, source)
                {
                    pending = Some(self.checked_any_code(lp_code));
                    total_tokens = 1;
                    &source[plen..]
                } else {
                    source
                };
                self.encode_u12_stream(tail, lut, out, &mut pending, &mut total_tokens);
                if let Some(code) = pending {
                    push_u12_single(code, out);
                }
                assert_eq!(
                    out.len(),
                    self.symbol_table.payload_byte_len(total_tokens as usize),
                    "U12 tokens pack 12 bits each, so the payload is ceil(1.5 * tokens) bytes"
                );
            }
        }
        if source.is_empty() {
            assert!(out.is_empty(), "an empty source encodes to no tokens");
        }
    }

    /// Record per-row token offsets without materializing an encoded payload buffer.
    pub(crate) fn count_rows_uniform<'a, R: RowSource<'a>>(
        &self,
        rows: &R,
        short2: &mut Short2Scratch,
        row_token_offsets: &mut Vec<u32>,
    ) {
        assert!(
            row_token_offsets.is_empty(),
            "callers pass a fresh offsets buffer so offsets start at token 0"
        );
        let guard = short2.load_short2(&self.short2_entries);
        let lut: &[u16] = guard.lut();
        let mut total_tokens = 0u32;
        if self.long_prefixes.is_empty() {
            for row_index in 0..rows.len() {
                row_token_offsets.push(total_tokens);
                if let Some(row) = rows.row_opt(row_index) {
                    total_tokens += narrow::<u32, _>(self.count_tokens_with_lut(row, lut));
                }
            }
        } else {
            for row_index in 0..rows.len() {
                row_token_offsets.push(total_tokens);
                if let Some(row) = rows.row_opt(row_index) {
                    let row_toks = if let Some((plen, _)) =
                        self.long_prefixes.match_row(&self.symbol_table, row)
                    {
                        1 + self.count_tokens_with_lut(&row[plen..], lut)
                    } else {
                        self.count_tokens_with_lut(row, lut)
                    };
                    total_tokens += narrow::<u32, _>(row_toks);
                }
            }
        }
        row_token_offsets.push(total_tokens);
    }

    #[inline(always)]
    fn count_tokens_with_lut(&self, source: &[u8], short2: &[u16]) -> usize {
        let mut tokens = 0usize;
        self.index.for_each_match(
            source,
            self.symbol_table.table16.as_slice(),
            &self.single,
            short2,
            |code| {
                let _ = self.checked_code(code);
                tokens += 1;
            },
        );
        tokens
    }

    /// Batch-encode all rows of a uniform `Symbol` block using the unified 1-load direct
    /// `[u16; 65536]` 2-byte LUT (zero heap alloc, sparse setup/teardown).
    ///
    /// Records **token offsets** (`row_count + 1` entries) in `row_token_offsets`:
    /// - for `SymbolWidth::U8`, 1 token == 1 byte (`payload.len() == total_tokens`);
    /// - for `SymbolWidth::U12`, tokens are packed continuously across row boundaries with zero
    ///   per-row alignment padding (`payload.len() == (total_tokens * 3).div_ceil(2)`).
    pub(crate) fn encode_rows_uniform<'a, R: RowSource<'a>>(
        &self,
        rows: &R,
        short2: &mut Short2Scratch,
        row_token_offsets: &mut Vec<u32>,
        payload: &mut Vec<u8>,
    ) {
        // Offsets are computed relative to `base_len` (`U8`) or a token count starting at 0 (`U12`),
        // so callers may append directly into a non-empty wire buffer.
        assert!(
            row_token_offsets.is_empty(),
            "callers pass a fresh offsets buffer so offsets start at token 0"
        );
        let base_len = payload.len();
        // RAII guard populates and restores `short2` to all `u16::MAX` even if encoding unwinds.
        let guard = short2.load_short2(&self.short2_entries);
        let lut: &[u16] = guard.lut();
        match self.symbol_table.width {
            SymbolWidth::U8 => {
                self.encode_rows_u8_uniform(rows, lut, base_len, row_token_offsets, payload);
            }
            SymbolWidth::U12 => {
                self.encode_rows_u12_uniform(rows, lut, row_token_offsets, payload);
            }
        }
        assert_eq!(
            row_token_offsets.len(),
            rows.len() + 1,
            "one token offset per row plus the end offset"
        );
        let total_tokens = row_token_offsets[rows.len()] as usize;
        assert_eq!(
            payload.len() - base_len,
            self.symbol_table.payload_byte_len(total_tokens),
            "the payload holds exactly the packed tokens the end offset counts"
        );
    }

    fn encode_rows_u8_uniform<'a, R: RowSource<'a>>(
        &self,
        rows: &R,
        lut: &[u16],
        base_len: usize,
        row_token_offsets: &mut Vec<u32>,
        payload: &mut Vec<u8>,
    ) {
        if self.long_prefixes.is_empty() {
            for row_index in 0..rows.len() {
                row_token_offsets.push(narrow(payload.len() - base_len));
                if let Some(row) = rows.row_opt(row_index) {
                    self.encode_u8_with(row, lut, payload);
                }
            }
        } else {
            for row_index in 0..rows.len() {
                row_token_offsets.push(narrow(payload.len() - base_len));
                if let Some(row) = rows.row_opt(row_index) {
                    if let Some((plen, lp_code)) =
                        self.long_prefixes.match_row(&self.symbol_table, row)
                    {
                        payload.push(narrow(self.checked_any_code(lp_code)));
                        self.encode_u8_with(&row[plen..], lut, payload);
                    } else {
                        self.encode_u8_with(row, lut, payload);
                    }
                }
            }
        }
        row_token_offsets.push(narrow(payload.len() - base_len));
    }

    fn encode_rows_u12_uniform<'a, R: RowSource<'a>>(
        &self,
        rows: &R,
        lut: &[u16],
        row_token_offsets: &mut Vec<u32>,
        payload: &mut Vec<u8>,
    ) {
        let mut pending = None;
        let mut total_tokens = 0u32;
        if self.long_prefixes.is_empty() {
            for row_index in 0..rows.len() {
                row_token_offsets.push(total_tokens);
                if let Some(row) = rows.row_opt(row_index) {
                    self.encode_u12_stream(row, lut, payload, &mut pending, &mut total_tokens);
                }
            }
        } else {
            for row_index in 0..rows.len() {
                row_token_offsets.push(total_tokens);
                if let Some(row) = rows.row_opt(row_index) {
                    let tail = if let Some((plen, lp_code)) =
                        self.long_prefixes.match_row(&self.symbol_table, row)
                    {
                        let lp_code = self.checked_any_code(lp_code);
                        if let Some(first) = pending.take() {
                            push_u12_pair(first, lp_code, payload);
                        } else {
                            pending = Some(lp_code);
                        }
                        total_tokens += 1;
                        &row[plen..]
                    } else {
                        row
                    };
                    self.encode_u12_stream(tail, lut, payload, &mut pending, &mut total_tokens);
                }
            }
        }
        row_token_offsets.push(total_tokens);
        if let Some(code) = pending {
            push_u12_single(code, payload);
        }
    }

    /// Write-side pair of the reader's `code < body_count` check for body tokens.
    #[inline(always)]
    fn checked_code(&self, code: u16) -> u16 {
        assert!(
            code < self.symbol_table.body_count(),
            "body symbol encoder callers check covers_all_bytes before encoding"
        );
        code
    }

    /// Write-side pair of the reader's `code < symbol_count` check for token-0 `LongPrefix`es.
    #[inline(always)]
    fn checked_any_code(&self, code: u16) -> u16 {
        assert!(
            code < self.symbol_table.symbol_count(),
            "long prefix code must be in bounds of SymbolTable::symbol_count()"
        );
        code
    }

    #[inline(always)]
    fn encode_u8_with(&self, source: &[u8], short2: &[u16], out: &mut Vec<u8>) {
        self.index.for_each_match(
            source,
            self.symbol_table.table16.as_slice(),
            &self.single,
            short2,
            |code| out.push(narrow(self.checked_code(code))),
        );
    }

    #[inline(always)]
    fn encode_u12_stream(
        &self,
        source: &[u8],
        short2: &[u16],
        out: &mut Vec<u8>,
        pending: &mut Option<u16>,
        total_tokens: &mut u32,
    ) {
        if source.is_empty() {
            return;
        }
        let mut position = 0usize;
        let mut pending_code = *pending;
        let mut token_count = *total_tokens;

        if let Some(first) = pending_code.take() {
            let (len, code) = if position + 8 <= source.len() {
                self.match_fast8(source, position, short2)
            } else {
                self.match_tail(source, position, short2)
            };
            position += len;
            push_u12_pair(first, self.checked_code(code), out);
            token_count += 1;
        }

        while position + 8 <= source.len() {
            let (len0, code0) = self.match_fast8(source, position, short2);
            let code0 = self.checked_code(code0);
            position += len0;
            if position + 8 <= source.len() {
                let (len1, code1) = self.match_fast8(source, position, short2);
                position += len1;
                push_u12_pair(code0, self.checked_code(code1), out);
                token_count += 2;
            } else {
                pending_code = Some(code0);
                token_count += 1;
                break;
            }
        }

        while position < source.len() {
            let (len, code) = self.match_tail(source, position, short2);
            let code = self.checked_code(code);
            position += len;
            token_count += 1;
            if let Some(first) = pending_code.take() {
                push_u12_pair(first, code, out);
            } else {
                pending_code = Some(code);
            }
        }

        *pending = pending_code;
        *total_tokens = token_count;
    }

    #[inline(always)]
    fn match_fast8(&self, source: &[u8], position: usize, short2: &[u16]) -> (usize, u16) {
        self.index.match_fast8_lut(
            source,
            position,
            &self.symbol_table.table16[..],
            &self.single,
            short2,
        )
    }

    #[inline(always)]
    fn match_tail(&self, source: &[u8], position: usize, short2: &[u16]) -> (usize, u16) {
        self.index
            .match_tail_lut(source, position, &self.single, short2)
    }
}

#[inline(always)]
fn push_u12_pair(code0: u16, code1: u16, out: &mut Vec<u8>) {
    // Codes are 12 bits (`checked_code`), packed LSB-first: 8 + 4 bits of `code0`, then
    // 4 + 8 bits of `code1`.
    out.push((code0 & 0xFF) as u8);
    out.push(((code0 >> 8) as u8) | (((code1 & 0x0F) as u8) << 4));
    out.push(((code1 >> 4) & 0xFF) as u8);
}

#[inline(always)]
fn push_u12_single(code: u16, out: &mut Vec<u8>) {
    out.push((code & 0xFF) as u8);
    out.push((code >> 8) as u8);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CodecConfig;

    #[test]
    fn single_slice_encode_matches_uniform_row_encode() {
        let rows: Vec<&[u8]> = vec![b"ababab_cdcdcd_efef"; 32];
        let slice = rows.as_slice();
        let mut scratch = super::super::EncodeScratch::default();
        let (_table, encoder) =
            SymbolTable::train_scaled(&slice, 0, &CodecConfig::default(), true, &mut scratch);

        let (mut offsets, mut payload) = (Vec::new(), Vec::new());
        encoder.encode_rows_uniform(&slice, scratch.short2_mut(), &mut offsets, &mut payload);

        let mut single = Vec::new();
        encoder.encode(rows[0], scratch.short2_mut(), &mut single);
        assert_eq!(single, &payload[offsets[0] as usize..offsets[1] as usize]);
    }
}
