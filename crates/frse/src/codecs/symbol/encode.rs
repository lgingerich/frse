//! Greedy O(1) zero-escape `U8` / `U12` encoder built on the shared [`PhraseIndex`].
//!
//! Both single-slice and batch uniform row encoding reuse the unified [`SymbolTrainScratch`] 64K
//! direct `[u16; 65536]` 2-byte LUT with sparse setup/teardown, emitting a continuous bit-packed
//! token stream for `U12`.

use std::sync::Arc;

use super::index::{PhraseIndex, read_le_prefix8};
use super::train::{SymbolScratchSlot, with_symbol_scratch};
use super::{SymbolTable, SymbolWidth};
use crate::util::input::RowSource;
use crate::util::narrow;

/// O(1) lossless 4-way cache-line `PhraseIndex` (+ overflow) zero-escape encoder.
#[derive(Debug, Clone)]
pub(crate) struct SymbolEncoder {
    symbol_table: Arc<SymbolTable>,
    /// Single-byte direct map (`byte -> code`). Valid for every byte present in the block.
    single: [u16; 256],
    /// 256-bit bitmap of bytes with a single-byte fallback code in `single`.
    covered_mask: [u64; 4],
    /// Raw 2-byte symbol list `(key16, code)` for sparse setup/teardown of the 64K LUT.
    short2_entries: Vec<(u16, u16)>,
    index: PhraseIndex,
}

impl SymbolEncoder {
    #[must_use]
    pub(crate) fn empty() -> Self {
        Self {
            symbol_table: Arc::new(SymbolTable::empty()),
            single: [u16::MAX; 256],
            covered_mask: [0; 4],
            short2_entries: Vec::new(),
            index: PhraseIndex::empty(),
        }
    }

    /// Build a [`SymbolEncoder`] sharing an [`Arc<SymbolTable>`] (zero phrase-buffer duplication).
    #[must_use]
    pub(crate) fn from_symbol_table(symbol_table: Arc<SymbolTable>) -> Self {
        if symbol_table.symbol_count == 0 {
            return Self {
                symbol_table,
                single: [u16::MAX; 256],
                covered_mask: [0; 4],
                short2_entries: Vec::new(),
                index: PhraseIndex::empty(),
            };
        }
        let symbol_count = usize::from(symbol_table.symbol_count);
        let mut single = [u16::MAX; 256];
        let mut covered_mask = [0u64; 4];
        let mut short2_entries: Vec<(u16, u16)> = Vec::with_capacity(symbol_count.min(512));
        let mut long_symbols: Vec<(u8, u16)> = Vec::with_capacity(symbol_count);

        for symbol_id in 0..symbol_table.symbol_count {
            let len = symbol_table.lens_pad[usize::from(symbol_id)];
            let entry = &symbol_table.table16[usize::from(symbol_id)];
            match len {
                1 => {
                    let byte = entry[0];
                    single[usize::from(byte)] = symbol_id;
                    covered_mask[usize::from(byte >> 6)] |= 1u64 << (byte & 63);
                }
                2 => {
                    let key = u16::from(entry[0]) | (u16::from(entry[1]) << 8);
                    short2_entries.push((key, symbol_id));
                }
                3.. => long_symbols.push((len, symbol_id)),
                0 => unreachable!("SymbolTable phrases are at least one byte long"),
            }
        }

        let index = PhraseIndex::build_from_symbol_table(&symbol_table, &mut long_symbols);
        Self {
            symbol_table,
            single,
            covered_mask,
            short2_entries,
            index,
        }
    }

    /// True if no dictionary symbols were trained for this encoder.
    #[inline]
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.symbol_table.symbol_count == 0
    }

    /// True iff all 256 byte values have a single-byte fallback code (always true for `U12` seeds).
    #[inline]
    #[must_use]
    pub(crate) fn covers_all_possible_bytes(&self) -> bool {
        self.covered_mask == [u64::MAX; 4]
    }

    /// True iff every byte bit set in `present` has a single-byte fallback code in this encoder.
    #[inline]
    #[must_use]
    pub(crate) fn covers_byte_mask(&self, present: [u64; 4]) -> bool {
        (0..4).all(|word| (present[word] & !self.covered_mask[word]) == 0)
    }

    /// True iff every byte in `source` has a single-byte fallback code in this encoder.
    #[inline]
    #[must_use]
    pub(crate) fn covers_all_bytes(&self, source: &[u8]) -> bool {
        self.covers_all_possible_bytes()
            || source
                .iter()
                .all(|&byte| self.single[usize::from(byte)] != u16::MAX)
    }

    /// True iff every byte in every valid row of `rows` has a single-byte fallback code.
    #[inline]
    #[must_use]
    pub(crate) fn covers_all_source<'a, R: RowSource<'a>>(&self, rows: &R) -> bool {
        if self.covers_all_possible_bytes() {
            return true;
        }
        for row_index in 0..rows.len() {
            if let Some(row) = rows.row_opt(row_index)
                && !self.covers_all_bytes(row)
            {
                return false;
            }
        }
        true
    }

    /// Encode a single contiguous slice `source` into `out` (clears `out` first), reusing the
    /// thread-local 64K 2-byte LUT with zero heap allocation.
    #[inline]
    pub(crate) fn encode(&self, source: &[u8], out: &mut Vec<u8>) {
        self.encode_with_scratch(source, out, None);
    }

    /// Encode a single contiguous slice `source` into `out` (clears `out` first) using an explicit
    /// or thread-local [`SymbolScratchSlot`].
    #[inline]
    pub(crate) fn encode_with_scratch(
        &self,
        source: &[u8],
        out: &mut Vec<u8>,
        scratch: Option<&mut SymbolScratchSlot>,
    ) {
        out.clear();
        with_symbol_scratch(scratch, |symbol_scratch| {
            let guard = symbol_scratch.load_short2(&self.short2_entries);
            let lut: &[u16] = guard.lut();
            match self.symbol_table.width {
                SymbolWidth::U8 => self.encode_u8_with(source, lut, out),
                SymbolWidth::U12 => {
                    let mut pending = None;
                    let mut total_tokens = 0u32;
                    self.encode_u12_stream(source, lut, out, &mut pending, &mut total_tokens);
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
        });
        if source.is_empty() {
            assert!(out.is_empty(), "an empty source encodes to no tokens");
        }
    }

    /// Count tokens for a single slice without allocating an output payload buffer.
    #[inline]
    pub(crate) fn count_slice_tokens(
        &self,
        source: &[u8],
        scratch: Option<&mut SymbolScratchSlot>,
    ) -> usize {
        if source.is_empty() {
            return 0;
        }
        with_symbol_scratch(scratch, |symbol_scratch| {
            let guard = symbol_scratch.load_short2(&self.short2_entries);
            let lut: &[u16] = guard.lut();
            self.count_tokens_with_lut(source, lut)
        })
    }

    /// Record per-row token offsets without materializing an encoded payload buffer.
    pub(crate) fn count_rows_uniform<'a, R: RowSource<'a>>(
        &self,
        rows: &R,
        row_token_offsets: &mut Vec<u32>,
        scratch: Option<&mut SymbolScratchSlot>,
    ) {
        assert!(
            row_token_offsets.is_empty(),
            "callers pass a fresh offsets buffer so offsets start at token 0"
        );
        with_symbol_scratch(scratch, |symbol_scratch| {
            let guard = symbol_scratch.load_short2(&self.short2_entries);
            let lut: &[u16] = guard.lut();
            let mut total_tokens = 0u32;
            for row_index in 0..rows.len() {
                row_token_offsets.push(total_tokens);
                if let Some(row) = rows.row_opt(row_index) {
                    total_tokens += narrow::<u32, _>(self.count_tokens_with_lut(row, lut));
                }
            }
            row_token_offsets.push(total_tokens);
        });
    }

    #[inline(always)]
    fn count_tokens_with_lut(&self, source: &[u8], short2: &[u16]) -> usize {
        let mut tokens = 0usize;
        let mut position = 0usize;
        while position + 8 <= source.len() {
            let (len, code) = self.match_fast8(source, position, short2);
            let _ = self.checked_code(code);
            tokens += 1;
            position += len;
        }
        while position < source.len() {
            let (len, code) = self.match_tail(source, position, short2);
            let _ = self.checked_code(code);
            tokens += 1;
            position += len;
        }
        tokens
    }

    /// Batch-encode all rows of a uniform `Symbol` block using the unified 1-load direct
    /// `[u16; 65536]` 2-byte LUT (zero heap alloc, sparse setup/teardown).
    ///
    /// When `scratch` is `Some`, uses the caller-provided [`SymbolTrainScratch`] with zero TLS
    /// access.
    ///
    /// Records **token offsets** (`row_count + 1` entries) in `row_token_offsets`:
    /// - for `SymbolWidth::U8`, 1 token == 1 byte (`payload.len() == total_tokens`);
    /// - for `SymbolWidth::U12`, tokens are packed continuously across row boundaries with zero
    ///   per-row alignment padding (`payload.len() == (total_tokens * 3).div_ceil(2)`).
    pub(crate) fn encode_rows_uniform<'a, R: RowSource<'a>>(
        &self,
        rows: &R,
        row_token_offsets: &mut Vec<u32>,
        payload: &mut Vec<u8>,
        scratch: Option<&mut SymbolScratchSlot>,
    ) {
        // Offsets are computed from `payload.len()` (`U8`) or a token count starting at 0 (`U12`).
        assert!(
            row_token_offsets.is_empty(),
            "callers pass a fresh offsets buffer so offsets start at token 0"
        );
        assert!(
            payload.is_empty(),
            "callers pass a fresh payload buffer so offsets count only this block's tokens"
        );
        with_symbol_scratch(scratch, |symbol_scratch| {
            // RAII guard populates and restores `short2` to all `u16::MAX` even if encoding unwinds.
            let guard = symbol_scratch.load_short2(&self.short2_entries);
            let lut: &[u16] = guard.lut();
            match self.symbol_table.width {
                SymbolWidth::U8 => {
                    for row_index in 0..rows.len() {
                        row_token_offsets.push(narrow(payload.len()));
                        if let Some(row) = rows.row_opt(row_index) {
                            self.encode_u8_with(row, lut, payload);
                        }
                    }
                    row_token_offsets.push(narrow(payload.len()));
                }
                SymbolWidth::U12 => {
                    let mut pending = None;
                    let mut total_tokens = 0u32;
                    for row_index in 0..rows.len() {
                        row_token_offsets.push(total_tokens);
                        if let Some(row) = rows.row_opt(row_index) {
                            self.encode_u12_stream(
                                row,
                                lut,
                                payload,
                                &mut pending,
                                &mut total_tokens,
                            );
                        }
                    }
                    row_token_offsets.push(total_tokens);
                    if let Some(code) = pending {
                        push_u12_single(code, payload);
                    }
                }
            }
        });
        assert_eq!(
            row_token_offsets.len(),
            rows.len() + 1,
            "one token offset per row plus the end offset"
        );
        let total_tokens = row_token_offsets[rows.len()] as usize;
        assert_eq!(
            payload.len(),
            self.symbol_table.payload_byte_len(total_tokens),
            "the payload holds exactly the packed tokens the end offset counts"
        );
    }

    /// Write-side pair of the reader's `code < symbol_count` check: `u16::MAX` from `single`
    /// means the byte has no code, and emitting it would corrupt the stream.
    #[inline(always)]
    fn checked_code(&self, code: u16) -> u16 {
        assert!(
            code < self.symbol_table.symbol_count,
            "symbol encoder callers check covers_all_bytes before encoding"
        );
        code
    }

    #[inline(always)]
    fn encode_u8_with(&self, source: &[u8], short2: &[u16], out: &mut Vec<u8>) {
        if source.is_empty() {
            return;
        }
        let mut position = 0usize;
        while position + 8 <= source.len() {
            let (len, code) = self.match_fast8(source, position, short2);
            out.push(narrow(self.checked_code(code)));
            position += len;
        }
        while position < source.len() {
            let (len, code) = self.match_tail(source, position, short2);
            out.push(narrow(self.checked_code(code)));
            position += len;
        }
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
        let word = u64::from_le_bytes([
            source[position],
            source[position + 1],
            source[position + 2],
            source[position + 3],
            source[position + 4],
            source[position + 5],
            source[position + 6],
            source[position + 7],
        ]);
        if let Some(hit) =
            self.index
                .match_fast8(word, source, position, &self.symbol_table.table16[..])
        {
            return hit;
        }
        let pair_code = short2[(word & 0xFFFF) as usize];
        if pair_code != u16::MAX {
            return (2, pair_code);
        }
        (1, self.single[(word & 0xFF) as usize])
    }

    #[inline(always)]
    fn match_tail(&self, source: &[u8], position: usize, short2: &[u16]) -> (usize, u16) {
        let remaining = source.len() - position;
        if remaining >= 3 {
            let word = read_le_prefix8(&source[position..]);
            if let Some(hit) = self.index.match_tail(word, remaining) {
                return hit;
            }
            let pair_code = short2[(word & 0xFFFF) as usize];
            if pair_code != u16::MAX {
                return (2, pair_code);
            }
        } else if remaining == 2 {
            let key = usize::from(source[position]) | (usize::from(source[position + 1]) << 8);
            let pair_code = short2[key];
            if pair_code != u16::MAX {
                return (2, pair_code);
            }
        } else {
            // One byte left: only a single-byte code fits.
        }
        (1, self.single[usize::from(source[position])])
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
        let (_table, encoder) = SymbolTable::train_scaled(&slice, 0, &CodecConfig::default(), None);

        let (mut offsets, mut payload) = (Vec::new(), Vec::new());
        encoder.encode_rows_uniform(&slice, &mut offsets, &mut payload, None);

        let mut single = Vec::new();
        encoder.encode(rows[0], &mut single);
        assert_eq!(single, &payload[offsets[0] as usize..offsets[1] as usize]);
    }
}
