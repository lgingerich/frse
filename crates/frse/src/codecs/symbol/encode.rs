//! Greedy O(1) zero-escape `U8` / `U12` encoder built on the shared [`PhraseIndex`].
//!
//! Both single-slice and batch uniform row encoding reuse the caller-owned [`Short2Scratch`] 64K
//! direct `[u16; 65536]` 2-byte LUT with sparse setup/teardown, emitting a continuous bit-packed
//! token stream for `U12`.

use std::ops::ControlFlow;
use std::sync::Arc;

use super::index::{IndexBuildScratch, PhraseIndex, Short2Lut, Short2Scratch};
use super::{SYMBOLS_MAX, SymbolTable, SymbolWidth};
use crate::util::bytes::PrefixHashMatcher;
use crate::util::input::{RowSource, for_each_row_batch, try_for_each_row_batch};
use crate::util::narrow;

/// Owned, immutable, `Send + Sync` phrase encoder tables built once from a [`SymbolTable`] and
/// cached in memory across pages inside [`FrseEncoder`](crate::FrseEncoder).
#[derive(Debug)]
pub(crate) struct PreparedSymbolEncoder {
    symbol_table: Arc<SymbolTable>,
    single: [u16; 256],
    present_bytes: [u64; 4],
    short2_entries: Box<[(u16, u16)]>,
    index: PhraseIndex,
    long_prefixes: PrefixHashMatcher,
}

impl PreparedSymbolEncoder {
    /// Build owned phrase lookup tables and byte-coverage bitmask from `symbol_table`.
    #[must_use]
    pub(crate) fn from_table(symbol_table: Arc<SymbolTable>) -> Self {
        let body_count_u16 = symbol_table.body_count();
        let body_count = usize::from(body_count_u16);
        let mut single = [u16::MAX; 256];
        let mut present_bytes = [0u64; 4];
        let mut short2_entries: Vec<(u16, u16)> = if symbol_table.len_max > 1 {
            Vec::with_capacity(body_count.min(512))
        } else {
            Vec::new()
        };
        for symbol_id in 0..body_count_u16 {
            let entry = symbol_table.phrase(usize::from(symbol_id));
            match entry.len() {
                1 => {
                    let byte = entry[0];
                    single[usize::from(byte)] = symbol_id;
                    present_bytes[usize::from(byte >> 6)] |= 1u64 << (byte & 63);
                }
                2 => {
                    let key = u16::from(entry[0]) | (u16::from(entry[1]) << 8);
                    short2_entries.push((key, symbol_id));
                }
                3.. => {}
                0 => unreachable!("SymbolTable body phrases are at least one byte long"),
            }
        }
        let buckets = body_count.next_power_of_two().clamp(64, SYMBOLS_MAX);
        let mut index = PhraseIndex::with_buckets(buckets);
        if symbol_table.len_max >= 3 {
            let mut scratch = IndexBuildScratch::new();
            index.rebuild_from_phrases(
                &mut scratch,
                None,
                (0..body_count_u16)
                    .map(|code| (code, 0u32, symbol_table.phrase(usize::from(code)))),
                &*symbol_table,
            );
        }
        let long_prefixes =
            PrefixHashMatcher::build(usize::from(symbol_table.prefix_count()), |pi| {
                symbol_table.long_prefix(pi)
            });
        Self {
            symbol_table,
            single,
            present_bytes,
            short2_entries: short2_entries.into_boxed_slice(),
            index,
            long_prefixes,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn table(&self) -> &SymbolTable {
        &self.symbol_table
    }

    #[inline]
    #[must_use]
    const fn covers_all_bytes(&self) -> bool {
        self.present_bytes[0] == u64::MAX
            && self.present_bytes[1] == u64::MAX
            && self.present_bytes[2] == u64::MAX
            && self.present_bytes[3] == u64::MAX
    }

    /// True iff every byte present across `rows` has a single-byte fallback in this dictionary.
    #[must_use]
    pub(crate) fn covers_rows<'r>(&self, rows: &dyn RowSource<'r>) -> bool {
        if self.covers_all_bytes() {
            return true;
        }
        try_for_each_row_batch(rows, |_, batch| {
            for &row_opt in batch {
                if let Some(row) = row_opt {
                    for &b in row {
                        if self.single[usize::from(b)] == u16::MAX {
                            return ControlFlow::Break(());
                        }
                    }
                }
            }
            ControlFlow::Continue(())
        })
        .is_continue()
    }

    /// Probe a small stratified sample of `rows` (~4 KiB / up to 64 valid non-empty rows, capped
    /// at 256 row visits so 99.9%-NULL pages stay `O(1)`) to reject uncovered bytes and severe
    /// distribution drift before committing to a full-page cached encode.
    ///
    /// Returns `None` if an uncovered byte is encountered; otherwise returns
    /// `Some((sample_raw_bytes, sample_stream_bytes))`.
    #[must_use]
    pub(crate) fn probe_sample<'r>(
        &self,
        rows: &dyn RowSource<'r>,
        allow_long_prefixes: bool,
        short2: &mut Short2Scratch,
    ) -> Option<(usize, usize)> {
        const TARGET_ROWS: usize = 64;
        const TARGET_BYTES: usize = 4 * 1024;
        const MAX_VISITS: usize = 256;

        let n = rows.len();
        if n == 0 {
            return Some((0, 0));
        }
        let lp =
            (allow_long_prefixes && !self.long_prefixes.is_empty()).then_some(&self.long_prefixes);
        let view = EncodeView {
            symbol_table: &self.symbol_table,
            single: &self.single,
            index: &self.index,
            long_prefixes: lp,
        };
        let guard = short2.load_short2(&self.short2_entries);
        let lut = guard.lut();
        let step = (n / TARGET_ROWS).max(1);
        let mut sample_raw = 0usize;
        let mut sample_tokens = 0usize;
        let mut sampled_rows = 0usize;
        let mut visits = 0usize;
        let mut idx = 0usize;
        while idx < n
            && sampled_rows < TARGET_ROWS
            && sample_raw < TARGET_BYTES
            && visits < MAX_VISITS
        {
            visits += 1;
            if let Some(row) = rows.row_opt(idx)
                && !row.is_empty()
            {
                let tokens = view.try_count_row_tokens(row, lut)?;
                sample_raw += row.len();
                sample_tokens += tokens;
                sampled_rows += 1;
            }
            idx = idx.saturating_add(step);
        }
        Some((
            sample_raw,
            self.symbol_table.payload_byte_len(sample_tokens),
        ))
    }

    /// Encode `rows` into `row_token_offsets` and `payload` reusing caller-owned `short2`.
    /// When `allow_long_prefixes` is `false` (required for `Delta16`), token-0 `LongPrefix`
    /// matching is suppressed so every emitted code stays strictly `< body_count`.
    pub(crate) fn encode_rows_uniform<'r>(
        &self,
        rows: &dyn RowSource<'r>,
        allow_long_prefixes: bool,
        short2: &mut Short2Scratch,
        row_token_offsets: &mut Vec<u32>,
        payload: &mut Vec<u8>,
    ) {
        let lp =
            (allow_long_prefixes && !self.long_prefixes.is_empty()).then_some(&self.long_prefixes);
        let view = EncodeView {
            symbol_table: &self.symbol_table,
            single: &self.single,
            index: &self.index,
            long_prefixes: lp,
        };
        view.encode_rows_uniform(
            rows,
            &self.short2_entries,
            short2,
            row_token_offsets,
            payload,
        );
    }
}

/// Borrowed zero-allocation encoder core shared by [`SymbolEncoder`] and
/// [`PreparedSymbolEncoder`].
#[derive(Clone, Copy)]
struct EncodeView<'a> {
    symbol_table: &'a SymbolTable,
    single: &'a [u16; 256],
    index: &'a PhraseIndex,
    long_prefixes: Option<&'a PrefixHashMatcher>,
}

impl<'a> EncodeView<'a> {
    fn encode_rows_uniform<'r>(
        self,
        rows: &dyn RowSource<'r>,
        short2_entries: &[(u16, u16)],
        short2: &mut Short2Scratch,
        row_token_offsets: &mut Vec<u32>,
        payload: &mut Vec<u8>,
    ) {
        assert!(
            row_token_offsets.is_empty(),
            "callers pass a fresh offsets buffer so offsets start at token 0"
        );
        let base_len = payload.len();
        let guard = short2.load_short2(short2_entries);
        let lut = guard.lut();
        match self.symbol_table.width {
            SymbolWidth::U8 => {
                self.encode_rows_u8_uniform(rows, lut, base_len, row_token_offsets, payload);
            }
            SymbolWidth::U9 => {
                self.encode_rows_bitpacked_uniform::<9>(rows, lut, row_token_offsets, payload);
            }
            SymbolWidth::U10 => {
                self.encode_rows_bitpacked_uniform::<10>(rows, lut, row_token_offsets, payload);
            }
            SymbolWidth::U11 => {
                self.encode_rows_bitpacked_uniform::<11>(rows, lut, row_token_offsets, payload);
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
}

/// Read-only phrase tables backing [`SymbolEncoder`], split from `&mut Short2Scratch` so
/// [`Short2LutGuard`](super::index::Short2LutGuard) can borrow `short2` mutably while encoding.
#[derive(Debug)]
struct EncoderTables<'a> {
    symbol_table: Arc<SymbolTable>,
    /// Single-byte direct map (`byte -> code`). Valid for every byte present in the block.
    single: [u16; 256],
    /// Raw 2-byte symbol list `(key16, code)` for sparse setup/teardown of the 64K LUT.
    short2_entries: Vec<(u16, u16)>,
    index: &'a PhraseIndex,
    long_prefixes: PrefixHashMatcher,
}

/// O(1) lossless 4-way cache-line `PhraseIndex` (+ overflow) zero-escape encoder, plus an optional
/// token-0 `LongPrefix` matcher when `symbol_table.has_long_prefixes()`.
///
/// Borrows the caller's [`PhraseIndex`] and [`Short2Scratch`] from [`super::EncodeScratch`] so
/// per-block encoding never allocates a `PhraseIndex` or `IndexBuildScratch` on the heap, and the
/// borrow checker statically prevents mutating the scratch while the encoder is live.
#[derive(Debug)]
pub(crate) struct SymbolEncoder<'a> {
    tables: EncoderTables<'a>,
    short2: &'a mut Short2Scratch,
}

impl<'a> SymbolEncoder<'a> {
    /// Wrap a finalized [`SymbolTable`] with the already-populated `index` and clean `short2`
    /// borrowed from [`super::EncodeScratch`].
    #[must_use]
    pub(super) fn from_prepared(
        symbol_table: Arc<SymbolTable>,
        index: &'a PhraseIndex,
        short2: &'a mut Short2Scratch,
    ) -> Self {
        let body_count_u16 = symbol_table.body_count();
        let body_count = usize::from(body_count_u16);
        let mut single = [u16::MAX; 256];
        let mut short2_entries: Vec<(u16, u16)> = if symbol_table.len_max > 1 {
            Vec::with_capacity(body_count.min(512))
        } else {
            Vec::new()
        };

        for symbol_id in 0..body_count_u16 {
            let entry = symbol_table.phrase(usize::from(symbol_id));
            match entry.len() {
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

        let long_prefixes =
            PrefixHashMatcher::build(usize::from(symbol_table.prefix_count()), |pi| {
                symbol_table.long_prefix(pi)
            });
        Self {
            tables: EncoderTables {
                symbol_table,
                single,
                short2_entries,
                index,
                long_prefixes,
            },
            short2,
        }
    }

    /// Encode a single contiguous slice `source` into `out` (clears `out` first), reusing
    /// `short2` with zero heap allocation.
    #[cfg(test)]
    #[inline]
    pub(crate) fn encode(&mut self, source: &[u8], out: &mut Vec<u8>) {
        out.clear();
        let guard = self.short2.load_short2(&self.tables.short2_entries);
        self.tables
            .as_view()
            .encode_with_lut(source, guard.lut(), out);
    }

    /// Batch-encode all rows of a uniform `Symbol` block using the unified 1-load direct
    /// `[u16; 65536]` 2-byte LUT (zero heap alloc, sparse setup/teardown).
    ///
    /// Records **token offsets** (`row_count + 1` entries) in `row_token_offsets`:
    /// - for `SymbolWidth::U8`, 1 token == 1 byte (`payload.len() == total_tokens`);
    /// - for `SymbolWidth::U12`, tokens are packed continuously across row boundaries with zero
    ///   per-row alignment padding (`payload.len() == (total_tokens * 3).div_ceil(2)`).
    pub(crate) fn encode_rows_uniform<'r>(
        &mut self,
        rows: &dyn RowSource<'r>,
        row_token_offsets: &mut Vec<u32>,
        payload: &mut Vec<u8>,
    ) {
        self.tables.as_view().encode_rows_uniform(
            rows,
            &self.tables.short2_entries,
            self.short2,
            row_token_offsets,
            payload,
        );
    }
}

impl EncoderTables<'_> {
    #[inline]
    fn as_view(&self) -> EncodeView<'_> {
        EncodeView {
            symbol_table: &self.symbol_table,
            single: &self.single,
            index: self.index,
            long_prefixes: (!self.long_prefixes.is_empty()).then_some(&self.long_prefixes),
        }
    }
}

impl EncodeView<'_> {
    #[inline(always)]
    fn match_long_prefix(&self, lp: &PrefixHashMatcher, row: &[u8]) -> Option<(usize, u16)> {
        lp.match_row(row, |pi| self.symbol_table.long_prefix(pi))
            .map(|(plen, pi)| (plen, self.symbol_table.body_count() + narrow::<u16, _>(pi)))
    }

    #[cfg(test)]
    #[inline]
    fn encode_with_lut(&self, source: &[u8], lut: Short2Lut<'_>, out: &mut Vec<u8>) {
        match self.symbol_table.width {
            SymbolWidth::U8 => {
                if let Some(lp) = self.long_prefixes
                    && let Some((plen, lp_code)) = self.match_long_prefix(lp, source)
                {
                    out.push(narrow(self.checked_any_code(lp_code)));
                    self.encode_u8_with(&source[plen..], lut, out);
                } else {
                    self.encode_u8_with(source, lut, out);
                }
            }
            SymbolWidth::U9 | SymbolWidth::U10 | SymbolWidth::U11 => {
                self.encode_bitpacked_single_with_lut(source, lut, out);
            }
            SymbolWidth::U12 => {
                let mut pending = None;
                let mut total_tokens = 0u32;
                let tail = if let Some(lp) = self.long_prefixes
                    && let Some((plen, lp_code)) = self.match_long_prefix(lp, source)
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

    #[cfg(test)]
    fn encode_bitpacked_single_with_lut(
        &self,
        source: &[u8],
        lut: Short2Lut<'_>,
        out: &mut Vec<u8>,
    ) {
        let mut acc = 0u64;
        let mut bits = 0u32;
        let mut total_tokens = 0u32;
        let w: u32 = narrow(self.symbol_table.width.bits());
        let tail = if let Some(lp) = self.long_prefixes
            && let Some((plen, lp_code)) = self.match_long_prefix(lp, source)
        {
            acc |= u64::from(self.checked_any_code(lp_code));
            bits = w;
            total_tokens = 1;
            &source[plen..]
        } else {
            source
        };
        match self.symbol_table.width {
            SymbolWidth::U9 => self.encode_bitpacked_stream::<9>(
                tail,
                lut,
                out,
                (&mut acc, &mut bits, &mut total_tokens),
            ),
            SymbolWidth::U10 => self.encode_bitpacked_stream::<10>(
                tail,
                lut,
                out,
                (&mut acc, &mut bits, &mut total_tokens),
            ),
            SymbolWidth::U11 => self.encode_bitpacked_stream::<11>(
                tail,
                lut,
                out,
                (&mut acc, &mut bits, &mut total_tokens),
            ),
            _ => unreachable!(),
        }
        flush_bitpacked_tail(acc, bits, out);
        assert_eq!(
            out.len(),
            self.symbol_table.payload_byte_len(total_tokens as usize),
            "packed tokens pack W bits each"
        );
    }

    #[inline(never)]
    fn encode_rows_u8_uniform<'a>(
        &self,
        rows: &dyn RowSource<'a>,
        lut: Short2Lut<'_>,
        base_len: usize,
        row_token_offsets: &mut Vec<u32>,
        payload: &mut Vec<u8>,
    ) {
        if let Some(lp) = self.long_prefixes {
            for_each_row_batch(rows, |_, batch| {
                for &row_opt in batch {
                    row_token_offsets.push(narrow(payload.len() - base_len));
                    if let Some(row) = row_opt {
                        if let Some((plen, lp_code)) = self.match_long_prefix(lp, row) {
                            payload.push(narrow(self.checked_any_code(lp_code)));
                            self.encode_u8_with(&row[plen..], lut, payload);
                        } else {
                            self.encode_u8_with(row, lut, payload);
                        }
                    }
                }
            });
        } else {
            for_each_row_batch(rows, |_, batch| {
                for &row_opt in batch {
                    row_token_offsets.push(narrow(payload.len() - base_len));
                    if let Some(row) = row_opt {
                        self.encode_u8_with(row, lut, payload);
                    }
                }
            });
        }
        row_token_offsets.push(narrow(payload.len() - base_len));
    }

    #[inline(never)]
    fn encode_rows_bitpacked_uniform<'a, const W: usize>(
        &self,
        rows: &dyn RowSource<'a>,
        lut: Short2Lut<'_>,
        row_token_offsets: &mut Vec<u32>,
        payload: &mut Vec<u8>,
    ) {
        let mut acc = 0u64;
        let mut bits = 0u32;
        let mut total_tokens = 0u32;
        let w_u32: u32 = narrow(W);
        if let Some(lp) = self.long_prefixes {
            for_each_row_batch(rows, |_, batch| {
                for &row_opt in batch {
                    row_token_offsets.push(total_tokens);
                    if let Some(row) = row_opt {
                        let tail = if let Some((plen, lp_code)) = self.match_long_prefix(lp, row) {
                            let code = self.checked_any_code(lp_code);
                            acc |= u64::from(code) << bits;
                            bits += w_u32;
                            if bits >= 32 {
                                payload.extend_from_slice(&crate::util::low_u32(acc).to_le_bytes());
                                acc >>= 32;
                                bits -= 32;
                            }
                            total_tokens += 1;
                            &row[plen..]
                        } else {
                            row
                        };
                        self.encode_bitpacked_stream::<W>(
                            tail,
                            lut,
                            payload,
                            (&mut acc, &mut bits, &mut total_tokens),
                        );
                    }
                }
            });
        } else {
            for_each_row_batch(rows, |_, batch| {
                for &row_opt in batch {
                    row_token_offsets.push(total_tokens);
                    if let Some(row) = row_opt {
                        self.encode_bitpacked_stream::<W>(
                            row,
                            lut,
                            payload,
                            (&mut acc, &mut bits, &mut total_tokens),
                        );
                    }
                }
            });
        }
        row_token_offsets.push(total_tokens);
        flush_bitpacked_tail(acc, bits, payload);
    }

    #[inline(always)]
    fn encode_bitpacked_stream<const W: usize>(
        &self,
        source: &[u8],
        short2: Short2Lut<'_>,
        out: &mut Vec<u8>,
        (acc_ref, bits_ref, total_tokens): (&mut u64, &mut u32, &mut u32),
    ) {
        if source.is_empty() {
            return;
        }
        out.reserve((source.len() * W).div_ceil(8) + 4);
        let body_count = self.symbol_table.body_count();
        let w_u32: u32 = narrow(W);
        let mut position = 0usize;
        let mut acc = *acc_ref;
        let mut bits = *bits_ref;
        let mut token_count = *total_tokens;

        while position + 8 <= source.len() {
            let (len, code) = self.match_fast8(source, position, short2);
            assert!(
                code < body_count,
                "body symbol encoder callers check covers_all_bytes before encoding"
            );
            position += len;
            acc |= u64::from(code) << bits;
            bits += w_u32;
            if bits >= 32 {
                out.extend_from_slice(&crate::util::low_u32(acc).to_le_bytes());
                acc >>= 32;
                bits -= 32;
            }
            token_count += 1;
        }
        while position < source.len() {
            let (len, code) = self.match_tail(source, position, short2);
            let code = self.checked_code(code);
            position += len;
            acc |= u64::from(code) << bits;
            bits += w_u32;
            if bits >= 32 {
                out.extend_from_slice(&crate::util::low_u32(acc).to_le_bytes());
                acc >>= 32;
                bits -= 32;
            }
            token_count += 1;
        }
        *acc_ref = acc;
        *bits_ref = bits;
        *total_tokens = token_count;
    }

    #[inline(never)]
    fn encode_rows_u12_uniform<'a>(
        &self,
        rows: &dyn RowSource<'a>,
        lut: Short2Lut<'_>,
        row_token_offsets: &mut Vec<u32>,
        payload: &mut Vec<u8>,
    ) {
        let mut pending = None;
        let mut total_tokens = 0u32;
        if let Some(lp) = self.long_prefixes {
            for_each_row_batch(rows, |_, batch| {
                for &row_opt in batch {
                    row_token_offsets.push(total_tokens);
                    if let Some(row) = row_opt {
                        let tail = if let Some((plen, lp_code)) = self.match_long_prefix(lp, row) {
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
            });
        } else {
            for_each_row_batch(rows, |_, batch| {
                for &row_opt in batch {
                    row_token_offsets.push(total_tokens);
                    if let Some(row) = row_opt {
                        self.encode_u12_stream(row, lut, payload, &mut pending, &mut total_tokens);
                    }
                }
            });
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
    fn encode_u8_with(&self, source: &[u8], short2: Short2Lut<'_>, out: &mut Vec<u8>) {
        let body_count = self.symbol_table.body_count();
        assert!(
            body_count <= 256,
            "U8 symbol table has at most 256 body codes"
        );
        out.reserve(source.len());
        self.index.for_each_match(
            source,
            self.symbol_table.table16.as_slice(),
            self.single,
            short2,
            |code| {
                assert!(
                    code < body_count,
                    "body symbol encoder callers check covers_all_bytes before encoding"
                );
                out.push((code & 0xFF) as u8);
            },
        );
    }

    #[inline(always)]
    fn encode_u12_stream(
        &self,
        source: &[u8],
        short2: Short2Lut<'_>,
        out: &mut Vec<u8>,
        pending: &mut Option<u16>,
        total_tokens: &mut u32,
    ) {
        if source.is_empty() {
            return;
        }
        // Each byte emits at most one 12-bit token; together with an optional pending token,
        // `encode_u12_stream` emits at most `source.len().div_ceil(2) * 3` bytes as pairs.
        out.reserve(source.len().div_ceil(2) * 3);
        let body_count = self.symbol_table.body_count();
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
            position += len0;
            if position + 8 <= source.len() {
                let (len1, code1) = self.match_fast8(source, position, short2);
                position += len1;
                assert!(
                    code0.max(code1) < body_count,
                    "body symbol encoder callers check covers_all_bytes before encoding"
                );
                push_u12_pair(code0, code1, out);
                token_count += 2;
            } else {
                pending_code = Some(self.checked_code(code0));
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

    /// Count tokens for one row without writing output, returning `None` immediately if any byte
    /// lacks a single-byte fallback (`u16::MAX`).
    fn try_count_row_tokens(&self, row: &[u8], short2: Short2Lut<'_>) -> Option<usize> {
        let mut tokens = 0usize;
        let tail = if let Some(lp) = self.long_prefixes
            && let Some((plen, _)) = self.match_long_prefix(lp, row)
        {
            tokens = 1;
            &row[plen..]
        } else {
            row
        };
        let mut pos = 0usize;
        while pos + 8 <= tail.len() {
            let (len, code) = self.match_fast8(tail, pos, short2);
            if code == u16::MAX {
                return None;
            }
            pos += len;
            tokens += 1;
        }
        while pos < tail.len() {
            let (len, code) = self.match_tail(tail, pos, short2);
            if code == u16::MAX {
                return None;
            }
            pos += len;
            tokens += 1;
        }
        Some(tokens)
    }

    #[inline(always)]
    fn match_fast8(&self, source: &[u8], position: usize, short2: Short2Lut<'_>) -> (usize, u16) {
        self.index
            .match_fast8_lut(source, position, self.symbol_table, self.single, short2)
    }

    #[inline(always)]
    fn match_tail(&self, source: &[u8], position: usize, short2: Short2Lut<'_>) -> (usize, u16) {
        self.index
            .match_tail_lut(source, position, self.single, short2)
    }
}

#[inline(always)]
fn push_u12_pair(code0: u16, code1: u16, out: &mut Vec<u8>) {
    // Codes are 12 bits (`checked_code`), packed LSB-first: 8 + 4 bits of `code0`, then
    // 4 + 8 bits of `code1`.
    let b0 = (code0 & 0xFF) as u8;
    let b1 = ((code0 >> 8) as u8) | (((code1 & 0x0F) as u8) << 4);
    let b2 = ((code1 >> 4) & 0xFF) as u8;
    out.extend_from_slice(&[b0, b1, b2]);
}

#[inline(always)]
fn push_u12_single(code: u16, out: &mut Vec<u8>) {
    out.extend_from_slice(&[(code & 0xFF) as u8, (code >> 8) as u8]);
}

#[inline(always)]
fn flush_bitpacked_tail(mut acc: u64, mut bits: u32, out: &mut Vec<u8>) {
    while bits > 0 {
        out.push((acc & 0xFF) as u8);
        acc >>= 8;
        bits = bits.saturating_sub(8);
    }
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
        let (_table, mut encoder) =
            SymbolTable::train(&slice, &CodecConfig::default(), true, &mut scratch);

        let (mut offsets, mut payload) = (Vec::new(), Vec::new());
        encoder.encode_rows_uniform(&slice, &mut offsets, &mut payload);

        let mut single = Vec::new();
        encoder.encode(rows[0], &mut single);
        assert_eq!(single, &payload[offsets[0] as usize..offsets[1] as usize]);
    }
}
