//! Greedy O(1) zero-escape `U8` / `U12` encoder built on the shared [`PhraseIndex`].

use std::ops::ControlFlow;
use std::sync::Arc;

use super::index::{IndexBuildScratch, PhraseIndex, Short2Lut, Short2Scratch};
use super::{SYMBOLS_MAX, SymbolTable, SymbolWidth};
use crate::util::bytes::PrefixHashMatcher;
use crate::util::input::{RowSource, try_for_each_row_batch};
use crate::util::narrow;

/// Shared immutable encoder tables backing both [`PreparedSymbolEncoder`] and [`SymbolEncoder`].
#[derive(Debug)]
struct SymbolEncoderCore {
    symbol_table: Arc<SymbolTable>,
    single: [u16; 256],
    short2_entries: Box<[(u16, u16)]>,
    long_prefixes: PrefixHashMatcher,
}

impl SymbolEncoderCore {
    fn from_table(symbol_table: Arc<SymbolTable>) -> Self {
        let body_count_u16 = symbol_table.body_count();
        let mut single = [u16::MAX; 256];
        let mut short2_entries: Vec<(u16, u16)> = if symbol_table.len_max > 1 {
            Vec::with_capacity(usize::from(body_count_u16).min(512))
        } else {
            Vec::new()
        };
        for symbol_id in 0..body_count_u16 {
            let entry = symbol_table.phrase(usize::from(symbol_id));
            match entry.len() {
                1 => single[usize::from(entry[0])] = symbol_id,
                2 => short2_entries
                    .push((u16::from(entry[0]) | (u16::from(entry[1]) << 8), symbol_id)),
                3.. => {}
                0 => unreachable!("SymbolTable body phrases are at least one byte long"),
            }
        }
        let long_prefixes =
            PrefixHashMatcher::build(usize::from(symbol_table.prefix_count()), |pi| {
                symbol_table.long_prefix(pi)
            });
        Self {
            symbol_table,
            single,
            short2_entries: short2_entries.into_boxed_slice(),
            long_prefixes,
        }
    }

    #[inline]
    fn as_view<'a>(&'a self, index: &'a PhraseIndex, allow_long_prefixes: bool) -> EncodeView<'a> {
        EncodeView {
            core: self,
            index,
            long_prefixes: (allow_long_prefixes && !self.long_prefixes.is_empty())
                .then_some(&self.long_prefixes),
        }
    }
}

/// Owned, immutable, `Send + Sync` phrase encoder tables built once from a [`SymbolTable`] and
/// cached in memory across pages inside [`FrseEncoder`](crate::FrseEncoder).
#[derive(Debug)]
pub(crate) struct PreparedSymbolEncoder {
    core: SymbolEncoderCore,
    index: PhraseIndex,
}

impl PreparedSymbolEncoder {
    #[must_use]
    pub(crate) fn from_table(symbol_table: Arc<SymbolTable>) -> Self {
        let core = SymbolEncoderCore::from_table(symbol_table);
        let body_count_u16 = core.symbol_table.body_count();
        let buckets = usize::from(body_count_u16)
            .next_power_of_two()
            .clamp(64, SYMBOLS_MAX);
        let mut index = PhraseIndex::with_buckets(buckets);
        if core.symbol_table.len_max >= 3 {
            let mut scratch = IndexBuildScratch::new();
            index.rebuild_from_phrases(
                &mut scratch,
                None,
                (0..body_count_u16)
                    .map(|code| (code, 0u32, core.symbol_table.phrase(usize::from(code)))),
                &*core.symbol_table,
            );
        }
        Self { core, index }
    }

    #[inline]
    #[must_use]
    pub(crate) fn table(&self) -> &SymbolTable {
        &self.core.symbol_table
    }

    /// Probe a small stratified sample of `rows` (~4 KiB / up to 64 valid non-empty rows, capped
    /// at 256 visits) to reject uncovered bytes and severe distribution drift.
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
        let view = self.core.as_view(&self.index, allow_long_prefixes);
        let guard = short2.load_short2(&self.core.short2_entries);
        let lut = guard.lut();
        let step = (n / TARGET_ROWS).max(1);
        let (mut sample_raw, mut sample_tokens, mut sampled_rows, mut visits, mut idx) =
            (0usize, 0, 0, 0, 0);
        while idx < n
            && sampled_rows < TARGET_ROWS
            && sample_raw < TARGET_BYTES
            && visits < MAX_VISITS
        {
            visits += 1;
            if let Some(row) = rows.row_opt(idx)
                && !row.is_empty()
            {
                let mut row_tokens = 0usize;
                let tail = match view
                    .long_prefixes
                    .and_then(|lp| view.match_long_prefix(lp, row))
                {
                    Some((plen, _)) => {
                        row_tokens = 1;
                        &row[plen..]
                    }
                    None => row,
                };
                if !view.for_each_body_token::<true>(tail, lut, |_| row_tokens += 1) {
                    return None;
                }
                sample_raw += row.len();
                sample_tokens += row_tokens;
                sampled_rows += 1;
            }
            idx = idx.saturating_add(step);
        }
        Some((
            sample_raw,
            self.core.symbol_table.payload_byte_len(sample_tokens),
        ))
    }

    #[must_use]
    pub(crate) fn try_encode_rows_uniform<'r>(
        &self,
        rows: &dyn RowSource<'r>,
        allow_long_prefixes: bool,
        short2: &mut Short2Scratch,
        row_token_offsets: &mut Vec<u32>,
        payload: &mut Vec<u8>,
    ) -> bool {
        self.core
            .as_view(&self.index, allow_long_prefixes)
            .encode_rows_uniform::<true>(rows, short2, row_token_offsets, payload)
    }
}

/// Zero-escape phrase encoder borrowing caller scratch [`PhraseIndex`] and [`Short2Scratch`].
#[derive(Debug)]
pub(crate) struct SymbolEncoder<'a> {
    core: SymbolEncoderCore,
    index: &'a PhraseIndex,
    short2: &'a mut Short2Scratch,
}

impl<'a> SymbolEncoder<'a> {
    #[must_use]
    pub(super) fn from_prepared(
        symbol_table: Arc<SymbolTable>,
        index: &'a PhraseIndex,
        short2: &'a mut Short2Scratch,
    ) -> Self {
        Self {
            core: SymbolEncoderCore::from_table(symbol_table),
            index,
            short2,
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn encode(&mut self, source: &[u8], out: &mut Vec<u8>) {
        out.clear();
        let rows = [source];
        let mut offsets = Vec::with_capacity(2);
        self.encode_rows_uniform(&rows.as_slice(), &mut offsets, out);
    }

    pub(crate) fn encode_rows_uniform<'r>(
        &mut self,
        rows: &dyn RowSource<'r>,
        row_token_offsets: &mut Vec<u32>,
        payload: &mut Vec<u8>,
    ) {
        let ok = self
            .core
            .as_view(self.index, true)
            .encode_rows_uniform::<false>(rows, self.short2, row_token_offsets, payload);
        assert!(ok, "freshly trained SymbolTable covers every byte in rows");
    }
}

#[derive(Clone, Copy)]
struct EncodeView<'a> {
    core: &'a SymbolEncoderCore,
    index: &'a PhraseIndex,
    long_prefixes: Option<&'a PrefixHashMatcher>,
}

impl EncodeView<'_> {
    #[inline(always)]
    fn match_long_prefix(&self, lp: &PrefixHashMatcher, row: &[u8]) -> Option<(usize, u16)> {
        lp.match_row(row, |pi| self.core.symbol_table.long_prefix(pi))
            .map(|(plen, pi)| {
                let code = self.core.symbol_table.body_count() + narrow::<u16, _>(pi);
                assert!(
                    code < self.core.symbol_table.symbol_count(),
                    "long prefix code must be in bounds of SymbolTable::symbol_count()"
                );
                (plen, code)
            })
    }

    #[inline(always)]
    fn check_body_code<const CHECK: bool>(&self, code: u16) -> bool {
        if CHECK {
            code < self.core.symbol_table.body_count()
        } else {
            assert!(
                code < self.core.symbol_table.body_count(),
                "body symbol encoder callers train on all bytes before encoding"
            );
            true
        }
    }

    #[inline(always)]
    fn for_each_body_token<const CHECK: bool>(
        &self,
        source: &[u8],
        short2: Short2Lut<'_>,
        mut emit: impl FnMut(u16),
    ) -> bool {
        let (tbl, single) = (&*self.core.symbol_table, &self.core.single);
        let mut pos = 0usize;
        while pos + 8 <= source.len() {
            let (len, code) = self.index.match_fast8_lut(source, pos, tbl, single, short2);
            if !self.check_body_code::<CHECK>(code) {
                return false;
            }
            emit(code);
            pos += len;
        }
        while pos < source.len() {
            let (len, code) = self.index.match_tail_lut(source, pos, single, short2);
            if !self.check_body_code::<CHECK>(code) {
                return false;
            }
            emit(code);
            pos += len;
        }
        true
    }

    fn encode_rows_uniform<'r, const CHECK: bool>(
        self,
        rows: &dyn RowSource<'r>,
        short2: &mut Short2Scratch,
        row_token_offsets: &mut Vec<u32>,
        payload: &mut Vec<u8>,
    ) -> bool {
        assert!(
            row_token_offsets.is_empty(),
            "callers pass a fresh offsets buffer so offsets start at token 0"
        );
        let base_len = payload.len();
        let guard = short2.load_short2(&self.core.short2_entries);
        let lut = guard.lut();
        let has_lp = self.long_prefixes.is_some();
        let ok = match (self.core.symbol_table.width, has_lp) {
            (SymbolWidth::U8, true) => {
                self.encode_rows_inner::<false, true, CHECK>(rows, lut, row_token_offsets, payload)
            }
            (SymbolWidth::U8, false) => {
                self.encode_rows_inner::<false, false, CHECK>(rows, lut, row_token_offsets, payload)
            }
            (SymbolWidth::U12, true) => {
                self.encode_rows_inner::<true, true, CHECK>(rows, lut, row_token_offsets, payload)
            }
            (SymbolWidth::U12, false) => {
                self.encode_rows_inner::<true, false, CHECK>(rows, lut, row_token_offsets, payload)
            }
        };
        if !ok {
            return false;
        }
        assert_eq!(
            row_token_offsets.len(),
            rows.len() + 1,
            "one token offset per row plus the end offset"
        );
        let total_tokens = row_token_offsets[rows.len()] as usize;
        assert_eq!(
            payload.len() - base_len,
            self.core.symbol_table.payload_byte_len(total_tokens),
            "the payload holds exactly the packed tokens the end offset counts"
        );
        true
    }

    #[inline(never)]
    fn encode_rows_inner<'a, const IS_U12: bool, const HAS_LP: bool, const CHECK: bool>(
        &self,
        rows: &dyn RowSource<'a>,
        lut: Short2Lut<'_>,
        row_token_offsets: &mut Vec<u32>,
        payload: &mut Vec<u8>,
    ) -> bool {
        let lp = if HAS_LP { self.long_prefixes } else { None };
        let mut pending: Option<u16> = None;
        let mut total_tokens = 0u32;
        let emit = |code: u16, pend: &mut Option<u16>, toks: &mut u32, out: &mut Vec<u8>| {
            *toks += 1;
            if IS_U12 {
                if let Some(first) = pend.take() {
                    out.extend_from_slice(&[
                        (first & 0xFF) as u8,
                        ((first >> 8) as u8) | (((code & 0x0F) as u8) << 4),
                        ((code >> 4) & 0xFF) as u8,
                    ]);
                } else {
                    *pend = Some(code);
                }
            } else {
                out.push((code & 0xFF) as u8);
            }
        };
        let res = try_for_each_row_batch(rows, |_, batch| {
            for &row_opt in batch {
                row_token_offsets.push(total_tokens);
                if let Some(row) = row_opt {
                    let tail = if let Some(lp) = lp
                        && let Some((plen, lp_code)) = self.match_long_prefix(lp, row)
                    {
                        emit(lp_code, &mut pending, &mut total_tokens, payload);
                        &row[plen..]
                    } else {
                        row
                    };
                    payload.reserve(if IS_U12 {
                        tail.len().div_ceil(2) * 3
                    } else {
                        tail.len()
                    });
                    if !self.for_each_body_token::<CHECK>(tail, lut, |code| {
                        emit(code, &mut pending, &mut total_tokens, payload);
                    }) {
                        return ControlFlow::Break(());
                    }
                }
            }
            ControlFlow::Continue(())
        });
        if res.is_break() {
            return false;
        }
        row_token_offsets.push(total_tokens);
        if let Some(code) = pending {
            payload.extend_from_slice(&[(code & 0xFF) as u8, (code >> 8) as u8]);
        }
        true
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
