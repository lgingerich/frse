//! `SymbolTable` wire serialization, deserialization, and strict token-stream validation for
//! untrusted inputs.

use std::ops::Range;

use super::decode::{read_u12_token, unpack_u12_pair};
use super::huff12::Huff12Tables;
use super::{
    BODY_PHRASE_LEN_MAX, LONG_PREFIX_LEN_MAX, LONG_PREFIX_LEN_MIN, PHRASE_LEN_MAX, SYMBOLS_MAX,
    SymbolTable, SymbolWidth, U12_META_LEN_SHIFT, symbol_table_capacity, u12_byte_offset,
    u12_bytes_capacity,
};
use crate::errors::FrseError;
use crate::util::wire::{WireReader, WireSink};
use crate::util::{narrow, shrink_if_oversized};

/// Bit 7 of `width_tag` signals a token-0 `LongPrefix` tier (`17..=272 B`) immediately after
/// `width_tag`. When cleared (`0`), the wire encoding is byte-for-byte identical to body-only
/// `SymbolTable`.
const HAS_LONG_PREFIXES_FLAG: u8 = 0x80;

impl SymbolTable {
    /// Overflow-checked packed payload byte length for untrusted wire inputs.
    #[inline]
    pub(crate) fn checked_payload_byte_len(&self, total_tokens: usize) -> Result<usize, FrseError> {
        match self.width {
            SymbolWidth::U8 => Ok(total_tokens),
            SymbolWidth::U12 => {
                let bytes = (total_tokens as u64)
                    .checked_mul(3)
                    .map(|nibbles| nibbles.div_ceil(2))
                    .and_then(|bytes_u64| usize::try_from(bytes_u64).ok())
                    .ok_or(FrseError::CorruptBlock {
                        detail: "U12 symbol payload byte length overflow",
                    })?;
                assert_eq!(
                    bytes,
                    self.payload_byte_len(total_tokens),
                    "the checked and unchecked U12 payload formulas agree when no overflow occurs"
                );
                Ok(bytes)
            }
            SymbolWidth::Huff12 => Ok(total_tokens.div_ceil(8)),
        }
    }

    /// Exact serialized byte length of this dictionary on the wire.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn wire_len(&self) -> usize {
        let mut sink = crate::util::wire::CountingSink::default();
        self.write_wire(&mut sink);
        crate::util::u64_to_usize(sink.written_bytes())
    }

    /// Assert the rules [`Self::reload_from_wire`] enforces, so no writer emits a table its reader
    /// rejects: `short_body_count <= body_count`, `body_count + prefix_count <= SYMBOLS_MAX`
    /// (`<= 256` for `U8`), `prefix_count > 0` only when `body_count > 0`, short body phrases in
    /// `1..=PHRASE_LEN_MAX`, long interior body phrases in `17..=BODY_PHRASE_LEN_MAX`, `len_max`
    /// equal to the longest body phrase, and every `LongPrefix` in `17..=272`.
    fn assert_long_phrases_wire_rules(&self, long_body_count: usize, total_long: usize) {
        if total_long == 0 {
            assert!(
                self.long_offsets.is_empty() && self.long_bytes.is_empty(),
                "long phrase storage must be empty when total_long == 0"
            );
            return;
        }
        assert_eq!(
            self.long_offsets.len(),
            total_long + 1,
            "long_offsets has long_body_count + prefix_count + 1 entries"
        );
        assert_eq!(self.long_offsets[0], 0, "long_offsets starts at 0");
        for li in 0..total_long {
            let start = self.long_offsets[li];
            let end = self.long_offsets[li + 1];
            assert!(end >= start, "long_offsets must be monotonic");
            let len = (end - start) as usize;
            let max_len = if li < long_body_count {
                usize::from(BODY_PHRASE_LEN_MAX)
            } else {
                LONG_PREFIX_LEN_MAX
            };
            assert!(
                (LONG_PREFIX_LEN_MIN..=max_len).contains(&len),
                "long phrase length must be within 17..={max_len}"
            );
        }
        assert_eq!(
            self.long_offsets[total_long] as usize,
            self.long_bytes.len(),
            "long_offsets end matches long_bytes length"
        );
    }

    pub(super) fn assert_wire_rules(&self) {
        let short_body = usize::from(self.short_body_count);
        let body_count = usize::from(self.body_count);
        let long_body_count = body_count - short_body;
        let prefix_count = usize::from(self.prefix_count);
        let total_count = body_count + prefix_count;
        assert!(
            total_count <= SYMBOLS_MAX,
            "a symbol table holds at most SYMBOLS_MAX phrases"
        );
        if self.width == SymbolWidth::U8 {
            assert!(total_count <= 256, "U8 symbol codes are one byte");
        }
        if self.width == SymbolWidth::Huff12 {
            let huff = self
                .huff
                .as_ref()
                .expect("SymbolWidth::Huff12 table must carry Huff12Tables");
            assert_eq!(
                huff.code_lens().len(),
                total_count,
                "Huff12 code_lens length must match total_count"
            );
        } else {
            assert!(
                self.huff.is_none(),
                "non-Huff12 table must not carry Huff12Tables"
            );
        }
        assert!(
            prefix_count == 0 || body_count > 0,
            "a symbol table with long prefixes must have at least one body phrase"
        );
        self.assert_long_phrases_wire_rules(long_body_count, long_body_count + prefix_count);
        let mut actual_len_max = 0u8;
        for symbol_index in 0..body_count {
            let phrase_len: u8 = narrow(self.phrase_len(symbol_index));
            assert!(phrase_len > 0, "no symbol phrase is empty");
            let max_allowed = if symbol_index < short_body {
                PHRASE_LEN_MAX
            } else {
                assert!(phrase_len > PHRASE_LEN_MAX, "long body phrase > 16 B");
                BODY_PHRASE_LEN_MAX
            };
            assert!(phrase_len <= max_allowed, "phrase length within tier cap");
            actual_len_max = actual_len_max.max(phrase_len);
        }
        assert_eq!(
            self.len_max, actual_len_max,
            "len_max is the longest phrase's length"
        );
    }

    fn counted_wire_len(&self) -> usize {
        if self.body_count == 0 {
            return size_of::<u16>();
        }
        let short_body = usize::from(self.short_body_count);
        let body_count = usize::from(self.body_count);
        let long_body_count = body_count - short_body;
        let short_phrase_bytes: usize = match self.width {
            SymbolWidth::U8 => self.lens_pad[..short_body]
                .iter()
                .map(|&len| usize::from(len))
                .sum(),
            SymbolWidth::U12 | SymbolWidth::Huff12 => self.u12_body_bytes as usize,
        };
        let long_body_bytes = if long_body_count > 0 {
            self.long_offsets[long_body_count] as usize
        } else {
            0
        };
        let long_prefix_wire = if self.prefix_count > 0 {
            let prefix_bytes_len = self.long_bytes.len() - long_body_bytes;
            size_of::<u16>() + usize::from(self.prefix_count) + prefix_bytes_len
        } else {
            0
        };
        let huff_wire = if self.width == SymbolWidth::Huff12 {
            Huff12Tables::wire_len(body_count + usize::from(self.prefix_count))
        } else {
            0
        };
        size_of::<u16>()
            + 2
            + long_prefix_wire
            + body_count
            + short_phrase_bytes
            + long_body_bytes
            + huff_wire
    }

    /// Serialize dictionary into `out`.
    pub(crate) fn write_wire(&self, out: &mut impl WireSink) {
        self.assert_wire_rules();
        if out.is_counting() {
            out.skip_bytes(self.counted_wire_len());
            return;
        }
        out.write_u16_le(self.body_count);
        if self.body_count == 0 {
            return;
        }
        let short_body = usize::from(self.short_body_count);
        let body_count = usize::from(self.body_count);
        let long_body_count = body_count - short_body;
        let long_body_bytes = if long_body_count > 0 {
            self.long_offsets[long_body_count] as usize
        } else {
            0
        };
        let base_width_tag = match self.width {
            SymbolWidth::U8 => SymbolWidth::TAG_U8,
            SymbolWidth::U12 => SymbolWidth::TAG_U12,
            SymbolWidth::Huff12 => SymbolWidth::TAG_HUFF12,
        };
        let width_tag = if self.prefix_count > 0 {
            base_width_tag | HAS_LONG_PREFIXES_FLAG
        } else {
            base_width_tag
        };
        out.push_byte(width_tag);
        if self.prefix_count > 0 {
            out.write_u16_le(self.prefix_count);
            for pi in 0..usize::from(self.prefix_count) {
                let li = long_body_count + pi;
                let len = (self.long_offsets[li + 1] - self.long_offsets[li]) as usize;
                out.push_byte(narrow(len - LONG_PREFIX_LEN_MIN));
            }
            out.extend_bytes(&self.long_bytes[long_body_bytes..]);
        }
        out.push_byte(self.len_max);
        match self.width {
            SymbolWidth::U8 => {
                out.extend_bytes(&self.lens_pad[..short_body]);
                for li in 0..long_body_count {
                    let len = (self.long_offsets[li + 1] - self.long_offsets[li]) as usize;
                    out.push_byte(narrow(len));
                }
                for symbol_index in 0..short_body {
                    let phrase_len = usize::from(self.lens_pad[symbol_index]);
                    out.extend_bytes(&self.table16[symbol_index][..phrase_len]);
                }
                if long_body_bytes > 0 {
                    out.extend_bytes(&self.long_bytes[..long_body_bytes]);
                }
            }
            SymbolWidth::U12 | SymbolWidth::Huff12 => {
                for &meta in &self.u12_meta[..short_body] {
                    out.push_byte(narrow(meta >> U12_META_LEN_SHIFT));
                }
                for li in 0..long_body_count {
                    let len = (self.long_offsets[li + 1] - self.long_offsets[li]) as usize;
                    out.push_byte(narrow(len));
                }
                out.extend_bytes(&self.u12_bytes[..self.u12_body_bytes as usize]);
                if long_body_bytes > 0 {
                    out.extend_bytes(&self.long_bytes[..long_body_bytes]);
                }
                if let Some(huff) = &self.huff {
                    huff.write_wire(out);
                }
            }
        }
    }

    fn parse_long_prefix_slices<'a>(
        reader: &mut WireReader<'a>,
        body_count: usize,
        max_symbols: usize,
    ) -> Result<(&'a [u8], &'a [u8]), FrseError> {
        let prefix_count = usize::from(reader.read_u16_le()?);
        if prefix_count == 0 {
            return Err(FrseError::CorruptBlock {
                detail: "HAS_LONG_PREFIXES set with zero long prefixes",
            });
        }
        if body_count + prefix_count > max_symbols {
            return Err(FrseError::CorruptBlock {
                detail: "symbol dictionary body + long prefixes exceeds code-width capacity",
            });
        }
        let raw_prefix_lens = reader.read_bytes(prefix_count)?;
        let total_prefix_bytes: usize = raw_prefix_lens
            .iter()
            .map(|&delta| usize::from(delta) + LONG_PREFIX_LEN_MIN)
            .sum();
        let raw_prefix_bytes = reader.read_bytes(total_prefix_bytes)?;
        Ok((raw_prefix_lens, raw_prefix_bytes))
    }

    fn validate_body_lens_slice(
        raw_lens: &[u8],
        len_max: u8,
    ) -> Result<(usize, usize, usize), FrseError> {
        let (mut total_bytes, mut short_body_count, mut short_bytes) = (0usize, 0usize, 0usize);
        let mut seen_long = false;
        let mut actual_len_max = 0u8;
        for &phrase_len in raw_lens {
            if !(1..=len_max).contains(&phrase_len) {
                return Err(FrseError::CorruptBlock {
                    detail: "symbol phrase length is zero or exceeds max_len",
                });
            }
            if phrase_len <= PHRASE_LEN_MAX {
                if seen_long {
                    return Err(FrseError::CorruptBlock {
                        detail: "short body phrase appears after long interior phrase",
                    });
                }
                short_body_count += 1;
                short_bytes += usize::from(phrase_len);
            } else {
                seen_long = true;
            }
            actual_len_max = actual_len_max.max(phrase_len);
            total_bytes += usize::from(phrase_len);
        }
        if actual_len_max != len_max {
            return Err(FrseError::CorruptBlock {
                detail: "symbol dictionary max_len does not match phrases",
            });
        }
        Ok((total_bytes, short_body_count, short_bytes))
    }

    /// Parse and strictly validate a dictionary's wire slices without allocating decode tables.
    /// Returns `Ok(None)` when `body_count == 0`.
    fn parse_wire_slices<'a>(
        reader: &mut WireReader<'a>,
    ) -> Result<Option<WireSlices<'a>>, FrseError> {
        let body_count = usize::from(reader.read_u16_le()?);
        if body_count == 0 {
            return Ok(None);
        }
        if body_count > SYMBOLS_MAX {
            return Err(FrseError::CorruptBlock {
                detail: "symbol dictionary exceeds 4096 entries",
            });
        }
        let width_tag = reader.read_u8()?;
        let has_long_prefixes = (width_tag & HAS_LONG_PREFIXES_FLAG) != 0;
        let width = match width_tag & !HAS_LONG_PREFIXES_FLAG {
            SymbolWidth::TAG_U8 => SymbolWidth::U8,
            SymbolWidth::TAG_U12 => SymbolWidth::U12,
            SymbolWidth::TAG_HUFF12 => SymbolWidth::Huff12,
            _ => {
                return Err(FrseError::InvalidTag {
                    field: "SymbolWidth",
                    tag: width_tag,
                });
            }
        };
        let max_symbols = match width {
            SymbolWidth::U8 => 256,
            SymbolWidth::U12 | SymbolWidth::Huff12 => SYMBOLS_MAX,
        };
        if body_count > max_symbols {
            return Err(FrseError::CorruptBlock {
                detail: "SymbolWidth::U8 dictionary exceeds 256 symbols",
            });
        }
        let (prefix_lens_minus_17, prefix_bytes) = if has_long_prefixes {
            Self::parse_long_prefix_slices(reader, body_count, max_symbols)?
        } else {
            (&[][..], &[][..])
        };

        let len_max = reader.read_u8()?;
        if !(1..=BODY_PHRASE_LEN_MAX).contains(&len_max) {
            return Err(FrseError::CorruptBlock {
                detail: "symbol dictionary max_len out of 1..=128 range",
            });
        }

        let raw_lens = reader.read_bytes(body_count)?;
        let (total_bytes, short_body_count, short_bytes) =
            Self::validate_body_lens_slice(raw_lens, len_max)?;
        let raw_bytes = reader.read_bytes(total_bytes)?;
        Ok(Some(WireSlices {
            width,
            len_max,
            short_body_count,
            short_bytes,
            lens: raw_lens,
            phrases: raw_bytes,
            prefix_lens_minus_17,
            prefix_bytes,
        }))
    }

    fn reload_long_phrases(
        &mut self,
        long_body_lens: &[u8],
        long_body_bytes: &[u8],
        prefix_lens_minus_17: &[u8],
        prefix_bytes: &[u8],
    ) {
        self.long_offsets.clear();
        self.long_bytes.clear();
        let total_long = long_body_lens.len() + prefix_lens_minus_17.len();
        if total_long > 0 {
            self.long_offsets.reserve(total_long + 1);
            let mut off = 0u32;
            self.long_offsets.push(0);
            for &phrase_len in long_body_lens {
                off += u32::from(phrase_len);
                self.long_offsets.push(off);
            }
            for &delta in prefix_lens_minus_17 {
                off += u32::from(delta) + narrow::<u32, _>(LONG_PREFIX_LEN_MIN);
                self.long_offsets.push(off);
            }
            self.long_bytes
                .reserve(long_body_bytes.len() + prefix_bytes.len());
            self.long_bytes.extend_from_slice(long_body_bytes);
            self.long_bytes.extend_from_slice(prefix_bytes);
        }
        shrink_if_oversized(&mut self.long_offsets);
        shrink_if_oversized(&mut self.long_bytes);
    }

    /// Deserialize and validate a dictionary from `reader` in-place, reusing `self`'s buffers
    /// (zero heap allocation after warmup).
    pub(crate) fn reload_from_wire(
        &mut self,
        reader: &mut WireReader<'_>,
    ) -> Result<(), FrseError> {
        let Some(WireSlices {
            width,
            len_max,
            short_body_count,
            short_bytes,
            lens: raw_lens,
            phrases: raw_bytes,
            prefix_lens_minus_17,
            prefix_bytes,
        }) = Self::parse_wire_slices(reader)?
        else {
            *self = Self::empty();
            return Ok(());
        };
        let prev_width = self.width;
        let prev_short_body_count = usize::from(self.short_body_count);
        let body_count = raw_lens.len();
        let prefix_count = prefix_lens_minus_17.len();
        let total_count = body_count + prefix_count;
        let huff = if width == SymbolWidth::Huff12 {
            Some(Huff12Tables::read_wire(reader, total_count)?)
        } else {
            None
        };
        let table_capacity = symbol_table_capacity(width, total_count);
        match width {
            SymbolWidth::U8 => {
                self.reload_u8_body(
                    table_capacity,
                    prev_width,
                    prev_short_body_count,
                    &raw_lens[..short_body_count],
                    &raw_bytes[..short_bytes],
                );
            }
            SymbolWidth::U12 | SymbolWidth::Huff12 => {
                self.reload_u12_body(
                    table_capacity,
                    prev_width,
                    &raw_lens[..short_body_count],
                    &raw_bytes[..short_bytes],
                );
            }
        }
        self.reload_long_phrases(
            &raw_lens[short_body_count..],
            &raw_bytes[short_bytes..],
            prefix_lens_minus_17,
            prefix_bytes,
        );
        self.width = width;
        self.short_body_count = narrow(short_body_count);
        self.body_count = narrow(body_count);
        self.prefix_count = narrow(prefix_count);
        self.len_max = len_max;
        self.present_bytes = std::sync::OnceLock::new();
        self.utf8_info = std::sync::OnceLock::new();
        self.huff = huff;
        Ok(())
    }

    fn reload_u8_body(
        &mut self,
        table_capacity: usize,
        prev_width: SymbolWidth,
        prev_body_count: usize,
        raw_lens: &[u8],
        raw_bytes: &[u8],
    ) {
        let body_count = raw_lens.len();
        if prev_width != SymbolWidth::U8 {
            // Release U12 TLS backing buffers when a cached slot transitions back to U8.
            self.u12_meta = Vec::new();
            self.u12_bytes = Vec::new();
            self.u12_body_bytes = 0;
        }
        self.lens_pad.clear();
        self.lens_pad.resize(table_capacity, 0);
        self.lens_pad[..body_count].copy_from_slice(raw_lens);
        if self.table16.len() < table_capacity {
            self.table16.resize(table_capacity, [0u8; 16]);
        } else {
            self.table16.truncate(table_capacity);
        }
        let mut offset = 0usize;
        for symbol_index in 0..body_count {
            let phrase_len = usize::from(self.lens_pad[symbol_index]);
            let slot = &mut self.table16[symbol_index];
            slot[..phrase_len].copy_from_slice(&raw_bytes[offset..offset + phrase_len]);
            slot[phrase_len..].fill(0);
            offset += phrase_len;
        }
        let stale_end = if prev_width == SymbolWidth::U8 {
            prev_body_count.min(table_capacity)
        } else {
            table_capacity
        };
        if body_count < stale_end {
            self.table16[body_count..stale_end].fill([0u8; 16]);
        }
        self.u12_body_bytes = 0;
    }

    fn reload_u12_body(
        &mut self,
        table_capacity: usize,
        prev_width: SymbolWidth,
        raw_lens: &[u8],
        raw_bytes: &[u8],
    ) {
        let body_count = raw_lens.len();
        if prev_width == SymbolWidth::U8 || !self.lens_pad.is_empty() || !self.table16.is_empty() {
            // Release unused U8 TLS backing buffers when a cached slot transitions to U12.
            self.lens_pad = Vec::new();
            self.table16 = Vec::new();
        }
        if self.u12_meta.len() < table_capacity {
            self.u12_meta.resize(table_capacity, 0);
        } else {
            self.u12_meta.truncate(table_capacity);
        }
        let mut off = 0u32;
        for (slot, &phrase_len) in self.u12_meta[..body_count].iter_mut().zip(raw_lens) {
            *slot = (u32::from(phrase_len) << U12_META_LEN_SHIFT) | off;
            off += u32::from(phrase_len);
        }
        if body_count < table_capacity {
            self.u12_meta[body_count..table_capacity].fill(0);
        }
        // Reuse existing `u12_bytes` backing without re-zeroing the untouched tail beyond
        // `raw_bytes.len() + 16`; valid codes only load inside `0..raw_bytes.len() + 16`.
        let bytes_cap = u12_bytes_capacity(table_capacity);
        if self.u12_bytes.len() < bytes_cap {
            self.u12_bytes.resize(bytes_cap, 0);
        } else {
            self.u12_bytes.truncate(bytes_cap);
        }
        self.u12_bytes[..raw_bytes.len()].copy_from_slice(raw_bytes);
        self.u12_bytes[raw_bytes.len()..raw_bytes.len() + usize::from(PHRASE_LEN_MAX)].fill(0);
        self.u12_body_bytes = narrow(raw_bytes.len());
    }

    #[inline(always)]
    fn validate_token0_code<const CHECK_NON_ASCII: bool>(
        &self,
        code: usize,
        symbol_count: usize,
        non_ascii_bits: &[u64; 64],
    ) -> Result<u64, FrseError> {
        if code >= symbol_count {
            return Err(FrseError::CorruptBlock {
                detail: "symbol code out of dictionary bounds",
            });
        }
        if CHECK_NON_ASCII && (non_ascii_bits[code >> 6] & (1u64 << (code & 63))) != 0 {
            return Err(FrseError::CorruptBlock {
                detail: "all_ascii flag set with non-ASCII symbol phrase",
            });
        }
        Ok(self.phrase_len(code) as u64)
    }

    #[inline(always)]
    fn validate_body_code<const CHECK_NON_ASCII: bool>(
        &self,
        code: usize,
        body_count: usize,
        symbol_count: usize,
        non_ascii_bits: &[u64; 64],
    ) -> Result<u64, FrseError> {
        if code >= body_count {
            return Err(FrseError::CorruptBlock {
                detail: if code < symbol_count {
                    "long prefix token is only valid as token 0 of a row"
                } else {
                    "symbol code out of dictionary bounds"
                },
            });
        }
        if CHECK_NON_ASCII && (non_ascii_bits[code >> 6] & (1u64 << (code & 63))) != 0 {
            return Err(FrseError::CorruptBlock {
                detail: "all_ascii flag set with non-ASCII symbol phrase",
            });
        }
        Ok(self.phrase_len(code) as u64)
    }

    /// Validate a single row's `U8` token slice against `symbol_count` (token 0) and `body_count`
    /// (tokens `1..`) plus `non_ascii_bits` when `CHECK_NON_ASCII` is `true`, returning the exact
    /// decoded byte length.
    #[inline(always)]
    pub(crate) fn validate_tokens_u8<const CHECK_NON_ASCII: bool>(
        &self,
        compressed: &[u8],
        allow_long_prefix: bool,
        non_ascii_bits: &[u64; 64],
    ) -> Result<u64, FrseError> {
        let body_count = usize::from(self.body_count);
        let symbol_count = usize::from(self.symbol_count());
        if !self.has_long_phrases() && body_count == 256 && !CHECK_NON_ASCII {
            let (_, lens) = self.tables_u8();
            let mut decoded = 0u64;
            for &code in compressed {
                decoded += u64::from(lens[usize::from(code)]);
            }
            return Ok(decoded);
        }
        if compressed.is_empty() {
            return Ok(0);
        }
        let mut decoded = 0u64;
        let tail = if allow_long_prefix && self.prefix_count > 0 {
            decoded += self.validate_token0_code::<CHECK_NON_ASCII>(
                usize::from(compressed[0]),
                symbol_count,
                non_ascii_bits,
            )?;
            &compressed[1..]
        } else {
            compressed
        };
        for &code in tail {
            decoded += self.validate_body_code::<CHECK_NON_ASCII>(
                usize::from(code),
                body_count,
                symbol_count,
                non_ascii_bits,
            )?;
        }
        Ok(decoded)
    }

    /// Validate a single row's `U12` token range `tokens` in `payload` against `symbol_count`
    /// (token 0) and `body_count` (tokens `1..`) plus `non_ascii_bits` when `CHECK_NON_ASCII` is
    /// `true`, returning the exact decoded byte length.
    #[inline(always)]
    pub(crate) fn validate_tokens_u12<const CHECK_NON_ASCII: bool>(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
        allow_long_prefix: bool,
        non_ascii_bits: &[u64; 64],
    ) -> Result<u64, FrseError> {
        let body_count = usize::from(self.body_count);
        let symbol_count = usize::from(self.symbol_count());
        let Range {
            start: mut token_index,
            end: token_end,
        } = tokens;
        if token_index >= token_end {
            return Ok(0);
        }
        let mut decoded = 0u64;
        if allow_long_prefix && self.prefix_count > 0 {
            let code0 = read_u12_token(payload, token_index);
            decoded +=
                self.validate_token0_code::<CHECK_NON_ASCII>(code0, symbol_count, non_ascii_bits)?;
            token_index += 1;
        }
        let body = |code| {
            self.validate_body_code::<CHECK_NON_ASCII>(
                code,
                body_count,
                symbol_count,
                non_ascii_bits,
            )
        };
        if token_index < token_end && (token_index & 1) != 0 {
            decoded += body(read_u12_token(payload, token_index))?;
            token_index += 1;
        }
        let pairs = (token_end - token_index) / 2;
        if pairs > 0 {
            let byte_start = u12_byte_offset(token_index);
            let (triples, _) = payload[byte_start..byte_start + pairs * 3].as_chunks::<3>();
            for triple in triples {
                let (code0, code1) = unpack_u12_pair(*triple);
                decoded += body(code0)?;
                decoded += body(code1)?;
            }
            token_index += pairs * 2;
        }
        if token_index < token_end {
            decoded += body(read_u12_token(payload, token_index))?;
        }
        Ok(decoded)
    }

    /// Validate a single row's `Huff12` bit range `bits` in `payload` against `symbol_count`
    /// (token 0), `body_count` (tokens `1..`), exact bit-boundary termination, and
    /// `non_ascii_bits` when `CHECK_NON_ASCII` is `true`, returning the exact decoded byte length.
    #[inline(always)]
    pub(crate) fn validate_tokens_huff12<const CHECK_NON_ASCII: bool>(
        &self,
        payload: &[u8],
        bits: Range<usize>,
        allow_long_prefix: bool,
        non_ascii_bits: &[u64; 64],
    ) -> Result<u64, FrseError> {
        let huff = self.huff_tables();
        let body_count = usize::from(self.body_count);
        let symbol_count = usize::from(self.symbol_count());
        let mut bit_pos = bits.start;
        let bit_end = bits.end;
        if bit_pos >= bit_end {
            return Ok(0);
        }
        let mut decoded = 0u64;
        if allow_long_prefix && self.prefix_count > 0 {
            let (sym, blen) = huff.decode_one(payload, bit_pos);
            bit_pos += blen;
            if bit_pos > bit_end {
                return Err(FrseError::CorruptBlock {
                    detail: "Huff12 token crosses row bit boundary",
                });
            }
            decoded += self.validate_token0_code::<CHECK_NON_ASCII>(
                usize::from(sym),
                symbol_count,
                non_ascii_bits,
            )?;
        }
        while bit_pos < bit_end {
            let (sym, blen) = huff.decode_one(payload, bit_pos);
            bit_pos += blen;
            if bit_pos > bit_end {
                return Err(FrseError::CorruptBlock {
                    detail: "Huff12 token crosses row bit boundary",
                });
            }
            decoded += self.validate_body_code::<CHECK_NON_ASCII>(
                usize::from(sym),
                body_count,
                symbol_count,
                non_ascii_bits,
            )?;
        }
        Ok(decoded)
    }
}

/// A serialized dictionary's validated wire slices, borrowed before any decode table exists.
struct WireSlices<'a> {
    width: SymbolWidth,
    len_max: u8,
    short_body_count: usize,
    short_bytes: usize,
    /// One phrase length per body symbol, so its length is `body_count`.
    lens: &'a [u8],
    /// Every body phrase's bytes, back to back.
    phrases: &'a [u8],
    /// One `len - 17` byte per `LongPrefix` (empty when `HAS_LONG_PREFIXES_FLAG` is unset).
    prefix_lens_minus_17: &'a [u8],
    /// Every `LongPrefix`'s bytes, back to back.
    prefix_bytes: &'a [u8],
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_wire_for_test(bytes: &[u8]) -> Result<SymbolTable, FrseError> {
        let mut t = SymbolTable::empty();
        t.reload_from_wire(&mut WireReader::new(bytes))?;
        Ok(t)
    }

    #[test]
    fn read_wire_rejects_malformed_dictionaries() {
        // `symbol_count = 4097` (more than 4096).
        let mut buffer = (4097u16).to_le_bytes().to_vec();
        buffer.extend_from_slice(&[0, 1]);
        assert!(matches!(
            read_wire_for_test(&buffer),
            Err(FrseError::CorruptBlock { .. })
        ));

        // `len_max = 0` with `symbol_count = 1`.
        assert!(matches!(
            read_wire_for_test(&[1, 0, 0, 0, 1, b'a']),
            Err(FrseError::CorruptBlock { .. })
        ));

        // `len_max = 17` (more than 16).
        assert!(matches!(
            read_wire_for_test(&[1, 0, 0, 17, 1, b'a']),
            Err(FrseError::CorruptBlock { .. })
        ));

        // Non-canonical `len_max` (claims 8, but the longest phrase is 1).
        assert!(matches!(
            read_wire_for_test(&[1, 0, 0, 8, 1, b'a']),
            Err(FrseError::CorruptBlock {
                detail: "symbol dictionary max_len does not match phrases"
            })
        ));

        // A symbol length of 0.
        assert!(matches!(
            read_wire_for_test(&[1, 0, 0, 8, 0]),
            Err(FrseError::CorruptBlock { .. })
        ));

        // Invalid `width_tag = 3`.
        assert!(matches!(
            read_wire_for_test(&[1, 0, 3, 8, 1, b'a']),
            Err(FrseError::InvalidTag { tag: 3, .. })
        ));

        // 1-symbol U12 dictionary allocates the compact U12 power-of-two tier (1024 entries).
        let symbol_table = read_wire_for_test(&[1, 0, 1, 1, 1, b'a'])
            .expect("1-symbol U12 symbol table should parse");
        assert_eq!(symbol_table.width, SymbolWidth::U12);
        assert_eq!(symbol_table.table_capacity(), 1024);
    }

    #[test]
    fn write_wire_counting_sink_matches_vec_len() {
        use crate::util::wire::CountingSink;

        let empty = SymbolTable::empty();
        let u8_table =
            read_wire_for_test(&[2, 0, 0, 3, 1, 3, b'x', b'a', b'b', b'c']).expect("u8 table");
        let u12_table =
            read_wire_for_test(&[2, 0, 1, 2, 2, 1, b'h', b'i', b'!']).expect("u12 table");

        for table in [&empty, &u8_table, &u12_table] {
            let mut wire = Vec::new();
            table.write_wire(&mut wire);

            let mut counter = CountingSink::default();
            table.write_wire(&mut counter);
            assert_eq!(counter.written_bytes(), wire.len() as u64);
        }
    }

    fn build_long_prefix_test_table(width: SymbolWidth) -> (SymbolTable, &'static [u8], Vec<u8>) {
        let lp0: &'static [u8] = b"https://api.example.com/v1/";
        let lp1 = vec![b'Z'; LONG_PREFIX_LEN_MAX];
        let body_count = 2usize;
        let cap = symbol_table_capacity(width, body_count + 2);
        let mut lens_pad = vec![0u8; cap];
        let mut table16 = vec![[0u8; 16]; cap];
        lens_pad[0] = 1;
        table16[0][0] = b'a';
        lens_pad[1] = 2;
        table16[1][..2].copy_from_slice(b"bc");

        let mut prefix_bytes = Vec::new();
        let mut prefix_offsets = vec![0u32];
        prefix_bytes.extend_from_slice(lp0);
        prefix_offsets.push(narrow(prefix_bytes.len()));
        prefix_bytes.extend_from_slice(&lp1);
        prefix_offsets.push(narrow(prefix_bytes.len()));

        let table = SymbolTable::new_with_long_prefixes(
            width,
            lens_pad,
            table16,
            narrow(body_count),
            2,
            (prefix_offsets, prefix_bytes),
        );
        (table, lp0, lp1)
    }

    fn pack_u12_codes(codes: &[u16]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut i = 0;
        while i + 1 < codes.len() {
            let (c0, c1) = (codes[i], codes[i + 1]);
            out.push((c0 & 0xFF) as u8);
            out.push(((c0 >> 8) as u8) | (((c1 & 0x0F) as u8) << 4));
            out.push(((c1 >> 4) & 0xFF) as u8);
            i += 2;
        }
        if i < codes.len() {
            out.push((codes[i] & 0xFF) as u8);
            out.push((codes[i] >> 8) as u8);
        }
        out
    }

    #[test]
    fn long_prefix_wire_roundtrip() {
        use crate::util::wire::CountingSink;

        for width in [SymbolWidth::U8, SymbolWidth::U12] {
            let (table, lp0, lp1) = build_long_prefix_test_table(width);
            assert_eq!(table.body_count(), 2);
            assert_eq!(table.prefix_count(), 2);
            assert_eq!(table.symbol_count(), 4);
            assert_eq!(table.phrase(2), lp0);
            assert_eq!(table.phrase(3), lp1.as_slice());

            let mut wire = Vec::new();
            table.write_wire(&mut wire);
            let mut counter = CountingSink::default();
            table.write_wire(&mut counter);
            assert_eq!(counter.written_bytes(), wire.len() as u64);

            let parsed = read_wire_for_test(&wire).expect("parse long-prefix table");
            assert_eq!(parsed, table);
        }
    }

    #[test]
    fn long_prefix_wire_strict_validation() {
        let empty_bits = [0u64; 64];
        let (u8_tbl, lp0, _) = build_long_prefix_test_table(SymbolWidth::U8);
        assert_eq!(
            u8_tbl
                .validate_tokens_u8::<false>(&[2, 1], true, &empty_bits)
                .expect("tok0 long prefix"),
            (lp0.len() + 2) as u64
        );
        for bad in [&[0u8, 2][..], &[2u8, 3][..]] {
            assert!(matches!(
                u8_tbl.validate_tokens_u8::<false>(bad, true, &empty_bits),
                Err(FrseError::CorruptBlock {
                    detail: "long prefix token is only valid as token 0 of a row"
                })
            ));
        }

        let (u12_tbl, _, _) = build_long_prefix_test_table(SymbolWidth::U12);
        let ok_stream = pack_u12_codes(&[2, 1]);
        assert_eq!(
            u12_tbl
                .validate_tokens_u12::<false>(&ok_stream, 0..2, true, &empty_bits)
                .expect("u12 tok0 long prefix"),
            (lp0.len() + 2) as u64
        );
        for bad_codes in [&[0u16, 2][..], &[2u16, 0, 3][..]] {
            let stream = pack_u12_codes(bad_codes);
            assert!(matches!(
                u12_tbl.validate_tokens_u12::<false>(
                    &stream,
                    0..bad_codes.len(),
                    true,
                    &empty_bits
                ),
                Err(FrseError::CorruptBlock {
                    detail: "long prefix token is only valid as token 0 of a row"
                })
            ));
        }

        // Reject HAS_LONG_PREFIXES with prefix_count == 0 or U8 capacity overflow.
        assert!(matches!(
            read_wire_for_test(&[1, 0, HAS_LONG_PREFIXES_FLAG, 0, 0, 1, 1, b'a']),
            Err(FrseError::CorruptBlock {
                detail: "HAS_LONG_PREFIXES set with zero long prefixes"
            })
        ));
        let mut overflow_u8 = vec![255, 0, HAS_LONG_PREFIXES_FLAG, 2, 0];
        overflow_u8.extend_from_slice(&[0, 0]);
        assert!(matches!(
            read_wire_for_test(&overflow_u8),
            Err(FrseError::CorruptBlock {
                detail: "symbol dictionary body + long prefixes exceeds code-width capacity"
            })
        ));
    }

    #[test]
    fn reload_from_wire_releases_unused_width_buffers_and_invalidates_lazy_caches() {
        let mut u8_lens = vec![0u8; 256];
        let mut u8_t16 = vec![[0u8; 16]; 256];
        u8_lens[0] = 5;
        u8_t16[0][..5].copy_from_slice(b"hello");
        u8_lens[1] = 5;
        u8_t16[1][..5].copy_from_slice(b"world");
        let mut lp_offs = vec![0u32];
        let mut lp_bytes = Vec::new();
        for i in 0u8..8 {
            let mut p = [b'x'; 200];
            p[0] = b'A' + i;
            lp_bytes.extend_from_slice(&p);
            lp_offs.push(narrow(lp_bytes.len()));
        }
        let u8_ascii = SymbolTable::new_with_long_prefixes(
            SymbolWidth::U8,
            u8_lens,
            u8_t16,
            2,
            5,
            (lp_offs, lp_bytes),
        );
        let mut u8_wire = Vec::new();
        u8_ascii.write_wire(&mut u8_wire);

        // Non-UTF-8 U12 table without long prefixes.
        let mut u12_lens = vec![0u8; 1024];
        let mut u12_t16 = vec![[0u8; 16]; 1024];
        u12_lens[0] = 2;
        u12_t16[0][..2].copy_from_slice(&[0xFF, 0xFE]);
        u12_lens[1] = 3;
        u12_t16[1][..3].copy_from_slice(b"abc");
        let u12_non_utf8 = SymbolTable::new(SymbolWidth::U12, u12_lens, u12_t16, 2, 3);
        let mut u12_wire = Vec::new();
        u12_non_utf8.write_wire(&mut u12_wire);

        let mut slot = SymbolTable::empty();
        // 1. Load U8 ASCII with long prefixes and populate both lazy OnceLocks.
        let mut r_u8 = WireReader::new(&u8_wire);
        slot.reload_from_wire(&mut r_u8).expect("reload U8");
        assert!(slot.present_bytes().covers(b"h", false));
        assert!(slot.stream_all_phrases_utf8(&[0, 1]));
        assert!(slot.table16.capacity() >= 256);
        assert!(slot.lens_pad.capacity() >= 256);
        assert!(slot.long_bytes.capacity() >= 1600);

        // 2. Reload U12 non-UTF-8 without long prefixes: must release U8 buffers, shrink prefix
        //    buffers, and invalidate both `present_bytes` and `utf8_info`.
        let mut r_u12 = WireReader::new(&u12_wire);
        slot.reload_from_wire(&mut r_u12).expect("reload U12");
        assert_eq!(slot.width(), SymbolWidth::U12);
        assert_eq!(slot.table16.capacity(), 0);
        assert_eq!(slot.lens_pad.capacity(), 0);
        assert!(slot.long_bytes.capacity() <= 256);
        assert!(!slot.present_bytes().covers(b"h", false));
        assert!(slot.present_bytes().covers(&[0xFF], false));
        assert!(!slot.stream_all_phrases_utf8(&[0, 0, 0]));

        // 3. Reload back to U8 ASCII: must release U12 buffers and refresh lazy caches.
        let mut r_u8_again = WireReader::new(&u8_wire);
        slot.reload_from_wire(&mut r_u8_again)
            .expect("reload back to U8");
        assert_eq!(slot.width(), SymbolWidth::U8);
        assert_eq!(slot.u12_meta.capacity(), 0);
        assert_eq!(slot.u12_bytes.capacity(), 0);
        assert!(slot.stream_all_phrases_utf8(&[0, 1]));
        assert!(slot.present_bytes().covers(b"h", false));
    }

    #[test]
    fn long_interior_body_phrases_roundtrip_and_reject_non_canonical_order() {
        let short_p = b"abc";
        let long_p = b"\"operation\":\"create\",\"collection\":\"app.bsky.feed.like\"";
        assert!(long_p.len() > usize::from(PHRASE_LEN_MAX));
        assert!(long_p.len() <= usize::from(BODY_PHRASE_LEN_MAX));

        // Canonical U8 wire with 1 short body phrase + 1 long interior body phrase.
        let mut wire = Vec::new();
        wire.extend_from_slice(&2u16.to_le_bytes()); // body_count = 2
        wire.push(0); // width = U8, no LongPrefix
        wire.push(narrow(long_p.len())); // len_max
        wire.push(narrow(short_p.len()));
        wire.push(narrow(long_p.len()));
        wire.extend_from_slice(short_p);
        wire.extend_from_slice(long_p);

        let table = read_wire_for_test(&wire).expect("valid long interior body table");
        assert!(table.has_long_body());
        assert!(!table.has_long_prefixes());
        assert!(table.has_long_phrases());
        assert_eq!(table.phrase(0), short_p);
        assert_eq!(table.phrase(1), long_p);
        let mut re_encoded = Vec::new();
        table.write_wire(&mut re_encoded);
        assert_eq!(re_encoded, wire);
        assert_eq!(table.wire_len(), wire.len());

        // Non-canonical order: long body phrase followed by short body phrase must be rejected.
        let mut bad_order = Vec::new();
        bad_order.extend_from_slice(&2u16.to_le_bytes());
        bad_order.push(0);
        bad_order.push(narrow(long_p.len()));
        bad_order.push(narrow(long_p.len()));
        bad_order.push(narrow(short_p.len()));
        bad_order.extend_from_slice(long_p);
        bad_order.extend_from_slice(short_p);
        assert!(matches!(
            read_wire_for_test(&bad_order),
            Err(FrseError::CorruptBlock { .. })
        ));

        // `len_max = 129` (> BODY_PHRASE_LEN_MAX = 128) must be rejected.
        let mut too_long = Vec::new();
        too_long.extend_from_slice(&1u16.to_le_bytes());
        too_long.push(0);
        too_long.push(BODY_PHRASE_LEN_MAX + 1);
        too_long.push(BODY_PHRASE_LEN_MAX + 1);
        too_long.extend(std::iter::repeat_n(
            b'x',
            usize::from(BODY_PHRASE_LEN_MAX) + 1,
        ));
        assert!(matches!(
            read_wire_for_test(&too_long),
            Err(FrseError::CorruptBlock { .. })
        ));
    }
}
