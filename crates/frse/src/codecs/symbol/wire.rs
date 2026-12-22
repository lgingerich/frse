//! `SymbolTable` wire serialization, deserialization, and strict token-stream validation for
//! untrusted inputs.

use std::ops::Range;

use super::decode::{read_packed_token, read_u12_token, unpack_u12_pair};
use super::{
    LONG_PREFIX_LEN_MAX, LONG_PREFIX_LEN_MIN, PHRASE_LEN_MAX, SYMBOLS_MAX, SymbolTable,
    SymbolWidth, U12_META_LEN_SHIFT, symbol_table_capacity, u12_byte_offset, u12_bytes_capacity,
};
use crate::errors::FrseError;
use crate::util::wire::{WireReader, WireSink};
use crate::util::{narrow, shrink_if_oversized};

/// Bit 7 of `width_tag` signals a token-0 `LongPrefix` tier (`17..=272 B`) immediately after
/// `width_tag`. When cleared (`0`), the wire encoding is byte-for-byte identical to body-only
/// `SymbolTable`.
const HAS_LONG_PREFIXES_FLAG: u8 = 0x80;
/// Bit 6 of `width_tag` signals a shared overlapping body phrase pool (`pool_len: u16` + compact
/// 2B/3B `(off, len)` descriptors + `pool_bytes`), emitted iff strictly smaller than flat encoding.
const SHARED_POOL_FLAG: u8 = 0x40;
/// Maximum `pool_len` that fits 12-bit offsets in 2-byte descriptors `((len - 1) << 12) | off`.
const COMPACT_POOL_MAX_LEN: usize = 4096;
/// Hash buckets for O(1) 2-byte exact substring lookup during overlapping pool packing.
const POOL_HASH_BUCKETS: usize = 2048;
/// Max chain probes per 2-byte bucket during overlapping pool packing.
const POOL_HASH_PROBES_MAX: usize = 16;

#[inline(always)]
fn pool_hash2(a: u8, b: u8) -> usize {
    let v = (usize::from(a) << 8) | usize::from(b);
    ((v.wrapping_mul(0x9E37_79B1)) >> 21) & (POOL_HASH_BUCKETS - 1)
}

#[inline(always)]
fn decode_pool_desc(descs: &[u8], compact: bool, idx: usize) -> (usize, usize) {
    if compact {
        let o = idx * 2;
        let d = u16::from_le_bytes([descs[o], descs[o + 1]]);
        (usize::from(d & 0x0FFF), usize::from(d >> 12) + 1)
    } else {
        let o = idx * 3;
        let off = u16::from_le_bytes([descs[o], descs[o + 1]]);
        (usize::from(off), usize::from(descs[o + 2]) + 1)
    }
}

struct PackedPool {
    pool: Vec<u8>,
    descs: Vec<(u16, u8)>,
}

impl PackedPool {
    #[inline]
    const fn wire_len(&self) -> usize {
        let desc_bytes = self.descs.len()
            * if self.pool.len() <= COMPACT_POOL_MAX_LEN {
                2
            } else {
                3
            };
        size_of::<u16>() + desc_bytes + self.pool.len()
    }
}

/// Exact wire bytes of the body phrases (`flat_bytes` or strictly smaller overlapping pool).
pub(super) fn packed_body_wire_len<'a>(
    body_count: usize,
    flat_bytes: usize,
    phrase_at: impl Fn(usize) -> &'a [u8],
) -> usize {
    match try_pack_overlapping_pool(body_count, flat_bytes, phrase_at) {
        Some(packed) => packed.wire_len(),
        None => flat_bytes,
    }
}

#[inline]
fn find_in_pool(
    pool: &[u8],
    p: &[u8],
    byte_pos: &[u16; 256],
    head: &[u16; POOL_HASH_BUCKETS],
    next: &[u16],
) -> Option<usize> {
    let plen = p.len();
    if plen == 1 {
        let pos = byte_pos[usize::from(p[0])];
        return (pos != u16::MAX).then_some(usize::from(pos));
    }
    let mut cur = head[pool_hash2(p[0], p[1])];
    let mut steps = 0usize;
    while cur != u16::MAX && steps < POOL_HASH_PROBES_MAX {
        let off = usize::from(cur);
        if off + plen <= pool.len() && &pool[off..off + plen] == p {
            return Some(off);
        }
        cur = next[off];
        steps += 1;
    }
    None
}

/// Pack `body_count` phrases (`1..=16 B` each) into a shared overlapping byte pool via
/// longest-first exact substring reuse + suffix-prefix overlap. Returns `Some(PackedPool)` iff
/// the serialized pool (`2 + desc_bytes + pool.len()`) is strictly smaller than `flat_bytes`
/// (`body_count + sum(phrase_lens)`).
fn try_pack_overlapping_pool<'a>(
    body_count: usize,
    flat_bytes: usize,
    phrase_at: impl Fn(usize) -> &'a [u8],
) -> Option<PackedPool> {
    if body_count < 4 || flat_bytes <= 2 * body_count + size_of::<u16>() {
        return None;
    }
    let mut order: Vec<u16> = (0..body_count).map(narrow).collect();
    order.sort_unstable_by(|&a, &b| {
        let pa = phrase_at(usize::from(a));
        let pb = phrase_at(usize::from(b));
        pb.len().cmp(&pa.len()).then_with(|| pa.cmp(pb))
    });

    let mut pool = Vec::with_capacity(flat_bytes / 2);
    let mut descs = vec![(0u16, 0u8); body_count];
    let mut byte_pos = [u16::MAX; 256];
    let mut head = [u16::MAX; POOL_HASH_BUCKETS];
    let mut next: Vec<u16> = Vec::with_capacity(flat_bytes / 2);

    for &sym_u16 in &order {
        let sym = usize::from(sym_u16);
        let p = phrase_at(sym);
        let plen = p.len();
        if let Some(off) = find_in_pool(&pool, p, &byte_pos, &head, &next) {
            descs[sym] = (narrow(off), narrow(plen));
            continue;
        }
        let max_ov = (plen - 1).min(pool.len());
        let ov = (1..=max_ov)
            .rev()
            .find(|&k| pool[pool.len() - k..] == p[..k])
            .unwrap_or(0);
        let start_off = pool.len() - ov;
        let old_len = pool.len();
        let add = &p[ov..];
        if old_len + add.len() > usize::from(u16::MAX) {
            return None;
        }
        pool.extend_from_slice(add);
        next.resize(pool.len(), u16::MAX);
        for (k, &b) in add.iter().enumerate() {
            if byte_pos[usize::from(b)] == u16::MAX {
                byte_pos[usize::from(b)] = narrow(old_len + k);
            }
        }
        for pos in old_len.saturating_sub(1)..pool.len().saturating_sub(1) {
            let h = pool_hash2(pool[pos], pool[pos + 1]);
            next[pos] = head[h];
            head[h] = narrow(pos);
        }
        descs[sym] = (narrow(start_off), narrow(plen));
    }
    let packed = PackedPool { pool, descs };
    (packed.wire_len() < flat_bytes).then_some(packed)
}

fn write_packed_pool(packed: &PackedPool, out: &mut impl WireSink) {
    out.write_u16_le(narrow(packed.pool.len()));
    if packed.pool.len() <= COMPACT_POOL_MAX_LEN {
        for &(off, len) in &packed.descs {
            let code = (off & 0x0FFF) | ((u16::from(len - 1)) << 12);
            out.write_u16_le(code);
        }
    } else {
        for &(off, len) in &packed.descs {
            out.write_u16_le(off);
            out.push_byte(len - 1);
        }
    }
    out.extend_bytes(&packed.pool);
}

impl SymbolTable {
    /// Overflow-checked packed payload byte length for untrusted wire inputs.
    #[inline]
    pub(crate) fn checked_payload_byte_len(&self, total_tokens: usize) -> Result<usize, FrseError> {
        let bits = self.width.bits() as u64;
        let bytes = (total_tokens as u64)
            .checked_mul(bits)
            .map(|total_bits| total_bits.div_ceil(8))
            .and_then(|bytes_u64| usize::try_from(bytes_u64).ok())
            .ok_or(FrseError::CorruptBlock {
                detail: "packed symbol payload byte length overflow",
            })?;
        assert_eq!(
            bytes,
            self.payload_byte_len(total_tokens),
            "the checked and unchecked payload formulas agree when no overflow occurs"
        );
        Ok(bytes)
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
    /// rejects: `body_count + prefix_count <= SYMBOLS_MAX` (`<= 256` for `U8`), `prefix_count > 0`
    /// only when `body_count > 0`, every body phrase in `1..=PHRASE_LEN_MAX`, `len_max` equal to
    /// the longest body phrase, and every `LongPrefix` in `17..=272`.
    pub(super) fn assert_wire_rules(&self) {
        let body_count = usize::from(self.body_count);
        let prefix_count = usize::from(self.prefix_count);
        let total_count = body_count + prefix_count;
        assert!(
            total_count <= SYMBOLS_MAX,
            "a symbol table holds at most SYMBOLS_MAX phrases"
        );
        assert!(
            total_count <= self.width.max_symbols(),
            "symbol codes must fit within the chosen SymbolWidth"
        );
        if prefix_count > 0 {
            assert!(
                body_count > 0,
                "a symbol table with long prefixes must have at least one body phrase"
            );
            assert_eq!(
                self.prefix_offsets.len(),
                prefix_count + 1,
                "prefix_offsets has prefix_count + 1 entries"
            );
            assert_eq!(self.prefix_offsets[0], 0, "prefix_offsets starts at 0");
            for pi in 0..prefix_count {
                let start = self.prefix_offsets[pi];
                let end = self.prefix_offsets[pi + 1];
                assert!(end >= start, "prefix_offsets must be monotonic");
                let len = (end - start) as usize;
                assert!(
                    (LONG_PREFIX_LEN_MIN..=LONG_PREFIX_LEN_MAX).contains(&len),
                    "long prefix length must be in 17..=272"
                );
            }
            assert_eq!(
                self.prefix_offsets[prefix_count] as usize,
                self.prefix_bytes.len(),
                "prefix_offsets end matches prefix_bytes length"
            );
        } else {
            assert!(
                self.prefix_offsets.is_empty() && self.prefix_bytes.is_empty(),
                "prefix storage must be empty when prefix_count == 0"
            );
        }
        let mut actual_len_max = 0u8;
        for symbol_index in 0..body_count {
            let phrase_len: u8 = narrow(self.phrase_len(symbol_index));
            assert!(phrase_len > 0, "no symbol phrase is empty");
            assert!(
                phrase_len <= PHRASE_LEN_MAX,
                "a symbol phrase fits one 16-byte table entry"
            );
            actual_len_max = actual_len_max.max(phrase_len);
        }
        assert_eq!(
            self.len_max, actual_len_max,
            "len_max is the longest phrase's length"
        );
    }

    /// Serialize dictionary into `out`.
    pub(crate) fn write_wire(&self, out: &mut impl WireSink) {
        self.assert_wire_rules();
        if self.body_count == 0 {
            if out.is_counting() {
                out.skip_bytes(size_of::<u16>());
            } else {
                out.write_u16_le(0);
            }
            return;
        }
        let body_count = usize::from(self.body_count);
        let flat_body_wire =
            body_count + (0..body_count).map(|i| self.phrase_len(i)).sum::<usize>();
        let packed_pool = try_pack_overlapping_pool(body_count, flat_body_wire, |i| self.phrase(i));
        let body_wire = packed_pool
            .as_ref()
            .map_or(flat_body_wire, PackedPool::wire_len);
        if out.is_counting() {
            let long_prefix_wire = if self.prefix_count > 0 {
                size_of::<u16>() + usize::from(self.prefix_count) + self.prefix_bytes.len()
            } else {
                0
            };
            out.skip_bytes(size_of::<u16>() + 2 + long_prefix_wire + body_wire);
            return;
        }
        out.write_u16_le(self.body_count);
        let mut width_tag = match self.width {
            SymbolWidth::U8 => 0u8,
            SymbolWidth::U12 => 1u8,
            SymbolWidth::U9 => 2u8,
            SymbolWidth::U10 => 3u8,
            SymbolWidth::U11 => 4u8,
        };
        if self.prefix_count > 0 {
            width_tag |= HAS_LONG_PREFIXES_FLAG;
        }
        if packed_pool.is_some() {
            width_tag |= SHARED_POOL_FLAG;
        }
        out.push_byte(width_tag);
        if self.prefix_count > 0 {
            out.write_u16_le(self.prefix_count);
            for pi in 0..usize::from(self.prefix_count) {
                let len = (self.prefix_offsets[pi + 1] - self.prefix_offsets[pi]) as usize;
                out.push_byte(narrow(len - LONG_PREFIX_LEN_MIN));
            }
            out.extend_bytes(&self.prefix_bytes);
        }
        out.push_byte(self.len_max);
        if let Some(packed) = packed_pool {
            write_packed_pool(&packed, out);
            return;
        }
        for symbol_index in 0..body_count {
            out.push_byte(narrow(self.phrase_len(symbol_index)));
        }
        for symbol_index in 0..body_count {
            out.extend_bytes(self.phrase(symbol_index));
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
        let has_shared_pool = (width_tag & SHARED_POOL_FLAG) != 0;
        let width = match width_tag & !(HAS_LONG_PREFIXES_FLAG | SHARED_POOL_FLAG) {
            0 => SymbolWidth::U8,
            1 => SymbolWidth::U12,
            2 => SymbolWidth::U9,
            3 => SymbolWidth::U10,
            4 => SymbolWidth::U11,
            _ => {
                return Err(FrseError::InvalidTag {
                    field: "SymbolWidth",
                    tag: width_tag,
                });
            }
        };
        let max_symbols = width.max_symbols();
        if body_count > max_symbols {
            return Err(FrseError::CorruptBlock {
                detail: "symbol dictionary exceeds width symbol capacity",
            });
        }
        let (prefix_lens_minus_17, prefix_bytes) = if has_long_prefixes {
            Self::parse_long_prefix_slices(reader, body_count, max_symbols)?
        } else {
            (&[][..], &[][..])
        };

        let len_max = reader.read_u8()?;
        if !(1..=PHRASE_LEN_MAX).contains(&len_max) {
            return Err(FrseError::CorruptBlock {
                detail: "symbol dictionary max_len out of 1..=16 range",
            });
        }

        let body = if has_shared_pool {
            Self::parse_shared_pool_body(reader, body_count, len_max)?
        } else {
            Self::parse_flat_body(reader, body_count, len_max)?
        };
        Ok(Some(WireSlices {
            width,
            len_max,
            body,
            prefix_lens_minus_17,
            prefix_bytes,
        }))
    }

    fn parse_flat_body<'a>(
        reader: &mut WireReader<'a>,
        body_count: usize,
        len_max: u8,
    ) -> Result<WireBody<'a>, FrseError> {
        let raw_lens = reader.read_bytes(body_count)?;
        let mut total_bytes = 0usize;
        let mut actual_len_max = 0u8;
        for &phrase_len in raw_lens {
            if !(1..=len_max).contains(&phrase_len) {
                return Err(FrseError::CorruptBlock {
                    detail: "symbol phrase length is zero or exceeds max_len",
                });
            }
            actual_len_max = actual_len_max.max(phrase_len);
            total_bytes += usize::from(phrase_len);
        }
        if actual_len_max != len_max {
            return Err(FrseError::CorruptBlock {
                detail: "symbol dictionary max_len does not match phrases",
            });
        }
        let raw_bytes = reader.read_bytes(total_bytes)?;
        Ok(WireBody::Flat {
            lens: raw_lens,
            phrases: raw_bytes,
        })
    }

    fn parse_shared_pool_body<'a>(
        reader: &mut WireReader<'a>,
        body_count: usize,
        len_max: u8,
    ) -> Result<WireBody<'a>, FrseError> {
        let pool_len = usize::from(reader.read_u16_le()?);
        let max_pool = body_count * usize::from(PHRASE_LEN_MAX);
        if pool_len < usize::from(len_max) || pool_len > max_pool {
            return Err(FrseError::CorruptBlock {
                detail: "symbol shared pool length out of bounds",
            });
        }
        let compact = pool_len <= COMPACT_POOL_MAX_LEN;
        let desc_bytes = body_count * if compact { 2 } else { 3 };
        let descs = reader.read_bytes(desc_bytes)?;
        let pool = reader.read_bytes(pool_len)?;
        let mut actual_len_max = 0usize;
        for i in 0..body_count {
            let (off, len) = decode_pool_desc(descs, compact, i);
            if len == 0 || len > usize::from(len_max) || off + len > pool_len {
                return Err(FrseError::CorruptBlock {
                    detail: "symbol shared pool descriptor out of bounds",
                });
            }
            actual_len_max = actual_len_max.max(len);
        }
        if actual_len_max != usize::from(len_max) {
            return Err(FrseError::CorruptBlock {
                detail: "symbol dictionary max_len does not match shared pool phrases",
            });
        }
        Ok(WireBody::Pooled {
            body_count,
            descs,
            pool,
        })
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
            body,
            prefix_lens_minus_17,
            prefix_bytes,
        }) = Self::parse_wire_slices(reader)?
        else {
            self.width = SymbolWidth::U8;
            self.lens_pad = Vec::new();
            self.table16 = Vec::new();
            self.u12_meta = Vec::new();
            self.u12_bytes = Vec::new();
            self.u12_body_bytes = 0;
            self.body_count = 0;
            self.prefix_count = 0;
            self.prefix_offsets = Vec::new();
            self.prefix_bytes = Vec::new();
            self.len_max = 0;
            self.present_bytes = std::sync::OnceLock::new();
            self.utf8_info = std::sync::OnceLock::new();
            return Ok(());
        };
        let prev_width = self.width;
        let prev_body_count = usize::from(self.body_count);
        let body_count = body.body_count();
        let prefix_count = prefix_lens_minus_17.len();
        let total_count = body_count + prefix_count;
        let table_capacity = symbol_table_capacity(width, total_count);
        match width {
            SymbolWidth::U8 => {
                self.reload_u8_body(table_capacity, prev_width, prev_body_count, body);
            }
            SymbolWidth::U9 | SymbolWidth::U10 | SymbolWidth::U11 | SymbolWidth::U12 => {
                self.reload_u12_body(table_capacity, prev_width, body);
            }
        }
        self.prefix_offsets.clear();
        self.prefix_bytes.clear();
        if prefix_count > 0 {
            self.prefix_offsets.reserve(prefix_count + 1);
            let mut off = 0u32;
            self.prefix_offsets.push(0);
            for &delta in prefix_lens_minus_17 {
                off += u32::from(delta) + narrow::<u32, _>(LONG_PREFIX_LEN_MIN);
                self.prefix_offsets.push(off);
            }
            self.prefix_bytes.extend_from_slice(prefix_bytes);
        }
        shrink_if_oversized(&mut self.prefix_offsets);
        shrink_if_oversized(&mut self.prefix_bytes);
        self.width = width;
        self.body_count = narrow(body_count);
        self.prefix_count = narrow(prefix_count);
        self.len_max = len_max;
        self.present_bytes = std::sync::OnceLock::new();
        self.utf8_info = std::sync::OnceLock::new();
        Ok(())
    }

    fn reload_u8_body(
        &mut self,
        table_capacity: usize,
        prev_width: SymbolWidth,
        prev_body_count: usize,
        body: WireBody<'_>,
    ) {
        let body_count = body.body_count();
        if prev_width != SymbolWidth::U8 {
            // Release U12 TLS backing buffers when a cached slot transitions back to U8.
            self.u12_meta = Vec::new();
            self.u12_bytes = Vec::new();
            self.u12_body_bytes = 0;
        }
        self.lens_pad.clear();
        self.lens_pad.resize(table_capacity, 0);
        if self.table16.len() < table_capacity {
            self.table16.resize(table_capacity, [0u8; 16]);
        } else {
            self.table16.truncate(table_capacity);
        }
        match body {
            WireBody::Flat {
                lens: raw_lens,
                phrases: raw_bytes,
            } => {
                self.lens_pad[..body_count].copy_from_slice(raw_lens);
                let mut offset = 0usize;
                for symbol_index in 0..body_count {
                    let phrase_len = usize::from(raw_lens[symbol_index]);
                    let slot = &mut self.table16[symbol_index];
                    slot[..phrase_len].copy_from_slice(&raw_bytes[offset..offset + phrase_len]);
                    slot[phrase_len..].fill(0);
                    offset += phrase_len;
                }
            }
            WireBody::Pooled { descs, pool, .. } => {
                let compact = pool.len() <= COMPACT_POOL_MAX_LEN;
                for symbol_index in 0..body_count {
                    let (off, phrase_len) = decode_pool_desc(descs, compact, symbol_index);
                    self.lens_pad[symbol_index] = narrow(phrase_len);
                    let slot = &mut self.table16[symbol_index];
                    slot[..phrase_len].copy_from_slice(&pool[off..off + phrase_len]);
                    slot[phrase_len..].fill(0);
                }
            }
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
        body: WireBody<'_>,
    ) {
        let body_count = body.body_count();
        if prev_width == SymbolWidth::U8 || !self.lens_pad.is_empty() || !self.table16.is_empty() {
            // Release unused U8 TLS backing buffers when a cached slot transitions to packed.
            self.lens_pad = Vec::new();
            self.table16 = Vec::new();
        }
        if self.u12_meta.len() < table_capacity {
            self.u12_meta.resize(table_capacity, 0);
        } else {
            self.u12_meta.truncate(table_capacity);
        }
        let backing = match body {
            WireBody::Flat {
                lens: raw_lens,
                phrases: raw_bytes,
            } => {
                let mut off = 0u32;
                for (slot, &phrase_len) in self.u12_meta[..body_count].iter_mut().zip(raw_lens) {
                    *slot = (u32::from(phrase_len) << U12_META_LEN_SHIFT) | off;
                    off += u32::from(phrase_len);
                }
                raw_bytes
            }
            WireBody::Pooled { descs, pool, .. } => {
                let compact = pool.len() <= COMPACT_POOL_MAX_LEN;
                for (symbol_index, slot) in self.u12_meta[..body_count].iter_mut().enumerate() {
                    let (off, phrase_len) = decode_pool_desc(descs, compact, symbol_index);
                    *slot = (narrow::<u32, _>(phrase_len) << U12_META_LEN_SHIFT)
                        | narrow::<u32, _>(off);
                }
                pool
            }
        };
        if body_count < table_capacity {
            self.u12_meta[body_count..table_capacity].fill(0);
        }
        // Reuse existing `u12_bytes` backing without re-zeroing the untouched tail beyond
        // `backing.len() + 16`; valid codes only load inside `0..backing.len() + 16`.
        let bytes_cap = u12_bytes_capacity(table_capacity);
        if self.u12_bytes.len() < bytes_cap {
            self.u12_bytes.resize(bytes_cap, 0);
        } else {
            self.u12_bytes.truncate(bytes_cap);
        }
        self.u12_bytes[..backing.len()].copy_from_slice(backing);
        self.u12_bytes[backing.len()..backing.len() + usize::from(PHRASE_LEN_MAX)].fill(0);
        self.u12_body_bytes = narrow(backing.len());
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
        Ok(self.any_phrase_len(code) as u64)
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
        if self.prefix_count == 0 && body_count == 256 && !CHECK_NON_ASCII {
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
        if self.width != SymbolWidth::U12 {
            if allow_long_prefix && self.prefix_count > 0 {
                let code0 = read_packed_token(self.width, payload, token_index);
                decoded += self.validate_token0_code::<CHECK_NON_ASCII>(
                    code0,
                    symbol_count,
                    non_ascii_bits,
                )?;
                token_index += 1;
            }
            while token_index < token_end {
                let code = read_packed_token(self.width, payload, token_index);
                decoded += self.validate_body_code::<CHECK_NON_ASCII>(
                    code,
                    body_count,
                    symbol_count,
                    non_ascii_bits,
                )?;
                token_index += 1;
            }
            return Ok(decoded);
        }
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
}

/// A serialized dictionary's validated wire slices, borrowed before any decode table exists.
enum WireBody<'a> {
    Flat {
        lens: &'a [u8],
        phrases: &'a [u8],
    },
    Pooled {
        body_count: usize,
        descs: &'a [u8],
        pool: &'a [u8],
    },
}

impl WireBody<'_> {
    #[inline(always)]
    const fn body_count(&self) -> usize {
        match *self {
            Self::Flat { lens, .. } => lens.len(),
            Self::Pooled { body_count, .. } => body_count,
        }
    }
}

struct WireSlices<'a> {
    width: SymbolWidth,
    len_max: u8,
    body: WireBody<'a>,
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

        // Invalid `width_tag = 5`.
        assert!(matches!(
            read_wire_for_test(&[1, 0, 5, 8, 1, b'a']),
            Err(FrseError::InvalidTag { tag: 5, .. })
        ));

        // 1-symbol U12 dictionary allocates the compact U12 power-of-two tier (1024 entries).
        let symbol_table = read_wire_for_test(&[1, 0, 1, 1, 1, b'a'])
            .expect("1-symbol U12 symbol table should parse");
        assert_eq!(symbol_table.width, SymbolWidth::U12);
        assert_eq!(symbol_table.table_capacity(), 1024);
    }

    #[test]
    fn read_wire_rejects_bad_shared_pool_and_width_overflow() {
        // Width capacity overflow for U9 (`513 > 512`), U10 (`1025 > 1024`), U11 (`2049 > 2048`).
        for (tag, bad_count) in [(2u8, 513u16), (3u8, 1025u16), (4u8, 2049u16)] {
            let mut buf = bad_count.to_le_bytes().to_vec();
            buf.extend_from_slice(&[tag, 1]);
            assert!(matches!(
                read_wire_for_test(&buf),
                Err(FrseError::CorruptBlock { .. })
            ));
        }

        // Corrupt SHARED_POOL_FLAG cases: pool_len < len_max, off + len > pool_len, non-canonical len_max.
        assert!(matches!(
            read_wire_for_test(&[1, 0, SHARED_POOL_FLAG, 4, 2, 0, 0, 0, b'a', b'b']),
            Err(FrseError::CorruptBlock { .. })
        ));
        assert!(matches!(
            read_wire_for_test(&[1, 0, SHARED_POOL_FLAG, 2, 2, 0, 0x01, 0x10, b'a', b'b']),
            Err(FrseError::CorruptBlock { .. })
        ));
        assert!(matches!(
            read_wire_for_test(&[1, 0, SHARED_POOL_FLAG, 2, 2, 0, 0x00, 0x00, b'a', b'b']),
            Err(FrseError::CorruptBlock { .. })
        ));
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
            assert_eq!(table.any_phrase(2), lp0);
            assert_eq!(table.any_phrase(3), lp1.as_slice());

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
        assert!(slot.prefix_bytes.capacity() >= 1600);

        // 2. Reload U12 non-UTF-8 without long prefixes: must release U8 buffers, shrink prefix
        //    buffers, and invalidate both `present_bytes` and `utf8_info`.
        let mut r_u12 = WireReader::new(&u12_wire);
        slot.reload_from_wire(&mut r_u12).expect("reload U12");
        assert_eq!(slot.width(), SymbolWidth::U12);
        assert_eq!(slot.table16.capacity(), 0);
        assert_eq!(slot.lens_pad.capacity(), 0);
        assert!(slot.prefix_bytes.capacity() <= 256);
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
}
