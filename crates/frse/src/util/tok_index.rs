//! Zero-copy 64-row block-indexed cumulative token-offset directory (`SymbolTokIndexView`)
//! with linear-slope `local_tok_ends` and a trailing 16-byte wire pad for branchless `O(1)`
//! 2-read random-access `tok_start..tok_end` lookups (zero 64-row FoR unpack, zero prefix sum).
//!
//! Wire layout (appended immediately after `[stream_len: u32][stream: stream_len]` in `Symbol`
//! `[7] RESIDUALS`):
//! - `num_rows == 0`: empty slice (`0` bytes).
//! - Mode 0 (constant `ctc` tokens/row across the entire page):
//!   `[0u8][ctc: u32 LE][0u8; 16]` (`21` bytes total).
//! - Mode 1 (`G = ceil(num_rows / 64)` blocks):
//!   `[1u8][total_tokens: u32 LE][block_dir: G * 8 bytes (tok_base: u32 LE, meta_off: u32 LE)][meta][0u8; 16]`
//!   Each group `g`'s metadata in `meta[meta_off..]` encodes `n_g = min(64, num_rows - 64*g)`
//!   cumulative local token ends `ends[0..n_g]` (`ends[r] = sum_{i=0..=r} tok_count[i]`):
//!   - `hdr == 0`: constant `ctc` tokens/row in this group, followed by `varint_u32(ctc)`.
//!   - `hdr in 1..=24` or `hdr == 32`: raw `tw = hdr`-bit LSB-first packed `ends[0..n_g]`.
//!   - `hdr = 0x80 | tw` (`tw in 1..=24`): fixed 3-byte linear-slope header
//!     `(base_tc: u8, min_delta: i16 LE)` followed by `n_g` `tw`-bit LSB-first residuals
//!     `res[0..n_g]`, where `ends[r] = ((r + 1) * base_tc + min_delta + res[r]) as u32`.

use std::ops::Range;

use super::wire::{PACKED_GROUP_SIZE, pack_lsb_u32, read_lsb_u32, unpack_lsb_u32};
use super::{low_u32, narrow, u64_to_usize};
use crate::errors::FrseError;

/// Trailing zero-byte pad at the end of every non-empty `Symbol` `[7] RESIDUALS` section,
/// guaranteeing `>= 16` readable bytes past both `stream` and `meta` for branchless `u64` loads.
pub(crate) const SYMBOL_WIRE_TAIL_PAD: usize = 16;

const MODE_CONSTANT: u8 = 0;
const MODE_BLOCK_DIR: u8 = 1;
const BLOCK_DIR_HEADER_BYTES: usize = 1 + size_of::<u32>();
const BLOCK_DIR_ENTRY_BYTES: usize = 8;
const CONSTANT_WIRE_LEN: usize = 1 + size_of::<u32>() + SYMBOL_WIRE_TAIL_PAD;

#[inline(always)]
fn bits_for_max(max_val: u32) -> u8 {
    if max_val == 0 {
        0
    } else {
        narrow(u32::BITS - max_val.leading_zeros())
    }
}

#[inline(always)]
fn load_u64_at_bit(buf: &[u8], bit_pos: usize) -> u64 {
    let byte_off = bit_pos >> 3;
    let bit_rem = bit_pos & 7;
    let word = u64::from_le_bytes(
        *buf[byte_off..]
            .first_chunk::<8>()
            .expect("SYMBOL_WIRE_TAIL_PAD guarantees >= 8 readable bytes"),
    );
    word >> bit_rem
}

#[inline]
fn write_varint_u32(mut v: u32, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(narrow::<u8, _>((v & 0x7F) | 0x80));
        v >>= 7;
    }
    out.push(narrow(v));
}

#[inline]
fn read_varint_u32(buf: &[u8], pos: &mut usize) -> Result<u32, FrseError> {
    let mut val = 0u32;
    let mut shift = 0u32;
    for _ in 0..5 {
        let Some(&b) = buf.get(*pos) else {
            return Err(FrseError::Truncated {
                expected: (*pos + 1) as u64,
                actual: buf.len() as u64,
            });
        };
        *pos += 1;
        if shift == 28 && (b & 0xF0) != 0 {
            return Err(FrseError::CorruptBlock {
                detail: "SymbolTokIndex varint overflows u32",
            });
        }
        val |= u32::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            if shift > 0 && b == 0 {
                return Err(FrseError::CorruptBlock {
                    detail: "SymbolTokIndex non-canonical overlong varint",
                });
            }
            return Ok(val);
        }
        shift += 7;
    }
    Err(FrseError::CorruptBlock {
        detail: "SymbolTokIndex varint exceeds 5 bytes",
    })
}

#[inline(always)]
fn read_varint_u32_fast(buf: &[u8], pos: usize) -> u32 {
    let b0 = buf[pos];
    if b0 < 0x80 {
        return u32::from(b0);
    }
    let mut p = pos;
    read_varint_u32(buf, &mut p).expect("validated SymbolTokIndex varint")
}

/// Write a single 64-row group's cumulative local token ends (`ends[0..n_g]`, monotonic) into
/// `out`, picking the smallest encoding among constant (`hdr=0`), raw bit-packed (`hdr=tw`), and
/// linear-slope residual (`hdr=0x80|tw_lin`).
fn write_group_ends(ends: &[u32], out: &mut Vec<u8>) {
    let n_g = ends.len();
    assert!(
        (1..=PACKED_GROUP_SIZE).contains(&n_g),
        "tok_index group size must be in 1..=PACKED_GROUP_SIZE"
    );
    let ctc = ends[0];
    let is_const = ends
        .iter()
        .enumerate()
        .all(|(i, &e)| u64::from(e) == u64::from(ctc) * ((i + 1) as u64));
    if is_const {
        out.push(0u8);
        write_varint_u32(ctc, out);
        return;
    }
    let max_end = ends[n_g - 1];
    let raw_tw = if max_end >= (1u32 << 24) {
        32u8
    } else {
        bits_for_max(max_end).max(1)
    };
    let raw_bytes = 1 + (n_g * usize::from(raw_tw)).div_ceil(8);

    // Try linear-slope residual: ends[r] = (r + 1) * base_tc + min_delta + res[r].
    // `max_end <= i32::MAX` and `base_tc <= 255, n_g <= 64` guarantee `pred <= 16_320`, so
    // `e.cast_signed() - pred` cannot overflow `i32` and subtracting `min_d` keeps residuals >= 0.
    if max_end <= (i32::MAX as u32) {
        let base_tc = ((u64::from(max_end) + (n_g as u64 / 2)) / (n_g as u64)).min(255) as i32;
        let mut min_d = i32::MAX;
        let mut max_d = i32::MIN;
        for (i, &e) in ends.iter().enumerate() {
            let pred = narrow::<i32, _>(i + 1) * base_tc;
            let d = e.cast_signed() - pred;
            min_d = min_d.min(d);
            max_d = max_d.max(d);
        }
        let span = i64::from(max_d) - i64::from(min_d);
        if min_d >= i32::from(i16::MIN) && min_d <= i32::from(i16::MAX) && span < (1i64 << 24) {
            let span_u32: u32 = narrow(span);
            let lin_tw = bits_for_max(span_u32).max(1);
            let lin_bytes = 4 + (n_g * usize::from(lin_tw)).div_ceil(8);
            if lin_bytes < raw_bytes {
                out.push(0x80 | lin_tw);
                out.push(narrow::<u8, _>(base_tc));
                out.extend_from_slice(&narrow::<i16, _>(min_d).to_le_bytes());
                let mut res = [0u32; PACKED_GROUP_SIZE];
                for (i, &e) in ends.iter().enumerate() {
                    let pred = narrow::<i32, _>(i + 1) * base_tc + min_d;
                    res[i] = (e.cast_signed() - pred).cast_unsigned();
                }
                pack_lsb_u32(&res[..n_g], lin_tw, out);
                return;
            }
        }
    }

    out.push(raw_tw);
    pack_lsb_u32(ends, raw_tw, out);
}

/// Serialize monotonic cumulative `token_offsets` (`len == num_rows + 1`, `token_offsets[0] == 0`)
/// into `out` using `SymbolTokIndex` (`Mode 0` constant or `Mode 1` 64-row `block_dir` +
/// cumulative linear-slope `local_tok_ends`) followed by [`SYMBOL_WIRE_TAIL_PAD`] zero bytes.
pub(crate) fn write_symbol_tok_index(token_offsets: &[u32], out: &mut Vec<u8>) {
    if token_offsets.len() <= 1 {
        return;
    }
    assert_eq!(token_offsets[0], 0, "token_offsets must start at 0");
    let num_rows = token_offsets.len() - 1;
    let first_cnt = token_offsets[1] - token_offsets[0];
    let all_const = token_offsets.windows(2).all(|w| w[1] - w[0] == first_cnt);
    if all_const {
        out.push(MODE_CONSTANT);
        out.extend_from_slice(&first_cnt.to_le_bytes());
        out.extend_from_slice(&[0u8; SYMBOL_WIRE_TAIL_PAD]);
        return;
    }

    let num_groups = num_rows.div_ceil(PACKED_GROUP_SIZE);
    out.push(MODE_BLOCK_DIR);
    out.extend_from_slice(&token_offsets[num_rows].to_le_bytes());
    let dir_start = out.len();
    out.resize(dir_start + num_groups * BLOCK_DIR_ENTRY_BYTES, 0);
    let meta_start = out.len();
    let mut ends = [0u32; PACKED_GROUP_SIZE];
    for g in 0..num_groups {
        let row_start = g * PACKED_GROUP_SIZE;
        let n_g = (num_rows - row_start).min(PACKED_GROUP_SIZE);
        let tok_base = token_offsets[row_start];
        let meta_off: u32 = narrow(out.len() - meta_start);
        let dir_off = dir_start + g * BLOCK_DIR_ENTRY_BYTES;
        out[dir_off..dir_off + 4].copy_from_slice(&tok_base.to_le_bytes());
        out[dir_off + 4..dir_off + 8].copy_from_slice(&meta_off.to_le_bytes());
        for i in 0..n_g {
            ends[i] = token_offsets[row_start + i + 1] - tok_base;
        }
        write_group_ends(&ends[..n_g], out);
    }
    out.extend_from_slice(&[0u8; SYMBOL_WIRE_TAIL_PAD]);
}

/// Zero-copy `O(1)` 2-read view over a `SymbolTokIndex` section.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SymbolTokIndexView<'a> {
    num_rows: u32,
    total_tokens: u32,
    kind: TokIndexKind<'a>,
}

#[derive(Debug, Clone, Copy)]
enum TokIndexKind<'a> {
    Empty,
    Constant(u32),
    BlockDir {
        block_dir: &'a [u8],
        /// `meta` PLUS the trailing `SYMBOL_WIRE_TAIL_PAD` (16 bytes) so `u64` bit loads never
        /// need end-of-slice bounds checks.
        meta_over: &'a [u8],
        num_groups: u32,
    },
}

#[inline(always)]
fn parse_dir_entry(block_dir: &[u8], g: usize) -> (u32, u32) {
    let off = g * BLOCK_DIR_ENTRY_BYTES;
    let w = u64::from_le_bytes(
        *block_dir[off..]
            .first_chunk::<8>()
            .expect("group index in bounds of block_dir"),
    );
    (low_u32(w), low_u32(w >> 32))
}

/// Parsed non-constant group header `(is_lin, bit_width, payload_byte_offset, base_tc, min_delta)`.
#[inline(always)]
fn parse_group_hdr(meta_over: &[u8], pos: usize) -> (bool, u8, usize, i32, i32) {
    let hdr = meta_over[pos];
    let is_lin = (hdr & 0x80) != 0;
    let bit_width = hdr & 0x7F;
    if is_lin {
        let base_tc = i32::from(meta_over[pos + 1]);
        let min_delta = i32::from(i16::from_le_bytes([meta_over[pos + 2], meta_over[pos + 3]]));
        (true, bit_width, pos + 4, base_tc, min_delta)
    } else {
        (false, bit_width, pos + 1, 0, 0)
    }
}

#[inline(always)]
fn apply_linear(is_lin: bool, lane: usize, base_tc: i32, min_delta: i32, raw: u32) -> u32 {
    if is_lin {
        narrow::<i32, _>(lane + 1)
            .wrapping_mul(base_tc)
            .wrapping_add(min_delta)
            .wrapping_add(raw.cast_signed())
            .cast_unsigned()
    } else {
        raw
    }
}

/// Read two adjacent cumulative local token ends `(ends[lane - 1], ends[lane])` (`lane >= 1`)
/// with a single header/slope parse and a single 64-bit load for `tw <= 24` or `tw == 32`.
#[inline(always)]
fn read_adjacent_ends(meta_over: &[u8], pos: usize, lane: usize) -> (u32, u32) {
    // Debug-only on hot per-row token-span lookup; callers handle lane 0 separately.
    debug_assert!(lane >= 1, "read_adjacent_ends requires lane >= 1");
    let (is_lin, bw_u8, payload_off, base_tc, min_delta) = parse_group_hdr(meta_over, pos);
    let bit_width = usize::from(bw_u8);
    let prev = lane - 1;
    let (raw_prev, raw_cur) = if bit_width == 32 {
        let off = payload_off + prev * 4;
        let word = u64::from_le_bytes(
            *meta_over[off..]
                .first_chunk::<8>()
                .expect("32-bit pair in bounds"),
        );
        (low_u32(word), low_u32(word >> 32))
    } else {
        // `bit_width <= 24`: `2 * bit_width <= 48 <= 57` valid bits after `load_u64_at_bit`.
        let mask = (1u64 << bit_width) - 1;
        let word = load_u64_at_bit(&meta_over[payload_off..], prev * bit_width);
        (low_u32(word & mask), low_u32((word >> bit_width) & mask))
    };
    (
        apply_linear(is_lin, prev, base_tc, min_delta, raw_prev),
        apply_linear(is_lin, lane, base_tc, min_delta, raw_cur),
    )
}

#[inline(always)]
fn read_single_end(meta_over: &[u8], pos: usize, lane: usize) -> u32 {
    if meta_over[pos] == 0 {
        return read_varint_u32_fast(meta_over, pos + 1).wrapping_mul(narrow::<u32, _>(lane + 1));
    }
    let (is_lin, bw_u8, payload_off, base_tc, min_delta) = parse_group_hdr(meta_over, pos);
    let raw = read_lsb_u32(&meta_over[payload_off..], bw_u8, lane);
    apply_linear(is_lin, lane, base_tc, min_delta, raw)
}

fn unpack_ends_from_meta(
    meta_over: &[u8],
    pos: usize,
    n_g: usize,
    out: &mut [u32; PACKED_GROUP_SIZE],
) -> Result<usize, FrseError> {
    let meta_len = meta_over.len() - SYMBOL_WIRE_TAIL_PAD;
    if pos >= meta_len {
        return Err(FrseError::CorruptBlock {
            detail: "SymbolTokIndex group meta_off out of bounds",
        });
    }
    if meta_over[pos] == 0 {
        let mut p = pos + 1;
        let ctc = read_varint_u32(&meta_over[..meta_len], &mut p)?;
        let mut acc = 0u32;
        for slot in &mut out[..n_g] {
            acc = acc.checked_add(ctc).ok_or(FrseError::CorruptBlock {
                detail: "SymbolTokIndex constant group token count overflows u32",
            })?;
            *slot = acc;
        }
        return Ok(p);
    }
    let (is_lin, bw_u8, base, base_tc, min_delta) = parse_group_hdr(meta_over, pos);
    let tw = usize::from(bw_u8);
    if !((1..=24).contains(&tw) || (!is_lin && tw == 32)) {
        return Err(FrseError::CorruptBlock {
            detail: "SymbolTokIndex invalid group header bit width",
        });
    }
    let next_pos = base + (n_g * tw).div_ceil(8);
    if next_pos > meta_len {
        return Err(FrseError::Truncated {
            expected: next_pos as u64,
            actual: meta_len as u64,
        });
    }
    let rem_bits = (n_g * tw) & 7;
    if rem_bits != 0 && (meta_over[next_pos - 1] >> rem_bits) != 0 {
        return Err(FrseError::CorruptBlock {
            detail: "SymbolTokIndex non-zero trailing padding bits",
        });
    }
    unpack_lsb_u32(&meta_over[base..], n_g, bw_u8, out);
    if is_lin {
        let mut acc = min_delta.wrapping_add(base_tc);
        for slot in &mut out[..n_g] {
            let v = i64::from(acc) + i64::from(*slot);
            if v < 0 || v > i64::from(u32::MAX) {
                return Err(FrseError::CorruptBlock {
                    detail: "SymbolTokIndex linear-slope end out of u32 range",
                });
            }
            *slot = narrow(v);
            acc = acc.wrapping_add(base_tc);
        }
    }
    Ok(next_pos)
}

impl<'a> SymbolTokIndexView<'a> {
    #[inline]
    fn open_constant(section: &'a [u8], num_rows: u32) -> Result<Self, FrseError> {
        if section.len() != CONSTANT_WIRE_LEN {
            return Err(FrseError::CorruptBlock {
                detail: "SymbolTokIndex constant section length mismatch",
            });
        }
        let ctc = u32::from_le_bytes([section[1], section[2], section[3], section[4]]);
        let total_tokens = u32::try_from(u64::from(ctc) * u64::from(num_rows)).map_err(|_| {
            FrseError::CorruptBlock {
                detail: "SymbolTokIndex constant total tokens overflows u32",
            }
        })?;
        Ok(Self {
            num_rows,
            total_tokens,
            kind: TokIndexKind::Constant(ctc),
        })
    }

    #[inline]
    fn open_block_dir_trusted(section: &'a [u8], num_rows: u32) -> Result<Self, FrseError> {
        let num_groups = (num_rows as usize).div_ceil(PACKED_GROUP_SIZE);
        let dir_bytes =
            num_groups
                .checked_mul(BLOCK_DIR_ENTRY_BYTES)
                .ok_or(FrseError::CorruptBlock {
                    detail: "SymbolTokIndex directory size overflow",
                })?;
        let meta_start = BLOCK_DIR_HEADER_BYTES + dir_bytes;
        let min_len = meta_start + SYMBOL_WIRE_TAIL_PAD;
        if section.len() < min_len {
            return Err(FrseError::Truncated {
                expected: min_len as u64,
                actual: section.len() as u64,
            });
        }
        let total_tokens = u32::from_le_bytes([section[1], section[2], section[3], section[4]]);
        Ok(Self {
            num_rows,
            total_tokens,
            kind: TokIndexKind::BlockDir {
                block_dir: &section[BLOCK_DIR_HEADER_BYTES..meta_start],
                meta_over: &section[meta_start..],
                num_groups: narrow(num_groups),
            },
        })
    }

    /// Open a trusted `SymbolTokIndex` section in `O(1)` time.
    pub(crate) fn open_trusted(section: &'a [u8], num_rows: u32) -> Result<Self, FrseError> {
        if num_rows == 0 {
            if !section.is_empty() {
                return Err(FrseError::CorruptBlock {
                    detail: "empty SymbolTokIndex must have zero bytes",
                });
            }
            return Ok(Self {
                num_rows: 0,
                total_tokens: 0,
                kind: TokIndexKind::Empty,
            });
        }
        let Some(&mode) = section.first() else {
            return Err(FrseError::Truncated {
                expected: 1,
                actual: 0,
            });
        };
        match mode {
            MODE_CONSTANT => Self::open_constant(section, num_rows),
            MODE_BLOCK_DIR => Self::open_block_dir_trusted(section, num_rows),
            _ => Err(FrseError::CorruptBlock {
                detail: "SymbolTokIndex unknown mode tag",
            }),
        }
    }

    /// Fully validate an untrusted `SymbolTokIndex` section and return `(view, total_tokens)`.
    pub(crate) fn validate(section: &'a [u8], num_rows: u32) -> Result<(Self, u32), FrseError> {
        if num_rows == 0 {
            let view = Self::open_trusted(section, 0)?;
            return Ok((view, 0));
        }
        let Some(&mode) = section.first() else {
            return Err(FrseError::Truncated {
                expected: 1,
                actual: 0,
            });
        };
        if section.len() < SYMBOL_WIRE_TAIL_PAD {
            return Err(FrseError::Truncated {
                expected: SYMBOL_WIRE_TAIL_PAD as u64,
                actual: section.len() as u64,
            });
        }
        if section[section.len() - SYMBOL_WIRE_TAIL_PAD..]
            .iter()
            .any(|&b| b != 0)
        {
            return Err(FrseError::CorruptBlock {
                detail: "SymbolTokIndex trailing pad bytes must be zero",
            });
        }
        match mode {
            MODE_CONSTANT => {
                let view = Self::open_constant(section, num_rows)?;
                Ok((view, view.total_tokens))
            }
            MODE_BLOCK_DIR => Self::validate_block_dir(section, num_rows),
            _ => Err(FrseError::CorruptBlock {
                detail: "SymbolTokIndex unknown mode tag",
            }),
        }
    }

    fn validate_block_dir(section: &'a [u8], num_rows: u32) -> Result<(Self, u32), FrseError> {
        let view = Self::open_block_dir_trusted(section, num_rows)?;
        let header_total_tokens = view.total_tokens;
        let TokIndexKind::BlockDir {
            block_dir,
            meta_over,
            num_groups,
        } = view.kind
        else {
            unreachable!("open_block_dir_trusted always produces BlockDir");
        };
        let num_groups = num_groups as usize;
        let meta_len = meta_over.len() - SYMBOL_WIRE_TAIL_PAD;
        let mut expected_tok_base = 0u32;
        let mut expected_meta_off = 0usize;
        let mut ends = [0u32; PACKED_GROUP_SIZE];
        let mut first_row_cnt = None;
        let mut all_same_cnt = true;
        for g in 0..num_groups {
            let (tok_base, meta_off) = parse_dir_entry(block_dir, g);
            if tok_base != expected_tok_base || meta_off as usize != expected_meta_off {
                return Err(FrseError::CorruptBlock {
                    detail: "SymbolTokIndex block_dir entry mismatch",
                });
            }
            let n_g = ((num_rows as usize) - g * PACKED_GROUP_SIZE).min(PACKED_GROUP_SIZE);
            expected_meta_off =
                unpack_ends_from_meta(meta_over, meta_off as usize, n_g, &mut ends)?;
            let mut prev = 0u32;
            for &e in &ends[..n_g] {
                if e < prev {
                    return Err(FrseError::CorruptBlock {
                        detail: "SymbolTokIndex cumulative local_tok_ends are non-monotonic",
                    });
                }
                let cnt = e - prev;
                match first_row_cnt {
                    None => first_row_cnt = Some(cnt),
                    Some(c) if c != cnt => all_same_cnt = false,
                    Some(_) => {}
                }
                prev = e;
            }
            expected_tok_base =
                expected_tok_base
                    .checked_add(prev)
                    .ok_or(FrseError::CorruptBlock {
                        detail: "SymbolTokIndex cumulative token base overflows u32",
                    })?;
        }
        if expected_meta_off != meta_len {
            return Err(FrseError::CorruptBlock {
                detail: "SymbolTokIndex trailing bytes in metadata",
            });
        }
        if all_same_cnt {
            return Err(FrseError::CorruptBlock {
                detail: "SymbolTokIndex constant token counts must use Mode 0",
            });
        }
        if header_total_tokens != expected_tok_base {
            return Err(FrseError::CorruptBlock {
                detail: "SymbolTokIndex header total_tokens mismatch",
            });
        }
        Ok((view, expected_tok_base))
    }

    #[inline(always)]
    pub(crate) const fn group_count(&self) -> usize {
        match self.kind {
            TokIndexKind::Empty => 0,
            TokIndexKind::Constant(_) => (self.num_rows as usize).div_ceil(PACKED_GROUP_SIZE),
            TokIndexKind::BlockDir { num_groups, .. } => num_groups as usize,
        }
    }

    #[inline(always)]
    pub(crate) fn group_tok_base(&self, g: usize) -> usize {
        match self.kind {
            TokIndexKind::Empty => 0,
            TokIndexKind::Constant(ctc) => {
                let row = (g * PACKED_GROUP_SIZE).min(self.num_rows as usize);
                u64_to_usize(u64::from(ctc) * (row as u64))
            }
            TokIndexKind::BlockDir {
                block_dir,
                num_groups,
                ..
            } => {
                if g >= num_groups as usize {
                    self.total_tokens as usize
                } else {
                    parse_dir_entry(block_dir, g).0 as usize
                }
            }
        }
    }

    /// Strict `O(1)` 1-read cumulative token offset at `row_idx` (`0..=num_rows`).
    #[inline(always)]
    pub(crate) fn tok_offset_at(&self, row_idx: usize) -> usize {
        if row_idx >= self.num_rows as usize {
            return self.total_tokens as usize;
        }
        match self.kind {
            TokIndexKind::Empty => 0,
            TokIndexKind::Constant(ctc) => u64_to_usize(u64::from(ctc) * (row_idx as u64)),
            TokIndexKind::BlockDir {
                block_dir,
                meta_over,
                ..
            } => {
                let g = row_idx >> 6;
                let lane = row_idx & 63;
                let (tok_base, meta_off) = parse_dir_entry(block_dir, g);
                if lane == 0 {
                    tok_base as usize
                } else {
                    (tok_base as usize)
                        + (read_single_end(meta_over, meta_off as usize, lane - 1) as usize)
                }
            }
        }
    }

    /// Strict `O(1)` 2-read token range `start..end` for `row_idx` (`row_idx < num_rows`).
    #[inline(always)]
    pub(crate) fn tok_span_at(&self, row_idx: usize) -> Range<usize> {
        match self.kind {
            TokIndexKind::Empty => 0..0,
            TokIndexKind::Constant(ctc) => {
                let s = u64_to_usize(u64::from(ctc) * (row_idx as u64));
                s..s + (ctc as usize)
            }
            TokIndexKind::BlockDir {
                block_dir,
                meta_over,
                ..
            } => {
                let g = row_idx >> 6;
                let lane = row_idx & 63;
                let (tok_base, meta_off) = parse_dir_entry(block_dir, g);
                let pos = meta_off as usize;
                let base = tok_base as usize;
                let hdr = meta_over[pos];
                if hdr == 0 {
                    let ctc = read_varint_u32_fast(meta_over, pos + 1) as usize;
                    let s = base + lane * ctc;
                    return s..s + ctc;
                }
                if lane == 0 {
                    let end = read_single_end(meta_over, pos, 0) as usize;
                    base..(base + end)
                } else {
                    let (start, end) = read_adjacent_ends(meta_over, pos, lane);
                    (base + start as usize)..(base + end as usize)
                }
            }
        }
    }

    /// Unpack cumulative token offsets for 64-row group `g` into `tok_offs[0..=glen]`, returning
    /// `glen`.
    #[inline]
    pub(crate) fn unpack_group_tok_offsets(
        &self,
        g: usize,
        tok_offs: &mut [usize; PACKED_GROUP_SIZE + 1],
    ) -> usize {
        let row_start = g * PACKED_GROUP_SIZE;
        let glen = (self.num_rows as usize)
            .saturating_sub(row_start)
            .min(PACKED_GROUP_SIZE);
        if glen == 0 {
            tok_offs[0] = self.total_tokens as usize;
            return 0;
        }
        match self.kind {
            TokIndexKind::Empty => {
                tok_offs[0] = 0;
                0
            }
            TokIndexKind::Constant(ctc) => {
                let ctc = ctc as usize;
                let mut acc = row_start * ctc;
                tok_offs[0] = acc;
                for slot in &mut tok_offs[1..=glen] {
                    acc += ctc;
                    *slot = acc;
                }
                glen
            }
            TokIndexKind::BlockDir {
                block_dir,
                meta_over,
                ..
            } => {
                let (tok_base, meta_off) = parse_dir_entry(block_dir, g);
                let base = tok_base as usize;
                let pos = meta_off as usize;
                tok_offs[0] = base;
                if meta_over[pos] == 0 {
                    let ctc = read_varint_u32_fast(meta_over, pos + 1) as usize;
                    let mut acc = base;
                    for slot in &mut tok_offs[1..=glen] {
                        acc += ctc;
                        *slot = acc;
                    }
                    return glen;
                }
                let mut ends = [0u32; PACKED_GROUP_SIZE];
                unpack_ends_from_meta(meta_over, pos, glen, &mut ends)
                    .expect("validated SymbolTokIndex group");
                for (dst, &e) in tok_offs[1..=glen].iter_mut().zip(&ends[..glen]) {
                    *dst = base + (e as usize);
                }
                glen
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_constant_raw_linear_and_large_ends() {
        // 1. Constant 3 tokens/row across 200 rows.
        let const_offs: Vec<u32> = (0..=200u32).map(|i| i * 3).collect();
        let mut wire = Vec::new();
        write_symbol_tok_index(&const_offs, &mut wire);
        assert_eq!(wire.len(), CONSTANT_WIRE_LEN);
        let (view, total) = SymbolTokIndexView::validate(&wire, 200).expect("valid const");
        assert_eq!(total, 600);
        for r in 0..200 {
            assert_eq!(view.tok_span_at(r), (r * 3)..((r + 1) * 3));
            assert_eq!(view.tok_offset_at(r), r * 3);
        }
        assert_eq!(view.tok_offset_at(200), 600);

        // 2. Variable rows hitting constant group, linear-slope group, and raw group + partial tail.
        let mut var_offs = vec![0u32];
        for i in 0..200u32 {
            let cnt = match i / 64 {
                0 => 5,           // constant group (hdr=0)
                1 => 8 + (i % 4), // tight linear slope
                2 => {
                    if i.is_multiple_of(17) {
                        0
                    } else {
                        20 + (i % 7)
                    }
                }
                _ => i % 3, // partial 8-row tail
            };
            var_offs.push(var_offs.last().copied().unwrap() + cnt);
        }
        wire.clear();
        write_symbol_tok_index(&var_offs, &mut wire);
        let (var_view, var_total) = SymbolTokIndexView::validate(&wire, 200).expect("valid var");
        assert_eq!(var_total, *var_offs.last().unwrap());
        for r in 0..200 {
            assert_eq!(
                var_view.tok_span_at(r),
                (var_offs[r] as usize)..(var_offs[r + 1] as usize)
            );
            assert_eq!(var_view.tok_offset_at(r), var_offs[r] as usize);
        }
        let mut offs = [0usize; PACKED_GROUP_SIZE + 1];
        for g in 0..var_view.group_count() {
            let glen = var_view.unpack_group_tok_offsets(g, &mut offs);
            for lane in 0..glen {
                let r = g * PACKED_GROUP_SIZE + lane;
                assert_eq!(offs[lane], var_offs[r] as usize);
                assert_eq!(offs[lane + 1], var_offs[r + 1] as usize);
            }
        }

        // 3. `tw == 32` (`ends >= 1 << 24`) and `num_rows == 0` roundtrip.
    }

    #[test]
    fn roundtrip_empty_and_tw32() {
        let (empty_view, empty_total) = SymbolTokIndexView::validate(&[], 0).expect("empty");
        assert_eq!(empty_total, 0);
        assert_eq!(empty_view.group_count(), 0);
        assert_eq!(empty_view.tok_offset_at(0), 0);

        let big_offs = vec![0u32, 1 << 24, (1 << 24) + 5, (1 << 25) + 7];
        let mut wire = Vec::new();
        write_symbol_tok_index(&big_offs, &mut wire);
        let (big_view, big_total) = SymbolTokIndexView::validate(&wire, 3).expect("tw=32");
        assert_eq!(big_total, (1 << 25) + 7);
        for r in 0..3 {
            assert_eq!(
                big_view.tok_span_at(r),
                (big_offs[r] as usize)..(big_offs[r + 1] as usize)
            );
        }
    }

    #[test]
    fn rejects_corrupt_and_non_canonical_wire() {
        let mut wire = Vec::new();
        write_symbol_tok_index(&[0, 1 << 24, (1 << 24) + 5, (1 << 25) + 7], &mut wire);

        let mut bad_pad = wire;
        *bad_pad.last_mut().unwrap() = 1;
        assert!(SymbolTokIndexView::validate(&bad_pad, 3).is_err());

        // Non-empty bytes for 0 rows.
        assert!(SymbolTokIndexView::validate(&[0u8], 0).is_err());
        // Empty bytes for >0 rows / unknown mode tag / wrong Mode 0 length.
        assert!(SymbolTokIndexView::validate(&[], 1).is_err());
        assert!(SymbolTokIndexView::validate(&[2u8; 21], 1).is_err());
        assert!(SymbolTokIndexView::validate(&[0u8; 20], 1).is_err());
        // Mode 0 ctc * num_rows overflow.
        let mut ovf = vec![0u8];
        ovf.extend_from_slice(&u32::MAX.to_le_bytes());
        ovf.extend_from_slice(&[0u8; 16]);
        assert!(SymbolTokIndexView::validate(&ovf, 2).is_err());

        let mode1 = |total: u32, meta: &[u8]| {
            let mut buf = vec![1u8];
            buf.extend_from_slice(&total.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(meta);
            buf.extend_from_slice(&[0u8; 16]);
            buf
        };
        // Mode 1 encoding a constant page must be rejected (canonicality).
        assert!(SymbolTokIndexView::validate(&mode1(12, &[0u8, 3u8]), 4).is_err());
        // Overlong LEB128 varint in hdr=0 group (`[0x80, 0x00]`).
        assert!(SymbolTokIndexView::validate(&mode1(0, &[0u8, 0x80, 0x00]), 2).is_err());
        // Non-zero trailing padding bits in raw bit-packed group (tw=1, n_g=3 -> 5 unused high bits).
        assert!(SymbolTokIndexView::validate(&mode1(1, &[1u8, 0b1000_0110]), 3).is_err());
        // Invalid bit width (`tw = 25`).
        assert!(SymbolTokIndexView::validate(&mode1(0, &[25]), 2).is_err());
        // Non-monotonic cumulative ends (`[2, 1]`).
        assert!(SymbolTokIndexView::validate(&mode1(1, &[8u8, 2, 1]), 2).is_err());
        // Header total_tokens mismatch.
        assert!(SymbolTokIndexView::validate(&mode1(99, &[8u8, 1, 2]), 2).is_err());
    }
}
