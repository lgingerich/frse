//! Compressed-domain query primitives for `SymbolTable` (`U8` and continuous `U12`): first-token
//! verdicts, early-exit token equality/prefix/suffix/range/case-insensitive comparisons, and the
//! homomorphic Shift-And NFA ([`NfaFilter`]) for exact `CONTAINS(needle)`.
//!
//! The `& (N - 1)` code masks here follow the trust requirement in `decode.rs`: they elide bounds
//! checks and are only correct on validated streams (every code `< symbol_count`).

use std::cmp::Ordering;
use std::ops::{ControlFlow, Range};

use fearless_simd::{Simd, SimdBase, SimdMask, mask8x16, mask16x8, prelude::*, u8x16, u16x8};

use super::decode::{read_u12_token, unpack_u12_pair};
use super::{SymbolTable, SymbolWidth, U12_META_LEN_SHIFT, U12_META_OFF_MASK, u12_byte_offset};
use crate::codecs::{BetweenVerdict, Verdict};
use crate::util::bytes::{ascii_lower_word, lcp_len, lcp_len_case, mask8x16_any};
use crate::util::slop::padded_tail_copy;
use crate::util::{narrow, u64_to_usize};

/// Sentinel in `tok0_lcp` tables: token 0 starts with all of `target` (`cur_lcp == target.len()`).
pub(crate) const TOK0_LCP_MATCHED: u8 = 254;
/// Sentinel in `tok0_lcp` / `tok0_ord_lcp` / `tok0_max_lcp` tables: token 0 is undecided and
/// callers must inspect remaining tokens.
pub(crate) const TOK0_LCP_UNDECIDED: u8 = 255;
/// Base offset for `Ordering::Greater` entries in `tok0_ord_lcp` tables (`0..126` = `Less(lcp)`,
/// `126..252` = `Greater(lcp)`, `255` = `Undecided`).
pub(crate) const TOK0_ORD_GT_BASE: u8 = 126;
/// Sentinel in `tok0_ord_lcp` tables: token 0 is a prefix of `bound` (or `lcp >= 126`).
pub(crate) const TOK0_ORD_UNDECIDED: u8 = 255;

/// Lexicographic byte-slice comparison, optionally ASCII case-insensitive.
#[inline(always)]
pub(crate) fn cmp_bytes_case<const IGNORE_ASCII_CASE: bool>(a: &[u8], b: &[u8]) -> Ordering {
    if !IGNORE_ASCII_CASE {
        return a.cmp(b);
    }
    let lcp = lcp_len_case::<true>(a, b);
    if lcp == a.len() || lcp == b.len() {
        a.len().cmp(&b.len())
    } else {
        a[lcp]
            .to_ascii_lowercase()
            .cmp(&b[lcp].to_ascii_lowercase())
    }
}

/// Result of backward suffix matching over a `Delta16` row's suffix tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SuffixMatch {
    /// Suffix tokens had `>= suffix.len()` bytes and matched `suffix` in full.
    Match,
    /// A byte inside the suffix tokens disagreed with `suffix`.
    Mismatch,
    /// All suffix tokens matched the tail of `suffix`, but `s_len < suffix.len()`, so the
    /// remaining prefix bytes must be checked via `Delta16` backward walk / `const_prefix`.
    NeedPrefix,
}

/// Compare `a[start..]` and `b[start..]` assuming `a[..start]` and `b[..start]` already match,
/// returning `(Ordering, full_lcp)` using `u64` word compares (zero libc `memcmp`).
#[inline(always)]
fn cmp_lcp_from<const IGNORE_ASCII_CASE: bool>(
    a: &[u8],
    b: &[u8],
    start: usize,
) -> (Ordering, usize) {
    let lcp = start + lcp_len_case::<IGNORE_ASCII_CASE>(&a[start..], &b[start..]);
    let ord = if lcp == a.len() || lcp == b.len() {
        a.len().cmp(&b.len())
    } else if IGNORE_ASCII_CASE {
        a[lcp]
            .to_ascii_lowercase()
            .cmp(&b[lcp].to_ascii_lowercase())
    } else {
        a[lcp].cmp(&b[lcp])
    };
    (ord, lcp)
}

/// Given `sorted_needles` sorted by [`cmp_bytes_case`], return `(max_lcp, exact_match)` against
/// `row` in `O(log K)` using LCP-tracked binary search (never re-scanning the already-matched
/// prefix across bisection steps and avoiding libc `memcmp`).
#[inline]
pub(crate) fn max_lcp_in_sorted<const IGNORE_ASCII_CASE: bool>(
    row: &[u8],
    sorted_needles: &[&[u8]],
) -> (usize, bool) {
    let mut lo = 0usize;
    let mut hi = sorted_needles.len();
    let mut lo_lcp = 0usize;
    let mut hi_lcp = 0usize;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let known = lo_lcp.min(hi_lcp);
        let (ord, lcp) = cmp_lcp_from::<IGNORE_ASCII_CASE>(sorted_needles[mid], row, known);
        match ord {
            Ordering::Less => {
                lo = mid + 1;
                lo_lcp = lcp;
            }
            Ordering::Greater => {
                hi = mid;
                hi_lcp = lcp;
            }
            Ordering::Equal => return (row.len(), true),
        }
    }
    (lo_lcp.max(hi_lcp), false)
}

/// Bytes in one symbol table entry, the longest a phrase can be.
const PHRASE_BYTES: usize = 16;

/// An `IN` target's first [`PHRASE_BYTES`] bytes ([`head_be`]) and its length, capped at
/// [`PHRASE_BYTES`] (enough to tell whether a phrase fits). Ordered by `head`, then `len`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct NeedleHead {
    head: u128,
    len: u8,
}

/// The [`NeedleHead`]s of an `IN` list, sorted and deduplicated, as
/// [`SymbolTable::build_in_verdicts`] takes them. Built once per list and reused across blocks.
#[derive(Debug, Clone)]
pub(crate) struct NeedleHeads(Box<[NeedleHead]>);

impl NeedleHeads {
    pub(crate) fn new<const IGNORE_ASCII_CASE: bool>(targets: &[&[u8]]) -> Self {
        let mut heads: Vec<NeedleHead> = targets
            .iter()
            .map(|&target| NeedleHead {
                head: head_be_case::<IGNORE_ASCII_CASE>(target),
                len: narrow(target.len().min(PHRASE_BYTES)),
            })
            .collect();
        heads.sort_unstable();
        // Duplicates would lengthen the verdict scan without changing its answer.
        heads.dedup();
        Self(heads.into_boxed_slice())
    }
}

/// Reversed last 16 bytes of each `IN` target, sorted and deduplicated, for
/// [`SymbolTable::build_in_suffix_verdicts`].
#[derive(Debug, Clone)]
pub(crate) struct NeedleTails(Box<[NeedleHead]>);

impl NeedleTails {
    pub(crate) fn new<const IGNORE_ASCII_CASE: bool>(targets: &[&[u8]]) -> Self {
        let mut tails: Vec<NeedleHead> = targets
            .iter()
            .map(|&target| NeedleHead {
                head: rev_tail_be_case::<IGNORE_ASCII_CASE>(target),
                len: narrow(target.len().min(PHRASE_BYTES)),
            })
            .collect();
        tails.sort_unstable();
        tails.dedup();
        Self(tails.into_boxed_slice())
    }
}

/// Reversed last `<= 16` bytes of `bytes`, left-aligned in a big-endian `u128` (the last byte
/// sits in bits `120..128`), optionally ASCII-lowercased.
#[inline(always)]
fn rev_tail_be_case<const IGNORE_ASCII_CASE: bool>(bytes: &[u8]) -> u128 {
    let mut rev = [0u8; PHRASE_BYTES];
    let len = bytes.len().min(PHRASE_BYTES);
    let tail = &bytes[bytes.len() - len..];
    for i in 0..len {
        let b = tail[len - 1 - i];
        rev[i] = if IGNORE_ASCII_CASE {
            b.to_ascii_lowercase()
        } else {
            b
        };
    }
    u128::from_be_bytes(rev)
}

/// The first 16 bytes of `bytes`, zero-padded, as a big-endian `u128`: numeric order is the
/// lexicographic order of the padded bytes, and byte `i` sits in bits `120 - 8i..128 - 8i`.
#[inline(always)]
fn head_be(bytes: &[u8]) -> u128 {
    head_be_case::<false>(bytes)
}

#[inline(always)]
fn head_be_case<const IGNORE_ASCII_CASE: bool>(bytes: &[u8]) -> u128 {
    let mut head = [0u8; PHRASE_BYTES];
    let len = bytes.len().min(PHRASE_BYTES);
    head[..len].copy_from_slice(&bytes[..len]);
    if IGNORE_ASCII_CASE {
        let lo = ascii_lower_word(u64::from_le_bytes([
            head[0], head[1], head[2], head[3], head[4], head[5], head[6], head[7],
        ]));
        let hi = ascii_lower_word(u64::from_le_bytes([
            head[8], head[9], head[10], head[11], head[12], head[13], head[14], head[15],
        ]));
        head[..8].copy_from_slice(&lo.to_le_bytes());
        head[8..].copy_from_slice(&hi.to_le_bytes());
    }
    u128::from_be_bytes(head)
}

/// The last 16 bytes of `bytes` as a big-endian `u128`, right-aligned (the last byte lowest).
#[inline(always)]
fn tail_be(bytes: &[u8]) -> u128 {
    let mut tail = [0u8; PHRASE_BYTES];
    let len = bytes.len().min(PHRASE_BYTES);
    tail[PHRASE_BYTES - len..].copy_from_slice(&bytes[bytes.len() - len..]);
    u128::from_be_bytes(tail)
}

/// Mask of the top `byte_count` bytes of a `u128` (`0..=16`).
#[inline(always)]
fn high_bytes_mask(byte_count: usize) -> u128 {
    assert!(
        byte_count <= PHRASE_BYTES,
        "a phrase compare spans at most 16 bytes"
    );
    if byte_count == 0 {
        0
    } else {
        u128::MAX << (8 * (PHRASE_BYTES - byte_count))
    }
}

/// Mask of the low `byte_count` bytes of a `u128` (`0..=16`).
#[inline(always)]
fn low_bytes_mask(byte_count: usize) -> u128 {
    assert!(
        byte_count <= PHRASE_BYTES,
        "a phrase compare spans at most 16 bytes"
    );
    if byte_count == 0 {
        0
    } else {
        u128::MAX >> (8 * (PHRASE_BYTES - byte_count))
    }
}

/// Pattern bytes the Shift-And [`NfaFilter`] tracks: a symbol's `emit`, `cont`, and `finish`
/// state masks are 16-bit fields packed into one `u64` entry, one bit per pattern byte.
pub(crate) const NFA_PATTERN_LEN_MAX: usize = 16;

/// Per-symbol fast-skip class stored in `start_flags[code]`:
/// - Low 2 bits (`START_MASK`): start class when `state == 0`:
///   - `START_NONE (0)`: `emit == 0 && hit_inside == 0` (complete no-op from `state == 0`).
///   - `START_EMIT (1)`: `emit != 0 && hit_inside == 0` (enters a partial match state).
///   - `START_HIT (2)`: `hit_inside != 0` (immediate match regardless of incoming state).
/// - Bit 2 (`ANCHOR_FLAG = 4`): set iff the symbol can cover byte `anchor_pos` of a valid match.
/// - Bit 3 (`EXIT_NONZERO_FLAG = 8`): set iff `(emit | cont_mask) != 0` (symbol can leave `state != 0`).
/// - Bit 4 (`FINISH_FLAG = 16`): set iff `finish_mask != 0` (symbol can complete an incoming partial match).
const START_NONE: u8 = 0;
const START_EMIT: u8 = 1;
const START_HIT: u8 = 2;
const START_MASK: u8 = 0b11;
const ANCHOR_FLAG: u8 = 0b00100;
const EXIT_NONZERO_FLAG: u8 = 0b01000;
const FINISH_FLAG: u8 = 0b10000;

/// Bit 57 of `nfa_masks[code]`: set iff at least one byte of the symbol's phrase matches
/// `pattern[0]` (`(char_mask[byte] & 1) != 0`). When clear and `state == 0`, stepping through
/// the entire phrase leaves `state == 0` at every interior byte with zero matches.
const PHRASE_HAS_FIRST_BYTE_BIT: u64 = 1u64 << 57;

/// Preloaded `fearless_simd` anchor-symbol matcher for `U8` [`NfaFilter`] scans when `state == 0`.
///
/// Built once per page scan inside `dispatch!` and reused across every group and row.
#[derive(Clone, Copy)]
pub(crate) enum U8NfaSimd<S: Simd> {
    /// Zero anchor symbols (`no_start_symbols == true`): never called from `state == 0`.
    Empty,
    /// Single anchor symbol (`1` `simd_eq` per 16 tokens).
    One(u8x16<S>),
    /// Two anchor symbols (`2` `simd_eq` + `1` OR per 16 tokens).
    Two(u8x16<S>, u8x16<S>),
    /// Three or four anchor symbols (`4` `simd_eq` + `3` ORs per 16 tokens).
    Four(u8x16<S>, u8x16<S>, u8x16<S>, u8x16<S>),
    /// General 256-bit anchor bitset (`concat_swizzle_dyn` + `swizzle_dyn` bit lookup per 16 tokens).
    Bitset {
        tbl_lo: u8x16<S>,
        tbl_hi: u8x16<S>,
        bit_lut: u8x16<S>,
        mask_7: u8x16<S>,
        zero: u8x16<S>,
    },
}

/// Preloaded 256-bit SIMD Bloom registers for [`U12NfaKind::Bloom`].
#[derive(Clone, Copy)]
pub(crate) struct U12BloomRegs<S: Simd> {
    tbl_lo0: u8x16<S>,
    tbl_lo1: u8x16<S>,
    tbl_hi0: u8x16<S>,
    tbl_hi1: u8x16<S>,
    bit_lut: u8x16<S>,
    mask_7: u8x16<S>,
    zero: u8x16<S>,
}

/// Preloaded `fearless_simd` anchor-symbol predicate for `U12` [`NfaFilter`] scans when
/// `state == 0`.
#[derive(Clone, Copy)]
enum U12NfaKind<S: Simd> {
    /// Zero anchor symbols (`no_start_symbols == true`): never matches from `state == 0`.
    Empty,
    /// Single anchor symbol (`1` `u16x8::simd_eq` per 8 unpacked tokens).
    One(u16x8<S>),
    /// Two anchor symbols (`2` `u16x8::simd_eq` + `1` OR per 8 unpacked tokens).
    Two(u16x8<S>, u16x8<S>),
    /// Three or four anchor symbols (`4` `u16x8::simd_eq` + `3` ORs per 8 unpacked tokens).
    Four(u16x8<S>, u16x8<S>, u16x8<S>, u16x8<S>),
    /// Two-projection 256-bit SIMD Bloom filter (`code & 0xFF` and `code >> 4`) over 16 unpacked
    /// `U12` tokens at a time. Used only when `pop_lo * pop_hi <= U12_BLOOM_MAX_PRODUCT`.
    Bloom(U12BloomRegs<S>),
    /// Too many anchors for the 2-projection Bloom filter; 8-way unrolled `start_flags`
    /// OR-reduction directly over the unpacked `[u16; 64]` stack tile.
    Scalar,
}

/// Preloaded `fearless_simd` anchor-symbol matcher and `U12` unpack constants for `U12`
/// [`NfaFilter`] scans when `state == 0`.
///
/// Built once per page scan inside `dispatch!` and reused across every group and row.
#[derive(Clone, Copy)]
pub(crate) struct U12NfaSimd<S: Simd> {
    regs: U12UnpackRegs<S>,
    kind: U12NfaKind<S>,
}

/// Stack-tile size (in `U12` tokens) for unified SIMD `U12` NFA scanning (`128 B` = 2 cache lines,
/// 4 × 16-token SIMD iterations). Small enough that early-matching rows (e.g. JSON header keys)
/// exit after unpacking at most 64 tokens instead of 256, while still amortizing tile setup on
/// full-row scans.
const U12_TILE_TOKENS: usize = 64;

/// Shared constants for unpacking 8 `U12` tokens (12 bytes) into `u16x8<S>`.
#[derive(Clone, Copy)]
struct U12UnpackRegs<S: Simd> {
    shuf: u8x16<S>,
    even_mask: u16x8<S>,
    odd_mask: u16x8<S>,
    pack_lo: u8x16<S>,
}

impl<S: Simd> U12UnpackRegs<S> {
    #[inline(always)]
    fn new(simd: S) -> Self {
        const U12_SHUF: [u8; 16] = [0, 1, 1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10, 10, 11];
        const EVEN_MASK: [u16; 8] = [0x0FFF, 0, 0x0FFF, 0, 0x0FFF, 0, 0x0FFF, 0];
        const ODD_MASK: [u16; 8] = [0, 0xFFFF, 0, 0xFFFF, 0, 0xFFFF, 0, 0xFFFF];
        const PACK_LO: [u8; 16] = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30];
        Self {
            shuf: u8x16::from_slice(simd, &U12_SHUF),
            even_mask: u16x8::from_slice(simd, &EVEN_MASK),
            odd_mask: u16x8::from_slice(simd, &ODD_MASK),
            pack_lo: u8x16::from_slice(simd, &PACK_LO),
        }
    }

    /// Unpack 8 even-aligned `U12` tokens from a 16-byte load (`chunk[0..12]` used) into `u16x8`.
    #[inline(always)]
    fn unpack8(self, simd: S, chunk: &[u8; 16]) -> u16x8<S> {
        let words: u16x8<S> = u8x16::from_slice(simd, chunk)
            .swizzle_dyn(self.shuf)
            .bitcast();
        (words & self.even_mask) | ((words >> 4) & self.odd_mask)
    }
}

/// Unpack `tokens` (`<= U12_TILE_TOKENS` tokens) from `payload` into `out[..len]`, masking each
/// code with `& (N - 1)`. Handles arbitrary even or odd `tokens.start` and unpadded tails.
#[inline(always)]
fn unpack_u12_tile<S: Simd, const N: usize>(
    simd: S,
    regs: U12UnpackRegs<S>,
    payload: &[u8],
    Range {
        start: mut tok,
        end: tok_end,
    }: Range<usize>,
    out: &mut [u16; U12_TILE_TOKENS],
) -> usize {
    let mask = N - 1;
    let mask_u16: u16 = narrow(mask);
    let mask_vec = u16x8::splat(simd, mask_u16);
    let mut dst = 0usize;
    if tok < tok_end && (tok & 1) != 0 {
        out[0] = narrow(read_u12_token(payload, tok) & mask);
        tok += 1;
        dst = 1;
    }
    let mut byte_off = u12_byte_offset(tok);
    while tok + 8 <= tok_end {
        let v = if let Some(chunk16) = payload.get(byte_off..).and_then(|s| s.first_chunk::<16>()) {
            regs.unpack8(simd, chunk16)
        } else {
            let pad = padded_tail_copy::<16>(&payload[byte_off..]);
            regs.unpack8(simd, &pad)
        } & mask_vec;
        let lanes: [u16; 8] = v.into();
        out[dst..dst + 8].copy_from_slice(&lanes);
        tok += 8;
        byte_off += 12;
        dst += 8;
    }
    while tok + 2 <= tok_end {
        let (c0, c1) = unpack_u12_pair([
            payload[byte_off],
            payload[byte_off + 1],
            payload[byte_off + 2],
        ]);
        out[dst] = narrow(c0 & mask);
        out[dst + 1] = narrow(c1 & mask);
        tok += 2;
        byte_off += 3;
        dst += 2;
    }
    if tok < tok_end {
        out[dst] = narrow(read_u12_token(payload, tok) & mask);
        dst += 1;
    }
    dst
}

/// Look up the masked `U12` code at `ti`, reading directly from the unpacked L1 `tile` when `ti`
/// lies inside `tile_base..tile_base + tile.len()` and falling back to `payload` only when an
/// anchor verification window straddles a tile boundary.
#[inline(always)]
fn u12_code_in_tile_or_payload<const N: usize>(
    payload: &[u8],
    tile: &[u16],
    tile_base: usize,
    ti: usize,
) -> usize {
    let mask = N - 1;
    let rel = ti.wrapping_sub(tile_base);
    if let Some(&c) = tile.get(rel) {
        usize::from(c) & mask
    } else {
        read_u12_token(payload, ti) & mask
    }
}

#[inline(always)]
fn mask16x8_any<S: Simd>(mask: mask16x8<S>) -> bool {
    let raw: [i16; 8] = mask.into();
    (raw[0] | raw[1] | raw[2] | raw[3] | raw[4] | raw[5] | raw[6] | raw[7]) != 0
}

/// Maximum `popcount(bloom_lo) * popcount(bloom_hi)` for [`U12NfaKind::Bloom`]:
/// `512 / 65536 = 0.78%` per-token pass rate -> `>= 88%` of 16-token chunks skip with zero scalar
/// table lookups (`FP_16 = 1 - (1 - 512/65536)^16 = 11.8%`, roughly `<= 22` random anchors).
const U12_BLOOM_MAX_PRODUCT: u32 = 512;

/// Zipf-rank weight numerator for `0..4096` `U12` symbol indices (`ZIPF_WEIGHT_NUM / (idx + 16)`).
/// `8192 / (4095 + 16) == 1 >= 1` guarantees every valid `U12` symbol has strictly positive weight,
/// so `freq[b] == 0` in `select_rarest_nfa_window` remains an exact missing-byte proof.
const ZIPF_WEIGHT_NUM: u32 = 8192;
const _: () = assert!(ZIPF_WEIGHT_NUM / (4095 + 16) >= 1);

/// Homomorphic compressed-symbol Shift-And NFA for compressed-domain `CONTAINS(needle)`.
///
/// Packs each symbol's complete Shift-And transition
/// `(emit, cont_mask, finish_mask, shift, hit_inside)` into one `u64` (fixed-width padded,
/// zero bounds checks) alongside a compact L1-resident `start_flags` byte per symbol:
/// - For `needle.len() <= 16`: **100% exact** (`is_exact == true`, zero false positives, zero
///   decoding).
/// - For `needle.len() > 16`: exact filter on the last 16 bytes of `needle`.
/// - Picks the rarest pattern position `anchor_pos in 0..pattern_len` across the symbol table so
///   `state == 0` scans skip 32 `U8` tokens at a time via `fearless_simd` ([`U8NfaSimd`]) or 16
///   `U12` tokens (24 bytes) at a time via [`U12NfaSimd`], running the exact Shift-And transition
///   only across the tiny `<= pattern_len`-token window around each anchor hit.
#[derive(Debug, Clone)]
pub(crate) struct NfaFilter<'a> {
    nfa_masks: &'a [u64],
    start_flags: &'a [u8],
    /// Per-byte bitmask of matching positions in the tracked `<= 16`-byte pattern (used by
    /// [`Self::eval_tail_state`] for `const_prefix` boundary crossings).
    char_mask: [u32; 256],
    /// 256-bit bitset of `code & 0xFF` for anchor symbols (exact for `U8`, low projection for
    /// `U12`).
    anchor_bloom_lo: [u8; 32],
    /// 256-bit bitset of `code >> 4` for `U12` anchor symbols (high projection for `U12` Bloom).
    u12_bloom_hi: [u8; 32],
    /// First up to 4 anchor codes (valid when `anchor_count <= 4`).
    anchors: [u16; 4],
    /// Number of symbols with `(start_flags[c] & ANCHOR_FLAG) != 0` (`0..=4096`).
    anchor_count: u16,
    /// Mask of non-accepting active suffix bits (`(1 << (pattern_len - 1)) - 1`).
    state_mask: u32,
    /// Bytes of the tracked pattern: the needle's last `<= 16` bytes.
    pattern_len: u8,
    /// Pattern byte position (`0..pattern_len`) with the fewest covering symbols.
    anchor_pos: u8,
    /// True when no valid match can occur from `state == 0` (either no starter symbol or some
    /// pattern position has zero covering symbols).
    no_start_symbols: bool,
    /// True when the `U12` 2-projection Bloom filter clears [`U12_BLOOM_MAX_PRODUCT`].
    u12_bloom_eligible: bool,
}

impl<'a> NfaFilter<'a> {
    fn empty(nfa_masks: &'a [u64], start_flags: &'a [u8], char_mask: [u32; 256]) -> Self {
        Self {
            nfa_masks,
            start_flags,
            char_mask,
            anchor_bloom_lo: [0u8; 32],
            u12_bloom_hi: [0u8; 32],
            anchors: [0u16; 4],
            anchor_count: 0,
            state_mask: 0,
            pattern_len: 0,
            anchor_pos: 0,
            no_start_symbols: false,
            u12_bloom_eligible: false,
        }
    }

    /// Length in bytes of the tracked pattern (`0..=16`).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn pattern_len(&self) -> usize {
        self.pattern_len as usize
    }

    /// True when no match can occur from `state == 0` (either no starter symbol or some pattern
    /// byte has zero covering symbols in the dictionary).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn no_start_symbols(&self) -> bool {
        self.no_start_symbols
    }

    /// Returns `true` iff symbol `code` contains the full tracked pattern within itself
    /// (`START_HIT`), independent of incoming NFA state.
    #[inline(always)]
    #[must_use]
    pub(crate) fn is_start_hit(&self, code: usize) -> bool {
        self.start_flags
            .get(code)
            .is_some_and(|&f| (f & START_MASK) >= START_HIT)
    }

    /// Preload `fearless_simd` anchor-symbol registers for `U8` scans.
    #[inline(always)]
    #[must_use]
    pub(crate) fn u8_simd<S: Simd>(&self, simd: S) -> U8NfaSimd<S> {
        const BIT_LUT: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        match self.anchor_count {
            0 => U8NfaSimd::Empty,
            1 => U8NfaSimd::One(u8x16::splat(simd, narrow(self.anchors[0]))),
            2 => U8NfaSimd::Two(
                u8x16::splat(simd, narrow(self.anchors[0])),
                u8x16::splat(simd, narrow(self.anchors[1])),
            ),
            3 => U8NfaSimd::Four(
                u8x16::splat(simd, narrow(self.anchors[0])),
                u8x16::splat(simd, narrow(self.anchors[1])),
                u8x16::splat(simd, narrow(self.anchors[2])),
                u8x16::splat(simd, narrow(self.anchors[2])),
            ),
            4 => U8NfaSimd::Four(
                u8x16::splat(simd, narrow(self.anchors[0])),
                u8x16::splat(simd, narrow(self.anchors[1])),
                u8x16::splat(simd, narrow(self.anchors[2])),
                u8x16::splat(simd, narrow(self.anchors[3])),
            ),
            _ => U8NfaSimd::Bitset {
                tbl_lo: u8x16::from_slice(simd, &self.anchor_bloom_lo[0..16]),
                tbl_hi: u8x16::from_slice(simd, &self.anchor_bloom_lo[16..32]),
                bit_lut: u8x16::from_slice(simd, &BIT_LUT),
                mask_7: u8x16::splat(simd, 7),
                zero: u8x16::splat(simd, 0),
            },
        }
    }

    /// Preload `fearless_simd` anchor-symbol registers and `U12` unpack constants for `U12` scans.
    #[inline(always)]
    #[must_use]
    pub(crate) fn u12_simd<S: Simd>(&self, simd: S) -> U12NfaSimd<S> {
        const BIT_LUT: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let kind = match self.anchor_count {
            0 => U12NfaKind::Empty,
            1 => U12NfaKind::One(u16x8::splat(simd, self.anchors[0])),
            2 => U12NfaKind::Two(
                u16x8::splat(simd, self.anchors[0]),
                u16x8::splat(simd, self.anchors[1]),
            ),
            3 => U12NfaKind::Four(
                u16x8::splat(simd, self.anchors[0]),
                u16x8::splat(simd, self.anchors[1]),
                u16x8::splat(simd, self.anchors[2]),
                u16x8::splat(simd, self.anchors[2]),
            ),
            4 => U12NfaKind::Four(
                u16x8::splat(simd, self.anchors[0]),
                u16x8::splat(simd, self.anchors[1]),
                u16x8::splat(simd, self.anchors[2]),
                u16x8::splat(simd, self.anchors[3]),
            ),
            _ if self.u12_bloom_eligible => U12NfaKind::Bloom(U12BloomRegs {
                tbl_lo0: u8x16::from_slice(simd, &self.anchor_bloom_lo[0..16]),
                tbl_lo1: u8x16::from_slice(simd, &self.anchor_bloom_lo[16..32]),
                tbl_hi0: u8x16::from_slice(simd, &self.u12_bloom_hi[0..16]),
                tbl_hi1: u8x16::from_slice(simd, &self.u12_bloom_hi[16..32]),
                bit_lut: u8x16::from_slice(simd, &BIT_LUT),
                mask_7: u8x16::splat(simd, 7),
                zero: u8x16::splat(simd, 0),
            }),
            _ => U12NfaKind::Scalar,
        };
        U12NfaSimd {
            regs: U12UnpackRegs::new(simd),
            kind,
        }
    }

    /// Advance the Shift-And NFA byte-by-byte through `prefix` starting from state `0`, returning
    /// the resulting suffix state (`& state_mask`) to pass as `init_state` to
    /// [`Self::scan_tokens_find`] / [`Self::scan_tokens`].
    ///
    /// Callers must check whether `prefix` itself contains the full needle (or tracked pattern)
    /// before calling this helper; `eval_tail_state` only tracks active partial matches crossing
    /// out of `prefix`.
    #[inline]
    #[must_use]
    pub(crate) fn eval_tail_state(&self, prefix: &[u8]) -> u32 {
        if self.pattern_len <= 1 || prefix.is_empty() {
            return 0;
        }
        let tail_start = prefix
            .len()
            .saturating_sub(usize::from(self.pattern_len) - 1);
        let mut state = 0u32;
        for &byte in &prefix[tail_start..] {
            state = (((state << 1) | 1) & self.char_mask[usize::from(byte)]) & self.state_mask;
        }
        state
    }

    #[inline(always)]
    fn step(transition: u64, state: &mut u32, hit: &mut u32) {
        *hit |= (((transition >> 56) as u32) & 1) | (*state & ((transition >> 32) as u32) & 0xFFFF);
        // The result keeps 16 state bits, so only the low 16 bits of each field matter.
        *state = (((*state << ((transition >> 48) & 15)) & (((transition >> 16) & 0xFFFF) as u32))
            | ((transition & 0xFFFF) as u32))
            & 0xFFFF;
    }

    /// Verify a candidate anchor token at `anchor_idx` in `compressed` (`U8`), returning the exact
    /// token offset where a match completes if one exists in its `[anchor - k .. anchor + m - k)`
    /// window.
    #[inline(never)]
    fn verify_u8_anchor(
        &self,
        nfa_masks: &[u64; 256],
        start_flags: &[u8; 256],
        compressed: &[u8],
        anchor_idx: usize,
    ) -> Option<usize> {
        let code = usize::from(compressed[anchor_idx]);
        let anchor_flags = start_flags[code];
        if (anchor_flags & START_MASK) >= START_HIT {
            return Some(anchor_idx);
        }
        // L1d neighbor pruning: if `anchor_code` cannot start a match from state 0 (`START_NONE`)
        // and the preceding token cannot exit with non-zero state, no match can pass through here.
        if (anchor_flags & START_MASK) == START_NONE
            && (anchor_idx == 0
                || (start_flags[usize::from(compressed[anchor_idx - 1])] & EXIT_NONZERO_FLAG) == 0)
        {
            return None;
        }
        if (anchor_flags & FINISH_FLAG) == 0 && anchor_idx + 1 >= compressed.len() {
            return None;
        }
        let k = usize::from(self.anchor_pos);
        let m = usize::from(self.pattern_len);
        let floor = anchor_idx.saturating_sub(k);
        let mut win_start = anchor_idx;
        while win_start > floor
            && (start_flags[usize::from(compressed[win_start - 1])] & EXIT_NONZERO_FLAG) != 0
        {
            win_start -= 1;
        }
        let win_end = (anchor_idx + m - k).min(compressed.len());
        let mut state = 0u32;
        let mut hit = 0u32;
        for (rel, &b) in compressed[win_start..win_end].iter().enumerate() {
            Self::step(nfa_masks[usize::from(b)], &mut state, &mut hit);
            if hit != 0 {
                return Some(win_start + rel);
            }
            if win_start + rel >= anchor_idx && state == 0 {
                return None;
            }
        }
        None
    }

    /// Verify a candidate anchor token at `anchor_idx` in `payload` (`U12`), returning the exact
    /// token index where a match completes if one exists in its `[anchor - k .. anchor + m - k)`
    /// window clamped to `token_start..token_end`.
    ///
    /// Reads directly from the L1-hot unpacked `tile` for indices inside `tile_base..tile_base +
    /// tile.len()` and falls back to `payload` only when the window straddles a tile boundary.
    #[inline(never)]
    fn verify_u12_anchor<const N: usize>(
        &self,
        (nfa_masks, start_flags): (&[u64; N], &[u8; N]),
        (payload, tile, tile_base): (&[u8], &[u16], usize),
        (token_start, token_end): (usize, usize),
        (anchor_idx, anchor_code): (usize, usize),
    ) -> Option<usize> {
        let anchor_flags = start_flags[anchor_code];
        if (anchor_flags & START_MASK) >= START_HIT {
            return Some(anchor_idx);
        }
        // L1d neighbor pruning: reject in 1 byte load when `anchor_code` needs an incoming state
        // that `anchor_idx - 1` cannot produce, or needs a following token that does not exist.
        if (anchor_flags & START_MASK) == START_NONE
            && (anchor_idx == token_start
                || (start_flags
                    [u12_code_in_tile_or_payload::<N>(payload, tile, tile_base, anchor_idx - 1)]
                    & EXIT_NONZERO_FLAG)
                    == 0)
        {
            return None;
        }
        if (anchor_flags & FINISH_FLAG) == 0 && anchor_idx + 1 >= token_end {
            return None;
        }
        let k = usize::from(self.anchor_pos);
        let m = usize::from(self.pattern_len);
        let floor = anchor_idx.saturating_sub(k).max(token_start);
        let mut win_start = anchor_idx;
        while win_start > floor
            && (start_flags
                [u12_code_in_tile_or_payload::<N>(payload, tile, tile_base, win_start - 1)]
                & EXIT_NONZERO_FLAG)
                != 0
        {
            win_start -= 1;
        }
        let win_end = (anchor_idx + m - k).min(token_end);
        let mut state = 0u32;
        let mut hit = 0u32;
        for ti in win_start..win_end {
            let code = u12_code_in_tile_or_payload::<N>(payload, tile, tile_base, ti);
            Self::step(nfa_masks[code], &mut state, &mut hit);
            if hit != 0 {
                return Some(ti);
            }
            if ti >= anchor_idx && state == 0 {
                return None;
            }
        }
        None
    }

    /// Core 32B/16B SIMD anchor-skip loop for `U8`, specialized on `anchor_mask` so there is zero
    /// enum dispatch inside the hot SIMD loop and zero scalar tail when `len >= 16`.
    #[inline(always)]
    fn scan_u8_anchor_loop<S: Simd>(
        &self,
        simd: S,
        (nfa_masks, start_flags): (&[u64; 256], &[u8; 256]),
        compressed: &[u8],
        mut pos: usize,
        mut anchor_mask: impl FnMut(u8x16<S>) -> mask8x16<S>,
    ) -> Option<usize> {
        let len = compressed.len();
        while pos + 32 <= len {
            let m0 = anchor_mask(u8x16::from_slice(simd, &compressed[pos..pos + 16]));
            let m1 = anchor_mask(u8x16::from_slice(simd, &compressed[pos + 16..pos + 32]));
            if !mask8x16_any(m0 | m1) {
                pos += 32;
                continue;
            }
            let mut bits = (m0.to_bitmask() & 0xFFFF) | ((m1.to_bitmask() & 0xFFFF) << 16);
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if let Some(hit) =
                    self.verify_u8_anchor(nfa_masks, start_flags, compressed, pos + tz)
                {
                    return Some(hit);
                }
            }
            pos += 32;
        }
        if pos + 16 <= len {
            let m0 = anchor_mask(u8x16::from_slice(simd, &compressed[pos..pos + 16]));
            if mask8x16_any(m0) {
                let mut bits = m0.to_bitmask() & 0xFFFF;
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    if let Some(hit) =
                        self.verify_u8_anchor(nfa_masks, start_flags, compressed, pos + tz)
                    {
                        return Some(hit);
                    }
                }
            }
            pos += 16;
        }
        // Overlapping final 16-byte SIMD check: eliminates the scalar tail for any slice `>= 16` B.
        if pos < len && len >= 16 {
            let tail_start = len - 16;
            let skip = pos - tail_start;
            let m0 = anchor_mask(u8x16::from_slice(simd, &compressed[tail_start..len]));
            if mask8x16_any(m0) {
                let mut bits = (m0.to_bitmask() & 0xFFFF) & (u64::MAX << skip);
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    if let Some(hit) =
                        self.verify_u8_anchor(nfa_masks, start_flags, compressed, tail_start + tz)
                    {
                        return Some(hit);
                    }
                }
            }
            return None;
        }
        while pos < len {
            if (start_flags[usize::from(compressed[pos])] & ANCHOR_FLAG) != 0
                && let Some(hit) = self.verify_u8_anchor(nfa_masks, start_flags, compressed, pos)
            {
                return Some(hit);
            }
            pos += 1;
        }
        None
    }

    /// SIMD-accelerated `U8` NFA scan returning the **exact** token offset (relative to
    /// `compressed`) where a match completes, or `None` if no match occurs.
    #[inline]
    #[must_use]
    pub(crate) fn scan_u8_find_simd<S: Simd>(
        &self,
        simd: S,
        matcher: &U8NfaSimd<S>,
        compressed: &[u8],
        mut state: u32,
    ) -> Option<usize> {
        if self.pattern_len == 0 {
            return Some(0);
        }
        let len = compressed.len();
        if len == 0 || self.nfa_masks.is_empty() {
            return None;
        }
        if state == 0 && self.no_start_symbols {
            return None;
        }
        let (Some(nfa_masks), Some(start_flags)) = (
            self.nfa_masks.first_chunk::<256>(),
            self.start_flags.first_chunk::<256>(),
        ) else {
            unreachable!("a non-empty U8 NFA table has exactly 256 entries");
        };
        let mut pos = 0usize;
        if state != 0 {
            let mut hit = 0u32;
            while pos < len && state != 0 {
                Self::step(
                    nfa_masks[usize::from(compressed[pos])],
                    &mut state,
                    &mut hit,
                );
                if hit != 0 {
                    return Some(pos);
                }
                pos += 1;
            }
            if pos >= len || self.no_start_symbols {
                return None;
            }
        }
        match *matcher {
            U8NfaSimd::Empty => None,
            U8NfaSimd::One(s0) => {
                self.scan_u8_anchor_loop(simd, (nfa_masks, start_flags), compressed, pos, |v| {
                    v.simd_eq(s0)
                })
            }
            U8NfaSimd::Two(s0, s1) => {
                self.scan_u8_anchor_loop(simd, (nfa_masks, start_flags), compressed, pos, |v| {
                    v.simd_eq(s0) | v.simd_eq(s1)
                })
            }
            U8NfaSimd::Four(s0, s1, s2, s3) => {
                self.scan_u8_anchor_loop(simd, (nfa_masks, start_flags), compressed, pos, |v| {
                    (v.simd_eq(s0) | v.simd_eq(s1)) | (v.simd_eq(s2) | v.simd_eq(s3))
                })
            }
            U8NfaSimd::Bitset {
                tbl_lo,
                tbl_hi,
                bit_lut,
                mask_7,
                zero,
            } => self.scan_u8_anchor_loop(simd, (nfa_masks, start_flags), compressed, pos, |v| {
                let byte_val = tbl_lo.concat_swizzle_dyn(tbl_hi, v >> 3);
                let bit_mask = bit_lut.swizzle_dyn(v & mask_7);
                !(byte_val & bit_mask).simd_eq(zero)
            }),
        }
    }

    #[inline(always)]
    fn step_codes<const N: usize, const K: usize>(
        nfa_masks: &[u64; N],
        start_flags: &[u8; N],
        codes: [usize; K],
        state: &mut u32,
        hit: &mut u32,
    ) -> bool {
        if *state == 0 {
            let mut flags = 0u8;
            for c in codes {
                flags |= start_flags[c];
            }
            flags &= START_MASK;
            if flags == START_NONE {
                return false;
            }
            if flags >= START_HIT {
                return true;
            }
        }
        for c in codes {
            Self::step(nfa_masks[c], state, hit);
        }
        *hit != 0
    }

    /// Fast-skipping scalar `U8` NFA scan (used by `Delta16` per-row tails) returning the offset
    /// (relative to `compressed`) of the first chunk/token where a match occurs, or `None`.
    #[inline(always)]
    #[must_use]
    pub(crate) fn scan_u8_find(&self, compressed: &[u8], mut state: u32) -> Option<usize> {
        if self.pattern_len == 0 {
            return Some(0);
        }
        if compressed.is_empty()
            || self.nfa_masks.is_empty()
            || (state == 0 && self.no_start_symbols)
        {
            return None;
        }
        let (Some(nfa_masks), Some(start_flags)) = (
            self.nfa_masks.first_chunk::<256>(),
            self.start_flags.first_chunk::<256>(),
        ) else {
            unreachable!("a non-empty U8 NFA table has exactly 256 entries");
        };
        let mut hit = 0u32;
        let mut offset = 0usize;
        let (chunks8, remainder8) = compressed.as_chunks::<8>();
        for chunk in chunks8 {
            if Self::step_codes(
                nfa_masks,
                start_flags,
                chunk.map(usize::from),
                &mut state,
                &mut hit,
            ) {
                return Some(offset);
            }
            offset += 8;
        }
        let (chunks4, tail) = remainder8.as_chunks::<4>();
        for chunk in chunks4 {
            if Self::step_codes(
                nfa_masks,
                start_flags,
                chunk.map(usize::from),
                &mut state,
                &mut hit,
            ) {
                return Some(offset);
            }
            offset += 4;
        }
        for &code in tail {
            if Self::step_codes(
                nfa_masks,
                start_flags,
                [usize::from(code)],
                &mut state,
                &mut hit,
            ) {
                return Some(offset);
            }
            offset += 1;
        }
        None
    }

    /// Verify every candidate anchor bit set in `bits` (relative to `tile[chunk_start..]`).
    #[inline(always)]
    fn verify_u12_tile_bits<const N: usize, const CHECK_FLAG: bool>(
        &self,
        tables: (&[u64; N], &[u8; N]),
        ctx: (&[u8], &[u16], usize),
        bounds: (usize, usize),
        chunk_start: usize,
        mut bits: u64,
    ) -> Option<usize> {
        let mask = N - 1;
        let start_flags = tables.1;
        let (_, tile, tile_base) = ctx;
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let rel = chunk_start + tz;
            let code = usize::from(tile[rel]) & mask;
            if (!CHECK_FLAG || (start_flags[code] & ANCHOR_FLAG) != 0)
                && let Some(hit) =
                    self.verify_u12_anchor(tables, ctx, bounds, (tile_base + rel, code))
            {
                return Some(hit);
            }
        }
        None
    }

    /// Scalar anchor tail over `tile[start..]`.
    #[inline(always)]
    fn scan_u12_tile_scalar_tail<const N: usize>(
        &self,
        tables: (&[u64; N], &[u8; N]),
        ctx: (&[u8], &[u16], usize),
        bounds: (usize, usize),
        start: usize,
    ) -> Option<usize> {
        let mask = N - 1;
        let start_flags = tables.1;
        let (_, tile, tile_base) = ctx;
        for (off, &code_u16) in tile[start..].iter().enumerate() {
            let code = usize::from(code_u16) & mask;
            if (start_flags[code] & ANCHOR_FLAG) != 0
                && let Some(hit) =
                    self.verify_u12_anchor(tables, ctx, bounds, (tile_base + start + off, code))
            {
                return Some(hit);
            }
        }
        None
    }

    /// Exact SIMD `u16x8` anchor-skip scan over an unpacked `U12` tile (`1..=4` anchor codes).
    #[inline(always)]
    fn scan_u12_tile_eq<S: Simd, const N: usize>(
        &self,
        simd: S,
        tables: (&[u64; N], &[u8; N]),
        ctx: (&[u8], &[u16], usize),
        bounds: (usize, usize),
        mut anchor_eq: impl FnMut(u16x8<S>) -> mask16x8<S>,
    ) -> Option<usize> {
        let tile = ctx.1;
        let len = tile.len();
        let mut pos = 0usize;
        while pos + 16 <= len {
            let m0 = anchor_eq(u16x8::from_slice(simd, &tile[pos..pos + 8]));
            let m1 = anchor_eq(u16x8::from_slice(simd, &tile[pos + 8..pos + 16]));
            if mask16x8_any(m0 | m1) {
                let bits = (m0.to_bitmask() & 0xFF) | ((m1.to_bitmask() & 0xFF) << 8);
                if let Some(hit) =
                    self.verify_u12_tile_bits::<N, false>(tables, ctx, bounds, pos, bits)
                {
                    return Some(hit);
                }
            }
            pos += 16;
        }
        if pos + 8 <= len {
            let m0 = anchor_eq(u16x8::from_slice(simd, &tile[pos..pos + 8]));
            if mask16x8_any(m0)
                && let Some(hit) = self.verify_u12_tile_bits::<N, false>(
                    tables,
                    ctx,
                    bounds,
                    pos,
                    m0.to_bitmask() & 0xFF,
                )
            {
                return Some(hit);
            }
            pos += 8;
        }
        if pos < len && len >= 8 {
            let tail_start = len - 8;
            let skip = pos - tail_start;
            let m0 = anchor_eq(u16x8::from_slice(simd, &tile[tail_start..len]));
            if mask16x8_any(m0) {
                let bits = (m0.to_bitmask() & 0xFF) & (u64::MAX << skip);
                if let Some(hit) =
                    self.verify_u12_tile_bits::<N, false>(tables, ctx, bounds, tail_start, bits)
                {
                    return Some(hit);
                }
            }
            return None;
        }
        self.scan_u12_tile_scalar_tail(tables, ctx, bounds, pos)
    }

    /// Two-projection 256-bit SIMD Bloom anchor-skip scan over an unpacked `U12` tile.
    #[inline(always)]
    fn scan_u12_tile_bloom<S: Simd, const N: usize>(
        &self,
        (simd, pack_lo, bloom): (S, u8x16<S>, U12BloomRegs<S>),
        tables: (&[u64; N], &[u8; N]),
        ctx: (&[u8], &[u16], usize),
        bounds: (usize, usize),
    ) -> Option<usize> {
        let tile = ctx.1;
        let len = tile.len();
        let probe16 = |off: usize| -> mask8x16<S> {
            let v0 = u16x8::from_slice(simd, &tile[off..off + 8]);
            let v1 = u16x8::from_slice(simd, &tile[off + 8..off + 16]);
            let lo16 = v0
                .bitcast::<u8x16<S>>()
                .concat_swizzle_dyn(v1.bitcast::<u8x16<S>>(), pack_lo);
            let hi16 = (v0 >> 4)
                .bitcast::<u8x16<S>>()
                .concat_swizzle_dyn((v1 >> 4).bitcast::<u8x16<S>>(), pack_lo);
            let b_lo = bloom.tbl_lo0.concat_swizzle_dyn(bloom.tbl_lo1, lo16 >> 3)
                & bloom.bit_lut.swizzle_dyn(lo16 & bloom.mask_7);
            let b_hi = bloom.tbl_hi0.concat_swizzle_dyn(bloom.tbl_hi1, hi16 >> 3)
                & bloom.bit_lut.swizzle_dyn(hi16 & bloom.mask_7);
            (!b_lo.simd_eq(bloom.zero)) & (!b_hi.simd_eq(bloom.zero))
        };
        let mut pos = 0usize;
        while pos + 16 <= len {
            let cand = probe16(pos);
            if mask8x16_any(cand)
                && let Some(hit) = self.verify_u12_tile_bits::<N, true>(
                    tables,
                    ctx,
                    bounds,
                    pos,
                    cand.to_bitmask() & 0xFFFF,
                )
            {
                return Some(hit);
            }
            pos += 16;
        }
        if pos < len && len >= 16 {
            let tail_start = len - 16;
            let skip = pos - tail_start;
            let cand = probe16(tail_start);
            if mask8x16_any(cand) {
                let bits = (cand.to_bitmask() & 0xFFFF) & (u64::MAX << skip);
                if let Some(hit) =
                    self.verify_u12_tile_bits::<N, true>(tables, ctx, bounds, tail_start, bits)
                {
                    return Some(hit);
                }
            }
            return None;
        }
        self.scan_u12_tile_scalar_tail(tables, ctx, bounds, pos)
    }

    /// 8-way unrolled `start_flags` OR-reduction over an unpacked `U12` tile (zero bit-unpacking).
    #[inline(always)]
    fn scan_u12_tile_scalar<const N: usize>(
        &self,
        tables: (&[u64; N], &[u8; N]),
        ctx: (&[u8], &[u16], usize),
        bounds: (usize, usize),
    ) -> Option<usize> {
        let mask = N - 1;
        let start_flags = tables.1;
        let (_, tile, tile_base) = ctx;
        let (chunks8, _) = tile.as_chunks::<8>();
        let mut pos = 0usize;
        for chunk in chunks8 {
            let flags = start_flags[usize::from(chunk[0]) & mask]
                | start_flags[usize::from(chunk[1]) & mask]
                | start_flags[usize::from(chunk[2]) & mask]
                | start_flags[usize::from(chunk[3]) & mask]
                | start_flags[usize::from(chunk[4]) & mask]
                | start_flags[usize::from(chunk[5]) & mask]
                | start_flags[usize::from(chunk[6]) & mask]
                | start_flags[usize::from(chunk[7]) & mask];
            if (flags & ANCHOR_FLAG) != 0 {
                for (j, &code_u16) in chunk.iter().enumerate() {
                    let code = usize::from(code_u16) & mask;
                    if (start_flags[code] & ANCHOR_FLAG) != 0
                        && let Some(hit) =
                            self.verify_u12_anchor(tables, ctx, bounds, (tile_base + pos + j, code))
                    {
                        return Some(hit);
                    }
                }
            }
            pos += 8;
        }
        self.scan_u12_tile_scalar_tail(tables, ctx, bounds, pos)
    }

    /// Dispatch a single unpacked `U12` tile across the preloaded [`U12NfaKind`] predicate.
    #[inline(always)]
    fn scan_u12_tile<S: Simd, const N: usize>(
        &self,
        simd: S,
        matcher: &U12NfaSimd<S>,
        tables: (&[u64; N], &[u8; N]),
        ctx: (&[u8], &[u16], usize),
        bounds: (usize, usize),
    ) -> Option<usize> {
        match matcher.kind {
            U12NfaKind::Empty => None,
            U12NfaKind::One(s0) => {
                self.scan_u12_tile_eq(simd, tables, ctx, bounds, |v| v.simd_eq(s0))
            }
            U12NfaKind::Two(s0, s1) => {
                self.scan_u12_tile_eq(simd, tables, ctx, bounds, |v| v.simd_eq(s0) | v.simd_eq(s1))
            }
            U12NfaKind::Four(s0, s1, s2, s3) => {
                self.scan_u12_tile_eq(simd, tables, ctx, bounds, |v| {
                    (v.simd_eq(s0) | v.simd_eq(s1)) | (v.simd_eq(s2) | v.simd_eq(s3))
                })
            }
            U12NfaKind::Bloom(bloom) => {
                self.scan_u12_tile_bloom((simd, matcher.regs.pack_lo, bloom), tables, ctx, bounds)
            }
            U12NfaKind::Scalar => self.scan_u12_tile_scalar(tables, ctx, bounds),
        }
    }

    /// SIMD-accelerated `U12` NFA scan over unified `[u16; 64]` stack tiles, returning the
    /// **exact** token index (relative to `payload` token 0) where a match completes, or `None`.
    #[inline(always)]
    #[must_use]
    pub(crate) fn scan_u12_tier_find_simd<S: Simd, const N: usize>(
        &self,
        simd: S,
        matcher: &U12NfaSimd<S>,
        payload: &[u8],
        tokens: Range<usize>,
        mut state: u32,
    ) -> Option<usize> {
        if self.pattern_len == 0 {
            return Some(tokens.start);
        }
        if tokens.is_empty() || (state == 0 && self.no_start_symbols) {
            return None;
        }
        let (Some(nfa_masks), Some(start_flags)) = (
            self.nfa_masks.first_chunk::<N>(),
            self.start_flags.first_chunk::<N>(),
        ) else {
            unreachable!("the U12 NFA table size matches its dispatched power-of-two tier");
        };
        let tables = (nfa_masks, start_flags);
        let mut tile_base = tokens.start;
        if state != 0 {
            let mask = N - 1;
            let mut hit = 0u32;
            while tile_base < tokens.end && state != 0 {
                Self::step(
                    nfa_masks[read_u12_token(payload, tile_base) & mask],
                    &mut state,
                    &mut hit,
                );
                if hit != 0 {
                    return Some(tile_base);
                }
                tile_base += 1;
            }
            if tile_base >= tokens.end || self.no_start_symbols {
                return None;
            }
        }
        if matches!(matcher.kind, U12NfaKind::Empty) {
            return None;
        }
        let bounds = (tile_base, tokens.end);
        let mut tile_buf = [0u16; U12_TILE_TOKENS];
        while tile_base < tokens.end {
            let tile_end = (tile_base + U12_TILE_TOKENS).min(tokens.end);
            let tile_len = unpack_u12_tile::<S, N>(
                simd,
                matcher.regs,
                payload,
                tile_base..tile_end,
                &mut tile_buf,
            );
            let ctx = (payload, &tile_buf[..tile_len], tile_base);
            if let Some(hit) = self.scan_u12_tile(simd, matcher, tables, ctx, bounds) {
                return Some(hit);
            }
            tile_base = tile_end;
        }
        None
    }

    /// Branchless 4/2/1-token `U12` NFA scan for short per-row suffix tails (used by `Delta16`).
    #[inline(always)]
    #[must_use]
    pub(crate) fn scan_u12_tier_short_find<const N: usize>(
        &self,
        payload: &[u8],
        Range {
            start: token_index,
            end: token_end,
        }: Range<usize>,
        state: u32,
    ) -> Option<usize> {
        if self.pattern_len == 0 {
            return Some(token_index);
        }
        if token_index >= token_end || (state == 0 && self.no_start_symbols) {
            return None;
        }
        let (Some(nfa_masks), Some(start_flags)) = (
            self.nfa_masks.first_chunk::<N>(),
            self.start_flags.first_chunk::<N>(),
        ) else {
            unreachable!("the U12 NFA table size matches its dispatched power-of-two tier");
        };
        Self::scan_u12_tier_short(
            (nfa_masks, start_flags),
            payload,
            (token_index, token_end),
            state,
        )
    }

    /// Branchless 4/2/1-token scan for short `U12` slices (`< 32` tokens, e.g. `Delta16` tails).
    #[inline(always)]
    fn scan_u12_tier_short<const N: usize>(
        (nfa_masks, start_flags): (&[u64; N], &[u8; N]),
        payload: &[u8],
        (mut token_index, token_end): (usize, usize),
        mut state: u32,
    ) -> Option<usize> {
        let mask = N - 1;
        let mut hit = 0u32;
        let bit_shift = (token_index & 1) * 4;
        let mut byte_offset = u12_byte_offset(token_index);
        while token_index + 4 <= token_end
            && let Some(chunk) = payload
                .get(byte_offset..)
                .and_then(|slice| slice.first_chunk::<8>())
        {
            let word = u64::from_le_bytes(*chunk) >> bit_shift;
            let codes = [
                u64_to_usize(word) & mask,
                u64_to_usize(word >> 12) & mask,
                u64_to_usize(word >> 24) & mask,
                u64_to_usize(word >> 36) & mask,
            ];
            let chunk_start = token_index;
            let prev_state = state;
            byte_offset += 6;
            token_index += 4;
            if Self::step_codes(nfa_masks, start_flags, codes, &mut state, &mut hit) {
                let mut s = prev_state;
                let mut h = 0u32;
                for (j, code) in codes.into_iter().enumerate() {
                    Self::step(nfa_masks[code], &mut s, &mut h);
                    if h != 0 {
                        return Some(chunk_start + j);
                    }
                }
                return Some(chunk_start);
            }
        }
        while token_index + 2 <= token_end
            && let Some(chunk) = payload
                .get(byte_offset..)
                .and_then(|slice| slice.first_chunk::<4>())
        {
            let word = u32::from_le_bytes(*chunk) >> bit_shift;
            let codes = [word as usize & mask, (word >> 12) as usize & mask];
            let chunk_start = token_index;
            let prev_state = state;
            byte_offset += 3;
            token_index += 2;
            if Self::step_codes(nfa_masks, start_flags, codes, &mut state, &mut hit) {
                let mut s = prev_state;
                let mut h = 0u32;
                Self::step(nfa_masks[codes[0]], &mut s, &mut h);
                return Some(chunk_start + usize::from(h == 0));
            }
        }
        while token_index < token_end {
            let code = read_u12_token(payload, token_index) & mask;
            if Self::step_codes(nfa_masks, start_flags, [code], &mut state, &mut hit) {
                return Some(token_index);
            }
            token_index += 1;
        }
        None
    }

    /// Scan compressed symbol token range `tokens` starting from `init_state` and return the
    /// token offset of the first hit (relative to `payload` token 0), or `None` if no hit occurs.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn scan_tokens_find(
        &self,
        symbol_table: &SymbolTable,
        payload: &[u8],
        tokens: Range<usize>,
        init_state: u32,
    ) -> Option<usize> {
        match symbol_table.width {
            SymbolWidth::U8 => self
                .scan_u8_find(&payload[tokens.start..tokens.end], init_state)
                .map(|rel| tokens.start + rel),
            SymbolWidth::U12 => dispatch_u12_tier!(symbol_table.table_capacity(), N => {
                self.scan_u12_tier_short_find::<N>(payload, tokens, init_state)
            }),
        }
    }

    /// Advance the Shift-And NFA byte-by-byte across leading tokens of `tokens` until at least
    /// `target_pos` bytes (starting from `start_pos`) have been recorded into `state_at`, updating
    /// `*match_end` with the earliest 1-based match end position `<= target_pos`.
    ///
    /// Returns `(next_token_idx, state_after_consumed_tokens, matched_during_consumed_tokens)`.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn step_tokens_prefix(
        &self,
        symbol_table: &SymbolTable,
        payload: &[u8],
        tokens: Range<usize>,
        (start_pos, target_pos): (usize, usize),
        (state, state_at, match_end): (u32, &mut [u32], &mut usize),
    ) -> (usize, u32, bool) {
        let mut dirty_hi = target_pos;
        match symbol_table.width {
            SymbolWidth::U8 => self.step_tokens_prefix_width::<true>(
                symbol_table,
                payload,
                tokens,
                (start_pos, target_pos, 0),
                (state, state_at, &mut dirty_hi, match_end),
            ),
            SymbolWidth::U12 => self.step_tokens_prefix_width::<false>(
                symbol_table,
                payload,
                tokens,
                (start_pos, target_pos, 0),
                (state, state_at, &mut dirty_hi, match_end),
            ),
        }
    }

    /// Width-specialized (`IS_U8` -> `U8`, `!IS_U8` -> `U12`) prefix stepper with homomorphic
    /// fast-stepping below `min_read_pos`, `PHRASE_HAS_FIRST_BYTE_BIT` dead-phrase skipping, and
    /// `dirty_hi` zero-write elision.
    ///
    /// Tokens that finish at `pos + phrase_len <= min_read_pos` are stepped in O(1) via
    /// [`Self::step`] without writing `state_at` (no later row in the quarter reads below
    /// `min_read_pos`). If a hit occurs in such a token, `*match_end` is set to `<= min_read_pos`.
    #[inline]
    #[must_use]
    pub(crate) fn step_tokens_prefix_width<const IS_U8: bool>(
        &self,
        symbol_table: &SymbolTable,
        payload: &[u8],
        tokens: Range<usize>,
        (start_pos, target_pos, min_read_pos): (usize, usize, usize),
        (mut state, state_at, dirty_hi, match_end): (u32, &mut [u32], &mut usize, &mut usize),
    ) -> (usize, u32, bool) {
        let accept_bit = 1u32 << (self.pattern_len - 1);
        let mut pos = start_pos;
        let mut tok_idx = tokens.start;
        let mut matched_any = false;
        let nfa_masks = self.nfa_masks;
        while tok_idx < tokens.end && pos < target_pos {
            let code = if IS_U8 {
                usize::from(payload[tok_idx])
            } else {
                read_u12_token(payload, tok_idx)
            };
            let mask = nfa_masks[code];
            let plen = symbol_table.any_phrase_len(code);
            let new_pos = pos + plen;
            if new_pos <= min_read_pos {
                if state != 0 || (mask & PHRASE_HAS_FIRST_BYTE_BIT) != 0 {
                    let mut hit = 0u32;
                    Self::step(mask, &mut state, &mut hit);
                    if hit != 0 {
                        matched_any = true;
                        if *match_end == usize::MAX {
                            *match_end = new_pos;
                        }
                    }
                }
                if new_pos == min_read_pos {
                    state_at[new_pos] = state;
                    if state != 0 && new_pos > *dirty_hi {
                        *dirty_hi = new_pos;
                    }
                }
                pos = new_pos;
                tok_idx += 1;
                continue;
            }
            if state == 0 && (mask & PHRASE_HAS_FIRST_BYTE_BIT) == 0 {
                if *dirty_hi > pos {
                    let clear_end = new_pos.min(target_pos).min(*dirty_hi);
                    state_at[pos + 1..=clear_end].fill(0);
                }
                pos = new_pos;
                tok_idx += 1;
                continue;
            }
            for &byte in symbol_table.any_phrase(code) {
                let next = ((state << 1) | 1) & self.char_mask[usize::from(byte)];
                let hit = (next & accept_bit) != 0;
                state = next & self.state_mask;
                pos += 1;
                if hit {
                    matched_any = true;
                    if pos <= target_pos && *match_end == usize::MAX {
                        *match_end = pos;
                    }
                }
                if pos <= target_pos {
                    state_at[pos] = state;
                    if state != 0 && pos > *dirty_hi {
                        *dirty_hi = pos;
                    }
                }
            }
            tok_idx += 1;
        }
        (tok_idx, state, matched_any)
    }

    /// Return `true` iff the compressed symbol token range `tokens` triggers a match starting from
    /// `init_state`.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn scan_tokens(
        &self,
        symbol_table: &SymbolTable,
        payload: &[u8],
        tokens: Range<usize>,
        init_state: u32,
    ) -> bool {
        self.scan_tokens_find(symbol_table, payload, tokens, init_state)
            .is_some()
    }
}

#[inline(always)]
const fn verdict_from_match(matches: bool, accepts: bool) -> Verdict {
    if !matches {
        Verdict::Reject
    } else if accepts {
        Verdict::Accept
    } else {
        Verdict::Undecided
    }
}

#[inline(always)]
const fn upper_bound_verdict(
    order: Ordering,
    phrase_len: usize,
    bound_len: usize,
    inclusive: bool,
) -> Verdict {
    match order {
        Ordering::Less => Verdict::Accept,
        Ordering::Greater => Verdict::Reject,
        Ordering::Equal if phrase_len > bound_len => Verdict::Reject,
        Ordering::Equal if phrase_len == bound_len && !inclusive => Verdict::Reject,
        // Even when `phrase_len == bound_len` under `<=`, subsequent tokens would make the row
        // strictly greater than `bound`, so check row/remaining tokens.
        Ordering::Equal => Verdict::Undecided,
    }
}

#[inline(always)]
const fn lower_bound_verdict(
    order: Ordering,
    phrase_len: usize,
    bound_len: usize,
    inclusive: bool,
) -> Verdict {
    match order {
        Ordering::Greater => Verdict::Accept,
        Ordering::Less => Verdict::Reject,
        Ordering::Equal if phrase_len > bound_len || (inclusive && phrase_len == bound_len) => {
            Verdict::Accept
        }
        Ordering::Equal => Verdict::Undecided,
    }
}

impl SymbolTable {
    /// Reset `buffer` to one `Verdict::Reject` per table slot and return it for a builder to fill.
    fn reset_verdicts<'v>(&self, buffer: &'v mut Vec<Verdict>) -> &'v mut [Verdict] {
        buffer.clear();
        buffer.resize(self.table_capacity(), Verdict::Reject);
        buffer
    }

    /// Phrase `symbol_index` as a big-endian `u128`: its bytes from the top, then the table
    /// entry's padding (callers mask to the phrase length), and its length (`1..=16`).
    #[inline(always)]
    fn phrase_be(&self, symbol_index: usize) -> (u128, usize) {
        match self.width {
            SymbolWidth::U8 => (
                u128::from_be_bytes(self.table16[symbol_index]),
                usize::from(self.lens_pad[symbol_index]),
            ),
            SymbolWidth::U12 => {
                let meta = self.u12_meta[symbol_index];
                let off = (meta & U12_META_OFF_MASK) as usize;
                let len = (meta >> U12_META_LEN_SHIFT) as usize;
                let bytes: [u8; 16] = self.u12_bytes[off..off + 16]
                    .try_into()
                    .expect("u12_bytes carries 16-byte tail padding past every active phrase");
                (u128::from_be_bytes(bytes), len)
            }
        }
    }

    /// Fill `verdicts[..body_count]` via SWAR `phrase_be` and `verdicts[body_count..symbol_count]`
    /// via `long_prefix`.
    #[inline(always)]
    fn fill_verdicts_dual<'v>(
        &self,
        buffer: &'v mut Vec<Verdict>,
        mut on_body: impl FnMut(u128, usize) -> Verdict,
        mut on_prefix: impl FnMut(&[u8]) -> Verdict,
    ) -> &'v [Verdict] {
        let verdicts = self.reset_verdicts(buffer);
        let body_count = usize::from(self.body_count);
        for (symbol_index, slot) in verdicts.iter_mut().enumerate().take(body_count) {
            let (phrase, phrase_len) = self.phrase_be(symbol_index);
            *slot = on_body(phrase, phrase_len);
        }
        for pi in 0..usize::from(self.prefix_count) {
            verdicts[body_count + pi] = on_prefix(self.long_prefix(pi));
        }
        verdicts
    }

    /// Fill `verdicts[..symbol_count]` across both body phrases and `LongPrefix`es.
    #[inline(always)]
    fn fill_verdicts_all<'v>(
        &self,
        buffer: &'v mut Vec<Verdict>,
        mut on_phrase: impl FnMut(&[u8]) -> Verdict,
    ) -> &'v [Verdict] {
        let verdicts = self.reset_verdicts(buffer);
        for (symbol_index, slot) in verdicts
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count()))
        {
            *slot = on_phrase(self.any_phrase(symbol_index));
        }
        verdicts
    }

    /// Visit each active symbol's lexicographic `(Ordering, phrase_len)` against `bound` using
    /// big-endian `u128` SWAR compares for body phrases and slice compares for `LongPrefix`es.
    #[inline(always)]
    fn for_each_range_order(
        &self,
        bound: &[u8],
        verdicts: &mut [Verdict],
        mut on_slot: impl FnMut(&mut Verdict, Ordering, usize),
    ) {
        let bound_head = head_be(bound);
        let bound_len = bound.len();
        let body_count = usize::from(self.body_count);
        for (symbol_index, slot) in verdicts.iter_mut().enumerate().take(body_count) {
            let (phrase, phrase_len) = self.phrase_be(symbol_index);
            let mask = high_bytes_mask(phrase_len.min(bound_len));
            on_slot(slot, (phrase & mask).cmp(&(bound_head & mask)), phrase_len);
        }
        for pi in 0..usize::from(self.prefix_count) {
            let slot = &mut verdicts[body_count + pi];
            let phrase = self.long_prefix(pi);
            let check_len = phrase.len().min(bound_len);
            on_slot(
                slot,
                phrase[..check_len].cmp(&bound[..check_len]),
                phrase.len(),
            );
        }
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_eq(target)`.
    ///
    /// Caller must reject rows with `row_len != target.len()` before consulting `Verdict::Accept`
    /// (since every phrase is non-empty, a row of length `target.len()` whose first token equals
    /// `target` in full cannot have any remaining tokens).
    #[must_use]
    pub(crate) fn build_eq_verdicts<'v>(
        &self,
        target: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        let target_head = head_be(target);
        self.fill_verdicts_dual(
            buffer,
            |phrase, len| {
                let is_prefix =
                    len <= target.len() && (phrase ^ target_head) & high_bytes_mask(len) == 0;
                verdict_from_match(is_prefix, len == target.len())
            },
            |phrase| {
                let is_prefix = phrase.len() <= target.len() && phrase == &target[..phrase.len()];
                verdict_from_match(is_prefix, phrase.len() == target.len())
            },
        )
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) ASCII case-insensitive equality.
    #[must_use]
    pub(crate) fn build_eq_ignore_ascii_case_verdicts<'v>(
        &self,
        target: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        self.fill_verdicts_all(buffer, |phrase| {
            let is_prefix = phrase.len() <= target.len()
                && phrase.eq_ignore_ascii_case(&target[..phrase.len()]);
            verdict_from_match(is_prefix, phrase.len() == target.len())
        })
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_starts_with(prefix)`.
    #[must_use]
    pub(crate) fn build_prefix_verdicts<'v>(
        &self,
        prefix: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        let prefix_head = head_be(prefix);
        self.fill_verdicts_dual(
            buffer,
            |phrase, len| {
                let check_len = len.min(prefix.len());
                verdict_from_match(
                    (phrase ^ prefix_head) & high_bytes_mask(check_len) == 0,
                    len >= prefix.len(),
                )
            },
            |phrase| {
                let check_len = phrase.len().min(prefix.len());
                verdict_from_match(
                    phrase[..check_len] == prefix[..check_len],
                    phrase.len() >= prefix.len(),
                )
            },
        )
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) ASCII case-insensitive prefix.
    #[must_use]
    pub(crate) fn build_prefix_ignore_ascii_case_verdicts<'v>(
        &self,
        prefix: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        self.fill_verdicts_all(buffer, |phrase| {
            let check_len = phrase.len().min(prefix.len());
            verdict_from_match(
                phrase[..check_len].eq_ignore_ascii_case(&prefix[..check_len]),
                phrase.len() >= prefix.len(),
            )
        })
    }

    /// Build per-symbol last-token [`Verdict`] table for O(1) `filter_ends_with(suffix)`.
    #[must_use]
    pub(crate) fn build_suffix_verdicts<'v>(
        &self,
        suffix: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        let suffix_tail = tail_be(suffix);
        // A single-token row can have a LongPrefix as both its first and last token.
        self.fill_verdicts_dual(
            buffer,
            |phrase, len| {
                // Right-align the phrase: a phrase is never empty, so the shift is below 128.
                let phrase_tail = phrase >> (8 * (PHRASE_BYTES - len));
                let check_len = len.min(suffix.len());
                verdict_from_match(
                    (phrase_tail ^ suffix_tail) & low_bytes_mask(check_len) == 0,
                    len >= suffix.len(),
                )
            },
            |phrase| {
                let check_len = phrase.len().min(suffix.len());
                verdict_from_match(
                    phrase[phrase.len() - check_len..] == suffix[suffix.len() - check_len..],
                    phrase.len() >= suffix.len(),
                )
            },
        )
    }

    /// Build per-symbol last-token [`Verdict`] table for O(1) ASCII case-insensitive suffix.
    #[must_use]
    pub(crate) fn build_suffix_ignore_ascii_case_verdicts<'v>(
        &self,
        suffix: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        self.fill_verdicts_all(buffer, |phrase| {
            let check_len = phrase.len().min(suffix.len());
            verdict_from_match(
                phrase[phrase.len() - check_len..]
                    .eq_ignore_ascii_case(&suffix[suffix.len() - check_len..]),
                phrase.len() >= suffix.len(),
            )
        })
    }

    /// Shared `u128` big-endian SWAR range verdict builder for `lt`, `le`, `gt`, and `ge`.
    #[inline(always)]
    fn build_range_verdicts_be<'v>(
        &self,
        bound: &[u8],
        buffer: &'v mut Vec<Verdict>,
        classify: impl Fn(Ordering, usize, usize) -> Verdict,
    ) -> &'v [Verdict] {
        let verdicts = self.reset_verdicts(buffer);
        let bound_len = bound.len();
        self.for_each_range_order(bound, verdicts, |slot, order, phrase_len| {
            *slot = classify(order, phrase_len, bound_len);
        });
        verdicts
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_lt(bound)`.
    #[must_use]
    pub(crate) fn build_lt_verdicts<'v>(
        &self,
        bound: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        self.build_range_verdicts_be(bound, buffer, |order, phrase_len, bound_len| {
            upper_bound_verdict(order, phrase_len, bound_len, false)
        })
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_le(bound)`.
    #[must_use]
    pub(crate) fn build_le_verdicts<'v>(
        &self,
        bound: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        self.build_range_verdicts_be(bound, buffer, |order, phrase_len, bound_len| {
            upper_bound_verdict(order, phrase_len, bound_len, true)
        })
    }

    /// Build a 5-state per-symbol first-token [`BetweenVerdict`] table in one pass over the symbol
    /// table for two-sided `BETWEEN` (`lower` and `upper` both bounded).
    #[must_use]
    pub(crate) fn build_between_verdicts<'v>(
        &self,
        (lower, lower_incl): (&[u8], bool),
        (upper, upper_incl): (&[u8], bool),
        buffer: &'v mut Vec<BetweenVerdict>,
    ) -> &'v [BetweenVerdict] {
        buffer.clear();
        buffer.resize(self.table_capacity(), BetweenVerdict::Reject);
        let lo_head = head_be(lower);
        let hi_head = head_be(upper);
        let lo_len = lower.len();
        let hi_len = upper.len();
        let combine = |lo_v: Verdict, hi_v: Verdict| match (lo_v, hi_v) {
            (Verdict::Reject, _) | (_, Verdict::Reject) => BetweenVerdict::Reject,
            (Verdict::Accept, Verdict::Accept) => BetweenVerdict::Accept,
            (Verdict::Undecided, Verdict::Accept) => BetweenVerdict::CheckLower,
            (Verdict::Accept, Verdict::Undecided) => BetweenVerdict::CheckUpper,
            (Verdict::Undecided, Verdict::Undecided) => BetweenVerdict::CheckBoth,
        };
        let body_count = usize::from(self.body_count);
        for (symbol_index, slot) in buffer.iter_mut().enumerate().take(body_count) {
            let (phrase, phrase_len) = self.phrase_be(symbol_index);
            let lo_mask = high_bytes_mask(phrase_len.min(lo_len));
            let lo_v = lower_bound_verdict(
                (phrase & lo_mask).cmp(&(lo_head & lo_mask)),
                phrase_len,
                lo_len,
                lower_incl,
            );
            if lo_v == Verdict::Reject {
                continue;
            }
            let hi_mask = high_bytes_mask(phrase_len.min(hi_len));
            let hi_v = upper_bound_verdict(
                (phrase & hi_mask).cmp(&(hi_head & hi_mask)),
                phrase_len,
                hi_len,
                upper_incl,
            );
            *slot = combine(lo_v, hi_v);
        }
        for pi in 0..usize::from(self.prefix_count) {
            let phrase = self.long_prefix(pi);
            let lo_check = phrase.len().min(lo_len);
            let lo_v = lower_bound_verdict(
                phrase[..lo_check].cmp(&lower[..lo_check]),
                phrase.len(),
                lo_len,
                lower_incl,
            );
            if lo_v == Verdict::Reject {
                continue;
            }
            let hi_check = phrase.len().min(hi_len);
            let hi_v = upper_bound_verdict(
                phrase[..hi_check].cmp(&upper[..hi_check]),
                phrase.len(),
                hi_len,
                upper_incl,
            );
            buffer[body_count + pi] = combine(lo_v, hi_v);
        }
        buffer
    }

    /// Select the rarest [`NFA_PATTERN_LEN_MAX`]-byte window of `needle` (preferring windows absent
    /// from `cp`) in a single pass over the dictionary, returning `Some((window_offset, window))`
    /// or `None` immediately when any byte of `needle` is absent from both `cp` and the dictionary.
    #[must_use]
    pub(crate) fn select_rarest_nfa_window<'n>(
        &self,
        cp: &[u8],
        needle: &'n [u8],
        ignore_ascii_case: bool,
    ) -> Option<(usize, &'n [u8])> {
        let win = NFA_PATTERN_LEN_MAX;
        if needle.len() <= win {
            return Some((0, needle));
        }
        let mut freq = [0u32; 256];
        let norm = |b: u8| {
            usize::from(if ignore_ascii_case {
                b.to_ascii_lowercase()
            } else {
                b
            })
        };
        let body_count = usize::from(self.body_count);
        for idx in 0..body_count {
            for &b in self.phrase(idx) {
                freq[norm(b)] += 1;
            }
        }
        for &b in &self.prefix_bytes {
            freq[norm(b)] += 1;
        }
        // Reject immediately if any byte of `needle` is absent from both the dictionary and `cp`.
        let mut cp_present = [false; 256];
        for &b in cp {
            cp_present[norm(b)] = true;
        }
        for &b in needle {
            let nb = norm(b);
            if freq[nb] == 0 && !cp_present[nb] {
                return None;
            }
        }
        let max_off = needle.len() - win;
        let offsets = [0, max_off / 4, max_off / 2, (max_off * 3) / 4, max_off];
        let mut best_off = 0usize;
        let mut best_key = (true, u32::MAX, u32::MAX);
        for off in offsets {
            let cand = &needle[off..off + win];
            let in_cp = !cp.is_empty() && {
                if ignore_ascii_case {
                    cp.windows(win).any(|w| w.eq_ignore_ascii_case(cand))
                } else {
                    cp.windows(win).any(|w| w == cand)
                }
            };
            let mut min_f = u32::MAX;
            let mut sum_f = 0u32;
            for &b in cand {
                let f = freq[norm(b)];
                min_f = min_f.min(f);
                sum_f = sum_f.saturating_add(f);
            }
            let key = (in_cp, min_f, sum_f);
            if key < best_key {
                best_key = key;
                best_off = off;
            }
        }
        Some((best_off, &needle[best_off..best_off + win]))
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_gt(bound)`.
    #[must_use]
    pub(crate) fn build_gt_verdicts<'v>(
        &self,
        bound: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        self.build_range_verdicts_be(bound, buffer, |order, phrase_len, bound_len| {
            lower_bound_verdict(order, phrase_len, bound_len, false)
        })
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_ge(bound)`.
    #[must_use]
    pub(crate) fn build_ge_verdicts<'v>(
        &self,
        bound: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        self.build_range_verdicts_be(bound, buffer, |order, phrase_len, bound_len| {
            lower_bound_verdict(order, phrase_len, bound_len, true)
        })
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_in(targets)` rejection.
    ///
    /// Returns `Reject` if `phrase` is not a prefix of any target in `targets`, otherwise
    /// `Undecided` (safe fast rejection for multi-target `IN` lists). `heads` holds the targets'
    /// first 16 bytes, sorted so each symbol binary-searches them instead of comparing every
    /// target (`O(S log T)` per block instead of `O(S * T)`).
    #[must_use]
    pub(crate) fn build_in_verdicts<'v, const IGNORE_ASCII_CASE: bool>(
        &self,
        heads: &NeedleHeads,
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        let heads = &*heads.0;
        let check_head = |phrase_be: u128, check_len: usize| {
            let mask = high_bytes_mask(check_len);
            let phrase = phrase_be & mask;
            // Heads starting with the phrase's bytes form one sorted run starting at the first
            // head `>= phrase`; at most 15 shorter zero-padded heads can precede a matching target.
            let run_start = heads.partition_point(|needle| needle.head < phrase);
            let is_prefix = heads[run_start..]
                .iter()
                .take_while(|needle| needle.head & mask == phrase)
                .any(|needle| usize::from(needle.len) >= check_len);
            if is_prefix {
                Verdict::Undecided
            } else {
                Verdict::Reject
            }
        };
        // LongPrefix phrases are >= 17 bytes, so any matching target has `needle.len == 16` and
        // exact 16-byte head equality.
        self.fill_verdicts_dual(
            buffer,
            |phrase, len| {
                let norm = if IGNORE_ASCII_CASE {
                    let bytes = phrase.to_be_bytes();
                    let lo = ascii_lower_word(u64::from_le_bytes([
                        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6],
                        bytes[7],
                    ]));
                    let hi = ascii_lower_word(u64::from_le_bytes([
                        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14],
                        bytes[15],
                    ]));
                    let mut lowered = [0u8; 16];
                    lowered[..8].copy_from_slice(&lo.to_le_bytes());
                    lowered[8..].copy_from_slice(&hi.to_le_bytes());
                    u128::from_be_bytes(lowered)
                } else {
                    phrase
                };
                check_head(norm, len)
            },
            |phrase| check_head(head_be_case::<IGNORE_ASCII_CASE>(phrase), PHRASE_BYTES),
        )
    }

    /// Build per-symbol last-token [`Verdict`] table for O(1) `filter_in(targets)` rejection.
    ///
    /// A row's final token of decoded length `L` can end a matching target only if its last
    /// `min(L, 16)` bytes match the suffix of at least one target of length `>= min(L, 16)`.
    #[must_use]
    pub(crate) fn build_in_suffix_verdicts<'v, const IGNORE_ASCII_CASE: bool>(
        &self,
        tails: &NeedleTails,
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        let tails = &*tails.0;
        let check_tail = |rev_be: u128, check_len: usize| {
            let mask = high_bytes_mask(check_len);
            let phrase = rev_be & mask;
            let run_start = tails.partition_point(|needle| needle.head < phrase);
            let is_suffix = tails[run_start..]
                .iter()
                .take_while(|needle| needle.head & mask == phrase)
                .any(|needle| usize::from(needle.len) >= check_len);
            if is_suffix {
                Verdict::Undecided
            } else {
                Verdict::Reject
            }
        };
        self.fill_verdicts_dual(
            buffer,
            |phrase, len| {
                let bytes = phrase.to_be_bytes();
                check_tail(rev_tail_be_case::<IGNORE_ASCII_CASE>(&bytes[..len]), len)
            },
            |phrase| check_tail(rev_tail_be_case::<IGNORE_ASCII_CASE>(phrase), PHRASE_BYTES),
        )
    }

    /// Build per-symbol first-token exact-LCP table for O(1) `Delta16 + Symbol` `eq` / `starts_with`.
    ///
    /// - `0..254`: exact `lcp(phrase, target)` decided by token 0 (`lcp < phrase.len() && lcp < target.len()`).
    /// - `TOK0_LCP_MATCHED (254)`: `phrase` starts with all of `target` (`lcp == target.len()`).
    /// - `TOK0_LCP_UNDECIDED (255)`: `phrase` is a strict prefix of `target` (or `lcp >= 254`).
    #[must_use]
    pub(crate) fn build_prefix_tok0_lcp<'v, const IGNORE_ASCII_CASE: bool>(
        &self,
        target: &[u8],
        buffer: &'v mut Vec<u8>,
    ) -> &'v [u8] {
        buffer.clear();
        buffer.resize(self.table_capacity(), TOK0_LCP_UNDECIDED);
        let tlen = target.len();
        for (sym, slot) in buffer
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count()))
        {
            let phrase = self.any_phrase(sym);
            let lcp = lcp_len_case::<IGNORE_ASCII_CASE>(phrase, target);
            *slot = if lcp == tlen {
                TOK0_LCP_MATCHED
            } else if lcp < phrase.len() && lcp < usize::from(TOK0_LCP_MATCHED) {
                narrow(lcp)
            } else {
                TOK0_LCP_UNDECIDED
            };
        }
        buffer
    }

    /// Build per-symbol first-token `(Ordering, lcp)` table for O(1) `Delta16 + Symbol` range scans.
    ///
    /// - `0..126`: `Ordering::Less` with exact `lcp = val`.
    /// - `126..252`: `Ordering::Greater` with exact `lcp = val - 126`.
    /// - `TOK0_ORD_UNDECIDED (255)`: `phrase` is a prefix of `bound` (or `lcp >= 126`).
    #[must_use]
    pub(crate) fn build_range_tok0_ord_lcp<'v>(
        &self,
        bound: &[u8],
        buffer: &'v mut Vec<u8>,
    ) -> &'v [u8] {
        buffer.clear();
        buffer.resize(self.table_capacity(), TOK0_ORD_UNDECIDED);
        let blen = bound.len();
        let max_lcp = usize::from(TOK0_ORD_GT_BASE);
        for (sym, slot) in buffer
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count()))
        {
            let phrase = self.any_phrase(sym);
            let check = phrase.len().min(blen);
            let lcp = lcp_len(&phrase[..check], &bound[..check]);
            *slot = if lcp < check {
                if lcp < max_lcp {
                    let lcp_u8: u8 = narrow(lcp);
                    if phrase[lcp] < bound[lcp] {
                        lcp_u8
                    } else {
                        TOK0_ORD_GT_BASE + lcp_u8
                    }
                } else {
                    TOK0_ORD_UNDECIDED
                }
            } else if phrase.len() > blen && blen < max_lcp {
                let blen_u8: u8 = narrow(blen);
                TOK0_ORD_GT_BASE + blen_u8
            } else {
                TOK0_ORD_UNDECIDED
            };
        }
        buffer
    }

    /// Build per-symbol first-token maximum-LCP table against sorted `sorted_needles` for O(1)
    /// `Delta16 + Symbol` `IN`-list quarter rejection.
    ///
    /// - `0..255`: exact `max_{n in sorted_needles} lcp(phrase, n)` strictly `< phrase.len()`,
    ///   meaning any row starting with this token disagrees with every needle at or before byte `val`.
    /// - `TOK0_LCP_UNDECIDED (255)`: `phrase` is a prefix of at least one needle (or `max_lcp >= 255`).
    #[must_use]
    pub(crate) fn build_in_tok0_max_lcp<'v, const IGNORE_ASCII_CASE: bool>(
        &self,
        sorted_needles: &[&[u8]],
        buffer: &'v mut Vec<u8>,
    ) -> &'v [u8] {
        buffer.clear();
        buffer.resize(self.table_capacity(), TOK0_LCP_UNDECIDED);
        if sorted_needles.is_empty() {
            return buffer;
        }
        for (sym, slot) in buffer
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count()))
        {
            let phrase = self.any_phrase(sym);
            let (max_lcp, _) = max_lcp_in_sorted::<IGNORE_ASCII_CASE>(phrase, sorted_needles);
            *slot = if max_lcp < phrase.len() && max_lcp < usize::from(TOK0_LCP_UNDECIDED) {
                narrow(max_lcp)
            } else {
                TOK0_LCP_UNDECIDED
            };
        }
        buffer
    }

    /// Build a homomorphic compressed-symbol Shift-And NFA for compressed-domain
    /// `CONTAINS(needle)`.
    #[must_use]
    pub(crate) fn build_nfa_filter<'a>(
        &self,
        needle: &[u8],
        masks: &'a mut Vec<u64>,
        start_flags: &'a mut Vec<u8>,
    ) -> NfaFilter<'a> {
        self.build_nfa_filter_inner(needle, CaseMatch::Exact, masks, start_flags)
    }

    /// Build a homomorphic compressed-symbol Shift-And NFA for ASCII case-insensitive
    /// `CONTAINS(needle)`.
    #[must_use]
    pub(crate) fn build_nfa_filter_ignore_ascii_case<'a>(
        &self,
        needle: &[u8],
        masks: &'a mut Vec<u64>,
        start_flags: &'a mut Vec<u8>,
    ) -> NfaFilter<'a> {
        self.build_nfa_filter_inner(needle, CaseMatch::AsciiInsensitive, masks, start_flags)
    }

    fn build_nfa_filter_inner<'a>(
        &self,
        needle: &[u8],
        case: CaseMatch,
        nfa_masks: &'a mut Vec<u64>,
        start_flags: &'a mut Vec<u8>,
    ) -> NfaFilter<'a> {
        let capacity = self.table_capacity();
        let symbol_count = usize::from(self.symbol_count());
        // Reuse existing scratch capacity without zeroing `0..symbol_count` (overwritten below);
        // only zero the padded tail `symbol_count..capacity`.
        prepare_scratch_tail(nfa_masks, symbol_count, capacity, 0);
        prepare_scratch_tail(start_flags, symbol_count, capacity, START_NONE);
        // The 32-bit NFA tracks at most the needle's last 16 bytes (`is_exact` is false beyond
        // that, and hits are verified on decoded rows); a shorter needle is used whole.
        let pattern = &needle[needle.len().saturating_sub(NFA_PATTERN_LEN_MAX)..];
        let pattern_len = pattern.len();
        let char_mask = build_nfa_char_mask(pattern, case == CaseMatch::AsciiInsensitive);
        if pattern_len == 0 {
            nfa_masks[..symbol_count].fill(0);
            start_flags[..symbol_count].fill(START_NONE);
            return NfaFilter::empty(nfa_masks, start_flags, char_mask);
        }
        let accept_bit = 1u32 << (pattern_len - 1);
        let state_mask = accept_bit - 1;

        let body_count = usize::from(self.body_count);
        let mut any_start_symbol = false;
        let mut pos_counts = [0u16; NFA_PATTERN_LEN_MAX];
        let mut pos_weights = [0u32; NFA_PATTERN_LEN_MAX];
        let mut record = |symbol_index: usize, phrase: &[u8]| {
            let (mask, start_flag) =
                build_symbol_nfa_entry(phrase, &char_mask, pattern_len, accept_bit, state_mask);
            nfa_masks[symbol_index] = mask;
            start_flags[symbol_index] = start_flag;
            if mask != 0 {
                any_start_symbol |= (start_flag & START_MASK) != START_NONE;
                let w = ZIPF_WEIGHT_NUM / (narrow::<u32, _>(symbol_index) + 16);
                let mut cm = nfa_cover_mask(mask, pattern_len);
                while cm != 0 {
                    let bit = cm.trailing_zeros() as usize;
                    pos_counts[bit] += 1;
                    pos_weights[bit] = pos_weights[bit].saturating_add(w);
                    cm &= cm - 1;
                }
            }
        };
        for symbol_index in 0..body_count {
            record(symbol_index, self.phrase(symbol_index));
        }
        for symbol_index in body_count..symbol_count {
            record(symbol_index, self.long_prefix(symbol_index - body_count));
        }
        let anchors_info = populate_nfa_anchors(
            (nfa_masks, start_flags),
            (symbol_count, pattern_len),
            (&pos_counts, &pos_weights),
            (any_start_symbol, self.width == SymbolWidth::U8),
        );
        NfaFilter {
            nfa_masks,
            start_flags,
            char_mask,
            anchor_bloom_lo: anchors_info.bloom_lo,
            u12_bloom_hi: anchors_info.bloom_hi,
            anchors: anchors_info.anchors,
            anchor_count: anchors_info.anchor_count,
            state_mask,
            pattern_len: narrow(pattern_len),
            anchor_pos: anchors_info.anchor_pos,
            no_start_symbols: !any_start_symbol || anchors_info.min_count == 0,
            u12_bloom_eligible: anchors_info.u12_bloom_eligible,
        }
    }
}

#[inline(always)]
fn prepare_scratch_tail<T: Copy>(buf: &mut Vec<T>, active: usize, capacity: usize, zero: T) {
    if buf.len() < capacity {
        buf.resize(capacity, zero);
    } else {
        buf.truncate(capacity);
    }
    buf[active..capacity].fill(zero);
}

struct NfaAnchorsInfo {
    anchor_pos: u8,
    min_count: u16,
    bloom_lo: [u8; 32],
    bloom_hi: [u8; 32],
    anchors: [u16; 4],
    anchor_count: u16,
    u12_bloom_eligible: bool,
}

fn build_nfa_char_mask(pattern: &[u8], ignore_ascii_case: bool) -> [u32; 256] {
    let mut char_mask = [0u32; 256];
    for (bit_offset, &byte) in pattern.iter().enumerate() {
        if ignore_ascii_case && byte.is_ascii_alphabetic() {
            char_mask[usize::from(byte.to_ascii_lowercase())] |= 1u32 << bit_offset;
            char_mask[usize::from(byte.to_ascii_uppercase())] |= 1u32 << bit_offset;
        } else {
            char_mask[usize::from(byte)] |= 1u32 << bit_offset;
        }
    }
    char_mask
}

/// Select the rarest pattern byte position across the dictionary and mark `ANCHOR_FLAG` in
/// `start_flags`, populating small-anchor codes and 256-bit SIMD bitset/Bloom projections.
fn populate_nfa_anchors(
    (nfa_masks, start_flags): (&[u64], &mut [u8]),
    (symbol_count, pattern_len): (usize, usize),
    (pos_counts, pos_weights): (&[u16; NFA_PATTERN_LEN_MAX], &[u32; NFA_PATTERN_LEN_MAX]),
    (any_start_symbol, is_u8): (bool, bool),
) -> NfaAnchorsInfo {
    let mut anchor_pos = 0usize;
    let mut min_count = u16::MAX;
    let mut best_key = (u8::MAX, u32::MAX, u16::MAX);
    for k in 0..pattern_len {
        let count = pos_counts[k];
        if count == 0 {
            min_count = 0;
            anchor_pos = k;
            break;
        }
        // Preserve SIMD tier priority (exact `<= 4`, Bloom `<= 22`, scalar `> 22`) so Zipf
        // weighting never demotes a SIMD-eligible anchor into scalar tile scanning.
        let tier = if count <= 4 {
            0u8
        } else if !is_u8 && count <= 22 {
            1u8
        } else {
            2u8
        };
        let key = (tier, pos_weights[k], count);
        if key < best_key {
            best_key = key;
            min_count = count;
            anchor_pos = k;
        }
    }
    let anchor_bit = 1u16 << anchor_pos;
    let mut bloom_lo = [0u8; 32];
    let mut bloom_hi = [0u8; 32];
    let mut anchors = [0u16; 4];
    let mut anchor_count = 0u16;
    if any_start_symbol && min_count > 0 {
        for symbol_index in 0..symbol_count {
            let mask = nfa_masks[symbol_index];
            if mask != 0 && (nfa_cover_mask(mask, pattern_len) & anchor_bit) != 0 {
                start_flags[symbol_index] |= ANCHOR_FLAG;
                let count = usize::from(anchor_count);
                if count < anchors.len() {
                    anchors[count] = narrow(symbol_index);
                }
                anchor_count += 1;
                let lo = symbol_index & 0xFF;
                bloom_lo[lo >> 3] |= 1u8 << (lo & 7);
                if !is_u8 {
                    let hi = (symbol_index >> 4) & 0xFF;
                    bloom_hi[hi >> 3] |= 1u8 << (hi & 7);
                }
            }
        }
    }
    let u12_bloom_eligible = if !is_u8 && anchor_count > 4 {
        let pop_lo: u32 = bloom_lo.iter().map(|b| b.count_ones()).sum();
        let pop_hi: u32 = bloom_hi.iter().map(|b| b.count_ones()).sum();
        pop_lo * pop_hi <= U12_BLOOM_MAX_PRODUCT
    } else {
        false
    };
    NfaAnchorsInfo {
        anchor_pos: narrow(anchor_pos),
        min_count,
        bloom_lo,
        bloom_hi,
        anchors,
        anchor_count,
        u12_bloom_eligible,
    }
}

/// Bitmask of pattern byte positions (`0..pattern_len`) that a symbol with packed transition
/// `mask` can cover inside any valid match of the tracked pattern.
#[inline(always)]
fn nfa_cover_mask(mask: u64, pattern_len: usize) -> u16 {
    let hit_inside = (mask >> 56) & 1;
    let all = (1u32 << pattern_len) - 1;
    if hit_inside != 0 {
        return narrow(all);
    }
    let emit = (mask & 0xFFFF) as u32;
    let cont_mask = ((mask >> 16) & 0xFFFF) as u32;
    let finish_mask = ((mask >> 32) & 0xFFFF) as u32;
    let shift = ((mask >> 48) & 15) as u32;
    let mut cover = 0u32;
    if emit != 0 {
        // Highest set bit `b` means phrase ends with `pattern[0..=b]`, covering `0..=b`.
        let max_b = 31 - emit.leading_zeros();
        cover |= (1u32 << (max_b + 1)) - 1;
    }
    if finish_mask != 0 {
        // Lowest set bit `b` means phrase starts with `pattern[b+1..pattern_len]`.
        let min_b = finish_mask.trailing_zeros();
        cover |= all ^ ((1u32 << (min_b + 1)) - 1);
    }
    if cont_mask != 0 {
        // Each set bit `e` means phrase matches `pattern[e + 1 - shift ..= e]`.
        let mut cm = cont_mask;
        let run = (1u32 << shift) - 1;
        while cm != 0 {
            let e = cm.trailing_zeros();
            cm &= cm - 1;
            cover |= run << (e + 1 - shift);
        }
    }
    narrow(cover)
}

/// Bit-parallel `O(phrase.len())` construction of one symbol's packed NFA transition word and
/// `start_flags` class from `char_mask` (works identically for exact and ASCII case-insensitive
/// patterns, `1 <= pattern_len <= 16`, and arbitrary phrase lengths `1..=272` including
/// `LongPrefix`es).
#[inline(always)]
fn build_symbol_nfa_entry(
    phrase: &[u8],
    char_mask: &[u32; 256],
    pattern_len: usize,
    accept_bit: u32,
    state_mask: u32,
) -> (u64, u8) {
    let mut state_zero = 0u32;
    let mut hit_inside = 0u32;
    let mut has_first_byte = 0u32;
    // Bit `k` of `alive` stays 1 while `phrase[0..=byte_index]` matches `pattern[k+1..=k+1+byte_index]`.
    let mut alive = state_mask;
    let mut finish_mask = 0u32;
    let prefix_len = phrase.len().min(pattern_len - 1);
    for (byte_index, &byte) in phrase[..prefix_len].iter().enumerate() {
        let cm = char_mask[usize::from(byte)];
        has_first_byte |= cm & 1;
        state_zero = ((state_zero << 1) | 1) & cm;
        hit_inside |= state_zero & accept_bit;
        let shift = byte_index + 1;
        alive &= cm >> shift;
        finish_mask |= alive & (accept_bit >> shift);
    }
    if phrase.len() >= pattern_len {
        alive = 0;
        for &byte in &phrase[prefix_len..] {
            let cm = char_mask[usize::from(byte)];
            has_first_byte |= cm & 1;
            state_zero = ((state_zero << 1) | 1) & cm;
            hit_inside |= state_zero & accept_bit;
        }
    }
    let emit = state_zero & state_mask;
    let (cont_mask, shift) = if alive != 0 && phrase.len() < pattern_len - 1 {
        let cont = (alive << phrase.len()) & state_mask;
        let shift = if cont != 0 { narrow(phrase.len()) } else { 0u8 };
        (cont, shift)
    } else {
        (0u32, 0u8)
    };
    let hit_bit = u64::from(hit_inside != 0);
    let mask = u64::from(emit)
        | (u64::from(cont_mask) << 16)
        | (u64::from(finish_mask) << 32)
        | (u64::from(shift) << 48)
        | (hit_bit << 56)
        | (u64::from(has_first_byte) << 57);
    let mut start_flag = if hit_inside != 0 {
        START_HIT
    } else if emit != 0 {
        START_EMIT
    } else {
        START_NONE
    };
    if (emit | cont_mask) != 0 {
        start_flag |= EXIT_NONZERO_FLAG;
    }
    if finish_mask != 0 {
        start_flag |= FINISH_FLAG;
    }
    (mask, start_flag)
}

/// How `build_nfa_filter_inner` compares needle bytes with phrase bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CaseMatch {
    /// Bytes must be equal.
    Exact,
    /// ASCII letters match either case; other bytes must be equal.
    AsciiInsensitive,
}

/// Iterate over decoded phrase slices in a `Symbol` token range `tokens` (`U8` or continuous
/// `U12`) with zero allocations and early exit via `ControlFlow`.
#[inline(always)]
fn try_for_each_symbol_phrase<T>(
    symbol_table: &SymbolTable,
    payload: &[u8],
    mut tokens: Range<usize>,
    mut visitor: impl FnMut(&[u8]) -> ControlFlow<T>,
) -> ControlFlow<T> {
    if symbol_table.has_long_prefixes() && !tokens.is_empty() {
        let code0 = symbol_table.token_at(payload, tokens.start);
        visitor(symbol_table.any_phrase(code0))?;
        tokens.start += 1;
    }
    match symbol_table.width {
        SymbolWidth::U8 => {
            for &code in &payload[tokens] {
                visitor(symbol_table.phrase(usize::from(code)))?;
            }
        }
        SymbolWidth::U12 => {
            let Range {
                start: mut token_index,
                end: token_end,
            } = tokens;
            if token_index < token_end && (token_index & 1) != 0 {
                visitor(symbol_table.phrase(read_u12_token(payload, token_index)))?;
                token_index += 1;
            }
            let mut byte_offset = u12_byte_offset(token_index);
            while token_index + 2 <= token_end {
                let (code0, code1) = unpack_u12_pair([
                    payload[byte_offset],
                    payload[byte_offset + 1],
                    payload[byte_offset + 2],
                ]);
                visitor(symbol_table.phrase(code0))?;
                visitor(symbol_table.phrase(code1))?;
                byte_offset += 3;
                token_index += 2;
            }
            if token_index < token_end {
                visitor(symbol_table.phrase(read_u12_token(payload, token_index)))?;
            }
        }
    }
    ControlFlow::Continue(())
}

/// Iterate backward over decoded phrase slices in a `Symbol` token range `tokens` (`U8` or `U12`)
/// with zero allocations and early exit via `ControlFlow`.
#[inline(always)]
fn try_for_each_symbol_phrase_reverse<T>(
    symbol_table: &SymbolTable,
    payload: &[u8],
    tokens: Range<usize>,
    mut visitor: impl FnMut(&[u8]) -> ControlFlow<T>,
) -> ControlFlow<T> {
    if tokens.is_empty() {
        return ControlFlow::Continue(());
    }
    let has_lp = symbol_table.has_long_prefixes();
    let body_range = if has_lp {
        tokens.start + 1..tokens.end
    } else {
        tokens.clone()
    };
    match symbol_table.width {
        SymbolWidth::U8 => {
            for &code in payload[body_range].iter().rev() {
                visitor(symbol_table.phrase(usize::from(code)))?;
            }
        }
        SymbolWidth::U12 => {
            let Range {
                start: token_start,
                end: mut token_index,
            } = body_range;
            while token_index > token_start {
                token_index -= 1;
                visitor(symbol_table.phrase(read_u12_token(payload, token_index)))?;
            }
        }
    }
    if has_lp {
        let code0 = symbol_table.token_at(payload, tokens.start);
        visitor(symbol_table.any_phrase(code0))?;
    }
    ControlFlow::Continue(())
}

/// Inline equality for two equal-length byte slices, avoiding libc `memcmp` call/stub overhead on
/// `1..=16`-byte symbol phrases.
#[inline(always)]
fn short_slice_eq(a: &[u8], b: &[u8]) -> bool {
    assert_eq!(a.len(), b.len(), "short_slice_eq requires equal lengths");
    let len = a.len();
    match len {
        0 => true,
        1 => a[0] == b[0],
        2 => {
            u16::from_ne_bytes(*a.first_chunk::<2>().expect("len == 2"))
                == u16::from_ne_bytes(*b.first_chunk::<2>().expect("len == 2"))
        }
        3 => {
            u16::from_ne_bytes(*a.first_chunk::<2>().expect("len == 3"))
                == u16::from_ne_bytes(*b.first_chunk::<2>().expect("len == 3"))
                && a[2] == b[2]
        }
        4..=7 => {
            let tail = len - 4;
            u32::from_ne_bytes(*a.first_chunk::<4>().expect("len >= 4"))
                == u32::from_ne_bytes(*b.first_chunk::<4>().expect("len >= 4"))
                && u32::from_ne_bytes(*a[tail..].first_chunk::<4>().expect("tail >= 4"))
                    == u32::from_ne_bytes(*b[tail..].first_chunk::<4>().expect("tail >= 4"))
        }
        8..=15 => {
            let tail = len - 8;
            u64::from_ne_bytes(*a.first_chunk::<8>().expect("len >= 8"))
                == u64::from_ne_bytes(*b.first_chunk::<8>().expect("len >= 8"))
                && u64::from_ne_bytes(*a[tail..].first_chunk::<8>().expect("tail >= 8"))
                    == u64::from_ne_bytes(*b[tail..].first_chunk::<8>().expect("tail >= 8"))
        }
        16 => {
            u128::from_ne_bytes(*a.first_chunk::<16>().expect("len == 16"))
                == u128::from_ne_bytes(*b.first_chunk::<16>().expect("len == 16"))
        }
        _ => a == b,
    }
}

/// Inline single-phrase comparison + LCP step for [`SymbolTable::early_exit_compare_lcp`],
/// avoiding out-of-line closure and `lcp_len` calls on `1..=16`-byte phrases.
#[inline(always)]
fn cmp_phrase_lcp(
    phrase: &[u8],
    bound: &[u8],
    bound_position: &mut usize,
) -> ControlFlow<(Ordering, usize)> {
    let remaining = bound.len() - *bound_position;
    let check = phrase.len().min(remaining);
    let p_slice = &phrase[..check];
    let b_slice = &bound[*bound_position..*bound_position + check];
    if !short_slice_eq(p_slice, b_slice) {
        let mut lcp = 0usize;
        if check >= 8 {
            let x = u64::from_le_bytes(*p_slice.first_chunk::<8>().expect("check >= 8"))
                ^ u64::from_le_bytes(*b_slice.first_chunk::<8>().expect("check >= 8"));
            if x != 0 {
                lcp = (x.trailing_zeros() >> 3) as usize;
                return ControlFlow::Break((
                    p_slice[lcp].cmp(&b_slice[lcp]),
                    *bound_position + lcp,
                ));
            }
            lcp = 8;
        }
        while lcp < check && p_slice[lcp] == b_slice[lcp] {
            lcp += 1;
        }
        return ControlFlow::Break((p_slice[lcp].cmp(&b_slice[lcp]), *bound_position + lcp));
    }
    *bound_position += check;
    if phrase.len() > remaining {
        return ControlFlow::Break((Ordering::Greater, *bound_position));
    }
    ControlFlow::Continue(())
}

#[inline(always)]
fn short_slices_eq_case<const IGNORE_ASCII_CASE: bool>(a: &[u8], b: &[u8]) -> bool {
    if IGNORE_ASCII_CASE {
        a.eq_ignore_ascii_case(b)
    } else {
        short_slice_eq(a, b)
    }
}

impl SymbolTable {
    /// Early-exit equality check over a compressed `Symbol` token range `tokens`.
    #[inline]
    pub(crate) fn early_exit_eq<const IGNORE_ASCII_CASE: bool>(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
        target: &[u8],
    ) -> bool {
        let mut target_position = 0usize;
        match try_for_each_symbol_phrase(self, payload, tokens, |phrase| {
            let len = phrase.len();
            if target_position + len > target.len()
                || !short_slices_eq_case::<IGNORE_ASCII_CASE>(
                    phrase,
                    &target[target_position..target_position + len],
                )
            {
                return ControlFlow::Break(false);
            }
            target_position += len;
            ControlFlow::Continue(())
        }) {
            ControlFlow::Break(result) => result,
            ControlFlow::Continue(()) => target_position == target.len(),
        }
    }

    /// Early-exit prefix check over a compressed `Symbol` token range `tokens`.
    #[inline]
    pub(crate) fn early_exit_starts_with<const IGNORE_ASCII_CASE: bool>(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
        prefix: &[u8],
    ) -> bool {
        let mut prefix_position = 0usize;
        match try_for_each_symbol_phrase(self, payload, tokens, |phrase| {
            let check = phrase.len().min(prefix.len() - prefix_position);
            if !short_slices_eq_case::<IGNORE_ASCII_CASE>(
                &phrase[..check],
                &prefix[prefix_position..prefix_position + check],
            ) {
                return ControlFlow::Break(false);
            }
            prefix_position += check;
            if prefix_position == prefix.len() {
                return ControlFlow::Break(true);
            }
            ControlFlow::Continue(())
        }) {
            ControlFlow::Break(result) => result,
            ControlFlow::Continue(()) => prefix_position == prefix.len(),
        }
    }

    /// Early-exit backward suffix check distinguishing `Match`, `Mismatch`, and `NeedPrefix`
    /// (tokens matched the tail of `suffix` but had fewer than `suffix.len()` bytes).
    #[inline]
    pub(crate) fn early_exit_ends_with_status<const IGNORE_ASCII_CASE: bool>(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
        suffix: &[u8],
    ) -> SuffixMatch {
        let mut remaining = suffix.len();
        if remaining == 0 {
            return SuffixMatch::Match;
        }
        match try_for_each_symbol_phrase_reverse(self, payload, tokens, |phrase| {
            let check = phrase.len().min(remaining);
            if !short_slices_eq_case::<IGNORE_ASCII_CASE>(
                &phrase[phrase.len() - check..],
                &suffix[remaining - check..remaining],
            ) {
                return ControlFlow::Break(SuffixMatch::Mismatch);
            }
            remaining -= check;
            if remaining == 0 {
                return ControlFlow::Break(SuffixMatch::Match);
            }
            ControlFlow::Continue(())
        }) {
            ControlFlow::Break(result) => result,
            ControlFlow::Continue(()) => SuffixMatch::NeedPrefix,
        }
    }

    /// Early-exit backward suffix check over a compressed `Symbol` token range `tokens`.
    #[inline]
    pub(crate) fn early_exit_ends_with<const IGNORE_ASCII_CASE: bool>(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
        suffix: &[u8],
    ) -> bool {
        let mut remaining = suffix.len();
        if remaining == 0 {
            return true;
        }
        match try_for_each_symbol_phrase_reverse(self, payload, tokens, |phrase| {
            let check = phrase.len().min(remaining);
            if !short_slices_eq_case::<IGNORE_ASCII_CASE>(
                &phrase[phrase.len() - check..],
                &suffix[remaining - check..remaining],
            ) {
                return ControlFlow::Break(false);
            }
            remaining -= check;
            if remaining == 0 {
                return ControlFlow::Break(true);
            }
            ControlFlow::Continue(())
        }) {
            ControlFlow::Break(result) => result,
            ControlFlow::Continue(()) => remaining == 0,
        }
    }

    /// Early-exit lexicographic comparison over a compressed `Symbol` token range `tokens`,
    /// returning both the [`Ordering`] and the exact longest common prefix length with `bound`.
    #[inline]
    pub(crate) fn early_exit_compare_lcp(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
        bound: &[u8],
    ) -> (Ordering, usize) {
        let mut bound_position = 0usize;
        match try_for_each_symbol_phrase(self, payload, tokens, |phrase| {
            cmp_phrase_lcp(phrase, bound, &mut bound_position)
        }) {
            ControlFlow::Break(res) => res,
            ControlFlow::Continue(()) => (bound_position.cmp(&bound.len()), bound_position),
        }
    }

    /// Early-exit lexicographic comparison over a compressed `Symbol` token range `tokens`.
    #[inline]
    pub(crate) fn early_exit_compare(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
        bound: &[u8],
    ) -> Ordering {
        self.early_exit_compare_lcp(payload, tokens, bound).0
    }

    /// Early-exit longest common prefix length (exact or ASCII-CI) between a compressed `Symbol`
    /// token range `tokens` and `target`.
    #[inline]
    pub(crate) fn early_exit_lcp<const IGNORE_ASCII_CASE: bool>(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
        target: &[u8],
    ) -> usize {
        let mut matched = 0usize;
        match try_for_each_symbol_phrase(self, payload, tokens, |phrase| {
            let check = phrase.len().min(target.len() - matched);
            let p_slice = &phrase[..check];
            let t_slice = &target[matched..matched + check];
            if !short_slices_eq_case::<IGNORE_ASCII_CASE>(p_slice, t_slice) {
                let lcp = if IGNORE_ASCII_CASE {
                    p_slice
                        .iter()
                        .zip(t_slice.iter())
                        .take_while(|(a, b)| a.eq_ignore_ascii_case(b))
                        .count()
                } else {
                    lcp_len(p_slice, t_slice)
                };
                return ControlFlow::Break(matched + lcp);
            }
            matched += check;
            if matched == target.len() {
                return ControlFlow::Break(matched);
            }
            ControlFlow::Continue(())
        }) {
            ControlFlow::Break(res) => res,
            ControlFlow::Continue(()) => matched,
        }
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::codecs::symbol::symbol_table_capacity;

    /// A `U8` table holding `phrases` (each `1..=16` bytes), padded like a trained one.
    fn table_of(phrases: &[Vec<u8>]) -> SymbolTable {
        let capacity = symbol_table_capacity(SymbolWidth::U8, phrases.len());
        let mut lens_pad = vec![0u8; capacity];
        let mut table16 = vec![[0u8; 16]; capacity];
        for (index, phrase) in phrases.iter().enumerate() {
            lens_pad[index] = narrow(phrase.len());
            table16[index][..phrase.len()].copy_from_slice(phrase);
        }
        let len_max = phrases.iter().map(Vec::len).max().unwrap_or(0);
        SymbolTable::new(
            SymbolWidth::U8,
            lens_pad,
            table16,
            narrow(phrases.len()),
            narrow(len_max),
        )
    }

    /// Bytes from a three-letter alphabet that includes `0`, so zero padding and real zero
    /// bytes collide often.
    fn bytes(len: Range<usize>) -> impl Strategy<Value = Vec<u8>> {
        prop::collection::vec(prop::sample::select(vec![0u8, b'a', b'b']), len)
    }

    /// The verdict a builder must give a phrase, from slice operations.
    fn reference(matches: bool, decided: bool) -> Verdict {
        match (matches, decided) {
            (false, _) => Verdict::Reject,
            (true, true) => Verdict::Accept,
            (true, false) => Verdict::Undecided,
        }
    }

    proptest! {
        /// The masked `u128` compares in the `eq`, prefix, suffix, and `IN` builders give the
        /// same verdict per phrase as comparing slices.
        #[test]
        fn verdict_builders_match_slice_compares(
            phrases in prop::collection::vec(bytes(1..17), 1..40),
            target in bytes(0..20),
            in_targets in prop::collection::vec(bytes(0..20), 0..12),
        ) {
            let table = table_of(&phrases);
            let in_refs: Vec<&[u8]> = in_targets.iter().map(Vec::as_slice).collect();
            let mut buffer = Vec::new();
            let heads = NeedleHeads::new::<false>(&in_refs);
            for (index, phrase) in phrases.iter().map(Vec::as_slice).enumerate() {
                let eq = reference(target.starts_with(phrase), phrase.len() == target.len());
                prop_assert_eq!(table.build_eq_verdicts(&target, &mut buffer)[index], eq);
                let common = phrase.len().min(target.len());
                let prefix = reference(
                    phrase[..common] == target[..common],
                    phrase.len() >= target.len(),
                );
                prop_assert_eq!(table.build_prefix_verdicts(&target, &mut buffer)[index], prefix);
                let suffix = reference(
                    phrase[phrase.len() - common..] == target[target.len() - common..],
                    phrase.len() >= target.len(),
                );
                prop_assert_eq!(table.build_suffix_verdicts(&target, &mut buffer)[index], suffix);
                let in_list = reference(
                    in_refs.iter().any(|in_target| in_target.starts_with(phrase)),
                    false,
                );
                prop_assert_eq!(
                    table.build_in_verdicts::<false>(&heads, &mut buffer)[index],
                    in_list
                );
            }
        }

        /// `present_bytes`, `might_contain_bytes`, and `might_contain_bytes_ignore_ascii_case`
        /// match brute-force byte-set membership across arbitrary byte values (`0..=255`).
        #[test]
        fn present_bytes_masks_match_phrase_bytes(
            phrases in prop::collection::vec(prop::collection::vec(any::<u8>(), 1..17), 0..48),
            needle in prop::collection::vec(any::<u8>(), 0..24),
        ) {
            let table = table_of(&phrases);
            let mut present = [false; 256];
            for phrase in &phrases {
                for &byte in phrase {
                    present[usize::from(byte)] = true;
                }
            }
            let mask = table.present_bytes();
            for byte in 0u8..=u8::MAX {
                prop_assert_eq!(mask.contains(byte), present[usize::from(byte)]);
            }
            let expected_exact = needle.iter().all(|&byte| present[usize::from(byte)]);
            let expected_ci = needle.iter().all(|&byte| {
                if byte.is_ascii_alphabetic() {
                    present[usize::from(byte.to_ascii_lowercase())]
                        || present[usize::from(byte.to_ascii_uppercase())]
                } else {
                    present[usize::from(byte)]
                }
            });
            prop_assert_eq!(table.might_contain_bytes(&needle), expected_exact);
            prop_assert_eq!(
                table.might_contain_bytes_ignore_ascii_case(&needle),
                expected_ci
            );
        }
    }

    #[test]
    fn present_bytes_edge_cases() {
        let empty = SymbolTable::empty();
        assert_eq!(*empty.present_bytes(), crate::util::bytes::ByteMask::EMPTY);
        assert!(empty.might_contain_bytes(b""));
        assert!(empty.might_contain_bytes_ignore_ascii_case(b""));
        assert!(!empty.might_contain_bytes(b"a"));
        assert!(!empty.might_contain_bytes_ignore_ascii_case(b"a"));

        // Lowercase-only letters plus non-letter punctuation (`@` = 0x40, `[` = 0x5B) and high
        // byte `0xC1` (must NOT case-fold to `0xE1` or `` ` `` / `{`).
        let table = table_of(&[b"abc".to_vec(), vec![b'@', b'[', 0xC1]]);
        assert!(table.might_contain_bytes(b""));
        assert!(table.might_contain_bytes(b"cab@["));
        assert!(!table.might_contain_bytes(b"A"));
        assert!(!table.might_contain_bytes(b"d"));
        assert!(table.might_contain_bytes_ignore_ascii_case(b"ABC"));
        assert!(table.might_contain_bytes_ignore_ascii_case(b"aBc@["));
        assert!(!table.might_contain_bytes_ignore_ascii_case(b"D"));
        // Non-alphabetic bytes in word 1 (`@` vs `` ` ``, `[` vs `{`) must not fold.
        assert!(!table.might_contain_bytes_ignore_ascii_case(b"`"));
        assert!(!table.might_contain_bytes_ignore_ascii_case(b"{"));
        // Non-ASCII bytes (`>= 0x80`) must match exactly in both modes.
        assert!(table.might_contain_bytes(&[0xC1]));
        assert!(table.might_contain_bytes_ignore_ascii_case(&[0xC1]));
        assert!(!table.might_contain_bytes(&[0xE1]));
        assert!(!table.might_contain_bytes_ignore_ascii_case(&[0xE1]));
    }

    #[test]
    fn present_bytes_lazy_init_clone_and_eq() {
        let fresh = table_of(&[b"abc".to_vec(), vec![b'@', 0xC1]]);
        assert!(!fresh.has_present_bytes());
        assert!(fresh.might_contain_bytes(b""));
        assert!(fresh.might_contain_bytes_ignore_ascii_case(b""));
        assert!(!fresh.has_present_bytes());

        // Cloning an uninitialized table preserves its uninitialized cache.
        let exact_clone = fresh.clone();
        let ci_clone = fresh.clone();
        assert!(!exact_clone.has_present_bytes());
        assert_eq!(fresh, exact_clone);

        // First exact and ASCII-CI lookups each initialize `present_bytes` on demand.
        assert!(exact_clone.might_contain_bytes(b"cab@"));
        assert!(exact_clone.has_present_bytes());
        assert!(ci_clone.might_contain_bytes_ignore_ascii_case(b"ABC@"));
        assert!(ci_clone.has_present_bytes());
        assert!(!fresh.has_present_bytes());

        // PartialEq ignores cached `OnceLock` state.
        assert_eq!(fresh, exact_clone);
        assert_eq!(fresh, ci_clone);

        // Cloning an initialized table preserves its populated mask.
        let init_clone = ci_clone.clone();
        assert!(init_clone.has_present_bytes());
        assert_eq!(init_clone, fresh);
        assert_eq!(init_clone.present_bytes(), ci_clone.present_bytes());

        // Distinct phrases compare unequal.
        let other = table_of(&[b"xyz".to_vec()]);
        assert_ne!(fresh, other);
    }

    /// Brute-force slice reference for one symbol's packed NFA mask and `start_flags` class.
    fn reference_symbol_nfa_entry(
        phrase: &[u8],
        pattern: &[u8],
        ignore_ascii_case: bool,
    ) -> (u64, u8) {
        let eq = |left: &[u8], right: &[u8]| {
            if ignore_ascii_case {
                left.eq_ignore_ascii_case(right)
            } else {
                left == right
            }
        };
        let pattern_len = pattern.len();
        let phrase_len = phrase.len();
        let hit_inside = u64::from(
            phrase_len >= pattern_len && phrase.windows(pattern_len).any(|w| eq(w, pattern)),
        );
        let mut emit = 0u16;
        let mut finish_mask = 0u16;
        let mut cont_mask = 0u16;
        let mut shift = 0u8;
        if pattern_len > 1 {
            let prefix_max = (pattern_len - 1).min(phrase_len);
            for bit_index in 0..prefix_max {
                let prefix_len = bit_index + 1;
                if eq(&phrase[phrase_len - prefix_len..], &pattern[..prefix_len]) {
                    emit |= 1u16 << bit_index;
                }
            }
            for state_bit in 0..(pattern_len - 1) {
                let suffix_remainder = pattern_len - (state_bit + 1);
                if phrase_len >= suffix_remainder
                    && eq(&phrase[..suffix_remainder], &pattern[state_bit + 1..])
                {
                    finish_mask |= 1u16 << state_bit;
                }
            }
            if phrase_len < pattern_len - 1 {
                for end_bit in phrase_len..(pattern_len - 1) {
                    if eq(phrase, &pattern[end_bit + 1 - phrase_len..end_bit + 1]) {
                        cont_mask |= 1u16 << end_bit;
                    }
                }
                if cont_mask != 0 {
                    shift = narrow(phrase_len);
                }
            }
        }
        let has_first_byte =
            u64::from(!pattern.is_empty() && phrase.iter().any(|&b| eq(&[b], &pattern[..1])));
        let mask = u64::from(emit)
            | (u64::from(cont_mask) << 16)
            | (u64::from(finish_mask) << 32)
            | (u64::from(shift) << 48)
            | (hit_inside << 56)
            | (has_first_byte << 57);
        let start_flag = if hit_inside != 0 {
            START_HIT
        } else if emit != 0 {
            START_EMIT
        } else {
            START_NONE
        };
        (mask, start_flag)
    }

    proptest! {
        /// Bit-parallel `build_symbol_nfa_entry` matches the brute-force slice reference
        /// bit-for-bit across exact and ASCII case-insensitive patterns (`1..=16` bytes) and
        /// phrases (`1..=16` bytes).
        #[test]
        fn nfa_entry_builder_matches_reference(
            phrases in prop::collection::vec(
                prop::collection::vec(prop::sample::select(vec![b'a', b'A', b'b', b'B', b'c', b'0']), 1..17),
                1..24,
            ),
            pattern in prop::collection::vec(prop::sample::select(vec![b'a', b'A', b'b', b'B', b'c']), 1..17),
        ) {
            let table = table_of(&phrases);
            let mut masks = Vec::new();
            let mut starts = Vec::new();
            for ignore_case in [false, true] {
                let nfa = if ignore_case {
                    table.build_nfa_filter_ignore_ascii_case(&pattern, &mut masks, &mut starts)
                } else {
                    table.build_nfa_filter(&pattern, &mut masks, &mut starts)
                };
                for (index, phrase) in phrases.iter().enumerate() {
                    let (expected_mask, expected_start) =
                        reference_symbol_nfa_entry(phrase, &pattern, ignore_case);
                    prop_assert_eq!(nfa.nfa_masks[index], expected_mask);
                    prop_assert_eq!(nfa.start_flags[index] & START_MASK, expected_start);
                }
            }
        }
    }

    /// Build a `U8` or `U12` `SymbolTable` with body phrases and optional token-0 `LongPrefix`es.
    fn table_with_width_and_long_prefixes(
        width: SymbolWidth,
        body_phrases: &[&[u8]],
        long_prefixes: &[&[u8]],
    ) -> SymbolTable {
        let total = body_phrases.len() + long_prefixes.len();
        let capacity = symbol_table_capacity(width, total);
        let mut lens_pad = vec![0u8; capacity];
        let mut table16 = vec![[0u8; 16]; capacity];
        for (index, phrase) in body_phrases.iter().enumerate() {
            lens_pad[index] = narrow(phrase.len());
            table16[index][..phrase.len()].copy_from_slice(phrase);
        }
        let len_max = body_phrases.iter().map(|p| p.len()).max().unwrap_or(0);
        let (prefix_offsets, prefix_bytes) = if long_prefixes.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            let mut offsets = Vec::with_capacity(long_prefixes.len() + 1);
            let mut bytes = Vec::new();
            offsets.push(0u32);
            for lp in long_prefixes {
                bytes.extend_from_slice(lp);
                offsets.push(narrow(bytes.len()));
            }
            (offsets, bytes)
        };
        SymbolTable::new_with_long_prefixes(
            width,
            lens_pad,
            table16,
            narrow(body_phrases.len()),
            narrow(len_max),
            (prefix_offsets, prefix_bytes),
        )
    }

    /// Pack symbol codes into a `U8` or continuous `U12` payload.
    fn encode_tokens(width: SymbolWidth, codes: &[usize]) -> Vec<u8> {
        match width {
            SymbolWidth::U8 => codes.iter().map(|&c| narrow(c)).collect(),
            SymbolWidth::U12 => {
                let mut out = Vec::with_capacity(codes.len() + codes.len().div_ceil(2));
                let (pairs, remainder) = codes.as_chunks::<2>();
                for &[c0, c1] in pairs {
                    out.push(narrow(c0 & 0xFF));
                    out.push(narrow(((c0 >> 8) & 0x0F) | ((c1 & 0x0F) << 4)));
                    out.push(narrow((c1 >> 4) & 0xFF));
                }
                if let Some(&c0) = remainder.first() {
                    out.push(narrow(c0 & 0xFF));
                    out.push(narrow((c0 >> 8) & 0x0F));
                }
                out
            }
        }
    }

    #[test]
    fn nfa_empty_pattern_matches_empty_and_non_empty_u8_and_u12_streams() {
        let mut masks = Vec::new();
        let mut starts = Vec::new();

        // Empty SymbolTable with empty stream.
        let empty_table = SymbolTable::empty();
        let empty_nfa = empty_table.build_nfa_filter(b"", &mut masks, &mut starts);
        assert_eq!(
            empty_nfa.scan_tokens_find(&empty_table, &[], 0..0, 0),
            Some(0)
        );
        assert!(empty_nfa.scan_tokens(&empty_table, &[], 0..0, 0));

        let phrases: &[&[u8]] = &[b"alpha", b"beta", b"gamma", b"delta"];
        for width in [SymbolWidth::U8, SymbolWidth::U12] {
            let table = table_with_width_and_long_prefixes(width, phrases, &[]);
            let stream = encode_tokens(width, &[0, 1, 2, 3, 0, 1, 2, 3, 1]);
            for ignore_case in [false, true] {
                let nfa = if ignore_case {
                    table.build_nfa_filter_ignore_ascii_case(b"", &mut masks, &mut starts)
                } else {
                    table.build_nfa_filter(b"", &mut masks, &mut starts)
                };
                // Empty and non-empty token ranges (even and odd start offsets for U12) must
                // all return `Some(range.start)` regardless of incoming NFA state.
                for range in [0..0, 3..3, 0..1, 0..9, 1..6, 2..9] {
                    for init_state in [0u32, 1u32] {
                        assert_eq!(
                            nfa.scan_tokens_find(&table, &stream, range.clone(), init_state),
                            Some(range.start),
                            "width={width:?} ci={ignore_case} range={range:?} state={init_state}"
                        );
                        assert!(nfa.scan_tokens(&table, &stream, range.clone(), init_state));
                    }
                }
            }
        }
    }

    #[test]
    fn nfa_step_tokens_prefix_handles_long_prefix_token() {
        // Body codes: 0 = "tail", 1 = "xyz"; LongPrefix code: 2 = 21-byte prefix.
        let long_prefix = b"https://example.org/p";
        assert!(long_prefix.len() >= crate::codecs::symbol::LONG_PREFIX_LEN_MIN);
        let body: &[&[u8]] = &[b"tail", b"xyz"];

        for width in [SymbolWidth::U8, SymbolWidth::U12] {
            let table = table_with_width_and_long_prefixes(width, body, &[long_prefix]);
            let lp_code = usize::from(table.body_count());
            let stream = encode_tokens(width, &[lp_code, 0, 1]);
            let mut masks = Vec::new();
            let mut starts = Vec::new();

            // Case 1: needle matches inside the LongPrefix before `target_pos`.
            {
                let nfa = table.build_nfa_filter(b"example", &mut masks, &mut starts);
                let target_pos = 18usize;
                let mut state_at = vec![0u32; target_pos + 1];
                let mut match_end = usize::MAX;
                let (next_tok, end_state, matched_any) = nfa.step_tokens_prefix(
                    &table,
                    &stream,
                    0..3,
                    (0, target_pos),
                    (0, &mut state_at, &mut match_end),
                );
                assert_eq!(next_tok, 1, "width={width:?}");
                assert!(matched_any, "width={width:?}");
                // "https://example" ends at 1-based byte position 15 (<= target_pos).
                assert_eq!(match_end, 15, "width={width:?}");
                assert_eq!(end_state, nfa.eval_tail_state(long_prefix));
                for pos in 1..=target_pos {
                    assert_eq!(state_at[pos], nfa.eval_tail_state(&long_prefix[..pos]));
                }
            }

            // Case 2: needle crosses the boundary from LongPrefix (token 0) into body token 1 ("tail").
            {
                let nfa = table.build_nfa_filter(b"/ptail", &mut masks, &mut starts);
                let target_pos = 10usize;
                let mut state_at = vec![0u32; target_pos + 1];
                let mut match_end = usize::MAX;
                let (next_tok, end_state, matched_any) = nfa.step_tokens_prefix(
                    &table,
                    &stream,
                    0..3,
                    (0, target_pos),
                    (0, &mut state_at, &mut match_end),
                );
                assert_eq!(next_tok, 1, "width={width:?}");
                assert!(!matched_any, "width={width:?}");
                assert_eq!(match_end, usize::MAX, "width={width:?}");
                assert_eq!(end_state, nfa.eval_tail_state(long_prefix));
                assert_ne!(end_state, 0, "LongPrefix must leave '/p' suffix state live");
                // Continuing with `scan_tokens` over remaining tokens `[0 ("tail"), 1 ("xyz")]`
                // completes the boundary-crossing match; without token 0 ("tail") it does not match.
                assert!(nfa.scan_tokens(&table, &stream, next_tok..3, end_state));
                assert!(!nfa.scan_tokens(&table, &stream, 2..3, end_state));
            }

            // Case 3: needle finishes inside LongPrefix AFTER `target_pos` (token 0 overshoots
            // `target_pos`): `matched_any` is true, `match_end` stays `usize::MAX`.
            {
                let nfa = table.build_nfa_filter(b".org/p", &mut masks, &mut starts);
                let target_pos = 12usize;
                let mut state_at = vec![0u32; target_pos + 1];
                let mut match_end = usize::MAX;
                let (next_tok, end_state, matched_any) = nfa.step_tokens_prefix(
                    &table,
                    &stream,
                    0..3,
                    (0, target_pos),
                    (0, &mut state_at, &mut match_end),
                );
                assert_eq!(next_tok, 1, "width={width:?}");
                assert!(matched_any, "width={width:?}");
                assert_eq!(match_end, usize::MAX, "width={width:?}");
                assert_eq!(end_state, nfa.eval_tail_state(long_prefix));
            }
        }
    }

    fn assert_nfa_matches_for_pattern(
        table: &SymbolTable,
        width: SymbolWidth,
        base_codes: &[usize],
        stream: &[u8],
        pat: &[u8],
        ignore_case: bool,
    ) {
        use fearless_simd::{Level, dispatch};

        let mut masks = Vec::new();
        let mut starts = Vec::new();
        let nfa = if ignore_case {
            table.build_nfa_filter_ignore_ascii_case(pat, &mut masks, &mut starts)
        } else {
            table.build_nfa_filter(pat, &mut masks, &mut starts)
        };
        let contains_ref = |hay: &[u8]| -> bool {
            if ignore_case {
                hay.windows(pat.len()).any(|w| w.eq_ignore_ascii_case(pat))
            } else {
                hay.windows(pat.len()).any(|w| w == pat)
            }
        };
        let decode_range = |r: Range<usize>| -> Vec<u8> {
            let mut out = Vec::new();
            for &c in &base_codes[r] {
                out.extend_from_slice(table.any_phrase(c));
            }
            out
        };
        const RANGES: &[(usize, usize)] = &[
            (0, 2),
            (0, 15),
            (0, 21),
            (1, 17),
            (1, 20),
            (1, 21),
            (14, 31),
            (15, 33),
            (16, 49),
            (29, 34),
            (30, 33),
            (31, 49),
            (40, 68),
            (50, 68),
            (0, 68),
        ];
        for &(start, end) in RANGES {
            let expected = contains_ref(&decode_range(start..end));
            assert_eq!(nfa.scan_tokens(table, stream, start..end, 0), expected);
            if width == SymbolWidth::U8 {
                let got_simd = dispatch!(Level::new(), simd => {
                    let matcher = nfa.u8_simd(simd);
                    nfa.scan_u8_find_simd(simd, &matcher, &stream[start..end], 0).is_some()
                });
                assert_eq!(got_simd, expected);
            }
        }
        let prefix = b"\"stat";
        let init_state = nfa.eval_tail_state(prefix);
        let tail_range = 1..21;
        let mut combined = prefix.to_vec();
        combined.extend_from_slice(&decode_range(tail_range.clone()));
        let expected = contains_ref(&combined);
        assert_eq!(
            nfa.scan_tokens(table, stream, tail_range.clone(), init_state),
            expected
        );
        if width == SymbolWidth::U8 {
            let got_simd = dispatch!(Level::new(), simd => {
                let matcher = nfa.u8_simd(simd);
                nfa.scan_u8_find_simd(simd, &matcher, &stream[tail_range], init_state).is_some()
            });
            assert_eq!(got_simd, expected);
        }
    }

    #[test]
    fn nfa_anchor_u8_simd_and_u12_match_reference_across_boundaries() {
        let body: &[&[u8]] = &[
            b"\"",        // 0
            b"status",    // 1
            b":",         // 2
            b"50",        // 3
            b"0",         // 4
            b"3",         // 5
            b"x",         // 6
            b"y",         // 7
            b"z",         // 8
            b"AB",        // 9
            b"cd",        // 10
            b"EF",        // 11
            b"\xc3\xa9",  // 12 (UTF-8 'é')
            b"q",         // 13
            b"q1",        // 14
            b"q2",        // 15
            b"q3",        // 16
            b"q4",        // 17
            b"q5",        // 18
            b"status:50", // 19
        ];
        let long_prefix = b"https://example.org/p";
        let patterns: &[&[u8]] = &[
            b"\"status\":500",
            b"status:50",
            b"AbCdEf",
            b"\xc3\xa9q",
            b"q",
            b"nope",
            b"z",
            b"50",
            b"example.org/pstatus",
            b"xyz",
        ];
        for width in [SymbolWidth::U8, SymbolWidth::U12] {
            let table = table_with_width_and_long_prefixes(width, body, &[long_prefix]);
            let lp_code = usize::from(table.body_count());
            let mut base_codes = vec![6usize; 68];
            base_codes[0] = lp_code;
            base_codes[1] = 1;
            base_codes[15] = 0;
            base_codes[16] = 1;
            base_codes[17] = 0;
            base_codes[18] = 2;
            base_codes[19] = 3;
            base_codes[20] = 4;
            base_codes[30] = 9;
            base_codes[31] = 10;
            base_codes[32] = 11;
            base_codes[47] = 12;
            base_codes[48] = 15;
            base_codes[65] = 6;
            base_codes[66] = 7;
            base_codes[67] = 8;
            let stream = encode_tokens(width, &base_codes);
            for &pat in patterns {
                for ignore_case in [false, true] {
                    assert_nfa_matches_for_pattern(
                        &table,
                        width,
                        &base_codes,
                        &stream,
                        pat,
                        ignore_case,
                    );
                }
            }
        }
    }

    #[test]
    fn u12_simd_nfa_matches_scalar_across_all_matcher_variants() {
        // Build a 320-symbol U12 table with controlled anchor counts covering Empty (0), One (1),
        // Two (2), Four (3 & 4), Bloom (10 anchors), and Scalar (40 anchors).
        let mut owned: Vec<Vec<u8>> = Vec::with_capacity(320);
        for i in 0..320usize {
            let mut s = format!("p{i:03}");
            if i == 10 {
                s.push('!'); // 1 anchor ('!')
            }
            if i == 20 || i == 21 {
                s.push('@'); // 2 anchors ('@')
            }
            if (30..33).contains(&i) {
                s.push('#'); // 3 anchors ('#')
            }
            if (40..44).contains(&i) {
                s.push('$'); // 4 anchors ('$')
            }
            if (50..60).contains(&i) {
                s.push('%'); // 10 anchors -> Bloom
            }
            if (100..160).contains(&i) {
                s.push('^'); // 60 anchors -> Scalar fallback
            }
            owned.push(s.into_bytes());
        }
        let body: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let table = table_with_width_and_long_prefixes(SymbolWidth::U12, &body, &[]);
        assert_eq!(table.table_capacity(), 1024);

        // Place each anchor at varied even/odd positions inside a 96-token stream.
        let mut codes = vec![0usize; 96];
        codes[35] = 10;
        codes[40] = 21;
        codes[48] = 32;
        codes[55] = 43;
        codes[63] = 59;
        codes[72] = 145;
        let stream = encode_tokens(SymbolWidth::U12, &codes);

        let needles: [&[u8]; 7] = [b"~", b"010!", b"021@", b"032#", b"043$", b"059%", b"145^"];
        let mut nfa_masks = Vec::new();
        let mut start_flags = Vec::new();
        for &needle in &needles {
            let nfa = table.build_nfa_filter(needle, &mut nfa_masks, &mut start_flags);
            fearless_simd::dispatch!(fearless_simd::Level::new(), simd => {
                let matcher = nfa.u12_simd(simd);
                for start in [0usize, 1, 2, 17, 34, 35, 36, 60] {
                    for end in [start, (start + 10).min(codes.len()), codes.len()] {
                        let expected = nfa.scan_u12_tier_short_find::<1024>(&stream, start..end, 0);
                        let got = nfa.scan_u12_tier_find_simd::<_, 1024>(
                            simd,
                            &matcher,
                            &stream,
                            start..end,
                            0,
                        );
                        assert_eq!(got, expected, "needle={needle:?} range={start}..{end}");
                    }
                }
            });
        }
    }

    fn build_u12_boundary_test_table() -> (SymbolTable, usize) {
        // 16 single-byte phrases (`a..=p`) for a 16-token match, neutral filler `'z'` (code 16),
        // and marker bytes so index 7 is the rarest position for One (1), Two (2), Four (4),
        // Bloom (10), and Scalar (60, spread across high nibbles so Bloom product > 512).
        let mut owned: Vec<Vec<u8>> = (0..16u8).map(|i| vec![b'a' + i]).collect();
        owned.push(b"z".to_vec());
        for (byte, count) in [(b'!', 1), (b'@', 2), (b'#', 4), (b'%', 10)] {
            for _ in 0..count {
                owned.push(vec![byte]);
            }
        }
        let mut last_caret = 0usize;
        for round in 0..61u8 {
            for i in (0..7u8).chain(8..16u8) {
                owned.push(vec![b'a' + i]);
            }
            if round < 60 {
                last_caret = owned.len();
                owned.push(b"^".to_vec());
            }
        }
        let body: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        (
            table_with_width_and_long_prefixes(SymbolWidth::U12, &body, &[]),
            last_caret,
        )
    }

    #[test]
    fn u12_simd_nfa_finds_matches_straddling_tile_boundary() {
        let (table, last_caret) = build_u12_boundary_test_table();
        assert_eq!(table.table_capacity(), 1024);
        let cases: [(&[u8], usize, u8); 5] = [
            (b"abcdefg!ijklmnop", 17, 0),
            (b"abcdefg@ijklmnop", 19, 1),
            (b"abcdefg#ijklmnop", 23, 2),
            (b"abcdefg%ijklmnop", 33, 3),
            (b"abcdefg^ijklmnop", last_caret, 4),
        ];
        let mut nfa_masks = Vec::new();
        let mut start_flags = Vec::new();
        for (needle, anchor_code, expected_kind) in cases {
            let nfa = table.build_nfa_filter(needle, &mut nfa_masks, &mut start_flags);
            let match_codes = [
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                anchor_code,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
            ];
            for offset in 1..=15usize {
                let mut codes = vec![16usize; 280];
                let match_start = U12_TILE_TOKENS - offset;
                codes[match_start..match_start + 16].copy_from_slice(&match_codes);
                let stream = encode_tokens(SymbolWidth::U12, &codes);
                fearless_simd::dispatch!(fearless_simd::Level::new(), simd => {
                    let matcher = nfa.u12_simd(simd);
                    let got_kind = match matcher.kind {
                        U12NfaKind::One(_) => 0,
                        U12NfaKind::Two(_, _) => 1,
                        U12NfaKind::Four(_, _, _, _) => 2,
                        U12NfaKind::Bloom(_) => 3,
                        U12NfaKind::Scalar => 4,
                        U12NfaKind::Empty => 5,
                    };
                    assert_eq!(got_kind, expected_kind, "needle={needle:?}");
                    for start in [0usize, 1] {
                        for end in [codes.len(), match_start + 16, match_start + 15] {
                            let expected =
                                nfa.scan_u12_tier_short_find::<1024>(&stream, start..end, 0);
                            let got = nfa.scan_u12_tier_find_simd::<_, 1024>(
                                simd,
                                &matcher,
                                &stream,
                                start..end,
                                0,
                            );
                            assert_eq!(
                                got, expected,
                                "needle={needle:?} offset={offset} range={start}..{end}"
                            );
                        }
                    }
                });
            }
        }
    }
}
