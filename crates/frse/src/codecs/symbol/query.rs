//! Compressed-domain query primitives for `SymbolTable` (`U8` and continuous `U12`): first-token
//! verdicts, early-exit token equality/prefix/suffix/range/case-insensitive comparisons, and the
//! homomorphic Shift-And NFA ([`NfaFilter`]) for exact `CONTAINS(needle)`.
//!
//! The `& (N - 1)` code masks here follow the trust requirement in `decode.rs`: they elide bounds
//! checks and are only correct on validated streams (every code `< symbol_count`).

use std::cell::Cell;
use std::cmp::Ordering;
use std::ops::{ControlFlow, Range};

use super::decode::{read_u12_token, unpack_u12_pair};
use super::{SymbolStream, SymbolTable, SymbolWidth, u12_byte_offset};
use crate::config::DECODE_BUFFER_PADDING;
use crate::util::bitmap::{ActiveRows, BITMAP_WORD_BITS, set_bit};
use crate::util::bytes::{PreparedAsciiCiNeedle, PreparedNeedle, ascii_eq_ignore_case, lcp_len};
use crate::util::narrow;
use crate::util::scratch::with_query_scratch;
use crate::util::u64_to_usize;

thread_local! {
    /// One [`Verdict`] per symbol table slot, reused across filter calls on a thread (see
    /// [`crate::util::scratch`]).
    pub(crate) static VERDICT_SCRATCH: Cell<Vec<Verdict>> = const { Cell::new(Vec::new()) };
}

/// Three-way first-token verdict for O(1) compressed-domain equality, prefix, and range filtering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Verdict {
    Reject = 0,
    Accept = 1,
    Undecided = 2,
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
    pub(crate) fn new(targets: &[&[u8]]) -> Self {
        let mut heads: Vec<NeedleHead> = targets
            .iter()
            .map(|&target| NeedleHead {
                head: head_be(target),
                len: narrow(target.len().min(PHRASE_BYTES)),
            })
            .collect();
        heads.sort_unstable();
        // Duplicates would lengthen the verdict scan without changing its answer.
        heads.dedup();
        Self(heads.into_boxed_slice())
    }
}

/// The first 16 bytes of `bytes`, zero-padded, as a big-endian `u128`: numeric order is the
/// lexicographic order of the padded bytes, and byte `i` sits in bits `120 - 8i..128 - 8i`.
#[inline(always)]
fn head_be(bytes: &[u8]) -> u128 {
    let mut head = [0u8; PHRASE_BYTES];
    let len = bytes.len().min(PHRASE_BYTES);
    head[..len].copy_from_slice(&bytes[..len]);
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

/// Per-symbol fast-skip class when the NFA is in `state == 0`:
/// - `START_NONE`: `emit == 0 && hit_inside == 0` (complete no-op from `state == 0`).
/// - `START_EMIT`: `emit != 0 && hit_inside == 0` (enters a partial match state).
/// - `START_HIT`: `hit_inside != 0` (immediate match regardless of incoming state).
const START_NONE: u8 = 0;
const START_EMIT: u8 = 1;
const START_HIT: u8 = 2;

/// Homomorphic compressed-symbol Shift-And NFA for compressed-domain `CONTAINS(needle)`.
///
/// Packs each symbol's complete Shift-And transition
/// `(emit, cont_mask, finish_mask, shift, hit_inside)` into one `u64` (fixed-width padded,
/// zero bounds checks) alongside a compact L1-resident `start_flags` byte per symbol:
/// - For `needle.len() <= 16`: **100% exact** (`is_exact == true`, zero false positives, zero
///   decoding).
/// - For `needle.len() > 16`: exact filter on the last 16 bytes of `needle`.
/// - When `state == 0`, 4-way/8-way chunk scanning reads only `start_flags` (256 B for `U8`,
///   <= 4 KiB for `U12`) and skips chunks with `(f0 | ... | fk) == 0` without touching the larger
///   `nfa_masks` table or carrying a `state` dependency across iterations.
#[derive(Debug, Clone)]
pub(crate) struct NfaFilter<'a> {
    nfa_masks: &'a [u64],
    start_flags: &'a [u8],
    char_mask: [u32; 256],
    /// Bytes of the tracked pattern: the needle's last `<= 16` bytes.
    pattern_len: u8,
    state_mask: u32,
    is_exact: bool,
    /// True when no symbol in the table can start or contain the pattern (`emit == 0 && hit == 0`
    /// for every symbol), so any scan starting at `state == 0` is guaranteed to return `None`.
    no_start_symbols: bool,
    /// Byte length of the whole needle: rows shorter than this cannot contain it.
    needle_len: u64,
}

impl NfaFilter<'_> {
    /// True iff `needle.len() <= 16` (meaning an NFA hit guarantees an exact match without
    /// decoding).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn is_exact(&self) -> bool {
        self.is_exact
    }

    /// Byte length of the needle this filter was built for.
    #[inline(always)]
    #[must_use]
    pub(crate) fn needle_len(&self) -> usize {
        u64_to_usize(self.needle_len)
    }

    /// Compute the exact NFA state after `prefix`, which is known not to contain the pattern
    /// already (scans at most `NFA_PATTERN_LEN_MAX - 1` tail bytes).
    #[inline(always)]
    #[must_use]
    pub(crate) fn eval_tail_state(&self, prefix: &[u8]) -> u32 {
        if self.pattern_len <= 1 || prefix.is_empty() {
            return 0;
        }
        // The final `& char_mask[last] & state_mask` zeros the result unless the last byte
        // matches at least one prefix position of `pattern`.
        if (self.char_mask[usize::from(prefix[prefix.len() - 1])] & self.state_mask) == 0 {
            return 0;
        }
        // Only the last `pattern_len - 1` bytes can start a match that ends past `prefix`; a
        // shorter prefix is scanned whole (saturating to 0 is the intended clamp).
        let start = prefix
            .len()
            .saturating_sub(usize::from(self.pattern_len) - 1);
        let mut state = 0u32;
        for &byte in &prefix[start..] {
            state = ((state << 1) | 1) & self.char_mask[usize::from(byte)];
        }
        state & self.state_mask
    }

    #[inline(always)]
    fn step(transition: u64, state: &mut u32, hit: &mut u32) {
        *hit |= ((transition >> 56) as u32) | (*state & ((transition >> 32) as u32) & 0xFFFF);
        // The result keeps 16 state bits, so only the low 16 bits of each field matter.
        *state = (((*state << ((transition >> 48) & 15)) & (((transition >> 16) & 0xFFFF) as u32))
            | ((transition & 0xFFFF) as u32))
            & 0xFFFF;
    }

    /// Fast-skipping `U8` NFA scan returning the offset (relative to `compressed`) of the first
    /// chunk/token where a match occurs, or `None` if no match occurs.
    #[inline(always)]
    #[must_use]
    fn scan_u8_find(&self, compressed: &[u8], mut state: u32) -> Option<usize> {
        if compressed.is_empty() || self.nfa_masks.is_empty() {
            return (self.pattern_len == 0).then_some(0);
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
        let mut hit = 0u32;
        let mut offset = 0usize;
        let (chunks8, remainder8) = compressed.as_chunks::<8>();
        for chunk in chunks8 {
            let c0 = usize::from(chunk[0]);
            let c1 = usize::from(chunk[1]);
            let c2 = usize::from(chunk[2]);
            let c3 = usize::from(chunk[3]);
            let c4 = usize::from(chunk[4]);
            let c5 = usize::from(chunk[5]);
            let c6 = usize::from(chunk[6]);
            let c7 = usize::from(chunk[7]);
            if state == 0 {
                let flags = start_flags[c0]
                    | start_flags[c1]
                    | start_flags[c2]
                    | start_flags[c3]
                    | start_flags[c4]
                    | start_flags[c5]
                    | start_flags[c6]
                    | start_flags[c7];
                if flags == START_NONE {
                    offset += 8;
                    continue;
                }
                if flags >= START_HIT {
                    return Some(offset);
                }
            }
            Self::step(nfa_masks[c0], &mut state, &mut hit);
            Self::step(nfa_masks[c1], &mut state, &mut hit);
            Self::step(nfa_masks[c2], &mut state, &mut hit);
            Self::step(nfa_masks[c3], &mut state, &mut hit);
            Self::step(nfa_masks[c4], &mut state, &mut hit);
            Self::step(nfa_masks[c5], &mut state, &mut hit);
            Self::step(nfa_masks[c6], &mut state, &mut hit);
            Self::step(nfa_masks[c7], &mut state, &mut hit);
            if hit != 0 {
                return Some(offset);
            }
            offset += 8;
        }
        Self::scan_u8_tail(nfa_masks, start_flags, remainder8, offset, state, hit)
    }

    #[inline(always)]
    fn scan_u8_tail(
        nfa_masks: &[u64; 256],
        start_flags: &[u8; 256],
        remainder: &[u8],
        mut offset: usize,
        mut state: u32,
        mut hit: u32,
    ) -> Option<usize> {
        let (chunks4, tail) = remainder.as_chunks::<4>();
        for chunk in chunks4 {
            let c0 = usize::from(chunk[0]);
            let c1 = usize::from(chunk[1]);
            let c2 = usize::from(chunk[2]);
            let c3 = usize::from(chunk[3]);
            if state == 0 {
                let flags = start_flags[c0] | start_flags[c1] | start_flags[c2] | start_flags[c3];
                if flags == START_NONE {
                    offset += 4;
                    continue;
                }
                if flags >= START_HIT {
                    return Some(offset);
                }
            }
            Self::step(nfa_masks[c0], &mut state, &mut hit);
            Self::step(nfa_masks[c1], &mut state, &mut hit);
            Self::step(nfa_masks[c2], &mut state, &mut hit);
            Self::step(nfa_masks[c3], &mut state, &mut hit);
            if hit != 0 {
                return Some(offset);
            }
            offset += 4;
        }
        for &code in tail {
            let c = usize::from(code);
            if state == 0 {
                let flag = start_flags[c];
                if flag == START_NONE {
                    offset += 1;
                    continue;
                }
                if flag >= START_HIT {
                    return Some(offset);
                }
            }
            Self::step(nfa_masks[c], &mut state, &mut hit);
            if hit != 0 {
                return Some(offset);
            }
            offset += 1;
        }
        None
    }

    #[inline(always)]
    #[must_use]
    fn scan_u12_tier_find<const N: usize>(
        &self,
        payload: &[u8],
        Range {
            start: mut token_index,
            end: token_end,
        }: Range<usize>,
        mut state: u32,
    ) -> Option<usize> {
        if token_index >= token_end {
            return (self.pattern_len == 0).then_some(token_index);
        }
        if state == 0 && self.no_start_symbols {
            return None;
        }
        let (Some(nfa_masks), Some(start_flags)) = (
            self.nfa_masks.first_chunk::<N>(),
            self.start_flags.first_chunk::<N>(),
        ) else {
            unreachable!("the U12 NFA table size matches its dispatched power-of-two tier");
        };
        // Trusted-stream mask: a no-op on validated codes (see the `decode.rs` module docs).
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
            let c0 = u64_to_usize(word) & mask;
            let c1 = u64_to_usize(word >> 12) & mask;
            let c2 = u64_to_usize(word >> 24) & mask;
            let c3 = u64_to_usize(word >> 36) & mask;
            let chunk_start = token_index;
            byte_offset += 6;
            token_index += 4;
            if state == 0 {
                let flags = start_flags[c0] | start_flags[c1] | start_flags[c2] | start_flags[c3];
                if flags == START_NONE {
                    continue;
                }
                if flags >= START_HIT {
                    return Some(chunk_start);
                }
            }
            Self::step(nfa_masks[c0], &mut state, &mut hit);
            Self::step(nfa_masks[c1], &mut state, &mut hit);
            Self::step(nfa_masks[c2], &mut state, &mut hit);
            Self::step(nfa_masks[c3], &mut state, &mut hit);
            if hit != 0 {
                return Some(chunk_start);
            }
        }
        Self::scan_u12_tier_tail(
            nfa_masks,
            start_flags,
            payload,
            token_index..token_end,
            byte_offset,
            bit_shift,
            state,
            hit,
        )
    }

    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "internal tail helper carries the registers of `scan_u12_tier_find` inline"
    )]
    fn scan_u12_tier_tail<const N: usize>(
        nfa_masks: &[u64; N],
        start_flags: &[u8; N],
        payload: &[u8],
        Range {
            start: mut token_index,
            end: token_end,
        }: Range<usize>,
        mut byte_offset: usize,
        bit_shift: usize,
        mut state: u32,
        mut hit: u32,
    ) -> Option<usize> {
        let mask = N - 1;
        while token_index + 2 <= token_end
            && let Some(chunk) = payload
                .get(byte_offset..)
                .and_then(|slice| slice.first_chunk::<4>())
        {
            let word = u32::from_le_bytes(*chunk) >> bit_shift;
            let c0 = word as usize & mask;
            let c1 = (word >> 12) as usize & mask;
            let chunk_start = token_index;
            byte_offset += 3;
            token_index += 2;
            if state == 0 {
                let flags = start_flags[c0] | start_flags[c1];
                if flags == START_NONE {
                    continue;
                }
                if flags >= START_HIT {
                    return Some(chunk_start);
                }
            }
            Self::step(nfa_masks[c0], &mut state, &mut hit);
            Self::step(nfa_masks[c1], &mut state, &mut hit);
            if hit != 0 {
                return Some(chunk_start);
            }
        }
        while token_index < token_end {
            let c = read_u12_token(payload, token_index) & mask;
            if state == 0 {
                let flag = start_flags[c];
                if flag == START_NONE {
                    token_index += 1;
                    continue;
                }
                if flag >= START_HIT {
                    return Some(token_index);
                }
            }
            Self::step(nfa_masks[c], &mut state, &mut hit);
            if hit != 0 {
                return Some(token_index);
            }
            token_index += 1;
        }
        None
    }
}

impl SymbolTable {
    /// Reset `buffer` to one `Verdict::Reject` per table slot and return it for a builder to fill.
    fn reset_verdicts<'v>(&self, buffer: &'v mut Vec<Verdict>) -> &'v mut [Verdict] {
        buffer.clear();
        buffer.resize(self.table_capacity(), Verdict::Reject);
        buffer
    }

    /// True iff every active symbol (`0..self.symbol_count`) has [`Verdict::Reject`].
    #[inline]
    #[must_use]
    pub(crate) fn all_verdicts_rejected(&self, verdicts: &[Verdict]) -> bool {
        verdicts[..usize::from(self.symbol_count)]
            .iter()
            .all(|&verdict| verdict == Verdict::Reject)
    }

    /// Phrase `symbol_index` as a big-endian `u128`: its bytes from the top, then the table
    /// entry's padding (callers mask to the phrase length), and its length (`1..=16`).
    #[inline(always)]
    fn phrase_be(&self, symbol_index: usize) -> (u128, usize) {
        (
            u128::from_be_bytes(self.table16[symbol_index]),
            usize::from(self.lens_pad[symbol_index]),
        )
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
        let verdicts = self.reset_verdicts(buffer);
        let target_head = head_be(target);
        for (symbol_index, slot) in verdicts
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count))
        {
            let (phrase, phrase_len) = self.phrase_be(symbol_index);
            let is_prefix = phrase_len <= target.len()
                && (phrase ^ target_head) & high_bytes_mask(phrase_len) == 0;
            *slot = if !is_prefix {
                Verdict::Reject
            } else if phrase_len == target.len() {
                Verdict::Accept
            } else {
                Verdict::Undecided
            };
        }
        verdicts
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) ASCII case-insensitive equality.
    #[must_use]
    pub(crate) fn build_eq_ignore_ascii_case_verdicts<'v>(
        &self,
        target: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        let verdicts = self.reset_verdicts(buffer);
        for (symbol_index, slot) in verdicts
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count))
        {
            let phrase = self.phrase(symbol_index);
            *slot = if phrase.len() > target.len()
                || !ascii_eq_ignore_case(phrase, &target[..phrase.len()])
            {
                Verdict::Reject
            } else if phrase.len() == target.len() {
                Verdict::Accept
            } else {
                Verdict::Undecided
            };
        }
        verdicts
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_starts_with(prefix)`.
    #[must_use]
    pub(crate) fn build_prefix_verdicts<'v>(
        &self,
        prefix: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        let verdicts = self.reset_verdicts(buffer);
        let prefix_head = head_be(prefix);
        for (symbol_index, slot) in verdicts
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count))
        {
            let (phrase, phrase_len) = self.phrase_be(symbol_index);
            let check_len = phrase_len.min(prefix.len());
            *slot = if (phrase ^ prefix_head) & high_bytes_mask(check_len) != 0 {
                Verdict::Reject
            } else if phrase_len >= prefix.len() {
                Verdict::Accept
            } else {
                Verdict::Undecided
            };
        }
        verdicts
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) ASCII case-insensitive prefix.
    #[must_use]
    pub(crate) fn build_prefix_ignore_ascii_case_verdicts<'v>(
        &self,
        prefix: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        let verdicts = self.reset_verdicts(buffer);
        for (symbol_index, slot) in verdicts
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count))
        {
            let phrase = self.phrase(symbol_index);
            let check_len = phrase.len().min(prefix.len());
            *slot = if !ascii_eq_ignore_case(&phrase[..check_len], &prefix[..check_len]) {
                Verdict::Reject
            } else if phrase.len() >= prefix.len() {
                Verdict::Accept
            } else {
                Verdict::Undecided
            };
        }
        verdicts
    }

    /// Build per-symbol last-token [`Verdict`] table for O(1) `filter_ends_with(suffix)`.
    #[must_use]
    pub(crate) fn build_suffix_verdicts<'v>(
        &self,
        suffix: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        let verdicts = self.reset_verdicts(buffer);
        let suffix_tail = tail_be(suffix);
        for (symbol_index, slot) in verdicts
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count))
        {
            let (phrase, phrase_len) = self.phrase_be(symbol_index);
            // Right-align the phrase: a phrase is never empty, so the shift is below 128.
            let phrase_tail = phrase >> (8 * (PHRASE_BYTES - phrase_len));
            let check_len = phrase_len.min(suffix.len());
            *slot = if (phrase_tail ^ suffix_tail) & low_bytes_mask(check_len) != 0 {
                Verdict::Reject
            } else if phrase_len >= suffix.len() {
                Verdict::Accept
            } else {
                Verdict::Undecided
            };
        }
        verdicts
    }

    /// Build per-symbol last-token [`Verdict`] table for O(1) ASCII case-insensitive suffix.
    #[must_use]
    pub(crate) fn build_suffix_ignore_ascii_case_verdicts<'v>(
        &self,
        suffix: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        let verdicts = self.reset_verdicts(buffer);
        for (symbol_index, slot) in verdicts
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count))
        {
            let phrase = self.phrase(symbol_index);
            let check_len = phrase.len().min(suffix.len());
            *slot = if !ascii_eq_ignore_case(
                &phrase[phrase.len() - check_len..],
                &suffix[suffix.len() - check_len..],
            ) {
                Verdict::Reject
            } else if phrase.len() >= suffix.len() {
                Verdict::Accept
            } else {
                Verdict::Undecided
            };
        }
        verdicts
    }

    /// Shared `u128` big-endian SWAR range verdict builder for `lt`, `le`, `gt`, and `ge`.
    ///
    /// Big-endian `u128` numeric order is identical to unsigned byte lexicographic order; when
    /// `bound.len() > 16`, `check_len == phrase_len <= 16` so `bound_head` holds all `check_len`
    /// bytes and the `Ordering::Equal` tie-breaker compares `phrase_len` against full `bound.len()`.
    #[inline(always)]
    fn build_range_verdicts_be<'v>(
        &self,
        bound: &[u8],
        buffer: &'v mut Vec<Verdict>,
        classify: impl Fn(Ordering, usize, usize) -> Verdict,
    ) -> &'v [Verdict] {
        let verdicts = self.reset_verdicts(buffer);
        let bound_head = head_be(bound);
        let bound_len = bound.len();
        for (symbol_index, slot) in verdicts
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count))
        {
            let (phrase, phrase_len) = self.phrase_be(symbol_index);
            let mask = high_bytes_mask(phrase_len.min(bound_len));
            let order = (phrase & mask).cmp(&(bound_head & mask));
            *slot = classify(order, phrase_len, bound_len);
        }
        verdicts
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_lt(bound)`.
    #[must_use]
    pub(crate) fn build_lt_verdicts<'v>(
        &self,
        bound: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        self.build_range_verdicts_be(bound, buffer, |order, phrase_len, bound_len| match order {
            Ordering::Less => Verdict::Accept,
            Ordering::Greater => Verdict::Reject,
            Ordering::Equal => {
                if phrase_len < bound_len {
                    Verdict::Undecided
                } else {
                    Verdict::Reject
                }
            }
        })
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_le(bound)`.
    #[must_use]
    pub(crate) fn build_le_verdicts<'v>(
        &self,
        bound: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        self.build_range_verdicts_be(bound, buffer, |order, phrase_len, bound_len| match order {
            Ordering::Less => Verdict::Accept,
            Ordering::Greater => Verdict::Reject,
            Ordering::Equal => {
                if phrase_len > bound_len {
                    Verdict::Reject
                } else {
                    // Even when `phrase_len == bound_len`, subsequent tokens would make the row
                    // strictly greater than `bound`, so check row/remaining tokens.
                    Verdict::Undecided
                }
            }
        })
    }

    /// Intersect an existing lower-bound [`Verdict`] table in place with an upper bound
    /// (`<= bound` when `inclusive`, `< bound` otherwise), using big-endian `u128` SWAR compares.
    pub(crate) fn intersect_upper_verdicts(
        &self,
        bound: &[u8],
        inclusive: bool,
        verdicts: &mut [Verdict],
    ) {
        let bound_head = head_be(bound);
        let bound_len = bound.len();
        for (symbol_index, slot) in verdicts
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count))
        {
            if *slot == Verdict::Reject {
                continue;
            }
            let (phrase, phrase_len) = self.phrase_be(symbol_index);
            let mask = high_bytes_mask(phrase_len.min(bound_len));
            let upper_verdict = match (phrase & mask).cmp(&(bound_head & mask)) {
                Ordering::Less => Verdict::Accept,
                Ordering::Greater => Verdict::Reject,
                Ordering::Equal if phrase_len > bound_len => Verdict::Reject,
                Ordering::Equal if phrase_len == bound_len && !inclusive => Verdict::Reject,
                Ordering::Equal => Verdict::Undecided,
            };
            *slot = match (*slot, upper_verdict) {
                (_, Verdict::Reject) => Verdict::Reject,
                (Verdict::Accept, Verdict::Accept) => Verdict::Accept,
                _ => Verdict::Undecided,
            };
        }
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_gt(bound)`.
    #[must_use]
    pub(crate) fn build_gt_verdicts<'v>(
        &self,
        bound: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        self.build_range_verdicts_be(bound, buffer, |order, phrase_len, bound_len| match order {
            Ordering::Greater => Verdict::Accept,
            Ordering::Less => Verdict::Reject,
            Ordering::Equal => {
                if phrase_len > bound_len {
                    Verdict::Accept
                } else {
                    Verdict::Undecided
                }
            }
        })
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_ge(bound)`.
    #[must_use]
    pub(crate) fn build_ge_verdicts<'v>(
        &self,
        bound: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        self.build_range_verdicts_be(bound, buffer, |order, phrase_len, bound_len| match order {
            Ordering::Greater => Verdict::Accept,
            Ordering::Less => Verdict::Reject,
            Ordering::Equal => {
                if phrase_len >= bound_len {
                    Verdict::Accept
                } else {
                    Verdict::Undecided
                }
            }
        })
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_in(targets)` rejection.
    ///
    /// Returns `Reject` if `phrase` is not a prefix of any target in `targets`, otherwise
    /// `Undecided` (safe fast rejection for multi-target `IN` lists). `heads` holds the targets'
    /// first 16 bytes, sorted so each symbol binary-searches them instead of comparing every
    /// target (`O(S log T)` per block instead of `O(S * T)`).
    #[must_use]
    pub(crate) fn build_in_verdicts<'v>(
        &self,
        heads: &NeedleHeads,
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        let verdicts = self.reset_verdicts(buffer);
        let heads = &*heads.0;
        for (symbol_index, slot) in verdicts
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count))
        {
            let (phrase, phrase_len) = self.phrase_be(symbol_index);
            let mask = high_bytes_mask(phrase_len);
            let phrase = phrase & mask;
            // Heads starting with the phrase's bytes form one sorted run that begins at the
            // first head `>= phrase`. A target shorter than the phrase can sit in that run only
            // through its zero padding, and each such length appears once after `dedup`, so the
            // scan passes at most 15 of them before it finds a long enough target or leaves.
            let run_start = heads.partition_point(|needle| needle.head < phrase);
            let is_prefix = heads[run_start..]
                .iter()
                .take_while(|needle| needle.head & mask == phrase)
                .any(|needle| usize::from(needle.len) >= phrase_len);
            if is_prefix {
                *slot = Verdict::Undecided;
            }
        }
        verdicts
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
        let ignore_ascii_case = case == CaseMatch::AsciiInsensitive;
        let needle_len = u64::try_from(needle.len()).expect("a slice length fits u64 on 64-bit");
        let capacity = self.table_capacity();
        nfa_masks.clear();
        nfa_masks.resize(capacity, 0);
        start_flags.clear();
        start_flags.resize(capacity, START_NONE);
        // The 32-bit NFA tracks at most the needle's last 16 bytes (`is_exact` is false beyond
        // that, and hits are verified on decoded rows); a shorter needle is used whole.
        let pattern = &needle[needle.len().saturating_sub(NFA_PATTERN_LEN_MAX)..];
        let pattern_len = pattern.len();
        let is_exact = needle.len() <= NFA_PATTERN_LEN_MAX;

        let mut char_mask = [0u32; 256];
        for (bit_offset, &byte) in pattern.iter().enumerate() {
            if ignore_ascii_case && byte.is_ascii_alphabetic() {
                char_mask[usize::from(byte.to_ascii_lowercase())] |= 1u32 << bit_offset;
                char_mask[usize::from(byte.to_ascii_uppercase())] |= 1u32 << bit_offset;
            } else {
                char_mask[usize::from(byte)] |= 1u32 << bit_offset;
            }
        }
        if pattern_len == 0 {
            return NfaFilter {
                nfa_masks,
                start_flags,
                char_mask,
                pattern_len: 0,
                state_mask: 0,
                is_exact: true,
                no_start_symbols: false,
                needle_len,
            };
        }
        let accept_bit = 1u32 << (pattern_len - 1);
        let state_mask = accept_bit - 1;

        let symbol_count = usize::from(self.symbol_count);
        let mut any_start_symbol = false;
        for symbol_index in 0..symbol_count {
            let (mask, start_flag) = build_symbol_nfa_entry(
                self.phrase(symbol_index),
                &char_mask,
                pattern_len,
                accept_bit,
                state_mask,
            );
            nfa_masks[symbol_index] = mask;
            start_flags[symbol_index] = start_flag;
            any_start_symbol |= start_flag != START_NONE;
        }

        NfaFilter {
            nfa_masks,
            start_flags,
            char_mask,
            pattern_len: narrow(pattern_len),
            state_mask,
            is_exact,
            no_start_symbols: !any_start_symbol,
            needle_len,
        }
    }
}

/// Bit-parallel `O(phrase.len())` construction of one symbol's packed NFA transition word and
/// `start_flags` class from `char_mask` (works identically for exact and ASCII case-insensitive
/// patterns, `1 <= pattern_len <= 16`, `1 <= phrase.len() <= 16`).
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
    // Bit `k` of `alive` stays 1 while `phrase[0..=byte_index]` matches `pattern[k+1..=k+1+byte_index]`.
    let mut alive = state_mask;
    let mut finish_mask = 0u32;
    for (byte_index, &byte) in phrase.iter().enumerate() {
        let cm = char_mask[usize::from(byte)];
        state_zero = ((state_zero << 1) | 1) & cm;
        hit_inside |= state_zero & accept_bit;
        if alive != 0 {
            // Phrases are at most 16 bytes, so `shift` is in `1..=16 < 32`.
            let shift = byte_index + 1;
            alive &= cm >> shift;
            finish_mask |= alive & (accept_bit >> shift);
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
        | (hit_bit << 56);
    let start_flag = if hit_inside != 0 {
        START_HIT
    } else if emit != 0 {
        START_EMIT
    } else {
        START_NONE
    };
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

#[inline(always)]
fn symbol_code_at(symbol_table: &SymbolTable, payload: &[u8], token_index: usize) -> usize {
    match symbol_table.width {
        SymbolWidth::U8 => usize::from(payload[token_index]),
        SymbolWidth::U12 => read_u12_token(payload, token_index),
    }
}

/// Which token of a row a verdict table judges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProbeToken {
    /// The row's first token (equality, prefix, and range verdicts).
    First,
    /// The row's last token (suffix verdicts).
    Last,
}

/// A per-symbol [`Verdict`] table paired with the row token it judges.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TokenVerdicts<'a> {
    verdicts: &'a [Verdict],
    probe: ProbeToken,
}

impl<'a> TokenVerdicts<'a> {
    /// Verdicts on each row's first token.
    #[inline(always)]
    pub(crate) const fn first(verdicts: &'a [Verdict]) -> Self {
        Self {
            verdicts,
            probe: ProbeToken::First,
        }
    }

    /// Verdicts on each row's last token.
    #[inline(always)]
    pub(crate) const fn last(verdicts: &'a [Verdict]) -> Self {
        Self {
            verdicts,
            probe: ProbeToken::Last,
        }
    }
}

/// Shared first-token (or last-token, per `token_verdicts`) verdict scanner for `Direct + Symbol`
/// filters, supporting active selection-mask pushdown and NULL exclusion. `check_undecided`
/// receives the row's token range.
#[inline(always)]
pub(crate) fn scan_symbol_verdicts(
    stream: SymbolStream<'_>,
    token_verdicts: TokenVerdicts<'_>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
    mut precheck: impl FnMut(usize) -> Option<bool>,
    mut check_undecided: impl FnMut(Range<usize>) -> bool,
) {
    let row_count = active_rows.row_count();
    if !active_rows.is_masked() {
        // Zero-overhead fast path for dense non-nullable full scans: a flat loop with sparse
        // `set_bit` avoids `ActiveRows::filter_into`'s per-word `bits` dependency chain and
        // unconditional stores (25–60% faster on low-selectivity `Direct + Symbol` filters).
        for row_id in 0..row_count {
            if scan_symbol_verdicts_row(
                stream,
                token_verdicts,
                row_id,
                &mut precheck,
                &mut check_undecided,
            ) {
                set_bit(output_bitmap, row_id);
            }
        }
        return;
    }

    let word_count = row_count.div_ceil(BITMAP_WORD_BITS);
    for (word_index, out_word) in output_bitmap.iter_mut().enumerate().take(word_count) {
        let mut active = active_rows.word(word_index);
        if active == 0 {
            continue;
        }
        let base_row = word_index * BITMAP_WORD_BITS;
        let mut bits = 0u64;
        while active != 0 {
            let bit = active.trailing_zeros() as usize;
            active &= active - 1;
            let row_id = base_row + bit;
            if scan_symbol_verdicts_row(
                stream,
                token_verdicts,
                row_id,
                &mut precheck,
                &mut check_undecided,
            ) {
                bits |= 1u64 << bit;
            }
        }
        *out_word = bits;
    }
}

/// One row of [`scan_symbol_verdicts`]: `precheck`, else the probe token's verdict, else
/// `check_undecided` on the row's tokens.
#[inline(always)]
fn scan_symbol_verdicts_row(
    stream: SymbolStream<'_>,
    token_verdicts: TokenVerdicts<'_>,
    row_id: usize,
    precheck: &mut impl FnMut(usize) -> Option<bool>,
    check_undecided: &mut impl FnMut(Range<usize>) -> bool,
) -> bool {
    let SymbolStream {
        symbol_table,
        token_offsets,
        payload,
    } = stream;
    let TokenVerdicts { verdicts, probe } = token_verdicts;
    if let Some(decided) = precheck(row_id) {
        return decided;
    }
    let token_start = token_offsets[row_id] as usize;
    let token_end = token_offsets[row_id + 1] as usize;
    assert!(
        token_start < token_end,
        "precheck decides empty rows, so a scanned row has a token to probe"
    );
    let probe_index = match probe {
        ProbeToken::First => token_start,
        ProbeToken::Last => token_end - 1,
    };
    match verdicts[symbol_code_at(symbol_table, payload, probe_index)] {
        Verdict::Reject => false,
        Verdict::Accept => true,
        Verdict::Undecided => check_undecided(token_start..token_end),
    }
}

/// The phrase of the token at `*token_index`, advancing `*token_index` past it.
#[inline(always)]
fn next_phrase<'a>(
    symbol_table: &'a SymbolTable,
    payload: &[u8],
    token_index: &mut usize,
) -> &'a [u8] {
    let phrase = symbol_table.phrase(symbol_code_at(symbol_table, payload, *token_index));
    *token_index += 1;
    phrase
}

/// Exact decoded-byte equality between two compressed `Symbol` token ranges `left` and `right`.
///
/// Fast-skips identical aligned tokens without dictionary lookups (preserving word-wise speed on
/// canonically encoded rows) and resolves differing tokens by comparing decoded phrase slices
/// without allocating, ensuring exactness even on non-greedy or adversarially crafted wires.
#[inline]
pub(crate) fn symbol_streams_eq(
    symbol_table: &SymbolTable,
    payload: &[u8],
    left_tokens: Range<usize>,
    right_tokens: Range<usize>,
) -> bool {
    symbol_streams_cmp(symbol_table, payload, left_tokens, right_tokens) == Ordering::Equal
}

/// Compressed-domain lexicographic comparison of two `Symbol` token ranges without decoding either
/// full row, fast-skipping identical aligned tokens and resolving non-canonical tokenizations
/// byte-by-byte across phrase boundaries.
pub(crate) fn symbol_streams_cmp(
    symbol_table: &SymbolTable,
    payload: &[u8],
    Range {
        start: mut left_position,
        end: left_end,
    }: Range<usize>,
    Range {
        start: mut right_position,
        end: right_end,
    }: Range<usize>,
) -> Ordering {
    let mut left_phrase: &[u8] = &[];
    let mut right_phrase: &[u8] = &[];
    loop {
        match (left_phrase.is_empty(), right_phrase.is_empty()) {
            (true, true) => {
                match symbol_table.width {
                    SymbolWidth::U8 => {
                        let skip = lcp_len(
                            &payload[left_position..left_end],
                            &payload[right_position..right_end],
                        );
                        left_position += skip;
                        right_position += skip;
                    }
                    SymbolWidth::U12 => {
                        while left_position < left_end && right_position < right_end {
                            let left_code = read_u12_token(payload, left_position);
                            let right_code = read_u12_token(payload, right_position);
                            if left_code != right_code {
                                left_phrase = symbol_table.phrase(left_code);
                                right_phrase = symbol_table.phrase(right_code);
                                left_position += 1;
                                right_position += 1;
                                break;
                            }
                            left_position += 1;
                            right_position += 1;
                        }
                    }
                }
                if left_phrase.is_empty() && right_phrase.is_empty() {
                    if left_position == left_end || right_position == right_end {
                        return (left_position != left_end).cmp(&(right_position != right_end));
                    }
                    left_phrase = next_phrase(symbol_table, payload, &mut left_position);
                    right_phrase = next_phrase(symbol_table, payload, &mut right_position);
                }
            }
            (true, false) => {
                if left_position == left_end {
                    return Ordering::Less;
                }
                left_phrase = next_phrase(symbol_table, payload, &mut left_position);
            }
            (false, true) => {
                if right_position == right_end {
                    return Ordering::Greater;
                }
                right_phrase = next_phrase(symbol_table, payload, &mut right_position);
            }
            // Both phrases have bytes left: compare them below.
            (false, false) => {}
        }
        let common_len = left_phrase.len().min(right_phrase.len());
        // Each iteration must consume phrase bytes, or the loop would never end.
        assert!(
            common_len > 0,
            "SymbolTable construction and wire validation reject zero-length phrases"
        );
        let order = left_phrase[..common_len].cmp(&right_phrase[..common_len]);
        if order != Ordering::Equal {
            return order;
        }
        left_phrase = &left_phrase[common_len..];
        right_phrase = &right_phrase[common_len..];
    }
}

/// Monomorphized compressed-token NFA scanner that hoists `SymbolWidth` and `U12` capacity-tier
/// dispatch once per block instead of once per row.
pub(crate) trait NfaRowScanner {
    fn is_exact(&self) -> bool;
    fn needle_len(&self) -> usize;
    /// Monotonic super-block scan starting from `state = 0`, returning the first token index where
    /// a hit occurred (`None` if no token in `tokens` can produce a match).
    fn scan_super(&self, payload: &[u8], tokens: Range<usize>) -> Option<usize>;
    fn scan_row(&self, payload: &[u8], tokens: Range<usize>, initial_state: u32) -> bool;
}

/// Visitor invoked with a statically monomorphized [`NfaRowScanner`] by [`dispatch_nfa_scanner`].
pub(crate) trait NfaScanAction {
    fn run<S: NfaRowScanner>(self, scanner: S);
}

struct EmptyNfaScanner<'a>(&'a NfaFilter<'a>);

impl NfaRowScanner for EmptyNfaScanner<'_> {
    #[inline(always)]
    fn is_exact(&self) -> bool {
        self.0.is_exact()
    }

    #[inline(always)]
    fn needle_len(&self) -> usize {
        self.0.needle_len()
    }

    #[inline(always)]
    fn scan_super(&self, _payload: &[u8], tokens: Range<usize>) -> Option<usize> {
        (self.0.pattern_len == 0).then_some(tokens.start)
    }

    #[inline(always)]
    fn scan_row(&self, _payload: &[u8], _tokens: Range<usize>, _initial_state: u32) -> bool {
        self.0.pattern_len == 0
    }
}

struct U8NfaScanner<'a>(&'a NfaFilter<'a>);

impl NfaRowScanner for U8NfaScanner<'_> {
    #[inline(always)]
    fn is_exact(&self) -> bool {
        self.0.is_exact()
    }

    #[inline(always)]
    fn needle_len(&self) -> usize {
        self.0.needle_len()
    }

    #[inline(always)]
    fn scan_super(&self, payload: &[u8], tokens: Range<usize>) -> Option<usize> {
        let start = tokens.start;
        self.0
            .scan_u8_find(&payload[tokens], 0)
            .map(|rel| start + rel)
    }

    #[inline(always)]
    fn scan_row(&self, payload: &[u8], tokens: Range<usize>, initial_state: u32) -> bool {
        self.0
            .scan_u8_find(&payload[tokens], initial_state)
            .is_some()
    }
}

struct U12NfaScanner<'a, const N: usize>(&'a NfaFilter<'a>);

impl<const N: usize> NfaRowScanner for U12NfaScanner<'_, N> {
    #[inline(always)]
    fn is_exact(&self) -> bool {
        self.0.is_exact()
    }

    #[inline(always)]
    fn needle_len(&self) -> usize {
        self.0.needle_len()
    }

    #[inline(always)]
    fn scan_super(&self, payload: &[u8], tokens: Range<usize>) -> Option<usize> {
        self.0.scan_u12_tier_find::<N>(payload, tokens, 0)
    }

    #[inline(always)]
    fn scan_row(&self, payload: &[u8], tokens: Range<usize>, initial_state: u32) -> bool {
        self.0
            .scan_u12_tier_find::<N>(payload, tokens, initial_state)
            .is_some()
    }
}

/// Dispatch `action` once per block with a monomorphized [`NfaRowScanner`] matching `width` and
/// `filter`'s table capacity tier.
#[inline(always)]
pub(crate) fn dispatch_nfa_scanner(
    width: SymbolWidth,
    filter: &NfaFilter<'_>,
    action: impl NfaScanAction,
) {
    if filter.nfa_masks.is_empty() {
        action.run(EmptyNfaScanner(filter));
        return;
    }
    match width {
        SymbolWidth::U8 => action.run(U8NfaScanner(filter)),
        SymbolWidth::U12 => dispatch_u12_tier!(
            filter.nfa_masks.len(),
            N => action.run(U12NfaScanner::<N>(filter))
        ),
    }
}

/// Shared 64-row super-block NFA `CONTAINS` driver parameterized by `(scanner, verify_decoded)`.
#[inline(always)]
fn filter_contains_direct_symbol_with<S: NfaRowScanner>(
    stream: SymbolStream<'_>,
    row_out_offsets: &[u32],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
    scanner: S,
    mut verify_decoded: impl FnMut(&[u8]) -> bool,
) {
    if scanner.is_exact() {
        filter_contains_direct_symbol_loop(
            stream,
            row_out_offsets,
            active_rows,
            output_bitmap,
            scanner,
            |_, _| true,
        );
    } else {
        let SymbolStream {
            symbol_table,
            payload,
            ..
        } = stream;
        with_query_scratch(
            |scratch| &scratch.row,
            |row_buffer| {
                filter_contains_direct_symbol_loop(
                    stream,
                    row_out_offsets,
                    active_rows,
                    output_bitmap,
                    scanner,
                    |row_len, tokens| {
                        // Cannot overflow: `row_len` is a `u32` difference (`config.rs` const
                        // assert).
                        let required = row_len + DECODE_BUFFER_PADDING as usize;
                        if row_buffer.len() < required {
                            row_buffer.resize(required, 0);
                        }
                        let decoded_len = symbol_table
                            .decode_random_access_tokens::<false>(payload, tokens, row_buffer);
                        verify_decoded(&row_buffer[..decoded_len])
                    },
                );
            },
        );
    }
}

#[inline(always)]
fn filter_contains_direct_symbol_loop<S: NfaRowScanner>(
    stream: SymbolStream<'_>,
    row_out_offsets: &[u32],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
    scanner: S,
    mut confirm_hit: impl FnMut(usize, Range<usize>) -> bool,
) {
    let SymbolStream {
        token_offsets,
        payload,
        ..
    } = stream;
    let needle_len = scanner.needle_len();
    let row_count = active_rows.row_count();
    let word_count = row_count.div_ceil(BITMAP_WORD_BITS);
    for (group_index, out_word) in output_bitmap.iter_mut().enumerate().take(word_count) {
        let mut active = active_rows.word(group_index);
        if active == 0 {
            continue;
        }
        let group_start = group_index * BITMAP_WORD_BITS;
        let mut first_hit_token = 0usize;
        // On sparse selection masks (<= 4 active rows in the 64-row group), scanning only the
        // active rows avoids touching all 64 rows' tokens in `scan_super`.
        if active.count_ones() > 4 {
            let group_end = (group_start + BITMAP_WORD_BITS).min(row_count);
            let (group_token_start, group_token_end) = (
                token_offsets[group_start] as usize,
                token_offsets[group_end] as usize,
            );
            if group_token_start == group_token_end {
                continue;
            }
            let Some(hit_token) = scanner.scan_super(payload, group_token_start..group_token_end)
            else {
                continue;
            };
            first_hit_token = hit_token;
        }
        let mut bits = 0u64;
        while active != 0 {
            let bit = active.trailing_zeros() as usize;
            active &= active - 1;
            let row_id = group_start + bit;
            let row_len = (row_out_offsets[row_id + 1] - row_out_offsets[row_id]) as usize;
            if row_len < needle_len {
                continue;
            }
            let (token_start, token_end) = (
                token_offsets[row_id] as usize,
                token_offsets[row_id + 1] as usize,
            );
            // Monotonicity: `scan_super` saw no hit before `first_hit_token` with state >= 0,
            // so any row ending at or before `first_hit_token` cannot match.
            if token_end <= first_hit_token {
                continue;
            }
            if scanner.scan_row(payload, token_start..token_end, 0)
                && confirm_hit(row_len, token_start..token_end)
            {
                bits |= 1u64 << bit;
            }
        }
        *out_word = bits;
    }
}

struct DirectSymbolNfaAction<'a, F> {
    stream: SymbolStream<'a>,
    row_out_offsets: &'a [u32],
    active_rows: ActiveRows<'a>,
    output_bitmap: &'a mut [u64],
    verify_decoded: F,
}

impl<F: FnMut(&[u8]) -> bool> NfaScanAction for DirectSymbolNfaAction<'_, F> {
    #[inline(always)]
    fn run<S: NfaRowScanner>(self, scanner: S) {
        filter_contains_direct_symbol_with(
            self.stream,
            self.row_out_offsets,
            self.active_rows,
            self.output_bitmap,
            scanner,
            self.verify_decoded,
        );
    }
}

#[inline(always)]
fn filter_contains_direct_symbol_dispatch(
    stream: SymbolStream<'_>,
    filter: &NfaFilter<'_>,
    row_out_offsets: &[u32],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
    verify_decoded: impl FnMut(&[u8]) -> bool,
) {
    dispatch_nfa_scanner(
        stream.symbol_table.width,
        filter,
        DirectSymbolNfaAction {
            stream,
            row_out_offsets,
            active_rows,
            output_bitmap,
            verify_decoded,
        },
    );
}

/// Vectorized `Direct + Symbol` `CONTAINS(needle)` filter with 64-row super-block NFA fast-skip.
pub(crate) fn filter_contains_direct_symbol(
    stream: SymbolStream<'_>,
    filter: &NfaFilter<'_>,
    row_out_offsets: &[u32],
    needle: PreparedNeedle<'_>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    assert_eq!(
        filter.needle_len(),
        needle.as_ref().len(),
        "callers build `filter` from `needle`"
    );
    filter_contains_direct_symbol_dispatch(
        stream,
        filter,
        row_out_offsets,
        active_rows,
        output_bitmap,
        |row| needle.contains(row),
    );
}

/// Vectorized `Direct + Symbol` ASCII case-insensitive `CONTAINS(needle)` filter.
pub(crate) fn filter_contains_direct_symbol_ignore_ascii_case(
    stream: SymbolStream<'_>,
    filter: &NfaFilter<'_>,
    row_out_offsets: &[u32],
    needle: PreparedAsciiCiNeedle<'_>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    assert_eq!(
        filter.needle_len(),
        needle.as_ref().len(),
        "callers build `filter` from `needle`"
    );
    filter_contains_direct_symbol_dispatch(
        stream,
        filter,
        row_out_offsets,
        active_rows,
        output_bitmap,
        |row| needle.contains(row),
    );
}

/// Iterate over decoded phrase slices in a `Symbol` token range `tokens` (`U8` or continuous
/// `U12`) with zero allocations and early exit via `ControlFlow`.
#[inline(always)]
fn try_for_each_symbol_phrase<T>(
    symbol_table: &SymbolTable,
    payload: &[u8],
    tokens: Range<usize>,
    mut visitor: impl FnMut(&[u8]) -> ControlFlow<T>,
) -> ControlFlow<T> {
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
    match symbol_table.width {
        SymbolWidth::U8 => {
            for &code in payload[tokens].iter().rev() {
                visitor(symbol_table.phrase(usize::from(code)))?;
            }
        }
        SymbolWidth::U12 => {
            let Range {
                start: token_start,
                end: mut token_index,
            } = tokens;
            while token_index > token_start {
                token_index -= 1;
                visitor(symbol_table.phrase(read_u12_token(payload, token_index)))?;
            }
        }
    }
    ControlFlow::Continue(())
}

#[inline(always)]
fn slices_eq<const IGNORE_ASCII_CASE: bool>(left: &[u8], right: &[u8]) -> bool {
    if IGNORE_ASCII_CASE {
        ascii_eq_ignore_case(left, right)
    } else {
        left == right
    }
}

#[inline]
fn symbol_early_exit_eq_inner<const IGNORE_ASCII_CASE: bool>(
    symbol_table: &SymbolTable,
    payload: &[u8],
    tokens: Range<usize>,
    target: &[u8],
) -> bool {
    let mut target_position = 0usize;
    match try_for_each_symbol_phrase(symbol_table, payload, tokens, |phrase| {
        let len = phrase.len();
        if target_position + len > target.len()
            || !slices_eq::<IGNORE_ASCII_CASE>(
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

/// Early-exit equality check over a compressed `Symbol` token range `tokens`.
#[inline]
pub(crate) fn symbol_early_exit_eq(
    symbol_table: &SymbolTable,
    payload: &[u8],
    tokens: Range<usize>,
    target: &[u8],
) -> bool {
    symbol_early_exit_eq_inner::<false>(symbol_table, payload, tokens, target)
}

/// Early-exit ASCII case-insensitive equality check over a compressed `Symbol` token range
/// `tokens`.
#[inline]
pub(crate) fn symbol_early_exit_eq_ignore_ascii_case(
    symbol_table: &SymbolTable,
    payload: &[u8],
    tokens: Range<usize>,
    target: &[u8],
) -> bool {
    symbol_early_exit_eq_inner::<true>(symbol_table, payload, tokens, target)
}

#[inline]
fn symbol_early_exit_starts_with_inner<const IGNORE_ASCII_CASE: bool>(
    symbol_table: &SymbolTable,
    payload: &[u8],
    tokens: Range<usize>,
    prefix: &[u8],
) -> bool {
    let mut prefix_position = 0usize;
    match try_for_each_symbol_phrase(symbol_table, payload, tokens, |phrase| {
        let check = phrase.len().min(prefix.len() - prefix_position);
        if !slices_eq::<IGNORE_ASCII_CASE>(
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

/// Early-exit prefix check over a compressed `Symbol` token range `tokens`.
#[inline]
pub(crate) fn symbol_early_exit_starts_with(
    symbol_table: &SymbolTable,
    payload: &[u8],
    tokens: Range<usize>,
    prefix: &[u8],
) -> bool {
    symbol_early_exit_starts_with_inner::<false>(symbol_table, payload, tokens, prefix)
}

/// Early-exit ASCII case-insensitive prefix check over a compressed `Symbol` token range
/// `tokens`.
#[inline]
pub(crate) fn symbol_early_exit_starts_with_ignore_ascii_case(
    symbol_table: &SymbolTable,
    payload: &[u8],
    tokens: Range<usize>,
    prefix: &[u8],
) -> bool {
    symbol_early_exit_starts_with_inner::<true>(symbol_table, payload, tokens, prefix)
}

#[inline]
fn symbol_early_exit_ends_with_inner<const IGNORE_ASCII_CASE: bool>(
    symbol_table: &SymbolTable,
    payload: &[u8],
    tokens: Range<usize>,
    suffix: &[u8],
) -> bool {
    let mut remaining = suffix.len();
    if remaining == 0 {
        return true;
    }
    match try_for_each_symbol_phrase_reverse(symbol_table, payload, tokens, |phrase| {
        let check = phrase.len().min(remaining);
        if !slices_eq::<IGNORE_ASCII_CASE>(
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

/// Early-exit backward suffix check over a compressed `Symbol` token range `tokens`.
#[inline]
pub(crate) fn symbol_early_exit_ends_with(
    symbol_table: &SymbolTable,
    payload: &[u8],
    tokens: Range<usize>,
    suffix: &[u8],
) -> bool {
    symbol_early_exit_ends_with_inner::<false>(symbol_table, payload, tokens, suffix)
}

/// Early-exit backward ASCII case-insensitive suffix check over token range `tokens`.
#[inline]
pub(crate) fn symbol_early_exit_ends_with_ignore_ascii_case(
    symbol_table: &SymbolTable,
    payload: &[u8],
    tokens: Range<usize>,
    suffix: &[u8],
) -> bool {
    symbol_early_exit_ends_with_inner::<true>(symbol_table, payload, tokens, suffix)
}

/// Early-exit lexicographic comparison over a compressed `Symbol` token range
/// `tokens`.
#[inline]
pub(crate) fn symbol_early_exit_compare(
    symbol_table: &SymbolTable,
    payload: &[u8],
    tokens: Range<usize>,
    bound: &[u8],
) -> Ordering {
    let mut bound_position = 0usize;
    match try_for_each_symbol_phrase(symbol_table, payload, tokens, |phrase| {
        let remaining = bound.len() - bound_position;
        let check = phrase.len().min(remaining);
        let ordering = phrase[..check].cmp(&bound[bound_position..bound_position + check]);
        if ordering != Ordering::Equal {
            return ControlFlow::Break(ordering);
        }
        bound_position += check;
        if phrase.len() > remaining {
            return ControlFlow::Break(Ordering::Greater);
        }
        ControlFlow::Continue(())
    }) {
        ControlFlow::Break(ordering) => ordering,
        ControlFlow::Continue(()) => bound_position.cmp(&bound.len()),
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
            let heads = NeedleHeads::new(&in_refs);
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
                    table.build_in_verdicts(&heads, &mut buffer)[index],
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
                let bit = (mask[usize::from(byte >> 6)] & (1u64 << (byte & 63))) != 0;
                prop_assert_eq!(bit, present[usize::from(byte)]);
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
        assert_eq!(*empty.present_bytes(), [0; 4]);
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
                ascii_eq_ignore_case(left, right)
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
        let mask = u64::from(emit)
            | (u64::from(cont_mask) << 16)
            | (u64::from(finish_mask) << 32)
            | (u64::from(shift) << 48)
            | (hit_inside << 56);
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
        /// phrases (`1..=16` bytes), and `eval_tail_state` agrees with full Shift-And.
        #[test]
        fn nfa_entry_builder_and_tail_state_match_reference(
            phrases in prop::collection::vec(
                prop::collection::vec(prop::sample::select(vec![b'a', b'A', b'b', b'B', b'c', b'0']), 1..17),
                1..24,
            ),
            pattern in prop::collection::vec(prop::sample::select(vec![b'a', b'A', b'b', b'B', b'c']), 1..17),
            prefix in prop::collection::vec(prop::sample::select(vec![b'a', b'A', b'b', b'B', b'c', b'z']), 0..24),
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
                    prop_assert_eq!(nfa.start_flags[index], expected_start);
                }
                // Verify `eval_tail_state` (including its last-byte shortcut) against full scan.
                let mut ref_state = 0u32;
                for &byte in &prefix {
                    ref_state = ((ref_state << 1) | 1) & nfa.char_mask[usize::from(byte)];
                }
                prop_assert_eq!(nfa.eval_tail_state(&prefix), ref_state & nfa.state_mask);
            }
        }
    }
}
