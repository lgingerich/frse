//! Compressed-domain query primitives for `SymbolTable` (`U8` and continuous `U12`): first-token
//! verdicts, early-exit token equality/prefix/suffix/range/case-insensitive comparisons, and the
//! homomorphic Shift-And NFA ([`NfaFilter`]) for exact `CONTAINS(needle)`.
//!
//! The `& (N - 1)` code masks here follow the trust requirement in `decode.rs`: they elide bounds
//! checks and are only correct on validated streams (every code `< symbol_count`).

use std::cmp::Ordering;
use std::ops::{ControlFlow, Range};

use super::decode::{read_u12_token, unpack_u12_pair};
use super::{SymbolTable, SymbolWidth, u12_byte_offset};
use crate::util::bytes::ascii_lower_word;
use crate::util::{narrow, u64_to_usize};

/// Three-way first-token verdict for O(1) compressed-domain equality, prefix, and range filtering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Verdict {
    Reject = 0,
    Accept = 1,
    Undecided = 2,
}

/// Five-way first-token verdict for two-sided `BETWEEN` queries on `Direct + Symbol` pages so
/// boundary rows only compare against the bound(s) left undecided by token 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum BetweenVerdict {
    Reject = 0,
    Accept = 1,
    CheckLower = 2,
    CheckUpper = 3,
    CheckBoth = 4,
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
    /// Per-byte bitmask of matching positions in the tracked `<= 16`-byte pattern (used by
    /// [`Self::eval_tail_state`] for `const_prefix` boundary crossings).
    char_mask: [u32; 256],
    /// Mask of non-accepting active suffix bits (`(1 << (pattern_len - 1)) - 1`).
    state_mask: u32,
    /// Bytes of the tracked pattern: the needle's last `<= 16` bytes.
    pattern_len: u8,
    /// True when no symbol in the table can start or contain the pattern (`emit == 0 && hit == 0`
    /// for every symbol), so any scan starting at `state == 0` is guaranteed to return `None`.
    no_start_symbols: bool,
}

impl NfaFilter<'_> {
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
        *hit |= ((transition >> 56) as u32) | (*state & ((transition >> 32) as u32) & 0xFFFF);
        // The result keeps 16 state bits, so only the low 16 bits of each field matter.
        *state = (((*state << ((transition >> 48) & 15)) & (((transition >> 16) & 0xFFFF) as u32))
            | ((transition & 0xFFFF) as u32))
            & 0xFFFF;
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

    /// Fast-skipping `U8` NFA scan returning the offset (relative to `compressed`) of the first
    /// chunk/token where a match occurs, or `None` if no match occurs.
    #[inline(always)]
    #[must_use]
    fn scan_u8_find(&self, compressed: &[u8], mut state: u32) -> Option<usize> {
        if self.pattern_len == 0 {
            return Some(0);
        }
        if compressed.is_empty() || self.nfa_masks.is_empty() {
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
        let mut hit = 0u32;
        let mut offset = 0usize;
        let (chunks8, remainder8) = compressed.as_chunks::<8>();
        for chunk in chunks8 {
            let codes = chunk.map(usize::from);
            if Self::step_codes(nfa_masks, start_flags, codes, &mut state, &mut hit) {
                return Some(offset);
            }
            offset += 8;
        }
        let (chunks4, tail) = remainder8.as_chunks::<4>();
        for chunk in chunks4 {
            let codes = chunk.map(usize::from);
            if Self::step_codes(nfa_masks, start_flags, codes, &mut state, &mut hit) {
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
        if self.pattern_len == 0 {
            return Some(token_index);
        }
        if token_index >= token_end {
            return None;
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
            let codes = [
                u64_to_usize(word) & mask,
                u64_to_usize(word >> 12) & mask,
                u64_to_usize(word >> 24) & mask,
                u64_to_usize(word >> 36) & mask,
            ];
            let chunk_start = token_index;
            byte_offset += 6;
            token_index += 4;
            if Self::step_codes(nfa_masks, start_flags, codes, &mut state, &mut hit) {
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
            byte_offset += 3;
            token_index += 2;
            if Self::step_codes(nfa_masks, start_flags, codes, &mut state, &mut hit) {
                return Some(chunk_start);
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
                self.scan_u12_tier_find::<N>(payload, tokens, init_state)
            }),
        }
    }

    /// Advance the Shift-And NFA byte-by-byte across leading tokens of `tokens` until at least
    /// `target_pos` bytes (starting from `start_pos`) have been recorded into `state_at`, updating
    /// `*match_end` with the earliest 1-based match end position `<= target_pos`.
    ///
    /// Returns `(next_token_idx, state_after_consumed_tokens, matched_during_consumed_tokens)`.
    #[inline]
    #[must_use]
    pub(crate) fn step_tokens_prefix(
        &self,
        symbol_table: &SymbolTable,
        payload: &[u8],
        tokens: Range<usize>,
        (start_pos, target_pos): (usize, usize),
        (mut state, state_at, match_end): (u32, &mut [u32], &mut usize),
    ) -> (usize, u32, bool) {
        let accept_bit = 1u32 << (self.pattern_len - 1);
        let mut pos = start_pos;
        let mut tok_idx = tokens.start;
        let mut matched_any = false;
        while tok_idx < tokens.end && pos < target_pos {
            let code = symbol_table.token_at(payload, tok_idx);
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
                }
            }
            tok_idx += 1;
        }
        (tok_idx, state, matched_any)
    }

    /// Return `true` iff the compressed symbol token range `tokens` triggers a match starting from
    /// `init_state`.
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
        (
            u128::from_be_bytes(self.table16[symbol_index]),
            usize::from(self.lens_pad[symbol_index]),
        )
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

    /// Select the rarest contiguous [`NFA_PATTERN_LEN_MAX`]-byte prefilter window of a long
    /// `needle` (`needle.len() > NFA_PATTERN_LEN_MAX`) using per-byte frequencies across this
    /// symbol table, avoiding windows already contained in `cp`.
    #[must_use]
    pub(crate) fn select_rarest_nfa_window<'n>(
        &self,
        cp: &[u8],
        needle: &'n [u8],
        ignore_ascii_case: bool,
    ) -> &'n [u8] {
        let win = NFA_PATTERN_LEN_MAX;
        if needle.len() <= win {
            return needle;
        }
        let mut freq = [0u32; 256];
        let norm = |b: u8| {
            usize::from(if ignore_ascii_case {
                b.to_ascii_lowercase()
            } else {
                b
            })
        };
        for idx in 0..usize::from(self.symbol_count()) {
            for &b in self.any_phrase(idx) {
                freq[norm(b)] += 1;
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
        &needle[best_off..best_off + win]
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
    pub(crate) fn build_in_verdicts<'v>(
        &self,
        heads: &NeedleHeads,
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        self.build_in_verdicts_case::<false>(heads, buffer)
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) ASCII case-insensitive
    /// `filter_in(targets)` rejection (`heads` must be built with
    /// [`NeedleHeads::new_with_case::<true>`]).
    #[must_use]
    pub(crate) fn build_in_ignore_ascii_case_verdicts<'v>(
        &self,
        heads: &NeedleHeads,
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        self.build_in_verdicts_case::<true>(heads, buffer)
    }

    fn build_in_verdicts_case<'v, const IGNORE_ASCII_CASE: bool>(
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
    pub(crate) fn build_in_suffix_verdicts<'v>(
        &self,
        tails: &NeedleTails,
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        self.build_in_suffix_verdicts_case::<false>(tails, buffer)
    }

    /// Build per-symbol last-token [`Verdict`] table for O(1) ASCII case-insensitive
    /// `filter_in(targets)` rejection.
    #[must_use]
    pub(crate) fn build_in_suffix_ignore_ascii_case_verdicts<'v>(
        &self,
        tails: &NeedleTails,
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        self.build_in_suffix_verdicts_case::<true>(tails, buffer)
    }

    fn build_in_suffix_verdicts_case<'v, const IGNORE_ASCII_CASE: bool>(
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
        let capacity = self.table_capacity();
        nfa_masks.clear();
        nfa_masks.resize(capacity, 0);
        start_flags.clear();
        start_flags.resize(capacity, START_NONE);
        // The 32-bit NFA tracks at most the needle's last 16 bytes (`is_exact` is false beyond
        // that, and hits are verified on decoded rows); a shorter needle is used whole.
        let pattern = &needle[needle.len().saturating_sub(NFA_PATTERN_LEN_MAX)..];
        let pattern_len = pattern.len();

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
                state_mask: 0,
                pattern_len: 0,
                no_start_symbols: false,
            };
        }
        let accept_bit = 1u32 << (pattern_len - 1);
        let state_mask = accept_bit - 1;

        let symbol_count = usize::from(self.symbol_count());
        let mut any_start_symbol = false;
        for symbol_index in 0..symbol_count {
            let (mask, start_flag) = build_symbol_nfa_entry(
                self.any_phrase(symbol_index),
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
            state_mask,
            pattern_len: narrow(pattern_len),
            no_start_symbols: !any_start_symbol,
        }
    }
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
    // Bit `k` of `alive` stays 1 while `phrase[0..=byte_index]` matches `pattern[k+1..=k+1+byte_index]`.
    let mut alive = state_mask;
    let mut finish_mask = 0u32;
    for (byte_index, &byte) in phrase.iter().enumerate() {
        let cm = char_mask[usize::from(byte)];
        state_zero = ((state_zero << 1) | 1) & cm;
        hit_inside |= state_zero & accept_bit;
        if alive != 0 {
            let shift = byte_index + 1;
            if shift < pattern_len {
                // `shift` is in `1..pattern_len <= 15 < 32`.
                alive &= cm >> shift;
                finish_mask |= alive & (accept_bit >> shift);
            } else {
                // Any incoming partial match has already either finished or died before `shift`.
                alive = 0;
            }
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

#[inline(always)]
fn slices_eq<const IGNORE_ASCII_CASE: bool>(left: &[u8], right: &[u8]) -> bool {
    if IGNORE_ASCII_CASE {
        left.eq_ignore_ascii_case(right)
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

/// Early-exit lexicographic comparison over a compressed `Symbol` token range `tokens`, returning
/// both the [`Ordering`] and the exact longest common prefix length with `bound`.
#[inline]
pub(crate) fn symbol_early_exit_compare_lcp(
    symbol_table: &SymbolTable,
    payload: &[u8],
    tokens: Range<usize>,
    bound: &[u8],
) -> (Ordering, usize) {
    let mut bound_position = 0usize;
    match try_for_each_symbol_phrase(symbol_table, payload, tokens, |phrase| {
        let remaining = bound.len() - bound_position;
        let check = phrase.len().min(remaining);
        let p_slice = &phrase[..check];
        let b_slice = &bound[bound_position..bound_position + check];
        if p_slice != b_slice {
            let lcp = crate::util::bytes::lcp_len(p_slice, b_slice);
            return ControlFlow::Break((p_slice[lcp].cmp(&b_slice[lcp]), bound_position + lcp));
        }
        bound_position += check;
        if phrase.len() > remaining {
            return ControlFlow::Break((Ordering::Greater, bound_position));
        }
        ControlFlow::Continue(())
    }) {
        ControlFlow::Break(res) => res,
        ControlFlow::Continue(()) => (bound_position.cmp(&bound.len()), bound_position),
    }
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
    symbol_early_exit_compare_lcp(symbol_table, payload, tokens, bound).0
}

/// Early-exit longest common prefix length (exact or ASCII-CI) between a compressed `Symbol`
/// token range `tokens` and `target`.
#[inline]
pub(crate) fn symbol_early_exit_lcp<const IGNORE_ASCII_CASE: bool>(
    symbol_table: &SymbolTable,
    payload: &[u8],
    tokens: Range<usize>,
    target: &[u8],
) -> usize {
    let mut matched = 0usize;
    match try_for_each_symbol_phrase(symbol_table, payload, tokens, |phrase| {
        let check = phrase.len().min(target.len() - matched);
        let p_slice = &phrase[..check];
        let t_slice = &target[matched..matched + check];
        if !slices_eq::<IGNORE_ASCII_CASE>(p_slice, t_slice) {
            let lcp = if IGNORE_ASCII_CASE {
                p_slice
                    .iter()
                    .zip(t_slice.iter())
                    .take_while(|(a, b)| a.eq_ignore_ascii_case(b))
                    .count()
            } else {
                crate::util::bytes::lcp_len(p_slice, t_slice)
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
                    prop_assert_eq!(nfa.start_flags[index], expected_start);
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
}
