//! Vectorized compressed-domain bitmap filters with active selection-mask pushdown
//! (`selection_mask`) and SQL three-valued `NULL` semantics across all SQL operators and pluggable
//! collations.
//!
//! Submodules:
//! - [`whole_dictionary`]: Stage 1 `WholeDictionary` bitmap filters (exact ID, ID range, hit
//!   broadcast).
//! - [`eq`]: Equality, inequality, and set membership (`=`, `!=`, `IN`).
//! - [`compare`]: Ordered comparisons and ranges (`<`, `<=`, `>`, `>=`, `BETWEEN`).
//! - [`prefix_suffix`]: Prefix and suffix filters (`starts_with`, `ends_with`).
//! - [`contains`]: Substring search (`contains`).
//! - [`like`]: Full SQL `LIKE` / `ILIKE` parsing, pre-filter chaining, and exact verification.
//! - [`ascii_ci`]: ASCII case-insensitive filters (`ILIKE`-style eq/prefix/suffix/contains).

mod ascii_ci;
mod compare;
mod contains;
mod eq;
pub(in crate::block) mod like;
mod prefix_suffix;
mod whole_dictionary;

use whole_dictionary::broadcast_whole_dictionary_hits;

use crate::block::{
    BlockData, FrseBlock, PrefixFrame, ResidualData, STRIDE8_ROWS, raw_row_span, row_len,
};
use crate::codecs::radix::RadixExceptions;
use crate::errors::FrseError;
use crate::util::bitmap::{
    ActiveRows, BITMAP_WORD_BITS, BITMAP_WORD_MASK, BITMAP_WORD_SHIFT, init_bitmap, set_bit,
    validity_word, word_tail_mask,
};

/// A `PrefixFrame`-backed framed block's prefix, row offsets, and residual stage borrowed together.
#[derive(Clone, Copy)]
pub(super) struct PrefixFramed<'a> {
    pub(super) prefix: &'a PrefixFrame,
    pub(super) row_out_offsets: &'a [u32],
    pub(super) residuals: &'a ResidualData,
}

/// Scan active rows of a `Stride8Prefix` frame 8 groups (64 rows) per output bitmap word.
/// Calls `prepare_group(anchor_slice)` once per active 8-row group and
/// `eval_row(&mut group_state, row_index, prefix_len)` per active row in the group.
#[inline(always)]
pub(super) fn scan_stride8_groups<'a, G>(
    prefix_frame: &'a PrefixFrame,
    prefix_lens: &[u16],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
    mut prepare_group: impl FnMut(&'a [u8]) -> G,
    mut eval_row: impl FnMut(&mut G, usize, usize) -> bool,
) {
    const GROUPS_PER_WORD: usize = BITMAP_WORD_BITS / STRIDE8_ROWS;
    let group_count = prefix_frame.anchors.count();
    let word_count = active_rows.row_count().div_ceil(BITMAP_WORD_BITS);
    for (word_index, out_word) in output_bitmap.iter_mut().enumerate().take(word_count) {
        let active_word = active_rows.word(word_index);
        if active_word == 0 {
            continue;
        }
        let mut bits = 0u64;
        let first_group = word_index * GROUPS_PER_WORD;
        let end_group = (first_group + GROUPS_PER_WORD).min(group_count);
        for group_index in first_group..end_group {
            let group_shift = (group_index - first_group) * STRIDE8_ROWS;
            let mut group_active = (active_word >> group_shift) & 0xFF;
            if group_active == 0 {
                continue;
            }
            let mut state = prepare_group(prefix_frame.anchors.slice(group_index));
            let base_row = group_index * STRIDE8_ROWS;
            while group_active != 0 {
                let lane = group_active.trailing_zeros() as usize;
                group_active &= group_active - 1;
                let row_index = base_row + lane;
                let prefix_len = usize::from(prefix_lens[row_index]);
                if eval_row(&mut state, row_index, prefix_len) {
                    bits |= 1u64 << (group_shift + lane);
                }
            }
        }
        *out_word = bits;
    }
}

/// Evaluate `predicate` over active PFOR sparse radix exception rows (`O(|exceptions|)`, zero cost
/// when `None`).
#[inline]
pub(super) fn patch_filter_exceptions(
    exceptions: Option<&RadixExceptions>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
    mut predicate: impl FnMut(&[u8]) -> bool,
) {
    if let Some(exception_store) = exceptions {
        for (row_index, raw) in exception_store.iter() {
            if active_rows.contains(row_index) && predicate(raw) {
                set_bit(output_bitmap, row_index);
            }
        }
    }
}

impl FrseBlock {
    // ============================================================================================
    // NULL PREDICATES (`IS NULL` / `IS NOT NULL`)
    // ============================================================================================

    /// Validate `selection_mask` once at a public filter boundary and pair it with this block's
    /// validity bitmap.
    fn active_rows<'a>(
        &'a self,
        selection_mask: Option<&'a [u64]>,
    ) -> Result<ActiveRows<'a>, FrseError> {
        ActiveRows::new(selection_mask, self.validity.as_deref(), self.row_count)
    }

    /// Shared prologue of the bitmap filters: validate `selection_mask` against this block, then
    /// size and zero `output_bitmap`. Returns `None` when no row can match (an empty or all-`NULL`
    /// block), so the zeroed bitmap is already the answer.
    #[inline]
    fn begin_filter<'a>(
        &'a self,
        selection_mask: Option<&'a [u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<Option<ActiveRows<'a>>, FrseError> {
        let active_rows = self.active_rows(selection_mask)?;
        init_bitmap(output_bitmap, self.row_count as usize);
        // `valid_count()` is also 0 for an empty block.
        if self.valid_count() == 0 || (selection_mask.is_some() && active_rows.is_empty()) {
            return Ok(None);
        }
        Ok(Some(active_rows))
    }

    /// Vectorized `IS NULL` filter respecting optional selection-mask pushdown `selection_mask`.
    ///
    /// # Errors
    ///
    /// [`FrseError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words.
    ///
    /// # Panics
    /// Panics only if an internal invariant is broken, which is a bug in this crate; never on
    /// caller input (a short mask returns an error).
    pub(in crate::block) fn filter_is_null_impl(
        &self,
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        // Validates the mask; `IS NULL` selects the rows that `ActiveRows` would exclude.
        self.active_rows(selection_mask)?;
        let row_count = self.row_count as usize;
        init_bitmap(output_bitmap, row_count);
        // `null_count` is also 0 for an empty block.
        if self.null_count == 0 {
            return Ok(());
        }
        let validity = self.validity.as_deref();
        assert!(
            validity.is_some(),
            "a block with NULL rows carries a validity bitmap"
        );
        let word_count = row_count.div_ceil(BITMAP_WORD_BITS);
        assert_eq!(
            output_bitmap.len(),
            word_count,
            "init_bitmap sizes one word per 64 rows"
        );
        for (word_index, out_word) in output_bitmap.iter_mut().enumerate().take(word_count) {
            let count = (row_count - word_index * BITMAP_WORD_BITS).min(BITMAP_WORD_BITS);
            let mask = selection_mask.map_or(u64::MAX, |mask_words| mask_words[word_index]);
            let valid_word = validity_word(validity, word_index, row_count);
            *out_word = mask & !valid_word & word_tail_mask(count);
        }
        Ok(())
    }

    /// Vectorized `IS NOT NULL` filter respecting optional selection-mask pushdown
    /// `selection_mask`.
    ///
    /// # Errors
    ///
    /// [`FrseError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words.
    pub(in crate::block) fn filter_is_not_null_impl(
        &self,
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        if let Some(active_rows) = self.begin_filter(selection_mask, output_bitmap)? {
            active_rows.fill(output_bitmap);
        }
        Ok(())
    }

    // ============================================================================================
    // GENERIC PREDICATE FILTER
    // ============================================================================================

    /// Evaluate an arbitrary predicate `predicate(&[u8]) -> bool` over all active non-null rows
    /// with `WholeDictionary` dictionary-level evaluation and `Direct + Raw` zero-copy slicing.
    ///
    /// # Errors
    ///
    /// [`FrseError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words.
    pub(in crate::block) fn filter_predicate_impl<F>(
        &self,
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
        predicate: F,
    ) -> Result<(), FrseError>
    where
        F: FnMut(&[u8]) -> bool,
    {
        if let Some(active_rows) = self.begin_filter(selection_mask, output_bitmap)? {
            self.filter_predicate_rows(active_rows, 0, output_bitmap, predicate);
        }
        Ok(())
    }

    /// [`Self::filter_predicate`] after the filter prologue, for filters that ran
    /// [`Self::begin_filter`] themselves before falling back to a generic predicate. Rows shorter
    /// than `min_len` cannot match and skip per-row decoding.
    fn filter_predicate_rows(
        &self,
        active_rows: ActiveRows<'_>,
        min_len: usize,
        output_bitmap: &mut [u64],
        mut predicate: impl FnMut(&[u8]) -> bool,
    ) {
        assert_eq!(
            output_bitmap.len(),
            (self.row_count as usize).div_ceil(BITMAP_WORD_BITS),
            "begin_filter sizes one output word per 64 rows"
        );
        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                broadcast_whole_dictionary_hits(
                    anchors.get(),
                    ids,
                    active_rows,
                    output_bitmap,
                    predicate,
                );
            }
            BlockData::Framed {
                prefix: None,
                row_out_offsets,
                residuals:
                    ResidualData::Raw {
                        byte_offsets,
                        payload,
                    },
            } => {
                let offsets_ref = byte_offsets.as_deref();
                active_rows.for_each(|row_index| {
                    let (payload_start, payload_end) =
                        raw_row_span(offsets_ref, row_out_offsets, row_index);
                    if payload_end - payload_start >= min_len
                        && predicate(&payload[payload_start..payload_end])
                    {
                        set_bit(output_bitmap, row_index);
                    }
                });
            }
            BlockData::Framed {
                row_out_offsets, ..
            } => {
                self.filter_framed_rows(
                    row_out_offsets,
                    active_rows,
                    output_bitmap,
                    |len| len >= min_len,
                    predicate,
                );
            }
        }
    }

    /// Evaluates a predicate over a `Framed` block using L1-batched SIMD range decoding when
    /// `active_rows` is unmasked or selects at least 25% of rows (`active_count * 4 >= row_count`).
    /// Returns `true` if handled (including when `active_rows` is empty), or `false` when the
    /// caller should run its sparse per-row path.
    #[inline]
    pub(super) fn try_filter_framed_batched(
        &self,
        row_out_offsets: &[u32],
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
        matches_row: impl FnMut(usize, &[u8]) -> bool,
    ) -> bool {
        if !active_rows.is_masked() {
            self.filter_framed_batched_loop::<false>(
                row_out_offsets,
                active_rows,
                output_bitmap,
                matches_row,
            );
            return true;
        }
        let sparse_limit = (self.row_count as usize).saturating_sub(1) / 4;
        match active_rows.count_ones_up_to(sparse_limit) {
            Some(0) => true,
            Some(_) => false,
            None => {
                self.filter_framed_batched_loop::<true>(
                    row_out_offsets,
                    active_rows,
                    output_bitmap,
                    matches_row,
                );
                true
            }
        }
    }

    #[inline(always)]
    fn filter_framed_batched_loop<const MASKED: bool>(
        &self,
        row_out_offsets: &[u32],
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
        mut matches_row: impl FnMut(usize, &[u8]) -> bool,
    ) {
        let mut cur_word = 0usize;
        let mut cur_bits = 0u64;
        let mut cur_active = if MASKED {
            active_rows.word(0)
        } else {
            u64::MAX
        };
        self.for_each_row_batched(row_out_offsets, |row_index, decoded| {
            let word_index = row_index >> BITMAP_WORD_SHIFT;
            if word_index != cur_word {
                if cur_bits != 0 {
                    output_bitmap[cur_word] = cur_bits;
                    cur_bits = 0;
                }
                cur_word = word_index;
                if MASKED {
                    cur_active = active_rows.word(word_index);
                }
            }
            let bit_mask = 1u64 << (row_index & BITMAP_WORD_MASK);
            if (!MASKED || (cur_active & bit_mask) != 0) && matches_row(row_index, decoded) {
                cur_bits |= bit_mask;
            }
        });
        if cur_bits != 0 {
            output_bitmap[cur_word] = cur_bits;
        }
    }

    /// Evaluate a row predicate over a `Framed` block: uses L1-batched SIMD range decoding when
    /// `active_rows` is dense (`!is_masked()` or at least 25% active), and `O(1)` per-row decoding
    /// with `len_ok(row_len)` pre-filtering when sparse.
    #[inline]
    pub(super) fn filter_framed_rows(
        &self,
        row_out_offsets: &[u32],
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
        mut len_ok: impl FnMut(usize) -> bool,
        mut predicate: impl FnMut(&[u8]) -> bool,
    ) {
        if self.try_filter_framed_batched(
            row_out_offsets,
            active_rows,
            output_bitmap,
            |_, decoded| len_ok(decoded.len()) && predicate(decoded),
        ) {
            return;
        }
        self.filter_framed_rows_sparse(
            row_out_offsets,
            active_rows,
            output_bitmap,
            len_ok,
            predicate,
        );
    }

    /// Evaluate a row predicate over sparse active rows of a `Framed` block via `O(1)` per-row
    /// decoding with `len_ok(row_len)` pre-filtering.
    #[inline]
    pub(super) fn filter_framed_rows_sparse(
        &self,
        row_out_offsets: &[u32],
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
        mut len_ok: impl FnMut(usize) -> bool,
        mut predicate: impl FnMut(&[u8]) -> bool,
    ) {
        active_rows.filter_into(output_bitmap, |row_index| {
            let row_byte_len = row_len(row_out_offsets, row_index);
            if !len_ok(row_byte_len) {
                return false;
            }
            if row_byte_len == 0 {
                return predicate(b"");
            }
            self.with_decoded_valid_row(row_index, &mut predicate)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codecs::symbol::NeedleHeads;
    use crate::{AnchorMode, EncodeInput, FrseCodec, ResidualMode};

    fn expected_bm(
        rows: &[Option<Vec<u8>>],
        mask: Option<&[u64]>,
        mut pred: impl FnMut(&[u8]) -> bool,
    ) -> Vec<u64> {
        let mut out = vec![0u64; rows.len().div_ceil(64)];
        for (i, r) in rows.iter().enumerate() {
            if mask.is_none_or(|m| (m[i / 64] >> (i % 64)) & 1 != 0)
                && r.as_deref().is_some_and(&mut pred)
            {
                out[i / 64] |= 1u64 << (i % 64);
            }
        }
        out
    }

    fn encode_opt(rows: &[Option<Vec<u8>>]) -> FrseBlock {
        let mut val = vec![0u8; rows.len().div_ceil(8)];
        let slices: Vec<&[u8]> = rows
            .iter()
            .enumerate()
            .map(|(i, r)| match r {
                Some(b) => {
                    val[i / 8] |= 1u8 << (i % 8);
                    b.as_slice()
                }
                None => b"",
            })
            .collect();
        let inp = if rows.iter().any(Option::is_none) {
            EncodeInput::slices(&slices).with_validity(&val)
        } else {
            EncodeInput::slices(&slices)
        };
        FrseCodec::default().encode_with(inp).expect("encode")
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "test verifies all direct-symbol reject verdicts and empty-row edge cases together"
    )]
    fn direct_symbol_all_reject_verdicts_and_empty_row_semantics() {
        let rows: Vec<Option<Vec<u8>>> = (0..200usize)
            .map(|i| {
                match i {
            _ if i % 19 == 0 => None,
            _ if i % 13 == 0 => Some(Vec::new()),
            _ => Some(
                format!(
                    "{}{}{}-{i:03} the quick brown fox jumps over the lazy dog and returns home",
                    char::from(b'A' + u8::try_from(i % 26).expect("u8")),
                    char::from(b'a' + u8::try_from((i * 7) % 26).expect("u8")),
                    char::from(b'0' + u8::try_from((i * 3) % 10).expect("u8"))
                )
                .into_bytes(),
            ),
        }
            })
            .collect();
        let block = encode_opt(&rows);
        assert_eq!(
            (block.anchor_mode(), block.residual_mode()),
            (AnchorMode::Direct, ResidualMode::Symbol)
        );
        let BlockData::Framed {
            prefix: None,
            residuals: ResidualData::Symbol {
                symbol_table: st, ..
            },
            ..
        } = &block.data
        else {
            unreachable!()
        };

        let (mut vb, heads) = (Vec::new(), NeedleHeads::new(&[b"~a1".as_slice(), b"~a2"]));
        for rej in [
            st.all_verdicts_rejected(st.build_in_verdicts(&heads, &mut vb)),
            st.all_verdicts_rejected(st.build_prefix_verdicts(b"~nope", &mut vb)),
            st.all_verdicts_rejected(st.build_suffix_verdicts(b"nope~", &mut vb)),
            st.all_verdicts_rejected(st.build_gt_verdicts(b"\xff", &mut vb)),
            st.all_verdicts_rejected(st.build_ge_verdicts(b"\xff", &mut vb)),
            st.all_verdicts_rejected(st.build_lt_verdicts(b"\x01", &mut vb)),
            st.all_verdicts_rejected(st.build_le_verdicts(b"\x01", &mut vb)),
            st.all_verdicts_rejected(st.build_eq_ignore_ascii_case_verdicts(b"~nope", &mut vb)),
            st.all_verdicts_rejected(st.build_prefix_ignore_ascii_case_verdicts(b"~nope", &mut vb)),
            st.all_verdicts_rejected(st.build_suffix_ignore_ascii_case_verdicts(b"nope~", &mut vb)),
        ] {
            assert!(rej);
        }

        let (empty_bm, zero) = (
            expected_bm(&rows, None, <[u8]>::is_empty),
            vec![0u64; rows.len().div_ceil(64)],
        );
        let mut bm = Vec::new();
        let f = block.filter();
        let check = |buf: &mut Vec<u64>,
                     run: &dyn Fn(&mut Vec<u64>) -> Result<(), FrseError>,
                     want: &[u64]| {
            run(buf).expect("filter");
            assert_eq!(buf.as_slice(), want);
        };
        check(&mut bm, &|o| f.in_values(&[b"~a1", b"~a2"], o), &zero);
        check(&mut bm, &|o| f.in_values(&[b"", b"~a1"], o), &empty_bm);
        check(&mut bm, &|o| f.starts_with(b"~nope", o), &zero);
        check(&mut bm, &|o| f.ends_with(b"nope~", o), &zero);
        check(&mut bm, &|o| f.gt(b"\xff", o), &zero);
        check(&mut bm, &|o| f.ge(b"\xff", o), &zero);
        check(&mut bm, &|o| f.lt(b"\x01", o), &empty_bm);
        check(&mut bm, &|o| f.le(b"\x01", o), &empty_bm);
        check(&mut bm, &|o| f.eq_ignore_ascii_case(b"~nope", o), &zero);
        check(
            &mut bm,
            &|o| f.starts_with_ignore_ascii_case(b"~nope", o),
            &zero,
        );
        check(
            &mut bm,
            &|o| f.ends_with_ignore_ascii_case(b"nope~", o),
            &zero,
        );
    }

    struct FilterProbe<'a> {
        eq: &'a [u8],
        lt: &'a [u8],
        pfx: &'a [u8],
        sfx: &'a [u8],
        sub: &'a [u8],
        in_needles: &'a [&'a [u8]],
    }

    fn assert_masked_matches_unmasked(
        block: &FrseBlock,
        masks: &[Vec<u64>],
        probe: &FilterProbe<'_>,
    ) {
        let run_op = |op: usize, m: Option<&[u64]>, o: &mut Vec<u64>| {
            let mut f = block.filter();
            if let Some(mask) = m {
                f = f.with_selection_mask(mask);
            }
            match op {
                0 => f.eq(probe.eq, o),
                1 => f.lt(probe.lt, o),
                2 => f.starts_with(probe.pfx, o),
                3 => f.ends_with(probe.sfx, o),
                4 => f.contains(probe.sub, o),
                5 => f.contains_ignore_ascii_case(probe.sub, o),
                6 => f.eq_ignore_ascii_case(probe.eq, o),
                7 => f.in_values(probe.in_needles, o),
                _ => f.predicate(|r| r.len() >= probe.pfx.len() && r.ends_with(probe.sfx), o),
            }
            .expect("filter");
        };
        let (mut unmasked, mut masked) = (Vec::new(), Vec::new());
        for op in 0..9 {
            run_op(op, None, &mut unmasked);
            for mask in masks {
                run_op(op, Some(mask), &mut masked);
                let want: Vec<u64> = unmasked.iter().zip(mask).map(|(&u, &m)| u & m).collect();
                assert_eq!(
                    masked,
                    want,
                    "mismatch op={op} for {:?}/{:?}",
                    block.anchor_mode(),
                    block.residual_mode()
                );
            }
        }
    }

    fn test_masks(n: usize) -> Vec<Vec<u64>> {
        let w = n.div_ceil(64);
        let mut one_first = vec![0u64; w];
        one_first[0] = 1;
        let mut one_last = vec![0u64; w];
        one_last[(n - 1) / 64] = 1u64 << ((n - 1) % 64);
        let mut sparse = vec![0u64; w];
        for i in (1..n).step_by(73) {
            sparse[i / 64] |= 1u64 << (i % 64);
        }
        let mut dense = vec![0u64; w];
        for i in 0..n {
            if i % 2 == 0 {
                dense[i / 64] |= 1u64 << (i % 64);
            }
        }
        vec![vec![0u64; w], one_first, one_last, sparse, dense]
    }

    #[test]
    fn cardinality_aware_filters_match_unmasked_whole_dict_and_direct_radix() {
        for (distinct, n) in [(64usize, 515usize), (320, 1283)] {
            let rows: Vec<Option<Vec<u8>>> = (0..n)
                .map(|i| {
                    (i % 23 != 0).then(|| {
                        let d = i % distinct;
                        format!(
                            "svc://realm-{}/node-{d:04}/Token-{:02}-{}",
                            d % 7,
                            d % 17,
                            "x".repeat(d % 5)
                        )
                        .into_bytes()
                    })
                })
                .collect();
            let block = encode_opt(&rows);
            assert_eq!(block.anchor_mode(), AnchorMode::WholeDictionary);
            assert_masked_matches_unmasked(
                &block,
                &test_masks(n),
                &FilterProbe {
                    eq: b"SVC://REALM-1/NODE-0001/TOKEN-01-X",
                    lt: b"svc://realm-3/node-0100",
                    pfx: b"svc://realm-2/",
                    sfx: b"Token-05-",
                    sub: b"node-001",
                    in_needles: &[
                        b"svc://realm-1/node-0001/Token-01-x",
                        b"svc://realm-3/node-0010/Token-10-",
                        b"missing",
                    ],
                },
            );
        }

        let n = 259;
        let hex_rows: Vec<Option<Vec<u8>>> = (0..n)
            .map(|i| {
                (i % 13 != 0).then(|| {
                    let h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    let extra = if i % 2 == 0 { "cafe" } else { "" };
                    format!("{h:016x}deadbeef{extra}").into_bytes()
                })
            })
            .collect();
        let b_hex = encode_opt(&hex_rows);
        assert_eq!(
            (b_hex.anchor_mode(), b_hex.residual_mode()),
            (AnchorMode::Direct, ResidualMode::Nibble16)
        );
        let hex_row_5 = hex_rows[5].as_deref().expect("non-null");
        let hex_row_5_upper: Vec<u8> = hex_row_5.iter().map(u8::to_ascii_uppercase).collect();
        assert_masked_matches_unmasked(
            &b_hex,
            &test_masks(n),
            &FilterProbe {
                eq: &hex_row_5_upper,
                lt: b"8000000000000000",
                pfx: &hex_row_5[..4],
                sfx: b"cafe",
                sub: b"DEADBEEF",
                in_needles: &[hex_row_5, hex_rows[10].as_deref().expect("non-null")],
            },
        );
    }

    #[test]
    fn cardinality_aware_filters_match_unmasked_stride8() {
        let n = 259;
        let s8_sym: Vec<Option<Vec<u8>>> = (0..n)
            .map(|i| {
                (i % 19 != 0).then(|| {
                    format!(
                        "https://service-{:02}.Example.Com/path/v1/Item-{i:04}/Detail-Token-{}",
                        i / 8,
                        i % 13
                    )
                    .into_bytes()
                })
            })
            .collect();
        let b_s8_sym = encode_opt(&s8_sym);
        assert_eq!(
            (b_s8_sym.anchor_mode(), b_s8_sym.residual_mode()),
            (AnchorMode::Stride8Prefix, ResidualMode::Symbol)
        );
        assert_masked_matches_unmasked(
            &b_s8_sym,
            &test_masks(n),
            &FilterProbe {
                eq: b"https://service-02.example.com/path/v1/item-0016/detail-token-3",
                lt: b"https://service-10.Example.Com/",
                pfx: b"https://service-03.",
                sfx: b"Detail-Token-4",
                sub: b"EXAMPLE.COM/path",
                in_needles: &[
                    b"https://service-02.Example.Com/path/v1/Item-0016/Detail-Token-3",
                    b"https://service-05.Example.Com/path/v1/Item-0040/Detail-Token-1",
                ],
            },
        );

        let s8_raw: Vec<Option<Vec<u8>>> = (0..n)
            .map(|i| {
                (i % 21 != 0).then(|| {
                    let mut row = format!("https://raw-{:02}.Example.Com/p/", i / 8).into_bytes();
                    row.push(u8::try_from((i * 73 + 11) % 256).expect("u8"));
                    row.push(u8::try_from((i * 137 + 5) % 256).expect("u8"));
                    row.push(b'Z');
                    row
                })
            })
            .collect();
        let b_s8_raw = encode_opt(&s8_raw);
        assert_eq!(
            (b_s8_raw.anchor_mode(), b_s8_raw.residual_mode()),
            (AnchorMode::Stride8Prefix, ResidualMode::Raw)
        );
        let raw_row_2 = s8_raw[2].as_deref().expect("non-null");
        assert_masked_matches_unmasked(
            &b_s8_raw,
            &test_masks(n),
            &FilterProbe {
                eq: raw_row_2,
                lt: b"https://raw-10.Example.Com/",
                pfx: b"https://raw-03.",
                sfx: b"Z",
                sub: b"EXAMPLE.COM/p/",
                in_needles: &[raw_row_2, b"missing"],
            },
        );
    }

    #[test]
    fn cardinality_aware_filters_match_unmasked_prefix_dict() {
        let n = 259;
        let pdict: Vec<Option<Vec<u8>>> = (0..n)
            .map(|i| {
                (i % 17 != 0).then(|| {
                    let p = if i % 2 == 0 {
                        "https://Alpha.Example.Com/v1/users/"
                    } else {
                        "https://Beta.Example.Com/v2/orders/"
                    };
                    format!("{p}item-{i:04}/Suffix-{:02}", i % 9).into_bytes()
                })
            })
            .collect();
        let b_pdict = encode_opt(&pdict);
        assert_eq!(b_pdict.anchor_mode(), AnchorMode::PrefixDictionary);
        assert_masked_matches_unmasked(
            &b_pdict,
            &test_masks(n),
            &FilterProbe {
                eq: b"https://alpha.example.com/v1/users/item-0002/suffix-02",
                lt: b"https://Beta.Example.Com/v2/orders/item-0100",
                pfx: b"https://Alpha.Example.Com/",
                sfx: b"Suffix-03",
                sub: b"users/item-00",
                in_needles: &[
                    b"https://Alpha.Example.Com/v1/users/item-0002/Suffix-02",
                    b"https://Beta.Example.Com/v2/orders/item-0003/Suffix-03",
                ],
            },
        );
    }
}
