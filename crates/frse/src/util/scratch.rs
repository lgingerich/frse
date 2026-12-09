//! Thread-local reusable buffers for encode, decode, and per-call query scratch.
//!
//! Every slot uses [`Cell::take`] / [`Cell::set`] rather than `RefCell`: a call takes the buffer
//! out, uses it, and puts it back. That keeps re-entrancy safe (a nested call on the same slot,
//! e.g. from a user predicate or hasher, gets a fresh buffer instead of panicking) and unwind-safe
//! (if the body panics, the half-mutated buffer is dropped instead of put back). A slot keeps the
//! capacity of the largest use on its thread until
//! [`release_thread_scratch`](crate::release_thread_scratch) frees it.

use std::cell::Cell;
use std::thread::LocalKey;

/// A thread-local reusable `Vec` buffer slot.
pub(crate) type ScratchSlot<T> = LocalKey<Cell<Vec<T>>>;

/// A thread-local lazily initialized workspace slot (used for large encode/decode scratch structs
/// that callers may also supply explicitly via [`CodecScratch`](crate::CodecScratch)).
pub(crate) type LazyScratchSlot<T> = LocalKey<Cell<Option<T>>>;

/// All per-thread query scratch buffers grouped under one TLS key so releasing them is exhaustive.
pub(crate) struct QueryScratch {
    /// One decoded row longer than the stack row buffer.
    pub(crate) row: Cell<Vec<u8>>,
    /// The second decoded row of a two-row compare (`row_eq`, `compare_rows`).
    pub(crate) pair_row: Cell<Vec<u8>>,
    /// Decoded bytes of one streaming row batch.
    pub(crate) batch_bytes: Cell<Vec<u8>>,
    /// Row end offsets of one streaming row batch.
    pub(crate) batch_offsets: Cell<Vec<u32>>,
    /// The exclusive upper bound of a prefix range (`next_prefix_upper_bound`).
    pub(crate) bound: Cell<Vec<u8>>,
    /// A radix filter's needle packed into the block's alphabet or skeleton.
    pub(crate) packed_needle: Cell<Vec<u8>>,
    /// One hash per `WholeDictionary` anchor (`hash_all_with`).
    pub(crate) anchor_hash: Cell<Vec<u64>>,
    /// One predicate result per `WholeDictionary` anchor.
    pub(crate) anchor_flag: Cell<Vec<bool>>,
    /// One NFA tail state per prefix-frame anchor (`filter_contains`).
    pub(crate) anchor_state: Cell<Vec<u32>>,
    /// Two match ends per prefix-frame anchor (`filter_contains`).
    pub(crate) anchor_end: Cell<Vec<usize>>,
    /// One packed transition word per symbol of a `CONTAINS` NFA.
    pub(crate) nfa_mask: Cell<Vec<u64>>,
    /// One fast-skip start flag per symbol of a `CONTAINS` NFA (`0` = no-op from state 0).
    pub(crate) nfa_start: Cell<Vec<u8>>,
    /// Unpacked LCP lengths for front-coded `WholeDictionary` anchor reconstruction.
    pub(crate) front_code_lcp: Cell<Vec<u32>>,
    /// Symbol-decompressed suffix bytes for front-coded `WholeDictionary` anchor reconstruction.
    pub(crate) front_code_suffixes: Cell<Vec<u8>>,
}

impl QueryScratch {
    const fn new() -> Self {
        Self {
            row: Cell::new(Vec::new()),
            pair_row: Cell::new(Vec::new()),
            batch_bytes: Cell::new(Vec::new()),
            batch_offsets: Cell::new(Vec::new()),
            bound: Cell::new(Vec::new()),
            packed_needle: Cell::new(Vec::new()),
            anchor_hash: Cell::new(Vec::new()),
            anchor_flag: Cell::new(Vec::new()),
            anchor_state: Cell::new(Vec::new()),
            anchor_end: Cell::new(Vec::new()),
            nfa_mask: Cell::new(Vec::new()),
            nfa_start: Cell::new(Vec::new()),
            front_code_lcp: Cell::new(Vec::new()),
            front_code_suffixes: Cell::new(Vec::new()),
        }
    }

    fn release(&self) {
        // Destructure all fields so adding a buffer without releasing it is a compile error.
        let Self {
            row,
            pair_row,
            batch_bytes,
            batch_offsets,
            bound,
            packed_needle,
            anchor_hash,
            anchor_flag,
            anchor_state,
            anchor_end,
            nfa_mask,
            nfa_start,
            front_code_lcp,
            front_code_suffixes,
        } = self;
        drop(row.take());
        drop(pair_row.take());
        drop(batch_bytes.take());
        drop(batch_offsets.take());
        drop(bound.take());
        drop(packed_needle.take());
        drop(anchor_hash.take());
        drop(anchor_flag.take());
        drop(anchor_state.take());
        drop(anchor_end.take());
        drop(nfa_mask.take());
        drop(nfa_start.take());
        drop(front_code_lcp.take());
        drop(front_code_suffixes.take());
    }
}

thread_local! {
    static QUERY_SCRATCH: QueryScratch = const { QueryScratch::new() };
}

/// Run `body` with the reusable buffer selected from this thread's [`QueryScratch`], taken out
/// for the call and put back after.
///
/// The buffer holds whatever the previous use left in it; `body` clears or overwrites it. If
/// `body` panics, the buffer is dropped instead of put back.
#[inline]
pub(crate) fn with_query_scratch<T, R>(
    select: impl FnOnce(&QueryScratch) -> &Cell<Vec<T>>,
    body: impl FnOnce(&mut Vec<T>) -> R,
) -> R {
    QUERY_SCRATCH.with(|scratch| {
        let cell = select(scratch);
        let mut buffer = cell.take();
        let result = body(&mut buffer);
        cell.set(buffer);
        result
    })
}

/// Run `body` with the reusable buffer in `slot`, taken out for the call and put back after.
///
/// The buffer holds whatever the previous use left in it; `body` clears or overwrites it. If
/// `body` panics, the buffer is dropped instead of put back.
#[inline]
pub(crate) fn with_scratch<T: 'static, R>(
    slot: &'static ScratchSlot<T>,
    body: impl FnOnce(&mut Vec<T>) -> R,
) -> R {
    let mut buffer = slot.take();
    let result = body(&mut buffer);
    slot.set(buffer);
    result
}

/// Run `body` with either an explicit caller-owned `Option<T>` workspace (touching zero TLS and
/// initializing lazily on first use) or the lazily initialized thread-local `slot` (taken out for
/// the call and put back after, so re-entrant calls and unwinds never panic).
#[inline]
pub(crate) fn with_lazy_scratch<T: 'static, R>(
    explicit: Option<&mut Option<T>>,
    slot: &'static LazyScratchSlot<T>,
    init: impl FnOnce() -> T,
    body: impl FnOnce(&mut T) -> R,
) -> R {
    if let Some(caller_slot) = explicit {
        return body(caller_slot.get_or_insert_with(init));
    }
    let mut workspace = slot.take().unwrap_or_else(init);
    let result = body(&mut workspace);
    slot.set(Some(workspace));
    result
}

/// Free the buffer in `slot` on the calling thread.
pub(crate) fn release_scratch<T: 'static>(slot: &'static ScratchSlot<T>) {
    drop(slot.take());
}

/// Free the lazily initialized workspace in `slot` on the calling thread.
pub(crate) fn release_lazy_scratch<T: 'static>(slot: &'static LazyScratchSlot<T>) {
    drop(slot.take());
}

/// Free every query scratch buffer in this module on the calling thread.
pub(crate) fn release_query_thread_scratch() {
    QUERY_SCRATCH.with(QueryScratch::release);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_is_reused_and_reentrant_use_gets_its_own_buffer() {
        release_query_thread_scratch();
        with_query_scratch(|scratch| &scratch.row, |buffer| buffer.reserve(1024));
        let reused_capacity = with_query_scratch(
            |scratch| &scratch.row,
            |outer| {
                let capacity = outer.capacity();
                // A nested use of the same slot sees an empty buffer, not the outer one.
                let nested_capacity =
                    with_query_scratch(|scratch| &scratch.row, |inner| inner.capacity());
                assert_eq!(nested_capacity, 0);
                capacity
            },
        );
        assert!(reused_capacity >= 1024);
        // The outer buffer, put back last, is the one kept.
        assert!(with_query_scratch(|scratch| &scratch.row, |buffer| buffer.capacity()) >= 1024);
        release_query_thread_scratch();
        assert_eq!(
            with_query_scratch(|scratch| &scratch.row, |buffer| buffer.capacity()),
            0
        );
    }

    #[test]
    fn lazy_scratch_reuses_tls_is_reentrant_and_respects_explicit_override() {
        thread_local! {
            static TEST_LAZY: Cell<Option<Vec<u8>>> = const { Cell::new(None) };
        }
        release_lazy_scratch(&TEST_LAZY);

        let mut explicit = None;
        with_lazy_scratch(
            Some(&mut explicit),
            &TEST_LAZY,
            || vec![1, 2, 3],
            |buf| {
                buf.push(4);
            },
        );
        assert_eq!(explicit.as_deref(), Some(&[1, 2, 3, 4][..]));
        // Explicit override must not populate TLS.
        assert!(TEST_LAZY.take().is_none());

        // TLS path initializes once, reuses, and handles re-entrancy without panicking.
        with_lazy_scratch(
            None,
            &TEST_LAZY,
            || vec![10],
            |outer| {
                outer.push(20);
                with_lazy_scratch(
                    None,
                    &TEST_LAZY,
                    || vec![99],
                    |inner| {
                        assert_eq!(inner.as_slice(), &[99]);
                    },
                );
            },
        );
        with_lazy_scratch(None, &TEST_LAZY, Vec::new, |reused| {
            assert_eq!(reused.as_slice(), &[10, 20]);
        });
        release_lazy_scratch(&TEST_LAZY);
        assert!(TEST_LAZY.take().is_none());
    }
}
