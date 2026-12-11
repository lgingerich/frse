//! Thread-local reusable buffers for per-call query scratch.
//!
//! Every slot uses [`Cell::take`] / [`Cell::set`] rather than `RefCell`: a call takes the buffer
//! out, uses it, and puts it back. That keeps re-entrancy safe (a nested call on the same slot,
//! e.g. from a user predicate or hasher, gets a fresh buffer instead of panicking) and unwind-safe
//! (if the body panics, the half-mutated buffer is dropped instead of put back). A slot keeps the
//! capacity of the largest use on its thread for the lifetime of the thread.

use std::cell::Cell;
use std::thread::LocalKey;

/// A thread-local reusable `Vec` buffer slot.
pub(crate) type ScratchSlot<T> = LocalKey<Cell<Vec<T>>>;

/// All per-thread query scratch buffers grouped under one TLS key so releasing them is exhaustive.
pub(crate) struct QueryScratch {
    /// A radix filter's needle packed into the block's alphabet or skeleton.
    pub(crate) packed_needle: Cell<Vec<u8>>,
    /// One packed transition word per symbol of a `CONTAINS` NFA.
    pub(crate) nfa_mask: Cell<Vec<u64>>,
    /// One fast-skip start flag per symbol of a `CONTAINS` NFA (`0` = no-op from state 0).
    pub(crate) nfa_start: Cell<Vec<u8>>,
    /// Page-aligned selection mask synthesized for `PageFilter::with_row_range`.
    pub(crate) range_mask: Cell<Vec<u64>>,
}

impl QueryScratch {
    const fn new() -> Self {
        Self {
            packed_needle: Cell::new(Vec::new()),
            nfa_mask: Cell::new(Vec::new()),
            nfa_start: Cell::new(Vec::new()),
            range_mask: Cell::new(Vec::new()),
        }
    }

    #[cfg(test)]
    fn release(&self) {
        // Destructure all fields so adding a buffer without releasing it is a compile error.
        let Self {
            packed_needle,
            nfa_mask,
            nfa_start,
            range_mask,
        } = self;
        drop(packed_needle.take());
        drop(nfa_mask.take());
        drop(nfa_start.take());
        drop(range_mask.take());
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

#[cfg(test)]
pub(crate) fn release_query_thread_scratch() {
    QUERY_SCRATCH.with(QueryScratch::release);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_is_reused_and_reentrant_use_gets_its_own_buffer() {
        release_query_thread_scratch();
        with_query_scratch(
            |scratch| &scratch.packed_needle,
            |buffer| {
                buffer.reserve(1024);
            },
        );
        let reused_capacity = with_query_scratch(
            |scratch| &scratch.packed_needle,
            |outer| {
                let capacity = outer.capacity();
                // A nested use of the same slot sees an empty buffer, not the outer one.
                let nested_capacity =
                    with_query_scratch(|scratch| &scratch.packed_needle, |inner| inner.capacity());
                assert_eq!(nested_capacity, 0);
                capacity
            },
        );
        assert!(reused_capacity >= 1024);
        // The outer buffer, put back last, is the one kept.
        assert!(
            with_query_scratch(|scratch| &scratch.packed_needle, |buffer| buffer.capacity())
                >= 1024
        );
        release_query_thread_scratch();
        assert_eq!(
            with_query_scratch(|scratch| &scratch.packed_needle, |buffer| buffer.capacity()),
            0
        );
    }
}
