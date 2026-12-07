//! Thread-local reusable buffers for per-call query scratch.
//!
//! Each slot holds one `Vec` that a call takes out, uses, and puts back, so repeated queries on
//! a thread reuse its capacity instead of allocating. Taking the `Vec` (rather than borrowing a
//! `RefCell`) keeps re-entrancy safe: a nested call on the same slot, e.g. from a user predicate
//! or hasher, finds an empty `Vec` and grows its own, and the buffer put back last is kept.
//! A slot keeps the capacity of the largest use on its thread until
//! [`release_thread_scratch`](crate::release_thread_scratch) frees it.

use std::cell::Cell;
use std::thread::LocalKey;

/// A thread-local reusable buffer slot.
pub(crate) type ScratchSlot<T> = LocalKey<Cell<Vec<T>>>;

thread_local! {
    /// One decoded row longer than the stack row buffer.
    pub(crate) static ROW_SCRATCH: Cell<Vec<u8>> = const { Cell::new(Vec::new()) };
    /// The second decoded row of a two-row compare (`row_eq`, `compare_rows`).
    pub(crate) static PAIR_ROW_SCRATCH: Cell<Vec<u8>> = const { Cell::new(Vec::new()) };
    /// Decoded bytes of one streaming row batch.
    pub(crate) static BATCH_BYTES_SCRATCH: Cell<Vec<u8>> = const { Cell::new(Vec::new()) };
    /// Row end offsets of one streaming row batch.
    pub(crate) static BATCH_OFFSETS_SCRATCH: Cell<Vec<u32>> = const { Cell::new(Vec::new()) };
    /// The exclusive upper bound of a prefix range (`next_prefix_upper_bound`).
    pub(crate) static BOUND_SCRATCH: Cell<Vec<u8>> = const { Cell::new(Vec::new()) };
    /// A radix filter's needle packed into the block's alphabet or skeleton.
    pub(crate) static PACKED_NEEDLE_SCRATCH: Cell<Vec<u8>> = const { Cell::new(Vec::new()) };
    /// One hash per `WholeDictionary` anchor (`hash_all_with`).
    pub(crate) static ANCHOR_HASH_SCRATCH: Cell<Vec<u64>> = const { Cell::new(Vec::new()) };
    /// One predicate result per `WholeDictionary` anchor.
    pub(crate) static ANCHOR_FLAG_SCRATCH: Cell<Vec<bool>> = const { Cell::new(Vec::new()) };
    /// One NFA tail state per prefix-frame anchor (`filter_contains`).
    pub(crate) static ANCHOR_STATE_SCRATCH: Cell<Vec<u32>> = const { Cell::new(Vec::new()) };
    /// Two match ends per prefix-frame anchor (`filter_contains`).
    pub(crate) static ANCHOR_END_SCRATCH: Cell<Vec<usize>> = const { Cell::new(Vec::new()) };
    /// One packed transition word per symbol of a `CONTAINS` NFA.
    pub(crate) static NFA_MASK_SCRATCH: Cell<Vec<u64>> = const { Cell::new(Vec::new()) };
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

/// Free the buffer in `slot` on the calling thread.
pub(crate) fn release_scratch<T: 'static>(slot: &'static ScratchSlot<T>) {
    drop(slot.take());
}

/// Free every query scratch buffer in this module on the calling thread.
pub(crate) fn release_query_thread_scratch() {
    release_scratch(&ROW_SCRATCH);
    release_scratch(&PAIR_ROW_SCRATCH);
    release_scratch(&BATCH_BYTES_SCRATCH);
    release_scratch(&BATCH_OFFSETS_SCRATCH);
    release_scratch(&BOUND_SCRATCH);
    release_scratch(&PACKED_NEEDLE_SCRATCH);
    release_scratch(&ANCHOR_HASH_SCRATCH);
    release_scratch(&ANCHOR_FLAG_SCRATCH);
    release_scratch(&ANCHOR_STATE_SCRATCH);
    release_scratch(&ANCHOR_END_SCRATCH);
    release_scratch(&NFA_MASK_SCRATCH);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_is_reused_and_reentrant_use_gets_its_own_buffer() {
        release_scratch(&ROW_SCRATCH);
        with_scratch(&ROW_SCRATCH, |buffer| buffer.reserve(1024));
        let reused_capacity = with_scratch(&ROW_SCRATCH, |outer| {
            let capacity = outer.capacity();
            // A nested use of the same slot sees an empty buffer, not the outer one.
            let nested_capacity = with_scratch(&ROW_SCRATCH, |inner| inner.capacity());
            assert_eq!(nested_capacity, 0);
            capacity
        });
        assert!(reused_capacity >= 1024);
        // The outer buffer, put back last, is the one kept.
        assert!(with_scratch(&ROW_SCRATCH, |buffer| buffer.capacity()) >= 1024);
        release_query_thread_scratch();
        assert_eq!(with_scratch(&ROW_SCRATCH, |buffer| buffer.capacity()), 0);
    }
}
