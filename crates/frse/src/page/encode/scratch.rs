//! Reusable per-encoder heap workspaces shared across Stage 2 (`Symbol` / `RowLz` residual
//! encoding) and size estimation.

use crate::codecs::row_lz::RowLzScratch;
use crate::codecs::symbol::EncodeScratch;

/// Maximum retained element capacity for `PageEncodeScratch::{token_offsets, comp_offsets}`
/// (`128K * 4 B = 512 KiB`, covering 122K-row DuckDB row groups without per-page reallocation).
pub(super) const SCRATCH_OFFSETS_RETAIN_MAX: usize = 128 * 1024;
/// Maximum retained byte capacity for `PageEncodeScratch::row_lz_payload` (`1 MiB`, covering
/// standard 1 MiB pages while releasing multi-hundred-MiB transient spikes on exit).
pub(super) const SCRATCH_ROW_LZ_PAYLOAD_RETAIN_MAX: usize = 1024 * 1024;

/// Reusable per-encoder heap workspaces across Stage 2 (`Symbol` training/encoding, transient
/// offset/payload buffers, and `RowLz` preset-dictionary/hash tables).
///
/// Sub-workspaces allocate lazily on first use so stateless `FrseCodec::encode` calls on `Radix` /
/// `Empty` / `Raw` blocks pay zero scratch allocation.
#[derive(Debug, Default)]
pub(super) struct PageEncodeScratch {
    pub(super) symbol: EncodeScratch,
    pub(super) token_offsets: Vec<u32>,
    pub(super) comp_offsets: Vec<u32>,
    pub(super) row_lz_payload: Vec<u8>,
    row_lz: Option<Box<RowLzScratch>>,
}

impl PageEncodeScratch {
    #[inline]
    pub(super) fn row_lz_parts_mut(&mut self) -> (&mut RowLzScratch, &mut Vec<u32>, &mut Vec<u8>) {
        let row_lz = self
            .row_lz
            .get_or_insert_with(|| Box::new(RowLzScratch::new()));
        (row_lz, &mut self.comp_offsets, &mut self.row_lz_payload)
    }

    #[inline]
    pub(super) fn trim_offsets(buf: &mut Vec<u32>) {
        buf.clear();
        if buf.capacity() > SCRATCH_OFFSETS_RETAIN_MAX {
            buf.shrink_to(SCRATCH_OFFSETS_RETAIN_MAX);
        }
    }

    #[inline]
    pub(super) fn trim_row_lz_payload(buf: &mut Vec<u8>) {
        buf.clear();
        if buf.capacity() > SCRATCH_ROW_LZ_PAYLOAD_RETAIN_MAX {
            buf.shrink_to(SCRATCH_ROW_LZ_PAYLOAD_RETAIN_MAX);
        }
    }
}
