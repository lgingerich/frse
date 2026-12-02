//! Thin FFI wrappers around the official upstream C++ libraries:
//! - `cwida/fsst` (`OfficialFsst8`, `OfficialFsst12`)
//! - `Hedi-Chehaidar/optfsst` (`OfficialOptFsst8`, `OfficialOptFsst12`)
//! - `gargiulofrancesco/onpair_cpp` (`OfficialOnPair`)
//!
//! Used ONLY by the benchmark harness so the `vectra` library remains 100% safe Rust
//! (`#![deny(unsafe_code)]`, zero platform intrinsics, zero FFI).

use std::ptr::NonNull;

#[repr(C)]
struct OffFsst8Block {
    _private: [u8; 0],
}

#[repr(C)]
struct OffFsst12Block {
    _private: [u8; 0],
}

#[repr(C)]
struct OffOnPairBlock {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn off_fsst8_encode(
        flat_data: *const u8,
        offsets: *const u32,
        n_rows: usize,
    ) -> *mut OffFsst8Block;
    fn off_optfsst8_encode(
        flat_data: *const u8,
        offsets: *const u32,
        n_rows: usize,
    ) -> *mut OffFsst8Block;
    fn off_fsst8_compressed_bytes(blk: *const OffFsst8Block) -> usize;
    fn off_fsst8_decode_all(
        blk: *const OffFsst8Block,
        out_buf: *mut u8,
        out_cap: usize,
        out_offsets: *mut u32,
    ) -> usize;
    fn off_fsst8_decode_row(
        blk: *const OffFsst8Block,
        row_id: usize,
        out_buf: *mut u8,
        out_cap: usize,
    ) -> usize;
    fn off_fsst8_bench_random_access(
        blk: *const OffFsst8Block,
        row_ids: *const u32,
        n_queries: usize,
        scratch: *mut u8,
        scratch_cap: usize,
    ) -> u64;
    fn off_fsst8_free(blk: *mut OffFsst8Block);

    fn off_fsst12_encode(
        flat_data: *const u8,
        offsets: *const u32,
        n_rows: usize,
    ) -> *mut OffFsst12Block;
    fn off_optfsst12_encode(
        flat_data: *const u8,
        offsets: *const u32,
        n_rows: usize,
    ) -> *mut OffFsst12Block;
    fn off_fsst12_compressed_bytes(blk: *const OffFsst12Block) -> usize;
    fn off_fsst12_decode_all(
        blk: *const OffFsst12Block,
        out_buf: *mut u8,
        out_cap: usize,
        out_offsets: *mut u32,
    ) -> usize;
    fn off_fsst12_decode_row(
        blk: *const OffFsst12Block,
        row_id: usize,
        out_buf: *mut u8,
        out_cap: usize,
    ) -> usize;
    fn off_fsst12_bench_random_access(
        blk: *const OffFsst12Block,
        row_ids: *const u32,
        n_queries: usize,
        scratch: *mut u8,
        scratch_cap: usize,
    ) -> u64;
    fn off_fsst12_free(blk: *mut OffFsst12Block);

    fn off_onpair_encode(
        flat_data: *const u8,
        offsets: *const u32,
        n_rows: usize,
        bits: u8,
    ) -> *mut OffOnPairBlock;
    fn off_onpair_compressed_bytes(blk: *const OffOnPairBlock) -> usize;
    fn off_onpair_decode_all(
        blk: *const OffOnPairBlock,
        out_buf: *mut u8,
        out_offsets: *mut u32,
    ) -> usize;
    fn off_onpair_decode_row(blk: *const OffOnPairBlock, row_id: usize, out_buf: *mut u8) -> usize;
    fn off_onpair_bench_random_access(
        blk: *const OffOnPairBlock,
        row_ids: *const u32,
        n_queries: usize,
        scratch: *mut u8,
    ) -> u64;
    fn off_onpair_contains_count(
        blk: *const OffOnPairBlock,
        needle: *const u8,
        needle_len: usize,
    ) -> usize;
    fn off_onpair_starts_with_count(
        blk: *const OffOnPairBlock,
        prefix: *const u8,
        prefix_len: usize,
    ) -> usize;
    fn off_onpair_equals_count(blk: *const OffOnPairBlock, val: *const u8, val_len: usize)
    -> usize;
    fn off_onpair_free(blk: *mut OffOnPairBlock);
}

pub fn flatten_rows(rows: &[&[u8]]) -> (Vec<u8>, Vec<u32>, usize) {
    let total: usize = rows.iter().map(|r| r.len()).sum();
    let mut flat = Vec::with_capacity(total);
    let mut offsets = Vec::with_capacity(rows.len() + 1);
    let mut max_len = 0usize;
    offsets.push(0u32);
    for &r in rows {
        flat.extend_from_slice(r);
        offsets.push(flat.len() as u32);
        if r.len() > max_len {
            max_len = r.len();
        }
    }
    (flat, offsets, max_len)
}

/// Official `cwida/fsst` (FSST-8) or `Hedi-Chehaidar/optfsst` (OptFSST-8).
pub struct OfficialFsst8 {
    ptr: NonNull<OffFsst8Block>,
    n_rows: usize,
    total_raw: usize,
    max_row_len: usize,
}

impl OfficialFsst8 {
    pub fn encode_fsst(rows: &[&[u8]]) -> Self {
        Self::encode_inner(rows, false)
    }

    pub fn encode_optfsst(rows: &[&[u8]]) -> Self {
        Self::encode_inner(rows, true)
    }

    #[allow(clippy::expect_used)]
    pub fn encode_flat(flat: &[u8], offsets: &[u32], max_row_len: usize, use_opt: bool) -> Self {
        let n_rows = offsets.len().saturating_sub(1);
        let raw_ptr = unsafe {
            if use_opt {
                off_optfsst8_encode(flat.as_ptr(), offsets.as_ptr(), n_rows)
            } else {
                off_fsst8_encode(flat.as_ptr(), offsets.as_ptr(), n_rows)
            }
        };
        Self {
            ptr: NonNull::new(raw_ptr).expect("off_fsst8_encode returned null"),
            n_rows,
            total_raw: *offsets.last().unwrap_or(&0) as usize,
            max_row_len,
        }
    }

    fn encode_inner(rows: &[&[u8]], use_opt: bool) -> Self {
        let (flat, offsets, max_row_len) = flatten_rows(rows);
        Self::encode_flat(&flat, &offsets, max_row_len, use_opt)
    }

    pub fn compressed_bytes(&self) -> usize {
        unsafe { off_fsst8_compressed_bytes(self.ptr.as_ptr()) }
    }

    pub fn decode_all(&self, out: &mut Vec<u8>, out_offsets: &mut Vec<u32>) {
        let cap = self.total_raw + 64;
        if out.len() < cap {
            out.resize(cap, 0);
        }
        out_offsets.resize(self.n_rows + 1, 0);
        let written = unsafe {
            off_fsst8_decode_all(
                self.ptr.as_ptr(),
                out.as_mut_ptr(),
                cap,
                out_offsets.as_mut_ptr(),
            )
        };
        out.truncate(written);
    }

    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        let cap = self.max_row_len + 64;
        if out.len() < cap {
            out.resize(cap, 0);
        }
        let len = unsafe { off_fsst8_decode_row(self.ptr.as_ptr(), row_id, out.as_mut_ptr(), cap) };
        out.truncate(len);
    }

    pub fn bench_random_access(&self, row_ids: &[u32], scratch: &mut Vec<u8>) -> u64 {
        let cap = self.max_row_len + 64;
        if scratch.len() < cap {
            scratch.resize(cap, 0);
        }
        unsafe {
            off_fsst8_bench_random_access(
                self.ptr.as_ptr(),
                row_ids.as_ptr(),
                row_ids.len(),
                scratch.as_mut_ptr(),
                cap,
            )
        }
    }
}

impl Drop for OfficialFsst8 {
    fn drop(&mut self) {
        unsafe { off_fsst8_free(self.ptr.as_ptr()) };
    }
}

/// Official `cwida/fsst` (FSST-12) or `Hedi-Chehaidar/optfsst` (OptFSST-12).
pub struct OfficialFsst12 {
    ptr: NonNull<OffFsst12Block>,
    n_rows: usize,
    total_raw: usize,
    max_row_len: usize,
}

impl OfficialFsst12 {
    pub fn encode_fsst12(rows: &[&[u8]]) -> Self {
        Self::encode_inner(rows, false)
    }

    pub fn encode_optfsst12(rows: &[&[u8]]) -> Self {
        Self::encode_inner(rows, true)
    }

    #[allow(clippy::expect_used)]
    pub fn encode_flat(flat: &[u8], offsets: &[u32], max_row_len: usize, use_opt: bool) -> Self {
        let n_rows = offsets.len().saturating_sub(1);
        let raw_ptr = unsafe {
            if use_opt {
                off_optfsst12_encode(flat.as_ptr(), offsets.as_ptr(), n_rows)
            } else {
                off_fsst12_encode(flat.as_ptr(), offsets.as_ptr(), n_rows)
            }
        };
        Self {
            ptr: NonNull::new(raw_ptr).expect("off_fsst12_encode returned null"),
            n_rows,
            total_raw: *offsets.last().unwrap_or(&0) as usize,
            max_row_len,
        }
    }

    fn encode_inner(rows: &[&[u8]], use_opt: bool) -> Self {
        let (flat, offsets, max_row_len) = flatten_rows(rows);
        Self::encode_flat(&flat, &offsets, max_row_len, use_opt)
    }

    pub fn compressed_bytes(&self) -> usize {
        unsafe { off_fsst12_compressed_bytes(self.ptr.as_ptr()) }
    }

    pub fn decode_all(&self, out: &mut Vec<u8>, out_offsets: &mut Vec<u32>) {
        let cap = self.total_raw + 64;
        if out.len() < cap {
            out.resize(cap, 0);
        }
        out_offsets.resize(self.n_rows + 1, 0);
        let written = unsafe {
            off_fsst12_decode_all(
                self.ptr.as_ptr(),
                out.as_mut_ptr(),
                cap,
                out_offsets.as_mut_ptr(),
            )
        };
        out.truncate(written);
    }

    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        let cap = self.max_row_len + 64;
        if out.len() < cap {
            out.resize(cap, 0);
        }
        let len =
            unsafe { off_fsst12_decode_row(self.ptr.as_ptr(), row_id, out.as_mut_ptr(), cap) };
        out.truncate(len);
    }

    pub fn bench_random_access(&self, row_ids: &[u32], scratch: &mut Vec<u8>) -> u64 {
        let cap = self.max_row_len + 64;
        if scratch.len() < cap {
            scratch.resize(cap, 0);
        }
        unsafe {
            off_fsst12_bench_random_access(
                self.ptr.as_ptr(),
                row_ids.as_ptr(),
                row_ids.len(),
                scratch.as_mut_ptr(),
                cap,
            )
        }
    }
}

impl Drop for OfficialFsst12 {
    fn drop(&mut self) {
        unsafe { off_fsst12_free(self.ptr.as_ptr()) };
    }
}

/// Official `gargiulofrancesco/onpair_cpp` (`bits = 16` or `bits = 12`).
pub struct OfficialOnPair {
    ptr: NonNull<OffOnPairBlock>,
    n_rows: usize,
    total_raw: usize,
    max_row_len: usize,
}

impl OfficialOnPair {
    pub fn encode(rows: &[&[u8]], bits: u8) -> Self {
        let (flat, offsets, max_row_len) = flatten_rows(rows);
        Self::encode_flat(&flat, &offsets, max_row_len, bits)
    }

    #[allow(clippy::expect_used)]
    pub fn encode_flat(flat: &[u8], offsets: &[u32], max_row_len: usize, bits: u8) -> Self {
        let n_rows = offsets.len().saturating_sub(1);
        let raw_ptr = unsafe { off_onpair_encode(flat.as_ptr(), offsets.as_ptr(), n_rows, bits) };
        Self {
            ptr: NonNull::new(raw_ptr).expect("off_onpair_encode returned null"),
            n_rows,
            total_raw: *offsets.last().unwrap_or(&0) as usize,
            max_row_len,
        }
    }

    pub fn compressed_bytes(&self) -> usize {
        unsafe { off_onpair_compressed_bytes(self.ptr.as_ptr()) }
    }

    pub fn decode_all(&self, out: &mut Vec<u8>, out_offsets: &mut Vec<u32>) {
        let cap = self.total_raw + 64;
        if out.len() < cap {
            out.resize(cap, 0);
        }
        out_offsets.resize(self.n_rows + 1, 0);
        let written = unsafe {
            off_onpair_decode_all(
                self.ptr.as_ptr(),
                out.as_mut_ptr(),
                out_offsets.as_mut_ptr(),
            )
        };
        out.truncate(written);
    }

    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        let cap = self.max_row_len + 64;
        if out.len() < cap {
            out.resize(cap, 0);
        }
        let len = unsafe { off_onpair_decode_row(self.ptr.as_ptr(), row_id, out.as_mut_ptr()) };
        out.truncate(len);
    }

    pub fn bench_random_access(&self, row_ids: &[u32], scratch: &mut Vec<u8>) -> u64 {
        let cap = self.max_row_len + 64;
        if scratch.len() < cap {
            scratch.resize(cap, 0);
        }
        unsafe {
            off_onpair_bench_random_access(
                self.ptr.as_ptr(),
                row_ids.as_ptr(),
                row_ids.len(),
                scratch.as_mut_ptr(),
            )
        }
    }

    pub fn contains_count(&self, needle: &[u8]) -> usize {
        unsafe { off_onpair_contains_count(self.ptr.as_ptr(), needle.as_ptr(), needle.len()) }
    }

    pub fn starts_with_count(&self, prefix: &[u8]) -> usize {
        unsafe { off_onpair_starts_with_count(self.ptr.as_ptr(), prefix.as_ptr(), prefix.len()) }
    }

    pub fn equals_count(&self, val: &[u8]) -> usize {
        unsafe { off_onpair_equals_count(self.ptr.as_ptr(), val.as_ptr(), val.len()) }
    }
}

impl Drop for OfficialOnPair {
    fn drop(&mut self) {
        unsafe { off_onpair_free(self.ptr.as_ptr()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn official_cpp_baselines_roundtrip_and_search() {
        let rows: Vec<&[u8]> = vec![
            b"https://shop.example.com/v2/orders/cart/1042",
            b"https://shop.example.com/v2/orders/cart/1099",
            b"https://shop.example.com/v2/orders/ship/2088",
            b"550e8400-e29b-41d4-a716-446655440000",
            b"",
            b"hello world from VLDB benchmark",
        ];
        let mut out = Vec::new();
        let mut offs = Vec::new();
        let mut row_buf = Vec::new();

        for use_opt in [false, true] {
            let b8 = if use_opt {
                OfficialFsst8::encode_optfsst(&rows)
            } else {
                OfficialFsst8::encode_fsst(&rows)
            };
            b8.decode_all(&mut out, &mut offs);
            for (i, &r) in rows.iter().enumerate() {
                assert_eq!(&out[offs[i] as usize..offs[i + 1] as usize], r);
                b8.decode_row(i, &mut row_buf);
                assert_eq!(row_buf.as_slice(), r);
            }

            let b12 = if use_opt {
                OfficialFsst12::encode_optfsst12(&rows)
            } else {
                OfficialFsst12::encode_fsst12(&rows)
            };
            b12.decode_all(&mut out, &mut offs);
            for (i, &r) in rows.iter().enumerate() {
                assert_eq!(&out[offs[i] as usize..offs[i + 1] as usize], r);
                b12.decode_row(i, &mut row_buf);
                assert_eq!(row_buf.as_slice(), r);
            }
        }

        let op = OfficialOnPair::encode(&rows, 16);
        op.decode_all(&mut out, &mut offs);
        for (i, &r) in rows.iter().enumerate() {
            assert_eq!(&out[offs[i] as usize..offs[i + 1] as usize], r);
            op.decode_row(i, &mut row_buf);
            assert_eq!(row_buf.as_slice(), r);
        }
        assert_eq!(op.contains_count(b"cart"), 2);
        assert_eq!(op.starts_with_count(b"https://shop"), 3);
        assert_eq!(op.equals_count(b"hello world from VLDB benchmark"), 1);
    }
}
