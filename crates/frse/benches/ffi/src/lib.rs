//! Thin FFI wrappers around the official upstream C++ libraries:
//! - `cwida/fsst` (`OfficialFsst8`, `OfficialFsst12`)
//! - `Hedi-Chehaidar/optfsst` (`OfficialOptFsst8`, `OfficialOptFsst12`)
//! - `gargiulofrancesco/onpair_cpp` (`OfficialOnPair`)
//!
//! Used ONLY by the benchmark harness so the `frse` library remains 100% safe Rust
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
        num_rows: usize,
    ) -> *mut OffFsst8Block;
    fn off_optfsst8_encode(
        flat_data: *const u8,
        offsets: *const u32,
        num_rows: usize,
    ) -> *mut OffFsst8Block;
    fn off_fsst8_compressed_bytes(block: *const OffFsst8Block) -> usize;
    fn off_fsst8_decode_all(
        block: *const OffFsst8Block,
        out_buf: *mut u8,
        out_cap: usize,
        out_offsets: *mut u32,
    ) -> usize;
    fn off_fsst8_decode_row(
        block: *const OffFsst8Block,
        row_id: usize,
        out_buf: *mut u8,
        out_cap: usize,
    ) -> usize;
    fn off_fsst8_bench_random_access(
        block: *const OffFsst8Block,
        row_ids: *const u32,
        num_queries: usize,
        scratch: *mut u8,
        scratch_cap: usize,
    ) -> u64;
    fn off_fsst8_free(block: *mut OffFsst8Block);

    fn off_fsst12_encode(
        flat_data: *const u8,
        offsets: *const u32,
        num_rows: usize,
    ) -> *mut OffFsst12Block;
    fn off_optfsst12_encode(
        flat_data: *const u8,
        offsets: *const u32,
        num_rows: usize,
    ) -> *mut OffFsst12Block;
    fn off_fsst12_compressed_bytes(block: *const OffFsst12Block) -> usize;
    fn off_fsst12_decode_all(
        block: *const OffFsst12Block,
        out_buf: *mut u8,
        out_cap: usize,
        out_offsets: *mut u32,
    ) -> usize;
    fn off_fsst12_decode_row(
        block: *const OffFsst12Block,
        row_id: usize,
        out_buf: *mut u8,
        out_cap: usize,
    ) -> usize;
    fn off_fsst12_bench_random_access(
        block: *const OffFsst12Block,
        row_ids: *const u32,
        num_queries: usize,
        scratch: *mut u8,
        scratch_cap: usize,
    ) -> u64;
    fn off_fsst12_free(block: *mut OffFsst12Block);

    fn off_onpair_encode(
        flat_data: *const u8,
        offsets: *const u32,
        num_rows: usize,
        bits: u8,
    ) -> *mut OffOnPairBlock;
    fn off_onpair_compressed_bytes(block: *const OffOnPairBlock) -> usize;
    fn off_onpair_decode_all(
        block: *const OffOnPairBlock,
        out_buf: *mut u8,
        out_offsets: *mut u32,
    ) -> usize;
    fn off_onpair_decode_row(
        block: *const OffOnPairBlock,
        row_id: usize,
        out_buf: *mut u8,
    ) -> usize;
    fn off_onpair_bench_random_access(
        block: *const OffOnPairBlock,
        row_ids: *const u32,
        num_queries: usize,
        scratch: *mut u8,
    ) -> u64;
    fn off_onpair_contains_count(
        block: *const OffOnPairBlock,
        needle: *const u8,
        needle_len: usize,
    ) -> usize;
    fn off_onpair_starts_with_count(
        block: *const OffOnPairBlock,
        prefix: *const u8,
        prefix_len: usize,
    ) -> usize;
    fn off_onpair_equals_count(
        block: *const OffOnPairBlock,
        value: *const u8,
        value_len: usize,
    ) -> usize;
    fn off_onpair_free(block: *mut OffOnPairBlock);
}

pub fn flatten_rows(rows: &[&[u8]]) -> (Vec<u8>, Vec<u32>, usize) {
    let total_bytes: usize = rows.iter().map(|row| row.len()).sum();
    let mut flat = Vec::with_capacity(total_bytes);
    let mut offsets = Vec::with_capacity(rows.len() + 1);
    let mut max_len = 0usize;
    offsets.push(0u32);
    for &row in rows {
        flat.extend_from_slice(row);
        offsets.push(flat.len() as u32);
        if row.len() > max_len {
            max_len = row.len();
        }
    }
    (flat, offsets, max_len)
}

/// Official `cwida/fsst` (FSST-8) or `Hedi-Chehaidar/optfsst` (OptFSST-8).
pub struct OfficialFsst8 {
    ptr: NonNull<OffFsst8Block>,
    num_rows: usize,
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
        let num_rows = offsets.len().saturating_sub(1);
        let raw_ptr = unsafe {
            if use_opt {
                off_optfsst8_encode(flat.as_ptr(), offsets.as_ptr(), num_rows)
            } else {
                off_fsst8_encode(flat.as_ptr(), offsets.as_ptr(), num_rows)
            }
        };
        Self {
            ptr: NonNull::new(raw_ptr).expect("off_fsst8_encode returned null"),
            num_rows,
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
        let capacity = self.total_raw + 64;
        if out.len() < capacity {
            out.resize(capacity, 0);
        }
        out_offsets.resize(self.num_rows + 1, 0);
        let written = unsafe {
            off_fsst8_decode_all(
                self.ptr.as_ptr(),
                out.as_mut_ptr(),
                capacity,
                out_offsets.as_mut_ptr(),
            )
        };
        out.truncate(written);
    }

    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        let capacity = self.max_row_len + 64;
        if out.len() < capacity {
            out.resize(capacity, 0);
        }
        let len =
            unsafe { off_fsst8_decode_row(self.ptr.as_ptr(), row_id, out.as_mut_ptr(), capacity) };
        out.truncate(len);
    }

    pub fn bench_random_access(&self, row_ids: &[u32], scratch: &mut Vec<u8>) -> u64 {
        let capacity = self.max_row_len + 64;
        if scratch.len() < capacity {
            scratch.resize(capacity, 0);
        }
        unsafe {
            off_fsst8_bench_random_access(
                self.ptr.as_ptr(),
                row_ids.as_ptr(),
                row_ids.len(),
                scratch.as_mut_ptr(),
                capacity,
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
    num_rows: usize,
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
        let num_rows = offsets.len().saturating_sub(1);
        let raw_ptr = unsafe {
            if use_opt {
                off_optfsst12_encode(flat.as_ptr(), offsets.as_ptr(), num_rows)
            } else {
                off_fsst12_encode(flat.as_ptr(), offsets.as_ptr(), num_rows)
            }
        };
        Self {
            ptr: NonNull::new(raw_ptr).expect("off_fsst12_encode returned null"),
            num_rows,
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
        let capacity = self.total_raw + 64;
        if out.len() < capacity {
            out.resize(capacity, 0);
        }
        out_offsets.resize(self.num_rows + 1, 0);
        let written = unsafe {
            off_fsst12_decode_all(
                self.ptr.as_ptr(),
                out.as_mut_ptr(),
                capacity,
                out_offsets.as_mut_ptr(),
            )
        };
        out.truncate(written);
    }

    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        let capacity = self.max_row_len + 64;
        if out.len() < capacity {
            out.resize(capacity, 0);
        }
        let len =
            unsafe { off_fsst12_decode_row(self.ptr.as_ptr(), row_id, out.as_mut_ptr(), capacity) };
        out.truncate(len);
    }

    pub fn bench_random_access(&self, row_ids: &[u32], scratch: &mut Vec<u8>) -> u64 {
        let capacity = self.max_row_len + 64;
        if scratch.len() < capacity {
            scratch.resize(capacity, 0);
        }
        unsafe {
            off_fsst12_bench_random_access(
                self.ptr.as_ptr(),
                row_ids.as_ptr(),
                row_ids.len(),
                scratch.as_mut_ptr(),
                capacity,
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
    num_rows: usize,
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
        let num_rows = offsets.len().saturating_sub(1);
        let raw_ptr = unsafe { off_onpair_encode(flat.as_ptr(), offsets.as_ptr(), num_rows, bits) };
        Self {
            ptr: NonNull::new(raw_ptr).expect("off_onpair_encode returned null"),
            num_rows,
            total_raw: *offsets.last().unwrap_or(&0) as usize,
            max_row_len,
        }
    }

    pub fn compressed_bytes(&self) -> usize {
        unsafe { off_onpair_compressed_bytes(self.ptr.as_ptr()) }
    }

    pub fn decode_all(&self, out: &mut Vec<u8>, out_offsets: &mut Vec<u32>) {
        let capacity = self.total_raw + 64;
        if out.len() < capacity {
            out.resize(capacity, 0);
        }
        out_offsets.resize(self.num_rows + 1, 0);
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
        let capacity = self.max_row_len + 64;
        if out.len() < capacity {
            out.resize(capacity, 0);
        }
        let len = unsafe { off_onpair_decode_row(self.ptr.as_ptr(), row_id, out.as_mut_ptr()) };
        out.truncate(len);
    }

    pub fn bench_random_access(&self, row_ids: &[u32], scratch: &mut Vec<u8>) -> u64 {
        let capacity = self.max_row_len + 64;
        if scratch.len() < capacity {
            scratch.resize(capacity, 0);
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

    pub fn equals_count(&self, value: &[u8]) -> usize {
        unsafe { off_onpair_equals_count(self.ptr.as_ptr(), value.as_ptr(), value.len()) }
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
        let mut decoded_data = Vec::new();
        let mut offsets = Vec::new();
        let mut row_buf = Vec::new();

        for use_opt in [false, true] {
            let block8 = if use_opt {
                OfficialFsst8::encode_optfsst(&rows)
            } else {
                OfficialFsst8::encode_fsst(&rows)
            };
            block8.decode_all(&mut decoded_data, &mut offsets);
            for (row_idx, &row) in rows.iter().enumerate() {
                assert_eq!(
                    &decoded_data[offsets[row_idx] as usize..offsets[row_idx + 1] as usize],
                    row
                );
                block8.decode_row(row_idx, &mut row_buf);
                assert_eq!(row_buf.as_slice(), row);
            }

            let block12 = if use_opt {
                OfficialFsst12::encode_optfsst12(&rows)
            } else {
                OfficialFsst12::encode_fsst12(&rows)
            };
            block12.decode_all(&mut decoded_data, &mut offsets);
            for (row_idx, &row) in rows.iter().enumerate() {
                assert_eq!(
                    &decoded_data[offsets[row_idx] as usize..offsets[row_idx + 1] as usize],
                    row
                );
                block12.decode_row(row_idx, &mut row_buf);
                assert_eq!(row_buf.as_slice(), row);
            }
        }

        let onpair_block = OfficialOnPair::encode(&rows, 16);
        onpair_block.decode_all(&mut decoded_data, &mut offsets);
        for (row_idx, &row) in rows.iter().enumerate() {
            assert_eq!(
                &decoded_data[offsets[row_idx] as usize..offsets[row_idx + 1] as usize],
                row
            );
            onpair_block.decode_row(row_idx, &mut row_buf);
            assert_eq!(row_buf.as_slice(), row);
        }
        assert_eq!(onpair_block.contains_count(b"cart"), 2);
        assert_eq!(onpair_block.starts_with_count(b"https://shop"), 3);
        assert_eq!(
            onpair_block.equals_count(b"hello world from VLDB benchmark"),
            1
        );
    }
}
