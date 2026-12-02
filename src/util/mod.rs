//! Shared leaf utilities with zero dependencies on codec engines or block framing.
//!
//! Submodules:
//! - [`bytes`]: Pure byte primitives (`lcp_len`, `coprime_stride`, FNV-1a, SipHash-2-4-128,
//!   substring search, ASCII case-insensitive helpers).
//! - [`bitmap`]: 64-bit output selection bitmap and Arrow-compatible validity bitmap helpers.
//! - [`crc32c`]: Pure safe-Rust slicing-by-8 CRC32C (Castagnoli) checksum.
//! - [`input`]: Zero-copy columnar row input sources (`SliceRows`, `FlatRows<O>`).
//! - [`wire`]: Checked `WireReader`, `WireSink`/`CountingSink`, and compact `u16`/`u32` array I/O.

pub(crate) mod bitmap;
pub(crate) mod bytes;
pub(crate) mod crc32c;
pub(crate) mod input;
pub(crate) mod wire;
