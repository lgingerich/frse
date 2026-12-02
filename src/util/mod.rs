//! Shared leaf utilities with zero dependencies on codec engines or block framing.
//!
//! Submodules:
//! - [`errors`]: Low-level wire cursor and tag validation errors ([`WireError`](errors::WireError)).
//! - [`bytes`]: Pure byte primitives (`lcp_len`, `coprime_stride`, FNV-1a hashes, substring search).
//! - [`bitmap`]: 64-bit output bitmap helpers used by compressed-domain filters.
//! - [`wire`]: Checked `WireReader`, `WireSink`/`CountingSink`, and compact `u16`/`u32` array I/O.

pub(crate) mod bitmap;
pub(crate) mod bytes;
pub(crate) mod errors;
pub(crate) mod wire;
