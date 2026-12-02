//! Exact `VCT1` wire serialization and hardened untrusted deserialization.
//!
//! Every length, offset, tag, anchor ID, prefix length, and compressed symbol code is validated
//! before allocation or decoding so malformed wire inputs always return a typed [`CodecError`].

use std::collections::HashSet;

use super::{AnchorMode, ResidualMode, VectraBlock, WIRE_MAGIC, fnv1a_64};
use crate::config::{AblationFlags, CodecError};
use crate::mini_block::{MiniBlockIds, PACKED_GROUP};
use crate::radix::{RadixModel, SkeletonTemplate, nibbles_canonical, radix64_canonical};
use crate::sym::{SeedDictionary, SymDict};
use crate::wire::{
    WireReader, compact_u32_lens_bytes, compact_u32_slice_bytes, read_compact_u32_lens,
    read_compact_u32_slice, write_compact_u32_lens, write_compact_u32_slice,
};

impl VectraBlock {
    /// Serialize this block into an exact, self-contained `VCT1` wire byte vector.
    ///
    /// Guaranteed invariant: `self.to_bytes().len() == self.compressed_bytes()`.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.wire_bytes.max(64));
        out.extend_from_slice(&WIRE_MAGIC);
        let flags = (self.anchor_mode as u8)
            | (u8::from(self.anchor_wire_compressed) << 2)
            | (u8::from(self.uses_external_seed) << 3)
            | (u8::from(self.radix.has_alpha16) << 4)
            | (u8::from(self.radix.has_alpha64) << 5)
            | (u8::from(self.radix.skeleton.active) << 6);
        out.push(flags);
        out.extend_from_slice(&(self.num_rows as u32).to_le_bytes());

        // Symbol dictionary (elided when referencing a shared external `SeedDictionary`).
        if !self.uses_external_seed {
            self.sym_dict.write_wire(&mut out);
        }

        // Active algebraic radix metadata.
        if self.radix.has_alpha16 {
            out.extend_from_slice(&self.radix.alpha16);
        }
        if self.radix.has_alpha64 {
            out.extend_from_slice(&self.radix.alpha64);
        }
        if self.radix.skeleton.active {
            out.push(self.radix.skeleton.total_len);
            out.extend_from_slice(&self.radix.skeleton.const_mask.to_le_bytes());
            let mut m = self.radix.skeleton.const_mask;
            while m != 0 {
                let p = m.trailing_zeros() as usize;
                out.push(self.radix.skeleton.template_bytes[p]);
                m &= m - 1;
            }
        }

        // Anchor table (`WholeDict` / `Stride8Prefix` / `MinedPrefix`).
        if self.anchor_mode != AnchorMode::Direct {
            let n_anc = self.anchor_offsets.len().saturating_sub(1);
            out.extend_from_slice(&(n_anc as u32).to_le_bytes());
            write_compact_u32_lens(&self.anchor_offsets, &mut out);
            out.extend_from_slice(&(self.anchor_wire_payload.len() as u32).to_le_bytes());
            out.extend_from_slice(&self.anchor_wire_payload);
        }

        if self.anchor_mode == AnchorMode::WholeDict {
            if let Some(mini) = &self.whole_ids {
                mini.write_wire(&mut out);
            }
            return out;
        }

        // Non-WholeDict row metadata.
        write_compact_u32_slice(&self.row_lens, &mut out);

        if self.anchor_mode == AnchorMode::Stride8Prefix {
            let max_p = self.row_prefix_len.iter().copied().max().unwrap_or(0);
            if max_p < 256 {
                out.push(1);
                out.extend(self.row_prefix_len.iter().map(|&p| p as u8));
            } else {
                out.push(2);
                for &p in &self.row_prefix_len {
                    out.extend_from_slice(&p.to_le_bytes());
                }
            }
        } else if self.anchor_mode == AnchorMode::MinedPrefix {
            out.extend_from_slice(&self.row_anchor_id);
        }

        // Residual modes: 1B when uniform, else 4-bit packed.
        if let Some(um) = self.uniform_mode {
            out.push(0x80 | (um as u8));
        } else {
            out.push(0);
            let (pairs, rem) = self.row_modes.as_chunks::<2>();
            for &[m0, m1] in pairs {
                out.push((m0 as u8) | ((m1 as u8) << 4));
            }
            if let &[last] = rem {
                out.push(last as u8);
            }
        }

        // Compact payload lengths per row (elided when `sym_dict.n_syms == 0` because every
        // Radix/Raw/Empty payload length is deterministic from `(mode, residual_len)`).
        if self.sym_dict.n_syms > 0 {
            write_compact_u32_lens(&self.row_payload_offsets, &mut out);
        }
        let raw_payload_len = self.row_payload_offsets[self.num_rows] as usize;
        out.extend_from_slice(&(raw_payload_len as u32).to_le_bytes());
        out.extend_from_slice(&self.payload[..raw_payload_len]);
        out
    }

    /// Deserialize and structurally validate a [`VectraBlock`] from wire bytes produced by
    /// [`VectraBlock::to_bytes`].
    ///
    /// Returns a typed [`CodecError`] on any truncated, corrupted, inconsistent, trailing, or
    /// non-canonical input (anything [`VectraBlock::to_bytes`] would not emit) without panicking.
    /// Allocation is proportional to the input length, except that `WholeDict` per-row length and
    /// offset tables grow with the declared row count (8 bytes per row, while a run of identical
    /// rows costs about 1 wire byte per 64 rows).
    ///
    /// The returned block always uses the default (all-enabled) decode and query paths:
    /// [`AblationFlags`](crate::AblationFlags) are encode-session research toggles and are not
    /// stored on the wire.
    pub fn from_bytes(
        buf: &[u8],
        external_seed: Option<&SeedDictionary>,
    ) -> Result<Self, CodecError> {
        if buf.len() < 9 || buf[0..4] != WIRE_MAGIC {
            return Err(CodecError::InvalidHeader);
        }
        let mut reader = WireReader::new(buf);
        let _magic = reader.read_array::<4>()?;
        let flags = reader.read_u8()?;
        if (flags & 0x80) != 0 {
            return Err(CodecError::InvalidHeader);
        }
        let anchor_mode = AnchorMode::try_from(flags & 3)?;
        let anchor_wire_compressed = ((flags >> 2) & 1) != 0;
        let uses_external_seed = ((flags >> 3) & 1) != 0;
        let has_alpha16 = ((flags >> 4) & 1) != 0;
        let has_alpha64 = ((flags >> 5) & 1) != 0;
        let has_skel = ((flags >> 6) & 1) != 0;
        if anchor_mode == AnchorMode::Direct && anchor_wire_compressed {
            return Err(CodecError::CorruptBlock {
                detail: "Direct block cannot have compressed anchor payload",
            });
        }
        if has_skel && !has_alpha16 {
            return Err(CodecError::CorruptBlock {
                detail: "skeleton template requires alpha16",
            });
        }
        let num_rows = reader.read_u32_le()? as usize;

        let sym_dict = if uses_external_seed {
            let Some(seed) = external_seed else {
                return Err(CodecError::MissingExternalSeed);
            };
            seed.dict.clone()
        } else {
            SymDict::read_wire(&mut reader)?
        };

        let alpha16 = if has_alpha16 {
            reader.read_array::<16>()?
        } else {
            [0u8; 16]
        };
        let alpha64 = if has_alpha64 {
            reader.read_array::<64>()?
        } else {
            [0u8; 64]
        };
        let skeleton = if has_skel {
            SkeletonTemplate::read_wire(&mut reader)?
        } else {
            SkeletonTemplate::default()
        };
        let radix = RadixModel::from_wire(has_alpha16, alpha16, has_alpha64, alpha64, skeleton);

        let mut anchor_offsets = vec![0u32];
        let mut anchor_data = vec![0u8; 64];
        let mut anchor_wire_payload = Vec::new();
        let mut anchor_hashes = Vec::new();
        let mut n_anc = 0usize;

        if anchor_mode != AnchorMode::Direct {
            n_anc = reader.read_u32_le()? as usize;
            anchor_offsets = read_compact_u32_lens(&mut reader, n_anc)?;
            let wlen = reader.read_u32_le()? as usize;
            anchor_wire_payload = reader.read_bytes(wlen)?.to_vec();
            let raw_anc_len = anchor_offsets[n_anc] as usize;

            if anchor_wire_compressed {
                // Validate before allocating to prevent OOM from a bogus `raw_anc_len`.
                sym_dict.validate_payload(&anchor_wire_payload, raw_anc_len)?;
                anchor_data = vec![0u8; raw_anc_len + 64];
                sym_dict.decode_checked(&anchor_wire_payload, raw_anc_len, &mut anchor_data)?;
            } else {
                if wlen != raw_anc_len {
                    return Err(CodecError::CorruptBlock {
                        detail: "uncompressed anchor payload length mismatch",
                    });
                }
                anchor_data = Vec::with_capacity(raw_anc_len + 64);
                anchor_data.extend_from_slice(&anchor_wire_payload);
                anchor_data.resize(raw_anc_len + 64, 0);
            }

            if anchor_mode == AnchorMode::WholeDict {
                // ID equality stands in for value equality (`row_eq`, `cmp_rows`, `filter_eq`),
                // so every dictionary value must be unique.
                anchor_hashes.reserve(n_anc);
                let mut seen = HashSet::with_capacity(n_anc);
                for i in 0..n_anc {
                    let s =
                        &anchor_data[anchor_offsets[i] as usize..anchor_offsets[i + 1] as usize];
                    if !seen.insert(s) {
                        return Err(CodecError::CorruptBlock {
                            detail: "WholeDict anchor table contains duplicate values",
                        });
                    }
                    anchor_hashes.push(fnv1a_64(s));
                }
            }
        }

        if anchor_mode == AnchorMode::WholeDict {
            if num_rows > 0 && n_anc == 0 {
                return Err(CodecError::CorruptBlock {
                    detail: "WholeDict block has rows but zero anchors",
                });
            }
            let mini = MiniBlockIds::read_wire(&mut reader, num_rows, n_anc)?;
            reader.finish()?;

            let mut row_lens = Vec::with_capacity(num_rows);
            let mut row_out_offsets = Vec::with_capacity(num_rows + 1);
            row_out_offsets.push(0u32);
            let mut acc = 0u32;
            let mut grp_buf = [0u32; 64];
            for (g, &c) in mini.group_consts().iter().enumerate() {
                let count = (num_rows - g * 64).min(64);
                if c != PACKED_GROUP {
                    let l = anchor_offsets[c as usize + 1] - anchor_offsets[c as usize];
                    for _ in 0..count {
                        row_lens.push(l);
                        acc = acc.checked_add(l).ok_or(CodecError::CorruptBlock {
                            detail: "WholeDict total uncompressed length overflow",
                        })?;
                        row_out_offsets.push(acc);
                    }
                } else {
                    mini.unpack_group(g, count, &mut grp_buf);
                    for &id in grp_buf.iter().take(count) {
                        let l = anchor_offsets[id as usize + 1] - anchor_offsets[id as usize];
                        row_lens.push(l);
                        acc = acc.checked_add(l).ok_or(CodecError::CorruptBlock {
                            detail: "WholeDict total uncompressed length overflow",
                        })?;
                        row_out_offsets.push(acc);
                    }
                }
            }
            return Self {
                ablations: AblationFlags::default(),
                anchor_mode,
                num_rows,
                total_raw_bytes: acc as usize,
                whole_ids: Some(mini),
                anchor_data,
                anchor_offsets,
                anchor_hashes,
                anchor_wire_payload,
                anchor_wire_compressed,
                row_anchor_id: Vec::new(),
                row_prefix_len: Vec::new(),
                row_lens,
                row_out_offsets,
                uniform_mode: Some(ResidualMode::Empty),
                row_modes: Vec::new(),
                row_payload_offsets: vec![0],
                payload: vec![0u8; 32],
                sym_dict,
                uses_external_seed,
                radix,
                wire_bytes: buf.len(),
            }
            .into_canonical();
        }

        let row_lens = read_compact_u32_slice(&mut reader, num_rows)?;
        let mut row_out_offsets = Vec::with_capacity(num_rows + 1);
        row_out_offsets.push(0u32);
        let mut acc = 0u32;
        for &l in &row_lens {
            acc = acc.checked_add(l).ok_or(CodecError::CorruptBlock {
                detail: "total uncompressed block size exceeds u32::MAX",
            })?;
            row_out_offsets.push(acc);
        }

        let (row_anchor_id, row_prefix_len) = read_prefix_metadata(
            &mut reader,
            anchor_mode,
            num_rows,
            n_anc,
            &anchor_offsets,
            &row_lens,
        )?;

        let (uniform_mode, row_modes) = read_residual_modes(&mut reader, num_rows)?;

        let row_payload_offsets = if sym_dict.n_syms > 0 {
            read_compact_u32_lens(&mut reader, num_rows)?
        } else {
            derive_deterministic_payload_offsets(
                anchor_mode,
                num_rows,
                &row_lens,
                &row_prefix_len,
                uniform_mode,
                &row_modes,
                &radix,
            )?
        };

        let plen = reader.read_u32_le()? as usize;
        if row_payload_offsets[num_rows] as usize != plen {
            return Err(CodecError::CorruptBlock {
                detail: "residual payload length does not match sum of row payload lengths",
            });
        }
        let raw_payload = reader.read_bytes(plen)?;
        reader.finish()?;

        validate_row_payloads(
            anchor_mode,
            num_rows,
            &row_lens,
            &row_prefix_len,
            uniform_mode,
            &row_modes,
            &row_payload_offsets,
            raw_payload,
            &sym_dict,
            &radix,
        )?;

        let mut payload = Vec::with_capacity(plen + 32);
        payload.extend_from_slice(raw_payload);
        payload.resize(plen + 32, 0);

        Self {
            ablations: AblationFlags::default(),
            anchor_mode,
            num_rows,
            total_raw_bytes: acc as usize,
            whole_ids: None,
            anchor_data,
            anchor_offsets,
            anchor_hashes,
            anchor_wire_payload,
            anchor_wire_compressed,
            row_anchor_id,
            row_prefix_len,
            row_lens,
            row_out_offsets,
            uniform_mode,
            row_modes,
            row_payload_offsets,
            payload,
            sym_dict,
            uses_external_seed,
            radix,
            wire_bytes: buf.len(),
        }
        .into_canonical()
    }

    /// Reject blocks whose wire bytes parse but differ in size from what `to_bytes` emits (e.g.
    /// non-minimal integer widths), so `compressed_bytes() == to_bytes().len()` always holds.
    fn into_canonical(self) -> Result<Self, CodecError> {
        if self.compute_wire_bytes() == self.wire_bytes {
            Ok(self)
        } else {
            Err(CodecError::CorruptBlock {
                detail: "non-canonical encoding (wire size differs from re-serialized size)",
            })
        }
    }

    pub(super) fn compute_wire_bytes(&self) -> usize {
        let mut bytes = 9usize; // WIRE_MAGIC (4) + flags (1) + num_rows (4)
        if !self.uses_external_seed {
            bytes += self.sym_dict.wire_bytes();
        }
        if self.radix.has_alpha16 {
            bytes += 16;
        }
        if self.radix.has_alpha64 {
            bytes += 64;
        }
        if self.radix.skeleton.active {
            bytes += 1 + 8 + self.radix.skeleton.const_mask.count_ones() as usize;
        }
        if self.anchor_mode != AnchorMode::Direct {
            bytes += 4
                + compact_u32_lens_bytes(&self.anchor_offsets)
                + 4
                + self.anchor_wire_payload.len();
        }
        if self.anchor_mode == AnchorMode::WholeDict {
            if let Some(mini) = &self.whole_ids {
                bytes += mini.wire_bytes();
            }
            return bytes;
        }
        bytes += compact_u32_slice_bytes(&self.row_lens);
        if self.anchor_mode == AnchorMode::Stride8Prefix {
            let max_p = self.row_prefix_len.iter().copied().max().unwrap_or(0);
            bytes += 1 + self.row_prefix_len.len() * if max_p < 256 { 1 } else { 2 };
        } else if self.anchor_mode == AnchorMode::MinedPrefix {
            bytes += self.row_anchor_id.len();
        }
        if self.uniform_mode.is_some() {
            bytes += 1;
        } else {
            bytes += 1 + self.row_modes.len().div_ceil(2);
        }
        if self.sym_dict.n_syms > 0 {
            bytes += compact_u32_lens_bytes(&self.row_payload_offsets);
        }
        let raw_payload_len = self.row_payload_offsets[self.num_rows] as usize;
        bytes += 4 + raw_payload_len;
        bytes
    }
}

fn read_prefix_metadata(
    reader: &mut WireReader<'_>,
    anchor_mode: AnchorMode,
    num_rows: usize,
    n_anc: usize,
    anchor_offsets: &[u32],
    row_lens: &[u32],
) -> Result<(Vec<u8>, Vec<u16>), CodecError> {
    match anchor_mode {
        AnchorMode::Stride8Prefix => {
            if n_anc != num_rows.div_ceil(8) {
                return Err(CodecError::CorruptBlock {
                    detail: "Stride8Prefix anchor count does not match ceil(num_rows / 8)",
                });
            }
            let bw = reader.read_u8()?;
            let mut row_prefix_len = Vec::with_capacity(num_rows);
            match bw {
                1 => {
                    let raw = reader.read_bytes(num_rows)?;
                    row_prefix_len.extend(raw.iter().map(|&b| u16::from(b)));
                }
                2 => {
                    let byte_len = num_rows.checked_mul(2).ok_or(CodecError::CorruptBlock {
                        detail: "Stride8Prefix prefix table size overflow",
                    })?;
                    let raw = reader.read_bytes(byte_len)?;
                    for c in raw.as_chunks::<2>().0 {
                        row_prefix_len.push(u16::from_le_bytes(*c));
                    }
                }
                other => {
                    return Err(CodecError::InvalidTag {
                        field: "Stride8PrefixWidth",
                        tag: other,
                    });
                }
            }
            for (r, &plen) in row_prefix_len.iter().enumerate() {
                let p = u32::from(plen);
                let anc_idx = r >> 3;
                let anc_len = anchor_offsets[anc_idx + 1] - anchor_offsets[anc_idx];
                if p > row_lens[r] || p > anc_len {
                    return Err(CodecError::CorruptBlock {
                        detail: "Stride8Prefix row prefix length exceeds row or anchor length",
                    });
                }
            }
            Ok((Vec::new(), row_prefix_len))
        }
        AnchorMode::MinedPrefix => {
            let row_anchor_id = reader.read_bytes(num_rows)?.to_vec();
            let mut row_prefix_len = Vec::with_capacity(num_rows);
            for (r, &aid) in row_anchor_id.iter().enumerate() {
                if aid == u8::MAX {
                    row_prefix_len.push(0);
                } else {
                    let i = usize::from(aid);
                    if i >= n_anc {
                        return Err(CodecError::CorruptBlock {
                            detail: "MinedPrefix anchor ID out of bounds",
                        });
                    }
                    let anc_len = anchor_offsets[i + 1] - anchor_offsets[i];
                    let plen = u16::try_from(anc_len).map_err(|_| CodecError::CorruptBlock {
                        detail: "MinedPrefix anchor length exceeds u16::MAX",
                    })?;
                    if anc_len > row_lens[r] {
                        return Err(CodecError::CorruptBlock {
                            detail: "MinedPrefix anchor length exceeds row length",
                        });
                    }
                    row_prefix_len.push(plen);
                }
            }
            Ok((row_anchor_id, row_prefix_len))
        }
        AnchorMode::Direct | AnchorMode::WholeDict => Ok((Vec::new(), Vec::new())),
    }
}

fn read_residual_modes(
    reader: &mut WireReader<'_>,
    num_rows: usize,
) -> Result<(Option<ResidualMode>, Vec<ResidualMode>), CodecError> {
    let mtag = reader.read_u8()?;
    if (mtag & 0x80) != 0 {
        if (mtag & 0x70) != 0 {
            return Err(CodecError::InvalidTag {
                field: "UniformResidualModeTag",
                tag: mtag,
            });
        }
        let um = ResidualMode::try_from(mtag & 0x0F)?;
        Ok((Some(um), Vec::new()))
    } else if mtag == 0 {
        let mbytes = num_rows.div_ceil(2);
        let raw = reader.read_bytes(mbytes)?;
        let mut modes = Vec::with_capacity(num_rows);
        for &b in raw {
            modes.push(ResidualMode::try_from(b & 0x0F)?);
            if modes.len() < num_rows {
                modes.push(ResidualMode::try_from(b >> 4)?);
            } else if b >> 4 != 0 {
                return Err(CodecError::CorruptBlock {
                    detail: "non-zero padding nibble after last residual mode",
                });
            }
        }
        Ok((None, modes))
    } else {
        Err(CodecError::InvalidTag {
            field: "ResidualModeHeader",
            tag: mtag,
        })
    }
}

fn derive_deterministic_payload_offsets(
    anchor_mode: AnchorMode,
    num_rows: usize,
    row_lens: &[u32],
    row_prefix_len: &[u16],
    uniform_mode: Option<ResidualMode>,
    row_modes: &[ResidualMode],
    radix: &RadixModel,
) -> Result<Vec<u32>, CodecError> {
    let mut offs = Vec::with_capacity(num_rows + 1);
    offs.push(0u32);
    let mut pacc = 0u32;
    let skel_plen = usize::from(radix.skeleton.var_len).div_ceil(2) as u32;
    for r in 0..num_rows {
        let m = uniform_mode.unwrap_or_else(|| row_modes[r]);
        let plen = if anchor_mode == AnchorMode::Direct {
            0
        } else {
            u32::from(row_prefix_len[r])
        };
        let rlen = row_lens[r] - plen;
        let pl = match m {
            ResidualMode::Empty => 0,
            ResidualMode::Sym => {
                return Err(CodecError::CorruptBlock {
                    detail: "Sym residual mode present with empty symbol dictionary",
                });
            }
            ResidualMode::Nibble16 => rlen.div_ceil(2),
            ResidualMode::SkeletonNibble16 => skel_plen,
            ResidualMode::Radix64 => {
                let bits = u64::from(rlen) * 6;
                u32::try_from(bits.div_ceil(8)).map_err(|_| CodecError::CorruptBlock {
                    detail: "Radix64 payload length overflow",
                })?
            }
            ResidualMode::Raw => rlen,
        };
        pacc = pacc.checked_add(pl).ok_or(CodecError::CorruptBlock {
            detail: "residual payload offset overflow",
        })?;
        offs.push(pacc);
    }
    Ok(offs)
}

#[allow(clippy::too_many_arguments)]
fn validate_row_payloads(
    anchor_mode: AnchorMode,
    num_rows: usize,
    row_lens: &[u32],
    row_prefix_len: &[u16],
    uniform_mode: Option<ResidualMode>,
    row_modes: &[ResidualMode],
    row_payload_offsets: &[u32],
    raw_payload: &[u8],
    sym_dict: &SymDict,
    radix: &RadixModel,
) -> Result<(), CodecError> {
    let skel_plen = usize::from(radix.skeleton.var_len).div_ceil(2);
    let digits16 = radix.alpha16_digits();
    let digits64 = radix.alpha64_digits();
    for r in 0..num_rows {
        let mode = uniform_mode.unwrap_or_else(|| row_modes[r]);
        let plen = if anchor_mode == AnchorMode::Direct {
            0
        } else {
            usize::from(row_prefix_len[r])
        };
        let rlen = row_lens[r] as usize - plen;
        let ps = row_payload_offsets[r] as usize;
        let pe = row_payload_offsets[r + 1] as usize;
        let comp_len = pe - ps;

        let comp = &raw_payload[ps..pe];
        match mode {
            ResidualMode::Empty => {
                if rlen != 0 || comp_len != 0 {
                    return Err(CodecError::CorruptBlock {
                        detail: "Empty residual mode has non-zero row or payload length",
                    });
                }
            }
            ResidualMode::Sym => {
                sym_dict.validate_payload(comp, rlen)?;
            }
            ResidualMode::Nibble16 => {
                if !radix.has_alpha16 || comp_len != rlen.div_ceil(2) {
                    return Err(CodecError::CorruptBlock {
                        detail: "invalid Nibble16 residual metadata or payload length",
                    });
                }
                if !nibbles_canonical(comp, rlen, digits16) {
                    return Err(CodecError::CorruptBlock {
                        detail: "Nibble16 payload has out-of-alphabet digit or non-zero padding",
                    });
                }
            }
            ResidualMode::SkeletonNibble16 => {
                if !radix.has_alpha16
                    || !radix.skeleton.active
                    || rlen != usize::from(radix.skeleton.total_len)
                    || comp_len != skel_plen
                {
                    return Err(CodecError::CorruptBlock {
                        detail: "invalid SkeletonNibble16 residual metadata or length",
                    });
                }
                if !nibbles_canonical(comp, usize::from(radix.skeleton.var_len), digits16) {
                    return Err(CodecError::CorruptBlock {
                        detail: "SkeletonNibble16 payload has out-of-alphabet digit or non-zero padding",
                    });
                }
            }
            ResidualMode::Radix64 => {
                let expected = (rlen as u64 * 6).div_ceil(8) as usize;
                if !radix.has_alpha64 || comp_len != expected {
                    return Err(CodecError::CorruptBlock {
                        detail: "invalid Radix64 residual metadata or payload length",
                    });
                }
                if !radix64_canonical(comp, rlen, digits64) {
                    return Err(CodecError::CorruptBlock {
                        detail: "Radix64 payload has out-of-alphabet digit or non-zero padding",
                    });
                }
            }
            ResidualMode::Raw => {
                if comp_len != rlen {
                    return Err(CodecError::CorruptBlock {
                        detail: "Raw residual payload length does not match residual length",
                    });
                }
            }
        }
    }
    Ok(())
}
