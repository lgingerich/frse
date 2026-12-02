//! Exact `FRSE` wire serialization (`WireSink`) and hardened untrusted deserialization.
//!
//! Single-source-of-truth serialization: [`FrseBlock::write_wire`] drives both
//! [`FrseBlock::to_bytes`] (`Vec<u8>`) and [`FrseBlock::compute_wire_bytes`]
//! ([`CountingSink`]), guaranteeing `compressed_bytes() == to_bytes().len()` by construction.

use std::collections::HashSet;
use std::sync::{Arc, OnceLock};

use super::errors::BlockError;
use super::{
    AnchorMode, AnchorTable, BlockData, FrseBlock, PrefixFrame, PrefixIndex, ResidualData,
    ResidualMode, WIRE_MAGIC, WIRE_VERSION, row_len,
};
use crate::codecs::mini_block::{GroupKind, MiniBlockIds};
use crate::codecs::radix::{Alpha16, Alpha64, RadixExceptions, SkeletonTemplate};
use crate::codecs::sym::errors::SymError;
use crate::codecs::sym::{SeedDictionary, SymDict};
use crate::errors::CodecError;
use crate::util::wire::{
    CountingSink, WireReader, WireSink, read_compact_u16_slice, read_compact_u32_lens,
    write_compact_u16_slice, write_compact_u32_lens,
};

/// Decoded `FRSE` 1-byte header flags.
///
/// Header layout (11 bytes):
/// - `0..4`: magic (`b"FRSE"`)
/// - `4`: wire format version (`WIRE_VERSION = 1`)
/// - `5`: `flags` byte (below)
/// - `6`: `ext_flags` reserved extension byte (must be `0` in version `1`)
/// - `7..11`: `num_rows` (`u32` little-endian)
///
/// `flags` bit layout:
/// - `0..=1`: [`AnchorMode`] (`0 = WholeDict`, `1 = Stride8Prefix`, `2 = PrefixDict`, `3 = Direct`)
/// - `2`: `anchor_wire_compressed`
/// - `3`: `uses_external_seed`
/// - `4..=6`: [`ResidualMode`] (`0..=5`)
/// - `7`: `has_exceptions` (PFOR sparse exception table; valid only for radix residual modes)
#[derive(Debug, Clone, Copy)]
struct HeaderFlags {
    anchor_mode: AnchorMode,
    anchor_wire_compressed: bool,
    uses_external_seed: bool,
    residual_mode: ResidualMode,
    has_exceptions: bool,
}

impl HeaderFlags {
    #[inline]
    fn encode(self) -> u8 {
        (self.anchor_mode as u8)
            | (u8::from(self.anchor_wire_compressed) << 2)
            | (u8::from(self.uses_external_seed) << 3)
            | ((self.residual_mode as u8) << 4)
            | (u8::from(self.has_exceptions) << 7)
    }

    fn decode(byte: u8) -> Result<Self, BlockError> {
        let anchor_mode = AnchorMode::from_tag(byte & 0x03)?;
        let anchor_wire_compressed = ((byte >> 2) & 1) != 0;
        let uses_external_seed = ((byte >> 3) & 1) != 0;
        let residual_mode = ResidualMode::from_tag((byte >> 4) & 0x07)?;
        let has_exceptions = (byte & 0x80) != 0;

        if has_exceptions
            && !matches!(
                residual_mode,
                ResidualMode::SkeletonNibble16 | ResidualMode::Nibble16 | ResidualMode::Radix64
            )
        {
            return Err(BlockError::InvalidHeader);
        }
        if anchor_mode == AnchorMode::Direct && anchor_wire_compressed {
            return Err(BlockError::Corrupt {
                detail: "Direct block cannot have compressed anchor payload",
            });
        }
        if anchor_mode == AnchorMode::WholeDict && residual_mode != ResidualMode::Empty {
            return Err(BlockError::Corrupt {
                detail: "WholeDict block must have Empty residual mode",
            });
        }
        if uses_external_seed && !anchor_wire_compressed && residual_mode != ResidualMode::Sym {
            return Err(BlockError::Corrupt {
                detail: "external seed flag set on block that does not use SymDict",
            });
        }
        Ok(Self {
            anchor_mode,
            anchor_wire_compressed,
            uses_external_seed,
            residual_mode,
            has_exceptions,
        })
    }

    #[inline]
    const fn needs_sym_dict(self) -> bool {
        self.anchor_wire_compressed || matches!(self.residual_mode, ResidualMode::Sym)
    }
}

impl FrseBlock {
    /// Serialize this block into an exact, self-contained `FRSE` wire byte vector.
    ///
    /// Guaranteed invariant: `self.to_bytes().len() == self.compressed_bytes()`.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.wire_bytes.max(64));
        self.write_wire(&mut out);
        out
    }

    pub(super) fn compute_wire_bytes(&self) -> usize {
        let mut sink = CountingSink::default();
        self.write_wire(&mut sink);
        sink.0
    }

    fn write_wire(&self, out: &mut impl WireSink) {
        let (anchor_wire_compressed, has_exceptions) = match &self.data {
            BlockData::WholeDict { anchors, .. } => (anchors.is_wire_compressed(), false),
            BlockData::Framed {
                prefix, residuals, ..
            } => (
                prefix
                    .as_ref()
                    .is_some_and(|p| p.anchors.is_wire_compressed()),
                residuals.exceptions().is_some(),
            ),
        };
        let flags = HeaderFlags {
            anchor_mode: self.anchor_mode(),
            anchor_wire_compressed,
            uses_external_seed: self.external_seed_fingerprint.is_some(),
            residual_mode: self.residual_mode(),
            has_exceptions,
        };

        out.extend_bytes(&WIRE_MAGIC);
        out.push_byte(WIRE_VERSION);
        out.push_byte(flags.encode());
        out.push_byte(0u8); // reserved extension flags
        out.write_u32_le(self.num_rows as u32);

        // 1. Symbol dictionary (external 8B fingerprint or inline SymDict when needed).
        if let Some(fp) = self.external_seed_fingerprint {
            out.write_u64_le(fp);
        } else if flags.needs_sym_dict() {
            if let Some(dict) = &self.sym_dict {
                dict.write_wire(out);
            } else {
                SymDict::empty().write_wire(out);
            }
        }

        // 2. Residual metadata (`Alpha16` / `SkeletonTemplate` / `Alpha64`).
        if let BlockData::Framed { residuals, .. } = &self.data {
            match residuals {
                ResidualData::SkeletonNibble16 {
                    alpha, skeleton, ..
                } => {
                    alpha.write_wire(out);
                    skeleton.write_wire(out);
                }
                ResidualData::Nibble16 { alpha, .. } => alpha.write_wire(out),
                ResidualData::Radix64 { alpha, .. } => alpha.write_wire(out),
                ResidualData::Empty | ResidualData::Sym { .. } | ResidualData::Raw { .. } => {}
            }
        }

        // 3. Anchor table + block payload.
        match &self.data {
            BlockData::WholeDict { anchors, ids, .. } => {
                write_anchor_table(anchors, out);
                ids.write_wire(out);
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                if let Some(p) = prefix {
                    write_anchor_table(&p.anchors, out);
                }
                write_compact_u32_lens(row_out_offsets, out);
                if let Some(p) = prefix {
                    match &p.index {
                        PrefixIndex::Stride8 { prefix_lens } => {
                            write_compact_u16_slice(prefix_lens, out);
                        }
                        PrefixIndex::Dict { row_anchors } => {
                            out.extend_bytes(row_anchors);
                        }
                    }
                }
                match residuals {
                    ResidualData::Empty => {}
                    ResidualData::Sym {
                        dict,
                        offsets,
                        payload,
                    } => {
                        write_compact_u32_lens(offsets, out);
                        let raw_len = dict.payload_byte_len(offsets[self.num_rows] as usize);
                        out.write_u32_le(raw_len as u32);
                        out.extend_bytes(&payload[..raw_len]);
                    }
                    ResidualData::SkeletonNibble16 {
                        skeleton,
                        offsets,
                        payload,
                        exceptions,
                        ..
                    } => {
                        if let Some(ex) = exceptions {
                            ex.write_wire(out);
                        }
                        let raw_len = match offsets {
                            Some(o) => o[self.num_rows] as usize,
                            None => self.num_rows * usize::from(skeleton.var_len).div_ceil(2),
                        };
                        out.write_u32_le(raw_len as u32);
                        out.extend_bytes(&payload[..raw_len]);
                    }
                    ResidualData::Nibble16 {
                        offsets,
                        payload,
                        exceptions,
                        ..
                    }
                    | ResidualData::Radix64 {
                        offsets,
                        payload,
                        exceptions,
                        ..
                    } => {
                        if let Some(ex) = exceptions {
                            ex.write_wire(out);
                        }
                        let raw_len = offsets[self.num_rows] as usize;
                        out.write_u32_le(raw_len as u32);
                        out.extend_bytes(&payload[..raw_len]);
                    }
                    ResidualData::Raw { offsets, payload } => {
                        let raw_len = offsets
                            .as_deref()
                            .map_or(row_out_offsets[self.num_rows], |o| o[self.num_rows])
                            as usize;
                        out.write_u32_le(raw_len as u32);
                        out.extend_bytes(&payload[..raw_len]);
                    }
                }
            }
        }
    }

    /// Deserialize and structurally validate a [`FrseBlock`] from `FRSE` wire bytes produced by
    /// [`FrseBlock::to_bytes`].
    ///
    /// Returns a typed [`CodecError`] on any truncated, corrupted, inconsistent, trailing,
    /// seed-mismatched, or non-canonical input without panicking. Memory allocation is strictly
    /// bounded by the input wire size (including for `WholeDict` blocks with huge constant runs).
    pub fn from_bytes(
        buf: &[u8],
        external_seed: Option<&SeedDictionary>,
    ) -> Result<Self, CodecError> {
        Self::read_block_wire(buf, external_seed).map_err(CodecError::from)
    }

    fn read_block_wire(
        buf: &[u8],
        external_seed: Option<&SeedDictionary>,
    ) -> Result<Self, BlockError> {
        if buf.len() < 11 || buf[0..4] != WIRE_MAGIC {
            return Err(BlockError::InvalidHeader);
        }
        let mut reader = WireReader::new(buf);
        let _magic = reader.read_array::<4>()?;
        let version = reader.read_u8()?;
        if version != WIRE_VERSION {
            return Err(BlockError::InvalidHeader);
        }
        let flags = HeaderFlags::decode(reader.read_u8()?)?;
        let ext_flags = reader.read_u8()?;
        if ext_flags != 0 {
            return Err(BlockError::InvalidHeader);
        }
        let num_rows = reader.read_u32_le()? as usize;

        // 1. Symbol dictionary or external seed verification.
        let (sym_dict, external_seed_fingerprint) = if flags.uses_external_seed {
            let expected_fp = reader.read_u64_le()?;
            let Some(seed) = external_seed else {
                return Err(BlockError::MissingExternalSeed);
            };
            if seed.fingerprint() != expected_fp {
                return Err(BlockError::SeedMismatch {
                    expected: expected_fp,
                    actual: seed.fingerprint(),
                });
            }
            (Some(Arc::clone(&seed.dict)), Some(expected_fp))
        } else if flags.needs_sym_dict() {
            let dict = SymDict::read_wire(&mut reader)?;
            if dict.n_syms == 0 {
                return Err(BlockError::Corrupt {
                    detail: "SymDict required by header flags is empty",
                });
            }
            (Some(Arc::new(dict)), None)
        } else {
            (None, None)
        };

        // 2. Residual metadata.
        let alpha16 = match flags.residual_mode {
            ResidualMode::Nibble16 | ResidualMode::SkeletonNibble16 => {
                Some(Box::new(Alpha16::read_wire(&mut reader)?))
            }
            _ => None,
        };
        let skeleton = if flags.residual_mode == ResidualMode::SkeletonNibble16 {
            Some(Box::new(SkeletonTemplate::read_wire(&mut reader)?))
        } else {
            None
        };
        let alpha64 = if flags.residual_mode == ResidualMode::Radix64 {
            Some(Box::new(Alpha64::read_wire(&mut reader)?))
        } else {
            None
        };

        // 3. Anchor table (`WholeDict` / `Stride8Prefix` / `PrefixDict`).
        let anchors = if flags.anchor_mode != AnchorMode::Direct {
            Some(read_anchor_table(
                &mut reader,
                flags.anchor_mode == AnchorMode::WholeDict,
                flags.anchor_wire_compressed,
                sym_dict.as_deref(),
            )?)
        } else {
            None
        };

        // 4a. WholeDict path: O(wire_bytes) memory via `group_out_offsets` (no per-row arrays).
        if flags.anchor_mode == AnchorMode::WholeDict {
            let Some(anchors) = anchors else {
                return Err(BlockError::Corrupt {
                    detail: "missing WholeDict anchor table",
                });
            };
            let n_anc = anchors.count();
            if num_rows > 0 && n_anc == 0 {
                return Err(BlockError::Corrupt {
                    detail: "WholeDict block has rows but zero anchors",
                });
            }
            let ids = MiniBlockIds::read_wire(&mut reader, num_rows, n_anc)?;
            reader.finish()?;

            let n_groups = ids.group_count();
            let grp_cap = n_groups.checked_add(1).ok_or(BlockError::Corrupt {
                detail: "WholeDict group count overflow",
            })?;
            let mut group_out_offsets = Vec::with_capacity(grp_cap);
            group_out_offsets.push(0u32);
            let mut total_acc = 0u32;
            let mut grp_buf = [0u32; 64];
            for g in 0..n_groups {
                let count = (num_rows - g * 64).min(64);
                match ids.group_kind(g) {
                    GroupKind::Constant(c) => {
                        let l = anchors.offsets[c as usize + 1] - anchors.offsets[c as usize];
                        let grp_bytes = l.checked_mul(count as u32).ok_or(BlockError::Corrupt {
                            detail: "WholeDict total uncompressed length overflow",
                        })?;
                        total_acc =
                            total_acc
                                .checked_add(grp_bytes)
                                .ok_or(BlockError::Corrupt {
                                    detail: "WholeDict total uncompressed length overflow",
                                })?;
                    }
                    GroupKind::Packed => {
                        ids.unpack_group(g, count, &mut grp_buf);
                        for &id in grp_buf.iter().take(count) {
                            let l = anchors.offsets[id as usize + 1] - anchors.offsets[id as usize];
                            total_acc = total_acc.checked_add(l).ok_or(BlockError::Corrupt {
                                detail: "WholeDict total uncompressed length overflow",
                            })?;
                        }
                    }
                }
                group_out_offsets.push(total_acc);
            }

            let blk = Self {
                num_rows,
                total_raw_bytes: total_acc as usize,
                sym_dict,
                external_seed_fingerprint,
                data: BlockData::WholeDict {
                    anchors,
                    ids,
                    group_out_offsets,
                },
                wire_bytes: buf.len(),
            };
            debug_assert_eq!(blk.compute_wire_bytes(), buf.len());
            return Ok(blk);
        }

        // 4b. Framed path (`Stride8Prefix`, `PrefixDict`, or `Direct`).
        // Single-pass canonical prefix-sum read (no intermediate `row_lens` allocation).
        let row_out_offsets = read_compact_u32_lens(&mut reader, num_rows)?;
        let total_raw_bytes = row_out_offsets[num_rows] as usize;

        let prefix = match flags.anchor_mode {
            AnchorMode::Stride8Prefix => {
                let Some(anchors) = anchors else {
                    return Err(BlockError::Corrupt {
                        detail: "missing Stride8Prefix anchor table",
                    });
                };
                if anchors.count() != num_rows.div_ceil(8) {
                    return Err(BlockError::Corrupt {
                        detail: "Stride8Prefix anchor count does not match ceil(num_rows / 8)",
                    });
                }
                let prefix_lens = read_compact_u16_slice(&mut reader, num_rows)?;
                for (r, &plen) in prefix_lens.iter().enumerate() {
                    let p = usize::from(plen);
                    let anc_idx = r >> 3;
                    let anc_len = anchors.len_of(anc_idx);
                    if p > row_len(&row_out_offsets, r) || p > anc_len {
                        return Err(BlockError::Corrupt {
                            detail: "Stride8Prefix row prefix length exceeds row or anchor length",
                        });
                    }
                }
                Some(PrefixFrame {
                    anchors,
                    index: PrefixIndex::Stride8 { prefix_lens },
                })
            }
            AnchorMode::PrefixDict => {
                let Some(anchors) = anchors else {
                    return Err(BlockError::Corrupt {
                        detail: "missing PrefixDict anchor table",
                    });
                };
                if anchors.count() == 0 || anchors.count() > 256 {
                    return Err(BlockError::Corrupt {
                        detail: "PrefixDict anchor count must be in 1..=256",
                    });
                }
                if anchors.len_of(0) != 0 {
                    return Err(BlockError::Corrupt {
                        detail: "PrefixDict anchor 0 must be the empty prefix",
                    });
                }
                let row_anchors = reader.read_bytes(num_rows)?.to_vec();
                let n_anc = anchors.count();
                for (r, &aid) in row_anchors.iter().enumerate() {
                    let id = usize::from(aid);
                    if id >= n_anc {
                        return Err(BlockError::Corrupt {
                            detail: "PrefixDict row anchor ID out of bounds",
                        });
                    }
                    if anchors.len_of(id) > row_len(&row_out_offsets, r) {
                        return Err(BlockError::Corrupt {
                            detail: "PrefixDict row prefix length exceeds row length",
                        });
                    }
                }
                Some(PrefixFrame {
                    anchors,
                    index: PrefixIndex::Dict { row_anchors },
                })
            }
            AnchorMode::Direct => None,
            AnchorMode::WholeDict => unreachable!(),
        };

        let residuals = read_residuals(
            &mut reader,
            flags.residual_mode,
            flags.has_exceptions,
            num_rows,
            &row_out_offsets,
            prefix.as_ref(),
            sym_dict.as_ref(),
            alpha16,
            skeleton,
            alpha64,
        )?;
        reader.finish()?;

        let blk = Self {
            num_rows,
            total_raw_bytes,
            sym_dict,
            external_seed_fingerprint,
            data: BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            },
            wire_bytes: buf.len(),
        };
        debug_assert_eq!(blk.compute_wire_bytes(), buf.len());
        Ok(blk)
    }
}

fn write_anchor_table(anchors: &AnchorTable, out: &mut impl WireSink) {
    let wire = anchors.raw_wire_bytes();
    out.write_u32_le(anchors.count() as u32);
    write_compact_u32_lens(&anchors.offsets, out);
    out.write_u32_le(wire.len() as u32);
    out.extend_bytes(wire);
}

fn read_anchor_table(
    reader: &mut WireReader<'_>,
    is_whole_dict: bool,
    wire_compressed: bool,
    sym_dict: Option<&SymDict>,
) -> Result<AnchorTable, BlockError> {
    let n_anc = reader.read_u32_le()? as usize;
    let offsets = read_compact_u32_lens(reader, n_anc)?;
    let wlen = reader.read_u32_le()? as usize;
    let raw_wire = reader.read_bytes(wlen)?;
    let raw_anc_len = offsets[n_anc] as usize;

    let (data, wire_compressed_buf) = if wire_compressed {
        let Some(dict) = sym_dict else {
            return Err(BlockError::Corrupt {
                detail: "compressed anchor payload missing SymDict",
            });
        };
        // O(1) expansion bound before allocating so a forged `raw_anc_len` cannot trigger OOM.
        if (raw_anc_len as u64) > dict.max_decoded_bytes(wlen) {
            return Err(BlockError::Sym(SymError::Corrupt {
                detail: "symbol payload decoded length does not match row length",
            }));
        }
        let padded = raw_anc_len.checked_add(64).ok_or(BlockError::Corrupt {
            detail: "anchor table length overflow",
        })?;
        let mut buf = vec![0u8; padded];
        // Single-pass validation + decoding (no redundant pre-scan).
        dict.decode_checked(raw_wire, raw_anc_len, &mut buf)?;
        (buf, Some(raw_wire.to_vec()))
    } else {
        if wlen != raw_anc_len {
            return Err(BlockError::Corrupt {
                detail: "uncompressed anchor payload length mismatch",
            });
        }
        let padded = raw_anc_len.checked_add(64).ok_or(BlockError::Corrupt {
            detail: "anchor table length overflow",
        })?;
        let mut buf = Vec::with_capacity(padded);
        buf.extend_from_slice(raw_wire);
        buf.resize(padded, 0);
        (buf, None)
    };

    let mut max_len = 0usize;
    if is_whole_dict {
        // ID equality stands in for value equality (`row_eq`, `cmp_rows`, `filter_eq`),
        // so every dictionary value must be unique. FNV-1a hashes are deferred lazily.
        let mut seen = HashSet::with_capacity(n_anc);
        for i in 0..n_anc {
            let s = &data[offsets[i] as usize..offsets[i + 1] as usize];
            if !seen.insert(s) {
                return Err(BlockError::Corrupt {
                    detail: "WholeDict anchor table contains duplicate values",
                });
            }
            max_len = max_len.max(s.len());
        }
    } else {
        for w in offsets.windows(2) {
            max_len = max_len.max((w[1] - w[0]) as usize);
        }
    }

    Ok(AnchorTable {
        data,
        offsets,
        hashes: OnceLock::new(),
        wire_compressed: wire_compressed_buf,
        max_len,
    })
}

/// Lockstep O(1)-per-row helper advancing `ex_idx` over sorted `RadixExceptions::row_ids`.
#[inline]
fn next_exception_idx(
    ex: Option<&RadixExceptions>,
    ex_idx: &mut usize,
    row: usize,
) -> Option<usize> {
    let e = ex?;
    if *ex_idx < e.row_ids.len() && e.row_ids[*ex_idx] as usize == row {
        let cur = *ex_idx;
        *ex_idx += 1;
        Some(cur)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn read_residuals(
    reader: &mut WireReader<'_>,
    mode: ResidualMode,
    has_exceptions: bool,
    num_rows: usize,
    row_out_offsets: &[u32],
    prefix: Option<&PrefixFrame>,
    sym_dict: Option<&Arc<SymDict>>,
    alpha16: Option<Box<Alpha16>>,
    skeleton: Option<Box<SkeletonTemplate>>,
    alpha64: Option<Box<Alpha64>>,
) -> Result<ResidualData, BlockError> {
    let res_len = |r: usize| -> usize {
        let plen = prefix.map_or(0, |p| p.prefix_len(r));
        row_len(row_out_offsets, r) - plen
    };

    if mode == ResidualMode::Empty {
        for r in 0..num_rows {
            if res_len(r) != 0 {
                return Err(BlockError::Corrupt {
                    detail: "Empty residual mode has non-zero residual length",
                });
            }
        }
        return Ok(ResidualData::Empty);
    }

    let exceptions = if has_exceptions {
        Some(Box::new(RadixExceptions::read_wire(reader, num_rows)?))
    } else {
        None
    };

    let offs_cap = num_rows.checked_add(1).ok_or(BlockError::Corrupt {
        detail: "residual offset count overflow",
    })?;
    let mut ex_cursor = 0usize;
    let (offsets_opt, expected_plen): (Option<Vec<u32>>, usize) = match mode {
        ResidualMode::Sym => {
            let Some(dict) = sym_dict else {
                return Err(BlockError::Corrupt {
                    detail: "Sym residual mode present without symbol dictionary",
                });
            };
            let offs = read_compact_u32_lens(reader, num_rows)?;
            let expected = dict.checked_payload_byte_len(offs[num_rows] as usize)?;
            (Some(offs), expected)
        }
        ResidualMode::Nibble16 => {
            let mut offs = Vec::with_capacity(offs_cap);
            offs.push(0u32);
            let mut acc = 0u32;
            for r in 0..num_rows {
                if let Some(ex) = exceptions.as_deref()
                    && let Some(ei) = next_exception_idx(Some(ex), &mut ex_cursor, r)
                {
                    if ex.len_of(ei) != res_len(r) {
                        return Err(BlockError::Corrupt {
                            detail: "radix exception byte length does not match row residual length",
                        });
                    }
                    offs.push(acc);
                    continue;
                }
                let pl = (res_len(r) as u32).div_ceil(2);
                acc = acc.checked_add(pl).ok_or(BlockError::Corrupt {
                    detail: "residual payload offset overflow",
                })?;
                offs.push(acc);
            }
            (Some(offs), acc as usize)
        }
        ResidualMode::SkeletonNibble16 => {
            let Some(skel) = &skeleton else {
                return Err(BlockError::Corrupt {
                    detail: "missing skeleton template",
                });
            };
            if skel.var_len == 0 {
                return Err(BlockError::Corrupt {
                    detail: "skeleton template has zero variable positions",
                });
            }
            let skel_plen = usize::from(skel.var_len).div_ceil(2);
            if exceptions.is_none() {
                for r in 0..num_rows {
                    if res_len(r) != usize::from(skel.total_len) {
                        return Err(BlockError::Corrupt {
                            detail: "SkeletonNibble16 residual length mismatch",
                        });
                    }
                }
                let expected = num_rows.checked_mul(skel_plen).ok_or(BlockError::Corrupt {
                    detail: "residual payload offset overflow",
                })?;
                (None, expected)
            } else {
                let skel_plen_u32 = skel_plen as u32;
                let mut offs = Vec::with_capacity(offs_cap);
                offs.push(0u32);
                let mut acc = 0u32;
                for r in 0..num_rows {
                    if let Some(ex) = exceptions.as_deref()
                        && let Some(ei) = next_exception_idx(Some(ex), &mut ex_cursor, r)
                    {
                        if ex.len_of(ei) != res_len(r) {
                            return Err(BlockError::Corrupt {
                                detail: "radix exception byte length does not match row residual length",
                            });
                        }
                        offs.push(acc);
                        continue;
                    }
                    if res_len(r) != usize::from(skel.total_len) {
                        return Err(BlockError::Corrupt {
                            detail: "SkeletonNibble16 residual length mismatch",
                        });
                    }
                    acc = acc.checked_add(skel_plen_u32).ok_or(BlockError::Corrupt {
                        detail: "residual payload offset overflow",
                    })?;
                    offs.push(acc);
                }
                (Some(offs), acc as usize)
            }
        }
        ResidualMode::Radix64 => {
            let mut offs = Vec::with_capacity(offs_cap);
            offs.push(0u32);
            let mut acc = 0u32;
            for r in 0..num_rows {
                if let Some(ex) = exceptions.as_deref()
                    && let Some(ei) = next_exception_idx(Some(ex), &mut ex_cursor, r)
                {
                    if ex.len_of(ei) != res_len(r) {
                        return Err(BlockError::Corrupt {
                            detail: "radix exception byte length does not match row residual length",
                        });
                    }
                    offs.push(acc);
                    continue;
                }
                let bits = (res_len(r) as u64) * 6;
                let pl = u32::try_from(bits.div_ceil(8)).map_err(|_| BlockError::Corrupt {
                    detail: "residual payload offset overflow",
                })?;
                acc = acc.checked_add(pl).ok_or(BlockError::Corrupt {
                    detail: "residual payload offset overflow",
                })?;
                offs.push(acc);
            }
            (Some(offs), acc as usize)
        }
        ResidualMode::Raw => {
            if prefix.is_none() {
                (None, row_out_offsets[num_rows] as usize)
            } else {
                let mut offs = Vec::with_capacity(offs_cap);
                offs.push(0u32);
                let mut acc = 0u32;
                for r in 0..num_rows {
                    acc = acc
                        .checked_add(res_len(r) as u32)
                        .ok_or(BlockError::Corrupt {
                            detail: "residual payload offset overflow",
                        })?;
                    offs.push(acc);
                }
                (Some(offs), acc as usize)
            }
        }
        ResidualMode::Empty => unreachable!(),
    };

    let plen = reader.read_u32_le()? as usize;
    if expected_plen != plen {
        return Err(BlockError::Corrupt {
            detail: "residual payload length does not match sum of row payload lengths",
        });
    }
    let raw_payload = reader.read_bytes(plen)?;
    let padded_plen = plen.checked_add(32).ok_or(BlockError::Corrupt {
        detail: "residual payload length overflow",
    })?;

    // Validate every non-exception row's payload bytes against its mode.
    let mut val_ex = 0usize;
    match mode {
        ResidualMode::Sym => {
            let Some(dict) = sym_dict else {
                return Err(BlockError::Corrupt {
                    detail: "Sym residual mode present without symbol dictionary",
                });
            };
            let Some(offsets) = offsets_opt else {
                unreachable!()
            };
            dict.validate_rows_stream(raw_payload, &offsets, num_rows, res_len)?;
            let mut payload = Vec::with_capacity(padded_plen);
            payload.extend_from_slice(raw_payload);
            payload.resize(padded_plen, 0);
            Ok(ResidualData::Sym {
                dict: Arc::clone(dict),
                offsets,
                payload,
            })
        }
        ResidualMode::Nibble16 => {
            let Some(alpha) = alpha16 else {
                return Err(BlockError::Corrupt {
                    detail: "Nibble16 residual mode missing alphabet",
                });
            };
            let Some(offsets) = offsets_opt else {
                unreachable!()
            };
            let digits = alpha.digits();
            for r in 0..num_rows {
                if next_exception_idx(exceptions.as_deref(), &mut val_ex, r).is_some() {
                    continue;
                }
                let comp = &raw_payload[offsets[r] as usize..offsets[r + 1] as usize];
                if !alpha.is_canonical(comp, res_len(r), digits) {
                    return Err(BlockError::Corrupt {
                        detail: "Nibble16 payload has out-of-alphabet digit or non-zero padding",
                    });
                }
            }
            let mut payload = Vec::with_capacity(padded_plen);
            payload.extend_from_slice(raw_payload);
            payload.resize(padded_plen, 0);
            Ok(ResidualData::Nibble16 {
                alpha,
                offsets,
                payload,
                exceptions,
            })
        }
        ResidualMode::SkeletonNibble16 => {
            let (Some(alpha), Some(skeleton)) = (alpha16, skeleton) else {
                return Err(BlockError::Corrupt {
                    detail: "SkeletonNibble16 residual mode missing metadata",
                });
            };
            let digits = alpha.digits();
            let vlen = usize::from(skeleton.var_len);
            let skel_plen = vlen.div_ceil(2);
            match &offsets_opt {
                Some(offsets) => {
                    for r in 0..num_rows {
                        if next_exception_idx(exceptions.as_deref(), &mut val_ex, r).is_some() {
                            continue;
                        }
                        let comp = &raw_payload[offsets[r] as usize..offsets[r + 1] as usize];
                        if !alpha.is_canonical(comp, vlen, digits) {
                            return Err(BlockError::Corrupt {
                                detail: "SkeletonNibble16 payload has out-of-alphabet digit or non-zero padding",
                            });
                        }
                    }
                }
                None => {
                    for r in 0..num_rows {
                        let ps = r * skel_plen;
                        let comp = &raw_payload[ps..ps + skel_plen];
                        if !alpha.is_canonical(comp, vlen, digits) {
                            return Err(BlockError::Corrupt {
                                detail: "SkeletonNibble16 payload has out-of-alphabet digit or non-zero padding",
                            });
                        }
                    }
                }
            }
            let mut payload = Vec::with_capacity(padded_plen);
            payload.extend_from_slice(raw_payload);
            payload.resize(padded_plen, 0);
            Ok(ResidualData::SkeletonNibble16 {
                alpha,
                skeleton,
                offsets: offsets_opt,
                payload,
                exceptions,
            })
        }
        ResidualMode::Radix64 => {
            let Some(alpha) = alpha64 else {
                return Err(BlockError::Corrupt {
                    detail: "Radix64 residual mode missing alphabet",
                });
            };
            let Some(offsets) = offsets_opt else {
                unreachable!()
            };
            let digits = alpha.digits();
            for r in 0..num_rows {
                if next_exception_idx(exceptions.as_deref(), &mut val_ex, r).is_some() {
                    continue;
                }
                let comp = &raw_payload[offsets[r] as usize..offsets[r + 1] as usize];
                if !alpha.is_canonical(comp, res_len(r), digits) {
                    return Err(BlockError::Corrupt {
                        detail: "Radix64 payload has out-of-alphabet digit or non-zero padding",
                    });
                }
            }
            let mut payload = Vec::with_capacity(padded_plen);
            payload.extend_from_slice(raw_payload);
            payload.resize(padded_plen, 0);
            Ok(ResidualData::Radix64 {
                alpha,
                offsets,
                payload,
                exceptions,
            })
        }
        ResidualMode::Raw => {
            let mut payload = Vec::with_capacity(padded_plen);
            payload.extend_from_slice(raw_payload);
            payload.resize(padded_plen, 0);
            Ok(ResidualData::Raw {
                offsets: offsets_opt,
                payload,
            })
        }
        ResidualMode::Empty => unreachable!(),
    }
}
