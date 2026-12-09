//! Cross-block shared [`AnchorTable<Sorted>`] dictionary ([`SharedWholeDictionary`]) for
//! `WholeDictionary` blocks.
//!
//! Sharing a single `SharedWholeDictionary` across multiple blocks eliminates per-block anchor
//! table wire overhead, per-block deduplication/sorting/front-coding on encode, and per-block
//! anchor decompression on decode. Loaded blocks attach `Arc::clone(&dict.anchors)` directly into
//! `BlockData::WholeDictionary::anchors` with zero copies and zero branching on decode, filter,
//! prune, or Arrow export paths.

use std::hash::Hasher;
use std::sync::{Arc, OnceLock};

use super::encode::{BlockContents, OwnedRowSource, encode_whole_dictionary_group_offsets};
use super::wire::{
    ChecksumVerified, IntegrityChecked, Trusted, read_sorted_anchor_table_inner, write_anchor_table,
};
use super::{
    AnchorTable, BlockData, EncodeInput, EncodeSource, FrseBlock, LazyAnchorTable, Sorted,
    WIRE_CHECKSUM_BYTES,
};
use crate::codecs::mini_block::MiniBlockIds;
use crate::codecs::symbol::SymbolTable;
use crate::config::{BLOCK_UNCOMPRESSED_BYTES_MAX, CodecConfig};
use crate::errors::{CodecError, RowError};
use crate::util::bytes::{FastHasher, SipHasher24};
use crate::util::crc32c::crc32c;
use crate::util::input::{FlatRows, OffsetSlice, SliceRows};
use crate::util::wire::{CountingSink, WireReader, WireSink};
use crate::util::{narrow, u64_to_usize};

const SHARED_DICT_MAGIC: &[u8; 4] = b"FWD1";
const DICT_FLAG_WIRE_COMPRESSED: u8 = 0x01;
const DICT_FLAG_FRONT_CODED: u8 = 0x02;
const DICT_FLAG_KNOWN_MASK: u8 = DICT_FLAG_WIRE_COMPRESSED | DICT_FLAG_FRONT_CODED;
const SHARED_DICT_MIN_BYTES: usize = SHARED_DICT_MAGIC.len() + 1 + WIRE_CHECKSUM_BYTES;

const EMPTY_SLOT: u32 = u32::MAX;

#[derive(Debug, Clone, Copy)]
struct LookupSlot {
    hash_tag: u32,
    anchor_id: u32,
}

/// Open-addressed flat hash table mapping anchor byte slices directly to `u32` IDs inside
/// `AnchorTable<Sorted>` with zero per-entry string allocations.
#[derive(Debug)]
struct AnchorLookup {
    slots: Vec<LookupSlot>,
    mask: usize,
}

impl AnchorLookup {
    fn build(anchors: &AnchorTable<Sorted>) -> Self {
        let count = anchors.count();
        if count == 0 {
            return Self {
                slots: Vec::new(),
                mask: 0,
            };
        }
        let capacity = count
            .saturating_mul(2)
            .max(8)
            .checked_next_power_of_two()
            .expect("anchor count fits within power-of-two lookup capacity");
        let mask = capacity - 1;
        let mut slots = vec![
            LookupSlot {
                hash_tag: 0,
                anchor_id: EMPTY_SLOT,
            };
            capacity
        ];
        for anchor_id in 0..count {
            let hash = hash_anchor_bytes(anchors.slice(anchor_id));
            let hash_tag = (hash >> 32) as u32;
            let mut slot_index = u64_to_usize(hash) & mask;
            while slots[slot_index].anchor_id != EMPTY_SLOT {
                slot_index = (slot_index + 1) & mask;
            }
            slots[slot_index] = LookupSlot {
                hash_tag,
                anchor_id: narrow(anchor_id),
            };
        }
        Self { slots, mask }
    }

    #[inline]
    fn get(&self, anchors: &AnchorTable<Sorted>, needle: &[u8]) -> Option<u32> {
        if self.slots.is_empty() {
            return None;
        }
        let hash = hash_anchor_bytes(needle);
        let hash_tag = (hash >> 32) as u32;
        let mut slot_index = u64_to_usize(hash) & self.mask;
        loop {
            let slot = self.slots[slot_index];
            if slot.anchor_id == EMPTY_SLOT {
                return None;
            }
            if slot.hash_tag == hash_tag && anchors.slice(slot.anchor_id as usize) == needle {
                return Some(slot.anchor_id);
            }
            slot_index = (slot_index + 1) & self.mask;
        }
    }
}

#[inline]
fn hash_anchor_bytes(bytes: &[u8]) -> u64 {
    let mut hasher = FastHasher::default();
    hasher.write_usize(bytes.len());
    hasher.write(bytes);
    hasher.finish()
}

/// Immutable, thread-safe shared whole-value dictionary extracted from a `WholeDictionary`
/// [`FrseBlock`] and reusable across many blocks (lower-level API).
///
/// Sharing a single `SharedWholeDictionary` eliminates per-block dictionary serialization on the
/// wire, per-block deduplication/sorting/front-coding during encoding, and per-block anchor
/// decompression during decoding. Each block encoded against a `SharedWholeDictionary` records its
/// 128-bit [`fingerprint`](Self::fingerprint) and anchor count so mismatched dictionaries fail fast
/// with [`CodecError::WholeDictionaryMismatch`].
///
/// The fast `O(1)` encode lookup index is constructed lazily on first encode so read-only
/// decode/query paths pay zero lookup-table memory or CPU.
///
/// # Example
///
/// ```
/// use frse::{
///     EncodeInput, EncodeOptions, FrseBlock, FrseCodec, SharedWholeDictionary,
/// };
///
/// let codec = FrseCodec::default();
/// let block0_rows: Vec<&[u8]> = (0..64)
///     .map(|i| [b"US".as_slice(), b"DE", b"JP"][i % 3])
///     .collect();
/// let block0 = codec.encode(&block0_rows)?;
/// let dict = SharedWholeDictionary::from_block(&block0).expect("WholeDictionary block");
/// let dict_wire = dict.to_bytes();
///
/// let block1_rows: Vec<&[u8]> = vec![b"JP", b"US", b"DE", b"JP"];
/// let block1 = codec
///     .try_encode_with_shared_dictionary(EncodeInput::slices(&block1_rows), &dict)?
///     .expect("all rows covered by shared dictionary");
/// assert!(block1.uses_external_whole_dictionary());
/// let block1_wire = block1.to_bytes();
///
/// let loaded_dict = SharedWholeDictionary::from_bytes(&dict_wire)?;
/// let loaded_block1 =
///     FrseBlock::from_bytes_with_shared_dictionary(&block1_wire, &loaded_dict)?;
/// assert_eq!(loaded_block1.row_count(), 4);
/// # Ok::<(), frse::CodecError>(())
/// ```
#[derive(Debug, Clone)]
pub struct SharedWholeDictionary {
    pub(super) anchors: Arc<AnchorTable<Sorted>>,
    pub(super) symbol_table: Option<Arc<SymbolTable>>,
    pub(super) fingerprint: u128,
    pub(super) first_anchor_is_empty: bool,
    wire_len: Arc<OnceLock<u64>>,
    lookup: Arc<OnceLock<AnchorLookup>>,
}

impl SharedWholeDictionary {
    /// Extract a reusable [`SharedWholeDictionary`] from a [`FrseBlock`] if it uses
    /// [`AnchorMode::WholeDictionary`](crate::AnchorMode::WholeDictionary), sharing its underlying
    /// sorted anchor table via `Arc` without copying.
    ///
    /// Returns `None` for non-`WholeDictionary` blocks.
    #[must_use]
    pub fn from_block(block: &FrseBlock) -> Option<Self> {
        let BlockData::WholeDictionary { anchors, .. } = &block.data else {
            return None;
        };
        let anchors_arc = anchors.get_arc();
        let symbol_table = if anchors_arc.is_wire_compressed() {
            block.symbol_table.clone()
        } else {
            None
        };
        let first_anchor_is_empty = anchors.first_anchor_is_empty();
        let (fingerprint, wire_body_len) =
            compute_fingerprint_and_body_len(&anchors_arc, symbol_table.as_ref());
        let total_wire_len =
            (SHARED_DICT_MAGIC.len() as u64) + wire_body_len + (WIRE_CHECKSUM_BYTES as u64);
        Some(Self {
            anchors: anchors_arc,
            symbol_table,
            fingerprint,
            first_anchor_is_empty,
            wire_len: Arc::new(OnceLock::from(total_wire_len)),
            lookup: Arc::new(OnceLock::new()),
        })
    }

    /// Number of distinct sorted dictionary entries.
    #[inline]
    #[must_use]
    pub fn anchor_count(&self) -> usize {
        self.anchors.count()
    }

    /// Returns `true` if the dictionary contains zero entries.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.anchors.count() == 0
    }

    /// Returns `true` if dictionary entry `0` is the empty slice `b""` (required to encode
    /// nullable blocks with `NULL` rows against this dictionary).
    #[inline]
    #[must_use]
    pub const fn first_anchor_is_empty(&self) -> bool {
        self.first_anchor_is_empty
    }

    /// Deterministic 128-bit SipHash-2-4 fingerprint of the canonical dictionary wire bytes.
    #[inline]
    #[must_use]
    pub const fn fingerprint(&self) -> u128 {
        self.fingerprint
    }

    /// Borrow dictionary entry `dictionary_id`.
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `dictionary_id >= self.anchor_count()`.
    #[inline]
    pub fn value(&self, dictionary_id: u32) -> Result<&[u8], RowError> {
        let index = dictionary_id as usize;
        if index >= self.anchors.count() {
            return Err(RowError::id_out_of_bounds(dictionary_id));
        }
        Ok(self.anchors.slice(index))
    }

    /// Exact serialized byte length of [`Self::to_bytes`].
    #[must_use]
    pub fn compressed_bytes(&self) -> u64 {
        *self.wire_len.get_or_init(|| {
            let mut sink = CountingSink::default();
            self.write_wire_without_checksum(&mut sink);
            sink.written_bytes() + WIRE_CHECKSUM_BYTES as u64
        })
    }

    /// Serialize this shared dictionary into a self-contained, CRC32C-checksummed byte stream.
    ///
    /// # Panics
    /// Panics only if an internal invariant is broken, which is a bug in this crate; never on
    /// caller input.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let initial_cap = self
            .wire_len
            .get()
            .copied()
            .map_or(SHARED_DICT_MIN_BYTES, u64_to_usize);
        let mut out = Vec::with_capacity(initial_cap);
        self.write_wire_without_checksum(&mut out);
        let checksum = crc32c(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        let actual_len = out.len() as u64;
        let cached_len = *self.wire_len.get_or_init(|| actual_len);
        assert_eq!(
            actual_len, cached_len,
            "to_bytes and compressed_bytes run the same wire writer"
        );
        out
    }

    /// Deserialize, verify CRC32C, and structurally validate a [`SharedWholeDictionary`] from
    /// wire bytes produced by [`Self::to_bytes`].
    ///
    /// # Errors
    /// Returns [`CodecError`] on invalid magic/flags, checksum mismatch, truncated data, corrupt
    /// anchor/symbol tables, or unexpected trailing bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CodecError> {
        Self::from_bytes_inner::<ChecksumVerified>(bytes)
    }

    /// Deserialize a [`SharedWholeDictionary`] from integrity-trusted wire bytes (skipping CRC32C
    /// verification and per-anchor canonical sort checks).
    ///
    /// For untrusted inputs, always use [`Self::from_bytes`].
    ///
    /// # Errors
    /// Returns [`CodecError`] on invalid magic/flags, truncated data, corrupt framing, or
    /// unexpected trailing bytes.
    pub fn from_bytes_trusted(bytes: &[u8]) -> Result<Self, CodecError> {
        Self::from_bytes_inner::<Trusted>(bytes)
    }

    fn from_bytes_inner<S: IntegrityChecked>(bytes: &[u8]) -> Result<Self, CodecError> {
        let payload = verify_shared_dict_frame::<S>(bytes)?;
        let mut reader = WireReader::new(payload);
        let flags = reader.read_u8()?;
        if (flags & !DICT_FLAG_KNOWN_MASK) != 0 {
            return Err(CodecError::InvalidHeader);
        }
        let wire_compressed = (flags & DICT_FLAG_WIRE_COMPRESSED) != 0;
        let front_coded = (flags & DICT_FLAG_FRONT_CODED) != 0;
        let symbol_table = if wire_compressed {
            let table = SymbolTable::read_wire(&mut reader)?;
            if table.symbol_count() == 0 {
                return Err(CodecError::CorruptBlock {
                    detail: "SharedWholeDictionary SymbolTable is empty",
                });
            }
            Some(Arc::new(table))
        } else {
            None
        };
        let anchors = read_sorted_anchor_table_inner::<S>(
            &mut reader,
            front_coded,
            wire_compressed,
            0,
            BLOCK_UNCOMPRESSED_BYTES_MAX as usize,
            symbol_table.as_deref(),
        )?;
        reader.finish()?;

        let mut hasher = SipHasher24::with_frse_keys();
        hasher.extend_bytes(payload);
        let fingerprint = hasher.finish();
        debug_assert_eq!(
            fingerprint,
            compute_fingerprint_and_body_len(&anchors, symbol_table.as_ref()).0,
            "canonical wire bytes hash identically to write_wire_body"
        );
        let first_anchor_is_empty = anchors.count() > 0 && anchors.len_of(0) == 0;
        Ok(Self {
            anchors: Arc::new(anchors),
            symbol_table,
            fingerprint,
            first_anchor_is_empty,
            wire_len: Arc::new(OnceLock::from(bytes.len() as u64)),
            lookup: Arc::new(OnceLock::new()),
        })
    }

    fn write_wire_without_checksum(&self, out: &mut impl WireSink) {
        out.extend_bytes(SHARED_DICT_MAGIC);
        write_shared_dict_body(&self.anchors, self.symbol_table.as_ref(), out);
    }

    /// Look up `needle` in `O(1)` using the lazily built flat hash table.
    #[inline]
    pub(super) fn lookup(&self, needle: &[u8]) -> Option<u32> {
        let index = self
            .lookup
            .get_or_init(|| AnchorLookup::build(&self.anchors));
        index.get(&self.anchors, needle)
    }
}

fn verify_shared_dict_frame<S: IntegrityChecked>(bytes: &[u8]) -> Result<&[u8], CodecError> {
    if bytes.len() < SHARED_DICT_MIN_BYTES {
        if bytes.len() < SHARED_DICT_MAGIC.len() || !bytes.starts_with(SHARED_DICT_MAGIC) {
            return Err(CodecError::InvalidHeader);
        }
        return Err(CodecError::Truncated {
            expected: SHARED_DICT_MIN_BYTES as u64,
            actual: bytes.len() as u64,
        });
    }
    if !bytes.starts_with(SHARED_DICT_MAGIC) {
        return Err(CodecError::InvalidHeader);
    }
    let body_end = bytes.len() - WIRE_CHECKSUM_BYTES;
    let framed = &bytes[..body_end];
    if !S::IS_TRUSTED {
        let expected = u32::from_le_bytes([
            bytes[body_end],
            bytes[body_end + 1],
            bytes[body_end + 2],
            bytes[body_end + 3],
        ]);
        let actual = crc32c(framed);
        if actual != expected {
            return Err(CodecError::ChecksumMismatch { expected, actual });
        }
    }
    Ok(&framed[SHARED_DICT_MAGIC.len()..])
}

fn write_shared_dict_body(
    anchors: &AnchorTable<Sorted>,
    symbol_table: Option<&Arc<SymbolTable>>,
    out: &mut impl WireSink,
) {
    let wire_compressed = anchors.is_wire_compressed();
    let front_coded = anchors.is_front_coded();
    let mut flags = 0u8;
    if wire_compressed {
        flags |= DICT_FLAG_WIRE_COMPRESSED;
    }
    if front_coded {
        flags |= DICT_FLAG_FRONT_CODED;
    }
    out.push_byte(flags);
    if wire_compressed {
        symbol_table
            .expect("wire-compressed SharedWholeDictionary always carries a SymbolTable")
            .write_wire(out);
    }
    write_anchor_table(anchors, symbol_table, out);
}

fn compute_fingerprint_and_body_len(
    anchors: &AnchorTable<Sorted>,
    symbol_table: Option<&Arc<SymbolTable>>,
) -> (u128, u64) {
    let mut buf = Vec::new();
    write_shared_dict_body(anchors, symbol_table, &mut buf);
    let mut hasher = SipHasher24::with_frse_keys();
    hasher.extend_bytes(&buf);
    (hasher.finish(), buf.len() as u64)
}

impl FrseBlock {
    /// Attempt to encode `input` as a `WholeDictionary` block referencing an external
    /// [`SharedWholeDictionary`] (writing zero anchor-table bytes on the wire).
    ///
    /// Returns `Ok(Some(block))` when every valid row in `input` is present in `dict` (and, if
    /// `input` contains `NULL` rows alongside valid rows, `dict` contains the empty anchor `""`).
    /// Returns `Ok(None)` immediately on the first unseen value so the caller can fall back to
    /// self-contained encoding.
    ///
    /// # Errors
    /// Returns [`CodecError::InvalidInput`] or [`CodecError::LimitExceeded`] if `input` violates
    /// structural or block-capacity preconditions.
    pub fn try_encode_with_shared_dictionary(
        input: EncodeInput<'_>,
        dict: &SharedWholeDictionary,
        config: &CodecConfig,
    ) -> Result<Option<Self>, CodecError> {
        match input.source {
            EncodeSource::Slices(rows) => {
                let rows_source =
                    SliceRows::new_at(rows, input.validity, input.validity_bit_offset)?;
                Ok(Self::encode_source_with_shared_dictionary(
                    rows_source,
                    dict,
                    config,
                ))
            }
            EncodeSource::Offsets { data, byte_offsets } => match byte_offsets {
                OffsetSlice::I32(offsets) => {
                    let rows_source =
                        FlatRows::new_at(data, offsets, input.validity, input.validity_bit_offset)?;
                    Ok(Self::encode_source_with_shared_dictionary(
                        rows_source,
                        dict,
                        config,
                    ))
                }
                OffsetSlice::U32(offsets) => {
                    let rows_source =
                        FlatRows::new_at(data, offsets, input.validity, input.validity_bit_offset)?;
                    Ok(Self::encode_source_with_shared_dictionary(
                        rows_source,
                        dict,
                        config,
                    ))
                }
                OffsetSlice::I64(offsets) => {
                    let rows_source =
                        FlatRows::new_at(data, offsets, input.validity, input.validity_bit_offset)?;
                    Ok(Self::encode_source_with_shared_dictionary(
                        rows_source,
                        dict,
                        config,
                    ))
                }
            },
        }
    }

    fn encode_source_with_shared_dictionary<'a, R: OwnedRowSource<'a>>(
        rows: R,
        dict: &SharedWholeDictionary,
        config: &CodecConfig,
    ) -> Option<Self> {
        let row_count = rows.len();
        // Empty or all-NULL block encodes compactly as self-contained `Direct + Empty`.
        if rows.null_count() == row_count {
            return Some(Self::finish_zero_payload(rows, config.checksum()));
        }
        // Nullable WholeDictionary blocks map NULL rows to anchor 0 (`""`).
        if rows.has_nulls() && !dict.first_anchor_is_empty() {
            return None;
        }
        if dict.is_empty() {
            return None;
        }
        let mut ids = Vec::with_capacity(row_count);
        let mut total_raw = 0u32;
        for row_index in 0..row_count {
            match rows.row_opt(row_index) {
                None => ids.push(0),
                Some(row) => {
                    let anchor_id = dict.lookup(row)?;
                    ids.push(anchor_id);
                    total_raw += narrow::<u32, _>(row.len());
                }
            }
        }
        let mini_ids = MiniBlockIds::encode(&ids, dict.anchor_count())?;
        let group_out_offsets = encode_whole_dictionary_group_offsets(
            &mini_ids,
            &ids,
            &dict.anchors.byte_offsets,
            row_count,
        );
        assert_eq!(
            group_out_offsets.last().copied(),
            Some(total_raw),
            "mini-block groups cover every row, and NULL rows map to the empty anchor"
        );
        drop(ids);

        Some(Self::assemble(
            rows,
            config.checksum(),
            BlockContents {
                total_raw_bytes: total_raw,
                symbol_table: None,
                external_seed_fingerprint: None,
                external_whole_dict_fingerprint: Some(dict.fingerprint()),
                data: BlockData::WholeDictionary {
                    anchors: LazyAnchorTable::from_shared(Arc::clone(&dict.anchors)),
                    ids: mini_ids,
                    group_out_offsets: OnceLock::from(group_out_offsets),
                },
            },
        ))
    }
}
