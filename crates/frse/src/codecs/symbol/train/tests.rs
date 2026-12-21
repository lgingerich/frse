use std::cell::Cell;
use std::collections::HashSet;

use super::super::SYMBOLS_MAX;
use super::sample::ROW_DISJOINT_MIN_ROWS;
use super::workspace::multi_byte_net_gain;
use super::*;
use crate::config::TRAINING_SAMPLE_CHUNK_BYTES_MAX;

struct CountingRows<'a>(&'a [Option<&'a [u8]>], usize, Cell<usize>);

impl<'a> CountingRows<'a> {
    fn new(rows: &'a [Option<&'a [u8]>]) -> Self {
        Self(
            rows,
            rows.iter().filter(|r| r.is_none()).count(),
            Cell::new(0),
        )
    }
}

impl<'a> RowSource<'a> for CountingRows<'a> {
    fn len(&self) -> usize {
        self.0.len()
    }
    fn has_nulls(&self) -> bool {
        self.1 > 0
    }
    fn null_count(&self) -> usize {
        self.1
    }
    fn row(&self, i: usize) -> &'a [u8] {
        self.0[i].unwrap_or(&[])
    }
    fn row_opt(&self, i: usize) -> Option<&'a [u8]> {
        self.2.set(self.2.get() + 1);
        self.0[i]
    }
}

#[test]
fn valid_nonempty_sampling_single_pass_determinism() {
    let s1: Vec<Vec<u8>> = (0..4000usize)
        .map(|i| format!("row-{i:05}-payload-abcdefghijklmnopqrstuvwxyz-0123456789").into_bytes())
        .collect();
    let o1: Vec<Option<&[u8]>> = s1
        .iter()
        .enumerate()
        .map(|(i, b)| (i % 4 != 0).then_some(b.as_slice()))
        .collect();
    let src = CountingRows::new(&o1);
    let scan = scan_present_bytes(&src);
    src.2.set(0);
    let raw = u64_to_usize(scan.scanned_raw());
    let train_budget = 32 * 1024;
    let a = collect_training_and_validation_samples(&src, &scan, raw, train_budget, true);
    // With 75% valid rows, coprime striding visits O(sample) rows, far below `src.len()`.
    assert!(src.2.get() < src.len());
    let b = collect_training_and_validation_samples(&src, &scan, raw, train_budget, true);
    assert_eq!((&a.train, &a.validation), (&b.train, &b.validation));
    assert!(a.train_bytes > 0 && a.validation_bytes > 0);
    let bud = train_budget + (train_budget / 4).clamp(4096, 16 * 1024);
    assert!(
        a.total_bytes() >= bud && a.total_bytes() <= bud + 4096 + TRAINING_SAMPLE_CHUNK_BYTES_MAX
    );
    let (ts, vs): (HashSet<&[u8]>, HashSet<&[u8]>) = (
        a.train.iter().copied().collect(),
        a.validation.iter().copied().collect(),
    );
    assert_eq!(
        (ts.len(), vs.len(), ts.is_disjoint(&vs)),
        (a.train.len(), a.validation.len(), true)
    );
    assert!(
        a.train
            .iter()
            .chain(&a.validation)
            .any(|r| r.starts_with(b"row-000"))
    );
    assert!(
        a.train
            .iter()
            .chain(&a.validation)
            .any(|r| r.starts_with(b"row-039"))
    );
    // U8 sub-striding must remain strictly disjoint from U12 validation.
    let (u8_train, _u8_heads, u8_bytes) = a.sub_stride_train(16 * 1024);
    assert!(u8_bytes > 0);
    assert!(u8_train.iter().all(|s| !vs.contains(s)));
}

#[test]
fn valid_nonempty_sampling_skewed_fallback() {
    let s2: Vec<Vec<u8>> = (0..5000usize)
        .map(|i| match i {
            _ if i % 5 < 3 => Vec::new(),
            _ if i % 50 == 4 => [format!("L{i:04}:").into_bytes(), vec![b'x'; 234]].concat(),
            _ => format!("s{i:04}").into_bytes(),
        })
        .collect();
    let o2: Vec<Option<&[u8]>> = s2.iter().map(|row| Some(row.as_slice())).collect();
    let src2 = CountingRows::new(&o2);
    let scan2 = scan_present_bytes(&src2);
    src2.2.set(0);
    let raw2 = u64_to_usize(scan2.scanned_raw());
    let sp = collect_training_and_validation_samples(&src2, &scan2, raw2, 16 * 1024, true);
    assert!(src2.2.get() <= src2.len() * 2);
    let mut seen = HashSet::new();
    assert!(
        sp.train
            .iter()
            .chain(&sp.validation)
            .all(|&r| seen.insert(r))
    );
    let mut scratch = EncodeScratch::default();
    let (tbl, _enc) =
        SymbolTable::train_scaled(&src2, raw2, &CodecConfig::default(), false, &mut scratch);
    assert!(tbl.symbol_count() > 0 && s2.iter().all(|row| tbl.might_contain_bytes(row)));
}

fn assert_probe_matches(
    rows: &[&[u8]],
    target: usize,
    mine_long_prefixes: bool,
    want_w: SymbolWidth,
) {
    let cfg = CodecConfig::default();
    let mut scratch = EncodeScratch::default();
    let (tbl, mut enc) =
        SymbolTable::train_scaled(&rows, target, &cfg, mine_long_prefixes, &mut scratch);
    let (mut ref_off, mut ref_pay) = (Vec::new(), Vec::new());
    enc.encode_rows_uniform(&rows, &mut ref_off, &mut ref_pay);
    let p = SymbolTable::probe_wire_sizes(
        &rows,
        &cfg,
        SymbolProbeOptions {
            target_raw_bytes: target as u64,
            mine_long_prefixes,
            out_of_sample: false,
            active_slot_counts: None,
        },
        &mut scratch,
    )
    .expect("probe");
    assert_eq!(
        (
            p.table_wire_len as usize,
            &p.residual_token_offsets,
            u64_to_usize(p.residual_payload_bytes),
            tbl.width()
        ),
        (tbl.wire_len(), &ref_off, ref_pay.len(), want_w)
    );
}

#[test]
fn scratch_probe_matches_symbol_table_and_encoder_on_u8_u12_and_empty() {
    let u8_s: Vec<Vec<u8>> = (0..128usize)
        .map(|i| {
            format!(
                "/v1/items/cat-{:02}/item-{i:04}?region=us-east-{}&active=true",
                i % 7,
                i % 3
            )
            .into_bytes()
        })
        .collect();
    let u8_r: Vec<&[u8]> = u8_s.iter().map(Vec::as_slice).collect();
    assert_probe_matches(&u8_r, 8 * 1024, false, SymbolWidth::U8);
    assert_probe_matches(&u8_r, 8 * 1024, true, SymbolWidth::U8);

    let vocab: Vec<Vec<u8>> = (0..320usize)
        .map(|id| {
            [
                format!("P{id:03}_tok_{id:03}").into_bytes(),
                vec![
                    0x80 + narrow::<u8, _>(id % 120),
                    0x21 + narrow::<u8, _>((id / 3) % 60),
                ],
            ]
            .concat()
        })
        .collect();
    let u12_s: Vec<Vec<u8>> = (0..1024usize)
        .map(|i| {
            (0..4)
                .map(|k| vocab[(i * 7 + k * 79) % vocab.len()].as_slice())
                .collect::<Vec<_>>()
                .join(&b'|')
        })
        .collect();
    let u12_r: Vec<&[u8]> = u12_s.iter().map(Vec::as_slice).collect();
    assert_probe_matches(&u12_r, 512 * 1024, false, SymbolWidth::U12);

    let empty: &[&[u8]] = &[b"", b""];
    let mut scratch = EncodeScratch::default();
    assert!(
        SymbolTable::probe_wire_sizes(
            &empty,
            &CodecConfig::default(),
            SymbolProbeOptions {
                target_raw_bytes: 0,
                mine_long_prefixes: true,
                out_of_sample: false,
                active_slot_counts: None,
            },
            &mut scratch,
        )
        .is_none()
    );
}

fn make_tagged_long_rows(row_count: usize, tiles_per_row: usize) -> Vec<Vec<u8>> {
    (0..row_count)
        .map(|row_id| {
            let mut row = Vec::with_capacity(tiles_per_row * TRAINING_SAMPLE_CHUNK_BYTES_MAX);
            for tile in 0..tiles_per_row {
                let tag = format!("R{row_id:04}:T{tile:03}:");
                row.extend_from_slice(tag.as_bytes());
                row.resize(
                    (tile + 1) * TRAINING_SAMPLE_CHUNK_BYTES_MAX,
                    b'a' + narrow::<u8, _>((row_id + tile) % 26),
                );
            }
            row
        })
        .collect()
}

fn tagged_tile_row_id(tile: &[u8]) -> usize {
    assert_eq!(tile[0], b'R');
    std::str::from_utf8(&tile[1..5])
        .expect("ascii row id")
        .parse()
        .expect("numeric row id")
}

#[test]
fn train_validation_split_is_row_disjoint_for_long_rows_and_falls_back_below_eight() {
    let long_owned = make_tagged_long_rows(64, 12);
    let long_vec: Vec<&[u8]> = long_owned.iter().map(Vec::as_slice).collect();
    let long_rows = long_vec.as_slice();
    let scan = scan_present_bytes(&long_rows);
    let raw = u64_to_usize(scan.scanned_raw());
    let split =
        collect_training_and_validation_samples(&long_rows, &scan, raw * 16, 128 * 1024, true);
    assert!(split.train_bytes > 0 && split.validation_bytes > 0);
    assert!(
        split.train.len() + split.validation.len() > long_rows.len(),
        "top_up_long_row_tiles should emit multiple tiles per row"
    );
    let train_rows: HashSet<usize> = split.train.iter().map(|t| tagged_tile_row_id(t)).collect();
    let val_rows: HashSet<usize> = split
        .validation
        .iter()
        .map(|t| tagged_tile_row_id(t))
        .collect();
    assert!(
        train_rows.is_disjoint(&val_rows),
        "train and validation must be strictly row-disjoint when row_count >= {ROW_DISJOINT_MIN_ROWS}"
    );

    let ten_owned = make_tagged_long_rows(10, 128);
    let ten_vec: Vec<&[u8]> = ten_owned.iter().map(Vec::as_slice).collect();
    let ten_rows = ten_vec.as_slice();
    let scan10 = scan_present_bytes(&ten_rows);
    let raw10 = u64_to_usize(scan10.scanned_raw());
    let split10 =
        collect_training_and_validation_samples(&ten_rows, &scan10, raw10, 256 * 1024, true);
    assert!(split10.train_bytes > 0 && split10.validation_bytes > 0);
    let train10: HashSet<usize> = split10
        .train
        .iter()
        .map(|t| tagged_tile_row_id(t))
        .collect();
    let val10: HashSet<usize> = split10
        .validation
        .iter()
        .map(|t| tagged_tile_row_id(t))
        .collect();
    assert!(train10.is_disjoint(&val10));

    // Below `ROW_DISJOINT_MIN_ROWS`, split falls back to tile-disjoint sampling.
    let four_owned = make_tagged_long_rows(4, 160);
    let four_vec: Vec<&[u8]> = four_owned.iter().map(Vec::as_slice).collect();
    let four_rows = four_vec.as_slice();
    let scan4 = scan_present_bytes(&four_rows);
    let raw4 = u64_to_usize(scan4.scanned_raw());
    let split4 = collect_training_and_validation_samples(&four_rows, &scan4, raw4, 96 * 1024, true);
    assert!(split4.train_bytes > 0 && split4.validation_bytes > 0);
    let train_tiles: HashSet<&[u8]> = split4.train.iter().copied().collect();
    let val_tiles: HashSet<&[u8]> = split4.validation.iter().copied().collect();
    assert!(train_tiles.is_disjoint(&val_tiles));
}

#[test]
fn small_subsample_keeps_compact_row_disjoint_validation() {
    let small_owned: Vec<Vec<u8>> = (0..1024usize)
        .map(|i| {
            format!(
                "query-{i:04}-word-{:03}-extra-text-segment-payload-end",
                i % 197
            )
            .into_bytes()
        })
        .collect();
    let small_vec: Vec<&[u8]> = small_owned.iter().map(Vec::as_slice).collect();
    let small_rows = small_vec.as_slice();
    let scan_small = scan_present_bytes(&small_rows);
    let raw_small = u64_to_usize(scan_small.scanned_raw());
    let split_small = collect_training_and_validation_samples(
        &small_rows,
        &scan_small,
        raw_small * 26,
        stage_sample_budget(SYMBOLS_MAX, raw_small),
        true,
    );
    assert!(split_small.validation_bytes > 0);
    assert!(
        (split_small.train_bytes as usize) * 10 >= raw_small * 9,
        "expected >= 90% of small subsample in train, got {} / {raw_small}",
        split_small.train_bytes
    );
    let small_train: HashSet<&[u8]> = split_small.train.iter().copied().collect();
    let small_val: HashSet<&[u8]> = split_small.validation.iter().copied().collect();
    assert!(small_train.is_disjoint(&small_val));
}

#[test]
fn lpm_bpe_u12_fills_close_to_final_cap_on_high_vocabulary_text() {
    let alphabet = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-";
    let words: Vec<Vec<u8>> = (0..3600usize)
        .map(|id| {
            let mut x = (id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A;
            (0..8)
                .map(|_| {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                    alphabet[((x >> 33) as usize) & 63]
                })
                .collect()
        })
        .collect();
    let rows_owned: Vec<Vec<u8>> = (0..12_000usize)
        .map(|i| {
            (0..6)
                .map(|k| words[(i * 7 + k * 593) % words.len()].as_slice())
                .collect::<Vec<_>>()
                .join(&b'/')
        })
        .collect();
    let rows_vec: Vec<&[u8]> = rows_owned.iter().map(Vec::as_slice).collect();
    let rows = rows_vec.as_slice();
    let total_raw: usize = rows.iter().map(|r| r.len()).sum();
    let mut scratch = EncodeScratch::default();
    let (tbl, _enc) = SymbolTable::train_scaled(
        &rows,
        total_raw * 4,
        &CodecConfig::default(),
        false,
        &mut scratch,
    );
    assert_eq!(tbl.width(), SymbolWidth::U12);
    assert!(
        usize::from(tbl.symbol_count()) >= 3900,
        "expected U12 Geo-LPM-BPE to fill close to {SYMBOLS_MAX} slots, got {}",
        tbl.symbol_count()
    );
}

#[test]
fn multi_byte_net_gain_continuity_and_exact_u12_break_even() {
    // 1. At `train_scale == 1.0`, `hits == 1` is always rejected (even for L=16 in U12).
    for len in 2..=16 {
        assert!(multi_byte_net_gain(1, len, 1.0, SymbolWidth::U8).is_none());
        assert!(multi_byte_net_gain(1, len, 1.0, SymbolWidth::U12).is_none());
    }

    // 2. Continuity at `train_scale == 1.0` for hits >= 2 (no jump at 1.05).
    let at_1 = multi_byte_net_gain(4, 3, 1.0, SymbolWidth::U12).expect("profitable");
    let just_above_1 = multi_byte_net_gain(4, 3, 1.0 + 1e-9, SymbolWidth::U12).expect("profitable");
    assert!((just_above_1 - at_1).abs() < 1e-6);

    // 3. Net gain over raw bytes `(L - code_bytes)` vs wire cost `1 + L`:
    //    - U12 L = 2: saving = 0.5 B/hit, wire_cost = 3 B -> hits=6 breaks even (0.0), hits=7 passes (+0.5).
    assert!(multi_byte_net_gain(6, 2, 1.0, SymbolWidth::U12).is_none());
    let l2_h7 = multi_byte_net_gain(7, 2, 1.0, SymbolWidth::U12).expect("L=2, hits=7 profitable");
    assert!((l2_h7 - 0.5).abs() < 1e-9);
    //    - U12 L = 3: saving = 1.5 B/hit, wire_cost = 4 B -> hits=2 fails (-1.0), hits=3 passes (+0.5).
    assert!(multi_byte_net_gain(2, 3, 1.0, SymbolWidth::U12).is_none());
    let l3_h3 = multi_byte_net_gain(3, 3, 1.0, SymbolWidth::U12).expect("L=3, hits=3 profitable");
    assert!((l3_h3 - 0.5).abs() < 1e-9);
    //    - U8 L = 2: saving = 1.0 B/hit, wire_cost = 3 B -> hits=3 breaks even (0.0), hits=4 passes (+1.0).
    assert!(multi_byte_net_gain(3, 2, 1.0, SymbolWidth::U8).is_none());
    let u8_l2_h4 =
        multi_byte_net_gain(4, 2, 1.0, SymbolWidth::U8).expect("U8 L=2, hits=4 profitable");
    assert!((u8_l2_h4 - 1.0).abs() < 1e-9);
}

#[test]
fn u12_break_even_gate_skips_short_rows_and_high_compression_blocks() {
    // 1. Short-row 1M x 2B block: P_12_min = ceil(1.5 * 1M) = 1.5M, so U8 at ~1.0M skips U12.
    let floor_short = u12_wire_floor(2_000_000, 1_000_000, 64, false);
    assert_eq!(floor_short, 1_500_000 + (4 + 128 + 3 * 193));
    assert!(!u12_beats_margin(1_050_000, floor_short, 3));
    assert!(!u12_beats_margin(1_500_000, floor_short, 0));

    // 2. High-compression 1 MiB block: P_12_min = ceil(1.5 * ceil(1 MiB / BODY_PHRASE_LEN_MAX)) = 12,288 B.
    //    When U8 already achieves <= 13 KiB total, U12 cannot clear even 0% or 3% margin.
    let raw_1mib = 1024 * 1024u64;
    let floor_1mib = u12_wire_floor(raw_1mib, 8_192, 64, false);
    assert_eq!(floor_1mib, 12_288 + (4 + 128 + 3 * 193));
    assert!(!u12_beats_margin(13_000, floor_1mib, 3));
    //    When U8 is 300 KiB, U12 is allowed to compete.
    assert!(u12_beats_margin(300_000, floor_1mib, 3));

    // 3. Respects default 3% U12 margin vs 0% margin.
    let cfg = CodecConfig::default();
    assert!(!u12_beats_margin(102, 100, cfg.u12_margin_percent()));
    assert!(u12_beats_margin(102, 100, 0));
}

#[test]
fn evenly_strided_long_row_tiling_covers_full_blob_and_trailing_tail() {
    // Single 2 MiB + 123 B blob with distinct 512 B tiles including a 123 B tail tile.
    let tile_size = TRAINING_SAMPLE_CHUNK_BYTES_MAX;
    let full_tiles = 4096usize;
    let tail_len = 123usize;
    let mut blob = Vec::with_capacity(full_tiles * tile_size + tail_len);
    for t in 0..full_tiles {
        let tag = format!("T{t:05}:");
        blob.extend_from_slice(tag.as_bytes());
        blob.resize((t + 1) * tile_size, b'x');
    }
    blob.extend_from_slice(b"TAIL_MARKER_END");
    blob.resize(full_tiles * tile_size + tail_len, b'z');

    let rows: &[&[u8]] = &[blob.as_slice()];
    let scan = scan_present_bytes(&rows);
    let raw = u64_to_usize(scan.scanned_raw());
    let split = collect_training_and_validation_samples(&rows, &scan, raw, 64 * 1024, true);

    let mut max_tile_id = 0usize;
    let mut saw_late_quarter = false;
    for &slice in split.train.iter().chain(&split.validation) {
        if slice.starts_with(b"TAIL_MARKER_END") {
            saw_late_quarter = true;
        } else if slice.starts_with(b"T") {
            let id: usize = std::str::from_utf8(&slice[1..6])
                .expect("ascii tile id")
                .parse()
                .expect("tile id");
            max_tile_id = max_tile_id.max(id);
            if id >= (full_tiles * 3) / 4 {
                saw_late_quarter = true;
            }
        }
    }
    assert!(
        saw_late_quarter && max_tile_id >= (full_tiles * 3) / 4,
        "expected evenly-strided tiling to reach final quarter of 2 MiB blob, max_tile_id={max_tile_id}"
    );

    // Also verify a smaller blob (4 KiB + 123 B) includes the exact trailing partial tail tile.
    let mut small_blob = vec![b'a'; 8 * tile_size];
    small_blob.extend_from_slice(b"TAIL_MARKER_123");
    small_blob.resize(8 * tile_size + tail_len, b'z');
    let small_rows: &[&[u8]] = &[small_blob.as_slice()];
    let small_scan = scan_present_bytes(&small_rows);
    let small_raw = u64_to_usize(small_scan.scanned_raw());
    let small_split = collect_training_and_validation_samples(
        &small_rows,
        &small_scan,
        small_raw,
        16 * 1024,
        false,
    );
    assert!(
        small_split
            .train
            .iter()
            .any(|s| s.starts_with(b"TAIL_MARKER_123") && s.len() == tail_len),
        "trailing partial tail tile must be sampled"
    );
}

#[test]
fn single_null_in_large_block_stays_o_sample() {
    let owned: Vec<Vec<u8>> = (0..10_000usize)
        .map(|i| format!("item-{i:06}-payload-data-for-sampling").into_bytes())
        .collect();
    let mut opts: Vec<Option<&[u8]>> = owned.iter().map(|v| Some(v.as_slice())).collect();
    opts[5_000] = None;
    let src = CountingRows::new(&opts);
    let scan = scan_present_bytes(&src);
    src.2.set(0);
    let raw = u64_to_usize(scan.scanned_raw());
    let split = collect_training_and_validation_samples(&src, &scan, raw, 16 * 1024, false);
    assert!(split.train_bytes >= 16 * 1024);
    assert!(
        src.2.get() < 1500,
        "1 NULL in 10,000 rows must stay O(sample), but touched {} rows",
        src.2.get()
    );
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn make_random_binary_vocab_rows(vocab_size: usize, seed: u64, skewed: bool) -> Vec<Vec<u8>> {
    let mut vrng = seed;
    let vocab: Vec<[u8; 16]> = (0..vocab_size)
        .map(|_| {
            let mut tok = [0u8; 16];
            for b in &mut tok {
                *b = (splitmix64(&mut vrng) >> 56) as u8;
            }
            tok
        })
        .collect();
    (0..8_192usize)
        .map(|_| {
            let mut row = Vec::with_capacity(64);
            for _ in 0..4usize {
                let u = u64_to_usize(splitmix64(&mut vrng)) % vocab_size;
                let tok_idx = if skewed { (u * u) / vocab_size } else { u };
                row.extend_from_slice(&vocab[tok_idx]);
            }
            row
        })
        .collect()
}

#[test]
fn incompressible_fast_reject_skips_u12_on_random_binary_but_keeps_3k_vocab() {
    // 1. Pure random 256-byte binary must fast-reject U12 and encode as Raw.
    let mut rng = 0xCAFE_BABE_1234_5678u64;
    let random_owned: Vec<Vec<u8>> = (0..1024usize)
        .map(|_| {
            (0..64)
                .map(|_| (splitmix64(&mut rng) >> 56) as u8)
                .collect()
        })
        .collect();
    let random_refs: Vec<&[u8]> = random_owned.iter().map(Vec::as_slice).collect();
    assert!(is_incompressible_binary(&random_refs));
    let mut scratch = EncodeScratch::default();
    let random_raw: usize = random_refs.iter().map(|r| r.len()).sum();
    let (random_tbl, _) = SymbolTable::train_scaled(
        &random_refs.as_slice(),
        random_raw,
        &CodecConfig::default(),
        true,
        &mut scratch,
    );
    assert_eq!(random_tbl.width(), SymbolWidth::U8);
    assert!(!random_tbl.has_multi_byte_phrases());
    let buf = crate::FrseCodec::default()
        .encode(&random_refs)
        .expect("encode random binary");
    assert_eq!(buf.as_page().residual_mode(), crate::ResidualMode::Raw);

    // 2. 1,000- and 3,000-token uniform random 16-byte binary vocabularies must pass the
    //    8 KiB bigram gate (`distinct_bigrams <= 14_100`), and 1,000-token trains U12.
    for vocab_size in [1_000usize, 3_000usize] {
        let owned = make_random_binary_vocab_rows(
            vocab_size,
            0x1357_9BDF_2468_ACE0u64 ^ (vocab_size as u64),
            false,
        );
        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        assert!(!is_incompressible_binary(&refs));
        if vocab_size == 1_000 {
            let raw: usize = refs.iter().map(|r| r.len()).sum();
            let (tbl, _) = SymbolTable::train_scaled(
                &refs.as_slice(),
                raw,
                &CodecConfig::default(),
                false,
                &mut scratch,
            );
            assert_eq!(tbl.width(), SymbolWidth::U12);
            assert!(tbl.has_multi_byte_phrases());
        }
    }

    // 3. A 3,000-token skewed random 16-byte binary vocabulary (all 256 bytes present) must
    //    both pass the bigram gate and train U12.
    let skewed_owned = make_random_binary_vocab_rows(3_000, 0x2468_ACE0_1357_9BDFu64, true);
    let skewed_refs: Vec<&[u8]> = skewed_owned.iter().map(Vec::as_slice).collect();
    assert!(!is_incompressible_binary(&skewed_refs));
    let skewed_raw: usize = skewed_refs.iter().map(|r| r.len()).sum();
    let (skewed_tbl, _) = SymbolTable::train_scaled(
        &skewed_refs.as_slice(),
        skewed_raw * 4,
        &CodecConfig::default(),
        false,
        &mut scratch,
    );
    assert_eq!(skewed_tbl.width(), SymbolWidth::U12);
    assert!(skewed_tbl.has_multi_byte_phrases());
}

#[test]
fn progressive_train_budget_covers_rows_uniformly() {
    let rows_owned: Vec<Vec<u8>> = (0..2000usize)
        .map(|i| format!("row-{i:04}-payload-0123456789abcdef0123456789abcdef").into_bytes())
        .collect();
    let rows_vec: Vec<&[u8]> = rows_owned.iter().map(Vec::as_slice).collect();

    let rows = rows_vec.as_slice();
    let scan = scan_present_bytes(&rows);
    let raw = u64_to_usize(scan.scanned_raw());
    let split = collect_training_and_validation_samples(&rows, &scan, raw, 64 * 1024, true);

    let mut seen_start = false;
    let mut seen_end = false;
    let (visited, all) = sample::for_each_strided_budget(
        &split.train,
        split.train_bytes as usize,
        16 * 1024,
        |slice| {
            if slice.starts_with(b"row-0") {
                seen_start = true;
            } else if slice.starts_with(b"row-1") {
                seen_end = true;
            }
        },
    );
    assert!(!all && visited >= 16 * 1024 && visited < split.train_bytes as usize);
    assert!(
        seen_start && seen_end,
        "progressive traversal must cover start and end slices"
    );

    let mut full_bytes = 0usize;
    let (visited_full, all_full) = sample::for_each_strided_budget(
        &split.train,
        split.train_bytes as usize,
        split.train_bytes as usize,
        |s| {
            full_bytes += s.len();
        },
    );
    assert!(all_full);
    assert_eq!(visited_full, split.train_bytes as usize);
    assert_eq!(full_bytes, split.train_bytes as usize);
}

fn make_hex_pair_rows() -> Vec<Vec<u8>> {
    // 100 random 16-byte hex tokens concatenated in pairs (8,192 rows, 256 KiB raw).
    let hex = b"0123456789abcdef";
    let mut rng = 0x5EED_CAFE_1234_5678u64;
    let pool: Vec<Vec<u8>> = (0..100usize)
        .map(|_| {
            (0..16)
                .map(|_| hex[u64_to_usize(splitmix64(&mut rng)) & 15])
                .collect()
        })
        .collect();
    (0..8_192usize)
        .map(|i| {
            let mut row = pool[i % 100].clone();
            row.extend_from_slice(&pool[(i / 100) % 100]);
            row
        })
        .collect()
}

#[test]
fn u12_coalesced_vocab_promotes_to_u8_and_blocks_bogus_long_prefixes() {
    // U8 alone chokes on 256 competing hex bigrams, while U12's stepping-stone headroom
    // coalesces them into <= 256 long phrases and promotes the superior table as U8.
    let rows_owned = make_hex_pair_rows();
    let rows_vec: Vec<&[u8]> = rows_owned.iter().map(Vec::as_slice).collect();
    let rows = rows_vec.as_slice();
    let total_raw: usize = rows.iter().map(|r| r.len()).sum();

    let mut scratch = EncodeScratch::default();
    let (tbl, mut enc) = SymbolTable::train_scaled(
        &rows,
        total_raw,
        &CodecConfig::default(),
        false,
        &mut scratch,
    );
    assert_eq!(tbl.width(), SymbolWidth::U8);
    assert!(usize::from(tbl.symbol_count()) <= 256);
    let mut payload = Vec::new();
    let mut offsets = Vec::new();
    enc.encode_rows_uniform(&rows, &mut offsets, &mut payload);
    assert!(
        tbl.wire_len() + payload.len() < total_raw / 6,
        "promoted U8 table should compress 100-token hex pairs by >6x, got {} B",
        tbl.wire_len() + payload.len()
    );

    // With `mine_long_prefixes = true`, per-prefix min_hits + 16B parent-branch guard must
    // prevent 17B `pool[k] + next_char` noise from shattering `table16` (>10x ratio).
    let (hex_tbl, _) = SymbolTable::train(&rows, &CodecConfig::default(), true, &mut scratch);
    assert_eq!(
        hex_tbl.prefix_count(),
        0,
        "16B hex token pairs must not mine 17B+ LongPrefixes"
    );
    assert_eq!(hex_tbl.width(), SymbolWidth::U8);
    let hex_buf = crate::FrseCodec::default()
        .encode(&rows_vec)
        .expect("encode hex_token_pairs");
    assert!(
        hex_buf.compressed_bytes() * 10 < total_raw,
        "hex_token_pairs_32B must exceed 10x compression, got {} / {} ({:.2}x)",
        total_raw,
        hex_buf.compressed_bytes(),
        (total_raw as f64) / (hex_buf.compressed_bytes() as f64)
    );
}

#[test]
fn interleaved_token_offsets_stay_bounded() {
    // Mostly-empty tiled long-row ratio (`32` tiles from `1` non-empty row in `1_000_000`
    // total slots): previously allocated ~57.6 MiB (`14.4M` u32s). Must stay bounded to
    // `<= INTERLEAVED_TOKEN_OFFSETS_MAX + 1` while preserving both 0 and nonzero deltas.
    let tile_tokens = vec![128u32; 32];
    let offsets = build_interleaved_token_offsets(&tile_tokens, 1_000_000, 1);
    assert!(
        offsets.len() <= INTERLEAVED_TOKEN_OFFSETS_MAX + 1,
        "interleaved token offsets must stay bounded, got {}",
        offsets.len()
    );
    let zero_deltas = offsets.windows(2).filter(|w| w[1] == w[0]).count();
    let nonzero_deltas = offsets.windows(2).filter(|w| w[1] > w[0]).count();
    assert!(zero_deltas > 0 && nonzero_deltas > 0);
}

#[test]
fn long_prefix_guards_block_sparse_prose() {
    // Sparse prose where only 4% of rows share a 28-byte opening must not activate
    // `LongPrefix` (blocked by the >= 15% row-coverage gate).
    let words = [
        "analytics",
        "warehouse",
        "columnar",
        "storage",
        "query",
        "vectorized",
        "pipeline",
        "latency",
        "throughput",
        "compression",
        "encoding",
        "partition",
        "scheduler",
        "execution",
        "predicate",
        "projection",
        "parquet",
        "catalog",
        "snapshot",
        "streaming",
    ];
    let mut rng = 0x1234_ABCD_9876_5432u64;
    let prose_owned: Vec<Vec<u8>> = (0..2_048usize)
        .map(|i| {
            let w0 = words[u64_to_usize(splitmix64(&mut rng)) % words.len()];
            let w1 = words[u64_to_usize(splitmix64(&mut rng)) % words.len()];
            let w2 = words[u64_to_usize(splitmix64(&mut rng)) % words.len()];
            let w3 = words[u64_to_usize(splitmix64(&mut rng)) % words.len()];
            if i % 25 == 0 {
                format!("In accordance with section 4: {w0} {w1} {i}").into_bytes()
            } else {
                format!("{w0} {w1} {w2} {w3} {i}").into_bytes()
            }
        })
        .collect();
    let prose_refs: Vec<&[u8]> = prose_owned.iter().map(Vec::as_slice).collect();
    let mut scratch = EncodeScratch::default();
    let (prose_tbl, _) = SymbolTable::train(
        &prose_refs.as_slice(),
        &CodecConfig::default(),
        true,
        &mut scratch,
    );
    assert_eq!(
        prose_tbl.prefix_count(),
        0,
        "4% opening overlap in prose must stay below 15% LongPrefix coverage gate"
    );
}

#[test]
fn u12_full_long_prefix_strip_preserves_usage_and_roundtrips() {
    // Regression test: 8 distinct 32-byte strings whose union covers all 256 byte values
    // (`distinct_bytes == 256`), repeated 500x each. `U12` mines all 8 as `LongPrefix`es,
    // strips 100% of training bytes (`stripped_bytes == 0`), seeds active singles without
    // running `run_lpm_bpe`, and must keep `active.usage.len() == active.spans.len()`.
    let patterns: Vec<Vec<u8>> = (0..8usize)
        .map(|p| (0..32usize).map(|j| narrow::<u8, _>(p * 32 + j)).collect())
        .collect();
    let rows_owned: Vec<Vec<u8>> = (0..4_000usize)
        .map(|i| patterns[i % patterns.len()].clone())
        .collect();
    let rows_refs: Vec<&[u8]> = rows_owned.iter().map(Vec::as_slice).collect();
    let mut scratch = EncodeScratch::default();
    let (tbl, mut enc) = SymbolTable::train(
        &rows_refs.as_slice(),
        &CodecConfig::default(),
        true,
        &mut scratch,
    );
    assert_eq!(tbl.width(), SymbolWidth::U12);
    assert_eq!(tbl.prefix_count(), 8);
    assert_eq!(tbl.body_count(), 256);
    let (mut offsets, mut payload) = (Vec::new(), Vec::new());
    enc.encode_rows_uniform(&rows_refs.as_slice(), &mut offsets, &mut payload);
    assert_eq!(offsets.len(), rows_refs.len() + 1);
    assert_eq!(
        *offsets.last().expect("offsets non-empty") as usize,
        rows_refs.len()
    );
}

struct TiledRowsWithHeads<'a> {
    rows: &'a [&'a [u8]],
    is_head: &'a [bool],
}

impl<'a> RowSource<'a> for TiledRowsWithHeads<'a> {
    fn len(&self) -> usize {
        self.rows.len()
    }
    fn has_nulls(&self) -> bool {
        false
    }
    fn null_count(&self) -> usize {
        0
    }
    fn row(&self, index: usize) -> &'a [u8] {
        self.rows[index]
    }
    fn row_opt(&self, index: usize) -> Option<&'a [u8]> {
        Some(self.rows[index])
    }
    fn row_is_head(&self, index: usize) -> bool {
        self.is_head[index]
    }
    fn all_rows_are_heads(&self) -> bool {
        false
    }
}

fn make_tiled_long_row_probe_data(
    tiles_per_row: usize,
    sampled_heads: usize,
) -> (Vec<Vec<u8>>, Vec<bool>) {
    let tile_len = TRAINING_SAMPLE_CHUNK_BYTES_MAX;
    let total_tiles = sampled_heads * tiles_per_row;
    let shared_head = b"https://example.internal/v2/catalog/item-prefix/";
    let words = [
        "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india",
        "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
    ];
    let mut rng = 0x9182_7364_5566_7788u64;
    let mut owned = Vec::with_capacity(total_tiles);
    let mut is_head = Vec::with_capacity(total_tiles);
    for idx in 0..total_tiles {
        let head = idx % tiles_per_row == 0;
        let mut tile = Vec::with_capacity(tile_len);
        if head {
            tile.extend_from_slice(shared_head);
        }
        while tile.len() < tile_len {
            let w = words[u64_to_usize(splitmix64(&mut rng)) % words.len()];
            let num = u64_to_usize(splitmix64(&mut rng)) % 997;
            tile.extend_from_slice(format!("{w}_{num:03},").as_bytes());
        }
        tile.truncate(tile_len);
        owned.push(tile);
        is_head.push(head);
    }
    (owned, is_head)
}

#[test]
fn tiled_long_row_probe_extrapolates_true_row_heads_without_bogus_long_prefixes() {
    // 2,000 x 16 KiB rows (32 MiB total) tiled into 512 B slices where only 1 in 32 slices
    // has `row_is_head == true`. Real savings of a 48 B head prefix are < 0.5%, so fixing
    // `projected_valid_nonempty` and `heads_scale` must keep it below the 2.0% LongPrefix gate.
    let (tiles_per_row, sampled_heads) = (32usize, 20usize);
    let target_rows = 2_000u64;
    let target_raw =
        target_rows * (tiles_per_row as u64) * (TRAINING_SAMPLE_CHUNK_BYTES_MAX as u64);
    let (owned, is_head) = make_tiled_long_row_probe_data(tiles_per_row, sampled_heads);
    let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
    let tiled = TiledRowsWithHeads {
        rows: &refs,
        is_head: &is_head,
    };

    let scan = scan_present_bytes(&tiled);
    assert_eq!(
        scan.valid_nonempty(),
        (sampled_heads * tiles_per_row) as u64
    );
    assert_eq!(scan.valid_nonempty_heads(), sampled_heads as u64);

    let cfg = CodecConfig::default();
    let schedule = build_schedule(
        &scan,
        &TrainOptions {
            target_raw_bytes: target_raw,
            config: &cfg,
            keep_validation: true,
            mine_long_prefixes: true,
        },
    );
    assert_eq!(schedule.projected_valid_nonempty, target_rows);
    assert_eq!(
        schedule.u12_floor,
        u12_wire_floor(
            target_raw,
            target_rows,
            usize::from(schedule.distinct_bytes),
            true,
        )
    );
    assert!((heads_scale(sampled_heads, schedule) - 100.0).abs() < 1e-6);

    let mut scratch = EncodeScratch::default();
    let (tbl, _) =
        SymbolTable::train_scaled(&tiled, u64_to_usize(target_raw), &cfg, true, &mut scratch);
    assert_eq!(tbl.prefix_count(), 0);
    let probe = SymbolTable::probe_wire_sizes(
        &tiled,
        &cfg,
        SymbolProbeOptions {
            target_raw_bytes: target_raw,
            mine_long_prefixes: true,
            out_of_sample: true,
            active_slot_counts: None,
        },
        &mut scratch,
    )
    .expect("probe succeeds on non-empty tiled input");
    assert!(probe.has_multi_byte_phrases);
}

fn make_compressible_json_blob(size: usize) -> Vec<u8> {
    let regions = ["us-east-1", "us-west-2", "eu-west-1", "ap-south-1"];
    let mut blob = Vec::with_capacity(size + 128);
    let mut i = 0usize;
    while blob.len() < size {
        let line = format!(
            "{{\"event\":\"checkout_completed\",\"region\":\"{}\",\"tier\":\"pro\",\"seq\":{:04}}}\n",
            regions[i % regions.len()],
            i % 256
        );
        blob.extend_from_slice(line.as_bytes());
        i += 1;
    }
    blob.truncate(size);
    blob
}

fn assert_bimodal_split_balanced(
    short_rows: &[Vec<u8>],
    blob: &[u8],
    blob_idx: usize,
    expect_head_in_val: bool,
) {
    let mut refs: Vec<&[u8]> = short_rows.iter().map(Vec::as_slice).collect();
    refs.insert(blob_idx, blob);
    let rows = refs.as_slice();
    let scan = scan_present_bytes(&rows);
    let raw = u64_to_usize(scan.scanned_raw());
    let split = collect_training_and_validation_samples(&rows, &scan, raw, 256 * 1024, true);

    assert_eq!(
        split
            .val_heads
            .iter()
            .any(|(head, _)| head.starts_with(b"{\"event\"")),
        expect_head_in_val
    );
    let train_blob_bytes: usize = split
        .train
        .iter()
        .filter(|s| s.len() > 8)
        .map(|s| s.len())
        .sum();
    let val_blob_bytes: usize = split
        .validation
        .iter()
        .filter(|s| s.len() > 8)
        .map(|s| s.len())
        .sum();
    assert!(train_blob_bytes >= 128 * 1024);
    assert!(val_blob_bytes >= 8 * 1024);

    let train_ptrs: HashSet<(usize, usize)> = split
        .train
        .iter()
        .map(|s| (s.as_ptr() as usize, s.len()))
        .collect();
    let val_ptrs: HashSet<(usize, usize)> = split
        .validation
        .iter()
        .map(|s| (s.as_ptr() as usize, s.len()))
        .collect();
    assert!(train_ptrs.is_disjoint(&val_ptrs));

    let mut scratch = EncodeScratch::default();
    let (tbl, mut enc) = SymbolTable::train(&rows, &CodecConfig::default(), false, &mut scratch);
    let (mut offsets, mut payload) = (Vec::new(), Vec::new());
    enc.encode_rows_uniform(&rows, &mut offsets, &mut payload);
    assert!(tbl.wire_len() + payload.len() < raw / 6);
}

#[test]
fn bimodal_outlier_blob_populates_both_train_and_validation_and_compresses_well() {
    let blob = make_compressible_json_blob(512 * 1024);
    let short_rows: Vec<Vec<u8>> = (0..999usize)
        .map(|i| format!("s{i:07}").into_bytes())
        .collect();

    // Test BOTH `row_to_val == false` (idx 0) and `row_to_val == true` (idx 16, `16 % 17 == 16`).
    assert_bimodal_split_balanced(&short_rows, &blob, 0, false);
    assert_bimodal_split_balanced(&short_rows, &blob, 16, true);

    // Also test the top-up rebalancing path where `initial_tiles < val_stride` (`5 < 9`).
    let small_blob = &blob[..16 * 1024];
    for blob_idx in [0usize, 8usize] {
        let mut refs: Vec<&[u8]> = short_rows.iter().map(Vec::as_slice).collect();
        refs.insert(blob_idx, small_blob);
        let rows = refs.as_slice();
        let scan = scan_present_bytes(&rows);
        let split =
            collect_training_and_validation_samples(&rows, &scan, 160 * 1024, 16 * 1024, true);
        let train_blob: usize = split
            .train
            .iter()
            .filter(|s| s.len() > 8)
            .map(|s| s.len())
            .sum();
        let val_blob: usize = split
            .validation
            .iter()
            .filter(|s| s.len() > 8)
            .map(|s| s.len())
            .sum();
        assert!(train_blob >= 4 * 1024 && val_blob >= 1024);
    }
}

#[test]
fn prune_selected_symbols_reports_pruned_hits_accurately() {
    let mut scratch = EncodeScratch::default();
    let (bpe, _) = scratch.bpe_and_short2_mut();
    let mut present = [0u64; 4];
    for b in b'a'..=b'z' {
        present[usize::from(b >> 6)] |= 1u64 << (b & 63);
    }
    bpe.seed_active_singles(present, 26);
    let (p1, _, _) = bpe.materialize_pair(1u32); // ("a", "b") -> "ab"
    let (p2, _, _) = bpe.materialize_pair((2u32 << 16) | 3u32); // ("c", "d") -> "cd"
    bpe.active.usage.resize(bpe.active.spans.len(), 0);

    // Dropping a 0-hit phrase does not invalidate pre-prune token counts.
    bpe.active.usage[usize::from(p1)] = 10;
    bpe.active.usage[usize::from(p2)] = 0;
    let (sel_clean, pruned_clean) =
        workspace::prune_selected_symbols(&bpe.active, 26, 256, 1.0, SymbolWidth::U8);
    assert!(!pruned_clean && sel_clean.len() == 27);

    // Dropping an unprofitable hit phrase (L=2, hits=2 at scale 1.0) sets `pruned_hits`.
    bpe.active.usage[usize::from(p2)] = 2;
    let (sel_unprof, pruned_unprof) =
        workspace::prune_selected_symbols(&bpe.active, 26, 256, 1.0, SymbolWidth::U8);
    assert!(pruned_unprof && sel_unprof.len() == 27);

    // Truncating profitable hit phrases to `final_cap` also sets `pruned_hits`.
    bpe.active.usage[usize::from(p2)] = 10;
    let (sel_trunc, pruned_trunc) =
        workspace::prune_selected_symbols(&bpe.active, 26, 27, 1.0, SymbolWidth::U8);
    assert!(pruned_trunc && sel_trunc.len() == 27);
}

fn make_structured_log_rows(count: usize) -> Vec<Vec<u8>> {
    let services = [
        "checkout",
        "billing",
        "catalog",
        "shipping",
        "inventory",
        "payments",
    ];
    let actions = [
        "order_created",
        "payment_settled",
        "item_reserved",
        "shipment_dispatched",
    ];
    let mut rng = 0xDEAD_BEEF_CAFE_1234u64;
    (0..count)
        .map(|i| {
            let id = splitmix64(&mut rng);
            let svc = services[i % services.len()];
            let act = actions[(i / 3) % actions.len()];
            format!("svc={svc} act={act} req={id:016x} user={i:05} ok=true").into_bytes()
        })
        .collect()
}

#[test]
fn u8_stage_recounts_pruned_table_when_prune_selected_symbols_drops_hit_phrases() {
    let mut rows_owned = make_structured_log_rows(512);
    // Inject 320 repeated 4-byte ASCII tags so profitable phrases exceed U8's 256 cap.
    for (i, row) in rows_owned.iter_mut().enumerate() {
        let tag = format!(" #{:03} #{:03}", (i * 5) % 320, (i * 7 + 13) % 320);
        row.extend_from_slice(tag.as_bytes());
    }
    let rows_refs: Vec<&[u8]> = rows_owned.iter().map(Vec::as_slice).collect();
    let rows = rows_refs.as_slice();
    let scan = scan_present_bytes(&rows);
    let opts = TrainOptions {
        target_raw_bytes: scan.scanned_raw(),
        config: &CodecConfig::default(),
        keep_validation: true,
        mine_long_prefixes: false,
    };
    let schedule = build_schedule(&scan, &opts);
    assert!(schedule.allow_u12);
    let scanned = u64_to_usize(schedule.scanned_raw);
    let u8_budget = stage_sample_budget(256, scanned);
    let budget = stage_sample_budget(usize::from(schedule.symbols_max), scanned).max(u8_budget);
    let split = collect_training_and_validation_samples(&rows, &scan, scanned, budget, true);
    let (sub_rows, sub_heads, sub_bytes) = split.sub_stride_train(u8_budget);
    let u8_slice = TrainSlice {
        samples: &sub_rows,
        is_head: &sub_heads,
        bytes: sub_bytes,
    };
    let mut scratch = EncodeScratch::default();
    let (bpe, short2) = scratch.bpe_and_short2_mut();
    let stage = LpmBpeStage {
        train_samples: u8_slice.samples,
        train_bytes: u8_slice.bytes,
        present: scan.present,
        distinct_bytes: schedule.distinct_bytes,
        final_cap: 256,
        rounds: schedule.bpe_rounds,
        projected_raw: schedule.projected_raw,
        width: SymbolWidth::U8,
    };
    assert!(run_lpm_bpe(bpe, short2, &stage).1.is_none());
    let unpruned_toks: usize = bpe.symbol_counts.iter().map(|&c| c as usize).sum();
    let ctx = StageCtx {
        split: &split,
        present: scan.present,
        schedule,
        mined: None,
    };
    let (u8_gate_est, u8_eval_est) = run_u8_stage(bpe, short2, u8_slice, &ctx);
    assert_eq!(Some(u8_gate_est), u8_eval_est);
    let (eval_s, eval_h, eval_scale, _) = split.eval_samples(scanned);
    assert_eq!(
        u8_gate_est,
        evaluate_candidate(
            bpe,
            short2,
            SelectedTable::U8_STASH,
            eval_s,
            eval_h,
            eval_scale
        )
    );
    let train_scale = (schedule.projected_raw as f64) / f64::from(u8_slice.bytes);
    let stale_est = wire_estimate(
        bpe.u8_stash.wire_len(),
        SymbolWidth::U8,
        unpruned_toks,
        train_scale,
    );
    assert!(u8_gate_est > stale_est);
}

#[test]
fn scan_present_bytes_covers_all_lengths_and_byte_values() {
    let owned: Vec<Vec<u8>> = (0u8..=17)
        .map(|len| {
            (0..len)
                .map(|j| len.wrapping_mul(13).wrapping_add(j))
                .collect()
        })
        .chain(std::iter::once((0u8..=255).collect::<Vec<u8>>()))
        .collect();
    let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
    let slice = refs.as_slice();
    let scan = scan_present_bytes(&slice);
    let expected_raw: usize = refs.iter().map(|r| r.len()).sum();
    let expected_nonempty = refs.iter().filter(|r| !r.is_empty()).count();
    assert_eq!(scan.scanned_raw(), expected_raw as u64);
    assert_eq!(scan.valid_nonempty(), expected_nonempty as u64);
    assert_eq!(scan.valid_nonempty_heads(), expected_nonempty as u64);
    assert_eq!(scan.present, [u64::MAX; 4]);
}

#[test]
fn pair_table_transitions_32k_to_131k_and_back_without_stale_slots() {
    let mut bpe = BpeWorkspace::new();
    let lens = vec![1u8; 512];

    // 1. Start in 32K mode (`live_count <= 256`), push past dense threshold (> 8,192 distinct
    //    pairs) so dense-clear runs on growth.
    bpe.pairs.prepare_for_live(128);
    for a in 0u16..100 {
        for b in 0u16..100 {
            bpe.pairs.inc(a, b);
        }
    }
    assert!(bpe.pairs.collect_candidates(&lens, 64, 1.5, 1.0) == 0); // all count == 1

    // 2. Grow to 131K (`live_count > 256`): all prior 32K slots must be wiped cleanly.
    bpe.pairs.prepare_for_live(400);
    for _ in 0..20 {
        bpe.pairs.inc(300, 301);
    }
    let found = bpe.pairs.collect_candidates(&lens, 64, 1.5, 1.0);
    assert_eq!(found, 1);
    assert_eq!(bpe.pairs.cands()[0], (20, (300u32 << 16) | 301));

    // 3. Shrink back to 32K (`live_count <= 256`): prior 131K slots (including slots >= 32K)
    //    must be wiped cleanly before `mask` narrows.
    bpe.pairs.prepare_for_live(64);
    for _ in 0..18 {
        bpe.pairs.inc(10, 11);
    }
    let found_small = bpe.pairs.collect_candidates(&lens, 64, 1.5, 1.0);
    assert_eq!(found_small, 1);
    assert_eq!(bpe.pairs.cands()[0], (18, (10u32 << 16) | 11));

    // 4. Re-grow to 131K: no stale `(300, 301)` from step 2 may reappear!
    bpe.pairs.prepare_for_live(512);
    assert_eq!(bpe.pairs.collect_candidates(&lens, 64, 1.5, 1.0), 0);
}
