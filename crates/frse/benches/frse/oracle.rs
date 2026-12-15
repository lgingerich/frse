//! Planner-vs-Oracle regret, granular stage ablation matrix, and worst-20 error analysis
//! with exact FRSE wire-section byte breakdowns.
//!
//! Run with:
//! `cargo bench --bench frse --features ablation -- oracle [--split dev|real92] [--block-kb N]`

#[cfg(not(feature = "ablation"))]
pub(crate) fn run_oracle(_args: &[String]) {
    eprintln!("`oracle` benchmark mode requires `--features ablation`.");
    std::process::exit(2);
}

#[cfg(feature = "ablation")]
pub(crate) fn run_oracle(args: &[String]) {
    inner::run_oracle(args);
}

pub(crate) fn run_shared_dict(args: &[String]) {
    shared_dict_bench::run_shared_dict(args);
}

#[cfg(feature = "ablation")]
#[expect(
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    clippy::cast_precision_loss,
    reason = "benchmark analysis driver with formatted diagnostic tables"
)]
mod inner {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    use frse::{AnchorMode, CodecConfig, CompressionLevel, EncodeInput, FrseEncoder, ResidualMode};
    use official_baselines::{OfficialOnPair, flatten_rows};

    use crate::baselines::{BaselineBlock, BaselineKind};
    use crate::parquet_codecs::ZstdCDictColumn;
    use crate::parse_block_kb;
    use crate::real::{
        collect_parquets, collect_text_files, geomean, load_parquet_column, load_text_column,
        slice_nullable_blocks,
    };

    /// Parsed byte breakdown of an FRSE v1 wire page header & section directory.
    #[derive(Debug, Default, Clone, Copy)]
    struct WireBreakdown {
        header_dir: usize,
        validity: usize,
        slot1_sym_or_dict: usize,
        slot2_rmeta_or_ids: usize,
        slot3_cp: usize,
        slot4_row_lens: usize,
        slot5_aux: usize,
        slot6_exc: usize,
        slot7_res: usize,
        flags: u16,
        sym_width_tag: u8,
    }

    impl WireBreakdown {
        fn is_whole_dict(&self) -> bool {
            (self.flags & 0x0001) != 0
        }
        fn is_delta16(&self) -> bool {
            (self.flags & 0x0002) != 0
        }
        fn has_exc(&self) -> bool {
            (self.flags & 0x0080) != 0
        }
        fn has_cp(&self) -> bool {
            (self.flags & 0x0400) != 0
        }
        fn has_rmp(&self) -> bool {
            (self.flags & 0x1000) != 0
        }
        fn has_long_prefix(&self) -> bool {
            (self.sym_width_tag & 0x80) != 0
        }
        fn is_u12(&self) -> bool {
            (self.sym_width_tag & 0x7F) == 1
        }

        fn parse(wire: &[u8]) -> Self {
            if wire.len() < 16 || &wire[0..4] != b"FRSE" {
                return Self::default();
            }
            let section_mask = wire[5];
            let flags = u16::from_le_bytes([wire[6], wire[7]]);
            let k = section_mask.count_ones() as usize;
            let header_dir = 16 + 4 * k;
            let mut bd = Self {
                header_dir,
                flags,
                ..Self::default()
            };
            let mut dir_pos = 16usize;
            let mut body_pos = header_dir;
            for slot in 0..8u8 {
                if (section_mask & (1u8 << slot)) == 0 {
                    continue;
                }
                let len = u32::from_le_bytes([
                    wire[dir_pos],
                    wire[dir_pos + 1],
                    wire[dir_pos + 2],
                    wire[dir_pos + 3],
                ]) as usize;
                dir_pos += 4;
                match slot {
                    0 => bd.validity = len,
                    1 => {
                        bd.slot1_sym_or_dict = len;
                        if !bd.is_whole_dict() && len >= 3 && body_pos + 3 <= wire.len() {
                            bd.sym_width_tag = wire[body_pos + 2];
                        }
                    }
                    2 => bd.slot2_rmeta_or_ids = len,
                    3 => bd.slot3_cp = len,
                    4 => bd.slot4_row_lens = len,
                    5 => bd.slot5_aux = len,
                    6 => bd.slot6_exc = len,
                    7 => bd.slot7_res = len,
                    _ => {}
                }
                body_pos += len;
            }
            bd
        }

        fn add(&mut self, other: &Self) {
            self.header_dir += other.header_dir;
            self.validity += other.validity;
            self.slot1_sym_or_dict += other.slot1_sym_or_dict;
            self.slot2_rmeta_or_ids += other.slot2_rmeta_or_ids;
            self.slot3_cp += other.slot3_cp;
            self.slot4_row_lens += other.slot4_row_lens;
            self.slot5_aux += other.slot5_aux;
            self.slot6_exc += other.slot6_exc;
            self.slot7_res += other.slot7_res;
        }
    }

    fn mode_tag(anchor: AnchorMode, residual: ResidualMode, bd: &WireBreakdown) -> String {
        if bd.is_whole_dict() {
            return "WholeDict".to_string();
        }
        let mut s = String::new();
        if bd.has_cp() {
            s.push_str("CP+");
        }
        if bd.has_rmp() {
            s.push_str("RMP+");
        }
        match anchor {
            AnchorMode::Delta16 => s.push_str("D16+"),
            AnchorMode::Direct => s.push_str("Dir+"),
            _ => s.push_str("Anc+"),
        }
        match residual {
            ResidualMode::Empty => s.push_str("Empty"),
            ResidualMode::Raw => s.push_str("Raw"),
            ResidualMode::SkeletonNibble16 => s.push_str("Skel16"),
            ResidualMode::Nibble16 => s.push_str("Nib16"),
            ResidualMode::Radix64 => s.push_str("R64"),
            ResidualMode::RowLz => s.push_str("RowLz"),
            ResidualMode::Symbol => {
                if bd.is_u12() {
                    s.push_str("Sym12");
                } else {
                    s.push_str("Sym8");
                }
                if bd.has_long_prefix() {
                    s.push_str("+LP");
                }
            }
            _ => s.push_str("Res"),
        }
        if bd.has_exc() {
            s.push_str("+Exc");
        }
        s
    }

    fn encode_block(
        enc: &mut FrseEncoder,
        rows: &[&[u8]],
        validity: Option<&[u8]>,
        wire: &mut Vec<u8>,
    ) -> (usize, AnchorMode, ResidualMode, WireBreakdown) {
        let mut input = EncodeInput::slices(rows);
        if let Some(bm) = validity {
            input = input.with_validity(bm);
        }
        let (anchor, residual) = {
            let page = enc
                .encode_into(input, wire)
                .expect("oracle encode must succeed");
            (page.anchor_mode(), page.residual_mode())
        };
        let bd = WireBreakdown::parse(wire);
        (wire.len(), anchor, residual, bd)
    }

    struct ColDiag {
        name: String,
        rows: usize,
        raw_bytes: usize,
        pages: usize,
        def_bytes: usize,
        best_bytes: usize,
        oracle_bytes: usize,
        dl_zstd_bytes: usize,
        zstd_cdict_bytes: usize,
        op16_bytes: usize,
        def_mode: String,
        oracle_mode: String,
        def_bd: WireBreakdown,
        def_rb_gbps: f64,
        op16_rb_gbps: f64,
    }

    #[derive(Default)]
    struct AblationRow {
        label: &'static str,
        total_bytes: usize,
        cfs: Vec<f64>,
        enc_mbps: Vec<f64>,
    }

    pub(crate) fn run_oracle(args: &[String]) {
        let split_arg = args
            .windows(2)
            .find(|p| p[0] == "--split")
            .map_or("dev", |p| p[1].as_str());
        let block_kb = parse_block_kb(args, 1024);
        let cap_mb: usize = args
            .windows(2)
            .find(|p| p[0] == "--cap-mb")
            .and_then(|p| p[1].parse().ok())
            .unwrap_or(4);
        let cap_bytes = cap_mb * 1024 * 1024;
        let block_bytes = block_kb * 1024;
        let filter_sub = args
            .windows(2)
            .find(|p| p[0] == "--filter")
            .map(|p| p[1].clone());

        let is_real92 = split_arg == "real92";
        let rel_root = if is_real92 {
            ".datasets/real92"
        } else {
            ".datasets/corpus"
        };
        let root_buf = if Path::new(rel_root).exists() {
            PathBuf::from(rel_root)
        } else {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../..")
                .join(rel_root)
        };
        let root = root_buf.as_path();
        let mut files: Vec<PathBuf> = Vec::new();
        if is_real92 {
            collect_text_files(root, &mut files);
        } else {
            collect_parquets(&root.join(split_arg), &mut files);
        }
        files.sort();
        if let Some(ref sub) = filter_sub {
            files.retain(|p| p.to_string_lossy().contains(sub.as_str()));
        }
        if files.is_empty() {
            eprintln!("No files found for --split {split_arg}");
            std::process::exit(1);
        }

        let start_all = Instant::now();
        println!(
            "=== FRSE Oracle, Granular Ablation & Error Analysis (split={split_arg}, {} cols, block={block_kb} KiB, cap={cap_mb} MiB) ===",
            files.len()
        );

        let best_cfg = CodecConfig::default().with_compression_level(CompressionLevel::Best);
        let oracle_configs: [(&str, CodecConfig); 7] = [
            ("Default", CodecConfig::default()),
            ("Best", best_cfg),
            ("ForceWD", best_cfg.with_force_whole_dictionary(true)),
            (
                "Dir+Radix",
                best_cfg
                    .with_whole_dictionary_enabled(false)
                    .with_delta16_enabled(false),
            ),
            (
                "Dir+Sym",
                best_cfg
                    .with_whole_dictionary_enabled(false)
                    .with_delta16_enabled(false)
                    .with_radix_enabled(false),
            ),
            (
                "D16+Radix",
                best_cfg
                    .with_whole_dictionary_enabled(false)
                    .with_force_delta16(true),
            ),
            (
                "D16+Sym",
                best_cfg
                    .with_whole_dictionary_enabled(false)
                    .with_force_delta16(true)
                    .with_radix_enabled(false),
            ),
        ];
        let mut oracle_encs: Vec<FrseEncoder> = oracle_configs
            .iter()
            .map(|(_, c)| FrseEncoder::with_config(*c))
            .collect();

        let ablation_specs: [(&str, CodecConfig); 11] = [
            ("Full (Balanced)", CodecConfig::default()),
            ("Best (0% margin)", best_cfg),
            (
                "- WholeDict",
                CodecConfig::default().with_whole_dictionary_enabled(false),
            ),
            (
                "- Delta16",
                CodecConfig::default().with_delta16_enabled(false),
            ),
            (
                "- const_prefix",
                CodecConfig::default().with_const_prefix_enabled(false),
            ),
            (
                "- LongPrefix",
                CodecConfig::default().with_long_prefix_enabled(false),
            ),
            (
                "- RadixMultiPrefix",
                CodecConfig::default().with_radix_multi_prefix_enabled(false),
            ),
            (
                "- All Prefix (4)",
                CodecConfig::default().with_prefix_framing_enabled(false),
            ),
            (
                "- Radix (all)",
                CodecConfig::default().with_radix_enabled(false),
            ),
            ("- RowLz", CodecConfig::default().with_row_lz_enabled(false)),
            (
                "- U12 (U8 only)",
                CodecConfig::default()
                    .with_symbols_max(256)
                    .expect("256 in range"),
            ),
        ];
        let mut ablation_encs: Vec<FrseEncoder> = ablation_specs
            .iter()
            .map(|(_, c)| FrseEncoder::with_config(*c))
            .collect();
        let mut ablation_rows: Vec<AblationRow> = ablation_specs
            .iter()
            .map(|(label, _)| AblationRow {
                label,
                ..AblationRow::default()
            })
            .collect();

        let mut mode_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut mismatch_counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        let mut feature_block_counts = [0usize; 12]; // WD, D16, CP, RMP, LP, Skel, Nib, R64, U8, U12, Raw, Exc
        let mut total_blocks = 0usize;
        let mut total_raw = 0usize;
        let mut diags: Vec<ColDiag> = Vec::new();
        let mut wire = Vec::with_capacity(block_bytes + 65_536);
        let mut dec_out = Vec::with_capacity(block_bytes + 65_536);
        let mut dec_offs = Vec::with_capacity(65_536);

        for path in &files {
            let col = if is_real92 {
                load_text_column(path, cap_bytes)
            } else {
                load_parquet_column(path, cap_bytes)
            };
            let Ok(col) = col else { continue };
            if col.raw_bytes() < 256 {
                continue;
            }
            let rel = path
                .strip_prefix(root)
                .unwrap_or(path)
                .to_string_lossy()
                .into_owned();
            let blocks = slice_nullable_blocks(&col, block_bytes);
            if blocks.is_empty() {
                continue;
            }
            let raw_bytes = col.raw_bytes();
            total_raw += raw_bytes;

            // 1. Oracle + mode usage + section breakdown across blocks
            let mut def_bytes = 0usize;
            let mut best_bytes = 0usize;
            let mut oracle_bytes = 0usize;
            let mut def_bd = WireBreakdown::default();
            let mut def_mode_first = String::new();
            let mut oracle_mode_first = String::new();
            let mut def_pages: Vec<Vec<u8>> = Vec::with_capacity(blocks.len());

            for (bi, blk) in blocks.iter().enumerate() {
                total_blocks += 1;
                let (d_len, d_anc, d_res, d_bd) = encode_block(
                    &mut oracle_encs[0],
                    &blk.rows,
                    blk.validity.as_deref(),
                    &mut wire,
                );
                def_bytes += d_len;
                def_bd.add(&d_bd);
                def_pages.push(wire.clone());
                let d_tag = mode_tag(d_anc, d_res, &d_bd);
                *mode_counts.entry(d_tag.clone()).or_default() += 1;
                if d_bd.is_whole_dict() {
                    feature_block_counts[0] += 1;
                }
                if d_bd.is_delta16() {
                    feature_block_counts[1] += 1;
                }
                if d_bd.has_cp() {
                    feature_block_counts[2] += 1;
                }
                if d_bd.has_rmp() {
                    feature_block_counts[3] += 1;
                }
                if d_bd.has_long_prefix() {
                    feature_block_counts[4] += 1;
                }
                match d_res {
                    ResidualMode::SkeletonNibble16 => feature_block_counts[5] += 1,
                    ResidualMode::Nibble16 => feature_block_counts[6] += 1,
                    ResidualMode::Radix64 => feature_block_counts[7] += 1,
                    ResidualMode::Symbol => {
                        if d_bd.is_u12() {
                            feature_block_counts[9] += 1;
                        } else {
                            feature_block_counts[8] += 1;
                        }
                    }
                    ResidualMode::Raw => feature_block_counts[10] += 1,
                    _ => {}
                }
                if d_bd.has_exc() {
                    feature_block_counts[11] += 1;
                }

                let mut min_len = d_len;
                let mut min_tag = d_tag.clone();
                for (idx, enc) in oracle_encs.iter_mut().enumerate().skip(1) {
                    let (c_len, c_anc, c_res, c_bd) =
                        encode_block(enc, &blk.rows, blk.validity.as_deref(), &mut wire);
                    if idx == 1 {
                        best_bytes += c_len;
                    }
                    if c_len < min_len {
                        min_len = c_len;
                        min_tag = mode_tag(c_anc, c_res, &c_bd);
                    }
                }
                oracle_bytes += min_len;
                if d_len > min_len && d_tag != min_tag {
                    let key = format!("{d_tag} -> {min_tag}");
                    let entry = mismatch_counts.entry(key).or_default();
                    entry.0 += 1;
                    entry.1 += d_len - min_len;
                }
                if bi == 0 {
                    def_mode_first = d_tag;
                    oracle_mode_first = min_tag;
                }
            }

            // 2. Granular ablations (bytes + encode speed)
            for (ai, enc) in ablation_encs.iter_mut().enumerate() {
                let t0 = Instant::now();
                let mut col_bytes = 0usize;
                for blk in &blocks {
                    let (len, _, _, _) =
                        encode_block(enc, &blk.rows, blk.validity.as_deref(), &mut wire);
                    col_bytes += len;
                }
                let secs = t0.elapsed().as_secs_f64().max(1e-9);
                ablation_rows[ai].total_bytes += col_bytes;
                ablation_rows[ai]
                    .cfs
                    .push(raw_bytes as f64 / col_bytes.max(1) as f64);
                ablation_rows[ai]
                    .enc_mbps
                    .push((raw_bytes as f64 / 1e6) / secs);
            }

            // 3. Baselines: DL+Zstd3, Zstd-CDict, OnPair16 (ratio + decode speed)
            let mut dl_zstd_bytes = 0usize;
            let mut op16_bytes = 0usize;
            let mut op16_blocks = Vec::with_capacity(blocks.len());
            let mut valid_pages_refs: Vec<&[&[u8]]> = Vec::with_capacity(blocks.len());
            let mut zstd_val_total = 0usize;
            for blk in &blocks {
                let dlz =
                    BaselineBlock::encode(BaselineKind::DeltaLengthByteArrayZstd3, &blk.valid_rows);
                dl_zstd_bytes += dlz.compressed_bytes() + blk.zstd_validity_bytes;
                zstd_val_total += blk.zstd_validity_bytes;
                valid_pages_refs.push(&blk.valid_rows);

                let (flat, offs, max_len) = flatten_rows(&blk.valid_rows);
                let op = OfficialOnPair::encode_flat(&flat, &offs, max_len, 16);
                op16_bytes += op.compressed_bytes() + blk.raw_validity_bytes;
                op16_blocks.push(op);
            }
            let zcdict = ZstdCDictColumn::encode_pages(&valid_pages_refs);
            let zstd_cdict_bytes = zcdict.total_serialized_bytes + zstd_val_total;

            // Quick decode throughput check for FRSE vs OnPair16
            let mut iters = 0usize;
            let t_def = Instant::now();
            while iters < 3 || t_def.elapsed().as_secs_f64() < 0.015 {
                for p in &def_pages {
                    let page = frse::FrsePage::open_trusted(p).expect("valid encoded page");
                    page.decode().all(&mut dec_out, &mut dec_offs);
                    std::hint::black_box(dec_out.len());
                }
                iters += 1;
            }
            let def_rb_gbps =
                (raw_bytes as f64 * iters as f64) / t_def.elapsed().as_secs_f64() / 1e9;

            let mut op_iters = 0usize;
            let t_op = Instant::now();
            while op_iters < 3 || t_op.elapsed().as_secs_f64() < 0.015 {
                for op in &op16_blocks {
                    op.decode_all(&mut dec_out, &mut dec_offs);
                    std::hint::black_box(dec_out.len());
                }
                op_iters += 1;
            }
            let op16_rb_gbps =
                (raw_bytes as f64 * op_iters as f64) / t_op.elapsed().as_secs_f64() / 1e9;

            diags.push(ColDiag {
                name: rel,
                rows: col.num_rows(),
                raw_bytes,
                pages: blocks.len(),
                def_bytes,
                best_bytes,
                oracle_bytes,
                dl_zstd_bytes,
                zstd_cdict_bytes,
                op16_bytes,
                def_mode: def_mode_first,
                oracle_mode: oracle_mode_first,
                def_bd,
                def_rb_gbps,
                op16_rb_gbps,
            });
        }

        let tot_def: usize = diags.iter().map(|d| d.def_bytes).sum();
        let tot_best: usize = diags.iter().map(|d| d.best_bytes).sum();
        let tot_oracle: usize = diags.iter().map(|d| d.oracle_bytes).sum();
        let tot_dlz: usize = diags.iter().map(|d| d.dl_zstd_bytes).sum();
        let tot_cdict: usize = diags.iter().map(|d| d.zstd_cdict_bytes).sum();
        let tot_op16: usize = diags.iter().map(|d| d.op16_bytes).sum();

        let gm_def = geomean(
            diags
                .iter()
                .map(|d| d.raw_bytes as f64 / d.def_bytes.max(1) as f64),
        );
        let gm_best = geomean(
            diags
                .iter()
                .map(|d| d.raw_bytes as f64 / d.best_bytes.max(1) as f64),
        );
        let gm_oracle = geomean(
            diags
                .iter()
                .map(|d| d.raw_bytes as f64 / d.oracle_bytes.max(1) as f64),
        );
        let gm_dlz = geomean(
            diags
                .iter()
                .map(|d| d.raw_bytes as f64 / d.dl_zstd_bytes.max(1) as f64),
        );
        let gm_cdict = geomean(
            diags
                .iter()
                .map(|d| d.raw_bytes as f64 / d.zstd_cdict_bytes.max(1) as f64),
        );
        let gm_op16 = geomean(
            diags
                .iter()
                .map(|d| d.raw_bytes as f64 / d.op16_bytes.max(1) as f64),
        );

        println!(
            "\n=== 1. PLANNER VS ORACLE REGRET ({} cols, {} blocks, {:.2} MB raw, {:.1}s) ===",
            diags.len(),
            total_blocks,
            total_raw as f64 / 1e6,
            start_all.elapsed().as_secs_f64()
        );
        println!(
            "  FRSE Default : {:6.2} MB ({:.3}x total, {:.3}x geomean) | regret vs Oracle: {:+.2}% total ({:+.2}% geomean)",
            tot_def as f64 / 1e6,
            total_raw as f64 / tot_def.max(1) as f64,
            gm_def,
            100.0 * (tot_def as f64 - tot_oracle as f64) / tot_oracle.max(1) as f64,
            100.0 * (gm_oracle / gm_def - 1.0),
        );
        println!(
            "  FRSE Best    : {:6.2} MB ({:.3}x total, {:.3}x geomean) | regret vs Oracle: {:+.2}% total ({:+.2}% geomean)",
            tot_best as f64 / 1e6,
            total_raw as f64 / tot_best.max(1) as f64,
            gm_best,
            100.0 * (tot_best as f64 - tot_oracle as f64) / tot_oracle.max(1) as f64,
            100.0 * (gm_oracle / gm_best - 1.0),
        );
        println!(
            "  FRSE Oracle  : {:6.2} MB ({:.3}x total, {:.3}x geomean)",
            tot_oracle as f64 / 1e6,
            total_raw as f64 / tot_oracle.max(1) as f64,
            gm_oracle,
        );
        println!(
            "  DL+Zstd3     : {:6.2} MB ({:.3}x total, {:.3}x geomean)",
            tot_dlz as f64 / 1e6,
            total_raw as f64 / tot_dlz.max(1) as f64,
            gm_dlz,
        );
        println!(
            "  Zstd-CDict   : {:6.2} MB ({:.3}x total, {:.3}x geomean)",
            tot_cdict as f64 / 1e6,
            total_raw as f64 / tot_cdict.max(1) as f64,
            gm_cdict,
        );
        println!(
            "  OnPair16     : {:6.2} MB ({:.3}x total, {:.3}x geomean) | Dec geomean: FRSE {:.2} GB/s vs OP16 {:.2} GB/s",
            tot_op16 as f64 / 1e6,
            total_raw as f64 / tot_op16.max(1) as f64,
            gm_op16,
            geomean(diags.iter().map(|d| d.def_rb_gbps)),
            geomean(diags.iter().map(|d| d.op16_rb_gbps)),
        );

        println!("\n=== 2. MECHANISM USAGE ACROSS {total_blocks} BLOCKS (FRSE Default) ===");
        let feat_names = [
            "WholeDict",
            "Delta16",
            "const_prefix",
            "RadixMultiPrefix",
            "LongPrefix",
            "SkeletonNibble16",
            "Nibble16",
            "Radix64",
            "Symbol(U8)",
            "Symbol(U12)",
            "Raw",
            "PFOR Exceptions",
        ];
        for (name, count) in feat_names.iter().zip(feature_block_counts) {
            println!(
                "  {:<18}: {:5} blocks ({:5.1}%)",
                name,
                count,
                100.0 * count as f64 / total_blocks.max(1) as f64
            );
        }
        println!("  Mode combinations:");
        let mut mode_vec: Vec<_> = mode_counts.into_iter().collect();
        mode_vec.sort_by_key(|a| std::cmp::Reverse(a.1));
        for (mode, cnt) in mode_vec.iter().take(16) {
            println!("    {:<24}: {:5}", mode, cnt);
        }

        println!("\n=== 3. GRANULAR ABLATION MATRIX ===");
        println!(
            "{:<20} | {:>8} {:>8} {:>9} | {:>8} {:>8}",
            "Variant", "Tot MB", "Tot CF", "Delta%", "Geo CF", "Enc MB/s"
        );
        let base_tot = ablation_rows[0].total_bytes as f64;
        for row in &ablation_rows {
            let delta_pct = 100.0 * (row.total_bytes as f64 - base_tot) / base_tot.max(1.0);
            println!(
                "{:<20} | {:>8.2} {:>7.3}x {:>+8.2}% | {:>7.3}x {:>8.1}",
                row.label,
                row.total_bytes as f64 / 1e6,
                total_raw as f64 / row.total_bytes.max(1) as f64,
                delta_pct,
                geomean(row.cfs.iter().copied()),
                geomean(row.enc_mbps.iter().copied()),
            );
        }

        println!("\n=== 4. TOP PLANNER MISMATCH PATTERNS (Default -> Oracle, by wasted bytes) ===");
        let mut mm_vec: Vec<_> = mismatch_counts.into_iter().collect();
        mm_vec.sort_by_key(|a| std::cmp::Reverse(a.1.1));
        for (pat, (cnt, wasted)) in mm_vec.iter().take(12) {
            println!(
                "  {:<36}: {:4} blocks, {:7.1} KiB wasted",
                pat,
                cnt,
                *wasted as f64 / 1024.0
            );
        }

        println!("\n=== 5. TOP 15 PLANNER-MISS COLUMNS (Default vs Oracle) ===");
        let mut by_regret: Vec<&ColDiag> = diags.iter().collect();
        by_regret.sort_by(|a, b| {
            let ra = a.def_bytes.saturating_sub(a.oracle_bytes);
            let rb = b.def_bytes.saturating_sub(b.oracle_bytes);
            rb.cmp(&ra)
        });
        for d in by_regret.iter().take(15) {
            let wasted = d.def_bytes.saturating_sub(d.oracle_bytes);
            if wasted == 0 {
                break;
            }
            let pct = 100.0 * wasted as f64 / d.oracle_bytes.max(1) as f64;
            println!(
                "  {:<42} wasted={:6.1}KiB ({:+5.1}%) | {} -> {} (def={:.2}x ora={:.2}x)",
                d.name.chars().take(42).collect::<String>(),
                wasted as f64 / 1024.0,
                pct,
                d.def_mode,
                d.oracle_mode,
                d.raw_bytes as f64 / d.def_bytes.max(1) as f64,
                d.raw_bytes as f64 / d.oracle_bytes.max(1) as f64,
            );
        }

        println!("\n=== 6. WORST-20 ERROR ANALYSIS: FRSE VS DL+ZSTD3 (by excess bytes) ===");
        let mut by_zstd: Vec<&ColDiag> = diags.iter().collect();
        by_zstd.sort_by(|a, b| {
            let ga = (a.def_bytes as f64) - (a.dl_zstd_bytes as f64);
            let gb = (b.def_bytes as f64) - (b.dl_zstd_bytes as f64);
            gb.total_cmp(&ga)
        });
        for d in by_zstd.iter().take(20) {
            let excess = ((d.def_bytes as f64) - (d.dl_zstd_bytes as f64)) / 1024.0;
            let b = &d.def_bd;
            let tot = d.def_bytes.max(1) as f64;
            println!(
                concat!(
                    "  {:<38} +{:6.1}KiB | FRSE {:5.2}x Z3 {:5.2}x CD {:5.2}x | {:<14} ",
                    "avg={:5.1}B p={} | S1={:2.0}% S2={:2.0}% RL={:2.0}% AUX={:2.0}% RES={:2.0}% VAL={:2.0}%"
                ),
                d.name.chars().take(38).collect::<String>(),
                excess,
                d.raw_bytes as f64 / d.def_bytes.max(1) as f64,
                d.raw_bytes as f64 / d.dl_zstd_bytes.max(1) as f64,
                d.raw_bytes as f64 / d.zstd_cdict_bytes.max(1) as f64,
                d.def_mode,
                d.raw_bytes as f64 / d.rows.max(1) as f64,
                d.pages,
                100.0 * b.slot1_sym_or_dict as f64 / tot,
                100.0 * b.slot2_rmeta_or_ids as f64 / tot,
                100.0 * b.slot4_row_lens as f64 / tot,
                100.0 * b.slot5_aux as f64 / tot,
                100.0 * b.slot7_res as f64 / tot,
                100.0 * b.validity as f64 / tot,
            );
        }

        println!("\n=== 7. AGGREGATE FRSE WIRE SECTION SHARE ACROSS ENTIRE SPLIT ===");
        let mut agg = WireBreakdown::default();
        for d in &diags {
            agg.add(&d.def_bd);
        }
        let tf = tot_def.max(1) as f64;
        println!(
            concat!(
                "  HDR+DIR={:4.1}% | VAL={:4.1}% | S1(SYM/DICT)={:4.1}% | S2(RMETA/IDS)={:4.1}% ",
                "| CP={:4.1}% | ROW_LENS={:4.1}% | AUX={:4.1}% | EXC={:4.1}% | RESIDUALS={:4.1}%"
            ),
            100.0 * agg.header_dir as f64 / tf,
            100.0 * agg.validity as f64 / tf,
            100.0 * agg.slot1_sym_or_dict as f64 / tf,
            100.0 * agg.slot2_rmeta_or_ids as f64 / tf,
            100.0 * agg.slot3_cp as f64 / tf,
            100.0 * agg.slot4_row_lens as f64 / tf,
            100.0 * agg.slot5_aux as f64 / tf,
            100.0 * agg.slot6_exc as f64 / tf,
            100.0 * agg.slot7_res as f64 / tf,
        );

        println!("\n=== 8. WORST-15 DECODE SPEED: FRSE VS ONPAIR16 (slowest FRSE/OP16 ratio) ===");
        let mut by_dec: Vec<&ColDiag> = diags.iter().filter(|d| d.raw_bytes >= 65_536).collect();
        by_dec.sort_by(|a, b| {
            let ra = a.def_rb_gbps / a.op16_rb_gbps.max(0.01);
            let rb = b.def_rb_gbps / b.op16_rb_gbps.max(0.01);
            ra.total_cmp(&rb)
        });
        for d in by_dec.iter().take(15) {
            println!(
                "  {:<42} FRSE {:5.2} GB/s vs OP16 {:5.2} GB/s ({:.2}x) | {:<14} CF={:.2}x vs {:.2}x",
                d.name.chars().take(42).collect::<String>(),
                d.def_rb_gbps,
                d.op16_rb_gbps,
                d.def_rb_gbps / d.op16_rb_gbps.max(0.01),
                d.def_mode,
                d.raw_bytes as f64 / d.def_bytes.max(1) as f64,
                d.raw_bytes as f64 / d.op16_bytes.max(1) as f64,
            );
        }
    }
}

#[expect(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    reason = "benchmark driver with formatted summary tables"
)]
mod shared_dict_bench {
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    use frse::{
        AnchorMode, CodecConfig, EncodeInput, FrseEncoder, FrsePage, FrseSharedDict, ResidualMode,
    };
    use official_baselines::{OfficialFsst8, OfficialOnPair, flatten_rows};

    use crate::baselines::{BaselineBlock, BaselineKind};
    use crate::parquet_codecs::ZstdCDictColumn;
    use crate::parse_block_kb;
    use crate::real::{
        collect_parquets, collect_text_files, geomean, load_parquet_column, load_text_column,
        slice_nullable_blocks,
    };

    const TRAIN_SAMPLE_BYTES: usize = 512 * 1024;

    fn collect_streaming_sample<'a>(blocks: &[crate::real::NullableBlock<'a>]) -> Vec<&'a [u8]> {
        let mut rows = Vec::new();
        let mut bytes = 0usize;
        for blk in blocks {
            for (i, &row) in blk.rows.iter().enumerate() {
                let valid = blk
                    .validity
                    .as_deref()
                    .is_none_or(|bm| ((bm[i >> 3] >> (i & 7)) & 1) != 0);
                if valid && !row.is_empty() {
                    rows.push(row);
                    bytes += row.len();
                    if bytes >= TRAIN_SAMPLE_BYTES {
                        return rows;
                    }
                }
            }
        }
        rows
    }

    fn collect_strided_sample<'a>(blocks: &[crate::real::NullableBlock<'a>]) -> Vec<&'a [u8]> {
        let mut all_valid: Vec<&'a [u8]> = Vec::new();
        let mut total_bytes = 0usize;
        for blk in blocks {
            for (i, &row) in blk.rows.iter().enumerate() {
                let valid = blk
                    .validity
                    .as_deref()
                    .is_none_or(|bm| ((bm[i >> 3] >> (i & 7)) & 1) != 0);
                if valid && !row.is_empty() {
                    all_valid.push(row);
                    total_bytes += row.len();
                }
            }
        }
        if total_bytes <= TRAIN_SAMPLE_BYTES || all_valid.is_empty() {
            return all_valid;
        }
        let stride = (total_bytes / TRAIN_SAMPLE_BYTES).max(2);
        let mut out = Vec::new();
        let mut bytes = 0usize;
        for &row in all_valid.iter().step_by(stride) {
            out.push(row);
            bytes += row.len();
            if bytes >= TRAIN_SAMPLE_BYTES {
                break;
            }
        }
        out
    }

    fn bench_shared_variant<'a>(
        blocks: &[crate::real::NullableBlock<'a>],
        sample_rows: &[&'a [u8]],
        enc: &mut FrseEncoder,
    ) -> (usize, usize, usize, usize, f64, f64) {
        let t0 = Instant::now();
        let first_est = {
            let input = match blocks[0].validity.as_deref() {
                Some(v) => EncodeInput::slices(&blocks[0].rows).with_validity(v),
                None => EncodeInput::slices(&blocks[0].rows),
            };
            enc.estimate(input).expect("estimate")
        };
        let should_train = blocks.len() >= 2
            && !sample_rows.is_empty()
            && first_est.anchor_mode() != AnchorMode::WholeDictionary
            && matches!(
                first_est.residual_mode(),
                ResidualMode::Symbol | ResidualMode::Raw
            );

        let dict: Option<FrseSharedDict> = if should_train {
            enc.train_shared_dict(EncodeInput::slices(sample_rows)).ok()
        } else {
            None
        };
        let dict_bytes = dict.as_ref().map_or(0, |d| d.as_bytes().len());

        let mut pages: Vec<Vec<u8>> = Vec::with_capacity(blocks.len());
        let mut ext_pages = 0usize;
        let mut page_bytes = 0usize;
        for blk in blocks {
            let input = match blk.validity.as_deref() {
                Some(v) => EncodeInput::slices(&blk.rows).with_validity(v),
                None => EncodeInput::slices(&blk.rows),
            };
            let wire = if let Some(ref d) = dict {
                enc.encode_with_dict(input, d).expect("encode_with_dict")
            } else {
                enc.encode(input).expect("encode").into_inner()
            };
            let p = if let Some(ref d) = dict {
                FrsePage::open_trusted_with_dict(&wire, d).expect("open_trusted_with_dict")
            } else {
                FrsePage::open_trusted(&wire).expect("open_trusted")
            };
            if p.uses_external_symbol_table() {
                ext_pages += 1;
            }
            page_bytes += wire.len();
            pages.push(wire);
        }
        let enc_secs = t0.elapsed().as_secs_f64().max(1e-9);

        // If no page actually used the shared dictionary, a host format omits the FRSD blob.
        let total_bytes = if ext_pages > 0 {
            page_bytes + dict_bytes
        } else {
            page_bytes
        };
        let effective_dict_bytes = if ext_pages > 0 { dict_bytes } else { 0 };

        // Decode timing (3 iterations).
        let mut dec_data = Vec::new();
        let mut dec_offs = Vec::new();
        let td = Instant::now();
        for _ in 0..3 {
            for wire in &pages {
                let p = if let Some(ref d) = dict {
                    FrsePage::open_trusted_with_dict(wire, d).expect("open")
                } else {
                    FrsePage::open_trusted(wire).expect("open")
                };
                p.decode().all(&mut dec_data, &mut dec_offs);
                std::hint::black_box(dec_data.len());
            }
        }
        let dec_secs = (td.elapsed().as_secs_f64() / 3.0).max(1e-9);
        (
            total_bytes,
            effective_dict_bytes,
            ext_pages,
            pages.len(),
            enc_secs,
            dec_secs,
        )
    }

    pub(crate) fn run_shared_dict(args: &[String]) {
        let split_arg = args
            .windows(2)
            .find(|p| p[0] == "--split")
            .map_or("dev", |p| p[1].as_str());
        let block_kb = parse_block_kb(args, 64);
        let cap_mb: usize = args
            .windows(2)
            .find(|p| p[0] == "--cap-mb")
            .and_then(|p| p[1].parse().ok())
            .unwrap_or(4);
        let cap_bytes = cap_mb * 1024 * 1024;
        let block_bytes = block_kb * 1024;

        let is_real92 = split_arg == "real92";
        let rel_root = if is_real92 {
            ".datasets/real92"
        } else {
            ".datasets/corpus"
        };
        let root_buf = if Path::new(rel_root).exists() {
            PathBuf::from(rel_root)
        } else {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../..")
                .join(rel_root)
        };
        let root = root_buf.as_path();
        let mut files: Vec<PathBuf> = Vec::new();
        if is_real92 {
            collect_text_files(root, &mut files);
        } else {
            collect_parquets(&root.join(split_arg), &mut files);
        }
        files.sort();

        println!(
            "=== FRSE SharedDict Evaluation (split={split_arg}, cols={}, block={} KiB, cap={} MiB) ===",
            files.len(),
            block_kb,
            cap_mb
        );

        let mut enc = FrseEncoder::with_config(CodecConfig::default());
        let mut tot_raw = 0usize;
        let mut tot_self = 0usize;
        let mut tot_stream = 0usize;
        let mut tot_stride = 0usize;
        let mut tot_dict_stream = 0usize;
        let mut tot_dict_stride = 0usize;
        let mut tot_zstd = 0usize;
        let mut tot_cdict = 0usize;
        let mut tot_fsst = 0usize;
        let mut tot_op16 = 0usize;

        let mut ext_pages_stream = 0usize;
        let mut ext_pages_stride = 0usize;
        let mut total_pages = 0usize;
        let mut cols_with_dict_stream = 0usize;
        let mut cols_with_dict_stride = 0usize;

        let mut cf_self = Vec::new();
        let mut cf_stream = Vec::new();
        let mut cf_stride = Vec::new();
        let mut cf_zstd = Vec::new();
        let mut cf_cdict = Vec::new();
        let mut cf_fsst = Vec::new();
        let mut cf_op16 = Vec::new();

        let mut enc_self_mbps = Vec::new();
        let mut enc_stream_mbps = Vec::new();
        let mut enc_stride_mbps = Vec::new();
        let mut dec_self_gbps = Vec::new();
        let mut dec_stream_gbps = Vec::new();
        let mut dec_stride_gbps = Vec::new();
        let mut tot_enc_self_s = 0.0f64;
        let mut tot_enc_stream_s = 0.0f64;
        let mut tot_enc_stride_s = 0.0f64;
        let mut tot_dec_self_s = 0.0f64;
        let mut tot_dec_stream_s = 0.0f64;
        let mut tot_dec_stride_s = 0.0f64;

        let mut col_wins: Vec<(String, usize, usize, usize, usize, usize)> = Vec::new();

        for path in &files {
            let name = path
                .strip_prefix(root)
                .unwrap_or(path)
                .to_string_lossy()
                .replace(".parquet", "");
            let col = if is_real92 {
                load_text_column(path, cap_bytes)
            } else {
                load_parquet_column(path, cap_bytes)
            };
            let Ok(col) = col else { continue };
            let raw_bytes = col.raw_bytes();
            if raw_bytes < 256 {
                continue;
            }
            let blocks = slice_nullable_blocks(&col, block_bytes);
            if blocks.is_empty() {
                continue;
            }
            tot_raw += raw_bytes;
            total_pages += blocks.len();

            // 1. Self-contained FRSE
            let t0 = Instant::now();
            let mut self_pages: Vec<Vec<u8>> = Vec::with_capacity(blocks.len());
            let mut self_bytes = 0usize;
            for blk in &blocks {
                let input = match blk.validity.as_deref() {
                    Some(v) => EncodeInput::slices(&blk.rows).with_validity(v),
                    None => EncodeInput::slices(&blk.rows),
                };
                let wire = enc.encode(input).expect("encode").into_inner();
                self_bytes += wire.len();
                self_pages.push(wire);
            }
            let self_enc_s = t0.elapsed().as_secs_f64().max(1e-9);
            let mut dec_data = Vec::new();
            let mut dec_offs = Vec::new();
            let td = Instant::now();
            for _ in 0..3 {
                for wire in &self_pages {
                    let p = FrsePage::open_trusted(wire).expect("open");
                    p.decode().all(&mut dec_data, &mut dec_offs);
                    std::hint::black_box(dec_data.len());
                }
            }
            let self_dec_s = (td.elapsed().as_secs_f64() / 3.0).max(1e-9);

            // 2. Streaming SharedDict (first <= 256 KiB)
            let stream_sample = collect_streaming_sample(&blocks);
            let (stream_bytes, d_stream, ext_s, _, stream_enc_s, stream_dec_s) =
                bench_shared_variant(&blocks, &stream_sample, &mut enc);

            // 3. Strided SharedDict (strided <= 256 KiB across column)
            let stride_sample = collect_strided_sample(&blocks);
            let (stride_bytes, d_stride, ext_t, _, stride_enc_s, stride_dec_s) =
                bench_shared_variant(&blocks, &stride_sample, &mut enc);

            // 4. Baselines
            let mut zstd_bytes = 0usize;
            let mut fsst_bytes = 0usize;
            let mut op16_bytes = 0usize;
            let mut zstd_val_total = 0usize;
            let mut valid_pages_refs: Vec<&[&[u8]]> = Vec::with_capacity(blocks.len());
            for blk in &blocks {
                zstd_bytes +=
                    BaselineBlock::encode(BaselineKind::DeltaLengthByteArrayZstd3, &blk.valid_rows)
                        .compressed_bytes()
                        + blk.zstd_validity_bytes;
                zstd_val_total += blk.zstd_validity_bytes;
                valid_pages_refs.push(&blk.valid_rows);
                let (flat, offs, max_len) = flatten_rows(&blk.valid_rows);
                fsst_bytes += OfficialFsst8::encode_flat(&flat, &offs, max_len, false)
                    .compressed_bytes()
                    + blk.raw_validity_bytes;
                op16_bytes += OfficialOnPair::encode_flat(&flat, &offs, max_len, 16)
                    .compressed_bytes()
                    + blk.raw_validity_bytes;
            }
            let cdict_bytes = ZstdCDictColumn::encode_pages(&valid_pages_refs)
                .total_serialized_bytes
                + zstd_val_total;

            tot_self += self_bytes;
            tot_stream += stream_bytes;
            tot_stride += stride_bytes;
            tot_dict_stream += d_stream;
            tot_dict_stride += d_stride;
            tot_zstd += zstd_bytes;
            tot_cdict += cdict_bytes;
            tot_fsst += fsst_bytes;
            tot_op16 += op16_bytes;
            ext_pages_stream += ext_s;
            ext_pages_stride += ext_t;
            cols_with_dict_stream += usize::from(ext_s > 0);
            cols_with_dict_stride += usize::from(ext_t > 0);

            tot_enc_self_s += self_enc_s;
            tot_enc_stream_s += stream_enc_s;
            tot_enc_stride_s += stride_enc_s;
            tot_dec_self_s += self_dec_s;
            tot_dec_stream_s += stream_dec_s;
            tot_dec_stride_s += stride_dec_s;

            let raw_f = raw_bytes as f64;
            cf_self.push(raw_f / self_bytes.max(1) as f64);
            cf_stream.push(raw_f / stream_bytes.max(1) as f64);
            cf_stride.push(raw_f / stride_bytes.max(1) as f64);
            cf_zstd.push(raw_f / zstd_bytes.max(1) as f64);
            cf_cdict.push(raw_f / cdict_bytes.max(1) as f64);
            cf_fsst.push(raw_f / fsst_bytes.max(1) as f64);
            cf_op16.push(raw_f / op16_bytes.max(1) as f64);

            enc_self_mbps.push(raw_f / 1e6 / self_enc_s);
            enc_stream_mbps.push(raw_f / 1e6 / stream_enc_s);
            enc_stride_mbps.push(raw_f / 1e6 / stride_enc_s);
            dec_self_gbps.push(raw_f / 1e9 / self_dec_s);
            dec_stream_gbps.push(raw_f / 1e9 / stream_dec_s);
            dec_stride_gbps.push(raw_f / 1e9 / stride_dec_s);

            col_wins.push((
                name,
                raw_bytes,
                self_bytes,
                stream_bytes,
                stride_bytes,
                d_stream,
            ));
        }

        let rf = tot_raw as f64;
        println!(
            "\nRaw: {:.2} MB across {} cols ({} pages)\n",
            rf / 1e6,
            cf_self.len(),
            total_pages
        );
        println!(
            "{:<30} {:>9} {:>8} {:>9} {:>10} {:>10} {:>9} {:>9}",
            "Codec", "Total MB", "Tot CF", "Geo CF", "Enc Geo", "Enc Agg", "Dec Geo", "Dec Agg"
        );
        println!("{}", "-".repeat(102));
        let row = |label: &str,
                   bytes: usize,
                   cfs: &[f64],
                   enc_g: Option<f64>,
                   enc_a: Option<f64>,
                   dec_g: Option<f64>,
                   dec_a: Option<f64>| {
            let eg = enc_g.map_or_else(|| "     -".to_string(), |v| format!("{v:6.1} MB/s"));
            let ea = enc_a.map_or_else(|| "     -".to_string(), |v| format!("{v:6.1} MB/s"));
            let dg = dec_g.map_or_else(|| "     -".to_string(), |v| format!("{v:5.2} GB/s"));
            let da = dec_a.map_or_else(|| "     -".to_string(), |v| format!("{v:5.2} GB/s"));
            println!(
                "{:<30} {:>8.2}M {:>7.3}x {:>8.3}x {:>10} {:>10} {:>9} {:>9}",
                label,
                bytes as f64 / 1e6,
                rf / bytes.max(1) as f64,
                geomean(cfs.iter().copied()),
                eg,
                ea,
                dg,
                da,
            );
        };
        row(
            "FRSE (self-contained)",
            tot_self,
            &cf_self,
            Some(geomean(enc_self_mbps.iter().copied())),
            Some(rf / 1e6 / tot_enc_self_s),
            Some(geomean(dec_self_gbps.iter().copied())),
            Some(rf / 1e9 / tot_dec_self_s),
        );
        row(
            "FRSE + SharedDict (streaming)",
            tot_stream,
            &cf_stream,
            Some(geomean(enc_stream_mbps.iter().copied())),
            Some(rf / 1e6 / tot_enc_stream_s),
            Some(geomean(dec_stream_gbps.iter().copied())),
            Some(rf / 1e9 / tot_dec_stream_s),
        );
        row(
            "FRSE + SharedDict (strided)",
            tot_stride,
            &cf_stride,
            Some(geomean(enc_stride_mbps.iter().copied())),
            Some(rf / 1e6 / tot_enc_stride_s),
            Some(geomean(dec_stride_gbps.iter().copied())),
            Some(rf / 1e9 / tot_dec_stride_s),
        );
        row("DL + Zstd3", tot_zstd, &cf_zstd, None, None, None, None);
        row(
            "Zstd-CDict (32 KiB)",
            tot_cdict,
            &cf_cdict,
            None,
            None,
            None,
            None,
        );
        row("Off-FSST8", tot_fsst, &cf_fsst, None, None, None, None);
        row("OnPair16", tot_op16, &cf_op16, None, None, None, None);

        println!(
            "\nSharedDict streaming: {ext_pages_stream}/{total_pages} pages ({:.1}%) external across {cols_with_dict_stream} cols; total FRSD overhead = {:.2} KB ({:.2}% of wire)",
            100.0 * ext_pages_stream as f64 / total_pages.max(1) as f64,
            tot_dict_stream as f64 / 1024.0,
            100.0 * tot_dict_stream as f64 / tot_stream.max(1) as f64,
        );
        println!(
            "SharedDict strided:   {ext_pages_stride}/{total_pages} pages ({:.1}%) external across {cols_with_dict_stride} cols; total FRSD overhead = {:.2} KB ({:.2}% of wire)",
            100.0 * ext_pages_stride as f64 / total_pages.max(1) as f64,
            tot_dict_stride as f64 / 1024.0,
            100.0 * tot_dict_stride as f64 / tot_stride.max(1) as f64,
        );

        col_wins.sort_by(|a, b| {
            let da = a.2.cast_signed() - a.3.cast_signed();
            let db = b.2.cast_signed() - b.3.cast_signed();
            db.cmp(&da)
        });
        println!("\n=== Top-15 Columns Saved by SharedDict (streaming) ===");
        for (name, raw, self_b, st_b, sr_b, db) in col_wins.iter().take(15) {
            let saved_kb = (*self_b as f64 - *st_b as f64) / 1024.0;
            println!(
                "  {:<40} saved {:+7.1} KiB | Self {:5.2}x -> Stream {:5.2}x (Stride {:5.2}x) | FRSD {:.1} KiB",
                name.chars().take(40).collect::<String>(),
                saved_kb,
                *raw as f64 / (*self_b).max(1) as f64,
                *raw as f64 / (*st_b).max(1) as f64,
                *raw as f64 / (*sr_b).max(1) as f64,
                *db as f64 / 1024.0,
            );
        }
        println!("\n=== Worst-5 Columns (Regressions) under SharedDict (streaming) ===");
        for (name, raw, self_b, st_b, sr_b, db) in col_wins.iter().rev().take(5) {
            let saved_kb = (*self_b as f64 - *st_b as f64) / 1024.0;
            println!(
                "  {:<40} saved {:+7.1} KiB | Self {:5.2}x -> Stream {:5.2}x (Stride {:5.2}x) | FRSD {:.1} KiB",
                name.chars().take(40).collect::<String>(),
                saved_kb,
                *raw as f64 / (*self_b).max(1) as f64,
                *raw as f64 / (*st_b).max(1) as f64,
                *raw as f64 / (*sr_b).max(1) as f64,
                *db as f64 / 1024.0,
            );
        }
    }
}
