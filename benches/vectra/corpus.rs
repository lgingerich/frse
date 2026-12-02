//! Deterministic 8-regime columnar string benchmark corpus.

/// The 8 benchmark regimes covering every columnar string codec's home turf.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Regime {
    /// 1. Low-cardinality enums & skewed categories (`RLE_DICTIONARY` home turf).
    LowCardEnums,
    /// 2. Sorted URLs / lexicographic keys / paths (`DELTA_BYTE_ARRAY` home turf).
    SortedUrls,
    /// 3. Unsorted high-cardinality URLs & URIs (100% unique, interleaved prefixes + hex).
    UnsortedUrls,
    /// 4. Semi-structured JSON & telemetry logs (100% unique, repeated keys + timestamps/nums).
    JsonLogs,
    /// 5. Natural language text / comments / titles (`FSST` / `OnPair` classic turf).
    NaturalText,
    /// 6. UUIDs, SHA hashes & high-entropy IDs (adversarial hex/base62).
    UuidsHashes,
    /// 7. UTF-8 multibyte international text (CJK, Arabic, Cyrillic, emoji).
    Utf8Multibyte,
    /// 8. Heterogeneous warehouse mix (empties, short codes, 4KB blobs, random binary).
    HeterogeneousMix,
}

impl Regime {
    /// All 8 regimes in canonical order.
    pub const ALL: [Self; 8] = [
        Self::LowCardEnums,
        Self::SortedUrls,
        Self::UnsortedUrls,
        Self::JsonLogs,
        Self::NaturalText,
        Self::UuidsHashes,
        Self::Utf8Multibyte,
        Self::HeterogeneousMix,
    ];

    /// Short display name for benchmark tables.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::LowCardEnums => "1_LowCardEnums",
            Self::SortedUrls => "2_SortedUrls",
            Self::UnsortedUrls => "3_UnsortedUrls",
            Self::JsonLogs => "4_JsonLogs",
            Self::NaturalText => "5_NaturalText",
            Self::UuidsHashes => "6_UuidsHashes",
            Self::Utf8Multibyte => "7_Utf8Multibyte",
            Self::HeterogeneousMix => "8_HeteroMix",
        }
    }
}

/// A materialized column of strings stored contiguously with row boundaries.
#[derive(Debug, Clone)]
pub struct StringColumn {
    pub regime: Regime,
    pub data: Vec<u8>,
    pub offsets: Vec<usize>,
}

impl StringColumn {
    /// Number of rows in the column.
    #[must_use]
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// Returns true if the column has zero rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Total raw uncompressed string bytes (excluding offset array).
    #[must_use]
    pub fn raw_bytes(&self) -> usize {
        self.data.len()
    }

    /// Borrow all rows as slices.
    #[must_use]
    pub fn rows(&self) -> Vec<&[u8]> {
        let mut out = Vec::with_capacity(self.len());
        for i in 0..self.len() {
            out.push(&self.data[self.offsets[i]..self.offsets[i + 1]]);
        }
        out
    }

    /// Slice the column into blocks of approximately `target_block_bytes` raw bytes each.
    #[must_use]
    pub fn slice_blocks(&self, target_block_bytes: usize) -> Vec<Vec<&[u8]>> {
        let rows = self.rows();
        let mut blocks = Vec::new();
        let mut cur = Vec::new();
        let mut cur_bytes = 0usize;
        for row in rows {
            if !cur.is_empty() && cur_bytes + row.len() > target_block_bytes {
                blocks.push(cur);
                cur = Vec::new();
                cur_bytes = 0;
            }
            cur_bytes += row.len();
            cur.push(row);
        }
        if !cur.is_empty() {
            blocks.push(cur);
        }
        blocks
    }
}

#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    #[inline]
    fn gen_range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }

    /// Zipf-like skewed index in `0..n`.
    #[inline]
    fn zipf_idx(&mut self, n: usize) -> usize {
        let u = (self.next_u64() as f64) / (u64::MAX as f64);
        let idx = ((n as f64).powf(u * u * u) - 1.0).max(0.0) as usize;
        idx.min(n - 1)
    }
}

/// Generate a deterministic column for the given `regime` of approximately `target_bytes` raw data.
#[must_use]
pub fn generate_column(regime: Regime, target_bytes: usize) -> StringColumn {
    let mut data = Vec::with_capacity(target_bytes + 4096);
    let mut offsets = Vec::with_capacity(target_bytes / 32 + 64);
    offsets.push(0);

    match regime {
        Regime::LowCardEnums => gen_low_card_enums(target_bytes, &mut data, &mut offsets),
        Regime::SortedUrls => gen_sorted_urls(target_bytes, &mut data, &mut offsets),
        Regime::UnsortedUrls => gen_unsorted_urls(target_bytes, &mut data, &mut offsets),
        Regime::JsonLogs => gen_json_logs(target_bytes, &mut data, &mut offsets),
        Regime::NaturalText => gen_natural_text(target_bytes, &mut data, &mut offsets),
        Regime::UuidsHashes => gen_uuids_hashes(target_bytes, &mut data, &mut offsets),
        Regime::Utf8Multibyte => gen_utf8_multibyte(target_bytes, &mut data, &mut offsets),
        Regime::HeterogeneousMix => gen_heterogeneous_mix(target_bytes, &mut data, &mut offsets),
    }

    StringColumn {
        regime,
        data,
        offsets,
    }
}

fn push_row(row: &[u8], data: &mut Vec<u8>, offsets: &mut Vec<usize>) {
    data.extend_from_slice(row);
    offsets.push(data.len());
}

fn gen_low_card_enums(target_bytes: usize, data: &mut Vec<u8>, offsets: &mut Vec<usize>) {
    let mut rng = Rng::new(1001);
    let regions = [
        "us-east-1",
        "us-west-2",
        "eu-central-1",
        "eu-west-1",
        "ap-northeast-1",
        "ap-southeast-2",
        "sa-east-1",
        "ca-central-1",
    ];
    let tiers = ["enterprise", "business", "pro", "starter", "free", "trial"];
    let statuses = [
        "COMPLETED",
        "PENDING_REVIEW",
        "IN_TRANSIT",
        "CANCELLED_BY_USER",
        "REFUNDED_PARTIAL",
        "AUTHORIZED",
        "SETTLED",
        "FLAGGED_FRAUD",
    ];
    let mut vocab = Vec::with_capacity(384);
    for r in regions {
        for t in tiers {
            for s in statuses {
                vocab.push(format!("region={r}|tier={t}|status={s}").into_bytes());
            }
        }
    }

    while data.len() < target_bytes {
        let idx = rng.zipf_idx(vocab.len());
        // Realistic RLE clustering: ~50% chance of a run of length 2..14
        let run = if rng.gen_range(10) < 5 {
            2 + rng.gen_range(13)
        } else {
            1
        };
        for _ in 0..run {
            push_row(&vocab[idx], data, offsets);
            if data.len() >= target_bytes {
                break;
            }
        }
    }
}

fn build_urls(rng: &mut Rng, target_bytes: usize) -> Vec<Vec<u8>> {
    let hosts = [
        "https://cdn.cloudfront.example.com/assets/v3/",
        "https://api.github.com/repos/apache/arrow-rs/issues/",
        "https://storage.googleapis.com/warehouse-prod-us-east1/tables/",
        "https://docs.rust-lang.org/nightly/std/collections/hash_map/",
        "https://analytics.shopify.internal/v2/events/checkout/session/",
        "https://media.wikimedia.org/wikipedia/commons/thumb/2026/",
    ];
    let subpaths = [
        "partition=2026-04-01/shard_00/",
        "partition=2026-04-02/shard_01/",
        "partition=2026-04-03/shard_02/",
        "region=us-west/cluster-a/node-",
        "region=eu-central/cluster-b/node-",
        "category=electronics/brand=acme/sku_",
        "category=apparel/brand=north/sku_",
        "service=billing/env=prod/trace_",
    ];
    let exts = [
        ".parquet",
        ".json?v=2&fmt=compact",
        ".html#section-4",
        ".webp?w=1024&q=85",
    ];

    let mut rows = Vec::new();
    let mut total = 0usize;
    let mut seq = 0u64;
    while total < target_bytes {
        let h = hosts[rng.gen_range(hosts.len())];
        let s = subpaths[rng.gen_range(subpaths.len())];
        let e = exts[rng.gen_range(exts.len())];
        let tok = rng.next_u64() & 0xFFFF_FFFF;
        let row = format!("{h}{s}{seq:08}_{tok:08x}{e}").into_bytes();
        total += row.len();
        rows.push(row);
        seq += 1;
    }
    rows
}

fn gen_sorted_urls(target_bytes: usize, data: &mut Vec<u8>, offsets: &mut Vec<usize>) {
    let mut rng = Rng::new(2002);
    let mut rows = build_urls(&mut rng, target_bytes);
    rows.sort();
    for r in rows {
        push_row(&r, data, offsets);
    }
}

fn gen_unsorted_urls(target_bytes: usize, data: &mut Vec<u8>, offsets: &mut Vec<usize>) {
    let mut rng = Rng::new(3003);
    let rows = build_urls(&mut rng, target_bytes);
    for r in rows {
        push_row(&r, data, offsets);
    }
}

fn gen_json_logs(target_bytes: usize, data: &mut Vec<u8>, offsets: &mut Vec<usize>) {
    let mut rng = Rng::new(4004);
    let levels = ["INFO", "WARN", "ERROR", "DEBUG"];
    let services = [
        "payments-gateway",
        "inventory-sync",
        "search-ranker",
        "auth-verifier",
        "order-router",
        "metrics-collector",
    ];
    let paths = [
        "/api/v2/orders/checkout",
        "/api/v2/users/profile",
        "/api/v2/catalog/search",
        "/internal/v1/healthcheck",
        "/api/v2/webhooks/stripe",
    ];
    let msgs = [
        "request completed cleanly",
        "cache miss falling back to replica",
        "upstream latency exceeded soft threshold",
        "rate limit bucket refreshed",
        "batch commit flushed to storage",
    ];

    let mut seq = 0u64;
    while data.len() < target_bytes {
        let lvl = levels[rng.zipf_idx(levels.len())];
        let svc = services[rng.gen_range(services.len())];
        let path = paths[rng.gen_range(paths.len())];
        let msg = msgs[rng.gen_range(msgs.len())];
        let ms = 1 + rng.gen_range(850);
        let status = if lvl == "ERROR" {
            503
        } else if lvl == "WARN" {
            429
        } else {
            200
        };
        let req_id = rng.next_u64();
        let sec = seq % 60;
        let min = (seq / 60) % 60;
        let hr = (seq / 3600) % 24;
        let line = format!(
            "{{\"ts\":\"2026-04-12T{hr:02}:{min:02}:{sec:02}.{:03}Z\",\"lvl\":\"{lvl}\",\"svc\":\"{svc}\",\"path\":\"{path}\",\"status\":{status},\"ms\":{ms},\"req\":\"{req_id:016x}\",\"msg\":\"{msg}\"}}",
            seq % 1000
        );
        push_row(line.as_bytes(), data, offsets);
        seq += 1;
    }
}

fn gen_natural_text(target_bytes: usize, data: &mut Vec<u8>, offsets: &mut Vec<usize>) {
    let mut rng = Rng::new(5005);
    let subjects = [
        "The analytical storage engine",
        "A modern columnar database",
        "Our distributed query planner",
        "The portable SIMD decompressor",
        "Every warehouse ingestion pipeline",
        "An adaptive dictionary encoder",
        "The customer support team",
        "This quarterly performance review",
        "A lightweight compression frame",
        "The production telemetry cluster",
    ];
    let verbs = [
        "significantly accelerates",
        "reliably processes",
        "transparently optimizes",
        "continuously monitors",
        "dramatically reduces memory traffic for",
        "preserves random access across",
        "eliminates pipeline stalls during",
        "smoothly balances throughput and size on",
    ];
    let objects = [
        "billions of variable-length strings without full block decompression",
        "mixed JSON payloads, URLs, and customer comments in real time",
        "filtered point lookups and prefix range scans over cold partitions",
        "high-cardinality event streams arriving from regional edge nodes",
        "compressed dictionary entries stored inside CPU vector registers",
        "daily analytical dashboards used by finance and engineering teams",
        "historical archive tables with heterogeneous binary and text columns",
        "interactive SQL queries containing selective LIKE predicates",
    ];
    let tails = [
        " on Apple Silicon hardware.",
        " while keeping latency predictable.",
        " with zero manual configuration.",
        " across 64KB pages and 1MB row groups.",
        " under strict memory budgets.",
        " even when keys arrive completely unsorted.",
    ];

    let mut id = 0u64;
    while data.len() < target_bytes {
        let s = subjects[rng.gen_range(subjects.len())];
        let v = verbs[rng.gen_range(verbs.len())];
        let o = objects[rng.gen_range(objects.len())];
        let t = tails[rng.gen_range(tails.len())];
        let row = if rng.gen_range(4) == 0 {
            format!("#{id}: {s} {v} {o}{t}")
        } else {
            format!("{s} {v} {o}{t} (rev {})", id % 997)
        };
        push_row(row.as_bytes(), data, offsets);
        id += 1;
    }
}

fn gen_uuids_hashes(target_bytes: usize, data: &mut Vec<u8>, offsets: &mut Vec<usize>) {
    let mut rng = Rng::new(6006);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    const B62: &[u8; 62] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

    let mut row = Vec::with_capacity(64);
    let mut i = 0usize;
    while data.len() < target_bytes {
        row.clear();
        match i % 3 {
            0 => {
                // Canonical UUIDv4: 8-4-4-4-12 lowercase hex (36 bytes)
                let a = rng.next_u64();
                let b = rng.next_u64();
                let bytes = [a.to_le_bytes(), b.to_le_bytes()].concat();
                for (idx, &byte) in bytes.iter().enumerate() {
                    if matches!(idx, 4 | 6 | 8 | 10) {
                        row.push(b'-');
                    }
                    row.push(HEX[(byte >> 4) as usize]);
                    row.push(HEX[(byte & 0xF) as usize]);
                }
            }
            1 => {
                // SHA-256 hex digest (64 bytes)
                for _ in 0..4 {
                    let mut v = rng.next_u64();
                    for _ in 0..16 {
                        row.push(HEX[(v & 0xF) as usize]);
                        v >>= 4;
                    }
                }
            }
            _ => {
                // Base62 high-entropy ID (24 bytes)
                for _ in 0..24 {
                    row.push(B62[rng.gen_range(62)]);
                }
            }
        }
        push_row(&row, data, offsets);
        i += 1;
    }
}

fn gen_utf8_multibyte(target_bytes: usize, data: &mut Vec<u8>, offsets: &mut Vec<usize>) {
    let mut rng = Rng::new(7007);
    let cjk = [
        "列式存储引擎高效压缩多字节字符串数据",
        "基于便携式向量指令集实现高速随机访问",
        "東京データセンターのリアルタイム分析基盤",
        "高速な文字列圧縮フォーマットのベンチマーク結果",
        "大规模数据仓库中的前缀共享与字典编码优化",
    ];
    let arabic = [
        "محرك التخزين العمودي يضغط النصوص بسرعة فائقة",
        "تحليل البيانات في الوقت الفعلي مع الوصول العشوائي",
        "تحسين أداء الاستعلامات على البيانات المضغوطة مباشرة",
    ];
    let cyrillic = [
        "Колоночный формат сжатия строк с векторным ускорением",
        "Быстрый произвольный доступ к строкам без распаковки блока",
    ];
    let emojis = ["🚀🔥⚡", "📊📈💾", "🌍🛰️🧭", "✅🎯🔍", "🦀⚙️🏎️"];

    let mut id = 0u64;
    while data.len() < target_bytes {
        let row = match id % 4 {
            0 => format!(
                "{} — {} [{}]",
                cjk[rng.gen_range(cjk.len())],
                emojis[rng.gen_range(emojis.len())],
                id % 10_000
            ),
            1 => format!(
                "{} {} ({})",
                arabic[rng.gen_range(arabic.len())],
                emojis[rng.gen_range(emojis.len())],
                id % 10_000
            ),
            2 => format!(
                "{} — {} #{}",
                cyrillic[rng.gen_range(cyrillic.len())],
                cjk[rng.gen_range(cjk.len())],
                id % 10_000
            ),
            _ => format!(
                "{} | {} | {}",
                cjk[rng.gen_range(cjk.len())],
                arabic[rng.gen_range(arabic.len())],
                emojis[rng.gen_range(emojis.len())]
            ),
        };
        push_row(row.as_bytes(), data, offsets);
        id += 1;
    }
}

fn gen_heterogeneous_mix(target_bytes: usize, data: &mut Vec<u8>, offsets: &mut Vec<usize>) {
    let mut rng = Rng::new(8008);
    let short_codes = [
        b"OK".as_slice(),
        b"ERR",
        b"N/A",
        b"US",
        b"EU",
        b"JP",
        b"PENDING",
        b"ACTIVE",
    ];
    let mut blob = Vec::with_capacity(4096);
    let mut i = 0usize;

    while data.len() < target_bytes {
        match i % 20 {
            0 | 1 => {
                // Empty string (null/empty sentinel)
                push_row(&[], data, offsets);
            }
            2..=7 => {
                // Short repeated codes
                push_row(short_codes[rng.gen_range(short_codes.len())], data, offsets);
            }
            8..=13 => {
                // Medium JSON/text payload
                let s = format!(
                    "{{\"item\":{},\"tag\":\"warehouse-item-{}\",\"ok\":true}}",
                    i,
                    i % 37
                );
                push_row(s.as_bytes(), data, offsets);
            }
            14..=17 => {
                // Random binary payload (64..256 bytes, includes 0x00 and 0xFF)
                let len = 64 + rng.gen_range(193);
                blob.clear();
                for _ in 0..len {
                    blob.push((rng.next_u64() & 0xFF) as u8);
                }
                if len >= 4 {
                    blob[0] = 0x00;
                    blob[len - 1] = 0xFF;
                }
                push_row(&blob, data, offsets);
            }
            18 => {
                // Large 2KB-4KB semi-structured text blob
                blob.clear();
                let reps = 30 + rng.gen_range(30);
                for k in 0..reps {
                    blob.extend_from_slice(
                        format!(
                            "record[{k}]=value_{:04x};status=ACTIVE;region=us-east-1;\n",
                            (i + k) & 0xFFFF
                        )
                        .as_bytes(),
                    );
                }
                push_row(&blob, data, offsets);
            }
            _ => {
                // High-entropy hex token
                let h = format!("{:016x}{:016x}", rng.next_u64(), rng.next_u64());
                push_row(h.as_bytes(), data, offsets);
            }
        }
        i += 1;
    }
}
