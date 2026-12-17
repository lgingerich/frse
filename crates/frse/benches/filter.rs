//! Criterion microbenchmark suite for FRSE compressed-domain filtering and pruning.
//!
//! Run via `cargo xtask bench` or `cargo xtask profile --entry <GROUP> --workload <WORKLOAD>`.

use std::fmt::Write as _;
use std::hint::black_box;
use std::ops::Bound;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use frse::{EncodeInput, FrseBuf, FrseCodec};

const TARGET_BYTES: usize = 1024 * 1024;

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, bound: usize) -> usize {
        usize::try_from(self.next_u64() % (bound as u64)).expect("bound fits usize")
    }
}

struct LayoutFixture {
    name: &'static str,
    buf: FrseBuf,
    raw_bytes: usize,
    eq_needle: Vec<u8>,
    in_small: Vec<Vec<u8>>,
    in_large: Vec<Vec<u8>>,
    lt_bound: Vec<u8>,
    between_lo: Vec<u8>,
    between_hi: Vec<u8>,
    prefix: Vec<u8>,
    suffix: Vec<u8>,
    contains_short: Vec<u8>,
    contains_long: Vec<u8>,
    like_simple: Vec<u8>,
    like_complex: Vec<u8>,
}

struct Probes<'a> {
    prefix: &'a [u8],
    suffix: &'a [u8],
    contains_short: &'a [u8],
    contains_long: &'a [u8],
    like_simple: &'a [u8],
    like_complex: &'a [u8],
}

fn build_fixture(name: &'static str, rows: &[Vec<u8>], probes: Probes<'_>) -> LayoutFixture {
    let slices: Vec<&[u8]> = rows.iter().map(Vec::as_slice).collect();
    let raw_bytes: usize = slices.iter().map(|r| r.len()).sum();
    let buf = FrseCodec::default()
        .encode(&slices)
        .expect("fixture encode should succeed");

    let mut sorted: Vec<&[u8]> = slices.clone();
    sorted.sort_unstable();
    let n = sorted.len();
    let eq_needle = slices[n / 2].to_vec();
    let lt_bound = sorted[n / 10].to_vec();
    let between_lo = sorted[n / 4].to_vec();
    let between_hi = sorted[(n * 3) / 10].to_vec();

    let in_small = (0..4)
        .map(|i| slices[(i * (n / 5)).min(n - 1)].to_vec())
        .collect();
    let in_large = (0..32)
        .map(|i| slices[(i * (n / 33)).min(n - 1)].to_vec())
        .collect();

    LayoutFixture {
        name,
        buf,
        raw_bytes,
        eq_needle,
        in_small,
        in_large,
        lt_bound,
        between_lo,
        between_hi,
        prefix: probes.prefix.to_vec(),
        suffix: probes.suffix.to_vec(),
        contains_short: probes.contains_short.to_vec(),
        contains_long: probes.contains_long.to_vec(),
        like_simple: probes.like_simple.to_vec(),
        like_complex: probes.like_complex.to_vec(),
    }
}

fn gen_whole_dict() -> LayoutFixture {
    let mut rng = Rng::new(0x1001);
    let regions = ["us-east-1", "us-west-2", "eu-central-1", "ap-northeast-1"];
    let services = [
        "checkout",
        "payments",
        "inventory",
        "search",
        "catalog",
        "shipping",
        "auth",
        "billing",
    ];
    let envs = ["prod", "staging", "canary", "dev"];
    let mut vocab = Vec::with_capacity(128);
    for r in regions {
        for s in services {
            for e in envs {
                vocab.push(format!("{r}/{s}/{e}").into_bytes());
            }
        }
    }
    let mut rows = Vec::new();
    let mut bytes = 0usize;
    while bytes < TARGET_BYTES {
        let v = &vocab[rng.gen_range(vocab.len())];
        bytes += v.len();
        rows.push(v.clone());
    }
    build_fixture(
        "whole_dict",
        &rows,
        Probes {
            prefix: b"us-west-2/",
            suffix: b"/prod",
            contains_short: b"payments",
            contains_long: b"us-west-2/payments/pr",
            like_simple: b"us-west-2/%/prod",
            like_complex: b"%west%pay%pr_d",
        },
    )
}

fn gen_direct_symbol() -> LayoutFixture {
    let mut rng = Rng::new(0x2002);
    let methods = ["GET", "POST", "PUT", "DELETE", "PATCH"];
    let paths = [
        "/api/v2/orders",
        "/api/v2/users",
        "/api/v2/products",
        "/api/v2/checkout",
        "/api/v2/search",
    ];
    let statuses = [200u16, 201, 204, 400, 404, 500, 503];
    let mut rows = Vec::new();
    let mut bytes = 0usize;
    let mut idx = 0u64;
    while bytes < TARGET_BYTES {
        let m = methods[rng.gen_range(methods.len())];
        let p = paths[rng.gen_range(paths.len())];
        let st = statuses[rng.gen_range(statuses.len())];
        let lat = rng.gen_range(2500);
        let req = rng.next_u64() & 0xFFFF_FFFF;
        let line = format!(
            "{{\"ts\":\"2026-04-12T10:{:02}:{:02}Z\",\"method\":\"{m}\",\"path\":\"{p}/{idx}\",\"status\":{st},\"latency_ms\":{lat},\"req\":\"{req:08x}\"}}",
            (idx / 60) % 60,
            idx % 60
        );
        bytes += line.len();
        rows.push(line.into_bytes());
        idx += 1;
    }
    build_fixture(
        "direct_symbol",
        &rows,
        Probes {
            prefix: b"{\"ts\":\"2026-04-12T10:05",
            suffix: b"\"status\":500",
            contains_short: b"\"status\":500",
            contains_long: b"\"path\":\"/api/v2/checkout/",
            like_simple: b"{\"ts\":\"2026-04-12T10:%}",
            like_complex: b"%\"method\":\"POST\"%\"status\":50_%}",
        },
    )
}

fn gen_delta16_symbol() -> LayoutFixture {
    let mut rng = Rng::new(0x3003);
    let domains = [
        "api.service-01.example.com",
        "api.service-02.example.com",
        "cdn.service-03.example.com",
        "shop.service-04.example.com",
    ];
    let sections = ["orders", "products", "accounts", "invoices", "shipments"];
    let mut rows = Vec::new();
    let mut bytes = 0usize;
    let mut idx = 0u64;
    while bytes < TARGET_BYTES {
        let d = domains[rng.gen_range(domains.len())];
        let s = sections[rng.gen_range(sections.len())];
        let id = rng.next_u64() & 0x00FF_FFFF;
        let url = format!("https://{d}/v2/{s}/{id:06x}/item-{idx:05}?lang=en");
        bytes += url.len();
        rows.push(url.into_bytes());
        idx += 1;
    }
    rows.sort_unstable();
    build_fixture(
        "delta16_symbol",
        &rows,
        Probes {
            prefix: b"https://api.service-02.example.com/v2/orders/",
            suffix: b"?lang=en",
            contains_short: b"/v2/orders/",
            contains_long: b"service-02.example.com/v2/orders/",
            like_simple: b"https://api.service-02%lang=en",
            like_complex: b"%service-0_%orders%item-%",
        },
    )
}

fn gen_radix_nibble16() -> LayoutFixture {
    let mut rng = Rng::new(0x4004);
    let mut rows = Vec::new();
    let mut bytes = 0usize;
    while bytes < TARGET_BYTES {
        let a = rng.next_u64();
        let b = rng.next_u64();
        let s = format!("{a:016x}{b:016x}");
        bytes += s.len();
        rows.push(s.into_bytes());
    }
    build_fixture(
        "radix_nibble16",
        &rows,
        Probes {
            prefix: b"dead",
            suffix: b"beef",
            contains_short: b"deadbeef",
            contains_long: b"0123456789abcdef0123",
            like_simple: b"a%f",
            like_complex: b"%de_d%ef%",
        },
    )
}

fn gen_radix_skeleton() -> LayoutFixture {
    let mut rng = Rng::new(0x5005);
    let mut rows = Vec::new();
    let mut bytes = 0usize;
    while bytes < TARGET_BYTES {
        let a = rng.next_u64();
        let b = rng.next_u64();
        let s = format!(
            "{:08x}-{:04x}-{:04x}-{:04x}-{:012x}",
            (a >> 32) as u32,
            ((a >> 16) & 0xFFFF) as u16,
            (a & 0xFFFF) as u16,
            ((b >> 48) & 0xFFFF) as u16,
            b & 0xFFFF_FFFF_FFFF
        );
        bytes += s.len();
        rows.push(s.into_bytes());
    }
    build_fixture(
        "radix_skeleton",
        &rows,
        Probes {
            prefix: b"dead",
            suffix: b"beef",
            contains_short: b"-4a1b-",
            contains_long: b"-1234-5678-9abc-def0",
            like_simple: b"a%f",
            like_complex: b"%-%-%-a_c-%",
        },
    )
}

fn gen_radix_radix64() -> LayoutFixture {
    const B64: &[u8; 64] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_";
    let mut rng = Rng::new(0x6006);
    let mut rows = Vec::new();
    let mut bytes = 0usize;
    while bytes < TARGET_BYTES {
        let mut row = Vec::with_capacity(24);
        for _ in 0..4 {
            let mut w = rng.next_u64();
            for _ in 0..6 {
                row.push(B64[(w & 63) as usize]);
                w >>= 6;
            }
        }
        bytes += row.len();
        rows.push(row);
    }
    build_fixture(
        "radix_radix64",
        &rows,
        Probes {
            prefix: b"AbC",
            suffix: b"xYz",
            contains_short: b"AbCdEf",
            contains_long: b"0123456789ABCDEFghij",
            like_simple: b"A%z",
            like_complex: b"%Ab_d%Yz%",
        },
    )
}

fn gen_radix_multi_prefix() -> LayoutFixture {
    const PREFIXES: [&str; 8] = [
        "usr_", "ord_", "txn_", "ses_", "inv_", "shp_", "pay_", "evt_",
    ];
    let mut rng = Rng::new(0x7007);
    let mut rows = Vec::new();
    let mut bytes = 0usize;
    while bytes < TARGET_BYTES {
        let p = PREFIXES[rng.gen_range(PREFIXES.len())];
        let a = rng.next_u64();
        let b = rng.next_u64();
        let s = format!("{p}{a:016x}{b:016x}");
        bytes += s.len();
        rows.push(s.into_bytes());
    }
    build_fixture(
        "radix_multi_prefix",
        &rows,
        Probes {
            prefix: b"ord_a",
            suffix: b"beef",
            contains_short: b"deadbeef",
            contains_long: b"ord_0123456789abcdef",
            like_simple: b"ord_%ef",
            like_complex: b"ord_%de_d%f",
        },
    )
}

fn gen_row_lz() -> LayoutFixture {
    let mut rng = Rng::new(0x8008);
    let mut rows = Vec::new();
    let mut bytes = 0usize;
    let mut idx = 0u64;
    while bytes < TARGET_BYTES {
        let mut doc = String::with_capacity(2048);
        let _ = write!(
            doc,
            "{{\"document_id\":\"doc-{idx:06}\",\"tenant\":\"acme-corp-prod\",\"items\":["
        );
        for j in 0..24 {
            if j > 0 {
                doc.push(',');
            }
            let sku = rng.gen_range(9999);
            let qty = rng.gen_range(20) + 1;
            let _ = write!(
                doc,
                "{{\"sku\":\"SKU-{sku:04}\",\"name\":\"Standard Industrial Widget\",\"qty\":{qty},\"currency\":\"USD\"}}"
            );
        }
        doc.push_str("],\"status\":\"CONFIRMED\"}");
        bytes += doc.len();
        rows.push(doc.into_bytes());
        idx += 1;
    }
    build_fixture(
        "row_lz",
        &rows,
        Probes {
            prefix: b"{\"document_id\":\"doc-0001",
            suffix: b"\"status\":\"CONFIRMED\"}",
            contains_short: b"SKU-0420",
            contains_long: b"\"name\":\"Standard Industrial Widget\"",
            like_simple: b"{\"document_id\":\"doc-%CONFIRMED\"}",
            like_complex: b"%acme-corp%SKU-042_%CONFIRMED%",
        },
    )
}

fn gen_raw() -> LayoutFixture {
    let mut rng = Rng::new(0x9009);
    let mut rows = Vec::new();
    let mut bytes = 0usize;
    while bytes < TARGET_BYTES {
        let mut row = Vec::with_capacity(48);
        for _ in 0..6 {
            row.extend_from_slice(&rng.next_u64().to_le_bytes());
        }
        bytes += row.len();
        rows.push(row);
    }
    let sample = rows[rows.len() / 2].clone();
    build_fixture(
        "raw",
        &rows,
        Probes {
            prefix: &sample[..4],
            suffix: &sample[44..],
            contains_short: &sample[8..16],
            contains_long: &sample[8..28],
            like_simple: b"a%z",
            like_complex: b"%a_b%c%",
        },
    )
}

fn all_fixtures() -> Vec<LayoutFixture> {
    vec![
        gen_whole_dict(),
        gen_direct_symbol(),
        gen_delta16_symbol(),
        gen_radix_nibble16(),
        gen_radix_skeleton(),
        gen_radix_radix64(),
        gen_radix_multi_prefix(),
        gen_row_lz(),
        gen_raw(),
    ]
}

fn bench_layouts(
    c: &mut Criterion,
    group_name: &str,
    fixtures: &[LayoutFixture],
    mut run: impl FnMut(&LayoutFixture, &mut Vec<u64>),
) {
    let mut out = Vec::new();
    let mut group = c.benchmark_group(group_name);
    for f in fixtures {
        group.throughput(Throughput::Bytes(f.raw_bytes as u64));
        group.bench_function(f.name, |b| {
            b.iter(|| {
                run(f, &mut out);
                black_box(out.len())
            });
        });
    }
    group.finish();
}

fn bench_eq(c: &mut Criterion) {
    let fixtures = all_fixtures();
    bench_layouts(c, "eq", &fixtures, |f, out| {
        f.buf
            .as_page()
            .filter()
            .eq(black_box(&f.eq_needle), out)
            .expect("filter eq");
    });
    bench_layouts(c, "eq_ci", &fixtures, |f, out| {
        f.buf
            .as_page()
            .filter()
            .ignore_ascii_case()
            .eq(black_box(&f.eq_needle), out)
            .expect("filter eq ci");
    });
    bench_layouts(c, "ne", &fixtures, |f, out| {
        f.buf
            .as_page()
            .filter()
            .ne(black_box(&f.eq_needle), out)
            .expect("filter ne");
    });
}

fn bench_in(c: &mut Criterion) {
    let fixtures = all_fixtures();
    bench_layouts(c, "in_small", &fixtures, |f, out| {
        let needles: Vec<&[u8]> = f.in_small.iter().map(Vec::as_slice).collect();
        f.buf
            .as_page()
            .filter()
            .in_values(black_box(&needles), out)
            .expect("filter in_small");
    });
    bench_layouts(c, "in_large", &fixtures, |f, out| {
        let needles: Vec<&[u8]> = f.in_large.iter().map(Vec::as_slice).collect();
        f.buf
            .as_page()
            .filter()
            .in_values(black_box(&needles), out)
            .expect("filter in_large");
    });
}

fn bench_range(c: &mut Criterion) {
    let fixtures = all_fixtures();
    bench_layouts(c, "range_lt", &fixtures, |f, out| {
        f.buf
            .as_page()
            .filter()
            .lt(black_box(&f.lt_bound), out)
            .expect("filter lt");
    });
    bench_layouts(c, "range_between", &fixtures, |f, out| {
        f.buf
            .as_page()
            .filter()
            .between(
                Bound::Included(black_box(&f.between_lo)),
                Bound::Included(black_box(&f.between_hi)),
                out,
            )
            .expect("filter between");
    });
}

fn bench_prefix_suffix(c: &mut Criterion) {
    let fixtures = all_fixtures();
    bench_layouts(c, "starts_with", &fixtures, |f, out| {
        f.buf
            .as_page()
            .filter()
            .starts_with(black_box(&f.prefix), out)
            .expect("filter starts_with");
    });
    bench_layouts(c, "ends_with", &fixtures, |f, out| {
        f.buf
            .as_page()
            .filter()
            .ends_with(black_box(&f.suffix), out)
            .expect("filter ends_with");
    });
}

fn bench_contains_like(c: &mut Criterion) {
    let fixtures = all_fixtures();
    bench_layouts(c, "contains_short", &fixtures, |f, out| {
        f.buf
            .as_page()
            .filter()
            .contains(black_box(&f.contains_short), out)
            .expect("filter contains_short");
    });
    bench_layouts(c, "contains_long", &fixtures, |f, out| {
        f.buf
            .as_page()
            .filter()
            .contains(black_box(&f.contains_long), out)
            .expect("filter contains_long");
    });
    bench_layouts(c, "like_simple", &fixtures, |f, out| {
        f.buf
            .as_page()
            .filter()
            .like(black_box(&f.like_simple), out)
            .expect("filter like_simple");
    });
    bench_layouts(c, "like_complex", &fixtures, |f, out| {
        f.buf
            .as_page()
            .filter()
            .like(black_box(&f.like_complex), out)
            .expect("filter like_complex");
    });
}

fn gen_nullable_page() -> (FrseBuf, usize) {
    let mut rng = Rng::new(0xA00A);
    let mut null_rows = Vec::with_capacity(8192);
    let mut validity = vec![0u8; 8192usize.div_ceil(8)];
    let mut raw_null_bytes = 0usize;
    for i in 0..8192usize {
        if i % 2 == 0 {
            validity[i / 8] |= 1u8 << (i % 8);
            let s = format!("row-value-{:08x}", rng.next_u64() & 0xFFFF_FFFF);
            raw_null_bytes += s.len();
            null_rows.push(s.into_bytes());
        } else {
            null_rows.push(Vec::new());
        }
    }
    let null_slices: Vec<&[u8]> = null_rows.iter().map(Vec::as_slice).collect();
    let null_buf = FrseCodec::default()
        .encode_with(EncodeInput::slices(&null_slices).with_validity(&validity))
        .expect("nullable encode");
    (null_buf, raw_null_bytes)
}

fn bench_scope(c: &mut Criterion) {
    let f = gen_direct_symbol();
    let page = f.buf.as_page();
    let n = page.row_count() as usize;
    let words = n.div_ceil(64);
    let mut out = Vec::new();

    let mut mask_1pct = vec![0u64; words];
    for i in (0..n).step_by(100) {
        mask_1pct[i / 64] |= 1u64 << (i % 64);
    }
    let mask_50pct = vec![0x5555_5555_5555_5555u64; words];
    let (null_buf, raw_null_bytes) = gen_nullable_page();
    let null_page = null_buf.as_page();

    let mut group = c.benchmark_group("scope");
    group.throughput(Throughput::Bytes(f.raw_bytes as u64));
    group.bench_function("selection_mask_1pct_contains", |b| {
        b.iter(|| {
            page.filter()
                .with_selection_mask(black_box(&mask_1pct))
                .contains(black_box(&f.contains_short), &mut out)
                .expect("masked contains 1%");
            black_box(out.len())
        });
    });
    group.bench_function("selection_mask_50pct_contains", |b| {
        b.iter(|| {
            page.filter()
                .with_selection_mask(black_box(&mask_50pct))
                .contains(black_box(&f.contains_short), &mut out)
                .expect("masked contains 50%");
            black_box(out.len())
        });
    });
    group.bench_function("row_range_unaligned_eq", |b| {
        let range = 13..(page.row_count() - 17);
        b.iter(|| {
            page.filter()
                .with_row_range(range.clone())
                .eq(black_box(&f.eq_needle), &mut out)
                .expect("range eq");
            black_box(out.len())
        });
    });
    group.throughput(Throughput::Bytes(raw_null_bytes as u64));
    group.bench_function("is_null_50pct", |b| {
        b.iter(|| {
            null_page.filter().is_null(&mut out).expect("is_null");
            black_box(out.len())
        });
    });
    group.bench_function("is_not_null_50pct", |b| {
        b.iter(|| {
            null_page
                .filter()
                .is_not_null(&mut out)
                .expect("is_not_null");
            black_box(out.len())
        });
    });
    group.finish();
}

fn bench_prune(c: &mut Criterion) {
    let f = gen_direct_symbol();
    let page = f.buf.as_page();
    let wd = gen_whole_dict();
    let wd_page = wd.buf.as_page();
    let mut group = c.benchmark_group("prune");
    group.bench_function("whole_dict_might_contain_hit", |b| {
        b.iter(|| black_box(wd_page.prune().might_contain(black_box(&wd.eq_needle))));
    });
    group.bench_function("whole_dict_might_contain_miss", |b| {
        b.iter(|| black_box(wd_page.prune().might_contain(black_box(b"zzz-missing-key"))));
    });
    group.bench_function("whole_dict_might_contain_range", |b| {
        b.iter(|| {
            black_box(wd_page.prune().might_contain_range(
                Bound::Included(black_box(&wd.between_lo)),
                Bound::Included(black_box(&wd.between_hi)),
            ))
        });
    });
    group.bench_function("direct_symbol_might_contain", |b| {
        b.iter(|| black_box(page.prune().might_contain(black_box(&f.eq_needle))));
    });
    group.bench_function("direct_symbol_might_contain_like", |b| {
        b.iter(|| black_box(page.prune().might_contain_like(black_box(&f.like_complex))));
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_eq,
    bench_in,
    bench_range,
    bench_prefix_suffix,
    bench_contains_like,
    bench_scope,
    bench_prune
);
criterion_main!(benches);
