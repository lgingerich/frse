//! Criterion microbenchmark suite for FRSE bulk decode, slice/batch decode, view decode,
//! and compressed scan on long repetitive strings (100B-2KB OTel/JSON log `Body` workloads).

use std::fmt::Write as _;
use std::hint::black_box;
use std::sync::OnceLock;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use frse::{FrseBuf, FrseCodec};

const TARGET_BYTES: usize = 2 * 1024 * 1024;
const BATCH_ROWS: u32 = 1024;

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

struct DecodeFixture {
    name: &'static str,
    buf: FrseBuf,
    raw_bytes: usize,
    contains_needle: Vec<u8>,
    like_pattern: Vec<u8>,
}

fn build_fixture(
    name: &'static str,
    rows: &[Vec<u8>],
    contains_needle: &[u8],
    like_pattern: &[u8],
) -> DecodeFixture {
    let slices: Vec<&[u8]> = rows.iter().map(Vec::as_slice).collect();
    let raw_bytes: usize = slices.iter().map(|r| r.len()).sum();
    let buf = FrseCodec::default()
        .encode(&slices)
        .expect("fixture encode should succeed");
    let page = buf.as_page();
    let avg_len = raw_bytes / rows.len().max(1);
    let ratio = raw_bytes as f64 / buf.compressed_bytes().max(1) as f64;
    eprintln!(
        "[decode-fixture] {name}: rows={} avg_len={}B raw={}KiB comp={}KiB ratio={ratio:.2}x anchor={:?} residual={:?}",
        rows.len(),
        avg_len,
        raw_bytes / 1024,
        buf.compressed_bytes() / 1024,
        page.anchor_mode(),
        page.residual_mode(),
    );
    DecodeFixture {
        name,
        buf,
        raw_bytes,
        contains_needle: contains_needle.to_vec(),
        like_pattern: like_pattern.to_vec(),
    }
}

/// ~160B structured JSON log lines with a shared `const_prefix` (`{"ts":"2026-12-20T10:`).
fn gen_otel_json_160b_cp() -> DecodeFixture {
    let mut rng = Rng::new(0x1010);
    let methods = ["GET", "POST", "PUT", "DELETE", "PATCH"];
    let paths = [
        "/api/v2/orders/checkout",
        "/api/v2/users/profile",
        "/api/v2/products/search",
        "/api/v2/payments/authorize",
        "/internal/v1/healthcheck",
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
        let req = rng.next_u64();
        let line = format!(
            "{{\"ts\":\"2026-12-20T10:{:02}:{:02}.{:03}Z\",\"method\":\"{m}\",\"path\":\"{p}/{idx}\",\"status\":{st},\"latency_ms\":{lat},\"req\":\"{req:016x}\"}}",
            (idx / 60000) % 60,
            (idx / 1000) % 60,
            idx % 1000
        );
        bytes += line.len();
        rows.push(line.into_bytes());
        idx += 1;
    }
    build_fixture(
        "otel_json_160b_cp",
        &rows,
        b"\"status\":503",
        b"%\"method\":\"POST\"%\"status\":50_%}",
    )
}

/// ~480B OTel log `Body` lines with varied leading prefixes (no single `const_prefix`),
/// repeated JSON/HTTP keys, trace/span IDs, and realistic message bodies.
fn gen_otel_body_500b() -> DecodeFixture {
    let mut rng = Rng::new(0x2020);
    let prefixes = [
        "level=INFO  service=checkout-api  cluster=us-east-1-prod ",
        "level=WARN  service=payment-core  cluster=us-west-2-prod ",
        "level=ERROR service=inventory-svc cluster=eu-central-1-prod ",
        "level=INFO  service=search-router cluster=ap-northeast-1-prod ",
    ];
    let routes = [
        "POST /v2/orders/submit HTTP/2",
        "GET /v2/catalog/items/search?q=widget&limit=50 HTTP/2",
        "PUT /v2/cart/session/update HTTP/2",
        "POST /v2/payments/stripe/webhook HTTP/1.1",
        "GET /v2/users/preferences/notifications HTTP/2",
    ];
    let agents = [
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/126.0.0.0",
        "okhttp/4.12.0 Android/14 Build/UP1A.231005.007",
        "grpc-go/1.64.0 envoy-proxy/1.30.2 mesh-sidecar",
        "python-requests/2.32.3 CPython/3.12.4 Linux/6.8.0",
    ];
    let outcomes = [
        "upstream response committed cleanly after primary write quorum",
        "cache miss on hot shard; fetched from read replica and refreshed ttl=300s",
        "downstream timeout exceeded soft budget; retried on secondary availability zone",
        "rate limiter token bucket replenished; request admitted with priority=normal",
    ];
    let mut rows = Vec::new();
    let mut bytes = 0usize;
    let mut idx = 0u64;
    while bytes < TARGET_BYTES {
        let pfx = prefixes[rng.gen_range(prefixes.len())];
        let route = routes[rng.gen_range(routes.len())];
        let ua = agents[rng.gen_range(agents.len())];
        let msg = outcomes[rng.gen_range(outcomes.len())];
        let trace_hi = rng.next_u64();
        let trace_lo = rng.next_u64();
        let span = rng.next_u64();
        let dur_us = 250 + rng.gen_range(450_000);
        let resp_bytes = 128 + rng.gen_range(65536);
        let status = if idx.is_multiple_of(97) { 503 } else { 200 };
        let line = format!(
            "{pfx}trace_id={trace_hi:016x}{trace_lo:016x} span_id={span:016x} \
             request=\"{route}\" status={status} duration_us={dur_us} bytes={resp_bytes} \
             peer=\"10.{}.{}.{}:{}\" user_agent=\"{ua}\" msg=\"{msg}\" seq={idx}",
            rng.gen_range(255),
            rng.gen_range(255),
            rng.gen_range(255),
            10000 + rng.gen_range(50000),
        );
        bytes += line.len();
        rows.push(line.into_bytes());
        idx += 1;
    }
    build_fixture(
        "otel_body_500b",
        &rows,
        b"status=503",
        b"%payment-core%status=503%",
    )
}

/// ~1.6KB structured JSON log `Body` documents (nested items/tags, typical SearchBench / JSONBench).
fn gen_otel_json_1600b() -> DecodeFixture {
    let mut rng = Rng::new(0x3030);
    let tenants = [
        "acme-corp-prod",
        "globex-retail-eu",
        "initech-fin-us",
        "umbrella-bio-ap",
    ];
    let mut rows = Vec::new();
    let mut bytes = 0usize;
    let mut idx = 0u64;
    while bytes < TARGET_BYTES {
        let tenant = tenants[rng.gen_range(tenants.len())];
        let mut doc = String::with_capacity(2048);
        let _ = write!(
            doc,
            "{{\"event_id\":\"evt-{idx:08}\",\"tenant\":\"{tenant}\",\"trace\":\"{:016x}\",\"items\":[",
            rng.next_u64()
        );
        for j in 0..16 {
            if j > 0 {
                doc.push(',');
            }
            let sku = rng.gen_range(9999);
            let qty = rng.gen_range(20) + 1;
            let price = 100 + rng.gen_range(9900);
            let _ = write!(
                doc,
                "{{\"sku\":\"SKU-{sku:04}\",\"name\":\"Standard Industrial Widget\",\"qty\":{qty},\"cents\":{price},\"currency\":\"USD\"}}"
            );
        }
        doc.push_str("],\"status\":\"CONFIRMED\"}");
        bytes += doc.len();
        rows.push(doc.into_bytes());
        idx += 1;
    }
    build_fixture(
        "otel_json_1600b",
        &rows,
        b"SKU-0420",
        b"%globex-retail%SKU-042_%CONFIRMED%",
    )
}

/// ~480B timestamp-sorted OTel log `Body` lines (exercises `Delta16`).
fn gen_otel_body_500b_sorted() -> DecodeFixture {
    let mut rng = Rng::new(0x4040);
    let services = [
        "checkout-api",
        "payment-core",
        "inventory-svc",
        "search-router",
    ];
    let routes = [
        "POST /v2/orders/submit HTTP/2",
        "GET /v2/catalog/items/search?q=widget&limit=50 HTTP/2",
        "PUT /v2/cart/session/update HTTP/2",
        "POST /v2/payments/stripe/webhook HTTP/1.1",
    ];
    let outcomes = [
        "upstream response committed cleanly after primary write quorum",
        "cache miss on hot shard; fetched from read replica and refreshed ttl=300s",
        "downstream timeout exceeded soft budget; retried on secondary availability zone",
        "rate limiter token bucket replenished; request admitted with priority=normal",
    ];
    let mut rows = Vec::new();
    let mut bytes = 0usize;
    let mut idx = 0u64;
    while bytes < TARGET_BYTES {
        let svc = services[rng.gen_range(services.len())];
        let route = routes[rng.gen_range(routes.len())];
        let msg = outcomes[rng.gen_range(outcomes.len())];
        let trace_hi = rng.next_u64();
        let span = rng.next_u64();
        let dur_us = 250 + rng.gen_range(450_000);
        let status = if idx.is_multiple_of(97) { 503 } else { 200 };
        let line = format!(
            "2026-12-20T{:02}:{:02}:{:02}.{:03}Z service={svc} env=prod region=us-east-1 \
             trace_id={trace_hi:016x} span_id={span:016x} request=\"{route}\" status={status} \
             duration_us={dur_us} msg=\"{msg}\" host=\"ip-10-0-{}-{}.ec2.internal\" seq={idx}",
            (idx / 3_600_000) % 24,
            (idx / 60_000) % 60,
            (idx / 1000) % 60,
            idx % 1000,
            rng.gen_range(255),
            rng.gen_range(255),
        );
        bytes += line.len();
        rows.push(line.into_bytes());
        idx += 1;
    }
    rows.sort_unstable();
    build_fixture(
        "otel_body_500b_sorted",
        &rows,
        b"status=503",
        b"%payment-core%status=503%",
    )
}

/// ~2.4KB structured JSON log `Body` documents with 24 repeated items (exercises `RowLz`).
fn gen_row_lz_2400b() -> DecodeFixture {
    let mut rng = Rng::new(0x5050);
    let mut rows = Vec::new();
    let mut bytes = 0usize;
    let mut idx = 0u64;
    while bytes < TARGET_BYTES {
        let mut doc = String::with_capacity(2600);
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
        "row_lz_2400b",
        &rows,
        b"SKU-0420",
        b"%acme-corp%SKU-042_%CONFIRMED%",
    )
}

/// ~180B sorted structured URLs/paths (exercises `Delta16 + Symbol`).
fn gen_delta16_long() -> DecodeFixture {
    let mut rng = Rng::new(0x6060);
    let domains = [
        "api.service-01.prod.us-east-1.example.com",
        "api.service-02.prod.us-west-2.example.com",
        "cdn.service-03.prod.eu-central-1.example.com",
        "shop.service-04.prod.ap-northeast-1.example.com",
    ];
    let sections = [
        "orders/checkout/v2/confirm",
        "products/catalog/v2/details",
        "accounts/billing/v2/invoices",
        "shipments/tracking/v2/events",
    ];
    let mut rows = Vec::new();
    let mut bytes = 0usize;
    let mut idx = 0u64;
    while bytes < TARGET_BYTES {
        let d = domains[rng.gen_range(domains.len())];
        let s = sections[rng.gen_range(sections.len())];
        let id = rng.next_u64() & 0x00FF_FFFF;
        let tok = rng.next_u64() & 0xFFFF_FFFF;
        let url = format!(
            "https://{d}/{s}/{id:06x}/item-{idx:06}?lang=en&region=us&trace={tok:08x}&source=web_checkout_v2"
        );
        bytes += url.len();
        rows.push(url.into_bytes());
        idx += 1;
    }
    rows.sort_unstable();
    build_fixture(
        "delta16_long",
        &rows,
        b"tracking/v2/events",
        b"%service-0_%tracking%trace=%",
    )
}

fn all_fixtures() -> &'static [DecodeFixture] {
    static FIXTURES: OnceLock<Vec<DecodeFixture>> = OnceLock::new();
    FIXTURES.get_or_init(|| {
        vec![
            gen_otel_json_160b_cp(),
            gen_otel_body_500b(),
            gen_otel_json_1600b(),
            gen_otel_body_500b_sorted(),
            gen_row_lz_2400b(),
            gen_delta16_long(),
        ]
    })
}

fn bench_decode_all(c: &mut Criterion) {
    let fixtures = all_fixtures();
    let mut out = Vec::new();
    let mut offs = Vec::new();
    let mut group = c.benchmark_group("decode_all");
    for f in fixtures {
        group.throughput(Throughput::Bytes(f.raw_bytes as u64));
        group.bench_function(f.name, |b| {
            let page = f.buf.as_page();
            b.iter(|| {
                page.decode().all(&mut out, &mut offs);
                black_box(out.len())
            });
        });
    }
    group.finish();
}

fn bench_decode_all_views(c: &mut Criterion) {
    let fixtures = all_fixtures();
    let mut views = Vec::new();
    let mut data = Vec::new();
    let mut group = c.benchmark_group("decode_all_views");
    for f in fixtures {
        group.throughput(Throughput::Bytes(f.raw_bytes as u64));
        group.bench_function(f.name, |b| {
            let page = f.buf.as_page();
            b.iter(|| {
                let _ = page.decode().all_views(0, &mut data, &mut views);
                black_box((views.len(), data.len()))
            });
        });
    }
    group.finish();
}

fn bench_decode_range_1024(c: &mut Criterion) {
    let fixtures = all_fixtures();
    let mut out = Vec::new();
    let mut offs = Vec::new();
    let mut group = c.benchmark_group("decode_range_1024");
    for f in fixtures {
        group.throughput(Throughput::Bytes(f.raw_bytes as u64));
        group.bench_function(f.name, |b| {
            let page = f.buf.as_page();
            let n = page.row_count();
            b.iter(|| {
                let mut total = 0usize;
                let mut start = 0u32;
                while start < n {
                    let end = (start + BATCH_ROWS).min(n);
                    page.decode()
                        .range(start..end, &mut out, &mut offs)
                        .expect("range");
                    total += out.len();
                    start = end;
                }
                black_box(total)
            });
        });
    }
    group.finish();
}

fn bench_decode_range_views_1024(c: &mut Criterion) {
    let fixtures = all_fixtures();
    let mut views = Vec::new();
    let mut data = Vec::new();
    let mut group = c.benchmark_group("decode_range_views_1024");
    for f in fixtures {
        group.throughput(Throughput::Bytes(f.raw_bytes as u64));
        group.bench_function(f.name, |b| {
            let page = f.buf.as_page();
            let n = page.row_count();
            b.iter(|| {
                let mut total = 0usize;
                let mut start = 0u32;
                while start < n {
                    let end = (start + BATCH_ROWS).min(n);
                    let _ = page
                        .decode()
                        .range_views(start..end, 0, &mut data, &mut views)
                        .expect("range_views");
                    total += data.len();
                    start = end;
                }
                black_box(total)
            });
        });
    }
    group.finish();
}

fn bench_scan_long(c: &mut Criterion) {
    let fixtures = all_fixtures();
    let mut mask = Vec::new();
    let mut group = c.benchmark_group("scan_contains");
    for f in fixtures {
        group.throughput(Throughput::Bytes(f.raw_bytes as u64));
        group.bench_function(f.name, |b| {
            let page = f.buf.as_page();
            b.iter(|| {
                page.filter()
                    .contains(black_box(&f.contains_needle), &mut mask)
                    .expect("contains");
                black_box(mask.len())
            });
        });
    }
    group.finish();

    let mut like_group = c.benchmark_group("scan_like");
    for f in fixtures {
        like_group.throughput(Throughput::Bytes(f.raw_bytes as u64));
        like_group.bench_function(f.name, |b| {
            let page = f.buf.as_page();
            b.iter(|| {
                page.filter()
                    .like(black_box(&f.like_pattern), &mut mask)
                    .expect("like");
                black_box(mask.len())
            });
        });
    }
    like_group.finish();
}

criterion_group!(
    benches,
    bench_decode_all,
    bench_decode_all_views,
    bench_decode_range_1024,
    bench_decode_range_views_1024,
    bench_scan_long
);
criterion_main!(benches);
