#!/usr/bin/env python3
"""Fetch and build the Parquet-native FRSE analytical string corpus (.datasets/corpus/).

Key properties:
- Standard single-column Zstd Parquet (`col: VARCHAR`, nullable): preserves exact NULL validity
  bitmaps, empty strings `""` vs NULL, multiline text (`\\n`, `\\r`), and arbitrary UTF-8.
- Strict workbook/source-level Dev vs Held-Out split (zero leakage from `real92` into `heldout/`):
    * `dev/`:
        - 15 Public BI workbooks (including `HashTags` and `IGlocations2` from `real92`)
        - ClickBench `hits.parquet` (all non-empty string columns, with NULLs + Cyrillic)
        - GHArchive `2025-01-15-12.json.gz` (real JSON/SHA-1/ISO-timestamp/URL/email telemetry)
        - StackOverflow `comments/2023.parquet` + `users.parquet`
    * `heldout/` (never tuned on — validation only):
        - 30 completely unseen Public BI workbooks
        - JOB / IMDB (`imdb.tgz`: titles, names, notes, info, keywords, 32-char md5sum hex)
        - StackOverflow `posts/2023.parquet` (long multiline HTML/Markdown bodies, titles, tags)
        - Adversarial & stress columns (unsorted/shuffled copies, regime-shift traps, high-entropy)
- Extracts real Tableau SQL string predicates (`=`, `IN`, `LIKE`, `LOWER`) from all 646 Public BI
  queries into `.datasets/corpus/queries/public_bi_predicates.tsv`.
- Generates `.datasets/corpus/manifest.tsv` with per-column structural telemetry.
"""

from __future__ import annotations

import argparse
import bz2
import csv
import gzip
import json
import os
import random
import re
import subprocess
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(".datasets/corpus")
TMP = Path(".datasets/tmp")
PBI_REPO = Path(".datasets/public_bi_repo/benchmark")

MAX_ROWS = 100_000
MAX_RAW_BYTES = 16 * 1024 * 1024  # 16 MiB uncompressed cap per column
MIN_NON_NULL_BYTES = 1_024
MAX_PBI_COLS_PER_WB = 8

# Strictly disjoint workbook split. `HashTags` and `IGlocations2` (present in `real92`) stay in `dev`.
DEV_PBI_WORKBOOKS = [
    "Arade",
    "CMSprovider",
    "CityMaxCapita",
    "CommonGovernment",
    "Corporations",
    "Eixo",
    "Euro2016",
    "Food",
    "Generico",
    "HashTags",
    "Hatred",
    "IGlocations1",
    "IGlocations2",
    "NYC",
    "USCensus",
]

HELDOUT_PBI_WORKBOOKS = [
    "IUBLibrary",
    "MLB",
    "MedPayment1",
    "MedPayment2",
    "Medicare1",
    "Medicare2",
    "Medicare3",
    "Motos",
    "MulheresMil",
    "PanCreactomy1",
    "PanCreactomy2",
    "Physicians",
    "Provider",
    "RealEstate1",
    "RealEstate2",
    "Redfin1",
    "Redfin2",
    "Redfin3",
    "Redfin4",
    "Rentabilidad",
    "Romance",
    "SalariesFrance",
    "TableroSistemaPenal",
    "Taxpayer",
    "Telco",
    "TrainsUK1",
    "TrainsUK2",
    "Uberlandia",
    "Wins",
    "YaleLanguages",
]


def safe_name(name: str) -> str:
    cleaned = re.sub(r"[^\w.\-]+", "_", name.strip()).strip("_")
    return (cleaned[:120] if len(cleaned) > 120 else cleaned) or "col"


def sql_quote_ident(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def sql_quote_str(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def run_duckdb(sql: str) -> str:
    proc = subprocess.run(["duckdb", "-c", sql], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"duckdb failed:\n{proc.stderr}\nSQL:\n{sql[:1200]}")
    return proc.stdout


def download_file(url: str, dst: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.7.1"})
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(512 * 1024)
            if not chunk:
                break
            out.write(chunk)
    tmp.rename(dst)


def stream_bz2_prefix(url: str, dst: Path, target_lines: int, max_decomp_bytes: int) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_suffix(dst.suffix + ".part")
    decomp = bz2.BZ2Decompressor()
    lines = 0
    written = 0
    with urllib.request.urlopen(url, timeout=90) as resp, open(tmp_dst, "wb") as out:
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            data = decomp.decompress(chunk)
            if not data:
                continue
            out.write(data)
            written += len(data)
            lines += data.count(b"\n")
            if lines >= target_lines or written >= max_decomp_bytes or decomp.eof:
                break
    # Trim incomplete final line
    with open(tmp_dst, "rb+") as fh:
        fh.seek(0, os.SEEK_END)
        sz = fh.tell()
        if sz > 0:
            back = min(sz, 1024 * 1024)
            fh.seek(sz - back)
            tail = fh.read(back)
            idx = tail.rfind(b"\n")
            if idx != -1:
                fh.truncate(sz - back + idx + 1)
    tmp_dst.rename(dst)


def export_parquet_column(source_sql: str, col_expr: str, out_path: Path) -> bool:
    """Export a single nullable VARCHAR column capped at MAX_ROWS and MAX_RAW_BYTES."""
    if out_path.exists() and out_path.stat().st_size > 0:
        return True
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".parquet.part")
    out_q = sql_quote_str(str(tmp_out))
    # Cap cumulative raw bytes to MAX_RAW_BYTES while preserving exact row order and NULLs.
    sql = f"""
    CREATE TEMP TABLE raw_col AS
    SELECT row_number() OVER () AS _rn, ({col_expr})::VARCHAR AS col
    FROM ({source_sql})
    LIMIT {MAX_ROWS};

    CREATE TEMP TABLE capped_col AS
    SELECT col
    FROM (
        SELECT
            _rn,
            col,
            SUM(COALESCE(strlen(col), 0)) OVER (ORDER BY _rn ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_bytes
        FROM raw_col
    )
    WHERE cum_bytes <= {MAX_RAW_BYTES} OR _rn <= 64
    ORDER BY _rn;

    SELECT COUNT(*), COALESCE(SUM(strlen(col)), 0) FROM capped_col;
    """
    out = run_duckdb(
        sql
        + f"\nCOPY (SELECT col FROM capped_col) TO {out_q} (FORMAT PARQUET, COMPRESSION ZSTD);"
    )
    # Parse total non-null bytes from DuckDB output; drop empty/all-NULL columns.
    nums = re.findall(r"│\s*(\d+)\s*│\s*(\d+)\s*│", out)
    if nums:
        rows, raw_b = int(nums[-1][0]), int(nums[-1][1])
        if rows < 16 or raw_b < MIN_NON_NULL_BYTES:
            tmp_out.unlink(missing_ok=True)
            return False
    if tmp_out.exists() and tmp_out.stat().st_size > 0:
        tmp_out.rename(out_path)
        return True
    return False


# ---------------------------------------------------------------------------
# 1. Public BI Benchmark (all 45 string-bearing workbooks, exact `.table.sql` schema)
# ---------------------------------------------------------------------------

def parse_pbi_table_sql(table_sql_path: Path) -> list[tuple[str, bool]]:
    """Return ordered list of `(col_name, is_string)` from a Public BI `.table.sql` file."""
    txt = table_sql_path.read_text(errors="replace")
    cols: list[tuple[str, bool]] = []
    for match in re.finditer(r'^\s*"([^"]+)"\s+([a-zA-Z0-9_ ()]+)', txt, re.M):
        name, typ = match.group(1), match.group(2).lower()
        is_str = any(tok in typ for tok in ("varchar", "char", "text"))
        cols.append((name, is_str))
    return cols


def queried_columns_for_workbook(wb_dir: Path) -> set[str]:
    qdir = wb_dir / "queries"
    if not qdir.exists():
        return set()
    used: set[str] = set()
    for qf in qdir.glob("*.sql"):
        txt = qf.read_text(errors="replace")
        for m in re.finditer(r'"([^"]+)"', txt):
            used.add(m.group(1))
    return used


def fetch_pbi_workbook(wb: str, split: str) -> tuple[str, int]:
    wb_dir = PBI_REPO / wb
    tdir = wb_dir / "tables"
    urls_file = wb_dir / "data-urls.txt"
    if not tdir.exists() or not urls_file.exists():
        return wb, 0

    # Pick primary table (`<wb>_1.table.sql` if present, else first `.table.sql`)
    primary_sql = tdir / f"{wb}_1.table.sql"
    if not primary_sql.exists():
        sqls = sorted(tdir.glob("*.table.sql"))
        if not sqls:
            return wb, 0
        primary_sql = sqls[0]
    table_name = primary_sql.stem.replace(".table", "")
    cols = parse_pbi_table_sql(primary_sql)
    str_cols = [(idx, name) for idx, (name, is_str) in enumerate(cols) if is_str]
    if not str_cols:
        return wb, 0

    # Find matching data URL
    urls = [u.strip().replace("http://", "https://") for u in urls_file.read_text().splitlines() if u.strip()]
    url = next((u for u in urls if f"/{table_name}.csv" in u), urls[0] if urls else None)
    if not url:
        return wb, 0

    # Prioritize queried string columns, then remaining string columns up to MAX_PBI_COLS_PER_WB
    queried = queried_columns_for_workbook(wb_dir)
    ordered_str = sorted(str_cols, key=lambda item: (0 if item[1] in queried else 1, item[0]))
    selected = ordered_str[:MAX_PBI_COLS_PER_WB]

    out_dir = ROOT / split / "PublicBI" / wb
    existing = [out_dir / f"{safe_name(name)}.parquet" for _, name in selected]
    if existing and all(p.exists() and p.stat().st_size > 0 for p in existing):
        return wb, len(existing)

    csv_path = TMP / f"pbi_{wb}_{table_name}.csv"
    try:
        stream_bz2_prefix(url, csv_path, target_lines=MAX_ROWS + 5_000, max_decomp_bytes=160 * 1024 * 1024)
        # Build explicit DuckDB column map (all VARCHAR so malformed numeric cells never abort parse)
        col_map = ", ".join(f"{sql_quote_str(f'c{i}')}: 'VARCHAR'" for i in range(len(cols)))
        cp_q = sql_quote_str(str(csv_path))
        src_sql = (
            f"SELECT * FROM read_csv({cp_q}, delim='|', header=false, quote='\"', escape='\"', "
            f"nullstr='null', ignore_errors=true, strict_mode=false, parallel=false, "
            f"max_line_size=10000000, columns={{{col_map}}})"
        )
        exported = 0
        for idx, name in selected:
            out_path = out_dir / f"{safe_name(name)}.parquet"
            if export_parquet_column(src_sql, f"c{idx}", out_path):
                exported += 1
        return wb, exported
    finally:
        csv_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# 2. ClickBench `hits.parquet` (dev) — ALL non-empty string columns with NULLs
# ---------------------------------------------------------------------------

def fetch_clickbench() -> int:
    url = "https://datasets.clickhouse.com/hits_compatible/hits.parquet"
    cols = [
        "Title",
        "URL",
        "Referer",
        "SocialSourcePage",
        "ParamOrderID",
        "ParamCurrency",
        "OpenstatServiceName",
        "OpenstatCampaignID",
        "OpenstatAdID",
        "OpenstatSourceID",
        "UTMSource",
        "UTMMedium",
        "UTMCampaign",
        "UTMContent",
        "UTMTerm",
        "FromTag",
    ]
    out_dir = ROOT / "dev" / "ClickBench" / "hits"
    if all((out_dir / f"{c}.parquet").exists() for c in cols[:3]):
        # Check if already ran
        if len(list(out_dir.glob("*.parquet"))) >= 8:
            return len(list(out_dir.glob("*.parquet")))

    # Materialize one 100K-row local slice via DuckDB HTTP range requests so we only hit the network once
    slice_pq = TMP / "clickbench_100k.parquet"
    if not slice_pq.exists():
        slice_pq.parent.mkdir(parents=True, exist_ok=True)
        sel = ", ".join(sql_quote_ident(c) for c in cols)
        run_duckdb(
            f"COPY (SELECT {sel} FROM {sql_quote_str(url)} LIMIT {MAX_ROWS}) "
            f"TO {sql_quote_str(str(slice_pq))} (FORMAT PARQUET, COMPRESSION ZSTD);"
        )
    exported = 0
    src_sql = f"SELECT * FROM {sql_quote_str(str(slice_pq))}"
    for c in cols:
        if export_parquet_column(src_sql, sql_quote_ident(c), out_dir / f"{c}.parquet"):
            exported += 1
    slice_pq.unlink(missing_ok=True)
    return exported


# ---------------------------------------------------------------------------
# 3. GHArchive JSON telemetry (dev) — real cloud/dev JSON, SHA-1, URLs, ISO timestamps
# ---------------------------------------------------------------------------

def fetch_gharchive() -> int:
    out_dir = ROOT / "dev" / "GHArchive" / "2025_01_15"
    expected_cols = [
        "event_type",
        "actor_login",
        "repo_name",
        "repo_url",
        "created_at",
        "payload_json",
        "ref_path",
        "commit_sha",
        "author_email",
        "commit_message",
    ]
    if all((out_dir / f"{c}.parquet").exists() for c in expected_cols):
        return len(expected_cols)

    url = "https://data.gharchive.org/2025-01-15-12.json.gz"
    gz_path = TMP / "gharchive_2025-01-15-12.json.gz"
    tsv_path = TMP / "gharchive_parsed.jsonl"
    gz_path.parent.mkdir(parents=True, exist_ok=True)
    if not gz_path.exists():
        download_file(url, gz_path)

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fin, open(
        tsv_path, "w", encoding="utf-8"
    ) as fout:
        for idx, line in enumerate(fin):
            if idx >= MAX_ROWS:
                break
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            payload = ev.get("payload") or {}
            commits = payload.get("commits") if isinstance(payload, dict) else None
            first_commit = commits[0] if isinstance(commits, list) and commits else None
            author = first_commit.get("author") if isinstance(first_commit, dict) else None
            rec = {
                "event_type": ev.get("type"),
                "actor_login": (ev.get("actor") or {}).get("login"),
                "repo_name": (ev.get("repo") or {}).get("name"),
                "repo_url": (ev.get("repo") or {}).get("url"),
                "created_at": ev.get("created_at"),
                "payload_json": json.dumps(payload, separators=(",", ":"), ensure_ascii=False),
                "ref_path": payload.get("ref") if isinstance(payload, dict) else None,
                "commit_sha": first_commit.get("sha") if isinstance(first_commit, dict) else None,
                "author_email": author.get("email") if isinstance(author, dict) else None,
                "commit_message": first_commit.get("message") if isinstance(first_commit, dict) else None,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    exported = 0
    src_sql = f"SELECT * FROM read_json_auto({sql_quote_str(str(tsv_path))}, maximum_object_size=16777216)"
    for c in expected_cols:
        if export_parquet_column(src_sql, sql_quote_ident(c), out_dir / f"{c}.parquet"):
            exported += 1
    tsv_path.unlink(missing_ok=True)
    gz_path.unlink(missing_ok=True)
    return exported


# ---------------------------------------------------------------------------
# 4. StackOverflow Parquet (dev: comments + users; heldout: posts)
# ---------------------------------------------------------------------------

def fetch_stackoverflow(split: str) -> int:
    specs = []
    if split in ("dev", "all"):
        specs.extend(
            [
                (
                    "dev",
                    "comments",
                    "https://datasets-documentation.s3.eu-west-3.amazonaws.com/stackoverflow/parquet/comments/2023.parquet",
                    ["Text", "UserDisplayName"],
                ),
                (
                    "dev",
                    "users",
                    "https://datasets-documentation.s3.eu-west-3.amazonaws.com/stackoverflow/parquet/users.parquet",
                    ["DisplayName", "AboutMe", "WebsiteUrl", "Location"],
                ),
            ]
        )
    if split in ("heldout", "all"):
        specs.append(
            (
                "heldout",
                "posts",
                "https://datasets-documentation.s3.eu-west-3.amazonaws.com/stackoverflow/parquet/posts/2023.parquet",
                ["Body", "Title", "Tags", "OwnerDisplayName", "LastEditorDisplayName", "ContentLicense"],
            )
        )

    total = 0
    for sp, tbl, url, cols in specs:
        out_dir = ROOT / sp / "StackOverflow" / tbl
        if all((out_dir / f"{c}.parquet").exists() for c in cols[:2]):
            total += len(list(out_dir.glob("*.parquet")))
            continue
        slice_pq = TMP / f"so_{tbl}.parquet"
        slice_pq.parent.mkdir(parents=True, exist_ok=True)
        sel = ", ".join(f"NULLIF(CAST({sql_quote_ident(c)} AS VARCHAR), '') AS {sql_quote_ident(c)}" if c in ("UserDisplayName", "OwnerDisplayName", "LastEditorDisplayName", "AboutMe", "WebsiteUrl", "Location") else f"CAST({sql_quote_ident(c)} AS VARCHAR) AS {sql_quote_ident(c)}" for c in cols)
        run_duckdb(
            f"COPY (SELECT {sel} FROM {sql_quote_str(url)} LIMIT {MAX_ROWS}) "
            f"TO {sql_quote_str(str(slice_pq))} (FORMAT PARQUET, COMPRESSION ZSTD);"
        )
        src_sql = f"SELECT * FROM {sql_quote_str(str(slice_pq))}"
        for c in cols:
            if export_parquet_column(src_sql, sql_quote_ident(c), out_dir / f"{c}.parquet"):
                total += 1
        slice_pq.unlink(missing_ok=True)
    return total


# ---------------------------------------------------------------------------
# 5. JOB / IMDB (`imdb.tgz`, heldout) — relational names, titles, md5sum, multiline notes
# ---------------------------------------------------------------------------

IMDB_TABLES: dict[str, list[tuple[int, str]]] = {
    "title": [(1, "title"), (2, "imdb_index"), (6, "phonetic_code"), (11, "md5sum")],
    "name": [(1, "name"), (4, "name_pcode_cf"), (8, "md5sum")],
    "movie_info": [(3, "info"), (4, "note")],
    "person_info": [(3, "info"), (4, "note")],
    "company_name": [(1, "name"), (2, "country_code"), (6, "md5sum")],
    "keyword": [(1, "keyword"), (2, "phonetic_code")],
    "char_name": [(1, "name"), (3, "name_pcode_nf"), (6, "md5sum")],
}


def fetch_job_imdb() -> int:
    out_base = ROOT / "heldout" / "JOB_IMDB"
    expected = [out_base / tbl / f"{col}.parquet" for tbl, cols in IMDB_TABLES.items() for _, col in cols]
    if all(p.exists() and p.stat().st_size > 0 for p in expected):
        return len(expected)

    tgz_path = TMP / "imdb.tgz"
    tgz_path.parent.mkdir(parents=True, exist_ok=True)
    if not tgz_path.exists():
        print("  Downloading JOB/IMDB imdb.tgz ...", flush=True)
        download_file("https://event.cwi.nl/da/job/imdb.tgz", tgz_path)

    exported = 0
    with tarfile.open(tgz_path, "r:gz") as tf:
        for tbl, cols in IMDB_TABLES.items():
            member_name = f"{tbl}.csv"
            try:
                member = tf.getmember(member_name)
            except KeyError:
                continue
            csv_path = TMP / f"imdb_{tbl}.csv"
            with tf.extractfile(member) as src, open(csv_path, "wb") as dst:
                assert src is not None
                lines = 0
                written = 0
                for raw_line in src:
                    dst.write(raw_line)
                    lines += 1
                    written += len(raw_line)
                    if lines >= MAX_ROWS + 5_000 or written >= 120 * 1024 * 1024:
                        break
            src_sql = (
                f"SELECT * FROM read_csv({sql_quote_str(str(csv_path))}, delim=',', header=false, "
                f"quote='\"', escape='\\', nullstr='', all_varchar=true, ignore_errors=true, "
                f"strict_mode=false, null_padding=true, parallel=false, max_line_size=10000000)"
            )
            desc = run_duckdb(f"DESCRIBE {src_sql};")
            col_names = [line.split("│")[1].strip() for line in desc.splitlines() if line.startswith("│")][1:]
            for idx, col in cols:
                if idx < len(col_names) and export_parquet_column(src_sql, sql_quote_ident(col_names[idx]), out_base / tbl / f"{col}.parquet"):
                    exported += 1
            csv_path.unlink(missing_ok=True)
    tgz_path.unlink(missing_ok=True)
    return exported


# ---------------------------------------------------------------------------
# 6. Held-out adversarial & stress columns (shuffled order, regime shifts, high-entropy)
# ---------------------------------------------------------------------------

def build_stress_columns() -> int:
    out_dir = ROOT / "heldout" / "Stress"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261203)
    exported = 0

    def write_list(sub: str, name: str, values: list[str | None]) -> None:
        nonlocal exported
        out_path = out_dir / sub / f"{name}.parquet"
        if out_path.exists() and out_path.stat().st_size > 0:
            exported += 1
            return
        out_path.parent.mkdir(parents=True, exist_ok=True)
        jsonl = TMP / f"stress_{sub}_{name}.jsonl"
        jsonl.parent.mkdir(parents=True, exist_ok=True)
        with open(jsonl, "w", encoding="utf-8") as fh:
            for v in values:
                fh.write(json.dumps({"col": v}, ensure_ascii=False) + "\n")
        run_duckdb(
            f"COPY (SELECT col::VARCHAR AS col FROM read_json({sql_quote_str(str(jsonl))}, columns={{col: 'VARCHAR'}})) "
            f"TO {sql_quote_str(str(out_path))} (FORMAT PARQUET, COMPRESSION ZSTD);"
        )
        jsonl.unlink(missing_ok=True)
        exported += 1

    # 1. High-entropy incompressible columns (32K rows each)
    hex_chars = "0123456789abcdef"
    b64_chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    write_list(
        "incompressible",
        "uuid_v4_32k",
        [
            f"{rng.getrandbits(32):08x}-{rng.getrandbits(16):04x}-4{rng.getrandbits(12):03x}-"
            f"{8 + (rng.getrandbits(2)):x}{rng.getrandbits(12):03x}-{rng.getrandbits(48):012x}"
            for _ in range(32_000)
        ],
    )
    write_list(
        "incompressible",
        "sha256_hex_32k",
        ["".join(rng.choices(hex_chars, k=64)) for _ in range(32_000)],
    )
    write_list(
        "incompressible",
        "random_base64_32k",
        ["".join(rng.choices(b64_chars, k=rng.randint(24, 64))) for _ in range(32_000)],
    )
    # Multilingual CJK + Arabic + Cyrillic + Emoji mixed column (with 15% NULLs)
    cjk = "東京都渋谷区大阪府大阪市横浜市名古屋市福岡市札幌市北京市上海市深圳市广州市首尔特别市"
    cyr = "МоскваСанктПетербургНовосибирскЕкатеринбургКазань"
    ara = "القاهرةالرياضدبيبيروتعمانالدارالبيضاء"
    emo = ["🚀", "🔥", "✅", "⚠️", "📊", "🌍", "💡", "🎯"]
    write_list(
        "multilingual",
        "mixed_utf8_emoji_32k",
        [
            None
            if rng.random() < 0.15
            else f"{rng.choice(emo)} {''.join(rng.choices(cjk, k=rng.randint(4, 12)))} / "
            f"{''.join(rng.choices(cyr, k=rng.randint(4, 10)))} | {''.join(rng.choices(ara, k=rng.randint(3, 8)))}"
            for _ in range(32_000)
        ],
    )

    # 2. Mid-block regime-shift traps (first half clean/low-card, second half high-card/dirty)
    shift_card: list[str | None] = [f"tier_{i % 16:02d}_prod_us_east" for i in range(16_000)] + [
        f"https://events.internal/v2/org/{rng.getrandbits(32):08x}/item/{i:06d}/payload.json"
        for i in range(16_000)
    ]
    write_list("regime_shift", "low_to_high_card_32k", shift_card)

    shift_dirty: list[str | None] = [
        f"2026-{(i % 12) + 1:02d}-{(i % 28) + 1:02d}T{i % 24:02d}:{i % 60:02d}:{(i * 7) % 60:02d}.{(i * 13) % 1000:03d}Z"
        for i in range(16_000)
    ] + [
        None
        if i % 5 == 0
        else (
            f"ERR_INVALID_TS_{rng.getrandbits(32):08x}_raw_log_line_{i}"
            if i % 3 == 0
            else f"2026-{(i % 12) + 1:02d}-{(i % 28) + 1:02d}T{i % 24:02d}:{i % 60:02d}:00.000Z"
        )
        for i in range(16_000)
    ]
    write_list("regime_shift", "clean_ts_to_dirty_32k", shift_dirty)

    # 3. Sparse NULL + tiny codes (90% NULLs mixed with "" and 2-byte codes)
    codes = ["US", "DE", "JP", "GB", "FR", "BR", "IN", "CA", ""]
    write_list(
        "sparse_nulls",
        "tiny_codes_90pct_null_64k",
        [None if rng.random() < 0.90 else rng.choice(codes) for _ in range(64_000)],
    )

    # 4. Shuffled/unsorted copies of real sorted/clustered columns (from ClickBench & StackOverflow)
    shuffle_sources = [
        ("shuffled_clickbench_url", ROOT / "dev" / "ClickBench" / "hits" / "URL.parquet"),
        ("shuffled_clickbench_title", ROOT / "dev" / "ClickBench" / "hits" / "Title.parquet"),
        ("shuffled_imdb_title", ROOT / "heldout" / "JOB_IMDB" / "title" / "title.parquet"),
    ]
    for name, src_pq in shuffle_sources:
        dst_pq = out_dir / "unsorted" / f"{name}.parquet"
        if dst_pq.exists() and dst_pq.stat().st_size > 0:
            exported += 1
            continue
        if not src_pq.exists():
            continue
        dst_pq.parent.mkdir(parents=True, exist_ok=True)
        run_duckdb(
            f"COPY (SELECT col FROM {sql_quote_str(str(src_pq))} ORDER BY hash(row_number() OVER () * 2654435761)) "
            f"TO {sql_quote_str(str(dst_pq))} (FORMAT PARQUET, COMPRESSION ZSTD);"
        )
        exported += 1
    return exported


# ---------------------------------------------------------------------------
# 7. Real Public BI Tableau SQL predicate extractor
# ---------------------------------------------------------------------------

def extract_public_bi_predicates() -> int:
    q_out = ROOT / "queries" / "public_bi_predicates.tsv"
    q_out.parent.mkdir(parents=True, exist_ok=True)

    # Map (wb, col_name) -> (split, rel_path) for every extracted Public BI parquet file
    col_lookup: dict[tuple[str, str], tuple[str, str]] = {}
    for split in ("dev", "heldout"):
        pbi_root = ROOT / split / "PublicBI"
        if not pbi_root.exists():
            continue
        for wb_dir in sorted(pbi_root.iterdir()):
            if not wb_dir.is_dir():
                continue
            wb = wb_dir.name
            # Recover original column names from table.sql
            tdir = PBI_REPO / wb / "tables"
            primary_sql = tdir / f"{wb}_1.table.sql"
            if not primary_sql.exists():
                sqls = sorted(tdir.glob("*.table.sql")) if tdir.exists() else []
                primary_sql = sqls[0] if sqls else None
            if primary_sql is None:
                continue
            for col_name, is_str in parse_pbi_table_sql(primary_sql):
                if not is_str:
                    continue
                pq = wb_dir / f"{safe_name(col_name)}.parquet"
                if pq.exists():
                    col_lookup[(wb, col_name)] = (split, str(pq.relative_to(ROOT)))

    seen: set[tuple[str, str, str, str]] = set()
    rows: list[tuple[str, str, str, str, str]] = []

    def esc(val: str) -> str:
        return val.replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n").replace("\r", "\\r")

    for wb in DEV_PBI_WORKBOOKS + HELDOUT_PBI_WORKBOOKS:
        qdir = PBI_REPO / wb / "queries"
        if not qdir.exists():
            continue
        for qf in sorted(qdir.glob("*.sql")):
            txt = qf.read_text(errors="replace")
            # Equality: "col" = 'lit'
            for m in re.finditer(r'"([^"]+)"\s*=\s*\'([^\']{1,120})\'', txt):
                col_name, lit = m.group(1), m.group(2)
                hit = col_lookup.get((wb, col_name))
                if hit:
                    split, rel = hit
                    key = (rel, "eq", lit, "")
                    if key not in seen:
                        seen.add(key)
                        rows.append((split, wb, rel, "eq", esc(lit)))
            # IN list: "col" IN ('a', 'b', ...)
            for m in re.finditer(r'"([^"]+)"\s+IN\s*\(([^)]{1,1200})\)', txt, re.I):
                col_name = m.group(1)
                lits = re.findall(r"'([^']{1,120})'", m.group(2))
                hit = col_lookup.get((wb, col_name))
                if hit and len(lits) >= 2:
                    split, rel = hit
                    joined = "|".join(esc(v).replace("|", "\\|") for v in lits[:16])
                    key = (rel, "in", joined, "")
                    if key not in seen:
                        seen.add(key)
                        rows.append((split, wb, rel, "in", joined))
            # LIKE: "col" LIKE 'pat'
            for m in re.finditer(r'"([^"]+)"\s+(?:I?LIKE)\s*\'([^\']{1,120})\'', txt, re.I):
                col_name, pat = m.group(1), m.group(2)
                hit = col_lookup.get((wb, col_name))
                if hit:
                    split, rel = hit
                    if pat.startswith("%") and pat.endswith("%") and len(pat) > 2:
                        op, needle = "contains", pat[1:-1]
                    elif pat.endswith("%") and not pat.startswith("%"):
                        op, needle = "starts_with", pat[:-1]
                    else:
                        op, needle = "contains", pat.strip("%")
                    key = (rel, op, needle, "")
                    if needle and key not in seen:
                        seen.add(key)
                        rows.append((split, wb, rel, op, esc(needle)))

    with open(q_out, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["split", "workbook", "rel_path", "op", "arg"])
        w.writerows(rows)
    return len(rows)


# ---------------------------------------------------------------------------
# 8. Manifest with per-column structural telemetry
# ---------------------------------------------------------------------------

def build_manifest() -> int:
    parquets = sorted(ROOT.glob("*/*/*/*.parquet"))
    manifest_path = ROOT / "manifest.tsv"
    rows: list[list[str]] = []

    def inspect_one(pq: Path) -> list[str]:
        rel = pq.relative_to(ROOT)
        split, suite, dataset = rel.parts[0], rel.parts[1], rel.parts[2]
        col_name = pq.stem
        pq_q = sql_quote_str(str(pq))
        sql = f"""
        WITH base AS (
            SELECT
                row_number() OVER () AS rn,
                col,
                strlen(col) AS blen
            FROM {pq_q}
        ),
        adj AS (
            SELECT
                col,
                lag(col) OVER (ORDER BY rn) AS prev_col
            FROM base
        )
        SELECT
            COUNT(*) AS n_rows,
            SUM(CASE WHEN col IS NULL THEN 1 ELSE 0 END) AS n_nulls,
            COALESCE(SUM(blen), 0) AS raw_bytes,
            COALESCE(ROUND(AVG(blen), 2), 0) AS avg_len,
            COALESCE(CAST(quantile_cont(blen, 0.95) AS BIGINT), 0) AS p95_len,
            COUNT(DISTINCT col) AS n_distinct,
            COALESCE(ROUND(100.0 * SUM(CASE WHEN col IS NOT NULL AND strlen(col) != length(col) THEN 1 ELSE 0 END) / NULLIF(COUNT(col), 0), 2), 0) AS non_ascii_pct,
            COALESCE(ROUND(100.0 * SUM(CASE WHEN col IS NOT NULL AND (contains(col, chr(10)) OR contains(col, chr(13))) THEN 1 ELSE 0 END) / NULLIF(COUNT(col), 0), 2), 0) AS multiline_pct,
            COALESCE(ROUND(100.0 * SUM(CASE WHEN prev_col IS NOT NULL AND col IS NOT NULL AND prev_col <= col THEN 1 ELSE 0 END) / NULLIF(SUM(CASE WHEN prev_col IS NOT NULL AND col IS NOT NULL THEN 1 ELSE 0 END), 0), 2), 0) AS sorted_adj_pct
        FROM adj
        JOIN base USING (col)
        LIMIT 1;
        """
        # Simpler single-pass query without join blowup on duplicates:
        sql = f"""
        WITH base AS (
            SELECT
                row_number() OVER () AS rn,
                col,
                strlen(col) AS blen,
                lag(col) OVER () AS prev_col
            FROM {pq_q}
        )
        SELECT
            COUNT(*) AS n_rows,
            SUM(CASE WHEN col IS NULL THEN 1 ELSE 0 END) AS n_nulls,
            COALESCE(SUM(blen), 0) AS raw_bytes,
            COALESCE(ROUND(AVG(blen), 2), 0) AS avg_len,
            COALESCE(CAST(quantile_cont(blen, 0.95) AS BIGINT), 0) AS p95_len,
            COUNT(DISTINCT col) AS n_distinct,
            COALESCE(ROUND(100.0 * SUM(CASE WHEN col IS NOT NULL AND strlen(col) != length(col) THEN 1 ELSE 0 END) / NULLIF(COUNT(col), 0), 2), 0) AS non_ascii_pct,
            COALESCE(ROUND(100.0 * SUM(CASE WHEN col IS NOT NULL AND (contains(col, chr(10)) OR contains(col, chr(13))) THEN 1 ELSE 0 END) / NULLIF(COUNT(col), 0), 2), 0) AS multiline_pct,
            COALESCE(ROUND(100.0 * SUM(CASE WHEN prev_col IS NOT NULL AND col IS NOT NULL AND prev_col <= col THEN 1 ELSE 0 END) / NULLIF(SUM(CASE WHEN prev_col IS NOT NULL AND col IS NOT NULL THEN 1 ELSE 0 END), 0), 2), 0) AS sorted_adj_pct
        FROM base;
        """
        proc = subprocess.run(["duckdb", "-csv", "-noheader", "-c", sql], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"manifest query failed for {rel}: {proc.stderr}")
        vals = next(csv.reader([proc.stdout.strip()]))
        n_rows = int(vals[0])
        n_nulls = int(vals[1])
        null_pct = f"{(100.0 * n_nulls / n_rows):.2f}" if n_rows else "0.00"
        return [
            split,
            suite,
            dataset,
            col_name,
            str(rel),
            vals[0],
            vals[1],
            null_pct,
            vals[2],
            vals[3],
            vals[4],
            vals[5],
            vals[6],
            vals[7],
            vals[8],
        ]

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(inspect_one, pq): pq for pq in parquets}
        for fut in as_completed(futs):
            rows.append(fut.result())

    rows.sort(key=lambda r: (r[0], r[1], r[2], r[3]))
    with open(manifest_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(
            [
                "split",
                "suite",
                "dataset",
                "column",
                "rel_path",
                "rows",
                "nulls",
                "null_pct",
                "raw_bytes",
                "avg_len",
                "p95_len",
                "distinct",
                "non_ascii_pct",
                "multiline_pct",
                "sorted_adj_pct",
            ]
        )
        w.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Parquet-native FRSE analytical corpus.")
    parser.add_argument("--split", choices=["dev", "heldout", "all"], default="all")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    ROOT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)

    # 1. Public BI workbooks
    pbi_jobs: list[tuple[str, str]] = []
    if args.split in ("dev", "all"):
        pbi_jobs.extend((wb, "dev") for wb in DEV_PBI_WORKBOOKS)
    if args.split in ("heldout", "all"):
        pbi_jobs.extend((wb, "heldout") for wb in HELDOUT_PBI_WORKBOOKS)

    print(f"[1/6] Public BI ({len(pbi_jobs)} workbooks) ...", flush=True)
    pbi_total = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch_pbi_workbook, wb, sp): (wb, sp) for wb, sp in pbi_jobs}
        for fut in as_completed(futs):
            wb, sp = futs[fut]
            try:
                _, cnt = fut.result()
                pbi_total += cnt
                print(f"  PublicBI/{sp}/{wb}: {cnt} cols", flush=True)
            except Exception as exc:
                print(f"  WARN PublicBI/{sp}/{wb}: {exc}", flush=True)
    print(f"  -> Public BI total: {pbi_total} cols", flush=True)

    # 2. ClickBench (dev)
    if args.split in ("dev", "all"):
        print("[2/6] ClickBench hits.parquet (dev) ...", flush=True)
        cb_cnt = fetch_clickbench()
        print(f"  -> ClickBench: {cb_cnt} cols", flush=True)

        print("[3/6] GHArchive 2025-01-15-12 JSON telemetry (dev) ...", flush=True)
        gh_cnt = fetch_gharchive()
        print(f"  -> GHArchive: {gh_cnt} cols", flush=True)

    # 4. StackOverflow (dev + heldout)
    print(f"[4/6] StackOverflow Parquet ({args.split}) ...", flush=True)
    so_cnt = fetch_stackoverflow(args.split)
    print(f"  -> StackOverflow: {so_cnt} cols", flush=True)

    # 5. JOB / IMDB (heldout)
    if args.split in ("heldout", "all"):
        print("[5/6] JOB / IMDB (heldout) ...", flush=True)
        imdb_cnt = fetch_job_imdb()
        print(f"  -> JOB/IMDB: {imdb_cnt} cols", flush=True)

        print("[6/6] Stress & adversarial columns (heldout) ...", flush=True)
        st_cnt = build_stress_columns()
        print(f"  -> Stress: {st_cnt} cols", flush=True)

    print("Extracting real Public BI SQL predicates ...", flush=True)
    n_preds = extract_public_bi_predicates()
    print(f"  -> {n_preds} unique real string predicates saved", flush=True)

    print("Building corpus/manifest.tsv ...", flush=True)
    n_cols = build_manifest()
    print(f"=== DONE: {n_cols} Parquet columns indexed in {ROOT / 'manifest.tsv'} ===", flush=True)


if __name__ == "__main__":
    main()
