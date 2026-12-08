#!/usr/bin/env python3
import bz2, csv, os, re, shutil, subprocess, sys, tempfile, urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

OUT = Path(".datasets/real92")
OUT.mkdir(parents=True, exist_ok=True)

def safe_name(s: str) -> str:
    s = s.strip()
    s = re.sub(r"[^\w.\-]+", "_", s)
    return s[:200] if len(s) > 200 else s

# 1. Read exact 92 target files from OptFSST paper CSV
target_files = []
with open(".bench_vendor/optfsst/benchmarking/csv/compression_speed_paper.csv") as f:
    for row in csv.DictReader(f):
        p = row["file"]
        if p.endswith(".fsst"):
            continue
        rel = p.replace("../data/refined/", "")
        if rel not in target_files:
            target_files.append(rel)
target_files.sort()
print(f"Target datasets from OptFSST paper: {len(target_files)}", flush=True)

# 2. dbtext (23 files) - copy directly from cwida/fsst
db_out = OUT / "dbtext"
db_out.mkdir(parents=True, exist_ok=True)
for rel in target_files:
    if rel.startswith("dbtext/"):
        name = rel.split("/", 1)[1]
        src = Path(".bench_vendor/fsst/paper/dbtext") / name
        dst = db_out / name
        if not dst.exists() and src.exists():
            shutil.copy2(src, dst)
print(f"[1/5] dbtext ready: {len(list(db_out.iterdir()))} files", flush=True)

def run_duckdb(sql: str):
    r = subprocess.run(["duckdb", "-c", sql], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"duckdb failed:\n{r.stderr}\nSQL:\n{sql}")
    return r.stdout

# 3. ClickBench (3 files) via HTTP range requests
cb_out = OUT / "ClickBench/hits"
cb_out.mkdir(parents=True, exist_ok=True)
cb_cols = ["Referer", "Title", "URL"]
if not all((cb_out / f"{c}.txt").exists() for c in cb_cols):
    sqls = [
        "CREATE TEMP TABLE t AS SELECT Referer, Title, URL FROM 'https://datasets.clickhouse.com/hits_compatible/hits.parquet' LIMIT 100000;"
    ]
    for c in cb_cols:
        p = str(cb_out / f"{c}.txt").replace("'", "''")
        sqls.append(f"COPY (SELECT replace(replace(CAST(\"{c}\" AS VARCHAR), chr(13), ' '), chr(10), ' ') FROM t WHERE \"{c}\" IS NOT NULL) TO '{p}' (HEADER FALSE, DELIMITER '\n', QUOTE '', ESCAPE '');")
    run_duckdb("\n".join(sqls))
print(f"[2/5] ClickBench ready: {len(list(cb_out.iterdir()))} files", flush=True)

# 4. CyclicJoinBench SNB1-parquet (13 files) via HTTP range requests
snb_tables = {}
for rel in target_files:
    if rel.startswith("CyclicJoinBench/SNB1-parquet/"):
        _, _, tbl, colfile = rel.split("/")
        snb_tables.setdefault(tbl, []).append(colfile[:-4])

def fetch_snb(item):
    tbl, cols = item
    t_out = OUT / "CyclicJoinBench/SNB1-parquet" / tbl
    t_out.mkdir(parents=True, exist_ok=True)
    if all((t_out / f"{c}.txt").exists() for c in cols):
        return
    url = f"https://event.cwi.nl/da/CyclicJoinBench/SNB1-parquet/{tbl}.parquet"
    sel = ", ".join(f'"{c}"' for c in cols)
    sqls = [f"CREATE TEMP TABLE t AS SELECT {sel} FROM '{url}' LIMIT 100000;"]
    for c in cols:
        p = str(t_out / f"{c}.txt").replace("'", "''")
        sqls.append(f"COPY (SELECT replace(replace(CAST(\"{c}\" AS VARCHAR), chr(13), ' '), chr(10), ' ') FROM t WHERE \"{c}\" IS NOT NULL) TO '{p}' (HEADER FALSE, DELIMITER '\n', QUOTE '', ESCAPE '');")
    run_duckdb("\n".join(sqls))
    print(f"  SNB1/{tbl}: {len(cols)} cols done", flush=True)

with ThreadPoolExecutor(max_workers=4) as ex:
    list(ex.map(fetch_snb, snb_tables.items()))
print("[3/5] CyclicJoinBench ready", flush=True)

# Helper: stream-decompress bz2 until enough CSV bytes / lines for 100K rows
def stream_bz2_prefix(url: str, dst_csv: Path, target_lines: int, max_decomp_bytes: int):
    if dst_csv.exists() and dst_csv.stat().st_size > 0:
        return
    decomp = bz2.BZ2Decompressor()
    lines = 0
    written = 0
    with urllib.request.urlopen(url, timeout=60) as resp, open(dst_csv, "wb") as out:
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
            if lines >= target_lines or written >= max_decomp_bytes:
                break
            if decomp.eof:
                break
    # Trim incomplete last line
    with open(dst_csv, "rb+") as f:
        f.seek(0, os.SEEK_END)
        sz = f.tell()
        if sz > 0:
            back = min(sz, 1024 * 1024)
            f.seek(sz - back)
            tail = f.read(back)
            idx = tail.rfind(b"\n")
            if idx != -1:
                f.truncate(sz - back + idx + 1)

tmp_dir = Path(".datasets/tmp_csv")
tmp_dir.mkdir(parents=True, exist_ok=True)

# 5. PublicBIbenchmark (31 files: HashTags_1 + IGlocations2_2)
pbi_specs = [
    ("HashTags/HashTags_1", "https://event.cwi.nl/da/PublicBIbenchmark/HashTags/HashTags_1.csv.bz2", 110_000, 180_000_000),
    ("IGlocations2/IGlocations2_2", "https://event.cwi.nl/da/PublicBIbenchmark/IGlocations2/IGlocations2_2.csv.bz2", 110_000, 180_000_000),
]

for sub, url, tlines, maxb in pbi_specs:
    wanted = {rel.rsplit("/", 1)[1] for rel in target_files if rel.startswith(f"PublicBIbenchmark/{sub}/")}
    out_dir = OUT / "PublicBIbenchmark" / sub
    out_dir.mkdir(parents=True, exist_ok=True)
    if all((out_dir / w).exists() for w in wanted):
        print(f"  PublicBI/{sub}: already cached ({len(wanted)} files)", flush=True)
        continue
    csv_path = tmp_dir / (sub.replace("/", "_") + ".csv")
    print(f"  Streaming {url} ...", flush=True)
    stream_bz2_prefix(url, csv_path, tlines, maxb)
    # Inspect columns via duckdb
    cp = str(csv_path).replace("'", "''")
    cols_out = run_duckdb(f"DESCRIBE SELECT * FROM read_csv_auto('{cp}', header=true, ignore_errors=true, strict_mode=false, parallel=false, max_line_size=10000000);")
    col_names = [line.split("│")[1].strip() for line in cols_out.splitlines() if line.startswith("│")][1:]
    # Map safe_name(col) -> real col name
    sqls = [f"CREATE TEMP TABLE t AS SELECT * FROM read_csv_auto('{cp}', header=true, ignore_errors=true, strict_mode=false, parallel=false, max_line_size=10000000) LIMIT 100000;"]
    matched = 0
    for c in col_names:
        fn = safe_name(c) + ".txt"
        if fn in wanted:
            p = str(out_dir / fn).replace("'", "''")
            qc = c.replace('"', '""')
            sqls.append(f"COPY (SELECT replace(replace(CAST(\"{qc}\" AS VARCHAR), chr(13), ' '), chr(10), ' ') FROM t WHERE \"{qc}\" IS NOT NULL) TO '{p}' (HEADER FALSE, DELIMITER '\n', QUOTE '', ESCAPE '');")
            matched += 1
    run_duckdb("\n".join(sqls))
    csv_path.unlink(missing_ok=True)
    print(f"  PublicBI/{sub}: extracted {matched}/{len(wanted)} cols", flush=True)

# 6. NextiaJD (22 files from 6 tables)
meta_path = tmp_dir / "metadata.csv"
if not meta_path.exists():
    urllib.request.urlretrieve("https://event.cwi.nl/da/NextiaJD/metadata.csv", meta_path)
meta = {}
with open(meta_path, newline="", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        fn = (r.get("filename") or "").strip()
        if not fn:
            continue
        delim = r.get("delimiter", ",").strip()
        if len(delim) >= 2 and delim[0] == delim[-1] == '"':
            delim = delim[1:-1]
        if delim == r"\t":
            delim = "\t"
        meta[fn] = {"delimiter": delim, "multiline": r.get("multiline", "").strip().upper() == "TRUE"}

njd_tables = {}
for rel in target_files:
    if rel.startswith("NextiaJD/"):
        _, tbl, colfile = rel.split("/")
        njd_tables.setdefault(tbl, []).append(colfile)

for tbl, wanted_list in njd_tables.items():
    wanted = set(wanted_list)
    out_dir = OUT / "NextiaJD" / tbl
    out_dir.mkdir(parents=True, exist_ok=True)
    if all((out_dir / w).exists() for w in wanted):
        print(f"  NextiaJD/{tbl}: already cached ({len(wanted)} files)", flush=True)
        continue
    url = f"https://event.cwi.nl/da/NextiaJD/{tbl}.csv.bz2"
    csv_path = tmp_dir / f"{tbl}.csv"
    info = meta.get(f"{tbl}.csv", {"delimiter": ",", "multiline": False})
    tlines = 250_000 if info["multiline"] else 110_000
    maxb = 260_000_000 if info["multiline"] else 180_000_000
    print(f"  Streaming {url} (delim={info['delimiter']!r}, multiline={info['multiline']}) ...", flush=True)
    stream_bz2_prefix(url, csv_path, tlines, maxb)
    cp = str(csv_path).replace("'", "''")
    delim_sql = info["delimiter"].replace("'", "''")
    read_expr = f"read_csv('{cp}', header=true, delim='{delim_sql}', quote='\"', strict_mode=false, ignore_errors=true, parallel=false, all_varchar=true, max_line_size=50000000)"
    cols_out = run_duckdb(f"DESCRIBE SELECT * FROM {read_expr};")
    col_names = [line.split("│")[1].strip() for line in cols_out.splitlines() if line.startswith("│")][1:]
    sqls = [f"CREATE TEMP TABLE t AS SELECT * FROM {read_expr} LIMIT 100000;"]
    matched = 0
    for c in col_names:
        fn = safe_name(c) + ".txt"
        if fn in wanted:
            p = str(out_dir / fn).replace("'", "''")
            qc = c.replace('"', '""')
            sqls.append(f"COPY (SELECT replace(replace(CAST(\"{qc}\" AS VARCHAR), chr(13), ' '), chr(10), ' ') FROM t WHERE \"{qc}\" IS NOT NULL) TO '{p}' (HEADER FALSE, DELIMITER '\n', QUOTE '', ESCAPE '');")
            matched += 1
    run_duckdb("\n".join(sqls))
    csv_path.unlink(missing_ok=True)
    print(f"  NextiaJD/{tbl}: extracted {matched}/{len(wanted)} cols", flush=True)

present = [rel for rel in target_files if (OUT / rel).exists() and (OUT / rel).stat().st_size > 0]
missing = [rel for rel in target_files if rel not in present]
print(f"\n=== DONE: {len(present)}/{len(target_files)} real-world columns extracted ===", flush=True)
if missing:
    print("Missing:", missing, flush=True)
