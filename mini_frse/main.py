"""Main entrypoint and guided tour of `mini_frse`.

Start here to run the 8-regime walkthrough + roundtrip verifier, or follow the pipeline:
    1. `block.py`      — Top-level `encode_block` and `O(1)` 1-hop `MiniFrseBlock.decode_row`
    2. `select.py`     — Phase 1 sample-based MDL selection (32-row chunks, Chao2, holdout LCP)
    3. `residual.py`   — Phase 2 uniform residual coding (`Empty`, `Skeleton`, `Radix`, `Symbol`, `Raw`)
    4. `symbol.py`     — Zero-escape `U8`/`U12` `SymbolTable` + 4-round conflict-aware trainer
    5. `radix.py`      — Constant-delimiter `SkeletonTemplate`, 4b/6b bit-packing, PFOR exceptions
    6. `mini_block.py` — 64-row `O(1)` `MiniBlockIds` (`Constant` RLE or minimal bit-packing)
    7. `common.py`     — Shared mode enums (`AnchorMode`, `ResidualMode`, `SymbolWidth`) & helpers

Run directly or as a package:
    python3 mini_frse/main.py
    python3 -m mini_frse
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

# Support direct execution (`python3 mini_frse/main.py`) in addition to `python3 -m mini_frse`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "mini_frse"

from .block import encode_block
from .common import AnchorMode, ResidualMode, SymbolWidth
from .select import collect_anchor_sample, extrapolate_whole_dict_cardinality
from .symbol import SymbolTable


def make_example_datasets() -> list[tuple[str, list[bytes]]]:
    rng = random.Random(42)

    # 1. Low-cardinality enums with runs (1,024 rows -> demonstrates 512-row sampling + Chao2!)
    statuses = [b"200 OK", b"201 Created", b"404 Not Found", b"500 Internal Server Error", b"503 Unavailable"]
    enums = [b"200 OK"] * 256 + [rng.choice(statuses) for _ in range(768)]

    # 2. Sorted variable-length hierarchical file paths (1,024 rows -> Stride8Prefix + Symbol)
    tenants = ["acme-corp", "globex", "initech-analytics", "umbrella-bio", "soylent", "waystar"]
    subtrees = ["raw-events", "curated/daily", "ml-features/v3/embeddings", "audit-logs/eu-west"]
    sorted_paths = sorted(
        f"/mnt/lakehouse/tenants/{rng.choice(tenants)}/{rng.choice(subtrees)}/part-{row_idx:05d}-{rng.randint(100, 99999)}.parquet".encode()
        for row_idx in range(1024)
    )

    # 3. Unsorted URLs/ARNs (1,024 rows -> holdout split-sample PrefixDictionary + Symbol)
    url_prefixes = [
        b"https://api.example.com/v2/organizations/",
        b"https://cdn.static-assets.net/images/thumbnails/",
        b"arn:aws:s3:::prod-analytics-warehouse-us-east-1/",
        b"s3://data-lake-curated/events/year=2026/month=12/",
    ]
    unsorted_urls = [
        rng.choice(url_prefixes)
        + f"item_{rng.randint(10000, 99999)}_{rng.choice(['raw', 'clean', 'meta'])}.parquet".encode()
        for _ in range(1024)
    ]

    # 4. UUIDs with 3 dirty "N/A" outliers -> Direct x SkeletonNibble16 + PFOR
    hex_chars = "0123456789abcdef"
    uuids = []
    for row_idx in range(256):
        if row_idx in (17, 93, 211):
            uuids.append(b"N/A")
        else:
            digits = "".join(rng.choice(hex_chars) for _ in range(32))
            uuids.append(f"{digits[:8]}-{digits[8:12]}-4{digits[13:16]}-a{digits[17:20]}-{digits[20:32]}".encode())

    # 5. Variable-length hex digests -> Direct x Nibble16
    hex_rows = [
        "".join(rng.choice(hex_chars) for _ in range(rng.choice([16, 24, 32, 40]))).encode()
        for _ in range(256)
    ]

    # 6. Random Base64 tokens -> Direct x Radix64
    base64_chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    base64_rows = [
        "".join(rng.choice(base64_chars) for _ in range(rng.randint(24, 48))).encode()
        for _ in range(256)
    ]

    # 7. Diverse JSON logs (high cardinality, rich recurring phrases) -> Direct x Symbol
    services = ["payment-gateway", "checkout-api", "inventory-sync", "search-ranker", "shipping-calc", "auth-token"]
    regions = ["us-east-1", "us-west-2", "eu-central-1", "ap-northeast-1"]
    messages = ["request completed", "cache miss fallback", "retrying upstream", "validation succeeded"]
    json_rows = [
        (
            f'{{"id":{row_idx},"service":"{rng.choice(services)}","region":"{rng.choice(regions)}",'
            f'"latency_ms":{rng.randint(1, 999)},"msg":"{rng.choice(messages)}"}}'
        ).encode()
        for row_idx in range(1024)
    ]

    # 8. Incompressible random bytes -> Direct x Raw
    raw_rows = [rng.randbytes(32) for _ in range(128)]

    return [
        ("1. Low-card enums (with runs)", enums),
        ("2. Sorted variable-length paths", sorted_paths),
        ("3. Unsorted URLs / ARNs", unsorted_urls),
        ("4. UUIDs + 3 dirty 'N/A' rows", uuids),
        ("5. Variable-length hex", hex_rows),
        ("6. High-entropy Base64 tokens", base64_rows),
        ("7. JSON log lines", json_rows),
        ("8. Random incompressible bytes", raw_rows),
    ]


def verify_edge_cases() -> None:
    """Exercise tricky edge cases (empty rows, all 256 bytes, continuous U12 packing, Chao2)."""
    assert encode_block([]).decode_all() == []
    empty_rows = [b""] * 20
    assert encode_block(empty_rows).decode_all() == empty_rows

    # Full 256-byte binary alphabet (tests zero-escape Symbol with 0x00 and 0xFF)
    binary_rows = [bytes(range(256)) + f"-row-{row_idx}".encode() for row_idx in range(32)]
    symbol_block = encode_block(binary_rows, force_anchor=AnchorMode.DIRECT, force_residual=ResidualMode.SYMBOL)
    assert symbol_block.decode_all() == binary_rows

    # Explicit U12 continuous 12-bit packing across odd/even row boundaries
    u12_phrases = [bytes([byte]) for byte in range(256)] + [f"w{word_idx:03d}".encode() for word_idx in range(300)]
    u12_table = SymbolTable(width=SymbolWidth.U12, phrases=u12_phrases)
    test_rows = [b"w000w001w002", b"w299", b"", b"w123x", b"w007w008w009w010"]
    token_offsets = [0]
    all_tokens: list[int] = []
    for row in test_rows:
        all_tokens.extend(u12_table.tokenize(row))
        token_offsets.append(len(all_tokens))
    payload = u12_table.pack_tokens(all_tokens)
    for row_id, expected in enumerate(test_rows):
        assert u12_table.decode_token_range(payload, token_offsets[row_id], token_offsets[row_id + 1]) == expected

    # Sanity-check Chao2 extrapolation on a 2,048-row column with 100 distinct values
    rng = random.Random(7)
    vocab = [f"category-{idx:03d}".encode() for idx in range(100)]
    medium_card = [rng.choice(vocab) for _ in range(2048)]
    sample = collect_anchor_sample(medium_card)
    est_distinct, _ = extrapolate_whole_dict_cardinality(sample, len(medium_card))
    assert 85 <= est_distinct <= 120, f"unexpected Chao2 estimate: {est_distinct}"


def main() -> None:
    print("Mini-FRSE: Minimal Educational Implementation\n" + "=" * 78)
    for name, rows in make_example_datasets():
        block = encode_block(rows)

        # Verify exact roundtrip for both full decode AND O(1) random access!
        decoded_all = block.decode_all()
        assert decoded_all == rows, f"decode_all mismatch on {name}"
        for row_id in (0, len(rows) // 2, len(rows) - 1):
            assert block.decode_row(row_id) == rows[row_id], f"decode_row({row_id}) mismatch on {name}"

        sample_note = f"sampled {block.sampled_rows_for_selection}/{block.row_count} rows"
        print(f"\n[{name}] ({sample_note})")
        print(f"  Selected : {block.summary()}")

        # Print interesting learned artifacts to illuminate what the algorithm discovered
        if (
            block.anchor_mode == AnchorMode.WHOLE_DICTIONARY
            and block.mini_ids is not None
            and block.anchor_table is not None
        ):
            const_group_count = sum(1 for kind, _ in block.mini_ids.groups if kind == "Constant")
            packed_group_count = len(block.mini_ids.groups) - const_group_count
            print(
                f"  Learned  : {len(block.anchor_table.anchors)} unique values, "
                f"MiniBlockIds bit_width={block.mini_ids.bit_width}b "
                f"({const_group_count} Constant RLE, {packed_group_count} Packed)"
            )
        elif block.anchor_mode == AnchorMode.PREFIX_DICTIONARY and block.anchor_table is not None:
            preview = [prefix.decode("ascii", "replace") for prefix in block.anchor_table.anchors[1:5]]
            print(f"  Mined    : {len(block.anchor_table.anchors) - 1} prefixes, e.g. {preview}")
        elif block.anchor_mode == AnchorMode.STRIDE8_PREFIX and block.anchor_table is not None:
            avg_prefix_len = sum(block.prefix_lens) / len(block.prefix_lens)
            print(
                f"  Stride-8 : {len(block.anchor_table.anchors)} anchors, "
                f"avg shared prefix = {avg_prefix_len:.1f}B"
            )

        if block.residual_mode == ResidualMode.SKELETON_NIBBLE16 and block.residual.skeleton:
            print(f"  Skeleton : '{block.residual.skeleton.pattern_str()}'")
            print(f"  Alphabet : {block.residual.alphabet!r} ({len(block.residual.alphabet)} chars -> 4b/char)")
            if block.residual.exceptions:
                print(f"  PFOR ex  : {block.residual.exceptions}")
        elif block.residual_mode in (ResidualMode.NIBBLE16, ResidualMode.RADIX64):
            bits_per_char = 4 if block.residual_mode == ResidualMode.NIBBLE16 else 6
            print(f"  Alphabet : {len(block.residual.alphabet)} chars -> {bits_per_char}b/char")
        elif block.residual_mode == ResidualMode.SYMBOL and block.residual.symbol_table:
            longest_phrases = sorted(
                [phrase for phrase in block.residual.symbol_table.phrases if len(phrase) >= 3],
                key=len,
                reverse=True,
            )[:6]
            print(f"  Top syms : {[phrase.decode('ascii', 'replace') for phrase in longest_phrases]}")

    verify_edge_cases()
    print("\nAll 8 regimes + edge cases passed 100% byte-exact decode_all() and O(1) decode_row() verification!")


if __name__ == "__main__":
    main()
