"""Shared mode enums and small helpers for the FRSE Python reference.

Mirrors the public enums in `src/page/layout.rs` / `src/codecs/symbol/mod.rs` and byte/wire
primitives in `src/util/bytes.rs` / `src/util/wire.rs`.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import IntEnum, StrEnum


class AnchorMode(StrEnum):
    """Stage 1 — 1-hop anchor frame mode (removes inter-row redundancy)."""

    WHOLE_DICTIONARY = "WholeDictionary"
    STRIDE8_PREFIX = "Stride8Prefix"
    PREFIX_DICTIONARY = "PrefixDictionary"
    DIRECT = "Direct"


class ResidualMode(StrEnum):
    """Stage 2 — uniform block residual codec, ordered by information-theoretic code rate."""

    EMPTY = "Empty"  # 0 bits/char
    SKELETON_NIBBLE16 = "SkeletonNibble16"  # < 4 bits/char
    NIBBLE16 = "Nibble16"  # 4 bits/char
    RADIX64 = "Radix64"  # 6 bits/char
    SYMBOL = "Symbol"  # variable bits/char (U8 / U12 phrase table)
    RAW = "Raw"  # 8 bits/char fallback


class SymbolWidth(IntEnum):
    """Code width of a zero-escape `SymbolTable` (`U8` = 1B/token, `U12` = 1.5B/token)."""

    U8 = 8
    U12 = 12


def lcp_len(left: bytes, right: bytes) -> int:
    """Longest common prefix length of two byte strings (`src/util/bytes.rs`)."""
    limit = min(len(left), len(right))
    pos = 0
    while pos < limit and left[pos] == right[pos]:
        pos += 1
    return pos


def ceil_div(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def _min_val_bytes(min_val: int) -> int:
    if min_val == 0:
        return 0
    if min_val <= 0xFF:
        return 1
    if min_val <= 0xFFFF:
        return 2
    return 4


def _for_group_bytes(group_len: int, min_val: int, max_val: int, non_min_count: int | None = None) -> int:
    max_delta = max_val - min_val
    bit_width = 0 if max_delta == 0 else max_delta.bit_length()
    dense_payload = ceil_div(group_len * bit_width, 8) if bit_width > 0 else 0
    payload = dense_payload
    if non_min_count is not None and bit_width > 0 and 0 < non_min_count < group_len:
        sparse_payload = 2 + non_min_count + ceil_div(non_min_count * bit_width, 8)
        if sparse_payload < dense_payload:
            payload = sparse_payload
    return 1 + _min_val_bytes(min_val) + payload


def packed_u32_wire_bytes(values: Sequence[int]) -> int:
    """Exact `PackedU32` (64-element dense/sparse FOR mini-block) wire byte length (`src/util/wire.rs`)."""
    count = len(values)
    if count == 0:
        return 0
    payload = 0
    for start in range(0, count, 64):
        group = values[start : start + 64]
        lo = min(group)
        hi = max(group)
        non_min = sum(1 for v in group if v != lo)
        payload += _for_group_bytes(len(group), lo, hi, non_min)
    return payload if count <= 64 else 4 + payload


def packed_u32_uniform_wire_bytes(count: int, min_val: int, max_val: int) -> int:
    """Estimated `PackedU32` wire bytes for `count` integers bounded in `[min_val, max_val]`."""
    if count == 0:
        return 0
    full_groups, rem = divmod(count, 64)
    payload = full_groups * _for_group_bytes(64, min_val, max_val)
    if rem > 0:
        payload += _for_group_bytes(rem, min_val, max_val)
    return payload if count <= 64 else 4 + payload
