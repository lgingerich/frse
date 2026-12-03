"""Shared mode enums and small helpers for the FRSE Python reference.

Mirrors the public enums in `src/block/mod.rs` / `src/codecs/symbol/mod.rs` and byte/wire
primitives in `src/util/bytes.rs` / `src/util/wire.rs`.
"""

from __future__ import annotations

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


def compact_width(max_value: int) -> int:
    """Wire byte width of a compact integer array: 1, 2, or 4 bytes (`src/util/wire.rs`)."""
    if max_value <= 0xFF:
        return 1
    if max_value <= 0xFFFF:
        return 2
    return 4


def ceil_div(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator
