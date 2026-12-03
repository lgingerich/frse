"""Minimal, pure-Python educational package implementing FRSE's core algorithms."""

from .block import AnchorTable, MiniFrseBlock, encode_block
from .common import AnchorMode, ResidualMode, SymbolWidth
from .mini_block import MiniBlockIds
from .radix import SkeletonTemplate
from .residual import ResidualData, encode_residuals
from .select import AnchorChoice, AnchorSample, collect_anchor_sample, mine_frequent_prefixes, select_anchor_mode
from .symbol import SymbolTable, train_symbol_table

__all__ = [
    "AnchorChoice",
    "AnchorMode",
    "AnchorSample",
    "AnchorTable",
    "MiniBlockIds",
    "MiniFrseBlock",
    "ResidualData",
    "ResidualMode",
    "SkeletonTemplate",
    "SymbolTable",
    "SymbolWidth",
    "collect_anchor_sample",
    "encode_block",
    "encode_residuals",
    "mine_frequent_prefixes",
    "select_anchor_mode",
    "train_symbol_table",
]
