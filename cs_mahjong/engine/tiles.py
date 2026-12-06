"""Tile encoding and utility helpers for 108-tile Changsha Mahjong.

Tile IDs (0..26):
    0..8   -> 1万..9万 (1m..9m)
    9..17  -> 1筒..9筒 (1p..9p)
    18..26 -> 1条..9条 (1s..9s)
"""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple
import numpy as np

NUM_TILE_TYPES: int = 27
TOTAL_TILES: int = 108

SUIT_NAMES_CN: Tuple[str, str, str] = ("万", "筒", "条")
SUIT_CODES: Tuple[str, str, str] = ("m", "p", "s")

# 2, 5, 8 in each suit (0-indexed ranks 1, 4, 7)
IS_258_TUPLE: Tuple[bool, ...] = tuple(((t % 9) + 1) in (2, 5, 8) for t in range(NUM_TILE_TYPES))
IS_258_ARRAY: np.ndarray = np.array(IS_258_TUPLE, dtype=np.bool_)
TILES_258: Tuple[int, ...] = tuple(t for t in range(NUM_TILE_TYPES) if IS_258_TUPLE[t])

_CODE_TO_TILE = {
    f"{rank}{code}": suit * 9 + (rank - 1)
    for suit, code in enumerate(SUIT_CODES)
    for rank in range(1, 10)
}
_CN_TO_TILE = {
    f"{rank}{cn}": suit * 9 + (rank - 1)
    for suit, cn in enumerate(SUIT_NAMES_CN)
    for rank in range(1, 10)
}


def tile_suit(tile: int) -> int:
    """Return suit index: 0=万(m), 1=筒(p), 2=条(s)."""
    return tile // 9


def tile_rank(tile: int) -> int:
    """Return 1-based tile rank (1..9)."""
    return (tile % 9) + 1


def is_258(tile: int) -> bool:
    """Return True if tile rank is 2, 5, or 8."""
    return IS_258_TUPLE[tile]


def tile_to_cn(tile: int) -> str:
    """Convert tile ID to Chinese label, e.g. 0 -> '1万'."""
    return f"{tile_rank(tile)}{SUIT_NAMES_CN[tile_suit(tile)]}"


def tile_to_code(tile: int) -> str:
    """Convert tile ID to ASCII code, e.g. 0 -> '1m'."""
    return f"{tile_rank(tile)}{SUIT_CODES[tile_suit(tile)]}"


def parse_tile(token: str) -> int:
    """Parse a single tile token like '2m', '5p', '8条' into tile ID 0..26."""
    tok = token.strip().lower()
    if tok in _CODE_TO_TILE:
        return _CODE_TO_TILE[tok]
    if tok in _CN_TO_TILE:
        return _CN_TO_TILE[tok]
    raise ValueError(f"Unknown tile token: {token!r}")


def parse_tiles(text: str) -> List[int]:
    """Parse space-separated or compact notation like '1m 2m 3m 55p' or '123m 55p 888s'."""
    tiles: List[int] = []
    for raw in text.replace(",", " ").split():
        tok = raw.strip().lower()
        if not tok:
            continue
        if tok in _CODE_TO_TILE:
            tiles.append(_CODE_TO_TILE[tok])
            continue
        if tok in _CN_TO_TILE:
            tiles.append(_CN_TO_TILE[tok])
            continue
        # Compact suit notation, e.g. "123m" or "258条"
        suffix = tok[-1]
        if suffix in SUIT_CODES:
            suit = SUIT_CODES.index(suffix)
            digits = tok[:-1]
        elif suffix in SUIT_NAMES_CN:
            suit = SUIT_NAMES_CN.index(suffix)
            digits = tok[:-1]
        else:
            raise ValueError(f"Cannot parse tile token: {raw!r}")
        for ch in digits:
            if ch < "1" or ch > "9":
                raise ValueError(f"Invalid rank digit {ch!r} in {raw!r}")
            tiles.append(suit * 9 + (ord(ch) - ord("1")))
    return tiles


def tiles_to_counts(tiles: Iterable[int]) -> np.ndarray:
    """Convert iterable of tile IDs into a length-27 int8 count vector."""
    counts = np.zeros(NUM_TILE_TYPES, dtype=np.int8)
    for t in tiles:
        counts[int(t)] += 1
    return counts


def counts_to_tiles(counts: Sequence[int] | np.ndarray) -> List[int]:
    """Expand length-27 count vector into a sorted list of tile IDs."""
    out: List[int] = []
    for t in range(NUM_TILE_TYPES):
        c = int(counts[t])
        if c > 0:
            out.extend([t] * c)
    return out


def format_hand(counts: Sequence[int] | np.ndarray, use_cn: bool = True) -> str:
    """Pretty-print a count vector grouped by suit."""
    parts: List[str] = []
    suffixes = SUIT_NAMES_CN if use_cn else SUIT_CODES
    for s in range(3):
        digits = []
        for r in range(9):
            c = int(counts[s * 9 + r])
            if c > 0:
                digits.append(str(r + 1) * c)
        if digits:
            parts.append("".join(digits) + suffixes[s])
    return " ".join(parts) if parts else "(空)"
