"""Meld representations for Changsha Mahjong."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Tuple

from .tiles import is_258, tile_suit, tile_to_cn


class MeldType(IntEnum):
    CHI = 0          # 吃 (3 tiles, sequence)
    PENG = 1         # 碰 (3 identical tiles)
    BU_MING = 2      # 明补张 (from opponent discard)
    BU_AN = 3        # 暗补张 (from own hand)
    BU_HUITOU = 4    # 回头明补张 (upgraded from PENG)
    KONG_MING = 5    # 明开杠 (from opponent discard)
    KONG_AN = 6      # 暗开杠 (from own hand)
    KONG_HUITOU = 7  # 回头明开杠 (upgraded from PENG)


@dataclass(frozen=True)
class Meld:
    """An exposed or concealed meld belonging to a player."""

    meld_type: MeldType
    tiles: Tuple[int, ...]
    from_player: int  # -1 if self (暗补/暗杠), else seat index 0..3
    called_tile: int = -1  # Exact tile claimed from discard (e.g. eaten tile for CHI)

    @property
    def is_chi(self) -> bool:
        return self.meld_type == MeldType.CHI

    @property
    def is_peng(self) -> bool:
        return self.meld_type == MeldType.PENG

    @property
    def is_bu(self) -> bool:
        return self.meld_type in (MeldType.BU_MING, MeldType.BU_AN, MeldType.BU_HUITOU)

    @property
    def is_kong(self) -> bool:
        return self.meld_type in (MeldType.KONG_MING, MeldType.KONG_AN, MeldType.KONG_HUITOU)

    @property
    def is_quad(self) -> bool:
        return self.is_bu or self.is_kong

    @property
    def is_concealed(self) -> bool:
        return self.meld_type in (MeldType.BU_AN, MeldType.KONG_AN)

    @property
    def suit(self) -> int:
        return tile_suit(self.tiles[0])

    @property
    def all_258(self) -> bool:
        return all(is_258(t) for t in self.tiles)

    def __str__(self) -> str:
        t_str = "".join(tile_to_cn(t) for t in self.tiles)
        return f"{self.meld_type.name}({t_str})"
