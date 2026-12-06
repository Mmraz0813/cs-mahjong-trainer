"""Discrete action space encoding and decoding for Changsha Mahjong RL & UI.

Total action space size: 90
    0..26  : DISCARD(tile 0..26)
    27..53 : BU(tile 0..26)        # 暗补 / 明补 / 回头明补
    54..80 : KONG(tile 0..26)      # 暗开杠 / 明开杠 / 回头明开杠
    81     : CHI_LEFT              # target tile is leftmost (t, t+1, t+2)
    82     : CHI_MID               # target tile is middle   (t-1, t, t+1)
    83     : CHI_RIGHT             # target tile is rightmost(t-2, t-1, t)
    84     : PENG
    85     : HU
    86     : PASS
    87     : HAIDI_TAKE
    88     : HAIDI_PASS
    89     : ZHONGTU_SIXI          # 亮中途四喜
"""

from __future__ import annotations

from .tiles import NUM_TILE_TYPES, tile_to_cn

ACTION_DISCARD_BASE: int = 0
ACTION_BU_BASE: int = 27
ACTION_KONG_BASE: int = 54

ACTION_CHI_LEFT: int = 81
ACTION_CHI_MID: int = 82
ACTION_CHI_RIGHT: int = 83
ACTION_PENG: int = 84
ACTION_HU: int = 85
ACTION_PASS: int = 86
ACTION_HAIDI_TAKE: int = 87
ACTION_HAIDI_PASS: int = 88
ACTION_ZHONGTU_SIXI: int = 89

NUM_ACTIONS: int = 90


def discard_action(tile: int) -> int:
    return ACTION_DISCARD_BASE + tile


def bu_action(tile: int) -> int:
    return ACTION_BU_BASE + tile


def kong_action(tile: int) -> int:
    return ACTION_KONG_BASE + tile


def is_discard_action(action: int) -> bool:
    return ACTION_DISCARD_BASE <= action < ACTION_DISCARD_BASE + NUM_TILE_TYPES


def is_bu_action(action: int) -> bool:
    return ACTION_BU_BASE <= action < ACTION_BU_BASE + NUM_TILE_TYPES


def is_kong_action(action: int) -> bool:
    return ACTION_KONG_BASE <= action < ACTION_KONG_BASE + NUM_TILE_TYPES


def action_to_str(action: int) -> str:
    """Convert discrete action ID into human-readable Chinese text."""
    if is_discard_action(action):
        return f"打{tile_to_cn(action - ACTION_DISCARD_BASE)}"
    if is_bu_action(action):
        return f"补张({tile_to_cn(action - ACTION_BU_BASE)})"
    if is_kong_action(action):
        return f"开杠({tile_to_cn(action - ACTION_KONG_BASE)})"
    mapping = {
        ACTION_CHI_LEFT: "左吃",
        ACTION_CHI_MID: "中吃",
        ACTION_CHI_RIGHT: "右吃",
        ACTION_PENG: "碰",
        ACTION_HU: "胡",
        ACTION_PASS: "过",
        ACTION_HAIDI_TAKE: "要海底",
        ACTION_HAIDI_PASS: "不要海底",
        ACTION_ZHONGTU_SIXI: "中途四喜",
    }
    return mapping.get(action, f"UNKNOWN({action})")
