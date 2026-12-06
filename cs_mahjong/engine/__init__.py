"""Changsha Mahjong v1.0 core engine exports."""

from .actions import NUM_ACTIONS, action_to_str
from .game_env import ChangshaMahjongEnv, Phase, PlayerState
from .hand_eval import (
    HuResult,
    MultiShantenResult,
    QishouHit,
    can_form_standard_melds,
    check_qishou_hu,
    compute_multi_shanten,
    evaluate_hu,
    get_waiting_tiles,
    is_tenpai,
)
from .melds import Meld, MeldType
from .rule_config import RuleConfig
from .scoring import score_hu, score_qishou_or_zhongtu
from .tiles import (
    NUM_TILE_TYPES,
    format_hand,
    is_258,
    parse_tile,
    parse_tiles,
    tile_rank,
    tile_suit,
    tile_to_cn,
    tiles_to_counts,
)
from .wall import PhysicalWall

__all__ = [
    "ChangshaMahjongEnv",
    "HuResult",
    "Meld",
    "MeldType",
    "MultiShantenResult",
    "NUM_ACTIONS",
    "NUM_TILE_TYPES",
    "Phase",
    "PhysicalWall",
    "PlayerState",
    "QishouHit",
    "RuleConfig",
    "action_to_str",
    "can_form_standard_melds",
    "check_qishou_hu",
    "compute_multi_shanten",
    "evaluate_hu",
    "format_hand",
    "get_waiting_tiles",
    "is_258",
    "is_tenpai",
    "parse_tile",
    "parse_tiles",
    "score_hu",
    "score_qishou_or_zhongtu",
    "tile_rank",
    "tile_suit",
    "tile_to_cn",
    "tiles_to_counts",
]
