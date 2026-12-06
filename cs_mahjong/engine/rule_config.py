"""Changsha Mahjong v1.0 deterministic rule configuration."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Tuple


@dataclass
class RuleConfig:
    """Complete parameter specification for Changsha Mahjong (v1.0 locked)."""

    rule_version: str = "1.0"

    # 1. Deck & Dealer
    total_tiles: int = 108
    dealer_keeps_on_draw: bool = True

    # 2. Opening hands (起手胡) & Mid-game Four-of-a-Kind (中途四喜)
    qishou_dasixi: bool = True
    qishou_banbanhu: bool = True
    qishou_queyise: bool = True
    qishou_liuliushun: bool = True
    qishou_jiejiegao: bool = False
    qishou_santong: bool = False
    zhongtu_sixi: bool = True
    zhongtu_liuliushun: bool = False
    qishou_base_score: int = 1
    qishou_dice_count: int = 2
    auto_claim_qishou: bool = True

    # 3. Turn actions & restrictions
    allow_tongpao: bool = True
    guoshou_hu_enabled: bool = True
    allow_guoshou_peng: bool = True       # Rule 3.5: 允许过手碰
    allow_chi_discard_same: bool = True   # Rule 3.6: 允许吃什么打什么

    # 4. Bu (补张) vs Kong (开杠)
    forbid_bu_on_last_tile: bool = True       # Rule 4.0: 剩最后 1 张不可补张/开杠
    bu_zimo_is_dahu: bool = False             # Rule 4.1: 补张自摸不触发杠上开花
    bu_qiang_is_dahu: bool = False            # Rule 4.1: 抢回头明补不升番
    kong_requires_tenpai: bool = True         # Rule 3.1 / 4.2.1: 除杠牌外必须听牌
    kong_locks_hand: bool = True              # Rule 4.2.1: 开杠后手牌锁定
    kong_must_continue_all: bool = True       # Rule 4.2.4: 一杠到底（明暗杠皆强制）
    kong_chain_no_upgrade: bool = True        # Rule 4.2.4: 连杠不升番不叠新牌型
    kong_use_physical_stack_dice: bool = True # Rule 4.2.2: 物理叠数摇骰翻牌
    kong_qiang_is_dahu: bool = True           # Rule 4.2.5 / 8.3: 抢回头明开杠算抢杠胡大胡

    # 5. Hand types & scoring bases
    xiaohu_base_score: int = 1
    dahu_base_score: int = 4
    dahu_stacking_mode: str = "linear"        # "linear" | "exponential"
    an_kong_breaks_quanqiuren: bool = True
    quanqiuren_requires_258: bool = False
    tianhu_dihu_enabled: bool = False

    # 6. Haidi (海底)
    haidi_requires_tenpai: bool = True        # Rule 6.2: 未听牌不可要海底
    haidi_tile_as_all_niao: bool = True       # Rule 6.3: 海底牌复制 N 张兼作全部鸟牌

    # 7. Niao (扎鸟), Piao (飘分) & Cap (封顶)
    niao_count: int = 2                       # Rule 7.2.1: 默认 2 只
    niao_hit_rule: str = "directional"        # "directional" (方位算鸟)
    niao_tongpao_anchor: str = "discarder"    # Rule 8.4: 通炮以点炮者为基准方位
    niao_calc_mode: str = "exponential"       # "exponential" (指数翻倍) | "linear_mult" (线性倍率)
    piao_enabled: bool = False                # Rule 7.3: 默认关闭，保留选项
    piao_choices: Tuple[int, ...] = (0, 1, 2, 3)
    max_score_cap: int = 32                   # Rule 7.4: 默认单局单家 32 分封顶

    # 8. RL Training variance-reduction toggle
    expected_niao_reward: bool = False

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RuleConfig":
        import yaml

        with open(path, "r", encoding="utf-8") as f:
            raw: dict[str, Any] = yaml.safe_load(f) or {}
        if "piao_choices" in raw and isinstance(raw["piao_choices"], list):
            raw["piao_choices"] = tuple(raw["piao_choices"])
        valid_keys = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in raw.items() if k in valid_keys}
        return cls(**filtered)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["piao_choices"] = list(self.piao_choices)
        return d
