"""Changsha Mahjong Heqie (何切) Drill Generator.

Produces realistic, pedagogically focused Changsha Mahjong decision puzzles across 4 topics:
1. `258`       : 258 做将与牌效抉择 (keeping sole 258 pair vs max ukeire)
2. `dahu`      : 小胡转大胡转折点 (将将胡 / 清一色 / 七小对 / 碰碰胡)
3. `defense`   : 对手明牌清一色/将将胡/开杠锁牌的防守读牌
4. `kong_haidi`: 开杠摇两张 vs 补张/稳打 与 海底听牌抉择
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import uuid
import numpy as np

from ..engine.actions import ACTION_DISCARD_BASE, action_to_str, is_discard_action
from ..engine.game_env import ChangshaMahjongEnv, Phase
from ..engine.melds import Meld, MeldType
from ..engine.rule_config import RuleConfig
from ..engine.tiles import counts_to_tiles, parse_tile, parse_tiles, tile_to_cn, tiles_to_counts
from ..engine.wall import PhysicalWall
from .analyzer import CoachAnalyzer


@dataclass
class DrillQuestion:
    drill_id: str
    category: str
    category_cn: str
    title: str
    scenario_desc: str
    env: ChangshaMahjongEnv
    seat: int
    legal_actions: List[int]


CURATED_DRILLS: List[Dict[str, Any]] = [
    {
        "category": "258",
        "category_cn": "258 做将与牌效",
        "title": "经典 258 留将抉择",
        "scenario": "中盘第 6 巡，三家均未显露明显大胡。你手握一对五筒（唯一 258 将）与多组顺子搭子，选出听牌最快、进张最宽的一张牌。",
        "hand": "123m 456m 55p 789p 23s 9s",
        "melds": [],
        "wall_rem": 34,
        "opp_melds": {},
        "opp_discards": {1: "1m 9m 1s 8s", 2: "9p 1p 4m", 3: "1s 9s 3m"},
    },
    {
        "category": "258",
        "category_cn": "258 做将与牌效",
        "title": "双面搭子 vs 唯一 258 将保护",
        "scenario": "早中盘余牌充足。注意检查你的将牌是否满足长沙麻将平胡硬约束（2/5/8），不要误拆唯一将牌导致倒退向听！",
        "hand": "234m 678m 345p 88p 46s 9s",
        "melds": [],
        "wall_rem": 38,
        "opp_melds": {},
        "opp_discards": {1: "1p 9m 1s", 2: "9s 1m", 3: "9p 7s"},
    },
    {
        "category": "dahu",
        "category_cn": "小胡转大胡",
        "title": "将将胡满听机会",
        "scenario": "起手 2/5/8 极其集中！长沙麻将【将将胡】无需顺子刻子成型、14 张全 258 直接胡大胡（基础 4 分起）。你会怎么切？",
        "hand": "22558m 2588p 2258s 9s",
        "melds": [],
        "wall_rem": 30,
        "opp_melds": {},
        "opp_discards": {1: "1m 9p 3s 7s", 2: "4m 6p 1s", 3: "3m 7m 9s"},
    },
    {
        "category": "dahu",
        "category_cn": "小胡转大胡",
        "title": "清一色大胡胚子取舍",
        "scenario": "万子高度集中且已有一副万子顺子副露。果断舍弃异色杂牌冲击【清一色】（免 258 将且基础 4 分），还是留着杂牌拖慢节奏？",
        "hand": "12345678m 22m 7p",
        "melds": [("CHI", "3m 4m 5m", 3)],
        "wall_rem": 28,
        "opp_melds": {},
        "opp_discards": {1: "9p 1s 8s 7p", 2: "2s 9s 4p", 3: "6p 3s 5s"},
    },
    {
        "category": "dahu",
        "category_cn": "小胡转大胡",
        "title": "豪华七小对冲刺",
        "scenario": "手里对子极多且暗藏四张相同牌，长沙麻将豪华七小对可叠加线性大胡（8 分起且免 258 将）。精准切掉最无用的孤张！",
        "hand": "2222m 44p 66p 88s 33s 7m 1s",
        "melds": [],
        "wall_rem": 32,
        "opp_melds": {},
        "opp_discards": {1: "1m 9m 9p", 2: "1p 9s 5m", 3: "7s 5p 3m"},
    },
    {
        "category": "defense",
        "category_cn": "大胡读牌防守",
        "title": "下家三副露明牌万子清一色！",
        "scenario": "残局仅剩 12 张牌！下家已连续碰/吃 3 副全万子副露，且牌河全丢筒条，极高概率已听清一色大胡。手里两张废牌【4万】与【9条】，该如何防守？",
        "hand": "123p 456p 55p 23s 67s 4m 9s",
        "melds": [],
        "wall_rem": 12,
        "opp_melds": {
            1: [("PENG", "1m 1m 1m", 2), ("CHI", "2m 3m 4m", 0), ("PENG", "7m 7m 7m", 3)]
        },
        "opp_discards": {1: "9s 1p 9p 8s 7s 3p", 2: "1s 9p 6s", 3: "9s 2p 8p"},
    },
    {
        "category": "defense",
        "category_cn": "大胡读牌防守",
        "title": "对家连续碰 258 疑似将将胡！",
        "scenario": "中后期余牌 14 张，对家接连碰出【二万】【八筒】【五条】三副全 258 副露，明显直奔将将胡大胡（甚至全球人）。你的手牌还在 1 向听，哪张牌绝不能乱甩？",
        "hand": "123m 456m 123p 789s 5p 9p",
        "melds": [],
        "wall_rem": 14,
        "opp_melds": {
            2: [("PENG", "2m 2m 2m", 1), ("PENG", "8p 8p 8p", 3), ("PENG", "5s 5s 5s", 0)]
        },
        "opp_discards": {1: "1s 9p 7p 3m", 2: "1m 9m 1p 9p 3s 7s", 3: "9p 4s 6s"},
    },
    {
        "category": "kong_haidi",
        "category_cn": "开杠与海底抉择",
        "title": "听两面好牌：开杠摇两张 vs 补张/稳打",
        "scenario": "中盘余牌充足，你已碰【三万】且摸到第 4 张三万，去掉三万后手牌稳听【一四条】两面 8 张好牌！在长沙麻将里，你选择开杠摇两张搏杠上开花、补张，还是直接打三万？",
        "hand": "123m 456m 55p 23s 3m",
        "melds": [("PENG", "3m 3m 3m", 2)],
        "wall_rem": 34,
        "opp_melds": {},
        "opp_discards": {1: "9m 1p 9p 7s", 2: "8m 9s 6p", 3: "7m 1p 8s"},
    },
]


class DrillGenerator:
    """Generates curated & procedural Changsha Mahjong Heqie drills."""

    def __init__(self, coach: CoachAnalyzer) -> None:
        self.coach = coach
        self.rng = np.random.default_rng()
        self._active_drills: Dict[str, DrillQuestion] = {}
        self._curated_cursor: int = 0

    def next_drill(self, category: str = "all") -> DrillQuestion:
        """Create a new drill question in `category` ('all'|'258'|'dahu'|'defense'|'kong_haidi')."""
        pool = [d for d in CURATED_DRILLS if category == "all" or d["category"] == category]

        # Mix curated classics with procedural real-game midgame positions (when category=='all' or '258')
        use_procedural = (not pool) or (category in ("all", "258") and float(self.rng.random()) < 0.35)
        if use_procedural:
            q = self._generate_procedural_drill(category)
        else:
            spec = pool[self._curated_cursor % len(pool)]
            self._curated_cursor += 1
            q = self._build_curated_drill(spec)

        # Keep bounded cache of active drills
        if len(self._active_drills) > 100:
            oldest = next(iter(self._active_drills))
            self._active_drills.pop(oldest, None)
        self._active_drills[q.drill_id] = q
        return q

    def get_drill(self, drill_id: str) -> Optional[DrillQuestion]:
        return self._active_drills.get(drill_id)

    def _build_curated_drill(self, spec: Dict[str, Any]) -> DrillQuestion:
        cfg = RuleConfig(auto_claim_qishou=False)
        env = ChangshaMahjongEnv(cfg, seed=int(self.rng.integers(1, 100000)))
        env.reset(dealer=0)

        env.players[0].hand = tiles_to_counts(parse_tiles(spec["hand"]))
        env.players[0].melds = [
            Meld(MeldType[m_type], tuple(parse_tiles(m_tiles)), from_p)
            for m_type, m_tiles, from_p in spec.get("melds", [])
        ]
        for s_idx in (1, 2, 3):
            env.players[s_idx].melds = [
                Meld(MeldType[m_type], tuple(parse_tiles(m_tiles)), from_p)
                for m_type, m_tiles, from_p in spec.get("opp_melds", {}).get(s_idx, [])
            ]
            disc_str = spec.get("opp_discards", {}).get(s_idx, "")
            env.players[s_idx].discards = parse_tiles(disc_str) if disc_str else []

        env.wall = PhysicalWall(tiles=[0] * int(spec["wall_rem"]))
        env.phase = Phase.TURN_ACTION
        env.active_agent = 0
        env.current_player = 0

        mask = env.get_legal_actions_mask(0)
        legal = np.flatnonzero(mask).tolist()

        return DrillQuestion(
            drill_id=uuid.uuid4().hex[:10],
            category=spec["category"],
            category_cn=spec["category_cn"],
            title=spec["title"],
            scenario_desc=spec["scenario"],
            env=env,
            seat=0,
            legal_actions=legal,
        )

    def _generate_procedural_drill(self, category: str) -> DrillQuestion:
        """Simulate a fresh game with white-box EV agents and freeze an interesting midgame turn."""
        cfg = RuleConfig(auto_claim_qishou=True)
        for _ in range(12):
            env = ChangshaMahjongEnv(cfg, seed=int(self.rng.integers(1, 1_000_000)))
            env.reset(dealer=0)
            target_turn = int(self.rng.integers(10, 26))
            steps = 0
            while not env.done and steps < target_turn:
                act = self.coach.ev_agent.select_action(env, env.active_agent)
                env.step(act)
                steps += 1
            if not env.done and env.phase == Phase.TURN_ACTION:
                seat = env.active_agent
                diags = self.coach.ev_agent.analyze_legal_actions(env, seat)
                # Ensure a meaningful EV gap exists between top choice and mediocre choice
                if len(diags) >= 3 and (diags[0].total_ev - diags[2].total_ev) >= 0.35:
                    mask = env.get_legal_actions_mask(seat)
                    return DrillQuestion(
                        drill_id=uuid.uuid4().hex[:10],
                        category="258" if category == "all" else category,
                        category_cn="实战随机何切",
                        title=f"实战中盘何切（余牌 {env.wall.remaining} 张）",
                        scenario_desc="本局截取自真实模拟牌局：请结合 258 做将约束、大胡潜力和三家牌河副露，选出期望收益最高的一手！",
                        env=env,
                        seat=seat,
                        legal_actions=np.flatnonzero(mask).tolist(),
                    )
        # Fallback to curated
        return self._build_curated_drill(CURATED_DRILLS[0])

    def serialize_drill(self, q: DrillQuestion) -> Dict[str, Any]:
        env = q.env
        me = env.players[q.seat]
        opponents = []
        rel_names = {1: "下家（东）", 2: "对家（北）", 3: "上家（西）"}
        for rel in (1, 2, 3):
            s_idx = (q.seat + rel) % 4
            ps = env.players[s_idx]
            opponents.append({
                "rel": rel,
                "name": rel_names[rel],
                "melds": [{"type": m.meld_type.name, "tiles": list(m.tiles)} for m in ps.melds],
                "discards": list(ps.discards),
                "is_kong_locked": ps.is_kong_locked,
                "qishou_hits": list(ps.qishou_hits),
            })

        return {
            "drill_id": q.drill_id,
            "category": q.category,
            "category_cn": q.category_cn,
            "title": q.title,
            "scenario_desc": q.scenario_desc,
            "wall_remaining": env.wall.remaining,
            "hand_tiles": counts_to_tiles(me.hand),
            "melds": [{"type": m.meld_type.name, "tiles": list(m.tiles)} for m in me.melds],
            "discards": list(me.discards),
            "opponents": opponents,
            "legal_actions": [
                {
                    "action": a,
                    "label": action_to_str(a),
                    "is_discard": is_discard_action(a),
                    "tile": (a - ACTION_DISCARD_BASE) if is_discard_action(a) else None,
                }
                for a in q.legal_actions
            ],
        }
