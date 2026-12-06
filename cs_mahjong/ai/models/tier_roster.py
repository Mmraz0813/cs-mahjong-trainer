"""5-Tier Changsha Mahjong AI Roster (菜鸟/普通/中等/高手/大师) & Elo Calibration Tournament.

Automatically resolves the 5 milestone checkpoints produced during one SL + RL run:
    Lv.1 菜鸟 (rookie) : sl/tier1_rookie.pt  + temperature=1.80
    Lv.2 普通 (normal) : sl/tier2_normal.pt  + temperature=1.30
    Lv.3 中等 (medium) : sl/tier3_medium.pt  + greedy=True (or ShantenEVAgent fallback)
    Lv.4 高手 (expert) : rl/tier4_expert.pt  + temperature=0.70
    Lv.5 大师 (master) : rl/tier5_master.pt  + greedy=True (T -> 0)

CLI Elo Calibration Usage:
    python -m cs_mahjong.ai.models.tier_roster \
        --ckpt-root "/content/drive/MyDrive/CS MAJONG/checkpoints" \
        --games 200 --device cuda
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from ...engine.game_env import ChangshaMahjongEnv
from ...engine.rule_config import RuleConfig
from ..heuristics.shanten_ev_agent import ShantenEVAgent
from .changsha_net import NeuralPolicyAgent


@dataclass(frozen=True)
class TierSpec:
    tier_id: str
    label_cn: str
    rel_ckpt: str
    greedy: bool
    temperature: float
    epsilon: float
    description: str


TIER_SPECS: Tuple[TierSpec, ...] = (
    TierSpec("rookie", "Lv.1 菜鸟", "sl/tier1_rookie.pt", False, 3.20, 0.22, "刚学会凑搭子，常忘留258、少防炮"),
    TierSpec("normal", "Lv.2 普通", "sl/tier2_normal.pt", False, 2.00, 0.08, "懂基础258平胡，大胡与防守偏弱"),
    TierSpec("medium", "Lv.3 中等", "sl/tier3_medium.pt", True, 1.00, 0.00, "懂五路牌效与基础副露读牌（线下熟手）"),
    TierSpec("expert", "Lv.4 高手", "rl/tier4_expert.pt", False, 0.80, 0.00, "RL中阶进化，具备残局兜牌与开杠风控"),
    TierSpec("master", "Lv.5 大师", "master/tier5_master.pt", True, 1.00, 0.00, "95%纯顶尖自博弈终极满血大师"),
)


class TierPlayer:
    """Unified playable wrapper for any of the 5 AI difficulty tiers."""

    def __init__(
        self,
        spec: TierSpec,
        neural: Optional[NeuralPolicyAgent] = None,
        fallback_ev: Optional[ShantenEVAgent] = None,
    ) -> None:
        self.spec = spec
        self.neural = neural
        self.fallback_ev = fallback_ev

    def select_action(self, env: ChangshaMahjongEnv, seat: int, rng: np.random.Generator) -> int:
        if self.neural is not None:
            mask = env.get_legal_actions_mask(seat)
            legal = np.flatnonzero(mask)
            if len(legal) > 1 and self.spec.epsilon > 0.0 and float(rng.random()) < self.spec.epsilon:
                # Never randomly skip HU even for rookies
                if mask[85]:
                    return 85
                return int(rng.choice(legal))
            return self.neural.select_action(
                env,
                seat=seat,
                greedy=self.spec.greedy,
                temperature=self.spec.temperature,
                rng=rng,
            )
        assert self.fallback_ev is not None
        return self.fallback_ev.select_action(env, seat)


def load_tier_roster(
    ckpt_root: str | Path,
    device: str | torch.device = "cpu",
    allow_whitebox_fallback: bool = True,
) -> Dict[str, TierPlayer]:
    """Load all available tiers from `ckpt_root` (`sl/`, `rl/`, and `master/` subdirectories)."""
    root = Path(ckpt_root)
    roster: Dict[str, TierPlayer] = {}

    for spec in TIER_SPECS:
        p = root / spec.rel_ckpt
        # Fallback for master -> rl/tier5_master.pt if master sprint not yet run
        if not p.exists() and spec.tier_id == "master":
            p = root / "rl/tier5_master.pt"
        if p.exists():
            agent = NeuralPolicyAgent.from_checkpoint(str(p), device=device)
            roster[spec.tier_id] = TierPlayer(spec=spec, neural=agent)
        elif allow_whitebox_fallback and spec.tier_id == "medium":
            roster[spec.tier_id] = TierPlayer(spec=spec, fallback_ev=ShantenEVAgent())

    return roster


def run_elo_tournament(
    roster: Dict[str, TierPlayer],
    num_games: int = 200,
    rule_config: Optional[RuleConfig] = None,
    seed: int = 2026,
) -> List[Dict[str, float | str]]:
    """Run mixed 4-seat tables across all loaded tiers and compute Elo + Mahjong KPIs."""
    tier_ids = [s.tier_id for s in TIER_SPECS if s.tier_id in roster]
    if len(tier_ids) < 2:
        raise ValueError(f"Need at least 2 tiers to run Elo tournament, found {tier_ids}")

    cfg = rule_config if rule_config is not None else RuleConfig(expected_niao_reward=True)
    env = ChangshaMahjongEnv(cfg, seed=seed)
    rng = np.random.default_rng(seed)

    elo: Dict[str, float] = {tid: 1500.0 for tid in tier_ids}
    games_played: Dict[str, int] = {tid: 0 for tid in tier_ids}
    total_score: Dict[str, float] = {tid: 0.0 for tid in tier_ids}
    wins: Dict[str, int] = {tid: 0 for tid in tier_ids}
    dahu_wins: Dict[str, int] = {tid: 0 for tid in tier_ids}
    deal_ins: Dict[str, int] = {tid: 0 for tid in tier_ids}

    k_factor = 16.0

    for g in range(num_games):
        # Sample 4 tiers with replacement (ensure at least 2 distinct tiers)
        table_tiers = [tier_ids[int(x)] for x in rng.integers(0, len(tier_ids), size=4)]
        if len(set(table_tiers)) == 1:
            table_tiers[0] = tier_ids[(tier_ids.index(table_tiers[0]) + 1) % len(tier_ids)]

        env.reset(dealer=g % 4)
        while not env.done:
            s = env.active_agent
            tid = table_tiers[s]
            act = roster[tid].select_action(env, s, rng)
            env.step(act)

        scores = env.round_scores
        for s in range(4):
            tid = table_tiers[s]
            games_played[tid] += 1
            total_score[tid] += float(scores[s])
            if s in env.winners:
                wins[tid] += 1
                if env.win_details[s].is_dahu:
                    dahu_wins[tid] += 1
            if env.loser is not None and env.loser == s:
                deal_ins[tid] += 1

        # Pairwise Elo update based on score ordering in this round
        deltas_elo: Dict[str, float] = {tid: 0.0 for tid in set(table_tiers)}
        for i in range(4):
            for j in range(i + 1, 4):
                ti, tj = table_tiers[i], table_tiers[j]
                if ti == tj:
                    continue
                if scores[i] > scores[j] + 1e-6:
                    s_ij = 1.0
                elif scores[j] > scores[i] + 1e-6:
                    s_ij = 0.0
                else:
                    s_ij = 0.5
                e_ij = 1.0 / (1.0 + 10.0 ** ((elo[tj] - elo[ti]) / 400.0))
                d = (k_factor / 3.0) * (s_ij - e_ij)
                deltas_elo[ti] += d
                deltas_elo[tj] -= d
        for tid, d in deltas_elo.items():
            elo[tid] += d

    rows: List[Dict[str, float | str]] = []
    for spec in TIER_SPECS:
        tid = spec.tier_id
        if tid not in roster:
            continue
        gp = max(1, games_played[tid])
        rows.append(
            {
                "tier_id": tid,
                "label": spec.label_cn,
                "elo": round(elo[tid], 1),
                "games": gp,
                "avg_score": round(total_score[tid] / gp, 3),
                "win_rate": round(100.0 * wins[tid] / gp, 1),
                "dahu_rate": round(100.0 * dahu_wins[tid] / max(1, wins[tid]), 1) if wins[tid] > 0 else 0.0,
                "deal_in_rate": round(100.0 * deal_ins[tid] / gp, 1),
            }
        )
    rows.sort(key=lambda r: float(r["elo"]), reverse=True)
    return rows


def main() -> None:
    import json

    parser = argparse.ArgumentParser(description="5-Tier Changsha Mahjong AI Elo Calibration Tournament")
    parser.add_argument("--ckpt-root", type=str, required=True, help="Root checkpoints directory containing sl/ and rl/")
    parser.add_argument("--games", type=int, default=200, help="Number of mixed 4-player rounds")
    parser.add_argument("--save-json", type=str, default=None, help="Optional path to save Elo leaderboard JSON")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    dev = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    roster = load_tier_roster(args.ckpt_root, device=dev)
    print(f"[Elo] Loaded tiers: {[roster[k].spec.label_cn for k in roster]} on {dev}")
    rows = run_elo_tournament(roster, num_games=args.games, seed=args.seed)

    print("\n=== 长沙麻将 5 级 AI 天梯定级榜 ===")
    print(f"{'等级':<12} | {'Elo':>6} | {'场均净分':>8} | {'胡牌率':>6} | {'大胡占比':>8} | {'放铳率':>6} | {'局数':>4}")
    print("-" * 70)
    for r in rows:
        print(
            f"{str(r['label']):<10} | {float(r['elo']):>6.1f} | {float(r['avg_score']):>+8.2f} | "
            f"{float(r['win_rate']):>5.1f}% | {float(r['dahu_rate']):>7.1f}% | "
            f"{float(r['deal_in_rate']):>5.1f}% | {int(r['games']):>4d}"
        )

    if args.save_json:
        out_p = Path(args.save_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"games": args.games, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[Elo] Saved leaderboard JSON -> {out_p}")


if __name__ == "__main__":
    main()
