"""Quick CLI demo: inspect ShantenEVAgent's top-5 white-box recommendations for any Changsha hand.

Example:
    .venv/bin/python scripts/demo_heqie.py "123m 456m 789p 55p 23s 9s"
"""

from __future__ import annotations

import sys

from cs_mahjong.ai.heuristics import ShantenEVAgent
from cs_mahjong.engine import (
    ChangshaMahjongEnv,
    Phase,
    RuleConfig,
    action_to_str,
    format_hand,
    parse_tiles,
    tiles_to_counts,
)


def main() -> None:
    hand_str = sys.argv[1] if len(sys.argv) > 1 else "123m 456m 789p 55p 23s 9s"
    env = ChangshaMahjongEnv(RuleConfig(auto_claim_qishou=False), seed=0)
    env.reset(dealer=0)
    env.players[0].hand = tiles_to_counts(parse_tiles(hand_str))
    env.phase = Phase.TURN_ACTION
    env.active_agent = 0
    env.current_player = 0

    agent = ShantenEVAgent()
    diags = agent.analyze_legal_actions(env, 0)

    print(f"当前手牌: {format_hand(env.players[0].hand)}")
    print("-" * 72)
    for rank, d in enumerate(diags[:5], start=1):
        print(
            f"#{rank} {action_to_str(d.action):<8} | "
            f"EV={d.total_ev:+6.2f} (攻={d.offensive_ev:5.2f}, 险=-{d.danger_cost:4.2f}) | "
            f"{d.best_path} ({d.best_shanten}向听, 进张{d.ukeire}) | {'; '.join(d.reasons)}"
        )


if __name__ == "__main__":
    main()
