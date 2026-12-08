"""FastAPI backend for 《长沙麻将训练器》 Interactive Table & Personal AI Coach.

Supports:
- Live 4-player Changsha Mahjong (v1.0) sparring table against selectable AI tiers
  (auto-detects trained Colab checkpoints in `checkpoints/` + built-in white-box EV bots)
- Real-time 5-path shanten telemetry, per-tile danger heatmap & Top-3 EV coach hints
- Blunder interception (红灯恶手弹窗拦截 -> 悔棋重选 / 坚持打出) & full Undo stack
- Post-game NAGA/Mortal-style full hand review report
- Changsha Heqie (何切) Drill Studio across 4 curated + procedural topics
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from cs_mahjong.ai.heuristics import ShantenEVAgent
from cs_mahjong.ai.models.changsha_net import NeuralPolicyAgent
from cs_mahjong.ai.models.tier_roster import TIER_SPECS, TierPlayer, load_tier_roster
from cs_mahjong.coach import CoachAnalyzer, DrillGenerator, TurnRecord
from cs_mahjong.engine import (
    ChangshaMahjongEnv,
    Phase,
    RuleConfig,
    action_to_str,
    format_hand,
    tile_to_cn,
)
from cs_mahjong.engine.actions import (
    ACTION_DISCARD_BASE,
    is_discard_action,
)
from cs_mahjong.engine.tiles import counts_to_tiles

APP_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = APP_ROOT.parent
STATIC_DIR = APP_ROOT / "static"
CKPT_ROOT = PROJECT_ROOT / "checkpoints"
RULE_YAML = PROJECT_ROOT / "configs" / "rule_v1.yaml"

app = FastAPI(title="长沙麻将私人教练与交互式牌桌", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# Global AI Roster (All Historical & Latest Neural Models + White-Box EV Bots)
# ---------------------------------------------------------------------------

EXTRA_NEURAL_SPECS = [
    ("master_v3", "Lv.6 雀圣 · Master v3 (最新)", "雀圣v3", "master_v3/tier5_master.pt", True, 1.0, 0.0, "latest"),
    ("master_v2_90", "历史镜像 · Master v2 (Iter 90 · Elo1581)", "镜像v2-90", "archive/master_v2_iter90.pt", True, 1.0, 0.0, "archive"),
    ("sprint_v1", "历史镜像 · Master Sprint v1 (Iter 15)", "镜像v1-15", "archive/sprint_v1_best.pt", True, 1.0, 0.0, "archive"),
    ("rl_v1", "历史镜像 · 早期 RL v1 (Iter 60)", "早期RL", "archive/rl_v1_master.pt", True, 1.0, 0.0, "archive"),
]

MODEL_SHORT_LABELS: Dict[str, str] = {
    "master_v3": "雀圣v3",
    "master": "大师v2",
    "master_v2_90": "v2-90",
    "sprint_v1": "v1-15",
    "rl_v1": "早期RL",
    "expert": "高手Lv4",
    "medium": "中等Lv3",
    "normal": "普通Lv2",
    "rookie": "菜鸟Lv1",
    "wb_aggressive": "白盒大胡",
    "wb_ev": "白盒EV",
    "wb_rookie": "白盒新手",
}


def _init_ai_ecosystem():
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:
        pass
    from cs_mahjong.ai.models.tier_roster import TierSpec

    roster: Dict[str, TierPlayer] = {}
    if CKPT_ROOT.exists():
        try:
            roster = load_tier_roster(CKPT_ROOT, device="cpu", allow_whitebox_fallback=False)
        except Exception:
            roster = {}

        for tid, label_cn, _short, rel_p, greedy, temp, eps, _grp in EXTRA_NEURAL_SPECS:
            p = CKPT_ROOT / rel_p
            if p.exists():
                try:
                    agent = NeuralPolicyAgent.from_checkpoint(str(p), device="cpu")
                    spec = TierSpec(tid, label_cn, rel_p, greedy, temp, eps, label_cn)
                    roster[tid] = TierPlayer(spec=spec, neural=agent)
                except Exception:
                    pass

    master_neural: Optional[NeuralPolicyAgent] = None
    for pref in ("master_v3", "master", "master_v2_90"):
        if pref in roster and roster[pref].neural is not None:
            master_neural = roster[pref].neural
            break

    ev_default = ShantenEVAgent(defense_weight=1.0, dahu_preference=1.0, kong_aggressiveness=1.0)
    ev_rookie = ShantenEVAgent(defense_weight=0.15, dahu_preference=0.5, kong_aggressiveness=0.5)
    ev_aggressive = ShantenEVAgent(defense_weight=0.65, dahu_preference=1.45, kong_aggressiveness=1.35)

    coach = CoachAnalyzer(ev_agent=ev_default, master_neural=master_neural)
    drill_gen = DrillGenerator(coach=coach)
    return roster, coach, drill_gen, {
        "wb_rookie": ev_rookie,
        "wb_ev": ev_default,
        "wb_aggressive": ev_aggressive,
    }


NEURAL_ROSTER, COACH, DRILL_GEN, WHITEBOX_BOTS = _init_ai_ecosystem()


def _model_short_label(tier_id: str) -> str:
    return MODEL_SHORT_LABELS.get(tier_id, tier_id)


class GameSession:
    """In-memory multi-hand sparring series with per-seat AI models, Undo history & full series review."""

    def __init__(
        self,
        session_id: str,
        opponent_tier: str = "wb_ev",
        seat_tiers: Optional[Dict[int, str]] = None,
        total_hands: int = 16,
        intercept_blunder: bool = True,
        dealer: int = 0,
        seed: Optional[int] = None,
    ) -> None:
        self.session_id = session_id
        self.opponent_tier = opponent_tier
        self.seat_tiers: Dict[int, str] = {
            1: (seat_tiers or {}).get(1, opponent_tier),
            2: (seat_tiers or {}).get(2, opponent_tier),
            3: (seat_tiers or {}).get(3, opponent_tier),
        }
        self.total_hands = max(0, int(total_hands))  # 0 = unlimited free play
        self.hand_index = 1
        self.current_dealer = dealer % 4
        self.intercept_blunder = intercept_blunder
        self.human_seat = 0
        self.rng = np.random.default_rng(seed)

        # Multi-hand series accumulators
        self.cumulative_scores: List[float] = [0.0, 0.0, 0.0, 0.0]
        self.seat_wins: List[int] = [0, 0, 0, 0]
        self.seat_deal_ins: List[int] = [0, 0, 0, 0]
        self.hand_history: List[Dict[str, Any]] = []
        self._hand_recorded: bool = False

        self.cfg = RuleConfig.from_yaml(RULE_YAML) if RULE_YAML.exists() else RuleConfig()
        self.cfg.expected_niao_reward = False  # Real dice & bird flips for authentic table play!
        self._reset_current_hand(self.current_dealer)

    def _reset_current_hand(self, dealer: int) -> None:
        self.current_dealer = dealer % 4
        self.env = ChangshaMahjongEnv(self.cfg, seed=int(self.rng.integers(1, 10_000_000)))
        self.env.reset(dealer=self.current_dealer)
        self.turn_records: List[TurnRecord] = []
        self.undo_stack: List[Dict[str, Any]] = []
        self.last_eval: Optional[Dict[str, Any]] = None
        self.event_cursor: int = 0
        self.pending_frames: List[Dict[str, Any]] = []
        self._hand_recorded = False

        # Record any opening-hand (起手胡) events as initial dramatic playback frames
        self._capture_new_events_as_frames()
        self.advance_ai_turns()
        self._record_hand_if_done()

    def start_next_hand(self) -> bool:
        """Advance to the next hand in the series (rotates dealer clockwise)."""
        if self.total_hands > 0 and len(self.hand_history) >= self.total_hands:
            return False
        self.hand_index = len(self.hand_history) + 1
        next_dealer = (self.current_dealer + 1) % 4
        self._reset_current_hand(next_dealer)
        return True

    def _record_hand_if_done(self) -> None:
        """Commit a finished hand exactly once into the multi-hand series ledger."""
        if not self.env.done or self._hand_recorded:
            return
        self._hand_recorded = True
        env = self.env
        rscores = [round(float(x), 1) for x in env.round_scores]
        for s in range(4):
            self.cumulative_scores[s] = round(self.cumulative_scores[s] + rscores[s], 1)
            if s in env.winners:
                self.seat_wins[s] += 1
        if env.winners and env.loser is not None and 0 <= int(env.loser) < 4:
            self.seat_deal_ins[int(env.loser)] += 1

        rev = asdict(COACH.summarize_hand_review(self.turn_records))
        human_won = self.human_seat in env.winners
        human_zimo = human_won and (env.loser is None)
        human_dahu = bool(human_won and env.win_details.get(self.human_seat) and env.win_details[self.human_seat].is_dahu)
        human_deal_in = bool(env.winners and env.loser == self.human_seat)

        blunders_with_hand = []
        for b in rev.get("key_blunders", []):
            item = dict(b)
            item["hand_index"] = self.hand_index
            blunders_with_hand.append(item)

        tot_dec = int(rev.get("total_decisions", 0))
        tot_ev_loss = float(rev.get("total_ev_loss", 0.0))

        self.hand_history.append({
            "hand_index": self.hand_index,
            "dealer": self.current_dealer,
            "winners": list(env.winners),
            "loser": env.loser,
            "round_scores": rscores,
            "human_score": rscores[self.human_seat],
            "human_won": human_won,
            "human_zimo": human_zimo,
            "human_dahu": human_dahu,
            "human_deal_in": human_deal_in,
            "total_decisions": tot_dec,
            "green_count": int(rev.get("green_count", 0)),
            "yellow_count": int(rev.get("yellow_count", 0)),
            "red_count": int(rev.get("red_count", 0)),
            "total_ev_loss": tot_ev_loss,
            "top_blunders": blunders_with_hand,
        })

    def get_series_summary(self) -> Dict[str, Any]:
        """Compute live multi-hand series standings, win/deal-in rates, accuracy & top blunders."""
        seat_names = {0: "你（南）", 1: "下家（东）", 2: "对家（北）", 3: "上家（西）"}
        completed = len(self.hand_history)
        denom = max(1, completed)

        rankings = []
        for s in range(4):
            ai_lbl = "玩家本人" if s == 0 else _model_short_label(self.seat_tiers[s])
            rankings.append({
                "seat": s,
                "name": seat_names[s],
                "ai_label": ai_lbl,
                "tier_id": "human" if s == 0 else self.seat_tiers[s],
                "total_score": round(self.cumulative_scores[s], 1),
                "wins": self.seat_wins[s],
                "deal_ins": self.seat_deal_ins[s],
                "win_rate": round(100.0 * self.seat_wins[s] / denom, 1) if completed > 0 else 0.0,
                "deal_in_rate": round(100.0 * self.seat_deal_ins[s] / denom, 1) if completed > 0 else 0.0,
            })
        rankings.sort(key=lambda r: (-r["total_score"], -r["wins"], r["seat"]))

        h_wins = sum(1 for h in self.hand_history if h["human_won"])
        h_zimo = sum(1 for h in self.hand_history if h["human_zimo"])
        h_dahu = sum(1 for h in self.hand_history if h["human_dahu"])
        h_di = sum(1 for h in self.hand_history if h["human_deal_in"])
        h_dec = sum(h["total_decisions"] for h in self.hand_history)
        h_green = sum(h["green_count"] for h in self.hand_history)
        h_yellow = sum(h["yellow_count"] for h in self.hand_history)
        h_red = sum(h["red_count"] for h in self.hand_history)
        sum_ev_loss = sum(h["total_ev_loss"] for h in self.hand_history)
        avg_ev_loss = round(sum_ev_loss / max(1, h_dec), 3) if h_dec > 0 else 0.0
        acc_rate = round(100.0 * h_green / max(1, h_dec), 1) if h_dec > 0 else 100.0

        all_blunders: List[Dict[str, Any]] = []
        for h in self.hand_history:
            all_blunders.extend(h.get("top_blunders", []))
        all_blunders.sort(key=lambda b: float(b.get("ev_loss", 0.0)), reverse=True)

        # Overall series grade (S / A / B / C)
        if completed == 0:
            grade = "—"
        elif acc_rate >= 82.0 and h_red <= max(1, completed // 4) and self.cumulative_scores[0] >= 0:
            grade = "S"
        elif acc_rate >= 70.0 and self.cumulative_scores[0] >= -10:
            grade = "A"
        elif acc_rate >= 55.0:
            grade = "B"
        else:
            grade = "C"

        return {
            "hand_index": self.hand_index,
            "total_hands": self.total_hands,
            "hands_completed": completed,
            "series_finished": self.total_hands > 0 and completed >= self.total_hands,
            "cumulative_scores": [round(x, 1) for x in self.cumulative_scores],
            "rankings": rankings,
            "human_stats": {
                "hands": completed,
                "wins": h_wins,
                "win_rate": round(100.0 * h_wins / denom, 1) if completed > 0 else 0.0,
                "zimo_count": h_zimo,
                "dahu_count": h_dahu,
                "deal_ins": h_di,
                "deal_in_rate": round(100.0 * h_di / denom, 1) if completed > 0 else 0.0,
                "total_score": round(self.cumulative_scores[0], 1),
                "avg_score": round(self.cumulative_scores[0] / denom, 2) if completed > 0 else 0.0,
                "total_decisions": h_dec,
                "green_count": h_green,
                "yellow_count": h_yellow,
                "red_count": h_red,
                "accuracy_rate": acc_rate,
                "avg_ev_loss": avg_ev_loss,
                "grade": grade,
            },
            "worst_blunders": all_blunders[:8],
            "hand_history": [
                {
                    "hand_index": h["hand_index"],
                    "human_score": h["human_score"],
                    "human_won": h["human_won"],
                    "human_deal_in": h["human_deal_in"],
                    "red_count": h["red_count"],
                    "round_scores": h["round_scores"],
                }
                for h in self.hand_history
            ],
        }

    def _select_ai_action(self, seat: int) -> int:
        tier = self.seat_tiers.get(seat, self.opponent_tier)
        if tier in NEURAL_ROSTER:
            return NEURAL_ROSTER[tier].select_action(self.env, seat, self.rng)
        if tier in WHITEBOX_BOTS:
            return WHITEBOX_BOTS[tier].select_action(self.env, seat)
        return WHITEBOX_BOTS["wb_ev"].select_action(self.env, seat)

    def _lightweight_board_snapshot(self) -> Dict[str, Any]:
        """Compact 4-seat board snapshot for smooth step-by-step frontend playback."""
        env = self.env
        seat_names = {0: "你（南）", 1: "下家（东）", 2: "对家（北）", 3: "上家（西）"}
        players_snap = []
        for s in range(4):
            ps = env.players[s]
            reveal = (s == self.human_seat) or env.done
            players_snap.append({
                "seat": s,
                "name": seat_names[s],
                "ai_label": "" if s == 0 else _model_short_label(self.seat_tiers[s]),
                "is_dealer": s == env.dealer,
                "is_active": (not env.done) and (env.active_agent == s),
                "hand_count": int(ps.hand.sum()),
                "hand_tiles": counts_to_tiles(ps.hand) if reveal else [],
                "melds": [
                    {
                        "type": m.meld_type.name,
                        "tiles": list(m.tiles) if (not m.is_concealed or reveal) else [-1, -1, -1, -1],
                        "concealed": m.is_concealed,
                        "called_tile": m.called_tile,
                    }
                    for m in ps.melds
                ],
                "discards": list(ps.discards),
                "qishou_hits": list(ps.qishou_hits),
                "revealed_tiles": counts_to_tiles(ps.revealed_tiles),
                "is_kong_locked": ps.is_kong_locked,
                "kong_count": ps.kong_count,
                "round_score": round(float(ps.round_score), 1),
                "total_score": round(self.cumulative_scores[s] + (0.0 if self._hand_recorded else float(ps.round_score)), 1),
            })
        return {
            "wall_remaining": env.wall.remaining,
            "wall_stacks": env.wall.num_stacks,
            "wall_stack_sizes": [len(st) for st in env.wall.stacks_snapshot()],
            "wall_ring": env.wall.ring_snapshot(),
            "phase": env.phase.name,
            "active_agent": env.active_agent,
            "players": players_snap,
        }

    def _capture_new_events_as_frames(self) -> None:
        """Convert newly emitted engine events into playable frontend animation frames."""
        new_events = self.env.event_log[self.event_cursor :]
        self.event_cursor = len(self.env.event_log)
        # Identify any draw events for the human seat inside this step batch (e.g. Seat 3 discards
        # and engine immediately draws Seat 0's next tile). Frames emitted *before* that draw must
        # not prematurely leak the newly drawn tile into Seat 0's sorted hand snapshot.
        human_draws: List[Tuple[int, int]] = [
            (i, int(e["tile"]))
            for i, e in enumerate(new_events)
            if e.get("type") == "draw" and e.get("seat") == self.human_seat and e.get("tile") is not None
        ]
        last_kong_tile: Optional[int] = None
        for idx, evt in enumerate(new_events):
            etype = evt.get("type", "")
            if etype == "draw":
                # Draws are implicit right before discard; skip extra frame unless needed
                continue
            callout = None
            callout_kind = "normal"
            actor_seat = evt.get("seat", -1)
            tile = evt.get("tile")

            if etype == "qishou_hu":
                callout = evt.get("name", "起手胡")
                callout_kind = "gold"
            elif etype == "zhongtu_sixi":
                callout = "中途四喜"
                callout_kind = "gold"
            elif etype == "peng":
                callout = "碰!"
                callout_kind = "meld"
            elif etype == "chi":
                callout = "吃!"
                callout_kind = "meld"
            elif etype in ("bu_an", "bu_ming", "bu_huitou"):
                callout = "补张!"
                callout_kind = "meld"
            elif etype in ("kong_an", "kong_ming", "kong_huitou", "chain_kong_an", "chain_kong_huitou"):
                callout = "开杠!"
                callout_kind = "kong"
                last_kong_tile = tile
            elif etype == "kong_flip":
                callout = "开杠翻牌"
                callout_kind = "kong"
            elif etype == "haidi_take":
                callout = "海底捞!"
                callout_kind = "gold"
            elif etype == "hu":
                ws = evt.get("winners", [])
                actor_seat = ws[0] if ws else -1
                callout = "胡!" if len(ws) <= 1 else "一炮多响!"
                callout_kind = "hu"
            elif etype == "draw_game":
                callout = "荒庄"
                callout_kind = "normal"

            snap = self._lightweight_board_snapshot()
            # Strip any tile that Seat 0 only draws *after* this event so it never flashes
            # inside Seat 0's sorted hand before Seat 0's actual draw beat.
            for draw_idx, drawn_t in human_draws:
                if draw_idx > idx:
                    hp = snap["players"][self.human_seat]
                    ht = hp["hand_tiles"]
                    if drawn_t in ht:
                        ht.remove(drawn_t)
                        hp["hand_count"] = max(0, hp["hand_count"] - 1)
                        snap["wall_remaining"] = int(snap["wall_remaining"]) + 1

            self.pending_frames.append({
                "event_type": etype,
                "seat": actor_seat,
                "tile": tile,
                "kong_tile": last_kong_tile if etype == "kong_flip" else None,
                "used_stack": evt.get("used_stack") if etype == "kong_flip" else None,
                "flipped": list(evt.get("flipped", [])) if etype == "kong_flip" else [],
                "dice": list(evt.get("dice", [])) if "dice" in evt else [],
                "callout": callout,
                "callout_kind": callout_kind,
                "log_text": _format_event_cn(evt),
                "snapshot": snap,
            })

    def pop_pending_frames(self) -> List[Dict[str, Any]]:
        frames = list(self.pending_frames)
        self.pending_frames = []
        return frames

    def advance_ai_turns(self) -> None:
        """Step AI seats one-by-one, capturing each meaningful action as a playback frame."""
        guard = 0
        while not self.env.done and self.env.active_agent != self.human_seat and guard < 400:
            act = self._select_ai_action(self.env.active_agent)
            self.env.step(act)
            self._capture_new_events_as_frames()
            guard += 1
        self._record_hand_if_done()

    def push_undo_snapshot(self) -> None:
        self.undo_stack.append({
            "env": deepcopy(self.env),
            "turn_records": deepcopy(self.turn_records),
            "last_eval": deepcopy(self.last_eval),
            "event_cursor": self.event_cursor,
        })
        if len(self.undo_stack) > 30:
            self.undo_stack.pop(0)

    def pop_undo(self) -> bool:
        if not self.undo_stack:
            return False
        # Roll back series ledger if undoing after a hand had already completed
        if self._hand_recorded and self.hand_history:
            last_h = self.hand_history.pop()
            for s in range(4):
                self.cumulative_scores[s] = round(self.cumulative_scores[s] - last_h["round_scores"][s], 1)
                if s in last_h["winners"]:
                    self.seat_wins[s] = max(0, self.seat_wins[s] - 1)
            if last_h["winners"] and last_h["loser"] is not None and 0 <= int(last_h["loser"]) < 4:
                self.seat_deal_ins[int(last_h["loser"])] = max(0, self.seat_deal_ins[int(last_h["loser"])] - 1)
            self._hand_recorded = False
        snap = self.undo_stack.pop()
        self.env = snap["env"]
        self.turn_records = snap["turn_records"]
        self.last_eval = snap["last_eval"]
        self.event_cursor = snap["event_cursor"]
        self.pending_frames = []
        return True


SESSIONS: Dict[str, GameSession] = {}


# ---------------------------------------------------------------------------
# Serialization Helpers
# ---------------------------------------------------------------------------

def _format_event_cn(evt: Dict[str, Any]) -> str:
    seat_names = {0: "你（南）", 1: "下家（东）", 2: "对家（北）", 3: "上家（西）"}
    t = evt.get("type", "")
    s = seat_names.get(evt.get("seat", -1), "")
    if t == "qishou_hu":
        dice = evt.get("dice", ())
        return f"🎉 {s} 亮【{evt['name']}】！摇骰子 {dice[0]}、{dice[1]} 结算分值"
    if t == "zhongtu_sixi":
        dice = evt.get("dice", ())
        return f"🎉 {s} 亮【中途四喜】({tile_to_cn(evt['tile'])})！摇骰 {dice[0]}、{dice[1]}"
    if t == "discard":
        return f"{s} 打出 {tile_to_cn(evt['tile'])}"
    if t == "peng":
        return f"⚡ {s} 碰了 {tile_to_cn(evt['tile'])}"
    if t == "chi":
        seq = "".join(tile_to_cn(x) for x in evt.get("seq", []))
        return f"⚡ {s} 吃了 {seq}"
    if t in ("bu_an", "bu_ming", "bu_huitou"):
        return f"🧩 {s} 补张 {tile_to_cn(evt['tile'])}"
    if t in ("kong_an", "kong_ming", "kong_huitou", "chain_kong_an", "chain_kong_huitou"):
        return f"🔥 {s} 开杠 {tile_to_cn(evt['tile'])}（手牌锁定一杠到底）"
    if t == "kong_flip":
        fl = [tile_to_cn(x) for x in evt.get("flipped", [])]
        d = evt.get("dice", ())
        fl_txt = "、".join(fl) if fl else "0 张"
        return f"🎲 {s} 开杠摇骰 {d[0]}+{d[1]}（第{evt.get('used_stack', 0)}叠）翻出：{fl_txt}"
    if t == "haidi_take":
        return f"🌊 {s} 要海底摸出 {tile_to_cn(evt['tile'])}"
    if t == "hu":
        ws = "、".join(seat_names[w] for w in evt.get("winners", []))
        niao = "、".join(tile_to_cn(x) for x in evt.get("niao_tiles", [])) or "无"
        mode = "自摸" if evt.get("loser") is None else f"{seat_names[evt['loser']]} 点炮"
        return f"🏆 {ws} 胡牌（{mode}）！扎鸟：{niao}"
    if t == "draw_game":
        return "☁️ 本局荒庄（流局）"
    return ""


def _serialize_session(sess: GameSession, include_hint: bool = False) -> Dict[str, Any]:
    env = sess.env
    me = env.players[sess.human_seat]
    mask = env.get_legal_actions_mask(sess.human_seat)
    legal_ids = np.flatnonzero(mask).tolist()

    # Build recent readable event feed (skip noisy normal draws)
    recent_logs: List[str] = []
    for evt in env.event_log[-25:]:
        txt = _format_event_cn(evt)
        if txt:
            recent_logs.append(txt)

    seat_names = {0: "你（南）", 1: "下家（东）", 2: "对家（北）", 3: "上家（西）"}
    players_payload = []
    for s in range(4):
        ps = env.players[s]
        reveal_hand = (s == sess.human_seat) or env.done
        players_payload.append({
            "seat": s,
            "name": seat_names[s],
            "ai_label": "" if s == 0 else _model_short_label(sess.seat_tiers[s]),
            "tier_id": "human" if s == 0 else sess.seat_tiers[s],
            "is_dealer": s == env.dealer,
            "is_active": (not env.done) and (env.active_agent == s),
            "hand_count": int(ps.hand.sum()),
            "hand_tiles": counts_to_tiles(ps.hand) if reveal_hand else [],
            "melds": [
                {
                    "type": m.meld_type.name,
                    "tiles": list(m.tiles) if (not m.is_concealed or reveal_hand) else [-1, -1, -1, -1],
                    "concealed": m.is_concealed,
                    "called_tile": m.called_tile,
                }
                for m in ps.melds
            ],
            "discards": list(ps.discards),
            "qishou_hits": list(ps.qishou_hits),
            "revealed_tiles": counts_to_tiles(ps.revealed_tiles),
            "is_kong_locked": ps.is_kong_locked,
            "kong_count": ps.kong_count,
            "round_score": round(float(ps.round_score), 1),
            "total_score": round(sess.cumulative_scores[s] + (0.0 if sess._hand_recorded else float(ps.round_score)), 1),
        })

    # Offered tile highlight (for CLAIM / QIANG / KONG_FLIP / HAIDI)
    offered_tiles: List[int] = []
    kong_overlay: Optional[Dict[str, Any]] = None
    if env.phase == Phase.CLAIM_RESPONSE and env._pending_claim is not None:
        offered_tiles = [env._pending_claim.tile]
    elif env.phase == Phase.QIANG_RESPONSE and env._pending_qiang is not None:
        offered_tiles = [env._pending_qiang.tile]
    elif env.phase in (Phase.KONG_FLIP_SELF, Phase.KONG_FLIP_PAO) and env._pending_kong_flip is not None:
        pkf = env._pending_kong_flip
        offered_tiles = list(pkf.flipped_tiles)
        # Look up dice & kong tile from latest kong_flip / kong_* event
        kf_dice: List[int] = []
        kf_kong_tile: Optional[int] = None
        for evt in reversed(env.event_log):
            et = evt.get("type", "")
            if not kf_dice and et == "kong_flip":
                kf_dice = list(evt.get("dice", []))
            if kf_kong_tile is None and et in (
                "kong_an", "kong_ming", "kong_huitou", "chain_kong_an", "chain_kong_huitou"
            ):
                kf_kong_tile = evt.get("tile")
                if kf_dice:
                    break
        kong_overlay = {
            "seat": pkf.actor,
            "seat_name": seat_names.get(pkf.actor, ""),
            "kong_tile": kf_kong_tile,
            "dice": kf_dice,
            "used_stack": pkf.used_stack,
            "flipped_tiles": list(pkf.flipped_tiles),
            "is_pao_phase": env.phase == Phase.KONG_FLIP_PAO,
        }
    elif env.phase in (Phase.HAIDI_SELF, Phase.HAIDI_PAO) and env._pending_haidi is not None:
        if env._pending_haidi.haidi_tile is not None:
            offered_tiles = [env._pending_haidi.haidi_tile]

    telemetry = COACH.get_hand_telemetry(env, sess.human_seat)
    if not include_hint:
        telemetry["top_recommendations"] = []

    win_summary = None
    if env.done:
        win_summary = {
            "winners": list(env.winners),
            "winner_names": [seat_names[w] for w in env.winners],
            "loser": env.loser,
            "loser_name": seat_names[env.loser] if env.loser is not None else None,
            "niao_tiles": list(env.niao_tiles),
            "details": {
                str(w): {
                    "is_dahu": env.win_details[w].is_dahu,
                    "base_score": env.win_details[w].base_score,
                    "dahu_names": list(env.win_details[w].dahu_names),
                }
                for w in env.winners
            },
            "round_scores": [round(float(x), 1) for x in env.round_scores],
            "review": asdict(COACH.summarize_hand_review(sess.turn_records)),
        }

    return {
        "session_id": sess.session_id,
        "opponent_tier": sess.opponent_tier,
        "seat_tiers": {str(k): v for k, v in sess.seat_tiers.items()},
        "seat_tier_labels": {str(k): _model_short_label(v) for k, v in sess.seat_tiers.items()},
        "intercept_blunder": sess.intercept_blunder,
        "phase": env.phase.name,
        "done": env.done,
        "wall_remaining": env.wall.remaining,
        "wall_stacks": env.wall.num_stacks,
        "wall_stack_sizes": [len(st) for st in env.wall.stacks_snapshot()],
        "wall_ring": env.wall.ring_snapshot(),
        "turn_count": env.turn_count,
        "last_drawn_tile": env.last_drawn_tile if (env.active_agent == sess.human_seat and env.phase == Phase.TURN_ACTION) else None,
        "offered_tiles": offered_tiles,
        "kong_overlay": kong_overlay,
        "can_undo": len(sess.undo_stack) > 0,
        "players": players_payload,
        "legal_actions": [
            {
                "action": a,
                "label": action_to_str(a),
                "is_discard": is_discard_action(a),
                "tile": (a - ACTION_DISCARD_BASE) if is_discard_action(a) else None,
            }
            for a in legal_ids
        ],
        "telemetry": telemetry,
        "last_eval": sess.last_eval,
        "recent_logs": recent_logs[-12:],
        "timeline_frames": sess.pop_pending_frames(),
        "win_summary": win_summary,
        "series": sess.get_series_summary(),
    }


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------

class NewGameReq(BaseModel):
    opponent_tier: str = "wb_ev"
    seat_tiers: Optional[Dict[str, str]] = None
    total_hands: int = 16
    intercept_blunder: bool = True
    show_hint: bool = False
    dealer: int = 0


class ActionReq(BaseModel):
    session_id: str
    action: int
    force: bool = False
    show_hint: bool = False


class SessionReq(BaseModel):
    session_id: str
    show_hint: bool = False


class DrillNextReq(BaseModel):
    category: str = "all"


class DrillAnswerReq(BaseModel):
    drill_id: str
    action: int


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/status")
def api_status():
    tiers: List[Dict[str, Any]] = []

    # 1. Latest Master v3 & Master v2
    if "master_v3" in NEURAL_ROSTER:
        tiers.append({
            "id": "master_v3",
            "label": "Lv.6 雀圣 · Master v3 (最新 · 37.5%胜率)",
            "short_label": "雀圣v3",
            "group": "最新顶级神经模型",
            "type": "neural",
            "ready": True,
        })
    tiers.append({
        "id": "master",
        "label": "Lv.5 大师 · Master v2 (Iter 248 · 强攻版)",
        "short_label": "大师v2",
        "group": "最新顶级神经模型",
        "type": "neural",
        "ready": "master" in NEURAL_ROSTER,
    })

    # 2. Historical archive neural snapshots
    for tid, label_cn, short_lbl, _rel, _g, _t, _e, grp in EXTRA_NEURAL_SPECS:
        if grp == "archive":
            tiers.append({
                "id": tid,
                "label": label_cn,
                "short_label": short_lbl,
                "group": "历史镜像神经模型",
                "type": "neural",
                "ready": tid in NEURAL_ROSTER,
            })

    # 3. Standard Lv.4 -> Lv.1 ladder tiers
    for spec in reversed(TIER_SPECS):
        if spec.tier_id == "master":
            continue
        tiers.append({
            "id": spec.tier_id,
            "label": f"{spec.label_cn}（神经模型）",
            "short_label": _model_short_label(spec.tier_id),
            "group": "段位梯度神经模型",
            "type": "neural",
            "ready": spec.tier_id in NEURAL_ROSTER,
        })

    # 4. Built-in White-Box EV bots
    tiers.extend([
        {"id": "wb_aggressive", "label": "白盒·激进大胡流", "short_label": "白盒大胡", "group": "白盒规则模型", "type": "whitebox", "ready": True},
        {"id": "wb_ev", "label": "白盒·标准EV熟手", "short_label": "白盒EV", "group": "白盒规则模型", "type": "whitebox", "ready": True},
        {"id": "wb_rookie", "label": "白盒·新手陪练", "short_label": "白盒新手", "group": "白盒规则模型", "type": "whitebox", "ready": True},
    ])

    default_tier = "master_v3" if "master_v3" in NEURAL_ROSTER else ("master" if "master" in NEURAL_ROSTER else "wb_ev")
    return {
        "rule_version": "1.0",
        "default_tier": default_tier,
        "neural_tiers_loaded": list(NEURAL_ROSTER.keys()),
        "tiers": tiers,
    }


@app.post("/api/game/new")
def api_game_new(req: NewGameReq):
    sid = uuid.uuid4().hex[:12]
    parsed_seats: Optional[Dict[int, str]] = None
    if req.seat_tiers:
        parsed_seats = {}
        for k, v in req.seat_tiers.items():
            try:
                sk = int(k)
                if sk in (1, 2, 3) and v:
                    parsed_seats[sk] = str(v)
            except ValueError:
                pass
    sess = GameSession(
        session_id=sid,
        opponent_tier=req.opponent_tier,
        seat_tiers=parsed_seats,
        total_hands=req.total_hands,
        intercept_blunder=req.intercept_blunder,
        dealer=req.dealer % 4,
    )
    if len(SESSIONS) > 50:
        oldest = next(iter(SESSIONS))
        SESSIONS.pop(oldest, None)
    SESSIONS[sid] = sess
    return _serialize_session(sess, include_hint=req.show_hint)


@app.post("/api/game/next_hand")
def api_game_next_hand(req: SessionReq):
    sess = SESSIONS.get(req.session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="对局会话不存在，请开启新的一轮")
    if not sess.env.done:
        raise HTTPException(status_code=400, detail="当前局尚未结束")
    advanced = sess.start_next_hand()
    if not advanced:
        raise HTTPException(status_code=400, detail="本轮场次已全部打完，请查看终局战绩或开启新一轮")
    return _serialize_session(sess, include_hint=req.show_hint)


@app.post("/api/game/action")
def api_game_action(req: ActionReq):
    sess = SESSIONS.get(req.session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="对局会话不存在，请开启新的一局")
    if sess.env.done:
        raise HTTPException(status_code=400, detail="本局已结束")

    mask = sess.env.get_legal_actions_mask(sess.human_seat)
    if not (0 <= req.action < len(mask)) or not mask[req.action]:
        raise HTTPException(status_code=400, detail=f"非法操作: {req.action}")

    legal_count = int(mask.sum())
    move_eval_dict: Optional[Dict[str, Any]] = None

    if legal_count > 1:
        ev = COACH.evaluate_move(sess.env, sess.human_seat, req.action)
        move_eval_dict = asdict(ev)
        # Blunder interception! Pause before executing red-light blunder unless forced
        if sess.intercept_blunder and ev.grade == "red" and not req.force:
            return {
                "intercepted": True,
                "evaluation": move_eval_dict,
                "state": _serialize_session(sess, include_hint=req.show_hint),
            }

    # Save undo snapshot before executing human move
    sess.push_undo_snapshot()

    if legal_count > 1 and move_eval_dict is not None:
        ev_obj = COACH.evaluate_move(sess.env, sess.human_seat, req.action)
        sess.turn_records.append(
            TurnRecord(
                turn_index=len(sess.turn_records) + 1,
                phase=sess.env.phase.name,
                hand_text=format_hand(sess.env.players[sess.human_seat].hand),
                wall_remaining=sess.env.wall.remaining,
                evaluation=ev_obj,
            )
        )
        sess.last_eval = asdict(ev_obj)

    sess.env.step(req.action)
    sess._capture_new_events_as_frames()
    sess.advance_ai_turns()

    return {
        "intercepted": False,
        "evaluation": sess.last_eval,
        "state": _serialize_session(sess, include_hint=req.show_hint),
    }


@app.post("/api/game/undo")
def api_game_undo(req: SessionReq):
    sess = SESSIONS.get(req.session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="对局会话不存在")
    ok = sess.pop_undo()
    if not ok:
        raise HTTPException(status_code=400, detail="没有可悔棋的步骤")
    return {"undone": True, "state": _serialize_session(sess, include_hint=req.show_hint)}


@app.post("/api/game/hint")
def api_game_hint(req: SessionReq):
    sess = SESSIONS.get(req.session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="对局会话不存在")
    return COACH.get_hand_telemetry(sess.env, sess.human_seat)


@app.post("/api/drill/next")
def api_drill_next(req: DrillNextReq):
    q = DRILL_GEN.next_drill(category=req.category)
    return DRILL_GEN.serialize_drill(q)


@app.post("/api/drill/answer")
def api_drill_answer(req: DrillAnswerReq):
    q = DRILL_GEN.get_drill(req.drill_id)
    if q is None:
        raise HTTPException(status_code=404, detail="题目已过期，请切下一题")
    mask = q.env.get_legal_actions_mask(q.seat)
    if not (0 <= req.action < len(mask)) or not mask[req.action]:
        raise HTTPException(status_code=400, detail="无效选择")
    ev = COACH.evaluate_move(q.env, q.seat, req.action)
    telemetry = COACH.get_hand_telemetry(q.env, q.seat)
    return {
        "evaluation": asdict(ev),
        "shanten": telemetry["shanten"],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8765)
