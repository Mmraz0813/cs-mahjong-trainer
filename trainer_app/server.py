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
# Global AI Roster & Session Store
# ---------------------------------------------------------------------------

def _init_ai_ecosystem():
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:
        pass
    roster: Dict[str, TierPlayer] = {}
    if CKPT_ROOT.exists():
        try:
            roster = load_tier_roster(CKPT_ROOT, device="cpu", allow_whitebox_fallback=False)
        except Exception:
            roster = {}

    master_neural: Optional[NeuralPolicyAgent] = None
    if "master" in roster and roster["master"].neural is not None:
        master_neural = roster["master"].neural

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


class GameSession:
    """In-memory live sparring table session with Undo history, review log & step-by-step playback frames."""

    def __init__(
        self,
        session_id: str,
        opponent_tier: str = "wb_ev",
        intercept_blunder: bool = True,
        dealer: int = 0,
        seed: Optional[int] = None,
    ) -> None:
        self.session_id = session_id
        self.opponent_tier = opponent_tier
        self.intercept_blunder = intercept_blunder
        self.human_seat = 0
        self.rng = np.random.default_rng(seed)

        cfg = RuleConfig.from_yaml(RULE_YAML) if RULE_YAML.exists() else RuleConfig()
        cfg.expected_niao_reward = False  # Real dice & bird flips for authentic table play!
        self.env = ChangshaMahjongEnv(cfg, seed=int(self.rng.integers(1, 10_000_000)))
        self.env.reset(dealer=dealer)

        self.turn_records: List[TurnRecord] = []
        self.undo_stack: List[Dict[str, Any]] = []
        self.last_eval: Optional[Dict[str, Any]] = None
        self.event_cursor: int = 0
        self.pending_frames: List[Dict[str, Any]] = []

        # Record any opening-hand (起手胡) events as initial dramatic playback frames
        self._capture_new_events_as_frames()
        self.advance_ai_turns()

    def _select_ai_action(self, seat: int) -> int:
        tier = self.opponent_tier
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
        last_kong_tile: Optional[int] = None
        for evt in new_events:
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
                "snapshot": self._lightweight_board_snapshot(),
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
    }


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------

class NewGameReq(BaseModel):
    opponent_tier: str = "wb_ev"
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
    tiers = [
        {"id": "wb_rookie", "label": "白盒·新手陪练", "type": "whitebox", "ready": True},
        {"id": "wb_ev", "label": "白盒·标准EV熟手", "type": "whitebox", "ready": True},
        {"id": "wb_aggressive", "label": "白盒·激进大胡流", "type": "whitebox", "ready": True},
    ]
    for spec in TIER_SPECS:
        tiers.append({
            "id": spec.tier_id,
            "label": f"{spec.label_cn}（神经模型）",
            "type": "neural",
            "ready": spec.tier_id in NEURAL_ROSTER,
        })
    return {
        "rule_version": "1.0",
        "neural_tiers_loaded": list(NEURAL_ROSTER.keys()),
        "tiers": tiers,
    }


@app.post("/api/game/new")
def api_game_new(req: NewGameReq):
    sid = uuid.uuid4().hex[:12]
    sess = GameSession(
        session_id=sid,
        opponent_tier=req.opponent_tier,
        intercept_blunder=req.intercept_blunder,
        dealer=req.dealer % 4,
    )
    if len(SESSIONS) > 50:
        oldest = next(iter(SESSIONS))
        SESSIONS.pop(oldest, None)
    SESSIONS[sid] = sess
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
