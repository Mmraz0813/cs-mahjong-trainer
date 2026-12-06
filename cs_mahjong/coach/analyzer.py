"""Changsha Mahjong AI Coach Analyzer & White-Box Chinese Explainer.

Implements:
- EV Tolerance Band grading:
    * green  (好手):  EV loss < 0.15  -> accepted without nitpicking
    * yellow (疑问手): 0.15 <= loss <= 0.60 -> gentle suggestion
    * red    (恶手):  EV loss > 0.60  -> blunder warning + optional intercept & undo
- Optional fusion with a trained NeuralPolicyAgent (Lv.5 Master) while keeping
  100% white-box mathematical explanations from ShantenEVAgent (zero LLM hallucination).
- Per-tile defensive danger map & 5-path shanten summary for UI visualization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from ..ai.heuristics.shanten_ev_agent import ActionDiagnostic, ShantenEVAgent
from ..ai.models.changsha_net import NeuralPolicyAgent
from ..engine.actions import (
    ACTION_DISCARD_BASE,
    action_to_str,
    is_discard_action,
    is_kong_action,
)
from ..engine.game_env import ChangshaMahjongEnv, Phase
from ..engine.hand_eval import compute_multi_shanten
from ..engine.tiles import IS_258_ARRAY, NUM_TILE_TYPES, format_hand, tile_to_cn


GREEN_THRESHOLD: float = 0.15
YELLOW_THRESHOLD: float = 0.60


@dataclass
class MoveEvaluation:
    """Complete coaching evaluation for a human decision."""

    chosen_action: int
    chosen_label: str
    best_action: int
    best_label: str
    grade: str                 # "green" | "yellow" | "red"
    grade_cn: str              # "好手" | "疑问手" | "恶手"
    ev_loss: float
    chosen_ev: float
    best_ev: float
    top_recommendations: List[Dict[str, Any]]
    explanation: str
    coaching_tip: str
    neural_top_action: Optional[int] = None
    neural_confidence: Optional[float] = None


@dataclass
class TurnRecord:
    """Recorded human decision for post-game full review."""

    turn_index: int
    phase: str
    hand_text: str
    wall_remaining: int
    evaluation: MoveEvaluation


@dataclass
class HandReviewSummary:
    """NAGA/Mortal-style post-game review summary."""

    total_decisions: int
    agreement_rate: float
    green_count: int
    yellow_count: int
    red_count: int
    total_ev_loss: float
    rating_score: int          # 0..100 overall session rating
    key_blunders: List[Dict[str, Any]]
    timeline: List[Dict[str, Any]]
    weakness_summary: str


class CoachAnalyzer:
    """Evaluates player decisions and translates white-box math into clear Chinese coaching."""

    def __init__(
        self,
        ev_agent: Optional[ShantenEVAgent] = None,
        master_neural: Optional[NeuralPolicyAgent] = None,
    ) -> None:
        self.ev_agent = ev_agent if ev_agent is not None else ShantenEVAgent()
        self.master_neural = master_neural

    def get_hand_telemetry(self, env: ChangshaMahjongEnv, seat: int) -> Dict[str, Any]:
        """Return live 5-path shanten distances, per-tile danger map, and top-3 recommendations."""
        p = env.players[seat]
        ms = compute_multi_shanten(p.hand, p.melds)
        rem = self.ev_agent._compute_remaining_live_tiles(env, seat)
        danger = self.ev_agent._estimate_discard_danger(env, seat, rem)

        diags = self.ev_agent.analyze_legal_actions(env, seat) if (not env.done and env.active_agent == seat) else []
        top_recs = [self._diag_to_dict(d) for d in diags[:3]]

        # Optional Lv.5 neural top choice
        neural_info = None
        if self.master_neural is not None and not env.done and env.active_agent == seat:
            probs, val_est = self.master_neural.predict(env, seat)
            mask = env.get_legal_actions_mask(seat)
            legal = np.flatnonzero(mask)
            if len(legal) > 0:
                best_act = int(legal[int(np.argmax(probs[legal]))])
                neural_info = {
                    "action": best_act,
                    "label": action_to_str(best_act),
                    "prob": round(float(probs[best_act]), 3),
                    "value_est": round(float(val_est * 16.0), 2),
                }

        # Only include danger values for tiles currently in hand (normalized 0..100 for heatbar)
        hand_danger: Dict[int, float] = {}
        for t in range(NUM_TILE_TYPES):
            if p.hand[t] > 0:
                hand_danger[t] = round(float(danger[t]), 3)

        return {
            "shanten": {
                "pinghu_258": ms.pinghu_258,
                "jiangjianghu": ms.jiangjianghu,
                "qiduizi": ms.qiduizi,
                "pengpenghu": ms.pengpenghu,
                "qingyise": ms.qingyise,
                "min_shanten": ms.min_shanten,
            },
            "hand_danger": hand_danger,
            "top_recommendations": top_recs,
            "neural_master": neural_info,
        }

    def evaluate_move(self, env: ChangshaMahjongEnv, seat: int, chosen_action: int) -> MoveEvaluation:
        """Grade `chosen_action` against white-box EV optimal & generate Chinese coaching explanation."""
        diags = self.ev_agent.analyze_legal_actions(env, seat)
        if not diags:
            raise RuntimeError("No legal actions to evaluate.")

        best_diag = diags[0]
        chosen_diag = next((d for d in diags if d.action == chosen_action), best_diag)
        ev_loss = max(0.0, float(best_diag.total_ev - chosen_diag.total_ev))

        if ev_loss < GREEN_THRESHOLD:
            grade, grade_cn = "green", "好手"
        elif ev_loss <= YELLOW_THRESHOLD:
            grade, grade_cn = "yellow", "疑问手"
        else:
            grade, grade_cn = "red", "恶手"

        neural_top: Optional[int] = None
        neural_conf: Optional[float] = None
        if self.master_neural is not None:
            probs, _ = self.master_neural.predict(env, seat)
            mask = env.get_legal_actions_mask(seat)
            legal = np.flatnonzero(mask)
            if len(legal) > 0:
                neural_top = int(legal[int(np.argmax(probs[legal]))])
                neural_conf = round(float(probs[neural_top]), 3)

        explanation, tip = self._build_chinese_explanation(env, seat, chosen_diag, best_diag, ev_loss, grade)

        return MoveEvaluation(
            chosen_action=chosen_action,
            chosen_label=action_to_str(chosen_action),
            best_action=best_diag.action,
            best_label=action_to_str(best_diag.action),
            grade=grade,
            grade_cn=grade_cn,
            ev_loss=round(ev_loss, 2),
            chosen_ev=round(float(chosen_diag.total_ev), 2),
            best_ev=round(float(best_diag.total_ev), 2),
            top_recommendations=[self._diag_to_dict(d) for d in diags[:3]],
            explanation=explanation,
            coaching_tip=tip,
            neural_top_action=neural_top,
            neural_confidence=neural_conf,
        )

    def summarize_hand_review(self, records: Sequence[TurnRecord]) -> HandReviewSummary:
        """Build full post-game review summary from a hand's TurnRecords."""
        total = len(records)
        if total == 0:
            return HandReviewSummary(
                total_decisions=0,
                agreement_rate=100.0,
                green_count=0,
                yellow_count=0,
                red_count=0,
                total_ev_loss=0.0,
                rating_score=100,
                key_blunders=[],
                timeline=[],
                weakness_summary="本局暂无需要评估的复杂决策。",
            )

        greens = sum(1 for r in records if r.evaluation.grade == "green")
        yellows = sum(1 for r in records if r.evaluation.grade == "yellow")
        reds = sum(1 for r in records if r.evaluation.grade == "red")
        tot_loss = sum(r.evaluation.ev_loss for r in records)
        agree_rate = round(100.0 * greens / total, 1)

        # Compute intuitive 0..100 rating
        raw_rating = 100.0 - (yellows * 4.5 + reds * 14.0 + min(30.0, tot_loss * 2.5))
        rating = int(np.clip(round(raw_rating), 25, 100))

        # Top 3 worst decisions
        sorted_blunders = sorted(
            [r for r in records if r.evaluation.grade in ("red", "yellow")],
            key=lambda r: r.evaluation.ev_loss,
            reverse=True,
        )[:3]

        key_blunders = [self._record_to_dict(r) for r in sorted_blunders]
        timeline = [self._record_to_dict(r) for r in records]

        if reds == 0 and yellows <= 1:
            weak = "本局整体思路非常清晰！牌效与攻守平衡几乎与 AI 最优解完全一致。"
        elif reds == 0:
            weak = f"本局没有明显大恶手，仅有 {yellows} 处细微疑问手，重点关注大胡与小胡的进张取舍即可。"
        else:
            weak = f"本局出现 {reds} 次关键恶手（累计 EV 损失 -{tot_loss:.2f}），建议重点复盘下方标红的转折点。"

        return HandReviewSummary(
            total_decisions=total,
            agreement_rate=agree_rate,
            green_count=greens,
            yellow_count=yellows,
            red_count=reds,
            total_ev_loss=round(tot_loss, 2),
            rating_score=rating,
            key_blunders=key_blunders,
            timeline=timeline,
            weakness_summary=weak,
        )

    # -----------------------------------------------------------------------
    # White-Box Data -> Clear Chinese Coaching Copy
    # -----------------------------------------------------------------------

    def _build_chinese_explanation(
        self,
        env: ChangshaMahjongEnv,
        seat: int,
        chosen: ActionDiagnostic,
        best: ActionDiagnostic,
        ev_loss: float,
        grade: str,
    ) -> tuple[str, str]:
        c_lbl = action_to_str(chosen.action)
        b_lbl = action_to_str(best.action)

        if grade == "green":
            if chosen.action == best.action:
                exp = (
                    f"漂亮！【{c_lbl}】正是 AI 首选最优解（综合 EV {chosen.total_ev:+.2f}）。"
                    f"{'；'.join(chosen.reasons)}。"
                )
            else:
                exp = (
                    f"打得不错！【{c_lbl}】与 AI 首选【{b_lbl}】期望收益几乎一致（仅差 {ev_loss:.2f} 分），"
                    f"完全属于实战可接受的绿灯好手。"
                )
            return exp, "保持这种兼顾 258 结构与安全度的节奏！"

        parts: List[str] = []
        parts.append(
            f"你选择了【{c_lbl}】（EV {chosen.total_ev:+.2f}），"
            f"而 AI 更推荐【{b_lbl}】（EV {best.total_ev:+.2f}，差值 -{ev_loss:.2f}）。"
        )

        # Diagnose WHY: 1) Shanten regression / 258 pair break
        if is_discard_action(chosen.action) and is_discard_action(best.action):
            c_tile = chosen.action - ACTION_DISCARD_BASE
            p = env.players[seat]
            # Check if player broke their sole 258 pair!
            pairs_258 = [t for t in range(NUM_TILE_TYPES) if IS_258_ARRAY[t] and p.hand[t] >= 2]
            if len(pairs_258) == 1 and c_tile == pairs_258[0] and best.best_path == "258平胡":
                parts.append(f"【{tile_to_cn(c_tile)}】是你手里唯一的 258 将牌，拆掉会直接破坏小胡做将条件。")

            if chosen.best_shanten > best.best_shanten:
                parts.append(
                    f"选择【{c_lbl}】会让主攻路线停留在 {chosen.best_shanten} 向听，"
                    f"而【{b_lbl}】可以直接推进到 {best.best_path} {best.best_shanten} 向听（有效进张 {best.ukeire} 张）。"
                )
            elif best.best_path != chosen.best_path and best.best_path in ("将将胡", "清一色", "七小对", "碰碰胡", "清一色+碰碰胡", "清一色+七对"):
                parts.append(
                    f"这手牌具备极佳的大胡胚子：【{b_lbl}】能保留【{best.best_path}】高倍率路线（基础 4 分起），期望收益远高于小胡。"
                )
            elif best.ukeire > chosen.ukeire + 2:
                parts.append(
                    f"两者向听相同，但【{b_lbl}】有效进张为 {best.ukeire} 张，比【{c_lbl}】（{chosen.ukeire} 张）多出 {best.ukeire - chosen.ukeire} 张好牌。"
                )

            if chosen.danger_cost > best.danger_cost + 0.30:
                parts.append(
                    f"防守警告：场上对手副露或锁牌威胁较大，【{c_lbl}】放铳风险代价达 -{chosen.danger_cost:.2f}，明显高于【{b_lbl}】（-{best.danger_cost:.2f}）。"
                )
        elif is_kong_action(best.action) and not is_kong_action(chosen.action):
            parts.append(f"当前听牌质量优秀，【{b_lbl}】摇两张博取杠上开花（+4 分大胡）的期望收益更高。")
        elif is_kong_action(chosen.action) and not is_kong_action(best.action):
            parts.append(f"当前开杠会锁定手牌并面临一杠到底与杠上炮风险（-{chosen.danger_cost:.2f}），【{b_lbl}】更稳健。")
        else:
            if best.reasons:
                parts.append("推荐依据：" + "；".join(best.reasons) + "。")

        # Actionable takeaway tip
        if chosen.danger_cost > best.danger_cost + 0.30:
            tip = "实战口诀：中后期见到对手两副清一色或全 258 副露，生张宁可晚一步听牌也要先避险。"
        elif best.best_path in ("将将胡", "清一色", "七小对", "碰碰胡"):
            tip = f"实战口诀：大胡基础分是小胡的 4 倍（叠加指数扎鸟差距更大），{best.best_path}进张充足时果断冲大胡！"
        else:
            tip = "实战口诀：长沙麻将平胡死守 258 将，优先打孤张保留最大有效进张。"

        return " ".join(parts), tip

    @staticmethod
    def _diag_to_dict(d: ActionDiagnostic) -> Dict[str, Any]:
        return {
            "action": d.action,
            "label": action_to_str(d.action),
            "total_ev": round(float(d.total_ev), 2),
            "offensive_ev": round(float(d.offensive_ev), 2),
            "danger_cost": round(float(d.danger_cost), 2),
            "best_path": d.best_path,
            "best_shanten": int(d.best_shanten),
            "ukeire": int(d.ukeire),
            "reasons": list(d.reasons),
        }

    @staticmethod
    def _record_to_dict(r: TurnRecord) -> Dict[str, Any]:
        ev = r.evaluation
        return {
            "turn_index": r.turn_index,
            "phase": r.phase,
            "hand_text": r.hand_text,
            "wall_remaining": r.wall_remaining,
            "chosen_label": ev.chosen_label,
            "best_label": ev.best_label,
            "grade": ev.grade,
            "grade_cn": ev.grade_cn,
            "ev_loss": ev.ev_loss,
            "explanation": ev.explanation,
            "coaching_tip": ev.coaching_tip,
        }
