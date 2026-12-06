"""White-box Multi-Path Tile Efficiency + Expected Value (EV) Agent for Changsha Mahjong.

Dual role in the project:
1. Supervised Learning Teacher (启蒙老师): generates strong, rule-compliant Changsha Mahjong
   demonstrations on Mac Mini M4 to warm-start Colab GPU neural network training.
2. Explainable Diagnostic Engine (白盒诊断器): computes exact 5-path shanten, remaining live
   ukeire (有效进张), offensive EV, and opponent-meld defensive risk for every legal action.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from ...engine.actions import (
    ACTION_BU_BASE,
    ACTION_CHI_LEFT,
    ACTION_CHI_MID,
    ACTION_CHI_RIGHT,
    ACTION_DISCARD_BASE,
    ACTION_HAIDI_PASS,
    ACTION_HAIDI_TAKE,
    ACTION_HU,
    ACTION_KONG_BASE,
    ACTION_PASS,
    ACTION_PENG,
    ACTION_ZHONGTU_SIXI,
    is_bu_action,
    is_discard_action,
    is_kong_action,
    kong_action,
)
from ...engine.game_env import ChangshaMahjongEnv, Phase, PlayerState
from ...engine.hand_eval import (
    MultiShantenResult,
    compute_multi_shanten,
    evaluate_hu,
    get_waiting_tiles,
)
from ...engine.melds import Meld, MeldType
from ...engine.rule_config import RuleConfig
from ...engine.tiles import IS_258_ARRAY, NUM_TILE_TYPES, tile_rank, tile_suit, tile_to_cn


@dataclass
class ActionDiagnostic:
    """Structured white-box evaluation of a single legal action."""

    action: int
    total_ev: float
    offensive_ev: float
    danger_cost: float
    best_path: str
    best_shanten: int
    ukeire: int
    shanten_detail: Optional[MultiShantenResult] = None
    reasons: List[str] = field(default_factory=list)


class ShantenEVAgent:
    """White-box Changsha Mahjong EV & tile-efficiency player and analyzer."""

    def __init__(
        self,
        defense_weight: float = 1.0,
        dahu_preference: float = 1.0,
        kong_aggressiveness: float = 1.0,
    ) -> None:
        self.defense_weight = float(defense_weight)
        self.dahu_preference = float(dahu_preference)
        self.kong_aggressiveness = float(kong_aggressiveness)

    # -----------------------------------------------------------------------
    # Public Decision & Analysis API
    # -----------------------------------------------------------------------

    def select_action(self, env: ChangshaMahjongEnv, seat: Optional[int] = None) -> int:
        """Select the highest-EV legal action for `seat`."""
        s = env.active_agent if seat is None else int(seat)
        diags = self.analyze_legal_actions(env, s)
        if not diags:
            raise RuntimeError(f"No legal actions available for seat {s} in phase {env.phase}")
        return diags[0].action

    def analyze_legal_actions(self, env: ChangshaMahjongEnv, seat: int) -> List[ActionDiagnostic]:
        """Evaluate and rank all legal actions from highest to lowest white-box EV."""
        mask = env.get_legal_actions_mask(seat)
        legal = np.flatnonzero(mask).tolist()
        if not legal:
            return []
        if len(legal) == 1:
            return [
                ActionDiagnostic(
                    action=legal[0],
                    total_ev=0.0,
                    offensive_ev=0.0,
                    danger_cost=0.0,
                    best_path="唯一合法动作",
                    best_shanten=0,
                    ukeire=0,
                    reasons=["当前仅此一个合法选择"],
                )
            ]

        remaining_counts = self._compute_remaining_live_tiles(env, seat)
        danger_table = self._estimate_discard_danger(env, seat, remaining_counts)

        if env.phase == Phase.TURN_ACTION:
            diags = self._analyze_turn_actions(env, seat, legal, remaining_counts, danger_table)
        elif env.phase == Phase.CLAIM_RESPONSE:
            diags = self._analyze_claim_actions(env, seat, legal, remaining_counts, danger_table)
        elif env.phase in (Phase.QIANG_RESPONSE, Phase.KONG_FLIP_SELF, Phase.KONG_FLIP_PAO, Phase.HAIDI_SELF, Phase.HAIDI_PAO):
            diags = self._analyze_binary_or_kong_self(env, seat, legal, remaining_counts)
        elif env.phase == Phase.HAIDI_ASK:
            diags = self._analyze_haidi_ask(env, seat, legal, remaining_counts, danger_table)
        else:
            diags = [
                ActionDiagnostic(
                    action=a, total_ev=0.0, offensive_ev=0.0, danger_cost=0.0,
                    best_path="默认", best_shanten=0, ukeire=0,
                )
                for a in legal
            ]

        diags.sort(key=lambda d: d.total_ev, reverse=True)
        return diags

    # -----------------------------------------------------------------------
    # Live Tile Counting & Opponent Threat / Danger Model
    # -----------------------------------------------------------------------

    @staticmethod
    def _compute_remaining_live_tiles(env: ChangshaMahjongEnv, seat: int) -> np.ndarray:
        """Estimate unseen copies (0..4) of each tile type from `seat`'s legal perspective."""
        seen = env.players[seat].hand.astype(np.int32).copy()
        for s_idx in range(4):
            ps = env.players[s_idx]
            for m in ps.melds:
                if m.is_concealed and s_idx != seat:
                    continue
                for t in m.tiles:
                    seen[t] += 1
            for t in ps.discards:
                seen[t] += 1
            if s_idx != seat:
                seen += ps.revealed_tiles.astype(np.int32)
        return np.clip(4 - seen, 0, 4)

    def _estimate_discard_danger(
        self,
        env: ChangshaMahjongEnv,
        seat: int,
        remaining_counts: np.ndarray,
    ) -> np.ndarray:
        """Estimate expected deal-in loss for discarding each tile 0..26.

        Considers:
        - Game progress (wall remaining)
        - Opponent kong-lock (100% tenpai!)
        - Opponent melds: 清一色 suit concentration, 将将胡 258 melds, 碰碰胡/全球人 meld counts
        - Opponent opening reveals (板板胡 -> 258 safe early, 缺一色 -> missing suit safe)
        - Tile visibility (already discarded by opponent / visible 3-4 copies -> much safer)
        """
        danger = np.zeros(NUM_TILE_TYPES, dtype=np.float64)
        wall_rem = env.wall.remaining
        # Progress ramps smoothly from 0.15 early game -> 1.0 late game
        progress = float(np.clip(1.0 - (wall_rem - 6) / 48.0, 0.12, 1.0))

        for offset in range(1, 4):
            opp = env.players[(seat + offset) % 4]
            opp_discards_set = set(opp.discards)
            opp_recent = set(opp.discards[-3:]) if opp.discards else set()

            # Estimate opponent's tenpai probability & expected win value
            n_melds = len(opp.melds)
            if opp.is_kong_locked:
                tenpai_prob = 0.98
                expected_val = 4.5
            else:
                tenpai_prob = min(0.85, progress * (0.25 + 0.18 * n_melds))
                expected_val = 1.6  # Average Xiaohu / occasional Dahu

            # Meld pattern reading (大胡读牌!)
            meld_suits = {m.suit for m in opp.melds if not m.is_concealed}
            suspected_qys_suit = -1
            if n_melds >= 2 and len(meld_suits) == 1:
                suspected_qys_suit = next(iter(meld_suits))
                expected_val = max(expected_val, 5.5)
                tenpai_prob = min(0.92, tenpai_prob + 0.20)

            suspected_jjh = (n_melds >= 2 and all(m.all_258 for m in opp.melds if not m.is_concealed))
            if suspected_jjh:
                expected_val = max(expected_val, 5.5)
                tenpai_prob = min(0.90, tenpai_prob + 0.18)

            suspected_pph = (n_melds >= 2 and all(not m.is_chi for m in opp.melds))
            if suspected_pph:
                expected_val = max(expected_val, 4.5)

            if n_melds >= 3:
                expected_val = max(expected_val, 5.0)
                tenpai_prob = min(0.95, tenpai_prob + 0.20)

            # Determine per-tile deal-in probability against this opponent
            for t in range(NUM_TILE_TYPES):
                # Safe if opponent already discarded it (现物安全 in Changsha for basic waits)
                if t in opp_discards_set:
                    base_p = 0.015 if t in opp_recent else 0.035
                else:
                    # Live unseen tiles are more dangerous; middle tiles (3-7) more dangerous than 1/9
                    r = tile_rank(t)
                    centrality = 1.25 if 3 <= r <= 7 else (1.05 if r in (2, 8) else 0.80)
                    vis_factor = 0.25 if remaining_counts[t] == 0 else (0.55 if remaining_counts[t] == 1 else 1.0)
                    base_p = 0.085 * centrality * vis_factor

                    # Special suit / 258 threat amplifiers
                    if suspected_qys_suit != -1:
                        if tile_suit(t) == suspected_qys_suit:
                            base_p *= 2.4
                        else:
                            base_p *= 0.20
                    if suspected_jjh:
                        if IS_258_ARRAY[t]:
                            base_p *= 2.3
                        else:
                            base_p *= 0.25
                    # 258 tiles are slightly higher danger in Changsha due to Xiaohu 258-pair requirement
                    if IS_258_ARRAY[t]:
                        base_p *= 1.15

                danger[t] += tenpai_prob * base_p * expected_val

        return danger * self.defense_weight

    # -----------------------------------------------------------------------
    # 13-Tile Hand Offensive EV Evaluator (5-Path Parallel + Ukeire)
    # -----------------------------------------------------------------------

    def evaluate_13_hand_ev(
        self,
        counts_13: np.ndarray,
        melds: Sequence[Meld],
        remaining_counts: np.ndarray,
        config: RuleConfig,
        wall_remaining: int,
    ) -> Tuple[float, str, int, int, MultiShantenResult]:
        """Evaluate offensive expected value of a 13-(3*melds) concealed hand.

        Returns:
            (offensive_ev, best_path_name, best_shanten, best_ukeire, multi_shanten)
        """
        ms = compute_multi_shanten(counts_13, melds)

        # Urgency factor: when wall is short, higher shanten decays faster
        draws_left = max(1.0, wall_remaining / 4.0)
        step_decay = float(np.clip(0.28 + 0.025 * draws_left, 0.28, 0.56))

        # Expected effective multiplier from 2-bird directional exponential Niao (~1.8x average)
        niao_mult = 1.75 if config.niao_count >= 2 else (1.35 if config.niao_count == 1 else 1.0)

        # Compute path candidates: (name, shanten, base_score, compute_ukeire_fn)
        candidates: List[Tuple[str, int, float]] = [
            ("258平胡", ms.pinghu_258, float(config.xiaohu_base_score)),
            ("将将胡", ms.jiangjianghu, float(config.dahu_base_score) * self.dahu_preference),
            ("七小对", ms.qiduizi, float(config.dahu_base_score) * self.dahu_preference),
            ("碰碰胡", ms.pengpenghu, float(config.dahu_base_score) * self.dahu_preference),
            ("清一色", ms.qingyise, float(config.dahu_base_score) * self.dahu_preference),
        ]

        # Check for stacked Dahu synergy (e.g., 清一色 + 七对 or 清一色 + 碰碰胡 or 将将胡 + 碰碰胡)
        if ms.qingyise <= 2 and ms.pengpenghu <= 2:
            candidates.append(("清一色+碰碰胡", max(ms.qingyise, ms.pengpenghu), 2.0 * config.dahu_base_score * self.dahu_preference))
        if ms.qingyise <= 2 and ms.qiduizi <= 2:
            candidates.append(("清一色+七对", max(ms.qingyise, ms.qiduizi), 2.0 * config.dahu_base_score * self.dahu_preference))
        if ms.jiangjianghu <= 2 and ms.pengpenghu <= 2:
            candidates.append(("将将胡+碰碰胡", max(ms.jiangjianghu, ms.pengpenghu), 2.0 * config.dahu_base_score * self.dahu_preference))

        # Fast ukeire estimation for top viable paths (within min_shanten + 1)
        min_s = ms.min_shanten
        best_ev = -1e9
        best_name = "258平胡"
        best_s = min_s
        best_uk = 0
        total_synergy_ev = 0.0

        # Exact waits when tenpai!
        exact_waits: Optional[List[int]] = None
        if min_s == 0:
            exact_waits = get_waiting_tiles(counts_13, melds, config, is_dahu_event=False)

        for name, sh, base_val in candidates:
            if sh > 6 or sh > min_s + 2:
                continue

            if sh == 0 and exact_waits is not None:
                # Filter waits & compute exact live winning tiles and average win base score
                live_waits = 0
                weighted_score = 0.0
                for wt in exact_waits:
                    rem_wt = int(remaining_counts[wt])
                    if rem_wt <= 0:
                        continue
                    c_tmp = counts_13.copy()
                    c_tmp[wt] += 1
                    hres = evaluate_hu(c_tmp, melds, config)
                    if hres.can_hu:
                        live_waits += rem_wt
                        weighted_score += rem_wt * hres.base_score
                if live_waits == 0:
                    path_ev = 0.05 * base_val
                    uk = 0
                else:
                    avg_base = weighted_score / live_waits
                    # Probability of winning before wall ends increases smoothly with live_waits
                    win_prob = 1.0 - float(np.exp(-0.14 * live_waits * min(1.3, draws_left / 5.0)))
                    path_ev = win_prob * avg_base * niao_mult * 1.45  # Self-draw hits 3 players!
                    uk = live_waits
            else:
                uk = self._fast_path_ukeire(counts_13, melds, ms, name, sh, remaining_counts)
                # Combine shanten depth with live tile acceptance (ukeire)
                speed_factor = (step_decay ** sh) * (0.35 + 0.65 * (1.0 - float(np.exp(-0.075 * uk))))
                path_ev = speed_factor * base_val * niao_mult * 1.35

            # Slight bonus for having an existing 258 pair on Pinghu path
            if name == "258平胡":
                has_258_pair = any(counts_13[t] >= 2 for t in range(NUM_TILE_TYPES) if IS_258_ARRAY[t])
                if has_258_pair:
                    path_ev += 0.12

            if path_ev > best_ev:
                best_ev = path_ev
                best_name = name
                best_s = sh
                best_uk = uk
            total_synergy_ev += path_ev * 0.12  # Multi-path flexibility bonus

        # Blend primary path EV with small multi-path optionality bonus
        combined_ev = best_ev + 0.15 * max(0.0, total_synergy_ev - best_ev * 0.12)
        return combined_ev, best_name, best_s, best_uk, ms

    def _fast_path_ukeire(
        self,
        counts_13: np.ndarray,
        melds: Sequence[Meld],
        ms: MultiShantenResult,
        path_name: str,
        current_sh: int,
        remaining_counts: np.ndarray,
    ) -> int:
        """Compute live effective tile count (有效进张) for a specific winning path."""
        if path_name == "将将胡":
            # Any live 2/5/8 tile improves 将将胡!
            return int(sum(int(remaining_counts[t]) for t in range(NUM_TILE_TYPES) if IS_258_ARRAY[t]))

        if path_name == "七小对":
            # Any live copy of a tile we hold odd count (1 or 3) completes a pair!
            return int(sum(int(remaining_counts[t]) for t in range(NUM_TILE_TYPES) if counts_13[t] in (1, 3)))

        if path_name == "碰碰胡":
            # Live copies of pairs (to make triplet) or singles (to make pair)
            uk = 0
            for t in range(NUM_TILE_TYPES):
                if counts_13[t] == 2:
                    uk += int(remaining_counts[t]) * 2  # High-value triplet upgrade
                elif counts_13[t] == 1:
                    uk += int(remaining_counts[t])
            return uk // 2 if uk > 0 else 0

        if path_name.startswith("清一色"):
            suit = ms.best_suit_for_qingyise
            base = suit * 9
            uk = 0
            for r in range(9):
                t = base + r
                if remaining_counts[t] <= 0:
                    continue
                # Any tile adjacent or equal to existing in-suit tile is effective
                near = False
                for dr in (-2, -1, 0, 1, 2):
                    if 0 <= r + dr < 9 and counts_13[base + r + dr] > 0:
                        near = True
                        break
                if near:
                    uk += int(remaining_counts[t])
            return uk

        # For 258平胡 (when sh <= 2, compute exact shanten-improving tiles via single compiled Numba call!)
        if current_sh <= 2:
            from ...engine.hand_eval import compute_pinghu_258_ukeire
            return compute_pinghu_258_ukeire(counts_13, len(melds), current_sh, remaining_counts)

        # Fast proxy for sh >= 3
        uk = 0
        for t in range(NUM_TILE_TYPES):
            if remaining_counts[t] <= 0:
                continue
            suit = tile_suit(t)
            r = t % 9
            base = suit * 9
            if any(0 <= r + dr < 9 and counts_13[base + r + dr] > 0 for dr in (-1, 0, 1)):
                uk += int(remaining_counts[t])
        return uk

    # -----------------------------------------------------------------------
    # Phase-Specific Action Analyzers
    # -----------------------------------------------------------------------

    def _analyze_turn_actions(
        self,
        env: ChangshaMahjongEnv,
        seat: int,
        legal: List[int],
        remaining_counts: np.ndarray,
        danger_table: np.ndarray,
    ) -> List[ActionDiagnostic]:
        p = env.players[seat]
        diags: List[ActionDiagnostic] = []

        for act in legal:
            if act == ACTION_HU:
                hres = evaluate_hu(p.hand, p.melds, env.config, suppress_new_quanqiuren=p.suppress_new_quanqiuren(env.config))
                ev = hres.base_score * 3.0 * 1.75 + 20.0
                diags.append(ActionDiagnostic(
                    action=act, total_ev=ev, offensive_ev=ev, danger_cost=0.0,
                    best_path="自摸胡牌", best_shanten=-1, ukeire=0,
                    reasons=[f"自摸胡牌（基础分 {hres.base_score} 分）"],
                ))
            elif act == ACTION_ZHONGTU_SIXI:
                # 中途四喜 is free immediate positive EV (~+5.0 total across 3 opponents)
                diags.append(ActionDiagnostic(
                    action=act, total_ev=15.0, offensive_ev=15.0, danger_cost=0.3,
                    best_path="中途四喜", best_shanten=0, ukeire=0,
                    reasons=["即时结算中途四喜（3 家赔付 + 骰子翻倍，期望正收益极高）"],
                ))
            elif is_discard_action(act):
                t = act - ACTION_DISCARD_BASE
                c_after = p.hand.copy()
                c_after[t] -= 1
                off_ev, path_name, sh, uk, ms = self.evaluate_13_hand_ev(
                    c_after, p.melds, remaining_counts, env.config, env.wall.remaining
                )
                d_cost = float(danger_table[t])
                tot = off_ev - d_cost
                reasons = [f"主攻路线：{path_name}（{sh} 向听，有效进张 {uk} 张）"]
                if d_cost >= 0.45:
                    reasons.append(f"点炮风险较高（风险代价 -{d_cost:.2f}）")
                elif d_cost <= 0.12:
                    reasons.append("安全度高")
                diags.append(ActionDiagnostic(
                    action=act, total_ev=tot, offensive_ev=off_ev, danger_cost=d_cost,
                    best_path=path_name, best_shanten=sh, ukeire=uk, shanten_detail=ms, reasons=reasons,
                ))
            elif is_bu_action(act):
                t = act - ACTION_BU_BASE
                # Bu draws 1 tail tile; check if breaking 七对 or risking 抢补
                is_huitou = p.hand[t] < 4
                c_after = p.hand.copy()
                melds_after = list(p.melds)
                if is_huitou:
                    c_after[t] -= 1
                    melds_after = [
                        Meld(MeldType.BU_HUITOU, (t,) * 4, m.from_player) if (m.is_peng and m.tiles[0] == t) else m
                        for m in p.melds
                    ]
                else:
                    c_after[t] -= 4
                    melds_after.append(Meld(MeldType.BU_AN, (t,) * 4, -1))
                off_ev, path_name, sh, uk, ms = self.evaluate_13_hand_ev(
                    c_after, melds_after, remaining_counts, env.config, max(1, env.wall.remaining - 1)
                )
                # Slight bonus for free extra draw (speeds up hand by ~0.5 turns)
                off_ev += 0.25
                d_cost = float(danger_table[t] * 0.6) if is_huitou else 0.0
                diags.append(ActionDiagnostic(
                    action=act, total_ev=off_ev - d_cost, offensive_ev=off_ev, danger_cost=d_cost,
                    best_path=f"补张→{path_name}", best_shanten=sh, ukeire=uk, shanten_detail=ms,
                    reasons=[f"补张多摸 1 张牌，补后 {path_name} {sh} 向听（进张 {uk}）"],
                ))
            elif is_kong_action(act):
                t = act - ACTION_KONG_BASE
                diag_k = self._evaluate_open_kong_ev(env, seat, t, remaining_counts, danger_table, is_from_discard=False)
                diags.append(diag_k)

        return diags

    def _evaluate_open_kong_ev(
        self,
        env: ChangshaMahjongEnv,
        seat: int,
        tile: int,
        remaining_counts: np.ndarray,
        danger_table: np.ndarray,
        is_from_discard: bool,
    ) -> ActionDiagnostic:
        """EV model for Changsha Open Kong (2-tile physical flip + 杠上开花 vs 杠上炮 + lock)."""
        p = env.players[seat]
        c_after = p.hand.copy()
        melds_after = list(p.melds)
        is_huitou = (not is_from_discard) and (p.hand[tile] < 4)

        if is_from_discard:
            c_after[tile] -= 3
            melds_after.append(Meld(MeldType.KONG_MING, (tile,) * 4, -1))
        elif is_huitou:
            c_after[tile] -= 1
            melds_after = [
                Meld(MeldType.KONG_HUITOU, (tile,) * 4, m.from_player) if (m.is_peng and m.tiles[0] == tile) else m
                for m in p.melds
            ]
        else:
            c_after[tile] -= 4
            melds_after.append(Meld(MeldType.KONG_AN, (tile,) * 4, -1))

        waits = get_waiting_tiles(c_after, melds_after, env.config, is_dahu_event=False)
        live_waits = sum(int(remaining_counts[w]) for w in waits)
        total_unseen = max(1, int(remaining_counts.sum()))

        # Expected win value on 杠上开花 (base + 4 Dahu, paid by 3 opponents, ~1.75x niao)
        avg_bloom_base = 4.0
        if live_waits > 0:
            ws = 0.0
            for w in waits:
                rw = int(remaining_counts[w])
                if rw > 0:
                    ct = c_after.copy()
                    ct[w] += 1
                    hr = evaluate_hu(ct, melds_after, env.config, is_gangshangkaihua=True)
                    ws += rw * hr.base_score
            avg_bloom_base = ws / live_waits

        # Probability of hitting at least 1 wait in 2 flipped tiles
        p_hit_1 = min(1.0, live_waits / total_unseen)
        p_bloom = 1.0 - (1.0 - p_hit_1) ** 2
        bloom_ev = p_bloom * avg_bloom_base * 3.0 * 1.75

        # Ongoing locked-tenpai EV if flip misses
        base_tenpai_ev, path_name, _, _, ms = self.evaluate_13_hand_ev(
            c_after, melds_after, remaining_counts, env.config, max(1, env.wall.remaining - 2)
        )
        ongoing_ev = (1.0 - p_bloom) * base_tenpai_ev * 0.90

        # Risk: 2 random flipped tiles can deal-in 杠上炮 (+4 Dahu) + 抢杠胡 if 回头明开杠
        avg_tile_danger = float(np.mean(danger_table))
        gangshangpao_risk = (1.0 - p_bloom) * 2.0 * (avg_tile_danger * 2.2)
        qiang_risk = float(danger_table[tile] * 2.5) if is_huitou else 0.0
        total_risk = gangshangpao_risk + qiang_risk

        off_ev = (bloom_ev + ongoing_ev) * self.kong_aggressiveness
        return ActionDiagnostic(
            action=kong_action(tile),
            total_ev=off_ev - total_risk,
            offensive_ev=off_ev,
            danger_cost=total_risk,
            best_path=f"开杠({path_name})",
            best_shanten=0,
            ukeire=live_waits,
            shanten_detail=ms,
            reasons=[
                f"开杠摇两张：听 {live_waits} 张，杠上开花命中率约 {p_bloom*100:.1f}%",
                f"杠上炮/抢杠综合风险 -{total_risk:.2f}",
            ],
        )

    def _analyze_claim_actions(
        self,
        env: ChangshaMahjongEnv,
        seat: int,
        legal: List[int],
        remaining_counts: np.ndarray,
        danger_table: np.ndarray,
    ) -> List[ActionDiagnostic]:
        assert env._pending_claim is not None
        pc = env._pending_claim
        tile = pc.tile
        p = env.players[seat]
        diags: List[ActionDiagnostic] = []

        # Baseline PASS EV (keep current 13-tile hand untouched)
        pass_ev, pass_path, pass_sh, pass_uk, pass_ms = self.evaluate_13_hand_ev(
            p.hand, p.melds, remaining_counts, env.config, env.wall.remaining
        )

        for act in legal:
            if act == ACTION_HU:
                hres = pc.hu_results[seat]
                ev = hres.base_score * 1.75 + 18.0
                diags.append(ActionDiagnostic(
                    action=act, total_ev=ev, offensive_ev=ev, danger_cost=0.0,
                    best_path="点炮胡牌", best_shanten=-1, ukeire=0,
                    reasons=[f"直接胡牌（基础分 {hres.base_score} 分）"],
                ))
            elif act == ACTION_PASS:
                diags.append(ActionDiagnostic(
                    action=act, total_ev=pass_ev, offensive_ev=pass_ev, danger_cost=0.0,
                    best_path=f"过→{pass_path}", best_shanten=pass_sh, ukeire=pass_uk,
                    shanten_detail=pass_ms, reasons=[f"保持原手牌（{pass_path} {pass_sh} 向听）"],
                ))
            elif is_kong_action(act):
                diags.append(self._evaluate_open_kong_ev(env, seat, tile, remaining_counts, danger_table, is_from_discard=True))
            elif is_bu_action(act):
                c_after = p.hand.copy()
                c_after[tile] -= 3
                melds_after = list(p.melds) + [Meld(MeldType.BU_MING, (tile,) * 4, pc.discarder)]
                off_ev, path_name, sh, uk, ms = self.evaluate_13_hand_ev(
                    c_after, melds_after, remaining_counts, env.config, max(1, env.wall.remaining - 1)
                )
                diags.append(ActionDiagnostic(
                    action=act, total_ev=off_ev + 0.15, offensive_ev=off_ev + 0.15, danger_cost=0.0,
                    best_path=f"明补→{path_name}", best_shanten=sh, ukeire=uk, shanten_detail=ms,
                    reasons=[f"明补张推进 {path_name}（{sh} 向听）"],
                ))
            elif act in (ACTION_PENG, ACTION_CHI_LEFT, ACTION_CHI_MID, ACTION_CHI_RIGHT):
                c_after = p.hand.copy()
                if act == ACTION_PENG:
                    c_after[tile] -= 2
                    new_meld = Meld(MeldType.PENG, (tile, tile, tile), pc.discarder)
                    label = "碰"
                elif act == ACTION_CHI_LEFT:
                    c_after[tile + 1] -= 1
                    c_after[tile + 2] -= 1
                    new_meld = Meld(MeldType.CHI, (tile, tile + 1, tile + 2), pc.discarder)
                    label = "左吃"
                elif act == ACTION_CHI_MID:
                    c_after[tile - 1] -= 1
                    c_after[tile + 1] -= 1
                    new_meld = Meld(MeldType.CHI, (tile - 1, tile, tile + 1), pc.discarder)
                    label = "中吃"
                else:
                    c_after[tile - 2] -= 1
                    c_after[tile - 1] -= 1
                    new_meld = Meld(MeldType.CHI, (tile - 2, tile - 1, tile), pc.discarder)
                    label = "右吃"

                melds_after = list(p.melds) + [new_meld]
                # Find best post-meld discard!
                best_post_ev = -1e9
                best_post_off = -1e9
                best_post_d = 0.0
                best_post_path = ""
                best_post_sh = 99
                best_post_uk = 0
                best_post_ms = None
                for dt in range(NUM_TILE_TYPES):
                    if c_after[dt] <= 0:
                        continue
                    c_after[dt] -= 1
                    ev_o, p_name, sh, uk, ms = self.evaluate_13_hand_ev(
                        c_after, melds_after, remaining_counts, env.config, env.wall.remaining
                    )
                    c_after[dt] += 1
                    dc = float(danger_table[dt])
                    if ev_o - dc > best_post_ev:
                        best_post_ev = ev_o - dc
                        best_post_off = ev_o
                        best_post_d = dc
                        best_post_path = p_name
                        best_post_sh = sh
                        best_post_uk = uk
                        best_post_ms = ms

                # Small penalty for losing flexibility / exposing hand (smaller if advancing shanten!)
                exposure_penalty = 0.12 if best_post_sh < pass_sh else 0.35
                diags.append(ActionDiagnostic(
                    action=act,
                    total_ev=best_post_ev - exposure_penalty,
                    offensive_ev=best_post_off,
                    danger_cost=best_post_d + exposure_penalty,
                    best_path=f"{label}→{best_post_path}",
                    best_shanten=best_post_sh,
                    ukeire=best_post_uk,
                    shanten_detail=best_post_ms,
                    reasons=[f"{label}后主攻 {best_post_path}（{best_post_sh} 向听，进张 {best_post_uk}）"],
                ))

        return diags

    def _analyze_binary_or_kong_self(
        self,
        env: ChangshaMahjongEnv,
        seat: int,
        legal: List[int],
        remaining_counts: np.ndarray,
    ) -> List[ActionDiagnostic]:
        diags: List[ActionDiagnostic] = []
        for act in legal:
            if act == ACTION_HU:
                diags.append(ActionDiagnostic(
                    action=act, total_ev=25.0, offensive_ev=25.0, danger_cost=0.0,
                    best_path="胡牌", best_shanten=-1, ukeire=0, reasons=["满足胡牌条件，直接胡牌"],
                ))
            elif is_kong_action(act):
                diags.append(ActionDiagnostic(
                    action=act, total_ev=5.0, offensive_ev=5.0, danger_cost=0.0,
                    best_path="连杠", best_shanten=0, ukeire=0, reasons=["一杠到底规则触发连杠"],
                ))
            else:
                diags.append(ActionDiagnostic(
                    action=act, total_ev=0.0, offensive_ev=0.0, danger_cost=0.0,
                    best_path="过", best_shanten=0, ukeire=0, reasons=["放弃当前动作"],
                ))
        return diags

    def _analyze_haidi_ask(
        self,
        env: ChangshaMahjongEnv,
        seat: int,
        legal: List[int],
        remaining_counts: np.ndarray,
        danger_table: np.ndarray,
    ) -> List[ActionDiagnostic]:
        """Evaluate taking Haidi (海底捞月 + 海底双鸟) vs passing (avoid 海底炮)."""
        p = env.players[seat]
        waits = get_waiting_tiles(
            p.hand, p.melds, env.config, is_dahu_event=True,
            suppress_new_quanqiuren=p.suppress_new_quanqiuren(env.config),
        )
        live_waits = sum(int(remaining_counts[w]) for w in waits)
        total_unseen = max(1, int(remaining_counts.sum()))
        p_win = min(1.0, live_waits / total_unseen)

        # 海底捞月 hits 3 opponents with >=4 base score AND 2x identical bird tile (~1.75x avg)
        take_gain = p_win * 4.5 * 3.0 * 1.75
        # Risk of 海底炮 if miss (opponent wins >=4 base + 2x identical bird tile!)
        avg_danger = float(np.mean(danger_table))
        take_risk = (1.0 - p_win) * avg_danger * 3.2
        take_ev = take_gain - take_risk

        return [
            ActionDiagnostic(
                action=ACTION_HAIDI_TAKE, total_ev=take_ev, offensive_ev=take_gain, danger_cost=take_risk,
                best_path="要海底", best_shanten=0, ukeire=live_waits,
                reasons=[f"海底捞月命中率约 {p_win*100:.1f}%（听 {live_waits} 张），海底炮风险 -{take_risk:.2f}"],
            ),
            ActionDiagnostic(
                action=ACTION_HAIDI_PASS, total_ev=0.0, offensive_ev=0.0, danger_cost=0.0,
                best_path="不要海底", best_shanten=0, ukeire=live_waits,
                reasons=["放弃海底，规避海底炮风险"],
            ),
        ]
