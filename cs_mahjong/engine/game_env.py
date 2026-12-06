"""Deterministic Changsha Mahjong (v1.0) AEC-style game engine state machine.

Strictly implements all rules in changsha_mahjong_rule_spec.md (v1.0 locked):
- 108 tiles, dealer 14 / others 13
- Opening hands (起手胡) with minimal partial reveal + 2-dice directional exponential scoring
- Mid-game Four-of-a-Kind (中途四喜) with minimal partial reveal + 2-dice scoring
- Priority: Hu (Tongpao) > Kong / Bu / Peng > Chi
- 先碰后杠 (can Peng even with 3 in hand, then 回头开杠 once tenpai)
- 允许过手碰 (Rule 3.5), 允许吃后打同张 (Rule 3.6), 开启过手胡 (Rule 3.4)
- 补张 vs 开杠:
    * Forbidden when wall.remaining <= 1 (Rule 4.0)
    * 抢回头明补 -> opponent's own hand score, no extra fan (Rule 4.1)
    * 抢回头明开杠 -> 抢杠胡大胡 +4 (Rule 4.2.5 / 8.3)
    * 开杠 locks hand + PhysicalWall stack dice flip + 一杠到底 mandatory chain kong
      with no new牌型/升番 upgrade (Rule 4.2.1 - 4.2.4)
- Haidi: counterclockwise from (last_drawer + 1) % 4, tenpai-only, haidi tile duplicated
  as all N bird tiles (Rule 6)
- Scoring: no dealer diff, 1/4 linear dahu, directional exponential Niao, Tongpao anchored
  on discarder, 32-point cap, optional expected-value variance reduction for RL (Rule 7 & 8)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .actions import (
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
    NUM_ACTIONS,
    bu_action,
    discard_action,
    is_bu_action,
    is_discard_action,
    is_kong_action,
    kong_action,
)
from .hand_eval import (
    HuResult,
    QishouHit,
    check_qishou_hu,
    evaluate_hu,
    find_zhongtu_sixi_tiles,
    is_tenpai,
)
from .melds import Meld, MeldType
from .rule_config import RuleConfig
from .scoring import score_hu, score_qishou_or_zhongtu
from .tiles import NUM_TILE_TYPES, tile_suit, tiles_to_counts
from .wall import PhysicalWall


class Phase(IntEnum):
    TURN_ACTION = 0        # Active player chooses discard / bu / kong / zimo-hu / zhongtu-sixi
    CLAIM_RESPONSE = 1     # Other players respond to a discarded tile (Hu / Kong / Bu / Peng / Chi / Pass)
    QIANG_RESPONSE = 2     # Other players respond to 回头明补 or 回头明开杠 (Hu / Pass)
    KONG_FLIP_SELF = 3     # Kong player responds to flipped tile(s) (杠上开花 Hu / mandatory chain-kong / Pass)
    KONG_FLIP_PAO = 4      # Other players respond to flipped tile(s) for 杠上炮 (Hu / Pass)
    HAIDI_ASK = 5          # Tenpai player asked to take/pass the final Haidi tile
    HAIDI_SELF = 6         # Haidi taker can win 海底捞月 (Hu / Pass)
    HAIDI_PAO = 7          # Other players respond to discarded Haidi tile for 海底炮 (Hu / Pass)
    GAME_OVER = 8


@dataclass
class PlayerState:
    """Per-seat mutable state."""

    seat: int
    hand: np.ndarray = field(default_factory=lambda: np.zeros(NUM_TILE_TYPES, dtype=np.int8))
    melds: List[Meld] = field(default_factory=list)
    discards: List[int] = field(default_factory=list)

    # Opening / mid-game reveal info (strict partial observability)
    qishou_hits: List[str] = field(default_factory=list)
    revealed_tiles: np.ndarray = field(default_factory=lambda: np.zeros(NUM_TILE_TYPES, dtype=np.int8))
    revealed_full_hand_flags: List[str] = field(default_factory=list)  # e.g., ["板板胡", "缺一色"]
    claimed_sixi_tiles: List[int] = field(default_factory=list)

    # Kong lock & 一杠到底 state
    is_kong_locked: bool = False
    kong_count: int = 0
    had_quanqiuren_on_first_kong: bool = False

    # 过手胡 (reset on own draw or meld)
    guoshou_hu_min_score: int = 0

    # Score accumulated in current round (including qishou/zhongtu + final hu)
    round_score: float = 0.0

    def suppress_new_quanqiuren(self, config: RuleConfig) -> bool:
        """Rule 4.2.4: chained kong cannot newly confer 全球人."""
        return (
            config.kong_chain_no_upgrade
            and self.kong_count >= 2
            and not self.had_quanqiuren_on_first_kong
        )


@dataclass
class PendingQiang:
    actor: int
    tile: int
    is_kong: bool          # True = 回头明开杠 (Dahu), False = 回头明补 (no extra fan)
    eligible: List[int]
    responses: Dict[int, int] = field(default_factory=dict)
    hu_results: Dict[int, HuResult] = field(default_factory=dict)


@dataclass
class PendingClaim:
    discarder: int
    tile: int
    is_gangshangpao: bool
    eligible: List[int]
    legal_per_seat: Dict[int, np.ndarray]
    hu_results: Dict[int, HuResult]
    responses: Dict[int, int] = field(default_factory=dict)
    remaining_kong_tiles: List[int] = field(default_factory=list)


@dataclass
class PendingKongFlip:
    actor: int
    flipped_tiles: List[int]
    used_stack: int
    self_hu_tile: Optional[int] = None
    self_hu_result: Optional[HuResult] = None
    chain_kong_tiles: List[int] = field(default_factory=list)
    # For KONG_FLIP_PAO stage (simultaneous Hu check across all flipped tiles)
    pao_eligible: List[int] = field(default_factory=list)
    pao_hu_results: Dict[int, Tuple[int, HuResult]] = field(default_factory=dict)
    pao_responses: Dict[int, int] = field(default_factory=dict)


@dataclass
class PendingHaidi:
    order: List[int]        # Counterclockwise tenpai seats
    cursor: int = 0
    taker: Optional[int] = None
    haidi_tile: Optional[int] = None
    self_hu_result: Optional[HuResult] = None
    pao_eligible: List[int] = field(default_factory=list)
    pao_hu_results: Dict[int, HuResult] = field(default_factory=dict)
    pao_responses: Dict[int, int] = field(default_factory=dict)


class ChangshaMahjongEnv:
    """Single-hand deterministic state machine for Changsha Mahjong (v1.0)."""

    def __init__(self, config: Optional[RuleConfig] = None, seed: Optional[int] = None) -> None:
        self.config: RuleConfig = config if config is not None else RuleConfig()
        self.rng: np.random.Generator = np.random.default_rng(seed)

        # Round state (initialized in reset)
        self.dealer: int = 0
        self.players: List[PlayerState] = [PlayerState(seat=i) for i in range(4)]
        self.wall: PhysicalWall = PhysicalWall(rng=self.rng)
        self.phase: Phase = Phase.GAME_OVER
        self.current_player: int = 0
        self.active_agent: int = 0
        self.last_drawer: int = 0
        self.last_drawn_tile: Optional[int] = None
        self.piao: List[int] = [0, 0, 0, 0]

        # Pending sub-phase contexts
        self._pending_qiang: Optional[PendingQiang] = None
        self._pending_claim: Optional[PendingClaim] = None
        self._pending_kong_flip: Optional[PendingKongFlip] = None
        self._pending_haidi: Optional[PendingHaidi] = None

        # Round summary / telemetry
        self.turn_count: int = 0
        self.step_count: int = 0
        self.done: bool = False
        self.winners: List[int] = []
        self.loser: Optional[int] = None
        self.win_details: Dict[int, HuResult] = {}
        self.niao_tiles: List[int] = []
        self.event_log: List[Dict[str, Any]] = []
        self.next_dealer: int = 0

        # Optional deterministic dice override queue for unit testing
        self._forced_dice_queue: List[Tuple[int, int]] = []

    def push_forced_dice(self, d1: int, d2: int) -> None:
        """Inject deterministic dice pair (d1, d2) for the next dice roll (testing helper)."""
        self._forced_dice_queue.append((int(d1), int(d2)))

    def _roll_two_dice(self) -> Tuple[int, int]:
        if self._forced_dice_queue:
            return self._forced_dice_queue.pop(0)
        vals = self.rng.integers(1, 7, size=2)
        return int(vals[0]), int(vals[1])

    # -----------------------------------------------------------------------
    # Reset & Deal
    # -----------------------------------------------------------------------

    def reset(
        self,
        *,
        dealer: int = 0,
        seed: Optional[int] = None,
        preset_wall_tiles: Optional[Sequence[int]] = None,
        piao: Optional[Sequence[int]] = None,
        forced_dice: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> int:
        """Start a fresh hand and return the first `active_agent` seat."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._forced_dice_queue = list(forced_dice) if forced_dice else []

        self.dealer = int(dealer) % 4
        self.players = [PlayerState(seat=i) for i in range(4)]
        self.wall = PhysicalWall(tiles=preset_wall_tiles, rng=self.rng)
        self.piao = [int(x) for x in piao] if piao is not None else [0, 0, 0, 0]

        self._pending_qiang = None
        self._pending_claim = None
        self._pending_kong_flip = None
        self._pending_haidi = None

        self.turn_count = 0
        self.step_count = 0
        self.done = False
        self.winners = []
        self.loser = None
        self.win_details = {}
        self.niao_tiles = []
        self.event_log = []
        self.next_dealer = self.dealer

        # Deal: dealer gets 14, others get 13 (standard counterclockwise from dealer)
        for offset in range(4):
            seat = (self.dealer + offset) % 4
            n_deal = 14 if offset == 0 else 13
            dealt = self.wall.draw_many_normal(n_deal)
            self.players[seat].hand = tiles_to_counts(dealt)
            if offset == 0:
                self.last_drawn_tile = dealt[-1]

        self.current_player = self.dealer
        self.last_drawer = self.dealer

        # Resolve 起手胡 (Rule 2) in counterclockwise order starting from dealer
        if self.config.auto_claim_qishou:
            self._resolve_opening_hands()

        self.phase = Phase.TURN_ACTION
        self.active_agent = self.dealer
        return self.active_agent

    def _resolve_opening_hands(self) -> None:
        for offset in range(4):
            seat = (self.dealer + offset) % 4
            p = self.players[seat]
            hits: List[QishouHit] = check_qishou_hu(p.hand, self.config)
            for hit in hits:
                p.qishou_hits.append(hit.name)
                if hit.reveals_full_hand:
                    p.revealed_full_hand_flags.append(hit.name)
                for t in hit.revealed_tiles:
                    if p.revealed_tiles[t] < p.hand[t]:
                        p.revealed_tiles[t] += 1
                if hit.name == "大四喜" and hit.revealed_tiles:
                    p.claimed_sixi_tiles.append(hit.revealed_tiles[0])

                dice = self._roll_two_dice()
                deltas = score_qishou_or_zhongtu(seat, dice, self.config, piao=self.piao)
                for i in range(4):
                    p_i = self.players[i]
                    p_i.round_score += float(deltas[i])

                self.event_log.append(
                    {
                        "type": "qishou_hu",
                        "seat": seat,
                        "name": hit.name,
                        "revealed": list(hit.revealed_tiles),
                        "dice": dice,
                        "deltas": deltas.tolist(),
                    }
                )

    # -----------------------------------------------------------------------
    # Legal Action Mask
    # -----------------------------------------------------------------------

    def get_legal_actions_mask(self, seat: Optional[int] = None) -> np.ndarray:
        """Return a length-90 boolean mask of strictly legal actions for `active_agent`."""
        mask = np.zeros(NUM_ACTIONS, dtype=np.bool_)
        if self.done or self.phase == Phase.GAME_OVER:
            return mask

        target_seat = self.active_agent if seat is None else int(seat)
        if target_seat != self.active_agent:
            return mask

        if self.phase == Phase.TURN_ACTION:
            return self._legal_mask_turn_action(target_seat)
        if self.phase == Phase.CLAIM_RESPONSE:
            assert self._pending_claim is not None
            return self._pending_claim.legal_per_seat[target_seat].copy()
        if self.phase == Phase.QIANG_RESPONSE:
            mask[ACTION_HU] = True
            mask[ACTION_PASS] = True
            return mask
        if self.phase == Phase.KONG_FLIP_SELF:
            assert self._pending_kong_flip is not None
            if self._pending_kong_flip.self_hu_tile is not None:
                mask[ACTION_HU] = True
            if self._pending_kong_flip.chain_kong_tiles:
                for kt in self._pending_kong_flip.chain_kong_tiles:
                    mask[kong_action(kt)] = True
                # Under 一杠到底, cannot pass if a chain-kong is available (unless choosing HU)
                if not self.config.kong_must_continue_all:
                    mask[ACTION_PASS] = True
            else:
                mask[ACTION_PASS] = True
            return mask
        if self.phase == Phase.KONG_FLIP_PAO:
            mask[ACTION_HU] = True
            mask[ACTION_PASS] = True
            return mask
        if self.phase == Phase.HAIDI_ASK:
            mask[ACTION_HAIDI_TAKE] = True
            mask[ACTION_HAIDI_PASS] = True
            return mask
        if self.phase == Phase.HAIDI_SELF:
            mask[ACTION_HU] = True
            mask[ACTION_PASS] = True
            return mask
        if self.phase == Phase.HAIDI_PAO:
            mask[ACTION_HU] = True
            mask[ACTION_PASS] = True
            return mask

        return mask

    def _can_open_kong_from_turn(self, p: PlayerState, tile: int) -> Tuple[bool, Optional[MeldType]]:
        """Check whether player `p` on their own turn can 暗开杠 or 回头明开杠 `tile`."""
        if self.config.forbid_bu_on_last_tile and self.wall.remaining <= 1:
            return False, None
        if self.wall.remaining <= 0:
            return False, None

        # Candidate 1: 暗开杠 (4 in concealed hand)
        if p.hand[tile] == 4:
            if not self.config.kong_requires_tenpai:
                return True, MeldType.KONG_AN
            c_after = p.hand.copy()
            c_after[tile] -= 4
            new_meld = Meld(MeldType.KONG_AN, (tile, tile, tile, tile), -1)
            melds_after = list(p.melds) + [new_meld]
            # Next kong count if executed
            next_suppress = (
                self.config.kong_chain_no_upgrade
                and (p.kong_count + 1) >= 2
                and not p.had_quanqiuren_on_first_kong
            )
            if is_tenpai(c_after, melds_after, self.config, suppress_new_quanqiuren=next_suppress):
                return True, MeldType.KONG_AN
            return False, None

        # Candidate 2: 回头明开杠 (1 in hand + existing PENG of tile)
        if p.hand[tile] >= 1 and any(m.is_peng and m.tiles[0] == tile for m in p.melds):
            if not self.config.kong_requires_tenpai:
                return True, MeldType.KONG_HUITOU
            c_after = p.hand.copy()
            c_after[tile] -= 1
            melds_after = []
            upgraded = False
            for m in p.melds:
                if not upgraded and m.is_peng and m.tiles[0] == tile:
                    melds_after.append(Meld(MeldType.KONG_HUITOU, (tile, tile, tile, tile), m.from_player))
                    upgraded = True
                else:
                    melds_after.append(m)
            next_suppress = (
                self.config.kong_chain_no_upgrade
                and (p.kong_count + 1) >= 2
                and not p.had_quanqiuren_on_first_kong
            )
            if is_tenpai(c_after, melds_after, self.config, suppress_new_quanqiuren=next_suppress):
                return True, MeldType.KONG_HUITOU
            return False, None

        return False, None

    def _can_ming_kong_from_discard(self, p: PlayerState, tile: int, discarder: int) -> bool:
        """Check whether player `p` can 明开杠 discarded `tile` (hand[tile] == 3 + tenpai)."""
        if self.config.forbid_bu_on_last_tile and self.wall.remaining <= 1:
            return False
        if self.wall.remaining <= 0 or p.hand[tile] < 3:
            return False
        if not self.config.kong_requires_tenpai:
            return True

        c_after = p.hand.copy()
        c_after[tile] -= 3
        new_meld = Meld(MeldType.KONG_MING, (tile, tile, tile, tile), discarder)
        melds_after = list(p.melds) + [new_meld]
        next_suppress = (
            self.config.kong_chain_no_upgrade
            and (p.kong_count + 1) >= 2
            and not p.had_quanqiuren_on_first_kong
        )
        return is_tenpai(c_after, melds_after, self.config, suppress_new_quanqiuren=next_suppress)

    def _legal_mask_turn_action(self, seat: int) -> np.ndarray:
        mask = np.zeros(NUM_ACTIONS, dtype=np.bool_)
        p = self.players[seat]

        # 1. Check Zimo Hu
        hu_res = evaluate_hu(
            p.hand,
            p.melds,
            self.config,
            suppress_new_quanqiuren=p.suppress_new_quanqiuren(self.config),
        )
        if hu_res.can_hu:
            mask[ACTION_HU] = True

        # 2. If hand is Kong-locked (Rule 4.2.1 & 4.2.4 一杠到底)
        if p.is_kong_locked:
            # Check mandatory chain-kong on self-turn (暗开杠 / 回头开杠)
            kong_tiles = []
            for t in range(NUM_TILE_TYPES):
                ok, _ = self._can_open_kong_from_turn(p, t)
                if ok:
                    kong_tiles.append(t)

            if kong_tiles:
                for t in kong_tiles:
                    mask[kong_action(t)] = True
                if self.config.kong_must_continue_all:
                    # Forced to kong (or Hu if also winning)
                    return mask

            # Otherwise must discard the newly drawn tile (摸切)
            if self.last_drawn_tile is not None and p.hand[self.last_drawn_tile] > 0:
                mask[discard_action(self.last_drawn_tile)] = True
            else:
                # Fallback safety (should never trigger in normal play)
                for t in range(NUM_TILE_TYPES):
                    if p.hand[t] > 0:
                        mask[discard_action(t)] = True
            return mask

        # 3. Unlocked normal turn: 中途四喜 (Rule 2.7)
        if self.config.zhongtu_sixi:
            sixi_tiles = find_zhongtu_sixi_tiles(p.hand, p.claimed_sixi_tiles)
            if sixi_tiles:
                mask[ACTION_ZHONGTU_SIXI] = True

        # 4. 补张 (暗补 / 回头明补) and 开杠 (暗开杠 / 回头明开杠)
        can_quad_wall = (self.wall.remaining > 1) if self.config.forbid_bu_on_last_tile else (self.wall.remaining > 0)
        if can_quad_wall:
            for t in range(NUM_TILE_TYPES):
                has_4 = p.hand[t] == 4
                has_huitou = p.hand[t] >= 1 and any(m.is_peng and m.tiles[0] == t for m in p.melds)
                if has_4 or has_huitou:
                    mask[bu_action(t)] = True
                    ok_kong, _ = self._can_open_kong_from_turn(p, t)
                    if ok_kong:
                        mask[kong_action(t)] = True

        # 5. Normal discards (any tile currently in hand)
        for t in range(NUM_TILE_TYPES):
            if p.hand[t] > 0:
                mask[discard_action(t)] = True

        return mask

    # -----------------------------------------------------------------------
    # Step Dispatcher
    # -----------------------------------------------------------------------

    def step(self, action: int) -> Tuple[int, np.ndarray, bool, Dict[str, Any]]:
        """Execute `action` for `self.active_agent`.

        Returns:
            (next_active_agent, step_score_deltas_4, done, info)
        """
        if self.done:
            raise RuntimeError("Cannot call step() after round is done.")

        mask = self.get_legal_actions_mask()
        if not (0 <= action < NUM_ACTIONS) or not mask[action]:
            raise ValueError(
                f"Illegal action {action} for seat {self.active_agent} in phase {self.phase.name}. "
                f"Legal actions: {np.flatnonzero(mask).tolist()}"
            )

        self.step_count += 1
        scores_before = np.array([p.round_score for p in self.players], dtype=np.float64)

        if self.phase == Phase.TURN_ACTION:
            self._step_turn_action(self.active_agent, action)
        elif self.phase == Phase.CLAIM_RESPONSE:
            self._step_claim_response(self.active_agent, action)
        elif self.phase == Phase.QIANG_RESPONSE:
            self._step_qiang_response(self.active_agent, action)
        elif self.phase == Phase.KONG_FLIP_SELF:
            self._step_kong_flip_self(self.active_agent, action)
        elif self.phase == Phase.KONG_FLIP_PAO:
            self._step_kong_flip_pao(self.active_agent, action)
        elif self.phase == Phase.HAIDI_ASK:
            self._step_haidi_ask(self.active_agent, action)
        elif self.phase == Phase.HAIDI_SELF:
            self._step_haidi_self(self.active_agent, action)
        elif self.phase == Phase.HAIDI_PAO:
            self._step_haidi_pao(self.active_agent, action)
        else:
            raise RuntimeError(f"Unhandled phase {self.phase}")

        scores_after = np.array([p.round_score for p in self.players], dtype=np.float64)
        step_deltas = scores_after - scores_before
        info: Dict[str, Any] = {
            "phase": self.phase.name,
            "wall_remaining": self.wall.remaining,
            "winners": list(self.winners),
            "loser": self.loser,
        }
        return self.active_agent, step_deltas, self.done, info

    # -----------------------------------------------------------------------
    # Phase Handlers
    # -----------------------------------------------------------------------

    def _step_turn_action(self, seat: int, action: int) -> None:
        p = self.players[seat]

        # 1. Self-draw Hu (自摸)
        if action == ACTION_HU:
            hu_res = evaluate_hu(
                p.hand,
                p.melds,
                self.config,
                suppress_new_quanqiuren=p.suppress_new_quanqiuren(self.config),
            )
            assert hu_res.can_hu
            self._finish_hu(winners=[seat], loser=None, hu_results={seat: hu_res}, is_haidi=False)
            return

        # 2. 中途四喜 (Rule 2.7 & 2.8)
        if action == ACTION_ZHONGTU_SIXI:
            sixi_tiles = find_zhongtu_sixi_tiles(p.hand, p.claimed_sixi_tiles)
            for t in sixi_tiles:
                p.claimed_sixi_tiles.append(t)
                p.revealed_tiles[t] = 4
                dice = self._roll_two_dice()
                deltas = score_qishou_or_zhongtu(seat, dice, self.config, piao=self.piao)
                for i in range(4):
                    self.players[i].round_score += float(deltas[i])
                self.event_log.append(
                    {
                        "type": "zhongtu_sixi",
                        "seat": seat,
                        "tile": t,
                        "dice": dice,
                        "deltas": deltas.tolist(),
                    }
                )
            # Remain in TURN_ACTION for same player
            self.phase = Phase.TURN_ACTION
            self.active_agent = seat
            return

        # 3. 补张 (暗补 or 回头明补)
        if is_bu_action(action):
            tile = action - ACTION_BU_BASE
            if p.hand[tile] == 4:
                # 暗补: cannot be robbed -> draw tail tile immediately
                p.hand[tile] -= 4
                p.melds.append(Meld(MeldType.BU_AN, (tile, tile, tile, tile), -1))
                p.guoshou_hu_min_score = 0
                drawn = self.wall.draw_bu()
                p.hand[drawn] += 1
                self.last_drawer = seat
                self.last_drawn_tile = drawn
                self.event_log.append({"type": "bu_an", "seat": seat, "tile": tile, "drawn": drawn})
                self.phase = Phase.TURN_ACTION
                self.active_agent = seat
                return
            else:
                # 回头明补: check 抢补张 (Rule 4.1: no extra fan!)
                p.hand[tile] -= 1
                self._upgrade_peng_meld(p, tile, MeldType.BU_HUITOU)
                p.guoshou_hu_min_score = 0
                self.event_log.append({"type": "bu_huitou", "seat": seat, "tile": tile})
                if self._try_start_qiang_response(seat, tile, is_kong=False):
                    return
                # Nobody can rob -> draw tail tile
                drawn = self.wall.draw_bu()
                p.hand[drawn] += 1
                self.last_drawer = seat
                self.last_drawn_tile = drawn
                self.phase = Phase.TURN_ACTION
                self.active_agent = seat
                return

        # 4. 开杠 (暗开杠 or 回头明开杠)
        if is_kong_action(action):
            tile = action - ACTION_KONG_BASE
            if p.hand[tile] == 4:
                p.hand[tile] -= 4
                p.melds.append(Meld(MeldType.KONG_AN, (tile, tile, tile, tile), -1))
                p.guoshou_hu_min_score = 0
                self.event_log.append({"type": "kong_an", "seat": seat, "tile": tile})
                self._execute_open_kong_flip(seat)
                return
            else:
                # 回头明开杠: check 抢杠胡 (Rule 4.2.5 / 8.3: Dahu +4!)
                p.hand[tile] -= 1
                self._upgrade_peng_meld(p, tile, MeldType.KONG_HUITOU)
                p.guoshou_hu_min_score = 0
                self.event_log.append({"type": "kong_huitou", "seat": seat, "tile": tile})
                if self._try_start_qiang_response(seat, tile, is_kong=True):
                    return
                self._execute_open_kong_flip(seat)
                return

        # 5. Normal discard
        if is_discard_action(action):
            tile = action - ACTION_DISCARD_BASE
            p.hand[tile] -= 1
            p.discards.append(tile)
            self.turn_count += 1
            self.event_log.append({"type": "discard", "seat": seat, "tile": tile})
            self._start_claim_response(discarder=seat, tile=tile, is_gangshangpao=False, remaining_kong_tiles=[])
            return

        raise RuntimeError(f"Unexpected action {action} in TURN_ACTION.")

    def _upgrade_peng_meld(self, p: PlayerState, tile: int, new_type: MeldType) -> None:
        for idx, m in enumerate(p.melds):
            if m.is_peng and m.tiles[0] == tile:
                p.melds[idx] = Meld(new_type, (tile, tile, tile, tile), m.from_player)
                return
        raise RuntimeError(f"No PENG of tile {tile} found for seat {p.seat}.")

    # -----------------------------------------------------------------------
    # Robbing 回头明补 / 回头明开杠 (QIANG_RESPONSE)
    # -----------------------------------------------------------------------

    def _try_start_qiang_response(self, actor: int, tile: int, is_kong: bool) -> bool:
        eligible: List[int] = []
        hu_results: Dict[int, HuResult] = {}
        for offset in range(1, 4):
            q_seat = (actor + offset) % 4
            q = self.players[q_seat]
            c_test = q.hand.copy()
            c_test[tile] += 1
            res = evaluate_hu(
                c_test,
                q.melds,
                self.config,
                is_qianggang_kong=is_kong,  # True -> Dahu (+4); False -> Rule 4.1 no extra fan
                suppress_new_quanqiuren=q.suppress_new_quanqiuren(self.config),
            )
            if res.can_hu:
                # 过手胡 check
                if self.config.guoshou_hu_enabled and res.base_score <= q.guoshou_hu_min_score:
                    continue
                eligible.append(q_seat)
                hu_results[q_seat] = res

        if not eligible:
            return False

        self._pending_qiang = PendingQiang(
            actor=actor,
            tile=tile,
            is_kong=is_kong,
            eligible=eligible,
            hu_results=hu_results,
        )
        self.phase = Phase.QIANG_RESPONSE
        self.active_agent = eligible[0]
        return True

    def _step_qiang_response(self, seat: int, action: int) -> None:
        assert self._pending_qiang is not None
        pq = self._pending_qiang
        pq.responses[seat] = action

        if action == ACTION_PASS and self.config.guoshou_hu_enabled:
            p = self.players[seat]
            p.guoshou_hu_min_score = max(p.guoshou_hu_min_score, pq.hu_results[seat].base_score)

        # Wait for all eligible players
        for next_seat in pq.eligible:
            if next_seat not in pq.responses:
                self.active_agent = next_seat
                return

        winners = [s for s in pq.eligible if pq.responses[s] == ACTION_HU]
        actor = pq.actor
        is_kong = pq.is_kong
        hu_results = pq.hu_results
        self._pending_qiang = None

        if winners:
            if not self.config.allow_tongpao:
                winners = [winners[0]]
            self._finish_hu(
                winners=winners,
                loser=actor,
                hu_results={w: hu_results[w] for w in winners},
                is_haidi=False,
            )
            return

        # All passed robbing -> proceed with Bu or Open Kong flip
        if is_kong:
            self._execute_open_kong_flip(actor)
        else:
            p = self.players[actor]
            drawn = self.wall.draw_bu()
            p.hand[drawn] += 1
            self.last_drawer = actor
            self.last_drawn_tile = drawn
            self.phase = Phase.TURN_ACTION
            self.active_agent = actor

    # -----------------------------------------------------------------------
    # Open Kong Physical Stack Flip & 一杠到底
    # -----------------------------------------------------------------------

    def _execute_open_kong_flip(self, seat: int) -> None:
        p = self.players[seat]
        if self.config.kong_locks_hand:
            p.is_kong_locked = True
        p.kong_count += 1
        if p.kong_count == 1:
            p.had_quanqiuren_on_first_kong = (
                len(p.melds) == 4
                and not (self.config.an_kong_breaks_quanqiuren and any(m.is_concealed for m in p.melds))
            )

        d1, d2 = self._roll_two_dice()
        flipped, used_stack = self.wall.draw_kong_by_dice(d1, d2)
        self.event_log.append(
            {
                "type": "kong_flip",
                "seat": seat,
                "dice": (d1, d2),
                "used_stack": used_stack,
                "flipped": list(flipped),
            }
        )

        # Rule 4.2.2: opened 0 tiles -> hand stays locked, advance to next player
        if not flipped:
            self._advance_to_next_draw(from_seat=seat)
            return

        # Check 杠上开花 on flipped tiles (pick highest-scoring if multiple win; Rule 4.2.4 caps 杠上开花 to 1 Dahu)
        best_hu_tile: Optional[int] = None
        best_hu_res: Optional[HuResult] = None
        for ft in flipped:
            c_test = p.hand.copy()
            c_test[ft] += 1
            res = evaluate_hu(
                c_test,
                p.melds,
                self.config,
                is_gangshangkaihua=True,
                suppress_new_quanqiuren=p.suppress_new_quanqiuren(self.config),
            )
            if res.can_hu:
                if best_hu_res is None or res.base_score > best_hu_res.base_score:
                    best_hu_tile = ft
                    best_hu_res = res

        # Check mandatory chain-kong on flipped tiles (if flipped tile matches PENG or 3-in-hand)
        chain_kong_tiles: List[int] = []
        can_chain_wall = (self.wall.remaining > 1) if self.config.forbid_bu_on_last_tile else (self.wall.remaining > 0)
        if can_chain_wall:
            for ft in dict.fromkeys(flipped):
                # Case A: flipped tile completes 回头开杠 on an existing PENG
                if any(m.is_peng and m.tiles[0] == ft for m in p.melds):
                    melds_after = []
                    upgraded = False
                    for m in p.melds:
                        if not upgraded and m.is_peng and m.tiles[0] == ft:
                            melds_after.append(Meld(MeldType.KONG_HUITOU, (ft, ft, ft, ft), m.from_player))
                            upgraded = True
                        else:
                            melds_after.append(m)
                    next_suppress = self.config.kong_chain_no_upgrade and not p.had_quanqiuren_on_first_kong
                    if is_tenpai(p.hand, melds_after, self.config, suppress_new_quanqiuren=next_suppress):
                        chain_kong_tiles.append(ft)
                # Case B: player holds 3 of ft in concealed hand -> 暗/明开杠 using flipped ft
                elif p.hand[ft] == 3:
                    c_after = p.hand.copy()
                    c_after[ft] -= 3
                    melds_after = list(p.melds) + [Meld(MeldType.KONG_AN, (ft, ft, ft, ft), -1)]
                    next_suppress = self.config.kong_chain_no_upgrade and not p.had_quanqiuren_on_first_kong
                    if is_tenpai(c_after, melds_after, self.config, suppress_new_quanqiuren=next_suppress):
                        chain_kong_tiles.append(ft)

        self._pending_kong_flip = PendingKongFlip(
            actor=seat,
            flipped_tiles=list(flipped),
            used_stack=used_stack,
            self_hu_tile=best_hu_tile,
            self_hu_result=best_hu_res,
            chain_kong_tiles=chain_kong_tiles,
        )

        if best_hu_tile is not None or chain_kong_tiles:
            self.phase = Phase.KONG_FLIP_SELF
            self.active_agent = seat
            return

        # Neither self-Hu nor chain-kong -> check other 3 players for 杠上炮
        self._transition_kong_flip_to_pao()

    def _step_kong_flip_self(self, seat: int, action: int) -> None:
        assert self._pending_kong_flip is not None
        pkf = self._pending_kong_flip
        p = self.players[seat]

        if action == ACTION_HU:
            assert pkf.self_hu_result is not None
            hu_res = pkf.self_hu_result
            self._pending_kong_flip = None
            self._finish_hu(winners=[seat], loser=None, hu_results={seat: hu_res}, is_haidi=False)
            return

        if is_kong_action(action):
            kt = action - ACTION_KONG_BASE
            # Discard any other non-konged flipped tile(s) into actor's discard river
            used_once = False
            for ft in pkf.flipped_tiles:
                if not used_once and ft == kt:
                    used_once = True
                else:
                    p.discards.append(ft)
            self._pending_kong_flip = None

            if any(m.is_peng and m.tiles[0] == kt for m in p.melds):
                self._upgrade_peng_meld(p, kt, MeldType.KONG_HUITOU)
                self.event_log.append({"type": "chain_kong_huitou", "seat": seat, "tile": kt})
                if self._try_start_qiang_response(seat, kt, is_kong=True):
                    return
                self._execute_open_kong_flip(seat)
                return
            else:
                p.hand[kt] -= 3
                p.melds.append(Meld(MeldType.KONG_AN, (kt, kt, kt, kt), -1))
                self.event_log.append({"type": "chain_kong_an", "seat": seat, "tile": kt})
                self._execute_open_kong_flip(seat)
                return

        # Passed -> proceed to 杠上炮 check
        self._transition_kong_flip_to_pao()

    def _transition_kong_flip_to_pao(self) -> None:
        assert self._pending_kong_flip is not None
        pkf = self._pending_kong_flip
        actor = pkf.actor
        flipped = pkf.flipped_tiles

        # Simultaneously check all other 3 players for 杠上炮 across all flipped tiles
        pao_eligible: List[int] = []
        pao_hu_results: Dict[int, Tuple[int, HuResult]] = {}
        for offset in range(1, 4):
            q_seat = (actor + offset) % 4
            q = self.players[q_seat]
            best_t = -1
            best_res: Optional[HuResult] = None
            for ft in flipped:
                c_test = q.hand.copy()
                c_test[ft] += 1
                res = evaluate_hu(
                    c_test,
                    q.melds,
                    self.config,
                    is_gangshangpao=True,
                    suppress_new_quanqiuren=q.suppress_new_quanqiuren(self.config),
                )
                if res.can_hu:
                    if self.config.guoshou_hu_enabled and res.base_score <= q.guoshou_hu_min_score:
                        continue
                    if best_res is None or res.base_score > best_res.base_score:
                        best_t = ft
                        best_res = res
            if best_res is not None:
                pao_eligible.append(q_seat)
                pao_hu_results[q_seat] = (best_t, best_res)

        if pao_eligible:
            pkf.pao_eligible = pao_eligible
            pkf.pao_hu_results = pao_hu_results
            pkf.pao_responses = {}
            self.phase = Phase.KONG_FLIP_PAO
            self.active_agent = pao_eligible[0]
            return

        # Nobody can 杠上炮 -> offer flipped tiles for non-Hu claims (Kong/Bu/Peng/Chi)
        self._pending_kong_flip = None
        for ft in flipped:
            self.players[actor].discards.append(ft)
        self._start_claim_response(
            discarder=actor,
            tile=flipped[0],
            is_gangshangpao=False,  # 杠上炮 already checked above; only non-Hu claims remain
            remaining_kong_tiles=flipped[1:],
            skip_hu_check=True,
        )

    def _step_kong_flip_pao(self, seat: int, action: int) -> None:
        assert self._pending_kong_flip is not None
        pkf = self._pending_kong_flip
        pkf.pao_responses[seat] = action

        if action == ACTION_PASS and self.config.guoshou_hu_enabled:
            p = self.players[seat]
            _, res = pkf.pao_hu_results[seat]
            p.guoshou_hu_min_score = max(p.guoshou_hu_min_score, res.base_score)

        for next_seat in pkf.pao_eligible:
            if next_seat not in pkf.pao_responses:
                self.active_agent = next_seat
                return

        winners = [s for s in pkf.pao_eligible if pkf.pao_responses[s] == ACTION_HU]
        actor = pkf.actor
        flipped = pkf.flipped_tiles
        pao_hu_results = pkf.pao_hu_results
        self._pending_kong_flip = None

        if winners:
            if not self.config.allow_tongpao:
                winners = [winners[0]]
            self._finish_hu(
                winners=winners,
                loser=actor,
                hu_results={w: pao_hu_results[w][1] for w in winners},
                is_haidi=False,
            )
            return

        # All passed 杠上炮 -> put flipped tiles in discards and offer non-Hu claims
        for ft in flipped:
            self.players[actor].discards.append(ft)
        self._start_claim_response(
            discarder=actor,
            tile=flipped[0],
            is_gangshangpao=False,
            remaining_kong_tiles=flipped[1:],
            skip_hu_check=True,
        )

    # -----------------------------------------------------------------------
    # Discard Claim Response (CLAIM_RESPONSE)
    # -----------------------------------------------------------------------

    def _start_claim_response(
        self,
        discarder: int,
        tile: int,
        is_gangshangpao: bool,
        remaining_kong_tiles: List[int],
        skip_hu_check: bool = False,
    ) -> None:
        eligible: List[int] = []
        legal_per_seat: Dict[int, np.ndarray] = {}
        hu_results: Dict[int, HuResult] = {}

        can_quad_wall = (self.wall.remaining > 1) if self.config.forbid_bu_on_last_tile else (self.wall.remaining > 0)
        next_player = (discarder + 1) % 4

        for offset in range(1, 4):
            q_seat = (discarder + offset) % 4
            q = self.players[q_seat]
            q_mask = np.zeros(NUM_ACTIONS, dtype=np.bool_)
            has_any_claim = False
            forced_kong = False

            # 1. Hu check
            if not skip_hu_check:
                c_test = q.hand.copy()
                c_test[tile] += 1
                res = evaluate_hu(
                    c_test,
                    q.melds,
                    self.config,
                    is_gangshangpao=is_gangshangpao,
                    suppress_new_quanqiuren=q.suppress_new_quanqiuren(self.config),
                )
                if res.can_hu:
                    if not (self.config.guoshou_hu_enabled and res.base_score <= q.guoshou_hu_min_score):
                        q_mask[ACTION_HU] = True
                        hu_results[q_seat] = res
                        has_any_claim = True

            # 2. If Kong-locked (Rule 4.2.1 & 4.2.4 一杠到底)
            if q.is_kong_locked:
                if can_quad_wall and self._can_ming_kong_from_discard(q, tile, discarder):
                    q_mask[kong_action(tile)] = True
                    has_any_claim = True
                    if self.config.kong_must_continue_all:
                        forced_kong = True
            else:
                # 3. Unlocked: 明开杠 / 明补张 / 碰 / 吃
                if can_quad_wall and q.hand[tile] == 3:
                    q_mask[bu_action(tile)] = True
                    has_any_claim = True
                    if self._can_ming_kong_from_discard(q, tile, discarder):
                        q_mask[kong_action(tile)] = True

                # Rule 3.1 (先碰后杠) & Rule 3.5 (允许过手碰): Peng allowed whenever hand[tile] >= 2
                if q.hand[tile] >= 2:
                    q_mask[ACTION_PENG] = True
                    has_any_claim = True

                # Chi (only next player, same suit)
                if q_seat == next_player:
                    suit = tile_suit(tile)
                    rank0 = tile % 9  # 0..8
                    base = suit * 9
                    if rank0 <= 6 and q.hand[base + rank0 + 1] >= 1 and q.hand[base + rank0 + 2] >= 1:
                        q_mask[ACTION_CHI_LEFT] = True
                        has_any_claim = True
                    if 1 <= rank0 <= 7 and q.hand[base + rank0 - 1] >= 1 and q.hand[base + rank0 + 1] >= 1:
                        q_mask[ACTION_CHI_MID] = True
                        has_any_claim = True
                    if rank0 >= 2 and q.hand[base + rank0 - 2] >= 1 and q.hand[base + rank0 - 1] >= 1:
                        q_mask[ACTION_CHI_RIGHT] = True
                        has_any_claim = True

            if has_any_claim:
                if not forced_kong:
                    q_mask[ACTION_PASS] = True
                eligible.append(q_seat)
                legal_per_seat[q_seat] = q_mask

        if not eligible:
            if remaining_kong_tiles:
                self._start_claim_response(
                    discarder=discarder,
                    tile=remaining_kong_tiles[0],
                    is_gangshangpao=False,
                    remaining_kong_tiles=remaining_kong_tiles[1:],
                    skip_hu_check=True,
                )
                return
            self._advance_to_next_draw(from_seat=discarder)
            return

        self._pending_claim = PendingClaim(
            discarder=discarder,
            tile=tile,
            is_gangshangpao=is_gangshangpao,
            eligible=eligible,
            legal_per_seat=legal_per_seat,
            hu_results=hu_results,
            remaining_kong_tiles=list(remaining_kong_tiles),
        )
        self.phase = Phase.CLAIM_RESPONSE
        self.active_agent = eligible[0]

    def _step_claim_response(self, seat: int, action: int) -> None:
        assert self._pending_claim is not None
        pc = self._pending_claim
        pc.responses[seat] = action

        # Record 过手胡 if player had HU available and did not take it
        if self.config.guoshou_hu_enabled and seat in pc.hu_results and action != ACTION_HU:
            p = self.players[seat]
            p.guoshou_hu_min_score = max(p.guoshou_hu_min_score, pc.hu_results[seat].base_score)

        # Wait for all eligible seats to respond
        for next_seat in pc.eligible:
            if next_seat not in pc.responses:
                self.active_agent = next_seat
                return

        # Resolve strictly by priority: Hu > Kong / Bu / Peng > Chi
        discarder = pc.discarder
        tile = pc.tile
        rem_kong = pc.remaining_kong_tiles
        hu_results = pc.hu_results
        responses = pc.responses
        eligible = pc.eligible
        self._pending_claim = None

        # Priority 1: Hu (supports 一炮多响)
        winners = [s for s in eligible if responses[s] == ACTION_HU]
        if winners:
            if not self.config.allow_tongpao:
                winners = [winners[0]]
            self._finish_hu(
                winners=winners,
                loser=discarder,
                hu_results={w: hu_results[w] for w in winners},
                is_haidi=False,
            )
            return

        # Priority 2: Kong / Bu / Peng
        for s in eligible:
            act = responses[s]
            if is_kong_action(act):
                p = self.players[s]
                p.hand[tile] -= 3
                p.melds.append(Meld(MeldType.KONG_MING, (tile, tile, tile, tile), discarder, called_tile=tile))
                p.guoshou_hu_min_score = 0
                self._pop_discard(discarder, tile)
                self.event_log.append({"type": "kong_ming", "seat": s, "from": discarder, "tile": tile})
                self._execute_open_kong_flip(s)
                return
            if is_bu_action(act):
                p = self.players[s]
                p.hand[tile] -= 3
                p.melds.append(Meld(MeldType.BU_MING, (tile, tile, tile, tile), discarder, called_tile=tile))
                p.guoshou_hu_min_score = 0
                self._pop_discard(discarder, tile)
                drawn = self.wall.draw_bu()
                p.hand[drawn] += 1
                self.current_player = s
                self.last_drawer = s
                self.last_drawn_tile = drawn
                self.event_log.append({"type": "bu_ming", "seat": s, "from": discarder, "tile": tile, "drawn": drawn})
                self.phase = Phase.TURN_ACTION
                self.active_agent = s
                return
            if act == ACTION_PENG:
                p = self.players[s]
                p.hand[tile] -= 2
                p.melds.append(Meld(MeldType.PENG, (tile, tile, tile), discarder, called_tile=tile))
                p.guoshou_hu_min_score = 0
                self._pop_discard(discarder, tile)
                self.current_player = s
                self.last_drawn_tile = None
                self.event_log.append({"type": "peng", "seat": s, "from": discarder, "tile": tile})
                self.phase = Phase.TURN_ACTION
                self.active_agent = s
                return

        # Priority 3: Chi
        for s in eligible:
            act = responses[s]
            if act in (ACTION_CHI_LEFT, ACTION_CHI_MID, ACTION_CHI_RIGHT):
                p = self.players[s]
                if act == ACTION_CHI_LEFT:
                    used = (tile + 1, tile + 2)
                    seq = (tile, tile + 1, tile + 2)
                elif act == ACTION_CHI_MID:
                    used = (tile - 1, tile + 1)
                    seq = (tile - 1, tile, tile + 1)
                else:
                    used = (tile - 2, tile - 1)
                    seq = (tile - 2, tile - 1, tile)
                p.hand[used[0]] -= 1
                p.hand[used[1]] -= 1
                p.melds.append(Meld(MeldType.CHI, seq, discarder, called_tile=tile))
                p.guoshou_hu_min_score = 0
                self._pop_discard(discarder, tile)
                self.current_player = s
                self.last_drawn_tile = None
                self.event_log.append({"type": "chi", "seat": s, "from": discarder, "seq": seq, "tile": tile})
                self.phase = Phase.TURN_ACTION
                self.active_agent = s
                return

        # All passed -> check if another flipped kong tile remains
        if rem_kong:
            self._start_claim_response(
                discarder=discarder,
                tile=rem_kong[0],
                is_gangshangpao=False,
                remaining_kong_tiles=rem_kong[1:],
                skip_hu_check=True,
            )
            return

        self._advance_to_next_draw(from_seat=discarder)

    def _pop_discard(self, seat: int, tile: int) -> None:
        discards = self.players[seat].discards
        for i in range(len(discards) - 1, -1, -1):
            if discards[i] == tile:
                discards.pop(i)
                return

    # -----------------------------------------------------------------------
    # Normal Draw & Haidi (Rule 6)
    # -----------------------------------------------------------------------

    def _advance_to_next_draw(self, from_seat: int) -> None:
        if self.wall.remaining <= 0:
            self._finish_draw()
            return

        if self.wall.remaining == 1:
            self._start_haidi_phase()
            return

        next_seat = (from_seat + 1) % 4
        p = self.players[next_seat]
        drawn = self.wall.draw_normal()
        p.hand[drawn] += 1
        p.guoshou_hu_min_score = 0
        self.current_player = next_seat
        self.last_drawer = next_seat
        self.last_drawn_tile = drawn
        self.event_log.append({"type": "draw", "seat": next_seat, "tile": drawn})
        self.phase = Phase.TURN_ACTION
        self.active_agent = next_seat

    def _start_haidi_phase(self) -> None:
        """Rule 6: ask counterclockwise from (last_drawer + 1) % 4; skip non-tenpai players."""
        order: List[int] = []
        for offset in range(1, 5):
            s = (self.last_drawer + offset) % 4
            p = self.players[s]
            if not self.config.haidi_requires_tenpai:
                order.append(s)
            else:
                # For Haidi, winning triggers 海底捞月 (Dahu exempt from 258)
                if is_tenpai(
                    p.hand,
                    p.melds,
                    self.config,
                    is_dahu_event=True,
                    suppress_new_quanqiuren=p.suppress_new_quanqiuren(self.config),
                ):
                    order.append(s)

        if not order:
            self._finish_draw()
            return

        self._pending_haidi = PendingHaidi(order=order, cursor=0)
        self.phase = Phase.HAIDI_ASK
        self.active_agent = order[0]

    def _step_haidi_ask(self, seat: int, action: int) -> None:
        assert self._pending_haidi is not None
        ph = self._pending_haidi

        if action == ACTION_HAIDI_PASS:
            ph.cursor += 1
            if ph.cursor >= len(ph.order):
                self._pending_haidi = None
                self._finish_draw()
                return
            self.active_agent = ph.order[ph.cursor]
            return

        # Player took Haidi tile
        haidi_tile = self.wall.draw_haidi()
        ph.taker = seat
        ph.haidi_tile = haidi_tile
        p = self.players[seat]
        p.hand[haidi_tile] += 1
        p.guoshou_hu_min_score = 0
        self.event_log.append({"type": "haidi_take", "seat": seat, "tile": haidi_tile})

        hu_res = evaluate_hu(
            p.hand,
            p.melds,
            self.config,
            is_haidilaoyue=True,
            suppress_new_quanqiuren=p.suppress_new_quanqiuren(self.config),
        )
        if hu_res.can_hu:
            ph.self_hu_result = hu_res
            self.phase = Phase.HAIDI_SELF
            self.active_agent = seat
            return

        # Taker did not win -> must discard haidi_tile -> check 海底炮
        self._resolve_haidi_discard(seat, haidi_tile)

    def _step_haidi_self(self, seat: int, action: int) -> None:
        assert self._pending_haidi is not None
        ph = self._pending_haidi
        assert ph.haidi_tile is not None

        if action == ACTION_HU:
            assert ph.self_hu_result is not None
            hu_res = ph.self_hu_result
            haidi_tile = ph.haidi_tile
            self._pending_haidi = None
            self._finish_hu(
                winners=[seat],
                loser=None,
                hu_results={seat: hu_res},
                is_haidi=True,
                haidi_tile=haidi_tile,
            )
            return

        # Passed 海底捞月 -> discard haidi tile and check 海底炮
        self._resolve_haidi_discard(seat, ph.haidi_tile)

    def _resolve_haidi_discard(self, taker: int, haidi_tile: int) -> None:
        assert self._pending_haidi is not None
        ph = self._pending_haidi
        p = self.players[taker]
        p.hand[haidi_tile] -= 1
        p.discards.append(haidi_tile)

        pao_eligible: List[int] = []
        pao_hu_results: Dict[int, HuResult] = {}
        for offset in range(1, 4):
            q_seat = (taker + offset) % 4
            q = self.players[q_seat]
            c_test = q.hand.copy()
            c_test[haidi_tile] += 1
            res = evaluate_hu(
                c_test,
                q.melds,
                self.config,
                is_haidipao=True,
                suppress_new_quanqiuren=q.suppress_new_quanqiuren(self.config),
            )
            if res.can_hu:
                if self.config.guoshou_hu_enabled and res.base_score <= q.guoshou_hu_min_score:
                    continue
                pao_eligible.append(q_seat)
                pao_hu_results[q_seat] = res

        if not pao_eligible:
            self._pending_haidi = None
            self._finish_draw()
            return

        ph.pao_eligible = pao_eligible
        ph.pao_hu_results = pao_hu_results
        ph.pao_responses = {}
        self.phase = Phase.HAIDI_PAO
        self.active_agent = pao_eligible[0]

    def _step_haidi_pao(self, seat: int, action: int) -> None:
        assert self._pending_haidi is not None
        ph = self._pending_haidi
        ph.pao_responses[seat] = action

        for next_seat in ph.pao_eligible:
            if next_seat not in ph.pao_responses:
                self.active_agent = next_seat
                return

        winners = [s for s in ph.pao_eligible if ph.pao_responses[s] == ACTION_HU]
        taker = ph.taker
        haidi_tile = ph.haidi_tile
        pao_hu_results = ph.pao_hu_results
        self._pending_haidi = None

        if winners:
            assert taker is not None and haidi_tile is not None
            if not self.config.allow_tongpao:
                winners = [winners[0]]
            self._finish_hu(
                winners=winners,
                loser=taker,
                hu_results={w: pao_hu_results[w] for w in winners},
                is_haidi=True,
                haidi_tile=haidi_tile,
            )
            return

        self._finish_draw()

    # -----------------------------------------------------------------------
    # Round Termination & Settlement
    # -----------------------------------------------------------------------

    def _finish_hu(
        self,
        winners: List[int],
        loser: Optional[int],
        hu_results: Dict[int, HuResult],
        *,
        is_haidi: bool,
        haidi_tile: Optional[int] = None,
    ) -> None:
        self.winners = list(winners)
        self.loser = loser
        self.win_details = dict(hu_results)

        # Determine Niao tiles (Rule 6.3 & 7.2)
        if is_haidi and self.config.haidi_tile_as_all_niao and haidi_tile is not None:
            self.niao_tiles = [haidi_tile] * self.config.niao_count
        else:
            self.niao_tiles = self.wall.draw_niao(self.config.niao_count)

        base_scores = {w: hu_results[w].base_score for w in winners}
        deltas = score_hu(
            winners=winners,
            loser=loser,
            base_scores=base_scores,
            niao_tiles=self.niao_tiles,
            config=self.config,
            is_haidi=is_haidi,
            piao=self.piao,
        )
        for i in range(4):
            self.players[i].round_score += float(deltas[i])

        # Next dealer (Rule 1.3)
        if len(winners) >= 2 and loser is not None:
            self.next_dealer = loser
        else:
            self.next_dealer = winners[0]

        self.event_log.append(
            {
                "type": "hu",
                "winners": list(winners),
                "loser": loser,
                "base_scores": base_scores,
                "dahu": {w: hu_results[w].dahu_names for w in winners},
                "niao_tiles": list(self.niao_tiles),
                "deltas": deltas.tolist(),
                "is_haidi": is_haidi,
            }
        )
        self.phase = Phase.GAME_OVER
        self.done = True

    def _finish_draw(self) -> None:
        self.winners = []
        self.loser = None
        self.niao_tiles = []
        self.next_dealer = self.dealer if self.config.dealer_keeps_on_draw else (self.dealer + 1) % 4
        self.event_log.append({"type": "draw_game"})
        self.phase = Phase.GAME_OVER
        self.done = True

    @property
    def round_scores(self) -> np.ndarray:
        """Return 4-element cumulative round scores (zero-sum guaranteed)."""
        return np.array([p.round_score for p in self.players], dtype=np.float64)
