"""Human-bounded & full-history observation encoder for Changsha Mahjong (v1.0).

Strictly enforces partial observability (ZERO leakage of hidden opponent hands or unseen wall).

Outputs:
    board_planes: float32 array of shape (43, 3, 9)
        0..3   : self concealed hand counts (>=1, >=2, >=3, ==4)
        4..7   : publicly visible tile counts across table (>=1, >=2, >=3, ==4)
        8..19  : exposed melds for 4 relative seats (self, next, opp, prev):
                 per seat: [CHI tiles, PENG tiles, BU+KONG tiles] (3 * 4 = 12)
        20..23 : partial revealed tiles (起手胡/中途四喜 minimal reveals) for 4 relative seats
        24..27 : unordered discard count (/4.0) for 4 relative seats (Bag of Discards)
        28..39 : human-bounded memory window for 3 opponents (rel=1, 2, 3):
                 per opponent (4 planes):
                   - early discards indicator (first 3 discards)
                   - recency t-1 (most recent discard)
                   - recency t-2 (2nd most recent discard)
                   - recency t-3 (3rd most recent discard)
                 (in `full_history` mode, early window expands to first 6 and recent decays over all)
        40     : current offered target tile (CLAIM / QIANG / KONG_FLIP / HAIDI)
        41     : last drawn tile (if self is active in TURN_ACTION)
        42     : constant 258-tile spatial prior mask

    scalars: float32 array of shape (28,)
        0..7   : current Phase one-hot (8 non-terminal phases)
        8      : remaining wall ratio (wall.remaining / 55.0)
        9      : is Haidi stage (wall.remaining <= 1 or HAIDI_* phase)
        10..13 : is_kong_locked flags for 4 relative seats
        14..17 : kong_count / 4.0 for 4 relative seats
        18..20 : opponent 板板胡 full-reveal flags (rel=1, 2, 3)
        21..23 : opponent 缺一色 full-reveal flags (rel=1, 2, 3)
        24     : self guoshou_hu_min_score / 4.0
        25     : normalized dahu_base / cap
        26     : normalized niao_count / 6.0
        27     : normalized max_score_cap / 64.0
"""

from __future__ import annotations

from typing import Dict, Tuple
import numpy as np

from ..engine.game_env import ChangshaMahjongEnv, Phase
from ..engine.tiles import IS_258_ARRAY, NUM_TILE_TYPES

BOARD_CHANNELS: int = 43
SCALAR_DIM: int = 28


class ObservationEncoder:
    """Encodes a ChangshaMahjongEnv state from one seat's strictly legal viewpoint."""

    def __init__(self, mode: str = "human_bounded") -> None:
        if mode not in ("human_bounded", "full_history"):
            raise ValueError(f"Unsupported encoder mode: {mode!r}")
        self.mode = mode
        self._mask_258_plane = IS_258_ARRAY.astype(np.float32).reshape(3, 9)

    def encode(self, env: ChangshaMahjongEnv, seat: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(board_planes[43, 3, 9], scalars[28])` as float32 arrays."""
        planes = np.zeros((BOARD_CHANNELS, NUM_TILE_TYPES), dtype=np.float32)
        me = env.players[seat]

        # 0..3: Self concealed hand counts (>=1, >=2, >=3, ==4)
        h = me.hand.astype(np.int32)
        for k in range(4):
            planes[k] = (h >= (k + 1)).astype(np.float32)

        # Compute publicly visible tiles across the entire table
        visible = np.zeros(NUM_TILE_TYPES, dtype=np.int32)
        visible += h  # Self knows own hand

        # Process all 4 seats in relative order (0=self, 1=next, 2=opp, 3=prev)
        for rel in range(4):
            s_idx = (seat + rel) % 4
            ps = env.players[s_idx]

            # 8..19: Melds per relative seat (3 channels: CHI, PENG, BU/KONG)
            base_m = 8 + rel * 3
            for m in ps.melds:
                # Concealed kongs of opponents do NOT expose tile identity unless self
                if m.is_concealed and rel != 0:
                    continue
                if m.is_chi:
                    ch = base_m
                elif m.is_peng:
                    ch = base_m + 1
                else:
                    ch = base_m + 2
                for t in m.tiles:
                    planes[ch, t] += 0.25
                    visible[t] += 1

            # 20..23: Partial revealed tiles (起手胡 / 中途四喜)
            rev = ps.revealed_tiles.astype(np.int32)
            planes[20 + rel] = np.minimum(rev, 4) * 0.25
            if rel != 0:
                # Add opponent revealed tiles to visible count (avoid double-counting own hand)
                visible += rev

            # 24..27: Unordered discards (Bag of Discards)
            for t in ps.discards:
                planes[24 + rel, t] += 0.25
                visible[t] += 1

            # 28..39: Memory window for the 3 opponents (rel = 1, 2, 3)
            if rel >= 1:
                base_w = 28 + (rel - 1) * 4
                disc = ps.discards
                n_d = len(disc)
                if n_d > 0:
                    if self.mode == "human_bounded":
                        # Early 3 discards (rough opening suit tells)
                        for t in disc[:3]:
                            planes[base_w, t] = min(1.0, planes[base_w, t] + 0.5)
                        # Exact last 3 discards (t-1, t-2, t-3)
                        for back in range(1, min(4, n_d) + 1):
                            planes[base_w + back, disc[-back]] = 1.0
                    else:
                        # Full-history exponential recency decay + early 6 discards
                        for t in disc[:6]:
                            planes[base_w, t] = min(1.0, planes[base_w, t] + 0.35)
                        for idx, t in enumerate(disc):
                            age = n_d - 1 - idx
                            w = float(0.85 ** age)
                            slot = 1 if age == 0 else (2 if age == 1 else 3)
                            if w > planes[base_w + slot, t]:
                                planes[base_w + slot, t] = w

        # Current offered tile (channel 40) & add to visible if not already in discards
        offered_tiles = self._get_current_offered_tiles(env)
        for ot in offered_tiles:
            planes[40, ot] = 1.0

        # Last drawn tile (channel 41, only visible to self during own TURN_ACTION)
        if env.phase == Phase.TURN_ACTION and env.active_agent == seat and env.last_drawn_tile is not None:
            planes[41, env.last_drawn_tile] = 1.0

        # 4..7: Publicly visible tile counts (>=1, >=2, >=3, ==4)
        visible_clipped = np.minimum(visible, 4)
        for k in range(4):
            planes[4 + k] = (visible_clipped >= (k + 1)).astype(np.float32)

        board = planes.reshape(BOARD_CHANNELS, 3, 9)
        board[42] = self._mask_258_plane

        # Global scalar features
        scalars = np.zeros(SCALAR_DIM, dtype=np.float32)
        if 0 <= int(env.phase) < 8:
            scalars[int(env.phase)] = 1.0
        scalars[8] = min(1.0, env.wall.remaining / 55.0)
        scalars[9] = 1.0 if (env.wall.remaining <= 1 or env.phase in (Phase.HAIDI_ASK, Phase.HAIDI_SELF, Phase.HAIDI_PAO)) else 0.0

        for rel in range(4):
            ps = env.players[(seat + rel) % 4]
            scalars[10 + rel] = 1.0 if ps.is_kong_locked else 0.0
            scalars[14 + rel] = min(1.0, ps.kong_count / 4.0)
            if rel >= 1:
                scalars[18 + (rel - 1)] = 1.0 if "板板胡" in ps.revealed_full_hand_flags else 0.0
                scalars[21 + (rel - 1)] = 1.0 if "缺一色" in ps.revealed_full_hand_flags else 0.0

        scalars[24] = min(1.0, me.guoshou_hu_min_score / 4.0)
        cap = max(1, env.config.max_score_cap)
        scalars[25] = env.config.dahu_base_score / float(cap)
        scalars[26] = env.config.niao_count / 6.0
        scalars[27] = cap / 64.0

        return board, scalars

    @staticmethod
    def _get_current_offered_tiles(env: ChangshaMahjongEnv) -> Tuple[int, ...]:
        if env.phase == Phase.CLAIM_RESPONSE and env._pending_claim is not None:
            return (env._pending_claim.tile,)
        if env.phase == Phase.QIANG_RESPONSE and env._pending_qiang is not None:
            return (env._pending_qiang.tile,)
        if env.phase in (Phase.KONG_FLIP_SELF, Phase.KONG_FLIP_PAO) and env._pending_kong_flip is not None:
            return tuple(env._pending_kong_flip.flipped_tiles)
        if env.phase in (Phase.HAIDI_SELF, Phase.HAIDI_PAO) and env._pending_haidi is not None:
            t = env._pending_haidi.haidi_tile
            return (t,) if t is not None else ()
        return ()

    def encode_dict(self, env: ChangshaMahjongEnv, seat: int) -> Dict[str, np.ndarray]:
        board, scalars = self.encode(env, seat)
        return {"board": board, "scalars": scalars}
