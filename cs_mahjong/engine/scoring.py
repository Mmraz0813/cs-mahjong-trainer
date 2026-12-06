"""Scoring, directional exponential Niao (扎鸟), dice bonuses, and RL variance-reduction.

Implements Rule 2.8 and Rule 7:
- No dealer/non-dealer score difference (7.1): Xiaohu=1, Dahu=4 (linearly stacked)
- Directional mapping from anchor seat (counterclockwise):
    rank/die % 4 == 1 (1, 5, 9) -> anchor + 0 (anchor)
    rank/die % 4 == 2 (2, 6)    -> anchor + 1 (next)
    rank/die % 4 == 3 (3, 7)    -> anchor + 2 (opposite)
    rank/die % 4 == 0 (4, 8)    -> anchor + 3 (prev)
- Exponential doubling (7.2.3):
    score(winner, loser) = min(cap, base_score * 2^(k_winner + k_loser)) + piao_sum
- Tongpao anchor (8.4): anchor = discarder (loser) when >= 2 winners win off one discard.
- Exact analytical expectation mode (`expected_niao_reward=True`) for RL training.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import product
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from .rule_config import RuleConfig
from .tiles import tile_rank


def directional_seat_from_number(anchor: int, number: int) -> int:
    """Map a tile rank (1..9) or die face (1..6) to seat index (0..3) relative to `anchor`."""
    offset = (number - 1) % 4
    return (anchor + offset) % 4


def count_directional_hits(anchor: int, numbers: Sequence[int]) -> List[int]:
    """Count how many numbers (ranks 1..9 or dice 1..6) hit each seat 0..3."""
    hits = [0, 0, 0, 0]
    for num in numbers:
        seat = directional_seat_from_number(anchor, num)
        hits[seat] += 1
    return hits


def _apply_niao_and_cap(
    base_score: int,
    k_winner: int,
    k_loser: int,
    config: RuleConfig,
    piao_extra: int = 0,
) -> float:
    total_hits = k_winner + k_loser
    if config.niao_calc_mode == "linear_mult":
        raw = base_score * (1 + total_hits)
    else:
        raw = base_score * (2 ** total_hits)
    capped = min(config.max_score_cap, raw) if config.max_score_cap > 0 else raw
    return float(capped + piao_extra)


@lru_cache(maxsize=256)
def _exact_expected_score_for_offset(
    base_score: int,
    num_draws: int,
    value_max: int,
    winner_offset: int,
    loser_offset: int,
    calc_mode: str,
    max_cap: int,
) -> float:
    """Exact analytical expectation over all `value_max ** num_draws` outcomes including cap.

    Args:
        value_max: 6 for six-sided dice (Rule 2.8), 9 for tile ranks (Rule 7.2).
        winner_offset: (winner - anchor) % 4.
        loser_offset: (loser - anchor) % 4.
    """
    if num_draws <= 0:
        val = min(max_cap, base_score) if max_cap > 0 else base_score
        return float(val)

    total = 0.0
    count = 0
    for combo in product(range(1, value_max + 1), repeat=num_draws):
        kw = 0
        kl = 0
        for num in combo:
            off = (num - 1) % 4
            if off == winner_offset:
                kw += 1
            elif off == loser_offset:
                kl += 1
        hits = kw + kl
        if calc_mode == "linear_mult":
            raw = base_score * (1 + hits)
        else:
            raw = base_score * (2 ** hits)
        if max_cap > 0 and raw > max_cap:
            raw = max_cap
        total += raw
        count += 1
    return total / count


def score_qishou_or_zhongtu(
    winner: int,
    dice: Sequence[int],
    config: RuleConfig,
    piao: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Compute 4-player score delta for 起手胡 / 中途四喜 (Rule 2.8).

    Uses 2 six-sided dice (1..6) mapped directionally with anchor = winner.
    """
    deltas = np.zeros(4, dtype=np.float64)
    base = config.qishou_base_score

    if config.expected_niao_reward:
        for loser in range(4):
            if loser == winner:
                continue
            piao_extra = (piao[winner] + piao[loser]) if (config.piao_enabled and piao is not None) else 0
            loser_off = (loser - winner) % 4
            pay = _exact_expected_score_for_offset(
                base,
                config.qishou_dice_count,
                6,
                0,
                loser_off,
                config.niao_calc_mode,
                config.max_score_cap,
            ) + piao_extra
            deltas[loser] -= pay
            deltas[winner] += pay
        return deltas

    hits = count_directional_hits(anchor=winner, numbers=dice)
    kw = hits[winner]
    for loser in range(4):
        if loser == winner:
            continue
        piao_extra = (piao[winner] + piao[loser]) if (config.piao_enabled and piao is not None) else 0
        pay = _apply_niao_and_cap(base, kw, hits[loser], config, piao_extra=piao_extra)
        deltas[loser] -= pay
        deltas[winner] += pay
    return deltas


def score_hu(
    winners: Sequence[int],
    loser: Optional[int],
    base_scores: Dict[int, int],
    niao_tiles: Sequence[int],
    config: RuleConfig,
    *,
    is_haidi: bool = False,
    piao: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Compute 4-player score delta for Hu (Zimo, single Dianpao, or Tongpao).

    Args:
        winners: Winning seat index(es). Length 1 for Zimo / single Dianpao; >= 2 for Tongpao.
        loser: Seat index of discarder (None for Zimo).
        base_scores: Mapping {winner_seat: base_score}.
        niao_tiles: Actual drawn bird tiles (for Haidi, caller passes [haidi_tile] * niao_count).
        config: RuleConfig.
        is_haidi: If True, niao_tiles is deterministic (the Haidi tile itself), so we NEVER
                  replace it with random-tile expectation even when expected_niao_reward=True!
        piao: Optional 4-element piao values per seat.
    """
    deltas = np.zeros(4, dtype=np.float64)
    if not winners:
        return deltas

    is_zimo = loser is None
    is_tongpao = (not is_zimo) and (len(winners) >= 2)

    # Determine directional anchor (Rule 7.2.2 & Rule 8.4)
    if is_tongpao and config.niao_tongpao_anchor == "discarder":
        anchor = int(loser)
    else:
        anchor = int(winners[0])

    # Use analytical expectation ONLY when training with variance reduction AND niao is random (not Haidi)
    use_expected = config.expected_niao_reward and (not is_haidi) and (config.niao_count > 0)

    if is_zimo:
        w = int(winners[0])
        base = base_scores[w]
        if use_expected:
            for l_seat in range(4):
                if l_seat == w:
                    continue
                piao_extra = (piao[w] + piao[l_seat]) if (config.piao_enabled and piao is not None) else 0
                pay = _exact_expected_score_for_offset(
                    base,
                    config.niao_count,
                    9,
                    (w - anchor) % 4,
                    (l_seat - anchor) % 4,
                    config.niao_calc_mode,
                    config.max_score_cap,
                ) + piao_extra
                deltas[l_seat] -= pay
                deltas[w] += pay
            return deltas

        ranks = [tile_rank(t) for t in niao_tiles]
        hits = count_directional_hits(anchor=anchor, numbers=ranks)
        for l_seat in range(4):
            if l_seat == w:
                continue
            piao_extra = (piao[w] + piao[l_seat]) if (config.piao_enabled and piao is not None) else 0
            pay = _apply_niao_and_cap(base, hits[w], hits[l_seat], config, piao_extra=piao_extra)
            deltas[l_seat] -= pay
            deltas[w] += pay
        return deltas

    # Discard win (single Dianpao or Tongpao)
    l_seat = int(loser)
    if use_expected:
        for w in winners:
            base = base_scores[w]
            piao_extra = (piao[w] + piao[l_seat]) if (config.piao_enabled and piao is not None) else 0
            pay = _exact_expected_score_for_offset(
                base,
                config.niao_count,
                9,
                (w - anchor) % 4,
                (l_seat - anchor) % 4,
                config.niao_calc_mode,
                config.max_score_cap,
            ) + piao_extra
            deltas[l_seat] -= pay
            deltas[w] += pay
        return deltas

    ranks = [tile_rank(t) for t in niao_tiles]
    hits = count_directional_hits(anchor=anchor, numbers=ranks)
    for w in winners:
        base = base_scores[w]
        piao_extra = (piao[w] + piao[l_seat]) if (config.piao_enabled and piao is not None) else 0
        pay = _apply_niao_and_cap(base, hits[w], hits[l_seat], config, piao_extra=piao_extra)
        deltas[l_seat] -= pay
        deltas[w] += pay
    return deltas
