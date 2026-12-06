"""High-speed Numba-accelerated hand evaluator for Changsha Mahjong (v1.0).

Provides:
- Exact Hu evaluation (Xiaohu 258-pair + all 10 Dahu + linear stacking + Rule 4.2.4 chain-kong lock)
- Exact waiting-tile (听牌) queries for Open Kong & Haidi gating
- Exact multi-path shanten calculation (258-Pinghu, Jiangjianghu, Qiduizi, Pengpenghu, Qingyise)
- Opening hand (起手胡) & mid-game four-of-a-kind (中途四喜) detection with minimal reveal sets
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from .melds import Meld, MeldType
from .rule_config import RuleConfig
from .tiles import IS_258_ARRAY, NUM_TILE_TYPES, tile_suit

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        def decorator(fn):
            return fn
        return decorator


# ---------------------------------------------------------------------------
# Numba-accelerated low-level suit & hand kernels
# ---------------------------------------------------------------------------

@njit
def _can_decompose_suit_no_pair(s: np.ndarray) -> bool:
    """Exact O(9) check whether a 9-element suit count array splits purely into melds."""
    c0, c1, c2, c3, c4, c5, c6, c7, c8 = (
        int(s[0]), int(s[1]), int(s[2]), int(s[3]), int(s[4]),
        int(s[5]), int(s[6]), int(s[7]), int(s[8]),
    )
    arr = np.array([c0, c1, c2, c3, c4, c5, c6, c7, c8], dtype=np.int32)
    for i in range(9):
        rem = arr[i] % 3
        if rem != 0:
            if i >= 7:
                return False
            if arr[i + 1] < rem or arr[i + 2] < rem:
                return False
            arr[i] -= rem
            arr[i + 1] -= rem
            arr[i + 2] -= rem
    return True


@njit
def _can_form_standard_melds_jit(counts: np.ndarray, require_258_pair: bool) -> bool:
    """Check whether `counts` (len 27) decomposes into k melds + 1 pair."""
    total = 0
    for i in range(27):
        total += int(counts[i])
    if total % 3 != 2:
        return False

    # Quick suit modulo pre-filter: at most 1 suit can have sum % 3 == 2, others must be 0
    pair_suit = -1
    for s in range(3):
        ssum = 0
        base = s * 9
        for r in range(9):
            ssum += int(counts[base + r])
        mod = ssum % 3
        if mod == 1:
            return False
        if mod == 2:
            if pair_suit != -1:
                return False
            pair_suit = s
    if pair_suit == -1:
        return False

    # Non-pair suits must decompose purely into melds
    for s in range(3):
        if s != pair_suit:
            if not _can_decompose_suit_no_pair(counts[s * 9 : s * 9 + 9]):
                return False

    # Try candidate pairs in pair_suit
    base = pair_suit * 9
    suit_slice = counts[base : base + 9].copy()
    for r in range(9):
        if require_258_pair and (r != 1 and r != 4 and r != 7):
            continue
        if suit_slice[r] >= 2:
            suit_slice[r] -= 2
            ok = _can_decompose_suit_no_pair(suit_slice)
            suit_slice[r] += 2
            if ok:
                return True
    return False


@njit
def _is_all_triplets_concealed_jit(counts: np.ndarray) -> bool:
    """Check whether concealed counts form k triplets + 1 pair (no sequences)."""
    pair_count = 0
    for i in range(27):
        c = int(counts[i])
        if c == 0 or c == 3:
            continue
        elif c == 2:
            pair_count += 1
            if pair_count > 1:
                return False
        else:
            return False
    return pair_count == 1


@njit
def _suit_max_taatsu(arr: np.ndarray, idx: int) -> int:
    """Max number of disjoint pairs / proto-sequences (taatsu) in a 9-rank suit."""
    while idx < 9 and arr[idx] == 0:
        idx += 1
    if idx >= 9:
        return 0

    best = _suit_max_taatsu(arr, idx + 1)

    # Pair
    if arr[idx] >= 2:
        arr[idx] -= 2
        val = 1 + _suit_max_taatsu(arr, idx)
        arr[idx] += 2
        if val > best:
            best = val

    # Adjacent proto-sequence (i, i+1)
    if idx + 1 < 9 and arr[idx] >= 1 and arr[idx + 1] >= 1:
        arr[idx] -= 1
        arr[idx + 1] -= 1
        val = 1 + _suit_max_taatsu(arr, idx)
        arr[idx] += 1
        arr[idx + 1] += 1
        if val > best:
            best = val

    # Gap proto-sequence (i, i+2)
    if idx + 2 < 9 and arr[idx] >= 1 and arr[idx + 2] >= 1:
        arr[idx] -= 1
        arr[idx + 2] -= 1
        val = 1 + _suit_max_taatsu(arr, idx)
        arr[idx] += 1
        arr[idx + 2] += 1
        if val > best:
            best = val

    return best


@njit
def _suit_meld_taatsu_dfs(arr: np.ndarray, idx: int, melds: int, out_best: np.ndarray) -> None:
    """Populate out_best[m] = max taatsu achievable with m complete melds in this suit."""
    while idx < 9 and arr[idx] == 0:
        idx += 1
    if idx >= 9:
        t = _suit_max_taatsu(arr, 0)
        if t > out_best[melds]:
            out_best[melds] = t
        return

    # Option 1: triplet at idx
    if arr[idx] >= 3:
        arr[idx] -= 3
        _suit_meld_taatsu_dfs(arr, idx, melds + 1, out_best)
        arr[idx] += 3

    # Option 2: sequence (idx, idx+1, idx+2)
    if idx + 2 < 9 and arr[idx] >= 1 and arr[idx + 1] >= 1 and arr[idx + 2] >= 1:
        arr[idx] -= 1
        arr[idx + 1] -= 1
        arr[idx + 2] -= 1
        _suit_meld_taatsu_dfs(arr, idx, melds + 1, out_best)
        arr[idx] += 1
        arr[idx + 1] += 1
        arr[idx + 2] += 1

    # Option 3: skip forming a complete meld starting at idx
    _suit_meld_taatsu_dfs(arr, idx + 1, melds, out_best)


@njit
def _suit_best_mt(suit_slice: np.ndarray) -> np.ndarray:
    """Return length-5 int32 array where res[m] = max taatsu for m melds (-1 if impossible)."""
    out = np.full(5, -1, dtype=np.int32)
    work = suit_slice.astype(np.int32).copy()
    _suit_meld_taatsu_dfs(work, 0, 0, out)
    return out


@njit
def _combine_three_suits_best_mt(c: np.ndarray) -> np.ndarray:
    """Combine per-suit (melds, taatsu) DP tables across all 3 suits into len-5 best_t[m]."""
    b0 = _suit_best_mt(c[0:9])
    b1 = _suit_best_mt(c[9:18])
    b2 = _suit_best_mt(c[18:27])

    b01 = np.full(5, -1, dtype=np.int32)
    for m0 in range(5):
        if b0[m0] < 0:
            continue
        for m1 in range(5 - m0):
            if b1[m1] < 0:
                continue
            v = b0[m0] + b1[m1]
            if v > b01[m0 + m1]:
                b01[m0 + m1] = v

    res = np.full(5, -1, dtype=np.int32)
    for m01 in range(5):
        if b01[m01] < 0:
            continue
        for m2 in range(5 - m01):
            if b2[m2] < 0:
                continue
            v = b01[m01] + b2[m2]
            if v > res[m01 + m2]:
                res[m01 + m2] = v
    return res


@njit
def _min_shanten_from_mt(mt: np.ndarray, need_melds: int, pair_bonus: int) -> int:
    """Compute min(2*need_melds - 2*m - min(t, need_melds-m) - pair_bonus)."""
    best = 99
    for m in range(need_melds + 1):
        t = int(mt[m])
        if t < 0:
            continue
        t_eff = t if t < (need_melds - m) else (need_melds - m)
        val = 2 * need_melds - 2 * m - t_eff - pair_bonus
        if val < best:
            best = val
    return best


@njit
def _shanten_standard_any_pair_jit(counts: np.ndarray, n_melds: int) -> int:
    """Exact standard shanten with ANY pair (used for Qingyise / general tenpai)."""
    need_melds = 4 - n_melds
    work = counts.astype(np.int32).copy()

    # Case without fixed pair
    mt0 = _combine_three_suits_best_mt(work)
    best = _min_shanten_from_mt(mt0, need_melds, 0)

    # Case with a fixed pair
    for t in range(27):
        if work[t] >= 2:
            work[t] -= 2
            mt = _combine_three_suits_best_mt(work)
            s = _min_shanten_from_mt(mt, need_melds, 1)
            work[t] += 2
            if s < best:
                best = s
    return best


@njit
def _min_shanten_from_three(
    b0: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
    need_melds: int,
    pair_bonus: int,
) -> int:
    """Allocation-free exact combination of 3 suit (melds -> max_taatsu) tables."""
    best = 99
    for m0 in range(need_melds + 1):
        t0 = int(b0[m0])
        if t0 < 0:
            continue
        rem0 = need_melds - m0
        for m1 in range(rem0 + 1):
            t1 = int(b1[m1])
            if t1 < 0:
                continue
            rem1 = rem0 - m1
            for m2 in range(rem1 + 1):
                t2 = int(b2[m2])
                if t2 < 0:
                    continue
                m = m0 + m1 + m2
                t = t0 + t1 + t2
                rem = need_melds - m
                t_eff = t if t < rem else rem
                val = 2 * need_melds - 2 * m - t_eff - pair_bonus
                if val < best:
                    best = val
    return best


@njit
def _shanten_pinghu_258_with_suits_jit(
    work: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
    need_melds: int,
) -> int:
    """Suit-incremental exact 258-Pinghu shanten (recomputes ONLY the 1 modified suit)."""
    # Case C: no 258 reserved (+1 step to acquire a 258 single)
    best = _min_shanten_from_three(b0, b1, b2, need_melds, -1)

    ranks_258 = np.array([1, 4, 7], dtype=np.int32)
    for s in range(3):
        base = s * 9
        for k in range(3):
            r = ranks_258[k]
            t = base + r
            cnt = int(work[t])
            if cnt >= 2:
                work[t] = cnt - 2
                bs_mod = _suit_best_mt(work[base : base + 9])
                work[t] = cnt
                if s == 0:
                    val = _min_shanten_from_three(bs_mod, b1, b2, need_melds, 1)
                elif s == 1:
                    val = _min_shanten_from_three(b0, bs_mod, b2, need_melds, 1)
                else:
                    val = _min_shanten_from_three(b0, b1, bs_mod, need_melds, 1)
                if val < best:
                    best = val
                    if best <= -1:
                        return -1
            if cnt >= 1:
                work[t] = cnt - 1
                bs_mod = _suit_best_mt(work[base : base + 9])
                work[t] = cnt
                if s == 0:
                    val = _min_shanten_from_three(bs_mod, b1, b2, need_melds, 0)
                elif s == 1:
                    val = _min_shanten_from_three(b0, bs_mod, b2, need_melds, 0)
                else:
                    val = _min_shanten_from_three(b0, b1, bs_mod, need_melds, 0)
                if val < best:
                    best = val
    return best


@njit
def _shanten_pinghu_258_jit(counts: np.ndarray, n_melds: int) -> int:
    """Exact Changsha 258-pair Pinghu shanten (Cases A: 258 pair, B: 258 single, C: no 258)."""
    need_melds = 4 - n_melds
    work = counts.astype(np.int32).copy()
    b0 = _suit_best_mt(work[0:9])
    b1 = _suit_best_mt(work[9:18])
    b2 = _suit_best_mt(work[18:27])
    return _shanten_pinghu_258_with_suits_jit(work, b0, b1, b2, need_melds)


@njit
def _pinghu_258_ukeire_jit(
    counts_13: np.ndarray,
    n_melds: int,
    current_sh: int,
    remaining_counts: np.ndarray,
) -> int:
    """Compiled exact live ukeire (有效进张) for Changsha 258-Pinghu using suit-incremental updates."""
    need_melds = 4 - n_melds
    work = counts_13.astype(np.int32).copy()
    b0 = _suit_best_mt(work[0:9])
    b1 = _suit_best_mt(work[9:18])
    b2 = _suit_best_mt(work[18:27])

    uk = 0
    for t in range(27):
        rem_t = int(remaining_counts[t])
        if rem_t <= 0 or work[t] >= 4:
            continue
        s = t // 9
        r = t % 9
        base = s * 9
        is_258_t = (r == 1) or (r == 4) or (r == 7)
        if not is_258_t:
            has_nb = False
            lo = r - 2 if r >= 2 else 0
            hi = r + 2 if r <= 6 else 8
            for rr in range(lo, hi + 1):
                if work[base + rr] > 0:
                    has_nb = True
                    break
            if not has_nb:
                continue

        work[t] += 1
        bs_new = _suit_best_mt(work[base : base + 9])
        if s == 0:
            new_sh = _shanten_pinghu_258_with_suits_jit(work, bs_new, b1, b2, need_melds)
        elif s == 1:
            new_sh = _shanten_pinghu_258_with_suits_jit(work, b0, bs_new, b2, need_melds)
        else:
            new_sh = _shanten_pinghu_258_with_suits_jit(work, b0, b1, bs_new, need_melds)
        work[t] -= 1

        if new_sh < current_sh:
            uk += rem_t
    return uk


@njit
def _shanten_single_suit_jit(suit_slice: np.ndarray, n_melds: int) -> int:
    """Exact standard shanten (any pair) restricted to tiles of a single suit (for Qingyise)."""
    need_melds = 4 - n_melds
    work = suit_slice.astype(np.int32).copy()

    mt0 = _suit_best_mt(work)
    best = _min_shanten_from_mt(mt0, need_melds, 0)

    for r in range(9):
        if work[r] >= 2:
            work[r] -= 2
            mt = _suit_best_mt(work)
            s = _min_shanten_from_mt(mt, need_melds, 1)
            work[r] += 2
            if s < best:
                best = s

    in_suit_tiles = 0
    for r in range(9):
        in_suit_tiles += int(work[r])
    min_possible = (3 * need_melds + 2) - in_suit_tiles - 1
    if min_possible > best:
        best = min_possible
    return best


@njit
def _all_five_shanten_jit(
    counts: np.ndarray,
    n_melds: int,
    all_melds_258: bool,
    has_chi: bool,
    meld_suit_mask: int,
) -> Tuple[int, int, int, int, int, int]:
    """Compute all 5 Changsha shanten values in a single compiled Numba pass sharing b0/b1/b2."""
    need_melds = 4 - n_melds
    work = counts.astype(np.int32).copy()
    b0 = _suit_best_mt(work[0:9])
    b1 = _suit_best_mt(work[9:18])
    b2 = _suit_best_mt(work[18:27])

    # 1. 258-Pinghu
    s_pinghu = _shanten_pinghu_258_with_suits_jit(work, b0, b1, b2, need_melds)

    # 2. 将将胡
    if all_melds_258:
        c258 = (
            int(work[1]) + int(work[4]) + int(work[7])
            + int(work[10]) + int(work[13]) + int(work[16])
            + int(work[19]) + int(work[22]) + int(work[25])
        )
        s_jjh = (14 - 3 * n_melds - c258) - 1
    else:
        s_jjh = 99

    # 3. 七小对
    if n_melds == 0:
        pairs = 0
        for i in range(27):
            pairs += int(work[i]) // 2
        s_qidui = 6 - pairs
    else:
        s_qidui = 99

    # 4. 碰碰胡
    if has_chi:
        s_pph = 99
    else:
        # Count frequencies of tile counts 4, 3, 2, 1 (O(27) without sorting!)
        n3p = 0
        n2 = 0
        n1 = 0
        for i in range(27):
            v = int(work[i])
            if v >= 3:
                n3p += 1
            elif v == 2:
                n2 += 1
            elif v == 1:
                n1 += 1
        # Assign top `need_melds` slots (capped at 3) + 1 pair slot (capped at 2)
        rem_slots = need_melds
        matched = 0
        take3 = n3p if n3p < rem_slots else rem_slots
        matched += take3 * 3
        rem_slots -= take3
        left3 = n3p - take3

        take2 = n2 if n2 < rem_slots else rem_slots
        matched += take2 * 2
        rem_slots -= take2
        left2 = n2 - take2

        take1 = n1 if n1 < rem_slots else rem_slots
        matched += take1
        rem_slots -= take1
        left1 = n1 - take1

        # Pair slot
        if left3 > 0 or left2 > 0:
            matched += 2
        elif left1 > 0:
            matched += 1
        s_pph = (3 * need_melds + 2) - matched - 1

    # 5. 清一色 (reuse already computed b0/b1/b2!)
    s_qys = 99
    best_suit = 0
    for suit in range(3):
        bit = 1 << suit
        if meld_suit_mask != 0 and meld_suit_mask != bit:
            continue
        base = suit * 9
        suit_slice = work[base : base + 9]
        mt0 = b0 if suit == 0 else (b1 if suit == 1 else b2)
        best_s = _min_shanten_from_mt(mt0, need_melds, 0)
        for r in range(9):
            if suit_slice[r] >= 2:
                suit_slice[r] -= 2
                mt = _suit_best_mt(suit_slice)
                s_val = _min_shanten_from_mt(mt, need_melds, 1)
                suit_slice[r] += 2
                if s_val < best_s:
                    best_s = s_val
        in_suit_total = 0
        in_suit_pairs = 0
        for r in range(9):
            v = int(suit_slice[r])
            in_suit_total += v
            in_suit_pairs += v // 2
        min_poss = (3 * need_melds + 2) - in_suit_total - 1
        if min_poss > best_s:
            best_s = min_poss
        if n_melds == 0:
            s_qd = 6 - in_suit_pairs
            if 13 - in_suit_total > s_qd:
                s_qd = 13 - in_suit_total
            if s_qd < best_s:
                best_s = s_qd
        if best_s < s_qys:
            s_qys = best_s
            best_suit = suit

    return s_pinghu, s_jjh, s_qidui, s_pph, s_qys, best_suit


# ---------------------------------------------------------------------------
# High-level Changsha Mahjong evaluation API
# ---------------------------------------------------------------------------

@dataclass
class HuResult:
    """Evaluation outcome for a candidate winning hand."""

    can_hu: bool
    is_dahu: bool = False
    base_score: int = 0
    dahu_count: int = 0
    dahu_names: List[str] = field(default_factory=list)
    is_xiaohu: bool = False


@dataclass
class MultiShantenResult:
    """Parallel shanten distances across all Changsha Mahjong winning paths."""

    pinghu_258: int
    jiangjianghu: int
    qiduizi: int
    pengpenghu: int
    qingyise: int
    best_suit_for_qingyise: int

    @property
    def min_shanten(self) -> int:
        return min(self.pinghu_258, self.jiangjianghu, self.qiduizi, self.pengpenghu, self.qingyise)


@dataclass
class QishouHit:
    """One triggered opening-hand or mid-game four-of-a-kind bonus."""

    name: str
    revealed_tiles: List[int]  # Exact minimal subset of tiles exposed (Rule 2)
    reveals_full_hand: bool = False


def can_form_standard_melds(counts: np.ndarray, require_258_pair: bool = False) -> bool:
    """Return True if concealed `counts` decomposes into k melds + 1 pair."""
    return bool(_can_form_standard_melds_jit(np.asarray(counts, dtype=np.int8), require_258_pair))


def evaluate_hu(
    counts: np.ndarray,
    melds: Sequence[Meld],
    config: RuleConfig,
    *,
    is_gangshangkaihua: bool = False,
    is_gangshangpao: bool = False,
    is_qianggang_kong: bool = False,
    is_haidilaoyue: bool = False,
    is_haidipao: bool = False,
    suppress_new_quanqiuren: bool = False,
) -> HuResult:
    """Evaluate Changsha Mahjong v1.0 win validity, hand types, and base score.

    Args:
        counts: Length-27 concealed tile counts INCLUDING the winning tile.
        melds: Player's current melds.
        config: RuleConfig instance.
        is_gangshangkaihua: Won from Open Kong flipped tile(s).
        is_gangshangpao: Won off opponent's Open Kong discarded tile(s).
        is_qianggang_kong: Robbed opponent's 回头明开杠 (Dahu +4; NOT 回头明补!).
        is_haidilaoyue: Won by self-drawing the Haidi tile.
        is_haidipao: Won off opponent's discarded Haidi tile.
        suppress_new_quanqiuren: Rule 4.2.4 chain-kong lock (cannot add 全球人 via chained kong).
    """
    c = np.asarray(counts, dtype=np.int8)
    n_melds = len(melds)
    expected_concealed = 14 - 3 * n_melds
    if int(c.sum()) != expected_concealed:
        return HuResult(can_hu=False)

    # Check structural properties
    has_chi = any(m.is_chi for m in melds)
    has_concealed_kong = any(m.is_concealed for m in melds)

    # 1. 将将胡: all concealed tiles & all melds are 2/5/8 (NO meld formation needed!)
    concealed_all_258 = True
    for t in range(NUM_TILE_TYPES):
        if c[t] > 0 and not IS_258_ARRAY[t]:
            concealed_all_258 = False
            break
    is_jiangjianghu = concealed_all_258 and all(m.all_258 for m in melds)

    # 2. 七小对 / 豪华七对 (only when n_melds == 0)
    is_qiduizi = False
    haohua_groups = 0
    if n_melds == 0:
        all_even = True
        for t in range(NUM_TILE_TYPES):
            cnt = int(c[t])
            if cnt % 2 != 0:
                all_even = False
                break
            if cnt == 4:
                haohua_groups += 1
        is_qiduizi = all_even

    # 3. Standard 4-melds + 1-pair checks
    std_any_pair = _can_form_standard_melds_jit(c, False)
    std_258_pair = _can_form_standard_melds_jit(c, True) if std_any_pair else False

    # Base structural validity for any Dahu (exempt from 258)
    has_any_valid_structure = std_any_pair or is_qiduizi or is_jiangjianghu
    if not has_any_valid_structure:
        return HuResult(can_hu=False)

    # 4. 碰碰胡 (requires no CHI and concealed all triplets + 1 pair)
    is_pengpenghu = (not has_chi) and bool(_is_all_triplets_concealed_jit(c))

    # 5. 清一色 (all concealed & all melds in a single suit)
    suits_present = set()
    for t in range(NUM_TILE_TYPES):
        if c[t] > 0:
            suits_present.add(tile_suit(t))
    for m in melds:
        suits_present.add(m.suit)
    is_qingyise = len(suits_present) == 1

    # 6. 全球人 (4 exposed melds, concealed is a single pair, and not suppressed by chain kong)
    is_quanqiuren = False
    if n_melds == 4 and not suppress_new_quanqiuren:
        if not (config.an_kong_breaks_quanqiuren and has_concealed_kong):
            # Concealed hand has 2 tiles total; must be a pair (std_any_pair is True iff pair!)
            if std_any_pair:
                if not config.quanqiuren_requires_258 or std_258_pair:
                    is_quanqiuren = True

    # Collect all triggered Dahu
    dahu_names: List[str] = []
    if is_jiangjianghu:
        dahu_names.append("将将胡")
    if is_pengpenghu:
        dahu_names.append("碰碰胡")
    if is_qingyise:
        dahu_names.append("清一色")
    if is_qiduizi:
        dahu_names.append("七小对")
        for _ in range(haohua_groups):
            dahu_names.append("豪华七小对")
    if is_quanqiuren:
        dahu_names.append("全球人")

    # Situational Dahu (Rule 5.2: exempt from 258 pair)
    if is_gangshangkaihua:
        dahu_names.append("杠上开花")
    if is_gangshangpao:
        dahu_names.append("杠上炮")
    if is_qianggang_kong and config.kong_qiang_is_dahu:
        dahu_names.append("抢杠胡")
    if is_haidilaoyue:
        dahu_names.append("海底捞月")
    if is_haidipao:
        dahu_names.append("海底炮")

    if dahu_names:
        dahu_count = len(dahu_names)
        if config.dahu_stacking_mode == "exponential":
            base_score = config.dahu_base_score * (2 ** (dahu_count - 1))
        else:
            base_score = config.dahu_base_score * dahu_count
        return HuResult(
            can_hu=True,
            is_dahu=True,
            base_score=base_score,
            dahu_count=dahu_count,
            dahu_names=dahu_names,
            is_xiaohu=False,
        )

    # No Dahu -> must satisfy 258-pair Xiaohu
    if std_258_pair:
        return HuResult(
            can_hu=True,
            is_dahu=False,
            base_score=config.xiaohu_base_score,
            dahu_count=0,
            dahu_names=[],
            is_xiaohu=True,
        )

    return HuResult(can_hu=False)


def get_waiting_tiles(
    counts_13: np.ndarray,
    melds: Sequence[Meld],
    config: RuleConfig,
    *,
    is_dahu_event: bool = False,
    suppress_new_quanqiuren: bool = False,
) -> List[int]:
    """Return all tile IDs (0..26) that complete a valid Hu when added to `counts_13`.

    Note: By default `is_dahu_event=False`, meaning normal tenpai (258 Xiaohu or structural
    Dahu: 清一色/碰碰胡/将将胡/七小对/全球人). Set `is_dahu_event=True` for Haidi tenpai
    where winning triggers 海底捞月 (Dahu exempt from 258).
    """
    c = np.asarray(counts_13, dtype=np.int8).copy()
    expected = 13 - 3 * len(melds)
    if int(c.sum()) != expected:
        return []

    waits: List[int] = []
    for t in range(NUM_TILE_TYPES):
        if c[t] >= 4:
            # Technically player already holds all 4 copies in concealed hand; cannot draw a 5th
            continue
        c[t] += 1
        res = evaluate_hu(
            c,
            melds,
            config,
            is_haidilaoyue=is_dahu_event,
            suppress_new_quanqiuren=suppress_new_quanqiuren,
        )
        c[t] -= 1
        if res.can_hu:
            waits.append(t)
    return waits


def is_tenpai(
    counts_13: np.ndarray,
    melds: Sequence[Meld],
    config: RuleConfig,
    *,
    is_dahu_event: bool = False,
    suppress_new_quanqiuren: bool = False,
) -> bool:
    """Fast boolean tenpai check."""
    c = np.asarray(counts_13, dtype=np.int8).copy()
    expected = 13 - 3 * len(melds)
    if int(c.sum()) != expected:
        return False

    for t in range(NUM_TILE_TYPES):
        if c[t] >= 4:
            continue
        c[t] += 1
        res = evaluate_hu(
            c,
            melds,
            config,
            is_haidilaoyue=is_dahu_event,
            suppress_new_quanqiuren=suppress_new_quanqiuren,
        )
        c[t] -= 1
        if res.can_hu:
            return True
    return False


def compute_multi_shanten(counts: np.ndarray, melds: Sequence[Meld]) -> MultiShantenResult:
    """Compute exact shanten along all 5 Changsha Mahjong winning paths in one Numba pass."""
    c = np.asarray(counts, dtype=np.int8)
    n_melds = len(melds)
    all_258 = True
    has_chi = False
    suit_mask = 0
    for m in melds:
        if not m.all_258:
            all_258 = False
        if m.is_chi:
            has_chi = True
        suit_mask |= (1 << m.suit)

    s_pinghu, s_jjh, s_qidui, s_pph, s_qys, best_suit = _all_five_shanten_jit(
        c, n_melds, all_258, has_chi, suit_mask
    )
    return MultiShantenResult(
        pinghu_258=int(s_pinghu),
        jiangjianghu=int(s_jjh),
        qiduizi=int(s_qidui),
        pengpenghu=int(s_pph),
        qingyise=int(s_qys),
        best_suit_for_qingyise=int(best_suit),
    )


def compute_pinghu_258_ukeire(
    counts_13: np.ndarray,
    n_melds: int,
    current_sh: int,
    remaining_counts: np.ndarray,
) -> int:
    """Return exact live effective tiles (有效进张) for 258-Pinghu via compiled Numba kernel."""
    return int(
        _pinghu_258_ukeire_jit(
            np.asarray(counts_13, dtype=np.int8),
            int(n_melds),
            int(current_sh),
            np.asarray(remaining_counts, dtype=np.int32),
        )
    )


def check_qishou_hu(counts: np.ndarray, config: RuleConfig) -> List[QishouHit]:
    """Detect all opening-hand bonuses (Rule 2) with exact minimal revealed tiles."""
    c = np.asarray(counts, dtype=np.int8)
    hits: List[QishouHit] = []
    full_hand = [t for t in range(NUM_TILE_TYPES) for _ in range(int(c[t]))]

    # 2.1 大四喜 (each 4-of-a-kind triggers one hit, revealing ONLY those 4 tiles)
    if config.qishou_dasixi:
        for t in range(NUM_TILE_TYPES):
            if c[t] == 4:
                hits.append(QishouHit(name="大四喜", revealed_tiles=[t] * 4, reveals_full_hand=False))

    # 2.2 板板胡 (no 2/5/8 in entire hand -> reveals full hand)
    if config.qishou_banbanhu:
        has_258 = any(c[t] > 0 for t in range(NUM_TILE_TYPES) if IS_258_ARRAY[t])
        if not has_258:
            hits.append(QishouHit(name="板板胡", revealed_tiles=list(full_hand), reveals_full_hand=True))

    # 2.3 缺一色 (missing at least one suit -> reveals full hand)
    if config.qishou_queyise:
        suit_sums = [int(c[s * 9 : s * 9 + 9].sum()) for s in range(3)]
        if any(ss == 0 for ss in suit_sums):
            hits.append(QishouHit(name="缺一色", revealed_tiles=list(full_hand), reveals_full_hand=True))

    # 2.4 六六顺 (>= 2 triplets -> reveals ONLY 2 triplets = 6 tiles)
    if config.qishou_liuliushun:
        triplets = [t for t in range(NUM_TILE_TYPES) if c[t] >= 3]
        if len(triplets) >= 2:
            rev = [triplets[0]] * 3 + [triplets[1]] * 3
            hits.append(QishouHit(name="六六顺", revealed_tiles=rev, reveals_full_hand=False))

    # 2.5 节节高 (optional: 3 consecutive pairs in same suit -> reveals ONLY those 6 tiles)
    if config.qishou_jiejiegao:
        for s in range(3):
            base = s * 9
            for r in range(7):
                if c[base + r] >= 2 and c[base + r + 1] >= 2 and c[base + r + 2] >= 2:
                    rev = [base + r] * 2 + [base + r + 1] * 2 + [base + r + 2] * 2
                    hits.append(QishouHit(name="节节高", revealed_tiles=rev, reveals_full_hand=False))
                    break

    # 2.6 三同 (optional: same rank pair in all 3 suits -> reveals ONLY those 6 tiles)
    if config.qishou_santong:
        for r in range(9):
            if c[r] >= 2 and c[9 + r] >= 2 and c[18 + r] >= 2:
                rev = [r] * 2 + [9 + r] * 2 + [18 + r] * 2
                hits.append(QishouHit(name="三同", revealed_tiles=rev, reveals_full_hand=False))
                break

    return hits


def find_zhongtu_sixi_tiles(counts: np.ndarray, already_claimed_tiles: Sequence[int]) -> List[int]:
    """Return concealed tile IDs eligible for 中途四喜 (4 in hand and not yet claimed)."""
    claimed = set(already_claimed_tiles)
    return [t for t in range(NUM_TILE_TYPES) if int(counts[t]) == 4 and t not in claimed]
