"""Physical two-tile-per-stack wall model for Changsha Mahjong (Rule 4.2.2).

Key mechanics:
- Initially 108 tiles arranged as 54 stacks of 2 tiles each: [[top, bottom], ...].
- Normal draws pop 1 tile from the front (head, index 0).
- Bu (补张) draws pop 1 tile from the tail (back, index -1). This may leave
  the tail stack with only 1 tile.
- Open Kong (开杠) rolls 2 six-sided dice (d1, d2):
    A = d1 + d2, B = min(d1, d2).
    Count stacks from the tail (1-indexed: stack 1 = index -1, stack A = index -A):
    1) If stack A exists (A <= num_stacks): pop all tiles in stack A (1 or 2 tiles).
    2) Else if stack B exists (B <= num_stacks): pop all tiles in stack B (1 or 2 tiles).
    3) Else: draw 0 tiles.
- Haidi (海底): triggered when remaining == 1.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple
import numpy as np

from .tiles import NUM_TILE_TYPES, TOTAL_TILES


class PhysicalWall:
    """Exact physical wall supporting front draw, tail Bu, and stack-indexed dice Kong."""

    def __init__(self, tiles: Optional[Sequence[int]] = None, rng: Optional[np.random.Generator] = None) -> None:
        if tiles is None:
            deck = np.repeat(np.arange(NUM_TILE_TYPES, dtype=np.int32), 4)
            gen = rng if rng is not None else np.random.default_rng()
            gen.shuffle(deck)
            tile_list = [int(x) for x in deck]
        else:
            tile_list = [int(x) for x in tiles]

        # Build stacks of 2 tiles from front to back, preserving fixed physical slot IDs (0..53)
        self._stacks: List[List[int]] = []
        for i in range(0, len(tile_list), 2):
            self._stacks.append(tile_list[i : i + 2])
        self._total_slots: int = len(self._stacks)
        self._slot_ids: List[int] = list(range(self._total_slots))
        self._remaining: int = len(tile_list)

    @property
    def remaining(self) -> int:
        """Total number of tiles left in the wall."""
        return self._remaining

    @property
    def num_stacks(self) -> int:
        """Number of non-empty stacks remaining."""
        return len(self._stacks)

    def stacks_snapshot(self) -> List[List[int]]:
        """Return a deep copy of current stacks (front to back) for debugging/tests."""
        return [list(s) for s in self._stacks]

    def ring_snapshot(self) -> List[int]:
        """Return fixed-length physical ring slot counts (0, 1, or 2 tiles per slot, front to back)."""
        ring = [0] * self._total_slots
        for slot_id, stk in zip(self._slot_ids, self._stacks):
            ring[slot_id] = len(stk)
        return ring

    def draw_normal(self) -> int:
        """Draw 1 tile from the front (head) of the wall."""
        if self._remaining <= 0:
            raise RuntimeError("Cannot draw from empty wall.")
        tile = self._stacks[0].pop(0)
        if not self._stacks[0]:
            self._stacks.pop(0)
            self._slot_ids.pop(0)
        self._remaining -= 1
        return tile

    def draw_many_normal(self, count: int) -> List[int]:
        """Draw `count` tiles sequentially from the front (used for initial dealing)."""
        return [self.draw_normal() for _ in range(count)]

    def draw_bu(self) -> int:
        """Draw 1 tile from the tail (back) of the wall for 补张.

        Rule 4.0: Forbidden when only 1 tile (haidi) remains.
        """
        if self._remaining <= 1:
            raise RuntimeError("Rule 4.0: Cannot perform Bu (补张) when <= 1 tile remains.")
        tile = self._stacks[-1].pop(0)
        if not self._stacks[-1]:
            self._stacks.pop(-1)
            self._slot_ids.pop(-1)
        self._remaining -= 1
        return tile

    def draw_kong_by_dice(self, d1: int, d2: int) -> Tuple[List[int], int]:
        """Flip 0, 1, or 2 tiles for Open Kong using Rule 4.2.2 physical stack dice.

        Args:
            d1, d2: Six-sided dice values in [1, 6].

        Returns:
            (flipped_tiles, used_stack_from_tail) where used_stack_from_tail is A, B, or 0.
        """
        if not (1 <= d1 <= 6 and 1 <= d2 <= 6):
            raise ValueError(f"Dice values must be in 1..6, got ({d1}, {d2})")
        if self._remaining <= 1:
            raise RuntimeError("Rule 4.0: Cannot perform Open Kong when <= 1 tile remains.")

        sum_a = d1 + d2
        min_b = min(d1, d2)
        n_stacks = len(self._stacks)

        if sum_a <= n_stacks:
            target_idx = n_stacks - sum_a
            flipped = self._stacks.pop(target_idx)
            self._slot_ids.pop(target_idx)
            self._remaining -= len(flipped)
            return flipped, sum_a

        if min_b <= n_stacks:
            target_idx = n_stacks - min_b
            flipped = self._stacks.pop(target_idx)
            self._slot_ids.pop(target_idx)
            self._remaining -= len(flipped)
            return flipped, min_b

        return [], 0

    def draw_niao(self, count: int) -> List[int]:
        """Draw up to `count` bird tiles from the front of the remaining wall."""
        n = min(count, self._remaining)
        return [self.draw_normal() for _ in range(n)]

    def draw_haidi(self) -> int:
        """Draw the final 1 tile (海底牌)."""
        if self._remaining != 1:
            raise RuntimeError(f"Expected exactly 1 tile for haidi, got {self._remaining}.")
        return self.draw_normal()

    def copy(self) -> "PhysicalWall":
        w = PhysicalWall.__new__(PhysicalWall)
        w._stacks = [list(s) for s in self._stacks]
        w._total_slots = self._total_slots
        w._slot_ids = list(self._slot_ids)
        w._remaining = self._remaining
        return w
