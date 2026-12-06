"""Additional state-machine golden tests for 一杠到底, 过手胡 upgrade, and 中途四喜."""

from __future__ import annotations

import numpy as np

from cs_mahjong.engine import (
    ChangshaMahjongEnv,
    Meld,
    MeldType,
    Phase,
    PhysicalWall,
    RuleConfig,
    parse_tile,
    parse_tiles,
    tiles_to_counts,
)
from cs_mahjong.engine.actions import (
    ACTION_HU,
    ACTION_PASS,
    ACTION_ZHONGTU_SIXI,
    discard_action,
    kong_action,
)


def test_guoshou_hu_blocks_same_score_and_unlocks_on_dahu():
    cfg = RuleConfig(auto_claim_qishou=False)
    env = ChangshaMahjongEnv(cfg, seed=10)
    env.reset(dealer=0)

    # Seat 1 waits on 5m (1pt Xiaohu) OR 5m under 杠上炮 (4pt Dahu)
    # Seat 2 discards 5m first -> Seat 1 passes -> next drawer is Seat 3 (NOT Seat 1!),
    # so Seat 1's 过手胡 stays active!
    env.players[0].hand = tiles_to_counts(parse_tiles("147p 258p 147s 258s 9m"))
    env.players[1].hand = tiles_to_counts(parse_tiles("123m 456p 789s 123s 5m"))
    env.players[2].hand = tiles_to_counts(parse_tiles("5m 147p 258p 147s 258s 9p"))
    env.players[3].hand = tiles_to_counts(parse_tiles("147s 258s 169m 169p 9p"))
    env.phase = Phase.TURN_ACTION
    env.active_agent = 2
    env.current_player = 2

    # Seat 2 discards 5m -> Seat 1 can HU (1pt), chooses PASS -> triggers 过手胡(min=1)
    nxt, _, _, _ = env.step(discard_action(parse_tile("5m")))
    assert nxt == 1 and env.get_legal_actions_mask(1)[ACTION_HU]
    env.step(ACTION_PASS)
    assert env.players[1].guoshou_hu_min_score == 1
    assert env.active_agent == 3  # Seat 3 drew next, Seat 1 still has NOT drawn!

    # Seat 3 discards 5m BEFORE Seat 1 draws/melds -> 1pt Xiaohu MUST be blocked!
    env.players[3].hand[parse_tile("5m")] = 1
    env.phase = Phase.TURN_ACTION
    env.active_agent = 3
    env.current_player = 3
    env.step(discard_action(parse_tile("5m")))
    assert env.players[1].guoshou_hu_min_score == 1
    if env.phase == Phase.CLAIM_RESPONSE and env.active_agent == 1:
        assert not env.get_legal_actions_mask(1)[ACTION_HU]

    # Now Seat 0 opens kong and flips 5m (杠上炮 = 4pt > 1pt!) -> MUST UNLOCK for Seat 1!
    env.players[0].melds = [Meld(MeldType.PENG, (parse_tile("9m"),) * 3, 2)]
    env.players[0].hand = tiles_to_counts(parse_tiles("9m 123p 456p 789s 2s"))
    env.wall = PhysicalWall(tiles=[
        parse_tile("1m"), parse_tile("2m"),
        parse_tile("5m"), parse_tile("1p"),  # 2nd stack from tail!
        parse_tile("3m"), parse_tile("4m"),  # 1st stack from tail
    ])
    env.push_forced_dice(1, 1)
    env.phase = Phase.TURN_ACTION
    env.active_agent = 0
    env.current_player = 0
    env.step(kong_action(parse_tile("9m")))
    assert env.phase == Phase.KONG_FLIP_PAO
    assert env.active_agent == 1
    assert env.get_legal_actions_mask(1)[ACTION_HU]


def test_yi_gang_dao_di_locks_hand_and_forces_chain_kong():
    cfg = RuleConfig(auto_claim_qishou=False)
    env = ChangshaMahjongEnv(cfg, seed=20)
    env.reset(dealer=0)

    # Seat 0 has 1111m + 2222p + 777s + 55s (Wait: 14 tiles -> open kong 1m -> leaves 2222p 777s 55s? No, 10 tiles left!)
    # Correct 14 tiles: 1111m (4) + 333p (3) + 777s (3) + 55s (2) + 88p (2) -> 14 tiles!
    # Wait: after 暗开杠 1m, 10 tiles left = 333p + 777s + 55s + 88p (tenpai on 5s/8p for 碰碰胡!)
    env.players[0].hand = tiles_to_counts(parse_tiles("1111m 333p 777s 55s 88p"))
    env.players[1].hand = tiles_to_counts(parse_tiles("147m 258p 147s 258s 9m"))
    env.players[2].hand = tiles_to_counts(parse_tiles("147m 258p 147s 258s 9p"))
    env.players[3].hand = tiles_to_counts(parse_tiles("147m 258p 147s 258s 9s"))

    # Wall: 2nd stack from tail (dice 1+1=2) has [3p, 9m] -> 3p triggers mandatory chain-kong!
    # Next kong (dice 1+1=2) flips [5s, 4m] -> 5s triggers 杠上开花 (碰碰胡 + 杠上开花)!
    env.wall = PhysicalWall(tiles=[
        parse_tile("1p"), parse_tile("2p"),  # stack 4 from tail
        parse_tile("5s"), parse_tile("4m"),  # stack 3 from tail -> becomes stack 2 after 1st kong!
        parse_tile("3p"), parse_tile("9m"),  # stack 2 from tail -> popped on 1st kong!
        parse_tile("6m"), parse_tile("7m"),  # stack 1 from tail
    ])
    env.push_forced_dice(1, 1)  # 1st kong -> pops [3p, 9m]
    env.push_forced_dice(1, 1)  # 2nd chain kong -> pops [5s, 4m]

    env.phase = Phase.TURN_ACTION
    env.active_agent = 0
    env.current_player = 0

    # Step 1: Seat 0 opens 暗开杠 1m
    nxt, _, done, _ = env.step(kong_action(parse_tile("1m")))
    assert not done
    assert env.players[0].is_kong_locked is True
    assert env.players[0].kong_count == 1
    assert env.phase == Phase.KONG_FLIP_SELF and nxt == 0

    # Rule 4.2.4 一杠到底: 3p was flipped and completes 333p -> MUST chain-kong 3p (PASS is FORBIDDEN!)
    mask_chain = env.get_legal_actions_mask(0)
    assert mask_chain[kong_action(parse_tile("3p"))]
    assert not mask_chain[ACTION_PASS]

    # Step 2: Execute mandatory chain-kong 3p -> flips [5s, 4m] -> 杠上开花!
    nxt2, _, done2, _ = env.step(kong_action(parse_tile("3p")))
    assert not done2 and env.phase == Phase.KONG_FLIP_SELF and nxt2 == 0
    assert env.players[0].kong_count == 2
    assert env.get_legal_actions_mask(0)[ACTION_HU]

    # Step 3: Claim 杠上开花 -> 碰碰胡 + 杠上开花 = 8 points (capped at 1 杠上开花, no chain bonus)
    _, _, done3, _ = env.step(ACTION_HU)
    assert done3
    assert set(env.win_details[0].dahu_names) == {"碰碰胡", "杠上开花"}
    assert env.win_details[0].base_score == 8


def test_zhongtu_sixi_partial_reveal_and_no_double_claim():
    cfg = RuleConfig(auto_claim_qishou=False)
    env = ChangshaMahjongEnv(cfg, seed=30)
    env.reset(dealer=0)

    # Seat 0 has 4x 6s in hand during TURN_ACTION
    env.players[0].hand = tiles_to_counts(parse_tiles("6666s 123m 456p 789p 2m"))
    env.phase = Phase.TURN_ACTION
    env.active_agent = 0
    env.current_player = 0
    env.push_forced_dice(1, 3)  # 1=self, 3=opposite -> [8, -2, -4, -2]

    mask = env.get_legal_actions_mask(0)
    assert mask[ACTION_ZHONGTU_SIXI]

    nxt, deltas, done, _ = env.step(ACTION_ZHONGTU_SIXI)
    assert not done and nxt == 0 and env.phase == Phase.TURN_ACTION
    assert np.allclose(deltas, [8.0, -2.0, -4.0, -2.0])
    # Only 6s (4 tiles) should be revealed!
    assert int(env.players[0].revealed_tiles.sum()) == 4
    assert env.players[0].revealed_tiles[parse_tile("6s")] == 4
    # Cannot claim same 6s a second time!
    assert not env.get_legal_actions_mask(0)[ACTION_ZHONGTU_SIXI]
