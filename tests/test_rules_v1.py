"""Golden rule verification suite & stress test for Changsha Mahjong v1.0 engine."""

from __future__ import annotations

import time
from pathlib import Path
import numpy as np
import pytest

from cs_mahjong.engine import (
    ChangshaMahjongEnv,
    Meld,
    MeldType,
    Phase,
    PhysicalWall,
    RuleConfig,
    check_qishou_hu,
    compute_multi_shanten,
    evaluate_hu,
    get_waiting_tiles,
    parse_tile,
    parse_tiles,
    score_hu,
    score_qishou_or_zhongtu,
    tiles_to_counts,
)
from cs_mahjong.engine.actions import (
    ACTION_CHI_LEFT,
    ACTION_HAIDI_PASS,
    ACTION_HAIDI_TAKE,
    ACTION_HU,
    ACTION_PASS,
    ACTION_PENG,
    ACTION_ZHONGTU_SIXI,
    bu_action,
    discard_action,
    kong_action,
)


def test_load_rule_v1_yaml():
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "rule_v1.yaml"
    cfg = RuleConfig.from_yaml(cfg_path)
    assert cfg.rule_version == "1.0"
    assert cfg.zhongtu_sixi is True
    assert cfg.qishou_jiejiegao is False
    assert cfg.qishou_santong is False
    assert cfg.allow_guoshou_peng is True
    assert cfg.allow_chi_discard_same is True
    assert cfg.bu_qiang_is_dahu is False
    assert cfg.kong_qiang_is_dahu is True
    assert cfg.kong_must_continue_all is True
    assert cfg.kong_chain_no_upgrade is True
    assert cfg.xiaohu_base_score == 1
    assert cfg.dahu_base_score == 4
    assert cfg.niao_count == 2
    assert cfg.niao_tongpao_anchor == "discarder"
    assert cfg.niao_calc_mode == "exponential"
    assert cfg.max_score_cap == 32


# ---------------------------------------------------------------------------
# Rule 2: Opening Hands (partial reveal) & Dice Exponential Scoring
# ---------------------------------------------------------------------------

def test_qishou_minimal_partial_reveal():
    cfg = RuleConfig()
    # 大四喜 (4x 6s) + non-258/mixed suits so no 板板胡 or 缺一色
    hand = tiles_to_counts(parse_tiles("6666s 123m 25p 789p 4m"))
    hits = check_qishou_hu(hand, cfg)
    assert len(hits) == 1
    assert hits[0].name == "大四喜"
    assert hits[0].reveals_full_hand is False
    assert hits[0].revealed_tiles == [parse_tile("6s")] * 4

    # 六六顺 (only reveals 2 triplets = 6 tiles)
    hand2 = tiles_to_counts(parse_tiles("111m 999p 25s 34s 678s"))
    hits2 = check_qishou_hu(hand2, cfg)
    names2 = [h.name for h in hits2]
    assert "六六顺" in names2
    lls = [h for h in hits2 if h.name == "六六顺"][0]
    assert lls.reveals_full_hand is False
    assert len(lls.revealed_tiles) == 6

    # 板板胡 reveals full hand
    hand3 = tiles_to_counts(parse_tiles("134m 679m 134p 679s 1s"))
    hits3 = check_qishou_hu(hand3, cfg)
    bbh = [h for h in hits3 if h.name == "板板胡"][0]
    assert bbh.reveals_full_hand is True
    assert len(bbh.revealed_tiles) == 13


def test_qishou_dice_directional_exponential_scoring():
    cfg = RuleConfig()
    # Seat 0 wins qishou, rolls (1, 3): 1 -> seat 0 (self, all x2), 3 -> seat 2 (opposite, x2 again)
    # Expected: seat 1 pays 2, seat 3 pays 2, seat 2 pays 4, seat 0 receives +8
    deltas = score_qishou_or_zhongtu(winner=0, dice=(1, 3), config=cfg)
    assert np.allclose(deltas, [8.0, -2.0, -4.0, -2.0])

    # Both dice hit self (1, 5): everyone pays 1 * 2^2 = 4
    deltas2 = score_qishou_or_zhongtu(winner=0, dice=(1, 5), config=cfg)
    assert np.allclose(deltas2, [12.0, -4.0, -4.0, -4.0])


# ---------------------------------------------------------------------------
# Rule 4.2.2: Physical Wall Stack Dice Kong Flip
# ---------------------------------------------------------------------------

def test_physical_wall_stack_dice_rules():
    # Create 6 stacks = 12 tiles: [0,1], [2,3], [4,5], [6,7], [8,9], [10,11]
    wall = PhysicalWall(tiles=list(range(12)))
    assert wall.num_stacks == 6

    # Draw 1 Bu from tail -> last stack becomes [11] (1 tile!)
    bu_tile = wall.draw_bu()
    assert bu_tile == 10
    assert wall.num_stacks == 6
    assert wall.remaining == 11

    # Roll dice (1, 2): A=3 -> 3rd stack from tail is index 6-3=3 -> [6, 7] (2 tiles)
    flipped, used = wall.draw_kong_by_dice(1, 2)
    assert used == 3
    assert flipped == [6, 7]
    assert wall.num_stacks == 5

    # Now 5 stacks remain; roll (4, 5): A=9 > 5 -> fallback to B=4 -> 4th from tail (index 5-4=1 -> [2, 3])
    flipped2, used2 = wall.draw_kong_by_dice(4, 5)
    assert used2 == 4
    assert flipped2 == [2, 3]
    assert wall.num_stacks == 4

    # Remaining 4 stacks: [0,1], [4,5], [8,9], [11]
    # Roll (1, 6): A=7 > 4 -> fallback B=1 -> 1st stack from tail is [11] (only 1 tile!)
    flipped3, used3 = wall.draw_kong_by_dice(1, 6)
    assert used3 == 1
    assert flipped3 == [11]
    assert wall.num_stacks == 3

    # Remaining 3 stacks: roll (5, 6): A=11 > 3, B=5 > 3 -> open 0 tiles!
    flipped4, used4 = wall.draw_kong_by_dice(5, 6)
    assert used4 == 0
    assert flipped4 == []
    assert wall.num_stacks == 3


# ---------------------------------------------------------------------------
# Rule 5: Hand Evaluation & Multi-Path Shanten
# ---------------------------------------------------------------------------

def test_xiaohu_258_vs_dahu_exempt():
    cfg = RuleConfig()

    # Non-258 pair (11m) cannot win Xiaohu
    hand_no_258 = tiles_to_counts(parse_tiles("11m 123p 456p 789s 234s"))
    res = evaluate_hu(hand_no_258, [], cfg)
    assert res.can_hu is False

    # Same hand DOES win on 海底捞月 (Dahu exempt from 258!)
    res_haidi = evaluate_hu(hand_no_258, [], cfg, is_haidilaoyue=True)
    assert res_haidi.can_hu is True
    assert res_haidi.base_score == 4
    assert res_haidi.dahu_names == ["海底捞月"]

    # 258 pair (55m) wins Xiaohu = 1 point
    hand_258 = tiles_to_counts(parse_tiles("55m 123p 456p 789s 234s"))
    res_xh = evaluate_hu(hand_258, [], cfg)
    assert res_xh.can_hu is True
    assert res_xh.is_xiaohu is True
    assert res_xh.base_score == 1


def test_jiangjianghu_no_melds_needed_and_stacking():
    cfg = RuleConfig()
    # 14 tiles all 2/5/8 with NO valid standard melds -> still wins 将将胡!
    jjh_raw = tiles_to_counts(parse_tiles("258m 258p 258s 25m 58p 2s"))
    res = evaluate_hu(jjh_raw, [], cfg)
    assert res.can_hu is True
    assert res.dahu_names == ["将将胡"]
    assert res.base_score == 4

    # 碰碰胡 + 海底捞月 = 8 points (linear stacking)
    pph = tiles_to_counts(parse_tiles("111m 333p 777s 999s 44m"))
    res_pph = evaluate_hu(pph, [], cfg, is_haidilaoyue=True)
    assert res_pph.can_hu is True
    assert set(res_pph.dahu_names) == {"碰碰胡", "海底捞月"}
    assert res_pph.base_score == 8

    # 双豪华七小对 = 七小对 + 2x 豪华 = 12 points
    qidui = tiles_to_counts(parse_tiles("1111m 3333p 55s 77s 99s"))
    res_qd = evaluate_hu(qidui, [], cfg)
    assert res_qd.can_hu is True
    assert res_qd.dahu_count == 3
    assert res_qd.base_score == 12


def test_chain_kong_no_new_quanqiuren():
    cfg = RuleConfig()
    melds = [
        Meld(MeldType.PENG, (parse_tile("1m"),) * 3, 1),
        Meld(MeldType.PENG, (parse_tile("3p"),) * 3, 2),
        Meld(MeldType.KONG_MING, (parse_tile("7s"),) * 4, 3),
        Meld(MeldType.KONG_MING, (parse_tile("9s"),) * 4, 1),
    ]
    hand = tiles_to_counts(parse_tiles("44m"))

    # Without suppression: 碰碰胡 + 全球人 + 杠上开花 = 12
    res_normal = evaluate_hu(hand, melds, cfg, is_gangshangkaihua=True, suppress_new_quanqiuren=False)
    assert set(res_normal.dahu_names) == {"碰碰胡", "全球人", "杠上开花"}
    assert res_normal.base_score == 12

    # Rule 4.2.4 suppression after chained kong: NO 全球人 -> 碰碰胡 + 杠上开花 = 8!
    res_chain = evaluate_hu(hand, melds, cfg, is_gangshangkaihua=True, suppress_new_quanqiuren=True)
    assert set(res_chain.dahu_names) == {"碰碰胡", "杠上开花"}
    assert res_chain.base_score == 8


def test_multi_shanten_accuracy():
    # 13 tiles with 4 complete melds + non-258 single 1m -> 258-pinghu shanten MUST be 1, not 0!
    c1 = tiles_to_counts(parse_tiles("111m 444m 777p 999s 1s"))
    ms1 = compute_multi_shanten(c1, [])
    assert ms1.pinghu_258 == 1
    assert ms1.pengpenghu == 0  # Tenpai for 碰碰胡!

    # 13 tiles with 4 complete melds + 258 single 5m -> 258-pinghu shanten = 0
    c2 = tiles_to_counts(parse_tiles("123m 456p 789s 123s 5m"))
    ms2 = compute_multi_shanten(c2, [])
    assert ms2.pinghu_258 == 0

    # 将将胡: 11x 258 + 2 non-258 in 13 tiles -> needs 2 draws to tenpai (2-shanten)
    c3 = tiles_to_counts(parse_tiles("258m 258p 258s 25m 1p 9s"))
    ms3 = compute_multi_shanten(c3, [])
    assert ms3.jiangjianghu == 2

    # 将将胡 tenpai: 13x 258 -> 0-shanten
    c4 = tiles_to_counts(parse_tiles("258m 258p 258s 25m 8p 2s"))
    ms4 = compute_multi_shanten(c4, [])
    assert ms4.jiangjianghu == 0


# ---------------------------------------------------------------------------
# Rule 7 & 8: Scoring, Tongpao Anchor, Cap, & Analytical Expectation
# ---------------------------------------------------------------------------

def test_tongpao_anchor_and_cap_32():
    cfg = RuleConfig()
    # Seat 0 discards, seats 1 and 2 BOTH win (通炮)!
    # Rule 8.4: anchor is discarder (seat 0):
    #   1/5/9 -> seat 0 (discarder), 2/6 -> seat 1, 3/7 -> seat 2, 4/8 -> seat 3
    # Bird tiles: 1m (hits seat 0 -> both winners x2), 2p (hits seat 1 -> seat 1 x2 again)
    niao = [parse_tile("1m"), parse_tile("2p")]
    deltas = score_hu(
        winners=[1, 2],
        loser=0,
        base_scores={1: 4, 2: 4},
        niao_tiles=niao,
        config=cfg,
    )
    # Seat 1: 4 * 2^(1+1) = 16; Seat 2: 4 * 2^(0+1) = 8; Seat 0 pays -24
    assert np.allclose(deltas, [-24.0, 16.0, 8.0, 0.0])

    # Cap 32 test: base 12 * 2^2 = 48 -> capped at 32!
    deltas_cap = score_hu(
        winners=[1],
        loser=0,
        base_scores={1: 12},
        niao_tiles=[parse_tile("1m"), parse_tile("5p")],  # anchor=1, both hit seat 1 -> 2^2=4
        config=cfg,
    )
    assert np.allclose(deltas_cap, [-32.0, 32.0, 0.0, 0.0])


def test_expected_niao_reward_matches_monte_carlo():
    cfg_real = RuleConfig(expected_niao_reward=False)
    cfg_exp = RuleConfig(expected_niao_reward=True)

    exp_deltas = score_hu(winners=[0], loser=None, base_scores={0: 4}, niao_tiles=[], config=cfg_exp)
    assert abs(exp_deltas.sum()) < 1e-9

    rng = np.random.default_rng(42)
    samples = np.zeros((20000, 4), dtype=np.float64)
    for i in range(20000):
        ranks = rng.integers(0, 9, size=2)  # 0..8 -> 1m..9m
        samples[i] = score_hu(winners=[0], loser=None, base_scores={0: 4}, niao_tiles=ranks, config=cfg_real)
    mc_mean = samples.mean(axis=0)
    assert np.allclose(exp_deltas, mc_mean, rtol=0.03)


# ---------------------------------------------------------------------------
# End-to-End State Machine Tests for Key Changsha Rules
# ---------------------------------------------------------------------------

def test_state_machine_qiang_bu_vs_qiang_kong():
    cfg = RuleConfig(auto_claim_qishou=False)
    env = ChangshaMahjongEnv(cfg, seed=1)
    env.reset(dealer=0)

    # Set up controlled state:
    # Seat 0 has PENG(5p) + 5p in hand + tenpai hand (123m 456m 789s 2s -> waiting on 2s)
    # Seat 1 waits on 5p for Xiaohu (123p 456p 789m 22s 5p -> needs 5p to make 55p? Wait: make seat 1 wait 5p for 258 pair!)
    env.players[0].melds = [Meld(MeldType.PENG, (parse_tile("5p"),) * 3, 2)]
    env.players[0].hand = tiles_to_counts(parse_tiles("123m 456m 789s 2m 5p"))
    env.players[1].melds = []
    # Seat 1: 123m 456p 789s 123s + 5p (tenpai on 5p for 258 Xiaohu!)
    env.players[1].hand = tiles_to_counts(parse_tiles("123m 456p 789s 123s 5p"))
    env.players[2].hand = tiles_to_counts(parse_tiles("1134679m 134679p"))
    env.players[3].hand = tiles_to_counts(parse_tiles("1134679s 134679m"))
    env.phase = Phase.TURN_ACTION
    env.active_agent = 0
    env.current_player = 0

    # Case A: Seat 0 chooses 回头明补 (5p) -> Seat 1 robs -> Rule 4.1: Xiaohu = 1 point (NO Dahu!)
    mask = env.get_legal_actions_mask(0)
    assert mask[bu_action(parse_tile("5p"))]
    assert mask[kong_action(parse_tile("5p"))]

    # Copy state for Case B before mutating
    env_b = ChangshaMahjongEnv(cfg, seed=1)
    env_b.reset(dealer=0)
    env_b.players[0].melds = [Meld(MeldType.PENG, (parse_tile("5p"),) * 3, 2)]
    env_b.players[0].hand = tiles_to_counts(parse_tiles("123m 456m 789s 2m 5p"))
    env_b.players[1].hand = tiles_to_counts(parse_tiles("123m 456p 789s 123s 5p"))
    env_b.players[2].hand = tiles_to_counts(parse_tiles("1134679m 134679p"))
    env_b.players[3].hand = tiles_to_counts(parse_tiles("1134679s 134679m"))
    env_b.phase = Phase.TURN_ACTION
    env_b.active_agent = 0
    env_b.current_player = 0

    # Execute Case A: 回头明补
    nxt, _, done, _ = env.step(bu_action(parse_tile("5p")))
    assert not done and env.phase == Phase.QIANG_RESPONSE and nxt == 1
    _, _, done, _ = env.step(ACTION_HU)
    assert done
    assert env.win_details[1].is_xiaohu is True
    assert env.win_details[1].base_score == 1  # Rule 4.1: 抢补不升番!

    # Execute Case B: 回头明开杠 -> Rule 8.3: 抢杠胡大胡 = 4 points!
    nxt_b, _, done_b, _ = env_b.step(kong_action(parse_tile("5p")))
    assert not done_b and env_b.phase == Phase.QIANG_RESPONSE and nxt_b == 1
    _, _, done_b, _ = env_b.step(ACTION_HU)
    assert done_b
    assert env_b.win_details[1].is_dahu is True
    assert env_b.win_details[1].base_score == 4
    assert "抢杠胡" in env_b.win_details[1].dahu_names


def test_state_machine_xian_peng_hou_gang_and_guoshou_peng_and_chi_same():
    cfg = RuleConfig(auto_claim_qishou=False)
    env = ChangshaMahjongEnv(cfg, seed=2)
    env.reset(dealer=0)

    # Seat 1 holds 3x 3m! Seat 0 discards 3m -> Seat 1 can PENG (Rule 3.1 先碰后杠!)
    env.players[0].hand = tiles_to_counts(parse_tiles("3m 147p 258p 147s 258s 9m"))
    env.players[1].hand = tiles_to_counts(parse_tiles("333m 456p 789s 22m 1p 9p"))
    env.players[2].hand = tiles_to_counts(parse_tiles("147m 258m 147p 258p 9s"))
    env.players[3].hand = tiles_to_counts(parse_tiles("147s 258s 169m 169p 9p"))
    env.phase = Phase.TURN_ACTION
    env.active_agent = 0
    env.current_player = 0

    # Seat 0 discards 3m
    nxt, _, _, _ = env.step(discard_action(parse_tile("3m")))
    assert env.phase == Phase.CLAIM_RESPONSE and nxt == 1
    mask1 = env.get_legal_actions_mask(1)
    assert mask1[ACTION_PENG]  # Can choose PENG even with 3 in hand!
    assert mask1[bu_action(parse_tile("3m"))]

    # Seat 1 chooses PASS first -> test Rule 3.5 允许过手碰!
    env.step(ACTION_PASS)
    # Directly have Seat 2 discard 3m before Seat 1 draws/melds
    env.players[2].hand[parse_tile("3m")] += 1
    env.phase = Phase.TURN_ACTION
    env.active_agent = 2
    env.current_player = 2
    nxt2, _, _, _ = env.step(discard_action(parse_tile("3m")))
    assert env.phase == Phase.CLAIM_RESPONSE and nxt2 == 1
    assert env.get_legal_actions_mask(1)[ACTION_PENG]  # Rule 3.5: still allowed to PENG!

    # Seat 1 now PENGs 3m -> leaves 1 copy of 3m in hand!
    nxt3, _, _, _ = env.step(ACTION_PENG)
    assert nxt3 == 1 and env.phase == Phase.TURN_ACTION
    assert env.players[1].hand[parse_tile("3m")] == 1

    # Test Rule 3.6: Chi 2p using 3p+4p, then immediately allowed to discard 2p!
    env.players[0].hand = tiles_to_counts(parse_tiles("2p 147m 258m 147s 258s 9s"))
    env.players[1].melds = []
    env.players[1].hand = tiles_to_counts(parse_tiles("234p 147m 258m 147s 9s"))
    env.phase = Phase.TURN_ACTION
    env.active_agent = 0
    env.current_player = 0
    env.step(discard_action(parse_tile("2p")))
    assert env.active_agent == 1 and env.get_legal_actions_mask(1)[ACTION_CHI_LEFT]
    env.step(ACTION_CHI_LEFT)
    assert env.active_agent == 1 and env.phase == Phase.TURN_ACTION
    # Rule 3.6: immediately discarding 2p is legal!
    assert env.get_legal_actions_mask(1)[discard_action(parse_tile("2p"))]


def test_state_machine_haidi_tenpai_only_and_haidi_as_niao():
    cfg = RuleConfig(auto_claim_qishou=False)
    env = ChangshaMahjongEnv(cfg, seed=3)
    env.reset(dealer=0)

    # Set wall to exactly 1 tile: 8m (rank 8 -> hits seat (winner+3)%4 = prev player!)
    env.wall = PhysicalWall(tiles=[parse_tile("8m")])
    env.last_drawer = 0
    # Seat 1 is NOT tenpai -> MUST be skipped!
    env.players[1].hand = tiles_to_counts(parse_tiles("147m 258p 147s 258s 9m"))
    # Seat 2 IS tenpai waiting on 8m (123m 456p 789s 123s + 8m -> 海底捞月 exempt from 258!)
    env.players[2].hand = tiles_to_counts(parse_tiles("123m 456p 789s 123s 8m"))
    env.players[3].hand = tiles_to_counts(parse_tiles("147m 258p 147s 258s 9m"))

    env._advance_to_next_draw(from_seat=0)
    assert env.phase == Phase.HAIDI_ASK
    assert env.active_agent == 2  # Seat 1 was skipped because not tenpai!

    # Seat 2 takes Haidi (8m) -> wins 海底捞月 (base 4), niao = [8m, 8m] (Rule 6.3)!
    nxt, _, done, _ = env.step(ACTION_HAIDI_TAKE)
    assert not done and env.phase == Phase.HAIDI_SELF and nxt == 2
    _, deltas, done, _ = env.step(ACTION_HU)
    assert done
    assert env.niao_tiles == [parse_tile("8m"), parse_tile("8m")]
    # Anchor = winner (seat 2). Rank 8 -> offset (8-1)%4 = 3 -> seat (2+3)%4 = seat 1!
    # So seat 1 gets hit TWICE -> 4 * 2^2 = 16; seats 0 & 3 pay 4 each; seat 2 gets +24!
    assert np.allclose(deltas, [-4.0, -16.0, 24.0, -4.0])


def test_stress_random_games_and_throughput():
    """Run 1,000 full random games verifying zero crashes, zero deadlocks, zero-sum scores."""
    cfg = RuleConfig()
    env = ChangshaMahjongEnv(cfg, seed=12345)
    rng = np.random.default_rng(12345)

    n_games = 1000
    t0 = time.perf_counter()
    total_steps = 0
    win_games = 0
    kong_events = 0

    for g in range(n_games):
        env.reset(dealer=g % 4)
        steps = 0
        while not env.done:
            mask = env.get_legal_actions_mask()
            legal = np.flatnonzero(mask)
            assert len(legal) > 0, f"Deadlock in game {g}, phase {env.phase}"
            # Prefer HU / KONG / ZHONGTU_SIXI when available to thoroughly exercise complex branches
            if mask[ACTION_HU]:
                act = ACTION_HU
            elif mask[ACTION_ZHONGTU_SIXI]:
                act = ACTION_ZHONGTU_SIXI
            else:
                act = int(rng.choice(legal))
            env.step(act)
            steps += 1
            assert steps < 600, f"Infinite loop detected in game {g}"

        total_steps += steps
        if env.winners:
            win_games += 1
        kong_events += sum(1 for e in env.event_log if e["type"] == "kong_flip")
        # Strict zero-sum invariant
        assert abs(env.round_scores.sum()) < 1e-6, f"Non-zero-sum scores: {env.round_scores}"

    elapsed = time.perf_counter() - t0
    gps = n_games / elapsed
    sps = total_steps / elapsed
    print(f"\n[Stress Benchmark] {n_games} games in {elapsed:.2f}s ({gps:.1f} games/s, {sps:.0f} steps/s), "
          f"wins={win_games}, kong_flips={kong_events}")
    assert win_games > 0
