"""Phase 2 tests: White-box EV agent, human-bounded observation encoder, and SL data pipeline."""

from __future__ import annotations

import time
from pathlib import Path
import numpy as np

from cs_mahjong.ai.heuristics import ShantenEVAgent
from cs_mahjong.ai.training.generate_sl_data import generate_sl_dataset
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
    ACTION_DISCARD_BASE,
    ACTION_HU,
    discard_action,
)
from cs_mahjong.features import BOARD_CHANNELS, SCALAR_DIM, ObservationEncoder


def test_obs_encoder_shapes_and_zero_information_leakage():
    cfg = RuleConfig(auto_claim_qishou=False)
    env = ChangshaMahjongEnv(cfg, seed=101)
    env.reset(dealer=0)

    # Play a few steps so discards exist
    for _ in range(8):
        if env.done:
            break
        mask = env.get_legal_actions_mask()
        act = int(np.flatnonzero(mask)[0])
        env.step(act)

    seat = env.active_agent
    enc_hb = ObservationEncoder(mode="human_bounded")
    enc_fh = ObservationEncoder(mode="full_history")

    board1, sc1 = enc_hb.encode(env, seat)
    board_fh, sc_fh = enc_fh.encode(env, seat)

    assert board1.shape == (BOARD_CHANNELS, 3, 9)
    assert sc1.shape == (SCALAR_DIM,)
    assert board_fh.shape == (BOARD_CHANNELS, 3, 9)
    assert sc_fh.shape == (SCALAR_DIM,)
    assert np.isfinite(board1).all() and np.isfinite(sc1).all()

    # Mutate ALL hidden opponent hands AND unseen wall tiles (keeping wall length identical)
    for other in range(4):
        if other == seat:
            continue
        env.players[other].hand = tiles_to_counts(parse_tiles("1112223334445m"))
    rem = env.wall.remaining
    env.wall = PhysicalWall(tiles=[0] * rem)

    board2, sc2 = enc_hb.encode(env, seat)
    # Must be BIT-FOR-BIT identical (ZERO hidden information leakage!)
    assert np.array_equal(board1, board2)
    assert np.array_equal(sc1, sc2)


def test_obs_encoder_human_bounded_memory_window():
    cfg = RuleConfig(auto_claim_qishou=False)
    env = ChangshaMahjongEnv(cfg, seed=102)
    env.reset(dealer=0)

    # Opponent seat 1 has 8 discards: first 3 are [1m, 2m, 3m], middle [4m, 5m], last 3 are [7p, 8p, 9p]
    env.players[1].discards = parse_tiles("1m 2m 3m 4m 5m 7p 8p 9p")
    enc = ObservationEncoder(mode="human_bounded")
    board, _ = enc.encode(env, seat=0)

    # Relative seat 1 memory window is channels 28..31:
    # 28: early 3 discards (1m, 2m, 3m); 29: t-1 (9p); 30: t-2 (8p); 31: t-3 (7p)
    flat = board.reshape(BOARD_CHANNELS, 27)
    assert flat[28, parse_tile("1m")] > 0 and flat[28, parse_tile("3m")] > 0
    assert flat[28, parse_tile("4m")] == 0  # Middle discard NOT in early window
    assert flat[29, parse_tile("9p")] == 1.0
    assert flat[30, parse_tile("8p")] == 1.0
    assert flat[31, parse_tile("7p")] == 1.0
    # Bag of discards (channel 25 for rel=1) still records middle discards!
    assert flat[25, parse_tile("4m")] > 0 and flat[25, parse_tile("5m")] > 0


def test_whitebox_ev_changsha_heqie_puzzles():
    cfg = RuleConfig(auto_claim_qishou=False)
    env = ChangshaMahjongEnv(cfg, seed=200)
    env.reset(dealer=0)
    agent = ShantenEVAgent()

    # Puzzle 1: Keep sole 258 pair (55p) and discard isolated junk (9s) to reach 258 tenpai!
    # Hand (14 tiles): 123m 456m 789p 55p 23s 9s -> discarding 9s reaches tenpai (waits 1s/4s)!
    env.players[0].melds = []
    env.players[0].hand = tiles_to_counts(parse_tiles("123m 456m 789p 55p 23s 9s"))
    env.phase = Phase.TURN_ACTION
    env.active_agent = 0
    env.current_player = 0
    diags1 = agent.analyze_legal_actions(env, 0)
    assert diags1[0].action == discard_action(parse_tile("9s"))
    assert diags1[0].best_shanten == 0
    assert diags1[0].ukeire == 8  # 4x 1s + 4x 4s live!

    # Puzzle 2: 将将胡! Hand has 13x 258 tiles + 1x non-258 tile (9s) -> MUST discard 9s to reach 将将胡 tenpai!
    env.players[0].hand = tiles_to_counts(parse_tiles("258m 258p 258s 25m 8p 2s 9s"))
    diags2 = agent.analyze_legal_actions(env, 0)
    assert diags2[0].action == discard_action(parse_tile("9s"))
    assert diags2[0].best_path == "将将胡"
    assert diags2[0].best_shanten == 0

    # Puzzle 3: Defensive reading against opponent obvious 清一色 (3 wan melds!)
    # Seat 0 holds 123p 456p 789s 55s 23s + 1m (dangerous wan!) vs 1s (Wait: make 1m and 9s equally useless)
    # Hand: 123p 456p 789s 55p 34p + 4m (dangerous live wan) vs 9s (safe non-wan) -> actually use 2 useless junk tiles:
    # 123p 456p 55p 23s 67s + 4m + 9s (both 1-shanten discards, 4m is live wan into opponent's 3-meld wan 清一色!)
    env.players[0].hand = tiles_to_counts(parse_tiles("123p 456p 55p 23s 67s 4m 9s"))
    env.players[1].melds = [
        Meld(MeldType.PENG, (parse_tile("1m"),) * 3, 2),
        Meld(MeldType.CHI, (parse_tile("2m"), parse_tile("3m"), parse_tile("4m")), 0),
        Meld(MeldType.PENG, (parse_tile("7m"),) * 3, 3),
    ]
    env.players[1].discards = parse_tiles("9s 1p 9p 8s 7s")
    env.wall = PhysicalWall(tiles=[0] * 14)  # Late game!
    diags3 = agent.analyze_legal_actions(env, 0)
    ev_4m = next(d for d in diags3 if d.action == discard_action(parse_tile("4m")))
    ev_9s = next(d for d in diags3 if d.action == discard_action(parse_tile("9s")))
    assert ev_4m.danger_cost > ev_9s.danger_cost * 3.0


def test_whitebox_ev_beats_random_opponents():
    """Head-to-head benchmark: 1 ShantenEVAgent (seat 0) vs 3 random players over 60 rounds."""
    cfg = RuleConfig(expected_niao_reward=True)
    env = ChangshaMahjongEnv(cfg, seed=777)
    rng = np.random.default_rng(777)
    ev_agent = ShantenEVAgent()

    n_games = 60
    ev_wins = 0
    rand_wins = 0
    total_scores = np.zeros(4, dtype=np.float64)

    t0 = time.perf_counter()
    for g in range(n_games):
        env.reset(dealer=g % 4)
        while not env.done:
            seat = env.active_agent
            if seat == 0:
                act = ev_agent.select_action(env, seat)
            else:
                mask = env.get_legal_actions_mask(seat)
                if mask[ACTION_HU]:
                    act = ACTION_HU
                else:
                    act = int(rng.choice(np.flatnonzero(mask)))
            env.step(act)

        total_scores += env.round_scores
        if 0 in env.winners:
            ev_wins += 1
        elif env.winners:
            rand_wins += 1

    elapsed = time.perf_counter() - t0
    avg_ev_score = total_scores[0] / n_games
    print(
        f"\n[EV vs 3 Random] {n_games} games in {elapsed:.2f}s | "
        f"EV wins={ev_wins}, 3xRandom wins={rand_wins} | "
        f"EV avg score={avg_ev_score:+.2f}/game | scores={np.round(total_scores, 1)}"
    )
    assert ev_wins > rand_wins
    assert avg_ev_score > 0.0


def test_sl_data_generator_end_to_end(tmp_path: Path):
    out_file = tmp_path / "sl_test_shard.npz"
    stats = generate_sl_dataset(
        num_games=12,
        out_path=out_file,
        workers=2,
        chunk_games=5,
        seed=99,
        obs_mode="human_bounded",
        use_expected_niao=True,
    )
    assert out_file.exists()
    assert not (tmp_path / ".sl_test_shard_parts").exists()  # Cleaned up after merge!
    assert stats["samples"] > 100

    data = np.load(out_file)
    board = data["board"]
    scalars = data["scalars"]
    action_mask = data["action_mask"]
    action = data["action"]
    value_target = data["value_target"]

    n = len(action)
    assert board.shape == (n, BOARD_CHANNELS, 3, 9)
    assert scalars.shape == (n, SCALAR_DIM)
    assert action_mask.shape == (n, 90)
    assert value_target.shape == (n,)
    # Every recorded teacher action MUST be strictly legal under its own action_mask!
    assert all(bool(action_mask[i, int(action[i])]) for i in range(n))
    assert np.isfinite(value_target).all()
