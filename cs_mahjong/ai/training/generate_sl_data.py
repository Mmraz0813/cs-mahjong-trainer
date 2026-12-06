"""Multiprocess Supervised Learning (SL) dataset generator with incremental chunk checkpointing.

Key reliability features for Colab CPU & Mac Mini M4:
- Incremental chunk saving (`--chunk-games 200`): saves each completed batch immediately
  to disk (`<stem>_part001.npz`, ...) and flushes live progress & ETA to stdout.
- Zero lost work on interrupt: rerunning the exact same command automatically skips
  already-saved part files and finishes remaining chunks before merging into `--out`.

Usage:
    python -m cs_mahjong.ai.training.generate_sl_data \
        --games 2000 --chunk-games 200 --workers 2 --mode human_bounded \
        --out data/sl_shard_001.npz
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
from typing import Dict, List, Tuple
import numpy as np

from ...engine.game_env import ChangshaMahjongEnv
from ...engine.rule_config import RuleConfig
from ...features.obs_encoder import BOARD_CHANNELS, SCALAR_DIM, ObservationEncoder
from ..heuristics.shanten_ev_agent import ShantenEVAgent


def _simulate_worker_batch(
    args: Tuple[int, int, str, bool, float, str | None]
) -> Dict[str, np.ndarray]:
    """Run `num_games` self-play rounds with ShantenEVAgent and collect non-trivial decisions."""
    num_games, seed, obs_mode, use_expected_niao, score_scale, rule_config_path = args
    cfg = RuleConfig.from_yaml(rule_config_path) if rule_config_path else RuleConfig()
    cfg.expected_niao_reward = use_expected_niao
    env = ChangshaMahjongEnv(cfg, seed=seed)
    encoder = ObservationEncoder(mode=obs_mode)
    agent = ShantenEVAgent()

    boards: List[np.ndarray] = []
    scalars_list: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    actions: List[int] = []
    returns: List[float] = []

    wins = 0
    draws = 0

    for g in range(num_games):
        env.reset(dealer=g % 4)
        ep_indices_by_seat: List[List[int]] = [[], [], [], []]

        while not env.done:
            seat = env.active_agent
            mask = env.get_legal_actions_mask(seat)
            legal = np.flatnonzero(mask)
            if len(legal) == 1:
                env.step(int(legal[0]))
                continue

            board, sc = encoder.encode(env, seat)
            act = agent.select_action(env, seat)

            idx = len(actions)
            boards.append(board.astype(np.float16))
            scalars_list.append(sc.astype(np.float32))
            masks.append(mask.astype(np.bool_))
            actions.append(int(act))
            returns.append(0.0)
            ep_indices_by_seat[seat].append(idx)

            env.step(act)

        final_scores = env.round_scores
        if env.winners:
            wins += 1
        else:
            draws += 1

        for s in range(4):
            val = float(final_scores[s] / score_scale)
            for idx in ep_indices_by_seat[s]:
                returns[idx] = val

    n = len(actions)
    if n == 0:
        return {
            "board": np.zeros((0, BOARD_CHANNELS, 3, 9), dtype=np.float16),
            "scalars": np.zeros((0, SCALAR_DIM), dtype=np.float32),
            "action_mask": np.zeros((0, 90), dtype=np.bool_),
            "action": np.zeros((0,), dtype=np.int16),
            "value_target": np.zeros((0,), dtype=np.float32),
            "meta_wins": np.array([wins], dtype=np.int64),
            "meta_draws": np.array([draws], dtype=np.int64),
        }

    return {
        "board": np.stack(boards, axis=0),
        "scalars": np.stack(scalars_list, axis=0),
        "action_mask": np.stack(masks, axis=0),
        "action": np.array(actions, dtype=np.int16),
        "value_target": np.array(returns, dtype=np.float32),
        "meta_wins": np.array([wins], dtype=np.int64),
        "meta_draws": np.array([draws], dtype=np.int64),
    }


def _merge_parts(parts: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    return {
        "board": np.concatenate([p["board"] for p in parts], axis=0),
        "scalars": np.concatenate([p["scalars"] for p in parts], axis=0),
        "action_mask": np.concatenate([p["action_mask"] for p in parts], axis=0),
        "action": np.concatenate([p["action"] for p in parts], axis=0),
        "value_target": np.concatenate([p["value_target"] for p in parts], axis=0),
        "meta_wins": np.array([sum(int(p["meta_wins"][0]) for p in parts)], dtype=np.int64),
        "meta_draws": np.array([sum(int(p["meta_draws"][0]) for p in parts)], dtype=np.int64),
    }


def generate_sl_dataset(
    num_games: int,
    out_path: str | Path,
    *,
    workers: int = 1,
    chunk_games: int = 200,
    seed: int = 2026,
    obs_mode: str = "human_bounded",
    use_expected_niao: bool = True,
    score_scale: float = 16.0,
    rule_config_path: str | Path | None = None,
    verbose: bool = True,
) -> Dict[str, int | float]:
    """Generate a compressed `.npz` supervised dataset shard with incremental chunk saving."""
    t0 = time.perf_counter()
    workers = max(1, int(workers))
    chunk_games = max(1, int(chunk_games))
    cfg_str = str(rule_config_path) if rule_config_path is not None else None

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    part_dir = out.parent / f".{out.stem}_parts"

    # Single-chunk fast path (for small test runs)
    if num_games <= chunk_games:
        per_worker = [num_games // workers] * workers
        for i in range(num_games % workers):
            per_worker[i] += 1
        tasks = [
            (cnt, seed + i * 10007, obs_mode, use_expected_niao, score_scale, cfg_str)
            for i, cnt in enumerate(per_worker)
            if cnt > 0
        ]
        if workers == 1 or len(tasks) == 1:
            parts = [_simulate_worker_batch(t) for t in tasks]
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                parts = list(ex.map(_simulate_worker_batch, tasks))
        merged = _merge_parts(parts)
        np.savez_compressed(
            out,
            board=merged["board"],
            scalars=merged["scalars"],
            action_mask=merged["action_mask"],
            action=merged["action"],
            value_target=merged["value_target"],
        )
        elapsed = time.perf_counter() - t0
        return {
            "games": num_games,
            "samples": int(len(merged["action"])),
            "wins": int(merged["meta_wins"][0]),
            "draws": int(merged["meta_draws"][0]),
            "elapsed_sec": elapsed,
            "games_per_sec": num_games / max(elapsed, 1e-6),
            "file_size_mb": out.stat().st_size / (1024 * 1024),
        }

    # Multi-chunk incremental path: save every `chunk_games` & resume cleanly if interrupted!
    part_dir.mkdir(parents=True, exist_ok=True)
    chunk_sizes: List[int] = []
    rem = num_games
    while rem > 0:
        c = min(chunk_games, rem)
        chunk_sizes.append(c)
        rem -= c

    total_chunks = len(chunk_sizes)
    part_files: List[Path] = []
    done_games = 0
    done_samples = 0
    new_games_run = 0
    t_work_start = time.perf_counter()

    # Reuse one ProcessPoolExecutor across chunks so workers compile Numba ONLY ONCE!
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for ci, c_games in enumerate(chunk_sizes, start=1):
            part_file = part_dir / f"part_{ci:03d}.npz"
            part_files.append(part_file)

            if part_file.exists():
                existing = np.load(part_file)
                n_s = int(len(existing["action"]))
                done_games += c_games
                done_samples += n_s
                if verbose:
                    print(
                        f"[SL Resume] Chunk {ci:02d}/{total_chunks:02d} already saved "
                        f"({done_games}/{num_games} games, samples={done_samples:,})",
                        flush=True,
                    )
                continue

            c_t0 = time.perf_counter()
            per_w = [c_games // workers] * workers
            for i in range(c_games % workers):
                per_w[i] += 1
            chunk_seed_base = seed + ci * 100003
            tasks = [
                (cnt, chunk_seed_base + i * 10007, obs_mode, use_expected_niao, score_scale, cfg_str)
                for i, cnt in enumerate(per_w)
                if cnt > 0
            ]

            if executor is None or len(tasks) == 1:
                parts = [_simulate_worker_batch(t) for t in tasks]
            else:
                parts = list(executor.map(_simulate_worker_batch, tasks))

            merged_c = _merge_parts(parts)
            np.savez_compressed(
                part_file,
                board=merged_c["board"],
                scalars=merged_c["scalars"],
                action_mask=merged_c["action_mask"],
                action=merged_c["action"],
                value_target=merged_c["value_target"],
                meta_wins=merged_c["meta_wins"],
                meta_draws=merged_c["meta_draws"],
            )

            c_dt = time.perf_counter() - c_t0
            done_games += c_games
            new_games_run += c_games
            done_samples += int(len(merged_c["action"]))
            avg_gps = new_games_run / max(time.perf_counter() - t_work_start, 1e-6)
            eta_s = (num_games - done_games) / max(avg_gps, 1e-6)
            if verbose:
                print(
                    f"[SL Progress] Chunk {ci:02d}/{total_chunks:02d} | "
                    f"{done_games}/{num_games} games ({100.0 * done_games / num_games:.0f}%) | "
                    f"samples={done_samples:,} | chunk={c_dt:.1f}s ({c_games / max(c_dt, 1e-6):.1f} g/s) | "
                    f"ETA={eta_s:.0f}s | saved {part_file.name}",
                    flush=True,
                )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    # Merge all saved part files into final target .npz
    if verbose:
        print(f"[SL Merge] Merging {len(part_files)} chunks -> {out} ...", flush=True)
    loaded_parts = []
    for pf in part_files:
        d = np.load(pf)
        loaded_parts.append({
            "board": d["board"],
            "scalars": d["scalars"],
            "action_mask": d["action_mask"],
            "action": d["action"],
            "value_target": d["value_target"],
            "meta_wins": d["meta_wins"],
            "meta_draws": d["meta_draws"],
        })
    final_merged = _merge_parts(loaded_parts)
    np.savez_compressed(
        out,
        board=final_merged["board"],
        scalars=final_merged["scalars"],
        action_mask=final_merged["action_mask"],
        action=final_merged["action"],
        value_target=final_merged["value_target"],
    )

    # Clean up temporary part files after verified final write
    for pf in part_files:
        pf.unlink(missing_ok=True)
    try:
        part_dir.rmdir()
    except OSError:
        pass

    elapsed = time.perf_counter() - t0
    return {
        "games": num_games,
        "samples": int(len(final_merged["action"])),
        "wins": int(final_merged["meta_wins"][0]),
        "draws": int(final_merged["meta_draws"][0]),
        "elapsed_sec": elapsed,
        "games_per_sec": num_games / max(elapsed, 1e-6),
        "file_size_mb": out.stat().st_size / (1024 * 1024),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Changsha Mahjong SL dataset via ShantenEVAgent")
    parser.add_argument("--games", type=int, default=2000, help="Number of self-play rounds to simulate")
    parser.add_argument("--chunk-games", type=int, default=200, help="Incremental save & progress batch size")
    parser.add_argument("--workers", type=int, default=2, help="Number of parallel CPU worker processes")
    parser.add_argument("--seed", type=int, default=2026, help="Base random seed")
    parser.add_argument("--mode", type=str, default="human_bounded", choices=["human_bounded", "full_history"])
    parser.add_argument("--rule-config", type=str, default=None, help="Optional YAML rule config path")
    parser.add_argument("--no-expected-niao", action="store_true", help="Disable expected-niao variance reduction")
    parser.add_argument("--out", type=str, default="data/sl_shard_001.npz", help="Output .npz path")
    args = parser.parse_args()

    stats = generate_sl_dataset(
        num_games=args.games,
        out_path=args.out,
        workers=args.workers,
        chunk_games=args.chunk_games,
        seed=args.seed,
        obs_mode=args.mode,
        use_expected_niao=not args.no_expected_niao,
        rule_config_path=args.rule_config,
    )
    print(
        f"[SL Data] games={stats['games']} (wins={stats['wins']}, draws={stats['draws']}), "
        f"samples={stats['samples']:,}, time={stats['elapsed_sec']:.1f}s "
        f"({stats['games_per_sec']:.1f} games/s), size={stats['file_size_mb']:.2f} MB -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
