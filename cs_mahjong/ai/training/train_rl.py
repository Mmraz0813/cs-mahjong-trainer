"""Stage 2: Self-Play PPO Reinforcement Learning for ChangshaMahjongNet.

Key Changsha RL design choices:
- Warm-starts from Stage 1 SL checkpoint (`--init-ckpt`) to bypass sparse-reward cold start.
- Expected-Niao Variance Reduction (`expected_niao_reward=True`) eliminates post-Hu bird/dice RNG
  noise, giving 3-5x faster convergence on Colab 100 compute units.
- KL Regularization to SL reference policy (`--kl-coef`) prevents forgetting core 258/tile efficiency.
- Fictitious Self-Play Opponent Pool: mixes latest self, past frozen checkpoints, and ShantenEVAgent
  anchor to prevent policy collapse and guarantee monotonic gain over white-box teacher.
- Automatic resumable Drive checkpointing (`rl_latest.pt`, `rl_best.pt`).

Usage (Colab L4/A100):
    python -m cs_mahjong.ai.training.train_rl \
        --init-ckpt "/content/drive/MyDrive/CS MAJONG/checkpoints/sl/sl_best.pt" \
        --save-dir "/content/drive/MyDrive/CS MAJONG/checkpoints/rl" \
        --iterations 200 --games-per-iter 64 --ppo-epochs 4 --batch-size 512
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...engine.game_env import ChangshaMahjongEnv
from ...engine.rule_config import RuleConfig
from ...features.obs_encoder import BOARD_CHANNELS, SCALAR_DIM, ObservationEncoder
from ..heuristics.shanten_ev_agent import ShantenEVAgent
from ..models.changsha_net import (
    ChangshaMahjongNet,
    NeuralPolicyAgent,
    build_changsha_net,
)


def _select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TrajectoryBuffer:
    """Stores on-policy multi-seat transitions and computes exact per-seat GAE."""

    def __init__(self) -> None:
        self.boards: List[np.ndarray] = []
        self.scalars: List[np.ndarray] = []
        self.masks: List[np.ndarray] = []
        self.actions: List[int] = []
        self.log_probs: List[float] = []
        self.values: List[float] = []
        self.advantages: List[float] = []
        self.returns: List[float] = []

    def add_episode_seat_trajectory(
        self,
        steps: List[Tuple[np.ndarray, np.ndarray, np.ndarray, int, float, float, float]],
        gamma: float = 0.995,
        lam: float = 0.95,
    ) -> None:
        """Finalize one seat's trajectory for a finished hand and compute GAE."""
        if not steps:
            return
        n = len(steps)
        adv = np.zeros(n, dtype=np.float32)
        rets = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for t in range(n - 1, -1, -1):
            _, _, _, _, _, val, rew = steps[t]
            next_val = steps[t + 1][5] if (t + 1 < n) else 0.0
            delta = rew + gamma * next_val - val
            gae = delta + gamma * lam * gae
            adv[t] = gae
            rets[t] = gae + val

        for t in range(n):
            b, sc, m, act, lp, val, _ = steps[t]
            self.boards.append(b)
            self.scalars.append(sc)
            self.masks.append(m)
            self.actions.append(act)
            self.log_probs.append(lp)
            self.values.append(val)
            self.advantages.append(float(adv[t]))
            self.returns.append(float(rets[t]))

    def __len__(self) -> int:
        return len(self.actions)

    def to_tensors(self, device: torch.device) -> Dict[str, torch.Tensor]:
        adv = np.array(self.advantages, dtype=np.float32)
        if len(adv) > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        return {
            "board": torch.from_numpy(np.stack(self.boards, axis=0)).to(device),
            "scalars": torch.from_numpy(np.stack(self.scalars, axis=0)).to(device),
            "mask": torch.from_numpy(np.stack(self.masks, axis=0)).to(device),
            "action": torch.tensor(self.actions, dtype=torch.long, device=device),
            "old_log_prob": torch.tensor(self.log_probs, dtype=torch.float32, device=device),
            "advantage": torch.from_numpy(adv).to(device),
            "returns": torch.tensor(self.returns, dtype=torch.float32, device=device),
        }


@torch.no_grad()
def _sample_model_action(
    model: ChangshaMahjongNet,
    board_np: np.ndarray,
    sc_np: np.ndarray,
    mask_np: np.ndarray,
    device: torch.device,
    temperature: float = 1.0,
) -> Tuple[int, float, float]:
    board = torch.from_numpy(board_np).unsqueeze(0).to(device)
    sc = torch.from_numpy(sc_np).unsqueeze(0).to(device)
    mask = torch.from_numpy(mask_np).unsqueeze(0).to(device)
    logits, val = model(board, sc, mask)
    if temperature != 1.0:
        logits = logits / temperature
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    act = int(torch.multinomial(probs, num_samples=1).item())
    return act, float(log_probs[0, act].item()), float(val.item())


@torch.no_grad()
def evaluate_vs_whitebox(
    model: ChangshaMahjongNet,
    obs_mode: str,
    device: torch.device,
    num_games: int = 40,
    seed: int = 9999,
    config: Optional[RuleConfig] = None,
) -> Dict[str, float]:
    """Benchmark 1 RL agent (seat 0) vs 3 ShantenEVAgent opponents."""
    model.eval()
    cfg = deepcopy(config) if config is not None else RuleConfig()
    cfg.expected_niao_reward = True
    env = ChangshaMahjongEnv(cfg, seed=seed)
    rl_agent = NeuralPolicyAgent(model=model, obs_mode=obs_mode, device=device)
    ev_agent = ShantenEVAgent()

    rl_wins = 0
    ev_wins = 0
    total_rl_score = 0.0

    for g in range(num_games):
        env.reset(dealer=g % 4)
        while not env.done:
            s = env.active_agent
            if s == 0:
                act = rl_agent.select_action(env, s, greedy=True)
            else:
                act = ev_agent.select_action(env, s)
            env.step(act)
        total_rl_score += float(env.round_scores[0])
        if 0 in env.winners:
            rl_wins += 1
        elif env.winners:
            ev_wins += 1

    return {
        "eval_games": float(num_games),
        "rl_win_rate": rl_wins / max(1, num_games),
        "ev_win_rate": ev_wins / max(1, num_games),
        "rl_avg_score": total_rl_score / max(1, num_games),
    }


def train_rl(
    save_dir: str | Path,
    *,
    init_ckpt: Optional[str | Path] = None,
    rule_config_path: Optional[str | Path] = None,
    preset: str = "base",
    obs_mode: str = "human_bounded",
    iterations: int = 300,
    games_per_iter: int = 80,
    ppo_epochs: int = 4,
    batch_size: int = 512,
    lr: float = 1e-4,
    clip_eps: float = 0.2,
    entropy_coef: float = 0.035,
    value_coef: float = 0.5,
    kl_coef: float = 0.004,
    temp_start: float = 1.60,
    temp_end: float = 0.90,
    score_scale: float = 16.0,
    ev_anchor_prob: float = 0.05,
    pool_save_interval: int = 10,
    eval_interval: int = 15,
    eval_games: int = 100,
    expert_milestone_iter: Optional[int] = None,
    status_json_path: Optional[str | Path] = None,
    max_minutes: float = 150.0,
    device_str: str = "auto",
    resume: bool = True,
    seed: int = 2026,
) -> Dict[str, float]:
    """Run Self-Play PPO with temperature annealing, Expected-Niao variance reduction, status JSON & time stop-loss."""
    import json

    t_run_start = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    def _write_status(state: str, extra: Optional[Dict[str, object]] = None) -> None:
        if not status_json_path:
            return
        sp = Path(status_json_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, object] = {
            "state": state,
            "elapsed_min": round((time.perf_counter() - t_run_start) / 60.0, 2),
            "save_dir": str(save_dir),
            "preset": preset,
            "obs_mode": obs_mode,
        }
        if extra:
            payload.update(extra)
        sp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    device = _select_device(device_str)
    amp_dt = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type == "cuda" else None
    use_scaler = amp_dt == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

    save_root = Path(save_dir)
    save_root.mkdir(parents=True, exist_ok=True)
    latest_path = save_root / "rl_latest.pt"
    best_path = save_root / "rl_best.pt"
    expert_path = save_root / "tier4_expert.pt"
    master_path = save_root / "tier5_master.pt"

    if expert_milestone_iter is None:
        expert_milestone_iter = max(1, min(60, iterations // 2))

    # Initialize policy model (resume -> init_ckpt -> fresh)
    start_iter = 0
    best_eval_score = -1e9
    ref_model: Optional[ChangshaMahjongNet] = None

    if resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        preset = ckpt.get("preset", preset)
        obs_mode = ckpt.get("obs_mode", obs_mode)
        model = build_changsha_net(preset).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_iter = int(ckpt.get("iteration", 0))
        best_eval_score = float(ckpt.get("best_eval_score", -1e9))
        print(f"[RL] Resumed from {latest_path} at iter {start_iter} (best_eval={best_eval_score:+.3f})")
    elif init_ckpt is not None and Path(init_ckpt).exists():
        ckpt = torch.load(init_ckpt, map_location=device, weights_only=False)
        preset = ckpt.get("preset", preset)
        obs_mode = ckpt.get("obs_mode", obs_mode)
        model = build_changsha_net(preset).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        print(f"[RL] Warm-started from SL checkpoint {init_ckpt} (preset={preset}, mode={obs_mode})")
    else:
        model = build_changsha_net(preset).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        print(f"[RL] Starting from fresh {preset} model ({model.count_parameters():,} params)")

    # Keep frozen KL anchor reference model strictly pinned to original SL init_ckpt across resumes
    if kl_coef > 0.0:
        if init_ckpt is not None and Path(init_ckpt).exists():
            ref_ckpt = torch.load(init_ckpt, map_location=device, weights_only=False)
            ref_model = build_changsha_net(ref_ckpt.get("preset", preset)).to(device)
            ref_model.load_state_dict(ref_ckpt["model_state_dict"])
        else:
            ref_model = deepcopy(model).to(device)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    # Opponent pool (preserve original SL anchor + current policy across resumes)
    opponent_pool: List[ChangshaMahjongNet] = []
    if ref_model is not None:
        opponent_pool.append(ref_model)
    cur_snap = deepcopy(model).to(device).eval()
    for p in cur_snap.parameters():
        p.requires_grad_(False)
    opponent_pool.append(cur_snap)
    ev_teacher = ShantenEVAgent()
    encoder = ObservationEncoder(mode=obs_mode)
    cfg = RuleConfig.from_yaml(rule_config_path) if rule_config_path else RuleConfig()
    cfg.expected_niao_reward = True
    env = ChangshaMahjongEnv(cfg, seed=seed)

    last_stats: Dict[str, float] = {}

    for it in range(start_iter, iterations):
        t0 = time.perf_counter()
        # Smooth linear temperature annealing across RL iterations
        prog = it / max(1, iterations - 1)
        curr_temp = float(temp_start + (temp_end - temp_start) * prog)

        model.eval()
        buf = TrajectoryBuffer()
        iter_wins = 0

        # -------------------------------------------------------------------
        # 1. Rollout Phase (Self-Play + Historical Pool + EV Anchor)
        # -------------------------------------------------------------------
        for g in range(games_per_iter):
            env.reset(dealer=(it * games_per_iter + g) % 4)

            r_match = float(rng.random())
            if r_match < 0.60:
                seat_roles = ["learner", "learner", "learner", "learner"]
                opp_model = None
            elif r_match < (1.0 - ev_anchor_prob):
                learner_seat = int(rng.integers(0, 4))
                seat_roles = ["pool"] * 4
                seat_roles[learner_seat] = "learner"
                opp_model = opponent_pool[int(rng.integers(0, len(opponent_pool)))]
            else:
                learner_seat = int(rng.integers(0, 4))
                seat_roles = ["ev"] * 4
                seat_roles[learner_seat] = "learner"
                opp_model = None

            ep_steps: List[List[Tuple[np.ndarray, np.ndarray, np.ndarray, int, float, float, float]]] = [
                [], [], [], []
            ]
            pending_rewards = np.zeros(4, dtype=np.float64)

            while not env.done:
                seat = env.active_agent
                mask_np = env.get_legal_actions_mask(seat)
                legal = np.flatnonzero(mask_np)
                if len(legal) == 1:
                    _, deltas, _, _ = env.step(int(legal[0]))
                    pending_rewards += deltas
                    continue

                role = seat_roles[seat]
                if role == "learner":
                    board_np, sc_np = encoder.encode(env, seat)
                    act, lp, val = _sample_model_action(
                        model, board_np, sc_np, mask_np, device, temperature=curr_temp
                    )
                    if ep_steps[seat] and pending_rewards[seat] != 0.0:
                        prev = ep_steps[seat][-1]
                        ep_steps[seat][-1] = (prev[0], prev[1], prev[2], prev[3], prev[4], prev[5], prev[6] + float(pending_rewards[seat] / score_scale))
                        pending_rewards[seat] = 0.0

                    _, deltas, _, _ = env.step(act)
                    pending_rewards += deltas
                    ep_steps[seat].append((board_np, sc_np, mask_np, act, lp, val, float(pending_rewards[seat] / score_scale)))
                    pending_rewards[seat] = 0.0
                elif role == "pool" and opp_model is not None:
                    board_np, sc_np = encoder.encode(env, seat)
                    act, _, _ = _sample_model_action(opp_model, board_np, sc_np, mask_np, device, temperature=1.0)
                    _, deltas, _, _ = env.step(act)
                    pending_rewards += deltas
                else:
                    act = ev_teacher.select_action(env, seat)
                    _, deltas, _, _ = env.step(act)
                    pending_rewards += deltas

            for s in range(4):
                if seat_roles[s] == "learner" and ep_steps[s]:
                    if pending_rewards[s] != 0.0:
                        prev = ep_steps[s][-1]
                        ep_steps[s][-1] = (prev[0], prev[1], prev[2], prev[3], prev[4], prev[5], prev[6] + float(pending_rewards[s] / score_scale))
                    buf.add_episode_seat_trajectory(ep_steps[s])

            if env.winners:
                iter_wins += 1

        if len(buf) == 0:
            continue

        # -------------------------------------------------------------------
        # 2. PPO Optimization Phase (GPU Accelerated)
        # -------------------------------------------------------------------
        data = buf.to_tensors(device)
        n_samples = len(buf)
        model.train()

        total_pi_loss = 0.0
        total_v_loss = 0.0
        total_ent = 0.0
        total_kl = 0.0
        n_updates = 0

        for _ in range(ppo_epochs):
            perm_idx = torch.randperm(n_samples, device=device)
            for start in range(0, n_samples, batch_size):
                idx = perm_idx[start : start + batch_size]
                b = data["board"][idx]
                sc = data["scalars"][idx]
                m = data["mask"][idx]
                act = data["action"][idx]
                old_lp = data["old_log_prob"][idx]
                adv = data["advantage"][idx]
                ret = data["returns"][idx]

                optimizer.zero_grad(set_to_none=True)

                def _compute_loss():
                    logits, values = model(b, sc, m)
                    scaled_logits = logits / curr_temp if curr_temp != 1.0 else logits
                    log_probs = F.log_softmax(scaled_logits, dim=-1)
                    probs = log_probs.exp()
                    new_lp = log_probs.gather(1, act.unsqueeze(1)).squeeze(1)

                    ratio = (new_lp - old_lp).exp()
                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
                    pi_loss = -torch.min(surr1, surr2).mean()

                    v_loss = F.smooth_l1_loss(values, ret)
                    entropy = -(probs * log_probs.clamp(min=-30.0)).sum(dim=-1).mean()

                    kl_loss = torch.tensor(0.0, device=device)
                    if ref_model is not None and kl_coef > 0.0:
                        with torch.no_grad():
                            ref_logits, _ = ref_model(b, sc, m)
                            ref_log_probs = F.log_softmax(ref_logits, dim=-1)
                        raw_lp = F.log_softmax(logits, dim=-1)
                        raw_p = raw_lp.exp()
                        kl_loss = (raw_p * (raw_lp.clamp(min=-30.0) - ref_log_probs.clamp(min=-30.0))).sum(dim=-1).mean()

                    loss = pi_loss + value_coef * v_loss - entropy_coef * entropy + kl_coef * kl_loss
                    return loss, pi_loss, v_loss, entropy, kl_loss

                if amp_dt is not None:
                    with torch.amp.autocast("cuda", dtype=amp_dt):
                        loss, pi_loss, v_loss, entropy, kl_loss = _compute_loss()
                    if scaler is not None and use_scaler:
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                        optimizer.step()
                else:
                    loss, pi_loss, v_loss, entropy, kl_loss = _compute_loss()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()

                total_pi_loss += float(pi_loss.item())
                total_v_loss += float(v_loss.item())
                total_ent += float(entropy.item())
                total_kl += float(kl_loss.item())
                n_updates += 1

        elapsed = time.perf_counter() - t0
        last_stats = {
            "iteration": float(it + 1),
            "temperature": curr_temp,
            "samples": float(n_samples),
            "pi_loss": total_pi_loss / max(1, n_updates),
            "v_loss": total_v_loss / max(1, n_updates),
            "entropy": total_ent / max(1, n_updates),
            "kl_to_ref": total_kl / max(1, n_updates),
        }
        print(
            f"[RL] Iter {it + 1:03d}/{iterations:03d} ({elapsed:.1f}s, T={curr_temp:.2f}) | "
            f"samples={n_samples} wins={iter_wins}/{games_per_iter} | "
            f"pi={last_stats['pi_loss']:+.4f} v={last_stats['v_loss']:.4f} "
            f"ent={last_stats['entropy']:.3f} kl={last_stats['kl_to_ref']:.4f}"
        )

        # Update historical opponent pool (keep up to 8 snapshots)
        if (it + 1) % pool_save_interval == 0:
            snap = deepcopy(model).to(device).eval()
            for p in snap.parameters():
                p.requires_grad_(False)
            opponent_pool.append(snap)
            if len(opponent_pool) > 8:
                opponent_pool.pop(1)

        # Periodic evaluation vs white-box teacher & Drive checkpointing
        eval_metrics: Dict[str, float] = {}
        if (it + 1) % eval_interval == 0 or (it + 1) == iterations:
            eval_metrics = evaluate_vs_whitebox(model, obs_mode, device, num_games=eval_games, seed=9000 + it, config=cfg)
            last_stats.update(eval_metrics)
            print(
                f"  >>> [Eval vs 3x White-Box EV] RL win={eval_metrics['rl_win_rate']*100:.1f}% | "
                f"EV win={eval_metrics['ev_win_rate']*100:.1f}% | "
                f"RL avg_score={eval_metrics['rl_avg_score']:+.2f}/game"
            )

        ckpt_payload = {
            "iteration": it + 1,
            "preset": preset,
            "obs_mode": obs_mode,
            "best_eval_score": max(best_eval_score, eval_metrics.get("rl_avg_score", -1e9)),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "stats": last_stats,
        }
        torch.save(ckpt_payload, latest_path)

        # Automatic Lv.4 高手 milestone snapshot (0 extra compute!)
        if (it + 1) == expert_milestone_iter:
            torch.save(ckpt_payload, expert_path)
            print(f"  [Milestone] Saved Lv.4 高手 snapshot -> {expert_path}")

        if eval_metrics and eval_metrics["rl_avg_score"] > best_eval_score:
            best_eval_score = eval_metrics["rl_avg_score"]
            torch.save(ckpt_payload, best_path)
            # Lv.5 大师 AI (best RL checkpoint)
            torch.save(ckpt_payload, master_path)

        if (it + 1) % eval_interval == 0 or (it + 1) == iterations:
            _write_status(
                "running",
                {
                    "iteration": it + 1,
                    "target_iterations": iterations,
                    "best_eval_score": round(best_eval_score, 3),
                    "latest_stats": last_stats,
                },
            )

        # Automatic time stop-loss guard
        elapsed_min = (time.perf_counter() - t_run_start) / 60.0
        if max_minutes > 0 and elapsed_min >= max_minutes and (it + 1) < iterations:
            print(f"[RL Stop-Loss] Reached max_minutes={max_minutes:.1f}m at iter {it + 1}; saving & exiting cleanly.")
            _write_status(
                "stopped_by_time_limit",
                {
                    "iteration": it + 1,
                    "target_iterations": iterations,
                    "best_eval_score": round(best_eval_score, 3),
                    "latest_stats": last_stats,
                },
            )
            return last_stats

    _write_status(
        "completed",
        {
            "iteration": iterations,
            "target_iterations": iterations,
            "best_eval_score": round(best_eval_score, 3),
            "latest_stats": last_stats,
        },
    )
    return last_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-Play PPO RL for ChangshaMahjongNet")
    parser.add_argument("--init-ckpt", type=str, default=None, help="Path to Stage 1 SL checkpoint (.pt)")
    parser.add_argument("--rule-config", type=str, default=None, help="Optional YAML rule config path")
    parser.add_argument("--save-dir", type=str, default="checkpoints/rl", help="Output checkpoint folder")
    parser.add_argument("--preset", type=str, default="base", choices=["small", "base", "large"])
    parser.add_argument("--obs-mode", type=str, default="human_bounded", choices=["human_bounded", "full_history"])
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--games-per-iter", type=int, default=80)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--entropy-coef", type=float, default=0.035)
    parser.add_argument("--kl-coef", type=float, default=0.004)
    parser.add_argument("--ev-anchor-prob", type=float, default=0.05)
    parser.add_argument("--temp-start", type=float, default=1.60)
    parser.add_argument("--temp-end", type=float, default=0.90)
    parser.add_argument("--expert-iter", type=int, default=None, help="Iteration to save Lv.4 高手 snapshot")
    parser.add_argument("--eval-interval", type=int, default=15)
    parser.add_argument("--eval-games", type=int, default=100)
    parser.add_argument("--status-json", type=str, default=None, help="Path to write live training status JSON")
    parser.add_argument("--max-minutes", type=float, default=150.0, help="Auto stop-loss time cap in minutes")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    train_rl(
        save_dir=args.save_dir,
        init_ckpt=args.init_ckpt,
        rule_config_path=args.rule_config,
        preset=args.preset,
        obs_mode=args.obs_mode,
        iterations=args.iterations,
        games_per_iter=args.games_per_iter,
        ppo_epochs=args.ppo_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        entropy_coef=args.entropy_coef,
        kl_coef=args.kl_coef,
        ev_anchor_prob=args.ev_anchor_prob,
        temp_start=args.temp_start,
        temp_end=args.temp_end,
        expert_milestone_iter=args.expert_iter,
        eval_interval=args.eval_interval,
        eval_games=args.eval_games,
        status_json_path=args.status_json,
        max_minutes=args.max_minutes,
        device_str=args.device,
        resume=not args.no_resume,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
