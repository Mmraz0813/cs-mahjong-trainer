"""Phase 3 tests: ChangshaMahjongNet, 6x suit symmetry, SL pretraining, and PPO RL smoke test."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from cs_mahjong.ai.models import (
    ChangshaMahjongNet,
    NeuralPolicyAgent,
    apply_suit_permutation_batch,
    build_changsha_net,
)
from cs_mahjong.ai.training.generate_sl_data import generate_sl_dataset
from cs_mahjong.ai.training.train_rl import train_rl
from cs_mahjong.ai.training.train_sl import train_sl
from cs_mahjong.engine import ChangshaMahjongEnv, RuleConfig
from cs_mahjong.engine.actions import NUM_ACTIONS
from cs_mahjong.features import BOARD_CHANNELS, SCALAR_DIM


def test_changsha_net_presets_and_masked_forward():
    for preset in ("small", "base", "large"):
        net = build_changsha_net(preset)
        n_params = net.count_parameters()
        print(f"\n[Model] preset={preset:<5} params={n_params:,}")
        assert n_params > 100_000

    net = build_changsha_net("small")
    bs = 4
    board = torch.randn(bs, BOARD_CHANNELS, 3, 9)
    scalars = torch.randn(bs, SCALAR_DIM)
    mask = torch.zeros(bs, NUM_ACTIONS, dtype=torch.bool)
    mask[:, [0, 12, 26, 85, 86]] = True

    logits, value = net(board, scalars, mask)
    assert logits.shape == (bs, NUM_ACTIONS)
    assert value.shape == (bs,)
    assert torch.isfinite(logits).all() and torch.isfinite(value).all()

    # Zero probability mass on illegal actions!
    probs = F.softmax(logits, dim=-1)
    illegal_mass = probs[~mask].sum().item()
    assert illegal_mass < 1e-12

    # Gradient flows cleanly through both heads
    loss = F.cross_entropy(logits, torch.tensor([0, 12, 85, 86])) + value.pow(2).mean()
    loss.backward()
    for name, p in net.named_parameters():
        assert p.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"


def test_suit_permutation_augmentation_exact_symmetry():
    bs = 6
    board = torch.arange(bs * BOARD_CHANNELS * 3 * 9, dtype=torch.float32).reshape(bs, BOARD_CHANNELS, 3, 9)
    mask = torch.zeros(bs, NUM_ACTIONS, dtype=torch.bool)
    # Mix of DISCARD (suit 0/1/2), BU (suit 1), KONG (suit 2), and global action (85=HU)
    actions = torch.tensor([2, 13, 25, 27 + 10, 54 + 21, 85], dtype=torch.long)
    for i, a in enumerate(actions):
        mask[i, int(a)] = True

    for perm_idx in range(6):
        b_aug, m_aug, a_aug = apply_suit_permutation_batch(board, mask, actions, perm_idx=perm_idx)
        assert a_aug is not None
        assert b_aug.shape == board.shape
        assert m_aug.shape == mask.shape
        # Every mapped action MUST remain strictly legal under its mapped mask!
        for i in range(bs):
            assert bool(m_aug[i, int(a_aug[i])].item()) is True
        # Global action 85 (HU) must remain unchanged!
        assert int(a_aug[5].item()) == 85
        # Total active legal actions per row preserved
        assert torch.equal(m_aug.sum(dim=1), mask.sum(dim=1))


def test_sl_and_rl_end_to_end_pipeline_smoke(tmp_path: Path):
    data_dir = tmp_path / "datasets"
    sl_dir = tmp_path / "ckpt_sl"
    rl_dir = tmp_path / "ckpt_rl"
    shard_path = data_dir / "shard_001.npz"

    # 1. Generate small real SL dataset via White-Box EV teacher
    gen_stats = generate_sl_dataset(
        num_games=10,
        out_path=shard_path,
        workers=1,
        seed=42,
        obs_mode="human_bounded",
        use_expected_niao=True,
    )
    assert gen_stats["samples"] > 80

    # 2. Run Stage 1 SL pretraining (2 epochs) + test checkpoint resume (3rd epoch)
    sl_m1 = train_sl(
        data_path=data_dir,
        save_dir=sl_dir,
        preset="small",
        obs_mode="human_bounded",
        epochs=2,
        batch_size=64,
        lr=2e-3,
        augment_suits=True,
        device_str="cpu",
        resume=True,
        seed=42,
    )
    assert (sl_dir / "sl_latest.pt").exists()
    assert (sl_dir / "sl_best.pt").exists()
    assert np.isfinite(sl_m1["val_pi_loss"])

    sl_m2 = train_sl(
        data_path=data_dir,
        save_dir=sl_dir,
        preset="small",
        obs_mode="human_bounded",
        epochs=3,
        batch_size=64,
        lr=2e-3,
        augment_suits=True,
        device_str="cpu",
        resume=True,
        seed=42,
    )
    assert sl_m2["epoch"] == 3.0

    # 3. Verify NeuralPolicyAgent loads SL checkpoint and plays a full legal game!
    agent = NeuralPolicyAgent.from_checkpoint(str(sl_dir / "sl_best.pt"), device="cpu")
    env = ChangshaMahjongEnv(RuleConfig(), seed=99)
    env.reset(dealer=0)
    steps = 0
    while not env.done:
        act = agent.select_action(env, env.active_agent, greedy=True)
        env.step(act)
        steps += 1
        assert steps < 600

    # 4. Run Stage 2 RL PPO warm-started from sl_best.pt (2 iterations) + 5-tier Elo verification
    rl_stats = train_rl(
        save_dir=rl_dir,
        init_ckpt=sl_dir / "sl_best.pt",
        preset="small",
        obs_mode="human_bounded",
        iterations=2,
        games_per_iter=4,
        ppo_epochs=2,
        batch_size=64,
        lr=1e-4,
        kl_coef=0.02,
        temp_start=1.20,
        temp_end=0.85,
        expert_milestone_iter=1,
        eval_interval=2,
        eval_games=4,
        device_str="cpu",
        resume=True,
        seed=42,
    )
    assert (rl_dir / "rl_latest.pt").exists()
    assert (rl_dir / "rl_best.pt").exists()
    assert (sl_dir / "tier1_rookie.pt").exists()
    assert (sl_dir / "tier2_normal.pt").exists()
    assert (sl_dir / "tier3_medium.pt").exists()
    assert (rl_dir / "tier4_expert.pt").exists()
    assert (rl_dir / "tier5_master.pt").exists()
    assert np.isfinite(rl_stats["pi_loss"])
    assert np.isfinite(rl_stats["v_loss"])
    assert "rl_avg_score" in rl_stats

    # 5. Verify 5-tier roster loading & Elo calibration tournament!
    from cs_mahjong.ai.models.tier_roster import load_tier_roster, run_elo_tournament

    # Place sl/ and rl/ under a shared checkpoints root to mirror Drive layout
    ckpt_root = tmp_path / "all_ckpts"
    (ckpt_root / "sl").mkdir(parents=True)
    (ckpt_root / "rl").mkdir(parents=True)
    for fn in ("tier1_rookie.pt", "tier2_normal.pt", "tier3_medium.pt"):
        (ckpt_root / "sl" / fn).write_bytes((sl_dir / fn).read_bytes())
    for fn in ("tier4_expert.pt", "tier5_master.pt"):
        (ckpt_root / "rl" / fn).write_bytes((rl_dir / fn).read_bytes())

    roster = load_tier_roster(ckpt_root, device="cpu")
    assert len(roster) == 5
    rows = run_elo_tournament(roster, num_games=8, seed=42)
    assert len(rows) == 5
