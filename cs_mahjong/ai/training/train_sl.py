"""Stage 1: Supervised Learning (SL) cold-start pretraining for ChangshaMahjongNet.

Features:
- Loads single `.npz` shard or directory of `.npz` shards produced by `generate_sl_data.py`
- On-the-fly 6x S_3 suit-permutation data augmentation (万/筒/条 exact rule symmetry)
- Automatic Mixed Precision (bf16 on L4/A100, fp16 on T4, fp32 on CPU/MPS)
- Masked Policy Cross-Entropy + SmoothL1 (Huber) Value loss
- Automatic checkpointing (`sl_latest.pt`, `sl_best.pt`) & seamless Colab resume

Usage (Colab L4/A100 or local):
    python -m cs_mahjong.ai.training.train_sl \
        --data-path "/content/drive/MyDrive/CS MAJONG/datasets" \
        --save-dir "/content/drive/MyDrive/CS MAJONG/checkpoints/sl" \
        --preset base --epochs 15 --batch-size 512 --lr 1e-3
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from ..models.changsha_net import (
    ChangshaMahjongNet,
    apply_suit_permutation_batch,
    build_changsha_net,
)


class MahjongSLDataset(Dataset):
    """In-memory compact dataset backed by `.npz` shards (float16 board saves 50% RAM)."""

    def __init__(self, data_path: str | Path) -> None:
        path = Path(data_path)
        files = sorted(path.glob("*.npz")) if path.is_dir() else [path]
        if not files:
            raise FileNotFoundError(f"No .npz shard files found at {data_path}")

        boards, scalars, masks, actions, values = [], [], [], [], []
        for f in files:
            d = np.load(f)
            if len(d["action"]) == 0:
                continue
            boards.append(d["board"])
            scalars.append(d["scalars"])
            masks.append(d["action_mask"])
            actions.append(d["action"])
            values.append(d["value_target"])

        if not actions:
            raise ValueError(f"Loaded .npz files at {data_path} contain 0 samples.")

        self.board = np.concatenate(boards, axis=0)
        self.scalars = np.concatenate(scalars, axis=0)
        self.action_mask = np.concatenate(masks, axis=0)
        self.action = np.concatenate(actions, axis=0)
        self.value_target = np.concatenate(values, axis=0)

    def __len__(self) -> int:
        return int(len(self.action))

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.board[idx].astype(np.float32)),
            torch.from_numpy(self.scalars[idx]),
            torch.from_numpy(self.action_mask[idx]),
            torch.tensor(int(self.action[idx]), dtype=torch.long),
            torch.tensor(float(self.value_target[idx]), dtype=torch.float32),
        )


def _select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _amp_dtype(device: torch.device) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def train_sl(
    data_path: str | Path,
    save_dir: str | Path,
    *,
    preset: str = "base",
    obs_mode: str = "human_bounded",
    epochs: int = 15,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    value_loss_coef: float = 0.5,
    val_ratio: float = 0.05,
    augment_suits: bool = True,
    device_str: str = "auto",
    num_workers: int = 2,
    resume: bool = True,
    seed: int = 2026,
) -> Dict[str, float]:
    """Run supervised pretraining and return final validation metrics."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = _select_device(device_str)
    amp_dt = _amp_dtype(device)
    use_scaler = amp_dt == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

    full_ds = MahjongSLDataset(data_path)
    n_total = len(full_ds)
    n_val = max(1, int(n_total * val_ratio)) if n_total >= 20 else max(1, n_total // 5)
    n_train = n_total - n_val

    perm = np.random.default_rng(seed).permutation(n_total)
    train_ds = Subset(full_ds, perm[:n_train].tolist())
    val_ds = Subset(full_ds, perm[n_train:].tolist())

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers if pin else 0, pin_memory=pin, drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers if pin else 0, pin_memory=pin,
    )

    model: ChangshaMahjongNet = build_changsha_net(preset).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.05)

    save_root = Path(save_dir)
    save_root.mkdir(parents=True, exist_ok=True)
    latest_path = save_root / "sl_latest.pt"
    best_path = save_root / "sl_best.pt"

    start_epoch = 0
    best_val_acc = -1.0

    if resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        if ckpt.get("preset") == preset:
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            start_epoch = int(ckpt.get("epoch", 0))
            best_val_acc = float(ckpt.get("best_val_acc", -1.0))
            print(f"[SL] Resumed from {latest_path} at epoch {start_epoch} (best_val_acc={best_val_acc:.4f})")

    print(
        f"[SL] Device={device}, AMP={amp_dt}, Preset={preset} ({model.count_parameters():,} params), "
        f"Train={n_train:,}, Val={n_val:,}, 6xSuitAug={augment_suits}"
    )

    last_metrics: Dict[str, float] = {}
    for epoch in range(start_epoch, epochs):
        t0 = time.perf_counter()
        model.train()
        tr_pi_loss = 0.0
        tr_v_loss = 0.0
        tr_correct = 0
        tr_count = 0

        for board, scalars, mask, action, val_target in train_loader:
            board = board.to(device, non_blocking=pin)
            scalars = scalars.to(device, non_blocking=pin)
            mask = mask.to(device, non_blocking=pin)
            action = action.to(device, non_blocking=pin)
            val_target = val_target.to(device, non_blocking=pin)

            if augment_suits:
                board, mask, action_aug = apply_suit_permutation_batch(board, mask, action)
                assert action_aug is not None
                action = action_aug

            optimizer.zero_grad(set_to_none=True)
            if amp_dt is not None:
                with torch.amp.autocast("cuda", dtype=amp_dt):
                    logits, value = model(board, scalars, mask)
                    pi_loss = F.cross_entropy(logits, action)
                    v_loss = F.smooth_l1_loss(value, val_target)
                    loss = pi_loss + value_loss_coef * v_loss
                if scaler is not None and use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
            else:
                logits, value = model(board, scalars, mask)
                pi_loss = F.cross_entropy(logits, action)
                v_loss = F.smooth_l1_loss(value, val_target)
                loss = pi_loss + value_loss_coef * v_loss
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            bs = board.size(0)
            tr_pi_loss += float(pi_loss.item()) * bs
            tr_v_loss += float(v_loss.item()) * bs
            tr_correct += int((logits.argmax(dim=-1) == action).sum().item())
            tr_count += bs

        scheduler.step()

        # Validation pass
        model.eval()
        val_pi_loss = 0.0
        val_v_loss = 0.0
        val_correct = 0
        val_top3 = 0
        val_count = 0
        with torch.no_grad():
            for board, scalars, mask, action, val_target in val_loader:
                board = board.to(device, non_blocking=pin)
                scalars = scalars.to(device, non_blocking=pin)
                mask = mask.to(device, non_blocking=pin)
                action = action.to(device, non_blocking=pin)
                val_target = val_target.to(device, non_blocking=pin)

                logits, value = model(board, scalars, mask)
                pi_loss = F.cross_entropy(logits, action)
                v_loss = F.smooth_l1_loss(value, val_target)

                bs = board.size(0)
                val_pi_loss += float(pi_loss.item()) * bs
                val_v_loss += float(v_loss.item()) * bs
                val_correct += int((logits.argmax(dim=-1) == action).sum().item())
                top3_idx = logits.topk(k=min(3, logits.size(-1)), dim=-1).indices
                val_top3 += int((top3_idx == action.unsqueeze(-1)).any(dim=-1).sum().item())
                val_count += bs

        tr_acc = tr_correct / max(1, tr_count)
        val_acc = val_correct / max(1, val_count)
        val_top3_acc = val_top3 / max(1, val_count)
        elapsed = time.perf_counter() - t0

        last_metrics = {
            "epoch": float(epoch + 1),
            "train_pi_loss": tr_pi_loss / max(1, tr_count),
            "train_v_loss": tr_v_loss / max(1, tr_count),
            "train_acc": tr_acc,
            "val_pi_loss": val_pi_loss / max(1, val_count),
            "val_v_loss": val_v_loss / max(1, val_count),
            "val_acc": val_acc,
            "val_top3_acc": val_top3_acc,
        }
        print(
            f"Epoch {epoch + 1:02d}/{epochs:02d} ({elapsed:.1f}s) | "
            f"tr_loss={last_metrics['train_pi_loss']:.4f}/{last_metrics['train_v_loss']:.4f} tr_acc={tr_acc:.3f} | "
            f"val_loss={last_metrics['val_pi_loss']:.4f}/{last_metrics['val_v_loss']:.4f} "
            f"val_acc={val_acc:.3f} top3={val_top3_acc:.3f}"
        )

        ckpt_payload = {
            "epoch": epoch + 1,
            "preset": preset,
            "obs_mode": obs_mode,
            "best_val_acc": max(best_val_acc, val_acc),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "metrics": last_metrics,
        }
        torch.save(ckpt_payload, latest_path)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(ckpt_payload, best_path)
            # Lv.3 中等 AI (full SL best weights)
            torch.save(ckpt_payload, save_root / "tier3_medium.pt")

        # Automatic Lv.1 菜鸟 & Lv.2 普通 milestone snapshots (0 extra compute!)
        rookie_ep = max(1, min(2, epochs // 5 if epochs >= 5 else 1))
        normal_ep = max(rookie_ep + 1, min(6, epochs // 3 if epochs >= 6 else max(2, epochs)))
        if (epoch + 1) == rookie_ep:
            torch.save(ckpt_payload, save_root / "tier1_rookie.pt")
            print(f"  [Milestone] Saved Lv.1 菜鸟 snapshot -> {save_root / 'tier1_rookie.pt'}")
        if (epoch + 1) == normal_ep:
            torch.save(ckpt_payload, save_root / "tier2_normal.pt")
            print(f"  [Milestone] Saved Lv.2 普通 snapshot -> {save_root / 'tier2_normal.pt'}")

    return last_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Supervised Pretraining for ChangshaMahjongNet")
    parser.add_argument("--data-path", type=str, required=True, help="Path to .npz file or folder of shards")
    parser.add_argument("--save-dir", type=str, default="checkpoints/sl", help="Checkpoint output directory")
    parser.add_argument("--preset", type=str, default="base", choices=["small", "base", "large"])
    parser.add_argument("--obs-mode", type=str, default="human_bounded", choices=["human_bounded", "full_history"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--value-loss-coef", type=float, default=0.5)
    parser.add_argument("--no-augment-suits", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    train_sl(
        data_path=args.data_path,
        save_dir=args.save_dir,
        preset=args.preset,
        obs_mode=args.obs_mode,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        value_loss_coef=args.value_loss_coef,
        augment_suits=not args.no_augment_suits,
        device_str=args.device,
        resume=not args.no_resume,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
