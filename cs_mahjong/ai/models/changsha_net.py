"""Dedicated Neural Network Architecture for Changsha Mahjong (v1.0).

Key Changsha-specific architectural optimizations:
1. Factored Mahjong Residual Blocks (no wasteful diagonal cross-suit 3x3 mixing):
   - Intra-suit 1x3 conv captures sequences (123/456), ryanmen, kanchan within each suit.
   - Cross-suit 3x1 conv captures same-rank relations across 万/筒/条 (258将/将将胡/三同).
2. Suit-Aware + 258-Aware Context Gating:
   - Per-suit global pooling (3x1) explicitly surfaces suit concentration (清一色 / 缺一色).
   - Explicit 258-cell pooling highlights 2/5/8 tile strength at every residual stage.
3. FiLM Scalar Conditioning:
   - Injects global state (phase, wall remaining, kong-lock, opponent reveals, cap/niao)
     via per-channel (gamma, beta) modulation inside every residual block.
4. Spatially-Aligned Dual Policy Head:
   - 1x1 Conv over (3, 9) directly predicts tile-aligned logits for DISCARD(0..26),
     BU(27..53), and KONG(54..80) -> dramatic sample efficiency & suit equivariance.
   - Global MLP head predicts the 9 non-tile actions (CHI/PENG/HU/PASS/HAIDI/SIXI).
5. Exact 6x Suit-Permutation Symmetry Augmentation (`apply_suit_permutation_batch`):
   - Exploits S_3 symmetry of 万/筒/条 for 6x free data amplification.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...engine.actions import (
    ACTION_BU_BASE,
    ACTION_DISCARD_BASE,
    ACTION_KONG_BASE,
    NUM_ACTIONS,
)
from ...engine.game_env import ChangshaMahjongEnv
from ...features.obs_encoder import BOARD_CHANNELS, SCALAR_DIM, ObservationEncoder


# All 6 permutations of the 3 suits (0=万, 1=筒, 2=条)
SUIT_PERMS: Tuple[Tuple[int, int, int], ...] = (
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
)


class MahjongFactoredResBlock(nn.Module):
    """Factored (1x3 intra-suit + 3x1 cross-suit) ResBlock with Suit/258 Gating & FiLM."""

    def __init__(self, channels: int, cond_dim: int, se_reduction: int = 4) -> None:
        super().__init__()
        half = channels // 2
        self.half = half

        # Split-branch spatial convolution: intra-suit sequences + cross-suit same-rank
        self.conv_intra = nn.Conv2d(channels, half, kernel_size=(1, 3), padding=(0, 1), bias=False)
        self.conv_cross = nn.Conv2d(channels, channels - half, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.bn1 = nn.BatchNorm2d(channels)

        # Second projection + pointwise fusion
        self.conv_intra2 = nn.Conv2d(channels, half, kernel_size=(1, 3), padding=(0, 1), bias=False)
        self.conv_point2 = nn.Conv2d(channels, channels - half, kernel_size=(1, 1), bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

        # Suit-aware + 258-aware Squeeze-and-Excitation gate
        # Inputs: global avg (C) + 258-cells avg (C) + max-suit avg (C) = 3*C
        hidden_se = max(32, channels // se_reduction)
        self.se_fc1 = nn.Linear(channels * 3, hidden_se)
        self.se_fc2 = nn.Linear(hidden_se, channels)

        # FiLM conditioning from global scalar embedding -> (gamma, beta)
        self.film = nn.Linear(cond_dim, channels * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

        # Constant mask for ranks 2, 5, 8 (indices 1, 4, 7 along width dim=3)
        mask_258 = torch.zeros(1, 1, 3, 9)
        mask_258[:, :, :, [1, 4, 7]] = 1.0 / 9.0
        self.register_buffer("mask_258", mask_258, persistent=False)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # Stage 1: factored conv
        h1 = torch.cat([self.conv_intra(x), self.conv_cross(x)], dim=1)
        h1 = F.silu(self.bn1(h1), inplace=True)

        # Stage 2: intra-suit + pointwise fusion
        h2 = torch.cat([self.conv_intra2(h1), self.conv_point2(h1)], dim=1)
        h2 = self.bn2(h2)

        # Suit-aware + 258-aware SE gating
        global_pool = h2.mean(dim=(2, 3))                        # (B, C)
        pool_258 = (h2 * self.mask_258).sum(dim=(2, 3))          # (B, C)
        suit_pools = h2.mean(dim=3)                              # (B, C, 3)
        max_suit_pool = suit_pools.max(dim=2).values             # (B, C) -> highlights 清一色 dominance
        se_in = torch.cat([global_pool, pool_258, max_suit_pool], dim=1)
        gate = torch.sigmoid(self.se_fc2(F.silu(self.se_fc1(se_in), inplace=True))).unsqueeze(-1).unsqueeze(-1)
        h2 = h2 * gate

        # FiLM modulation from global scalar context
        gamma_beta = self.film(cond).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gamma_beta.chunk(2, dim=1)
        h2 = h2 * (1.0 + gamma) + beta

        return F.silu(x + h2, inplace=True)


class ChangshaMahjongNet(nn.Module):
    """Changsha Mahjong dedicated Policy + Value architecture.

    Inputs:
        board:   (B, 43, 3, 9) float32
        scalars: (B, 28)       float32
        action_mask (optional): (B, 90) bool

    Outputs:
        logits: (B, 90) float32 (masked with -1e9 where action_mask is False if provided)
        value:  (B,)    float32 expected normalized round score
    """

    def __init__(
        self,
        board_channels: int = BOARD_CHANNELS,
        scalar_dim: int = SCALAR_DIM,
        channels: int = 128,
        num_blocks: int = 10,
        cond_dim: int = 128,
        num_actions: int = NUM_ACTIONS,
    ) -> None:
        super().__init__()
        self.board_channels = board_channels
        self.scalar_dim = scalar_dim
        self.channels = channels
        self.num_blocks = num_blocks
        self.num_actions = num_actions

        # Global scalar encoder
        self.scalar_mlp = nn.Sequential(
            nn.Linear(scalar_dim, cond_dim),
            nn.LayerNorm(cond_dim),
            nn.SiLU(inplace=True),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(inplace=True),
        )

        # Input stem: fuse spatial tile features + broadcasted scalar bias
        self.stem_conv = nn.Sequential(
            nn.Conv2d(board_channels, channels, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

        # Backbone of factored Changsha Mahjong residual blocks
        self.blocks = nn.ModuleList(
            [MahjongFactoredResBlock(channels, cond_dim) for _ in range(num_blocks)]
        )

        # -------------------------------------------------------------------
        # Spatially-Aligned Dual Policy Head
        # -------------------------------------------------------------------
        # 1) Tile-aligned actions: DISCARD (0..26), BU (27..53), KONG (54..80)
        self.tile_policy_head = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(channels // 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels // 2, 3, kernel_size=(1, 1), bias=True),
        )

        # 2) Global actions: CHI_L/M/R, PENG, HU, PASS, HAIDI_TAKE/PASS, ZHONGTU_SIXI (81..89)
        self.global_policy_head = nn.Sequential(
            nn.Linear(channels * 2 + cond_dim, channels),
            nn.SiLU(inplace=True),
            nn.Linear(channels, num_actions - 81),
        )

        # -------------------------------------------------------------------
        # Value Head (predicts normalized expected round score, e.g., score / 16.0)
        # -------------------------------------------------------------------
        self.value_head = nn.Sequential(
            nn.Linear(channels * 2 + cond_dim, channels),
            nn.SiLU(inplace=True),
            nn.Linear(channels, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        board: torch.Tensor,
        scalars: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cond = self.scalar_mlp(scalars)
        x = self.stem_conv(board)
        for blk in self.blocks:
            x = blk(x, cond)

        # Tile-aligned policy logits: (B, 3, 3, 9) -> (B, 81)
        tile_logits = self.tile_policy_head(x).reshape(x.size(0), 81)

        # Global pooled representation: mean + max pooling + scalar embedding
        pool_mean = x.mean(dim=(2, 3))
        pool_max = x.amax(dim=(2, 3))
        global_feat = torch.cat([pool_mean, pool_max, cond], dim=1)

        global_logits = self.global_policy_head(global_feat)  # (B, 9)
        logits = torch.cat([tile_logits, global_logits], dim=1)  # (B, 90)

        if action_mask is not None:
            # Safe large negative value for fp16, bf16, and fp32 autocast
            mask_fill = -1e4 if logits.dtype == torch.float16 else -1e9
            logits = logits.masked_fill(~action_mask.bool(), mask_fill)

        value = self.value_head(global_feat).squeeze(-1)
        return logits, value

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_changsha_net(preset: str = "base") -> ChangshaMahjongNet:
    """Instantiate a preset ChangshaMahjongNet ('small' | 'base' | 'large').

    - 'small': ~0.9M params (ultra-fast local debugging / M4 experiments)
    - 'base' : ~2.6M params (recommended sweet spot for Colab L4 & M4 real-time inference)
    - 'large': ~6.8M params (Colab A100 / L4 high-capacity master model)
    """
    configs = {
        "small": dict(channels=96, num_blocks=6, cond_dim=96),
        "base": dict(channels=128, num_blocks=10, cond_dim=128),
        "large": dict(channels=192, num_blocks=14, cond_dim=160),
    }
    if preset not in configs:
        raise ValueError(f"Unknown preset {preset!r}. Choose from {list(configs)}.")
    return ChangshaMahjongNet(**configs[preset])


def apply_suit_permutation_batch(
    board: torch.Tensor,
    action_mask: torch.Tensor,
    action: Optional[torch.Tensor] = None,
    perm_idx: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Apply an exact S_3 suit permutation (万/筒/条) to a batch for 6x free data augmentation.

    All Changsha Mahjong v1.0 rules are 100% invariant under permuting the 3 suits.
    """
    if perm_idx is None:
        perm_idx = int(torch.randint(0, 6, (1,)).item())
    if perm_idx == 0:
        return board, action_mask, action

    perm = SUIT_PERMS[perm_idx]  # new_suit s receives old_suit perm[s]
    inv_perm = [0, 0, 0]
    for new_s, old_s in enumerate(perm):
        inv_perm[old_s] = new_s

    device = board.device
    suit_idx = torch.tensor(perm, dtype=torch.long, device=device)
    # Permute height dimension (dim=2, size 3 = suits) of board (B, C, 3, 9)
    new_board = board.index_select(2, suit_idx)

    # Build 90-action gather index: new_mask[:, new_a] = old_mask[:, old_a]
    gather_map = list(range(NUM_ACTIONS))
    for base in (ACTION_DISCARD_BASE, ACTION_BU_BASE, ACTION_KONG_BASE):
        for new_s in range(3):
            old_s = perm[new_s]
            for r in range(9):
                gather_map[base + new_s * 9 + r] = base + old_s * 9 + r
    gather_idx = torch.tensor(gather_map, dtype=torch.long, device=device)
    new_mask = action_mask.index_select(1, gather_idx)

    new_action: Optional[torch.Tensor] = None
    if action is not None:
        # Map old_action -> new_action using inv_perm
        fwd_map = list(range(NUM_ACTIONS))
        for base in (ACTION_DISCARD_BASE, ACTION_BU_BASE, ACTION_KONG_BASE):
            for old_s in range(3):
                new_s = inv_perm[old_s]
                for r in range(9):
                    fwd_map[base + old_s * 9 + r] = base + new_s * 9 + r
        fwd_lut = torch.tensor(fwd_map, dtype=action.dtype, device=device)
        new_action = fwd_lut[action.long()]

    return new_board, new_mask, new_action


class NeuralPolicyAgent:
    """Inference wrapper for playing & evaluating a trained ChangshaMahjongNet checkpoint."""

    def __init__(
        self,
        model: ChangshaMahjongNet,
        obs_mode: str = "human_bounded",
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.encoder = ObservationEncoder(mode=obs_mode)

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str,
        device: str | torch.device = "cpu",
    ) -> "NeuralPolicyAgent":
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        preset = ckpt.get("preset", "base")
        obs_mode = ckpt.get("obs_mode", "human_bounded")
        model = build_changsha_net(preset)
        model.load_state_dict(ckpt["model_state_dict"])
        return cls(model=model, obs_mode=obs_mode, device=device)

    @torch.no_grad()
    def predict(
        self,
        env: ChangshaMahjongEnv,
        seat: int,
        temperature: float = 1.0,
    ) -> Tuple[np.ndarray, float]:
        """Return `(action_probs[90], value_estimate)` for `seat`."""
        board_np, sc_np = self.encoder.encode(env, seat)
        mask_np = env.get_legal_actions_mask(seat)

        board = torch.from_numpy(board_np).unsqueeze(0).to(self.device)
        scalars = torch.from_numpy(sc_np).unsqueeze(0).to(self.device)
        mask = torch.from_numpy(mask_np).unsqueeze(0).to(self.device)

        logits, val = self.model(board, scalars, mask)
        if temperature != 1.0 and temperature > 0:
            logits = logits / temperature
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        return probs, float(val.item())

    def select_action(
        self,
        env: ChangshaMahjongEnv,
        seat: Optional[int] = None,
        greedy: bool = True,
        temperature: float = 1.0,
        rng: Optional[np.random.Generator] = None,
    ) -> int:
        s = env.active_agent if seat is None else int(seat)
        mask = env.get_legal_actions_mask(s)
        legal = np.flatnonzero(mask)
        if len(legal) == 1:
            return int(legal[0])

        probs, _ = self.predict(env, s, temperature=temperature)
        if greedy:
            # Restrict argmax strictly to legal indices
            best_local = int(np.argmax(probs[legal]))
            return int(legal[best_local])
        p_legal = probs[legal]
        p_sum = float(p_legal.sum())
        p_legal = p_legal / p_sum if p_sum > 0 else np.ones(len(legal)) / len(legal)
        gen = rng if rng is not None else np.random.default_rng()
        return int(gen.choice(legal, p=p_legal))
