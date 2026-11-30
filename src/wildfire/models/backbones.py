"""Shared spatial CNN backbones with GroupNorm, CBAM attention, and ICM."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_norm(channels: int, norm_type: str = "group") -> nn.Module:
    if norm_type == "layer":
        return nn.GroupNorm(1, channels)
    num_groups = min(8, channels)
    while channels % num_groups != 0 and num_groups > 1:
        num_groups -= 1
    return nn.GroupNorm(num_groups, channels)


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(4, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Linear(channels, mid),
            nn.SiLU(),
            nn.Linear(mid, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_p = x.mean(dim=(2, 3))
        max_p = x.amax(dim=(2, 3))
        scale = torch.sigmoid(self.mlp(avg_p) + self.mlp(max_p)).unsqueeze(-1).unsqueeze(-1)
        return x * scale


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 5) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_map = x.mean(dim=1, keepdim=True)
        max_map = x.amax(dim=1, keepdim=True)
        attn = torch.sigmoid(self.conv(torch.cat([avg_map, max_map], dim=1)))
        return x * attn


class CBAMBlock(nn.Module):
    """Convolutional Block Attention Module (Channel + Spatial Attention)."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        self.ca = ChannelAttention(channels, reduction=reduction)
        self.sa = SpatialAttention(kernel_size=5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sa(self.ca(x))


class ResidualConvBlock(nn.Module):
    """GroupNorm-based residual block safe for batch_size=1 RL rollouts."""

    def __init__(self, in_ch: int, out_ch: int, norm_type: str = "group", use_attention: bool = True) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = _make_norm(out_ch, norm_type)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = _make_norm(out_ch, norm_type)
        self.act = nn.SiLU()
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()
        self.attn = CBAMBlock(out_ch) if use_attention else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        out = self.attn(out)
        return self.act(out + residual)


class SpatialEncoder(nn.Module):
    """
    Resolution-agnostic CNN encoder for RL patch observations [B, C, H, W].
    Combines exact center-pixel features (pixel-sharp localization) with pooled spatial context.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 192,
        norm_type: str = "group",
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.stem = ResidualConvBlock(in_channels, 48, norm_type=norm_type, use_attention=use_attention)
        self.stage2 = ResidualConvBlock(48, 64, norm_type=norm_type, use_attention=use_attention)
        self.pool = nn.AdaptiveAvgPool2d((3, 3))
        # 64 * 3 * 3 (pooled context) + 64 (exact center pixel) + in_channels (raw center skip)
        feat_in = 64 * 3 * 3 + 64 + in_channels
        self.proj = nn.Sequential(
            nn.Linear(feat_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.out_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(0)
        cy, cx = x.shape[2] // 2, x.shape[3] // 2
        raw_center = x[:, :, cy, cx]
        h = self.stem(x)
        h = self.stage2(h)
        center_feat = h[:, :, cy, cx]
        pooled = self.pool(h).flatten(1)
        return self.proj(torch.cat([pooled, center_feat, raw_center], dim=-1))


class PatrolMemoryEncoder(nn.Module):
    """Compact encoder for the 3 dynamic UAV patrol memory planes (visited, predicted, budget)."""

    def __init__(self, mem_channels: int = 3, out_dim: int = 48) -> None:
        super().__init__()
        self.conv = nn.Conv2d(mem_channels, 16, kernel_size=3, padding=1)
        self.act = nn.SiLU()
        self.pool = nn.AdaptiveAvgPool2d((3, 3))
        self.proj = nn.Sequential(
            nn.Linear(16 * 3 * 3 + mem_channels, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )
        self.out_dim = out_dim

    def forward(self, mem_planes: torch.Tensor) -> torch.Tensor:
        if mem_planes.dim() == 3:
            mem_planes = mem_planes.unsqueeze(0)
        cy, cx = mem_planes.shape[2] // 2, mem_planes.shape[3] // 2
        center = mem_planes[:, :, cy, cx]
        h = self.pool(self.act(self.conv(mem_planes))).flatten(1)
        return self.proj(torch.cat([h, center], dim=-1))


class CNNIntrinsicCuriosity(nn.Module):
    """Intrinsic Curiosity Module (ICM) operating on SpatialEncoder embeddings."""

    def __init__(
        self,
        in_channels: int,
        action_size: int = 6,
        feature_dim: int = 96,
        norm_type: str = "group",
    ) -> None:
        super().__init__()
        self.action_size = action_size
        self.encoder = SpatialEncoder(in_channels, hidden_dim=feature_dim, norm_type=norm_type, use_attention=False)
        self.inverse_net = nn.Sequential(
            nn.Linear(feature_dim * 2, 128),
            nn.SiLU(),
            nn.Linear(128, action_size),
        )
        self.forward_net = nn.Sequential(
            nn.Linear(feature_dim + action_size, 128),
            nn.SiLU(),
            nn.Linear(128, feature_dim),
        )

    def forward(self, state: torch.Tensor, next_state: torch.Tensor, action: torch.Tensor):
        phi_s = self.encoder(state)
        phi_next = self.encoder(next_state)
        pred_action_logits = self.inverse_net(torch.cat([phi_s, phi_next], dim=-1))
        act_oh = F.one_hot(action.long(), num_classes=self.action_size).float()
        pred_phi_next = self.forward_net(torch.cat([phi_s, act_oh], dim=-1))
        return pred_action_logits, pred_phi_next, phi_next

    @torch.no_grad()
    def intrinsic_reward(self, state: torch.Tensor, next_state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        _, pred_phi_next, phi_next = self.forward(state, next_state, action)
        return 0.5 * F.mse_loss(pred_phi_next, phi_next, reduction="none").mean(dim=-1)
