"""Lightweight Residual U-Net with CBAM attention for full-map wildfire susceptibility/segmentation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from wildfire.models.backbones import ResidualConvBlock


class LightweightResUNet(nn.Module):
    """
    Compact Residual U-Net tuned for 4GB VRAM GPUs (e.g. GTX 960M) and tiled GeoTIFF inference.
    Input:  [B, C, H, W] (H, W divisible by 8)
    Output: [B, 1, H, W] raw logits
    """

    def __init__(
        self,
        in_channels: int,
        base_channels: int = 24,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 6

        self.enc1 = ResidualConvBlock(in_channels, c1, use_attention=use_attention)
        self.enc2 = ResidualConvBlock(c1, c2, use_attention=use_attention)
        self.enc3 = ResidualConvBlock(c2, c3, use_attention=use_attention)
        self.bottleneck = ResidualConvBlock(c3, c4, use_attention=True)

        self.pool = nn.MaxPool2d(2)

        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = ResidualConvBlock(c3 * 2, c3, use_attention=use_attention)

        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ResidualConvBlock(c2 * 2, c2, use_attention=use_attention)

        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ResidualConvBlock(c1 * 2, c1, use_attention=use_attention)

        self.head = nn.Conv2d(c1, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pad dynamically if spatial dims aren't divisible by 8
        h, w = x.shape[2], x.shape[3]
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        logits = self.head(d1)

        if pad_h or pad_w:
            logits = logits[:, :, :h, :w]
        return logits

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x))


class FocalDiceLoss(nn.Module):
    """Combines binary Focal Loss and soft Dice Loss masked strictly to valid shapefile pixels."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0, dice_weight: float = 0.5) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.dice_weight = dice_weight

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = torch.where(targets > 0.5, probs, 1.0 - probs)
        alpha_t = torch.where(targets > 0.5, self.alpha, 1.0 - self.alpha)
        focal_map = alpha_t * ((1.0 - pt) ** self.gamma) * bce

        if valid_mask is not None:
            m = valid_mask.float()
            denom = m.sum().clamp_min(1.0)
            focal = (focal_map * m).sum() / denom
            probs_f = (probs * m).reshape(-1)
            targets_f = (targets * m).reshape(-1)
        else:
            focal = focal_map.mean()
            probs_f = probs.reshape(-1)
            targets_f = targets.reshape(-1)

        smooth = 1.0
        inter = (probs_f * targets_f).sum()
        dice = 1.0 - (2.0 * inter + smooth) / (probs_f.sum() + targets_f.sum() + smooth)
        return (1.0 - self.dice_weight) * focal + self.dice_weight * dice
