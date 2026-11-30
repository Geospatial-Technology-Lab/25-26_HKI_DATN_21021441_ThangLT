"""Publication-grade benchmark charts, spatial split audits, DRL training curves & saliency plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from wildfire.data.splits import SpatialBlock
from wildfire.envs.active_patrol_env import build_multiscale_feature_map
from wildfire.models.drl import BaseDRLAgent


def plot_benchmark_comparison(df: pd.DataFrame, output_path: Path) -> Path:
    """Plot PR-AUC, ROC-AUC, F1, and IoU comparison with clean non-overlapping legend."""
    if df.empty:
        return output_path

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    metrics = ["f1", "pr_auc", "roc_auc", "iou"]
    df_sorted = df.sort_values("f1", ascending=True)
    plot_df = df_sorted.set_index("model")[metrics]
    plot_df.plot(
        kind="barh",
        ax=axes[0],
        color=["#22c55e", "#f97316", "#38bdf8", "#a855f7"],
        edgecolor="black",
        linewidth=0.6,
        width=0.72,
    )
    axes[0].set_title("Spatial Test Benchmark (Higher is Better)", fontweight="bold", pad=28)
    axes[0].set_xlabel("Score")
    axes[0].set_xlim(0, 1.05)
    axes[0].grid(axis="x", alpha=0.3)
    axes[0].legend(
        labels=["F1", "PR-AUC", "ROC-AUC", "IoU"],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.11),
        ncol=4,
        frameon=True,
        fontsize=9,
    )

    df_brier = df.sort_values("brier", ascending=False)
    bar_colors = ["#38bdf8" if m in {"SAC", "DQN", "PPO", "A3C"} else "#94a3b8" for m in df_brier["model"]]
    bars = axes[1].barh(df_brier["model"], df_brier["brier"], color=bar_colors, alpha=0.9, edgecolor="black")
    for bar, val in zip(bars, df_brier["brier"]):
        axes[1].text(val + 0.002, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=8.5)
    axes[1].set_title("Calibration Error (Brier - Lower is Better, Blue=DRL)", fontweight="bold", pad=16)
    axes[1].set_xlabel("Brier Score")
    axes[1].set_xlim(0, max(df_brier["brier"].max() * 1.18, 0.16))
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _compute_hillshade(dem: np.ndarray, azimuth_deg: float = 315.0, altitude_deg: float = 45.0) -> np.ndarray:
    """Compute crisp terrain hillshade in [0, 1] from DEM for GIS map backdrops."""
    from scipy.ndimage import distance_transform_edt

    arr = dem.astype(np.float32, copy=True)
    inv = ~np.isfinite(arr)
    if inv.all():
        return np.full_like(arr, 0.5, dtype=np.float32)
    if inv.any():
        idx = distance_transform_edt(inv, return_distances=False, return_indices=True)
        arr = arr[tuple(idx)]
    dy, dx = np.gradient(arr)
    slope = np.pi / 2.0 - np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)
    az = np.radians(azimuth_deg)
    alt = np.radians(altitude_deg)
    shaded = np.sin(alt) * np.sin(slope) + np.cos(alt) * np.cos(slope) * np.cos(az - aspect)
    hs = np.clip((shaded + 1.0) * 0.5, 0.0, 1.0)
    hs[inv] = np.nan
    return hs.astype(np.float32)


def _crop_bbox(mask: Optional[np.ndarray], shape: tuple[int, int], pad: int = 12) -> tuple[int, int, int, int]:
    h, w = shape
    if mask is None or not mask.any():
        return 0, h, 0, w
    ys, xs = np.where(mask)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)
    return y0, y1, x0, x1


def plot_spatial_split_map(
    target_map: np.ndarray,
    blocks: List[SpatialBlock],
    output_path: Path,
    valid_mask: Optional[np.ndarray] = None,
    dem: Optional[np.ndarray] = None,
) -> Path:
    """Visualize spatial train/val/test blocks cleanly cropped & clipped over terrain hillshade."""
    from matplotlib.patches import Patch

    h, w = target_map.shape
    vmask = valid_mask if valid_mask is not None else np.ones((h, w), dtype=bool)
    y0, y1, x0, x1 = _crop_bbox(vmask, (h, w), pad=14)

    fig, ax = plt.subplots(figsize=(7.5, 10.5), facecolor="#0f172a")
    ax.set_facecolor("#0f172a")

    if dem is not None:
        hs = _compute_hillshade(dem)[y0:y1, x0:x1]
        ax.imshow(hs, cmap="gray", alpha=0.75)

    # Show valid shapefile interior and boundary
    vm_crop = vmask[y0:y1, x0:x1]
    tgt_crop = np.ma.masked_where(~((target_map[y0:y1, x0:x1] > 0.5) & vm_crop), np.ones((y1 - y0, x1 - x0)))
    ax.imshow(tgt_crop, cmap=plt.matplotlib.colors.ListedColormap(["#ff5722"]), alpha=0.88)
    ax.contour(vm_crop.astype(float), levels=[0.5], colors="#e2e8f0", linewidths=1.3)

    colors = {"train": "#22c55e", "val": "#facc15", "test": "#38bdf8"}
    for blk in blocks:
        # Intersect block box with cropped display window
        bx0 = max(blk.x0, x0) - x0
        bx1 = min(blk.x1, x1) - x0
        by0 = max(blk.y0, y0) - y0
        by1 = min(blk.y1, y1) - y0
        if bx1 <= bx0 or by1 <= by0:
            continue
        # Check if block contains valid study pixels
        blk_valid = vmask[blk.y0 : blk.y1, blk.x0 : blk.x1]
        if not blk_valid.any():
            continue

        rect = plt.Rectangle(
            (bx0, by0), bx1 - bx0, by1 - by0,
            linewidth=1.8, edgecolor=colors[blk.split], facecolor=colors[blk.split], alpha=0.10,
        )
        ax.add_patch(rect)
        edge_rect = plt.Rectangle(
            (bx0, by0), bx1 - bx0, by1 - by0,
            linewidth=1.8, edgecolor=colors[blk.split], facecolor="none", linestyle="--",
        )
        ax.add_patch(edge_rect)

        # Place label at centroid of valid pixels inside this block
        vy, vx = np.where(blk_valid)
        lx = float(np.mean(vx)) + blk.x0 - x0
        ly = float(np.mean(vy)) + blk.y0 - y0
        ax.text(
            lx, ly,
            f"{blk.split.upper()} #{blk.block_id}",
            color="white", ha="center", va="center", fontsize=8.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor=colors[blk.split], edgecolor="black", alpha=0.85),
        )

    legend_handles = [
        Patch(facecolor="#22c55e", edgecolor="white", label="Train Blocks"),
        Patch(facecolor="#facc15", edgecolor="white", label="Validation Blocks"),
        Patch(facecolor="#38bdf8", edgecolor="white", label="Spatial Test Blocks"),
        Patch(facecolor="#ff5722", edgecolor="white", label="Wildfire Hotspots"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=8.5, facecolor="#1e293b", labelcolor="white", framealpha=0.92)
    ax.set_title("Spatial Block Split (Zero Geographic Leakage)", fontweight="bold", color="white", fontsize=12.5, pad=10)
    ax.axis("off")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=220, bbox_inches="tight", facecolor="#0f172a")
    plt.close(fig)
    return output_path


def plot_drl_saliency(
    agent: BaseDRLAgent,
    sample_patch: np.ndarray,
    feature_names: List[str],
    output_path: Path,
    device: str = "cpu",
) -> Dict[str, float]:
    """Compute input-gradient saliency across the 12 environmental layers for the best DRL agent."""
    ms_stack = build_multiscale_feature_map(sample_patch)
    c_base = len(feature_names)
    c_ms, h, w = ms_stack.shape
    cy, cx = h // 2, w // 2
    half = 5
    crop = ms_stack[:, max(0, cy - half) : cy + half + 1, max(0, cx - half) : cx + half + 1]
    if crop.shape[1] != 11 or crop.shape[2] != 11:
        crop = ms_stack[:, :11, :11]

    extra = agent.in_channels - c_ms
    if extra > 0:
        state_planes = np.zeros((extra, 11, 11), dtype=np.float32)
        if extra >= 3:
            state_planes[2].fill(1.0)
        full_in = np.concatenate([crop, state_planes], axis=0)
    else:
        full_in = crop

    x = torch.from_numpy(full_in).float().unsqueeze(0).to(device).requires_grad_(True)
    net = agent.policy if hasattr(agent, "policy") else (agent.net if hasattr(agent, "net") else agent.q_net)
    net.eval()
    out = net(x)
    det_logits = out[1]  # Factored detection head logits [1, 2]
    score = det_logits[:, 1].mean()
    net.zero_grad()
    score.backward()

    grads = x.grad.detach().abs().squeeze(0).cpu().numpy()
    num_scales = max(1, c_ms // c_base)
    per_channel = np.zeros(c_base, dtype=np.float32)
    for s_idx in range(num_scales):
        per_channel += grads[s_idx * c_base : (s_idx + 1) * c_base].mean(axis=(1, 2))
    total = max(float(per_channel.sum()), 1e-8)
    importance = {name: float(val / total) for name, val in zip(feature_names, per_channel)}

    sorted_items = sorted(importance.items(), key=lambda kv: kv[1])
    names = [kv[0] for kv in sorted_items]
    vals = [kv[1] for kv in sorted_items]

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    bars = ax.barh(names, vals, color="#38bdf8", edgecolor="black", alpha=0.9)
    for bar, val in zip(bars, vals):
        ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2, f"{val*100:.1f}%", va="center", fontsize=8.5)
    ax.set_title(f"{agent.name.upper()} (DRL) Gradient Saliency by Environmental Layer", fontweight="bold")
    ax.set_xlabel("Relative Attribution Share")
    ax.set_xlim(0, max(vals) * 1.18)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return importance


def plot_channel_saliency(
    model: torch.nn.Module,
    sample_patch: np.ndarray,
    feature_names: List[str],
    output_path: Path,
    device: str = "cpu",
) -> Dict[str, float]:
    """Compute input-gradient saliency per environmental channel for ResUNet."""
    model.eval()
    x = torch.from_numpy(sample_patch).float().unsqueeze(0).to(device).requires_grad_(True)
    logits = model(x)
    score = logits.mean()
    model.zero_grad()
    score.backward()

    grads = x.grad.detach().abs().squeeze(0).cpu().numpy()
    per_channel = grads.mean(axis=(1, 2))
    total = max(float(per_channel.sum()), 1e-8)
    importance = {name: float(val / total) for name, val in zip(feature_names, per_channel)}

    sorted_items = sorted(importance.items(), key=lambda kv: kv[1])
    names = [kv[0] for kv in sorted_items]
    vals = [kv[1] for kv in sorted_items]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(names, vals, color="#f97316", edgecolor="black", alpha=0.85)
    ax.set_title("ResUNet Gradient Saliency by Environmental Layer", fontweight="bold")
    ax.set_xlabel("Relative Attribution Share")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return importance


def plot_drl_training_curves(output_dir: Path, output_path: Path) -> Path:
    """Plot rollout reward learning curves for all trained DRL algorithms."""
    ckpt_root = output_dir / "checkpoints"
    palette = {"sac": "#22c55e", "dqn": "#38bdf8", "ppo": "#f97316", "a3c": "#a855f7"}

    fig, ax = plt.subplots(figsize=(9, 4.8))
    plotted = 0
    for algo, col in palette.items():
        meta_p = ckpt_root / algo / "training_meta.json"
        if not meta_p.exists():
            continue
        with open(meta_p, "r", encoding="utf-8") as f:
            meta = json.load(f)
        rews = meta.get("rewards_history") or []
        if not rews:
            continue
        xs = np.arange(1, len(rews) + 1)
        ax.plot(xs, rews, color=col, linewidth=2.2, marker="o", markersize=3.5, label=f"{algo.upper()} ({len(rews)} rounds)")
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        return output_path

    ax.set_title("DRL Training Reward Progression (32 Parallel UAVs)", fontweight="bold")
    ax.set_xlabel("Training Round")
    ax.set_ylabel("Mean Rollout Step Reward")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_prediction_panel(
    risk_map: np.ndarray,
    ground_truth: np.ndarray,
    threshold: float,
    output_path: Path,
    title: str = "Wildfire Risk Map vs Ground Truth",
    valid_mask: Optional[np.ndarray] = None,
    dem: Optional[np.ndarray] = None,
) -> Path:
    """Save a crisp GIS-styled 3-panel comparison cropped to study boundary over DEM hillshade."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    h, w = ground_truth.shape
    vmask = valid_mask if valid_mask is not None else np.ones((h, w), dtype=bool)
    y0, y1, x0, x1 = _crop_bbox(vmask, (h, w), pad=10)

    vm = vmask[y0:y1, x0:x1]
    gt = (ground_truth[y0:y1, x0:x1] > 0.5) & vm
    rm = np.ma.masked_where(~vm, np.clip(risk_map[y0:y1, x0:x1], 0.0, 1.0))
    pred = (risk_map[y0:y1, x0:x1] >= threshold) & vm

    hs = _compute_hillshade(dem)[y0:y1, x0:x1] if dem is not None else np.where(vm, 0.35, np.nan)

    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 7.8), facecolor="#0f172a", gridspec_kw={"wspace": 0.08})
    for ax in axes:
        ax.set_facecolor("#0f172a")
        ax.imshow(hs, cmap="gray", alpha=0.65)
        ax.contour(vm.astype(float), levels=[0.5], colors="#cbd5e1", linewidths=1.1)
        ax.axis("off")

    # Panel 1: Ground Truth Fire Mask
    gt_ov = np.ma.masked_where(~gt, np.ones_like(gt, dtype=float))
    axes[0].imshow(gt_ov, cmap=ListedColormap(["#ff3d00"]), alpha=0.92)
    axes[0].set_title(f"Reference Fire Mask\n({int(gt.sum()):,} fire pixels)", color="white", fontweight="bold", fontsize=11)

    # Panel 2: Predicted Fire Risk Probability
    im = axes[1].imshow(rm, cmap="inferno", vmin=0.0, vmax=1.0, alpha=0.88)
    axes[1].set_title(f"Predicted Risk Probability\n(Threshold = {threshold:.2f})", color="white", fontweight="bold", fontsize=11)
    cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.03)
    cbar.ax.tick_params(colors="white", labelsize=8.5)

    # Panel 3: Confusion Error Overlay
    err_cat = np.ma.masked_all(gt.shape, dtype=float)
    err_cat[pred & gt] = 1.0      # TP
    err_cat[pred & ~gt] = 2.0     # FP
    err_cat[~pred & gt] = 3.0     # FN
    err_cmap = ListedColormap(["#22c55e", "#f59e0b", "#ef4444"])
    axes[2].imshow(err_cat, cmap=err_cmap, vmin=1.0, vmax=3.0, alpha=0.92)
    axes[2].set_title(f"Spatial Error Map\nF1={f1:.3f} | Prec={prec:.3f} | Rec={rec:.3f}", color="white", fontweight="bold", fontsize=11)

    legend_handles = [
        Patch(facecolor="#22c55e", edgecolor="white", label=f"TP ({tp:,})"),
        Patch(facecolor="#f59e0b", edgecolor="white", label=f"FP ({fp:,})"),
        Patch(facecolor="#ef4444", edgecolor="white", label=f"FN ({fn:,})"),
    ]
    axes[2].legend(handles=legend_handles, loc="lower right", fontsize=8.5, facecolor="#1e293b", labelcolor="white", framealpha=0.92)

    fig.suptitle(title, fontweight="bold", fontsize=13.5, color="white", y=0.97)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=220, bbox_inches="tight", facecolor="#0f172a")
    plt.close(fig)
    return output_path
