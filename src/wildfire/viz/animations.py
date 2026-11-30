"""High-contrast GIF animations for Active UAV Patrolling and Dynamic Fire Spread Simulation."""

from __future__ import annotations

import io
from pathlib import Path
from typing import List, Optional

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from PIL import Image
from scipy.ndimage import label

from wildfire.envs.active_patrol_env import ActiveWildfirePatrolEnv
from wildfire.models.drl import BaseDRLAgent


def _fig_to_rgb_array(fig: plt.Figure) -> np.ndarray:
    buf = io.BytesIO()
    # Fixed canvas dimensions (avoid bbox_inches='tight' so every GIF frame has identical shape)
    fig.savefig(buf, format="png", dpi=110)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    arr = np.asarray(img)
    buf.close()
    return arr


def _find_best_fire_start(ground_truth: np.ndarray, valid_mask: Optional[np.ndarray]) -> Optional[tuple[int, int]]:
    """Start at the edge of the largest connected fire cluster inside valid_mask."""
    mask = (ground_truth > 0.5) & (valid_mask if valid_mask is not None else True)
    if not mask.any():
        return None
    labeled, n_clust = label(mask)
    if n_clust == 0:
        return None
    sizes = [int((labeled == cid).sum()) for cid in range(1, n_clust + 1)]
    best_cid = int(np.argmax(sizes)) + 1
    pts = np.argwhere(labeled == best_cid)
    # Pick centroid-nearest fire pixel so the UAV starts right in the heart of the cluster
    cy, cx = pts.mean(axis=0)
    dists = np.linalg.norm(pts - np.array([cy, cx]), axis=1)
    best_pt = pts[int(np.argmin(dists))]
    return int(best_pt[0]), int(best_pt[1])


def animate_uav_patrol(
    agent: BaseDRLAgent,
    feature_stack: np.ndarray,
    ground_truth: np.ndarray,
    output_gif: Path,
    valid_mask: Optional[np.ndarray] = None,
    feature_names: Optional[List[str]] = None,
    det_threshold: float = 0.5,
    obs_patch_size: int = 11,
    max_steps: int = 120,
    fps: int = 8,
    frame_stride: int = 2,
    seed: int = 42,
) -> Path:
    """
    Render a high-contrast UAV patrol flight over dark grayscale terrain:
      - Bright crimson fire clusters
      - High-contrast neon-cyan UAV trajectory with black outer casing (never blends into terrain)
      - Live Move probs + Fire Confidence + TP hits / Precision telemetry
    """
    start_pos = _find_best_fire_start(ground_truth, valid_mask)
    env = ActiveWildfirePatrolEnv(
        feature_stack=feature_stack,
        ground_truth=ground_truth,
        valid_mask=valid_mask,
        start_pos=start_pos,
        obs_patch_size=obs_patch_size,
        max_steps=max_steps,
        seed=seed,
    )
    obs, info = env.reset()
    frames: List[np.ndarray] = []

    bg_idx = 0
    if feature_names:
        for pref in ("dem", "ndmi", "soil_temp", "slope"):
            if pref in feature_names:
                bg_idx = feature_names.index(pref)
                break
    bg = feature_stack[bg_idx]
    nav_names = env.NAV_NAMES

    steps_hist, tp_hist, prec_hist = [], [], []

    for step_idx in range(max_steps):
        (nav, _), nav_probs, det_probs = agent.select_action(
            obs, deterministic=True, nav_mask=info.get("nav_mask")
        )
        det = 1 if float(det_probs[1]) >= det_threshold else 0
        obs, reward, terminated, truncated, info = env.step((nav, det))

        steps_hist.append(env.step_count)
        tp_hist.append(env.tp)
        prec_hist.append(100.0 * env.tp / max(env.tp + env.fp, 1))

        if step_idx % frame_stride == 0 or terminated or truncated:
            fig = plt.figure(figsize=(11.8, 5.4), facecolor="#0f172a")
            gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.0, 1.0])
            ax_map = fig.add_subplot(gs[:, 0])
            ax_act = fig.add_subplot(gs[0, 1])
            ax_tel = fig.add_subplot(gs[1, 1])

            ax_map.set_facecolor("#0f172a")
            # Neutral dark grayscale terrain so neon path & red fire pop clearly
            ax_map.imshow(bg, cmap="gray", alpha=0.45)

            if env.ground_truth.any():
                fire_overlay = np.ma.masked_where(~env.ground_truth, env.ground_truth.astype(float))
                ax_map.imshow(fire_overlay, cmap=ListedColormap(["#ef4444"]), alpha=0.55)
                ax_map.contour(env.ground_truth.astype(float), levels=[0.5], colors="#fb923c", linewidths=0.9)

            ys = [t[0] for t in env.trajectory] + [env.current_pos[0]]
            xs = [t[1] for t in env.trajectory] + [env.current_pos[1]]
            if len(ys) > 1:
                # Double-stroked trajectory: black casing + bright neon cyan core
                ax_map.plot(xs, ys, color="#000000", linewidth=4.0, alpha=0.9, zorder=4)
                ax_map.plot(xs, ys, color="#00e5ff", linewidth=2.2, alpha=1.0, zorder=5, label="UAV Path")
                ax_map.scatter([xs[0]], [ys[0]], color="#ffffff", s=45, edgecolor="black", zorder=6, label="Start")

            ax_map.scatter(
                [env.current_pos[1]],
                [env.current_pos[0]],
                color="#fde047",
                s=120,
                marker="D",
                edgecolor="#000000",
                linewidth=1.3,
                zorder=8,
                label="UAV",
            )

            tp_coords = np.argwhere(env.predictions & env.ground_truth)
            fp_coords = np.argwhere(env.predictions & (~env.ground_truth))
            if len(tp_coords) > 0:
                ax_map.scatter(
                    tp_coords[:, 1], tp_coords[:, 0],
                    color="#4ade80", s=38, marker="*", edgecolor="#000000", linewidth=0.4, zorder=7, label="TP Fire"
                )
            if len(fp_coords) > 0:
                ax_map.scatter(
                    fp_coords[:, 1], fp_coords[:, 0],
                    color="#f472b6", s=24, marker="X", edgecolor="#000000", linewidth=0.4, zorder=7, label="FP"
                )

            ax_map.set_title(
                f"Active UAV Patrol ({agent.name.upper()}) | Step {env.step_count}/{max_steps} | TP={env.tp} FP={env.fp}",
                fontsize=10.5,
                fontweight="bold",
                color="white",
            )
            ax_map.legend(loc="upper right", fontsize=7.5, framealpha=0.9)
            ax_map.axis("off")

            # Panel 2: Navigation probs + Fire Detection Confidence
            ax_act.set_facecolor("#1e293b")
            labels = nav_names + ["Fire Risk P(det=1)"]
            vals = list(nav_probs) + [float(det_probs[1])]
            bar_colors = ["#64748b"] * 4 + ["#ef4444" if det_probs[1] >= det_threshold else "#22c55e"]
            bar_colors[nav] = "#f97316"
            ax_act.barh(labels, vals, color=bar_colors, edgecolor="white", linewidth=0.6)
            ax_act.axvline(det_threshold, color="#fde047", linestyle="--", linewidth=1.2, alpha=0.8)
            ax_act.set_xlim(0, 1.0)
            ax_act.tick_params(colors="white", labelsize=8.5)
            ax_act.set_title(
                f"Move: {nav_names[nav]} | Flag Fire: {'YES' if det == 1 else 'NO'} ({det_probs[1]*100:.1f}%)",
                fontsize=9.5,
                fontweight="bold",
                color="white",
            )
            ax_act.grid(axis="x", alpha=0.25, color="white")

            # Panel 3: Dual-axis Telemetry (Precision % + Cumulative TP Detections)
            ax_tel.set_facecolor("#1e293b")
            ax_tel.plot(steps_hist, prec_hist, color="#00e5ff", linewidth=2.0, label="Precision (%)")
            ax_tel.set_xlim(0, max_steps)
            ax_tel.set_ylim(0, 105)
            ax_tel.set_xlabel("Flight Step", color="white", fontsize=8.5)
            ax_tel.set_ylabel("Precision (%)", color="#00e5ff", fontsize=8.5)
            ax_tel.tick_params(colors="white", labelsize=8)
            ax_tel.grid(alpha=0.2, color="white")

            ax_tp = ax_tel.twinx()
            ax_tp.plot(steps_hist, tp_hist, color="#4ade80", linewidth=2.0, linestyle="-", label="Confirmed Fires (TP)")
            ax_tp.set_ylim(0, max(max(tp_hist) + 5, 20))
            ax_tp.set_ylabel("TP Hits", color="#4ade80", fontsize=8.5)
            ax_tp.tick_params(axis="y", colors="#4ade80", labelsize=8)
            ax_tel.set_title("Live Patrol Precision & Fire Hits", fontsize=9.5, fontweight="bold", color="white")

            plt.tight_layout(pad=1.1)
            frames.append(_fig_to_rgb_array(fig))
            plt.close(fig)

        if terminated or truncated:
            break

    output_gif.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(output_gif), frames, duration=max(1, 1000 // max(fps, 1)), loop=0)
    return output_gif


def animate_fire_spread(
    history: List[np.ndarray],
    terrain_bg: Optional[np.ndarray],
    output_gif: Path,
    wind_direction_deg: float = 45.0,
    fps: int = 8,
    frame_stride: int = 2,
) -> Path:
    """Render an animated GIF of wildfire propagation with wind vector indicator."""
    cmap = ListedColormap(["#1e293b", "#ff6b00", "#475569"])  # Unburned, Burning, Burned
    burned_pct = [100.0 * float(np.mean(s > 0)) for s in history]
    active_pct = [100.0 * float(np.mean(s == 1)) for s in history]

    rad = np.radians((wind_direction_deg + 180.0) % 360.0)
    w_dx = float(np.sin(rad))
    w_dy = float(-np.cos(rad))

    frames: List[np.ndarray] = []
    for t in range(0, len(history), frame_stride):
        state = history[t]
        fig, (ax_map, ax_curve) = plt.subplots(
            1, 2, figsize=(10.8, 4.6), gridspec_kw={"width_ratios": [1.3, 1.0]}, facecolor="#0f172a"
        )
        ax_map.set_facecolor("#0f172a")
        if terrain_bg is not None:
            ax_map.imshow(terrain_bg, cmap="gray", alpha=0.45)
        masked = np.ma.masked_where(state == 0, state)
        ax_map.imshow(masked, cmap=cmap, vmin=0, vmax=2, alpha=0.92)

        # Wind vector arrow overlay
        h_m, w_m = state.shape
        ax_map.annotate(
            "",
            xy=(w_m * 0.14 + w_dx * 7, h_m * 0.14 + w_dy * 7),
            xytext=(w_m * 0.14, h_m * 0.14),
            arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=2.5),
        )
        ax_map.text(w_m * 0.05, h_m * 0.07, f"Wind {wind_direction_deg:.0f}°", color="#38bdf8", fontsize=8.5, fontweight="bold")
        ax_map.set_title(
            f"Dynamic Fire Spread | t = {t:02d} | Burned={burned_pct[t]:.1f}%",
            fontsize=10,
            fontweight="bold",
            color="white",
        )
        ax_map.axis("off")

        ax_curve.set_facecolor("#1e293b")
        ts = list(range(t + 1))
        ax_curve.plot(ts, burned_pct[: t + 1], color="#94a3b8", linewidth=2.2, label="Total Affected (%)")
        ax_curve.plot(ts, active_pct[: t + 1], color="#ff6b00", linewidth=2.2, label="Active Fire Front (%)")
        ax_curve.set_xlim(0, max(len(history) - 1, 1))
        ax_curve.set_ylim(0, max(max(burned_pct) * 1.15, 5.0))
        ax_curve.set_xlabel("Simulation Timestep", color="white")
        ax_curve.set_ylabel("Patch Area (%)", color="white")
        ax_curve.tick_params(colors="white", labelsize=8.5)
        ax_curve.set_title("Fire Front & Burned Area Dynamics", fontsize=10, fontweight="bold", color="white")
        ax_curve.grid(alpha=0.25, color="white")
        ax_curve.legend(loc="upper left", fontsize=8)

        plt.tight_layout(pad=1.1)
        frames.append(_fig_to_rgb_array(fig))
        plt.close(fig)

    output_gif.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(output_gif), frames, duration=max(1, 1000 // max(fps, 1)), loop=0)
    return output_gif
