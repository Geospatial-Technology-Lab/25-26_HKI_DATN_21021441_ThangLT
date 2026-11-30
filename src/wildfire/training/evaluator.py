"""Unified spatial-test evaluation with fixed Val-calibrated thresholds (no test leakage)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    jaccard_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch

from wildfire.data.dataset import PatchSample
from wildfire.models.drl import BaseDRLAgent
from wildfire.models.segmentation import LightweightResUNet
from wildfire.models.tabular import LightGBMFireModel


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find threshold maximizing F1 on Validation set only."""
    y_bin = (y_true > 0.5).astype(int)
    if len(np.unique(y_bin)) < 2:
        return 0.5
    best_th, best_f1 = 0.5, -1.0
    thresholds = np.concatenate([np.linspace(0.05, 0.90, 35), np.array([0.92, 0.94, 0.96, 0.98])])
    for th in thresholds:
        pred = (y_prob >= th).astype(int)
        f1 = f1_score(y_bin, pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)
    return best_th


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """Compute ROC-AUC, PR-AUC, F1, Precision, Recall, IoU, and Brier calibration score."""
    y_bin = (y_true > 0.5).astype(int)
    y_pred = (y_prob >= threshold).astype(int)

    has_both = len(np.unique(y_bin)) > 1
    roc = float(roc_auc_score(y_bin, y_prob)) if has_both else 0.5
    pr = float(average_precision_score(y_bin, y_prob)) if y_bin.sum() > 0 else 0.0
    brier = float(brier_score_loss(y_bin, np.clip(y_prob, 0.0, 1.0)))

    return {
        "roc_auc": roc,
        "pr_auc": pr,
        "f1": float(f1_score(y_bin, y_pred, zero_division=0)),
        "precision": float(precision_score(y_bin, y_pred, zero_division=0)),
        "recall": float(recall_score(y_bin, y_pred, zero_division=0)),
        "iou": float(jaccard_score(y_bin, y_pred, zero_division=0)),
        "brier": brier,
        "threshold": float(threshold),
    }


def evaluate_all_models(
    test_patches: List[PatchSample],
    models_bundle: Dict[str, dict],
    obs_patch: int = 11,
    device: str = "cpu",
    output_dir: Path | None = None,
) -> pd.DataFrame:
    """Evaluate all trained models strictly within valid shapefile pixels on the Spatial Test Split."""
    from wildfire.training.trainer import evaluate_drl_on_patches

    rows: List[dict] = []
    if not test_patches:
        return pd.DataFrame()

    valid_mask_all = np.concatenate([p.valid_mask.ravel() for p in test_patches])
    y_true_all = np.concatenate([p.target.ravel() for p in test_patches])[valid_mask_all]

    for name, entry in models_bundle.items():
        th = float(entry.get("threshold", 0.5))
        if "model" in entry and isinstance(entry["model"], LightweightResUNet):
            net = entry["model"].eval()
            probs = []
            with torch.no_grad():
                for p in test_patches:
                    xt = torch.from_numpy(p.features).float().unsqueeze(0).to(device)
                    probs.append(net.predict_proba(xt).cpu().numpy().ravel())
            y_prob = np.concatenate(probs)[valid_mask_all]
        elif "model" in entry and isinstance(entry["model"], LightGBMFireModel):
            lgbm = entry["model"]
            y_prob = np.concatenate([lgbm.predict_stack(p.features).ravel() for p in test_patches])[valid_mask_all]
        elif "agent" in entry and isinstance(entry["agent"], BaseDRLAgent):
            _, y_prob_full = evaluate_drl_on_patches(entry["agent"], test_patches, obs_patch=obs_patch, device=device)
            y_prob = y_prob_full[valid_mask_all]
        else:
            continue

        metrics = compute_binary_metrics(y_true_all, y_prob, threshold=th)
        rows.append({"model": name, "test_pixels": int(len(y_true_all)), **metrics})

    df = pd.DataFrame(rows).sort_values(by="pr_auc", ascending=False).reset_index(drop=True)
    if output_dir is not None and not df.empty:
        output_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_dir / "benchmark_summary.csv", index=False)
        with open(output_dir / "benchmark_summary.json", "w", encoding="utf-8") as f:
            json.dump(df.to_dict(orient="records"), f, indent=2)
    return df


def evaluate_patrol_kpis(
    test_patches: List[PatchSample],
    models_bundle: Dict[str, dict],
    obs_patch: int = 11,
    max_steps: int = 100,
    max_patches: int = 6,
    device: str = "cpu",
    seed: int = 42,
    output_dir: Path | None = None,
) -> pd.DataFrame:
    """Benchmark sequential Active UAV Patrolling efficiency (Discovery Rate, Time-to-First-Fire, Coverage)."""
    from wildfire.envs.active_patrol_env import ActiveWildfirePatrolEnv

    fire_patches = sorted(
        [p for p in test_patches if int((p.target > 0.5).sum()) >= 5],
        key=lambda p: p.fire_ratio,
        reverse=True,
    )[:max_patches]
    if not fire_patches:
        return pd.DataFrame()

    rng = np.random.default_rng(seed)
    starts = []
    for p in fire_patches:
        fpts = np.argwhere((p.target > 0.5) & p.valid_mask)
        fy, fx = fpts[len(fpts) // 2]
        cand = (int(np.clip(fy + rng.integers(-6, 7), 0, p.target.shape[0] - 1)),
                int(np.clip(fx + rng.integers(-6, 7), 0, p.target.shape[1] - 1)))
        starts.append(cand if p.valid_mask[cand] else (int(fy), int(fx)))

    drl_entries = [(name, entry) for name, entry in models_bundle.items() if "agent" in entry]
    if not drl_entries:
        return pd.DataFrame()

    rows: List[dict] = []
    for name, entry in drl_entries + [("RandomWalk", {})]:
        disc_rates, first_steps, precs, coverages = [], [], [], []
        for p, st_pos in zip(fire_patches, starts):
            env = ActiveWildfirePatrolEnv(
                feature_stack=p.features,
                ground_truth=p.target,
                valid_mask=p.valid_mask,
                start_pos=st_pos,
                obs_patch_size=obs_patch,
                max_steps=max_steps,
                seed=seed,
            )
            obs, info = env.reset()
            nav_mask = info["nav_mask"]
            first_hit = max_steps
            total_fires = max(int(env.ground_truth.sum()), 1)

            for step_idx in range(1, max_steps + 1):
                if name == "RandomWalk":
                    valid_dirs = np.where(nav_mask)[0]
                    nav = int(rng.choice(valid_dirs)) if len(valid_dirs) else int(rng.integers(4))
                    det = int(rng.random() < 0.15)
                else:
                    agent: BaseDRLAgent = entry["agent"]
                    th = float(entry.get("threshold", 0.5))
                    (nav, _), _, _ = agent.select_action(obs, deterministic=True, nav_mask=nav_mask)
                    with torch.no_grad():
                        obs_t = torch.from_numpy(obs).float().unsqueeze(0).to(device)
                        det_p = float(agent.predict_fire_prob(obs_t)[0].item())
                    det = int(det_p >= th)

                prev_tp = env.tp
                obs, _, term, trunc, info = env.step((nav, det))
                nav_mask = info["nav_mask"]
                if env.tp > prev_tp and first_hit == max_steps:
                    first_hit = step_idx
                if term or trunc:
                    break

            disc_rates.append(float(env.tp) / float(total_fires))
            precs.append(float(env.tp) / max(float(env.tp + env.fp), 1.0))
            first_steps.append(float(first_hit))
            coverages.append(float(env.visited.sum()) / float(max_steps))

        rows.append({
            "model": name,
            "episodes": len(fire_patches),
            "discovery_rate": float(np.mean(disc_rates)),
            "patrol_precision": float(np.mean(precs)),
            "first_fire_step": float(np.mean(first_steps)),
            "unique_coverage": float(np.mean(coverages)),
        })

    df_patrol = pd.DataFrame(rows).sort_values(by="discovery_rate", ascending=False).reset_index(drop=True)
    if output_dir is not None and not df_patrol.empty:
        output_dir.mkdir(parents=True, exist_ok=True)
        df_patrol.to_csv(output_dir / "patrol_kpis.csv", index=False)
        with open(output_dir / "patrol_kpis.json", "w", encoding="utf-8") as f:
            json.dump(df_patrol.to_dict(orient="records"), f, indent=2)
    return df_patrol
