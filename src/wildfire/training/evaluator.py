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
