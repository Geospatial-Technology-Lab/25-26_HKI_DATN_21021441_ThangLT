"""LightGBM tabular baseline with SHAP explainability for wildfire susceptibility."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np


class LightGBMFireModel:
    """Pixel-wise tabular LightGBM classifier serving as a strong non-DL baseline."""

    def __init__(
        self,
        feature_names: List[str],
        n_estimators: int = 400,
        learning_rate: float = 0.05,
        num_leaves: int = 63,
        seed: int = 42,
    ) -> None:
        self.feature_names = feature_names
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.seed = seed
        self.model: Optional[lgb.LGBMClassifier] = None

    @staticmethod
    def _patches_to_pixels(patches, max_pixels: int = 120_000, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        if not patches:
            raise ValueError("Empty patch list provided to LightGBM.")
        c = patches[0].features.shape[0]
        xs = np.concatenate([p.features.reshape(c, -1).T[p.valid_mask.ravel()] for p in patches], axis=0)
        ys = np.concatenate([p.target.reshape(-1)[p.valid_mask.ravel()] for p in patches], axis=0)

        if len(ys) > max_pixels:
            pos_idx = np.where(ys > 0.5)[0]
            neg_idx = np.where(ys <= 0.5)[0]
            n_pos = min(len(pos_idx), max_pixels // 3)
            n_neg = min(len(neg_idx), max_pixels - n_pos)
            sel_pos = rng.choice(pos_idx, size=n_pos, replace=False) if n_pos > 0 else np.array([], dtype=int)
            sel_neg = rng.choice(neg_idx, size=n_neg, replace=False) if n_neg > 0 else np.array([], dtype=int)
            sel = np.concatenate([sel_pos, sel_neg])
            rng.shuffle(sel)
            xs, ys = xs[sel], ys[sel]

        return xs.astype(np.float32), (ys > 0.5).astype(np.int32)

    def fit(self, train_patches, val_patches=None, max_pixels: int = 120_000) -> Dict[str, float]:
        x_tr, y_tr = self._patches_to_pixels(train_patches, max_pixels=max_pixels, seed=self.seed)
        pos = max(int(y_tr.sum()), 1)
        neg = max(int((1 - y_tr).sum()), 1)
        scale_pos_weight = min(neg / pos, 20.0)

        self.model = lgb.LGBMClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            random_state=self.seed,
            n_jobs=-1,
            verbose=-1,
        )

        fit_kwargs = {}
        if val_patches:
            x_val, y_val = self._patches_to_pixels(val_patches, max_pixels=max_pixels // 3, seed=self.seed + 1)
            fit_kwargs["eval_set"] = [(x_val, y_val)]
            fit_kwargs["callbacks"] = [lgb.early_stopping(30, verbose=False)]

        self.model.fit(x_tr, y_tr, **fit_kwargs)
        importances = self.model.feature_importances_.tolist()
        return {name: float(val) for name, val in zip(self.feature_names, importances)}

    def predict_stack(self, feature_stack: np.ndarray) -> np.ndarray:
        """Predict probability map [H, W] for a [C, H, W] stack."""
        if self.model is None:
            raise RuntimeError("LightGBM model is not trained yet.")
        c, h, w = feature_stack.shape
        x = feature_stack.reshape(c, -1).T
        probs = self.model.predict_proba(x)[:, 1]
        return probs.reshape(h, w).astype(np.float32)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"feature_names": self.feature_names, "model": self.model}, f)

    @classmethod
    def load(cls, path: Path) -> "LightGBMFireModel":
        with open(path, "rb") as f:
            payload = pickle.load(f)
        inst = cls(feature_names=payload["feature_names"])
        inst.model = payload["model"]
        return inst
