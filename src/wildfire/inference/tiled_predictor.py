"""Memory-safe tiled inference (512x512 + halo) supporting ResUNet (PyTorch/ONNX), LightGBM, and DRL."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import rasterio
from rasterio.windows import Window
import torch
import torch.nn.functional as F

from wildfire.data.features import build_feature_stack, get_feature_names
from wildfire.data.scaler import RobustChannelScaler
from wildfire.envs.active_patrol_env import build_multiscale_feature_map
from wildfire.models.drl import BaseDRLAgent
from wildfire.models.segmentation import LightweightResUNet
from wildfire.models.tabular import LightGBMFireModel


class TiledWildfirePredictor:
    """Streams large GeoTIFFs tile-by-tile with halo padding to prevent seam artifacts and OOM."""

    def __init__(
        self,
        scaler: RobustChannelScaler,
        feature_names: list[str],
        tile_size: int = 512,
        halo: int = 16,
        device: str = "cpu",
        use_amp: bool = True,
    ) -> None:
        self.scaler = scaler
        self.feature_names = feature_names
        self.tile_size = tile_size
        self.halo = halo
        self.device = device
        self.use_amp = use_amp and str(device).startswith("cuda")

    def predict_array(
        self,
        raw_stack: np.ndarray,
        predictor_fn: Callable[[np.ndarray], np.ndarray],
    ) -> np.ndarray:
        """Run tiled inference over an in-memory [C, H, W] raw feature stack."""
        _, height, width = raw_stack.shape
        out = np.zeros((height, width), dtype=np.float32)

        for y0 in range(0, height, self.tile_size):
            for x0 in range(0, width, self.tile_size):
                y1 = min(y0 + self.tile_size, height)
                x1 = min(x0 + self.tile_size, width)

                hy0 = max(0, y0 - self.halo)
                hx0 = max(0, x0 - self.halo)
                hy1 = min(height, y1 + self.halo)
                hx1 = min(width, x1 + self.halo)

                sub_raw = raw_stack[:, hy0:hy1, hx0:hx1]
                sub_scaled = self.scaler.transform_stack(sub_raw, self.feature_names)
                sub_prob = predictor_fn(sub_scaled)

                cy0 = y0 - hy0
                cx0 = x0 - hx0
                cy1 = cy0 + (y1 - y0)
                cx1 = cx0 + (x1 - x0)
                out[y0:y1, x0:x1] = sub_prob[cy0:cy1, cx0:cx1]

        return out

    def make_unet_fn(self, model: LightweightResUNet) -> Callable[[np.ndarray], np.ndarray]:
        model.eval()

        @torch.no_grad()
        def _fn(tile_scaled: np.ndarray) -> np.ndarray:
            xt = torch.from_numpy(tile_scaled).float().unsqueeze(0).to(self.device)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                prob = torch.sigmoid(model(xt)).squeeze(0).squeeze(0)
            return prob.cpu().numpy().astype(np.float32)

        return _fn

    @staticmethod
    def make_onnx_fn(onnx_path: Path) -> Callable[[np.ndarray], np.ndarray]:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name

        def _fn(tile_scaled: np.ndarray) -> np.ndarray:
            logits = sess.run(None, {in_name: tile_scaled[None, ...].astype(np.float32)})[0]
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits[0, 0], -30.0, 30.0)))
            return probs.astype(np.float32)

        return _fn

    @staticmethod
    def make_lgbm_fn(lgbm: LightGBMFireModel) -> Callable[[np.ndarray], np.ndarray]:
        def _fn(tile_scaled: np.ndarray) -> np.ndarray:
            return lgbm.predict_stack(tile_scaled)

        return _fn

    def make_drl_fn(self, agent: BaseDRLAgent, obs_patch: int = 11, batch_size: int = 256) -> Callable[[np.ndarray], np.ndarray]:
        half = obs_patch // 2

        @torch.no_grad()
        def _fn(tile_scaled: np.ndarray) -> np.ndarray:
            ms_tile = build_multiscale_feature_map(tile_scaled, coarse_kernel=5)
            c_ms, h, w = ms_tile.shape
            # Keep unfolded windows on CPU to avoid 3GB+ VRAM spike & Windows WDDM TDR timeout
            xt_cpu = torch.from_numpy(ms_tile).float().unsqueeze(0)
            padded = F.pad(xt_cpu, (half, half, half, half), mode="replicate")
            windows_cpu = padded.unfold(2, obs_patch, 1).unfold(3, obs_patch, 1)
            windows_cpu = windows_cpu.permute(0, 2, 3, 1, 4, 5).reshape(h * w, c_ms, obs_patch, obs_patch)

            extra = agent.in_channels - c_ms
            if extra > 0:
                state_planes = torch.zeros((h * w, extra, obs_patch, obs_patch), dtype=windows_cpu.dtype)
                if extra >= 3:
                    state_planes[:, 2].fill_(1.0)
                windows_cpu = torch.cat([windows_cpu, state_planes], dim=1)

            out_chunks = []
            for i in range(0, windows_cpu.shape[0], batch_size):
                chunk = windows_cpu[i : i + batch_size].to(self.device)
                p = agent.predict_fire_prob(chunk)
                out_chunks.append(p.cpu().numpy())
                if str(self.device).startswith("cuda"):
                    torch.cuda.synchronize()
            return np.concatenate(out_chunks).reshape(h, w).astype(np.float32)

        return _fn
