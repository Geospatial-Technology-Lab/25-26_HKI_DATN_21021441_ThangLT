"""Unified training pipeline for ResUNet, LightGBM, and the 4 core DRL agents."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

from wildfire.data.dataset import PatchSample
from wildfire.envs.active_patrol_env import (
    ActiveWildfirePatrolEnv,
    DEFAULT_COARSE_KERNELS,
    VectorizedPatrolEnv,
    build_multiscale_feature_map,
)
from wildfire.models.drl import BaseDRLAgent, build_drl_agent
from wildfire.models.segmentation import FocalDiceLoss, LightweightResUNet
from wildfire.models.tabular import LightGBMFireModel
from wildfire.training.evaluator import compute_binary_metrics, find_optimal_threshold


def _patches_to_tensors(patches: List[PatchSample]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xs = torch.from_numpy(np.stack([p.features for p in patches], axis=0)).float()
    ys = torch.from_numpy(np.stack([p.target for p in patches], axis=0)).float().unsqueeze(1)
    ms = torch.from_numpy(np.stack([p.valid_mask for p in patches], axis=0)).float().unsqueeze(1)
    return xs, ys, ms


def export_unet_to_onnx(model: LightweightResUNet, in_channels: int, onnx_path: Path, patch_size: int = 128) -> None:
    """Export trained ResUNet to ONNX for portable CPU/GPU inference."""
    model_cpu = model.eval().cpu()
    dummy = torch.randn(1, in_channels, patch_size, patch_size, dtype=torch.float32)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = {
        "input_names": ["features"],
        "output_names": ["logits"],
        "dynamic_axes": {"features": {0: "batch", 2: "height", 3: "width"}, "logits": {0: "batch", 2: "height", 3: "width"}},
        "opset_version": 17,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(model_cpu, dummy, str(onnx_path), **export_kwargs)


def train_segmentation_model(
    train_patches: List[PatchSample],
    val_patches: List[PatchSample],
    cfg: dict,
    output_dir: Path,
    device: str = "cpu",
    resume: bool = False,
) -> Dict[str, object]:
    """Train LightweightResUNet with AMP, Focal+Dice loss, Val calibration, and ONNX export."""
    seg_cfg = cfg["segmentation"]
    in_channels = train_patches[0].features.shape[0]
    model = LightweightResUNet(
        in_channels=in_channels,
        base_channels=int(seg_cfg.get("base_channels", 24)),
        use_attention=True,
    ).to(device)

    ckpt_dir = output_dir / "checkpoints" / "res_unet"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if resume and (ckpt_dir / "best.pt").exists():
        model.load_state_dict(torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=True))

    criterion = FocalDiceLoss(
        alpha=float(seg_cfg.get("focal_alpha", 0.75)),
        gamma=float(seg_cfg.get("focal_gamma", 2.0)),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(seg_cfg.get("lr", 1e-3)),
        weight_decay=float(seg_cfg.get("weight_decay", 1e-4)),
    )
    epochs = int(seg_cfg.get("epochs", 25))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    x_tr, y_tr, m_tr = _patches_to_tensors(train_patches)
    train_loader = DataLoader(
        TensorDataset(x_tr, y_tr, m_tr), batch_size=int(seg_cfg.get("batch_size", 8)), shuffle=True
    )

    has_val = len(val_patches) > 0
    if has_val:
        x_val, y_val, m_val = _patches_to_tensors(val_patches)
        val_loader = DataLoader(
            TensorDataset(x_val, y_val, m_val), batch_size=int(seg_cfg.get("batch_size", 8)), shuffle=False
        )
    else:
        val_loader = train_loader

    use_amp = bool(seg_cfg.get("use_amp", True)) and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    writer = SummaryWriter(log_dir=str(output_dir / "runs" / "res_unet"))

    best_pr_auc = -1.0
    best_threshold = 0.5
    history: List[dict] = []

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for bx, by, bm in train_loader:
            bx, by, bm = bx.to(device), by.to(device), bm.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(bx)
                loss = criterion(logits, by, valid_mask=bm)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_loss += float(loss.item())
        scheduler.step()
        tr_loss /= max(len(train_loader), 1)

        model.eval()
        val_probs_list, val_targets_list = [], []
        with torch.no_grad():
            for bx, by, bm in val_loader:
                bx = bx.to(device)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    probs = torch.sigmoid(model(bx))
                valid_idx = bm.numpy().ravel() > 0.5
                val_probs_list.append(probs.cpu().numpy().ravel()[valid_idx])
                val_targets_list.append(by.numpy().ravel()[valid_idx])

        y_val_true = np.concatenate(val_targets_list)
        y_val_prob = np.concatenate(val_probs_list)
        opt_th = find_optimal_threshold(y_val_true, y_val_prob)
        val_metrics = compute_binary_metrics(y_val_true, y_val_prob, threshold=opt_th)

        writer.add_scalar("loss/train", tr_loss, epoch)
        writer.add_scalar("val/pr_auc", val_metrics["pr_auc"], epoch)
        writer.add_scalar("val/f1", val_metrics["f1"], epoch)

        history.append({"epoch": epoch, "train_loss": tr_loss, **val_metrics})
        score = val_metrics["pr_auc"] + 0.25 * val_metrics["f1"]
        if score > best_pr_auc:
            best_pr_auc = score
            best_threshold = opt_th
            torch.save(model.state_dict(), ckpt_dir / "best.pt")

    writer.close()
    model.load_state_dict(torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=True))
    export_unet_to_onnx(model, in_channels, ckpt_dir / "model.onnx", patch_size=int(cfg["data"]["patch_size"]))
    model.to(device)

    meta = {"best_threshold": float(best_threshold), "history": history}
    with open(ckpt_dir / "training_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return {"model": model, "threshold": best_threshold, "history": history, "ckpt_dir": str(ckpt_dir)}


def train_tabular_model(
    train_patches: List[PatchSample],
    val_patches: List[PatchSample],
    feature_names: List[str],
    cfg: dict,
    output_dir: Path,
) -> Dict[str, object]:
    """Train LightGBM pixel-wise baseline and calibrate threshold on Val."""
    tab_cfg = cfg["tabular"]
    lgbm = LightGBMFireModel(
        feature_names=feature_names,
        n_estimators=int(tab_cfg.get("n_estimators", 400)),
        learning_rate=float(tab_cfg.get("learning_rate", 0.05)),
        num_leaves=int(tab_cfg.get("num_leaves", 63)),
        seed=int(cfg["project"]["seed"]),
    )
    importances = lgbm.fit(train_patches, val_patches, max_pixels=int(tab_cfg.get("sample_pixels", 120_000)))

    val_src = val_patches if val_patches else train_patches
    val_masks = np.concatenate([p.valid_mask.ravel() for p in val_src])
    y_val_true = np.concatenate([p.target.ravel() for p in val_src])[val_masks]
    y_val_prob = np.concatenate([lgbm.predict_stack(p.features).ravel() for p in val_src])[val_masks]
    best_th = find_optimal_threshold(y_val_true, y_val_prob)

    ckpt_dir = output_dir / "checkpoints" / "lightgbm"
    lgbm.save(ckpt_dir / "model.pkl")
    with open(ckpt_dir / "feature_importance.json", "w", encoding="utf-8") as f:
        json.dump({"threshold": float(best_th), "importances": importances}, f, indent=2)

    return {"model": lgbm, "threshold": best_th, "importances": importances, "ckpt_dir": str(ckpt_dir)}


def _sample_patch(patches: List[PatchSample], rng: np.random.Generator) -> PatchSample:
    weights = np.array([max(p.fire_ratio, 0.01) for p in patches], dtype=np.float64)
    weights /= weights.sum()
    idx = int(rng.choice(len(patches), p=weights))
    return patches[idx]


def train_drl_model(
    algorithm: str,
    train_patches: List[PatchSample],
    val_patches: List[PatchSample],
    cfg: dict,
    output_dir: Path,
    device: str = "cpu",
    episodes_override: Optional[int] = None,
    resume: bool = False,
) -> Dict[str, object]:
    """Train one of the 4 core DRL agents using VectorizedPatrolEnv (32 parallel UAVs)."""
    drl_cfg = cfg["drl"]
    seed = int(cfg["project"]["seed"])
    base_channels = train_patches[0].features.shape[0]
    in_channels = (1 + len(DEFAULT_COARSE_KERNELS)) * base_channels + 3  # 3-scale pyramid + 3 patrol planes
    obs_patch = int(cfg["data"].get("obs_patch_size", 11))
    max_steps = int(drl_cfg.get("max_steps_per_episode", 160))
    rounds = int(episodes_override if episodes_override is not None else drl_cfg.get("episodes", 40))
    is_cuda = str(device).startswith("cuda")
    num_envs = 32 if is_cuda else 8
    rollout_steps = 48 if is_cuda else 24

    agent: BaseDRLAgent = build_drl_agent(
        algorithm=algorithm,
        in_channels=in_channels,
        device=device,
        gamma=float(drl_cfg.get("gamma", 0.99)),
        gae_lambda=float(drl_cfg.get("gae_lambda", 0.95)),
        entropy_coeff=float(drl_cfg.get("entropy_coeff", 0.02)),
        value_coeff=float(drl_cfg.get("value_coeff", 0.5)),
        lr=float(drl_cfg.get("lr", 4e-4)),
        use_icm=bool(drl_cfg.get("use_icm", True)),
        icm_beta=float(drl_cfg.get("icm_beta", 0.2)),
        intrinsic_scale=float(drl_cfg.get("intrinsic_reward_scale", 0.01)),
        norm_type=str(drl_cfg.get("norm_type", "group")),
        use_attention=bool(drl_cfg.get("use_attention", True)),
    )

    ckpt_dir = output_dir / "checkpoints" / algorithm.lower()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if resume and (ckpt_dir / "best.pt").exists():
        try:
            agent.load(ckpt_dir / "best.pt")
        except RuntimeError:
            pass
        if hasattr(agent, "epsilon"):
            agent.epsilon = max(float(getattr(agent, "epsilon_end", 0.05)), 0.15)
    writer = SummaryWriter(log_dir=str(output_dir / "runs" / algorithm.lower()))

    vec_env = VectorizedPatrolEnv(
        train_patches,
        num_envs=num_envs,
        obs_patch_size=obs_patch,
        max_steps=max_steps,
        seed=seed,
    )
    obs_batch, nav_masks = vec_env.reset()

    best_val_score = -float("inf")
    rewards_history: List[float] = []
    val_src = val_patches if val_patches else train_patches[:4]
    val_mask_flat = np.concatenate([p.valid_mask.ravel() for p in val_src[:6]])

    for rnd in range(1, rounds + 1):
        s_buf, ns_buf, na_buf, da_buf, nm_buf, nlp_buf, dlp_buf, nv_buf, dv_buf, r_buf, dr_buf, d_buf = (
            [], [], [], [], [], [], [], [], [], [], [], []
        )
        round_rew = 0.0

        for step_i in range(rollout_steps):
            navs, dets, nlps, dlps, nvs, dvs, _, _ = agent.select_action_batch(
                obs_batch, nav_masks=nav_masks, deterministic=False
            )
            next_obs, rews, det_rews, dones, next_masks, ep_rews = vec_env.step(navs, dets)

            if hasattr(agent, "store_batch"):
                agent.store_batch(obs_batch, navs, dets, rews, det_rews, next_obs, dones)
                if step_i % 4 == 0:
                    agent.update(updates=2)
            else:
                s_buf.append(obs_batch)
                ns_buf.append(next_obs)
                na_buf.append(navs)
                da_buf.append(dets)
                nm_buf.append(nav_masks)
                nlp_buf.append(nlps)
                dlp_buf.append(dlps)
                nv_buf.append(nvs)
                dv_buf.append(dvs)
                r_buf.append(rews)
                dr_buf.append(det_rews)
                d_buf.append(dones)

            round_rew += float(rews.mean())
            obs_batch = next_obs
            nav_masks = next_masks

        if hasattr(agent, "update_rollout"):
            stats = agent.update_rollout(
                {
                    "states": np.stack(s_buf),
                    "next_states": np.stack(ns_buf),
                    "nav_acts": np.stack(na_buf),
                    "det_acts": np.stack(da_buf),
                    "nav_masks": np.stack(nm_buf),
                    "nav_lps": np.stack(nlp_buf),
                    "det_lps": np.stack(dlp_buf),
                    "nav_vals": np.stack(nv_buf),
                    "det_vals": np.stack(dv_buf),
                    "rewards": np.stack(r_buf),
                    "det_rewards": np.stack(dr_buf),
                    "dones": np.stack(d_buf),
                }
            )
        else:
            stats = agent.update(updates=4)

        rewards_history.append(round_rew)
        writer.add_scalar("train/round_mean_reward", round_rew, rnd)
        if "loss" in stats:
            writer.add_scalar("train/loss", stats["loss"], rnd)

        # Periodic validation checkpointing based on real spatial detection PR-AUC
        if rnd == 1 or rnd % 3 == 0 or rnd == rounds:
            y_vt, y_vp = evaluate_drl_on_patches(agent, val_src[:6], obs_patch=obs_patch, device=device)
            vt_m = y_vt[val_mask_flat]
            vp_m = y_vp[val_mask_flat]
            th = find_optimal_threshold(vt_m, vp_m)
            vm = compute_binary_metrics(vt_m, vp_m, threshold=th)
            score = vm["pr_auc"] + 0.25 * vm["f1"]
            writer.add_scalar("val/pr_auc", vm["pr_auc"], rnd)
            writer.add_scalar("val/f1", vm["f1"], rnd)
            if score > best_val_score:
                best_val_score = score
                agent.save(ckpt_dir / "best.pt")

    writer.close()
    agent.load(ckpt_dir / "best.pt")

    # Fit Validation Temperature Scaling once to calibrate Brier score & threshold stability
    agent.temperature, y_val_true, y_val_prob = _calibrate_drl_temperature(
        agent, val_src[:8], obs_patch=obs_patch, device=device
    )
    agent.save(ckpt_dir / "best.pt")

    val_mask_8 = np.concatenate([p.valid_mask.ravel() for p in val_src[:8]])
    best_th = find_optimal_threshold(y_val_true[val_mask_8], y_val_prob[val_mask_8])

    with open(ckpt_dir / "training_meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "algorithm": algorithm,
                "rounds": rounds,
                "transitions_total": int(rounds * num_envs * rollout_steps),
                "temperature": float(agent.temperature),
                "best_val_score": float(best_val_score),
                "best_threshold": float(best_th),
                "rewards_history": rewards_history,
            },
            f,
            indent=2,
        )

    return {"agent": agent, "threshold": best_th, "rewards_history": rewards_history, "ckpt_dir": str(ckpt_dir)}


@torch.no_grad()
def _collect_drl_outputs(
    agent: BaseDRLAgent,
    patches: List[PatchSample],
    obs_patch: int = 11,
    device: str = "cpu",
    batch_size: int = 1024,
    return_logits: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run unfolded multi-scale inference across patches, returning probabilities or raw logits."""
    half = obs_patch // 2
    all_true, all_out = [], []

    for p in patches:
        ms_stack = build_multiscale_feature_map(p.features)
        x = torch.from_numpy(ms_stack).float().unsqueeze(0).to(device)
        padded = torch.nn.functional.pad(x, (half, half, half, half), mode="replicate")
        unfolded = padded.unfold(2, obs_patch, 1).unfold(3, obs_patch, 1)
        c_ms, h, w = ms_stack.shape
        windows = unfolded.permute(0, 2, 3, 1, 4, 5).reshape(h * w, c_ms, obs_patch, obs_patch)

        extra = agent.in_channels - c_ms
        if extra > 0:
            state_planes = torch.zeros((h * w, extra, obs_patch, obs_patch), device=device, dtype=windows.dtype)
            if extra >= 3:
                state_planes[:, 2].fill_(1.0)
            windows = torch.cat([windows, state_planes], dim=1)

        out_chunks = []
        for i in range(0, windows.shape[0], batch_size):
            chunk = windows[i : i + batch_size]
            res = agent.predict_det_logits(chunk) if return_logits else agent.predict_fire_prob(chunk)
            out_chunks.append(res.cpu().numpy())
        all_out.append(np.concatenate(out_chunks, axis=0))
        all_true.append(p.target.ravel())

    return np.concatenate(all_true), np.concatenate(all_out, axis=0)


def _calibrate_drl_temperature(
    agent: BaseDRLAgent,
    val_patches: List[PatchSample],
    obs_patch: int = 11,
    device: str = "cpu",
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Minimize validation NLL over scalar temperature T and return calibrated probabilities."""
    y_true, logits_all = _collect_drl_outputs(
        agent, val_patches, obs_patch=obs_patch, device=device, return_logits=True
    )
    mask = np.concatenate([p.valid_mask.ravel() for p in val_patches])
    y_bin = (y_true[mask] > 0.5).astype(np.int64)
    best_t = 1.0
    if len(np.unique(y_bin)) >= 2:
        logits_m = torch.from_numpy(logits_all[mask]).float()
        targets_m = torch.from_numpy(y_bin).long()
        best_nll = float("inf")
        for temp in np.linspace(0.4, 3.0, 27):
            nll = float(torch.nn.functional.cross_entropy(logits_m / float(temp), targets_m).item())
            if nll < best_nll:
                best_nll = nll
                best_t = float(temp)

    probs = torch.softmax(torch.from_numpy(logits_all).float() / best_t, dim=-1)[:, 1].numpy()
    return best_t, y_true, probs


@torch.no_grad()
def evaluate_drl_on_patches(
    agent: BaseDRLAgent,
    patches: List[PatchSample],
    obs_patch: int = 11,
    device: str = "cpu",
    batch_size: int = 1024,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast unfold-based multi-scale evaluation for factored DRL agents."""
    return _collect_drl_outputs(
        agent, patches, obs_patch=obs_patch, device=device, batch_size=batch_size, return_logits=False
    )


def load_trained_models(
    cfg: dict,
    output_dir: Path,
    in_channels: int,
    device: str = "cpu",
) -> Dict[str, dict]:
    """Load any existing trained checkpoints (ResUNet, LightGBM, PPO, SAC, A3C, DQN) from output_dir."""
    bundle: Dict[str, dict] = {}
    ckpt_root = output_dir / "checkpoints"

    # ResUNet
    res_ckpt = ckpt_root / "res_unet" / "best.pt"
    if res_ckpt.exists():
        model = LightweightResUNet(
            in_channels=in_channels,
            base_channels=int(cfg["segmentation"].get("base_channels", 24)),
            use_attention=True,
        ).to(device)
        model.load_state_dict(torch.load(res_ckpt, map_location=device, weights_only=True))
        th = 0.5
        meta_p = ckpt_root / "res_unet" / "training_meta.json"
        if meta_p.exists():
            with open(meta_p, "r", encoding="utf-8") as f:
                th = float(json.load(f).get("best_threshold", 0.5))
        bundle["ResUNet"] = {"model": model, "threshold": th, "ckpt_dir": str(ckpt_root / "res_unet")}

    # LightGBM
    lgbm_ckpt = ckpt_root / "lightgbm" / "model.pkl"
    if lgbm_ckpt.exists():
        lgbm = LightGBMFireModel.load(lgbm_ckpt)
        th = 0.5
        imp_p = ckpt_root / "lightgbm" / "feature_importance.json"
        if imp_p.exists():
            with open(imp_p, "r", encoding="utf-8") as f:
                th = float(json.load(f).get("threshold", 0.5))
        bundle["LightGBM"] = {"model": lgbm, "threshold": th, "ckpt_dir": str(ckpt_root / "lightgbm")}

    # DRL Core ((1 + len(DEFAULT_COARSE_KERNELS)) * in_channels multi-scale + 3 dynamic memory/budget planes)
    drl_cfg = cfg["drl"]
    drl_channels = (1 + len(DEFAULT_COARSE_KERNELS)) * in_channels + 3
    for algo in drl_cfg["algorithms"]:
        d_ckpt = ckpt_root / algo.lower() / "best.pt"
        if not d_ckpt.exists():
            continue
        agent = build_drl_agent(
            algorithm=algo,
            in_channels=drl_channels,
            device=device,
            use_icm=bool(drl_cfg.get("use_icm", True)),
            norm_type=str(drl_cfg.get("norm_type", "group")),
            use_attention=bool(drl_cfg.get("use_attention", True)),
        )
        try:
            agent.load(d_ckpt)
        except RuntimeError:
            continue
        th = 0.5
        meta_p = ckpt_root / algo.lower() / "training_meta.json"
        if meta_p.exists():
            with open(meta_p, "r", encoding="utf-8") as f:
                th = float(json.load(f).get("best_threshold", 0.5))
        bundle[algo.upper()] = {"agent": agent, "threshold": th, "ckpt_dir": str(ckpt_root / algo.lower())}

    return bundle
