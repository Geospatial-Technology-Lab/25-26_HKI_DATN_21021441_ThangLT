"""Pytest suite covering data leakage prevention, feature engineering, models, tiled inference, and API."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from wildfire.config import load_yaml_config, seed_everything
from wildfire.data.dataset import generate_synthetic_scene, prepare_spatial_datasets
from wildfire.data.features import compute_terrain_derivatives, get_feature_names
from wildfire.data.scaler import RobustChannelScaler
from wildfire.data.splits import assign_block_splits
from wildfire.envs.active_patrol_env import ActiveWildfirePatrolEnv, DEFAULT_COARSE_KERNELS
from wildfire.envs.fire_spread_sim import FireSpreadSimulator
from wildfire.inference.exporters import export_cog_raster, extract_hotspots_geojson
from wildfire.inference.tiled_predictor import TiledWildfirePredictor
from wildfire.models.drl import build_drl_agent
from wildfire.models.segmentation import FocalDiceLoss, LightweightResUNet


def test_leak_free_feature_names_and_terrain_derivatives():
    names = get_feature_names(include_thermal=False, include_terrain=True, include_landcover=True)
    assert "thermal" not in names
    assert {"slope", "aspect_sin", "aspect_cos", "twi_proxy", "fuel_index"}.issubset(set(names))

    dem = np.linspace(100, 500, 64 * 64, dtype=np.float32).reshape(64, 64)
    # Add outside-shapefile NaN padding — slope along interior border must stay smooth (no cliff)
    dem[:, :10] = np.nan
    deriv = compute_terrain_derivatives(dem, pixel_size_m=30.0)
    assert deriv["slope"].shape == (64, 64)
    assert np.all(np.isnan(deriv["slope"][:, :10]))
    interior_slope = deriv["slope"][:, 10:]
    assert np.all(np.isfinite(interior_slope))
    assert float(interior_slope.max()) < 25.0


def test_spatial_splits_are_disjoint_and_scaler_is_robust():
    masks, blocks = assign_block_splits(256, 256, block_rows=4, block_cols=4, val_ratio=0.2, test_ratio=0.2, seed=42)
    assert len(blocks) == 16
    assert not np.any(masks["train"] & masks["val"])
    assert not np.any(masks["train"] & masks["test"])
    assert not np.any(masks["val"] & masks["test"])
    assert np.all(masks["train"] | masks["val"] | masks["test"])

    arr = np.array([[1.0, 2.0], [3.0, -9999.0]], dtype=np.float32)
    scaler = RobustChannelScaler(quantiles=(0.0, 1.0))
    scaler.fit({"ndmi": arr}, clip_bounds={"ndmi": (-1.0, 5.0)})
    out = scaler.transform_dict({"ndmi": arr})["ndmi"]
    assert np.all(out >= -1.0) and np.all(out <= 1.0)


def test_prepare_spatial_datasets_and_env():
    cfg = load_yaml_config()
    cfg["data"]["patch_size"] = 64
    cfg["data"]["stride"] = 32
    thermal, weather, lc = generate_synthetic_scene(height=256, width=256, seed=7)
    splits, scaler, names, _, _ = prepare_spatial_datasets(
        thermal, weather, lc, np.ones_like(thermal, dtype=bool), cfg
    )
    assert len(splits["train"]) > 0
    sample = splits["train"][0]
    assert sample.features.shape == (len(names), 64, 64)

    # Restrict valid shapefile region to inner polygon mask
    vmask = np.zeros_like(sample.valid_mask)
    vmask[10:54, 10:54] = True
    env = ActiveWildfirePatrolEnv(
        sample.features, sample.target, valid_mask=vmask, obs_patch_size=11, max_steps=20, seed=7
    )
    expected_ch = (1 + len(DEFAULT_COARSE_KERNELS)) * len(names) + 3
    obs, info = env.reset()
    assert obs.shape == (expected_ch, 11, 11)
    assert vmask[env.current_pos]
    for act in range(8):
        obs2, rew, term, trunc, info = env.step(act)
        assert obs2.shape == (expected_ch, 11, 11)
        assert vmask[env.current_pos]
        assert isinstance(rew, float)


@pytest.mark.parametrize("algo", ["ppo", "sac", "a3c", "dqn"])
def test_core_drl_agents_batch1_safe_and_unified_predict(algo: str):
    seed_everything(42)
    c = (1 + len(DEFAULT_COARSE_KERNELS)) * 12 + 3
    agent = build_drl_agent(algo, in_channels=c, device="cpu", use_icm=True)
    obs = np.random.randn(c, 11, 11).astype(np.float32)
    (nav, det), nav_p, det_p = agent.select_action(obs, deterministic=False)
    assert 0 <= nav < 4 and 0 <= det < 2
    assert nav_p.shape == (4,) and det_p.shape == (2,)
    assert np.isclose(nav_p.sum(), 1.0, atol=1e-4)
    assert np.isclose(det_p.sum(), 1.0, atol=1e-4)

    batch = torch.randn(4, c, 11, 11)
    fire_probs = agent.predict_fire_prob(batch)
    assert fire_probs.shape == (4,)
    assert torch.all((fire_probs >= 0.0) & (fire_probs <= 1.0))

    # Dual-stream guarantee: altering patrol memory planes (24:27) must NOT alter fire detection probability
    batch_alt = batch.clone()
    batch_alt[:, -3:] = torch.rand_like(batch_alt[:, -3:])
    fire_probs_alt = agent.predict_fire_prob(batch_alt)
    assert torch.allclose(fire_probs, fire_probs_alt, atol=1e-5)


def test_resunet_loss_tiled_inference_and_exporters(tmp_path: Path):
    c, h, w = 12, 96, 96
    net = LightweightResUNet(in_channels=c, base_channels=8)
    x = torch.randn(2, c, h, w)
    y = (torch.rand(2, 1, h, w) > 0.8).float()
    logits = net(x)
    assert logits.shape == (2, 1, h, w)
    loss = FocalDiceLoss()(logits, y)
    assert torch.isfinite(loss)

    names = [f"ch_{i}" for i in range(c)]
    raw_stack = np.random.randn(c, h, w).astype(np.float32)
    scaler = RobustChannelScaler().fit({n: raw_stack[i] for i, n in enumerate(names)})
    predictor = TiledWildfirePredictor(scaler, names, tile_size=48, halo=8, device="cpu", use_amp=False)
    risk_map = predictor.predict_array(raw_stack, predictor.make_unet_fn(net))
    assert risk_map.shape == (h, w)
    assert np.all((risk_map >= 0.0) & (risk_map <= 1.0))

    cog_path = export_cog_raster(risk_map, None, tmp_path / "risk.tif")
    gj_path = extract_hotspots_geojson(risk_map, threshold=0.3, output_path=tmp_path / "hotspots.geojson", min_pixels=4)
    assert cog_path.exists()
    assert gj_path.exists()


def test_fire_spread_simulator_and_api_health():
    fuel = np.full((32, 32), 0.9, dtype=np.float32)
    sim = FireSpreadSimulator(fuel_index=fuel, wind_direction_deg=45.0, base_spread_prob=0.5, seed=42)
    history = sim.simulate([(16, 16)], steps=10)
    assert len(history) == 11
    assert int(np.sum(history[-1] > 0)) > 1

    from fastapi.testclient import TestClient
    from api.main import app

    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert client.get("/", follow_redirects=False).status_code == 307
    assert "sac" in client.get("/api/v1/models").json()["drl_core"]
    assert "wind_direction_deg" in client.get("/api/v1/wind").json()
    assert client.get("/api/v1/firms").json()["type"] == "FeatureCollection"
    assert client.get("/api/v1/boundary").json()["type"] == "FeatureCollection"
    assert "patrol_kpis" in client.get("/api/v1/patrol-kpis").json()
    assert "multiseed" in client.get("/api/v1/multiseed").json()


def test_selective_training_resume_and_inference_only(tmp_path: Path, monkeypatch):
    from wildfire.pipeline import run_prediction_pipeline, run_training_pipeline
    import wildfire.pipeline as pl

    cfg = load_yaml_config()
    cfg["project"]["output_dir"] = str(tmp_path)
    cfg["data"]["patch_size"] = 64
    cfg["data"]["stride"] = 32
    monkeypatch.setattr(pl, "load_yaml_config", lambda *_args, **_kwargs: cfg)

    class _TmpPaths:
        root = tmp_path
        thermal_raw = tmp_path / "none.tif"
        landcover_raw = tmp_path / "none_lc.tif"
        landcover_aligned = tmp_path / "none_lc_a.tif"
        weather_raw = {}
        weather_aligned = {}
        firms_csv = tmp_path / "firms.csv"
        output_dir = tmp_path

    monkeypatch.setattr(pl, "PlatformPaths", lambda: _TmpPaths())

    # 1. Selective train only res_unet + ppo
    res1 = run_training_pipeline(
        use_synthetic=True, epochs=1, episodes=2, device="cpu", models=["res_unet", "ppo"]
    )
    assert set(res1["trained_models"]) == {"ppo", "res_unet"}
    assert (tmp_path / "checkpoints" / "res_unet" / "best.pt").exists()
    assert (tmp_path / "checkpoints" / "ppo" / "best.pt").exists()

    # 2. Resume train only dqn while keeping res_unet + ppo in benchmark
    res2 = run_training_pipeline(
        use_synthetic=True, episodes=2, device="cpu", models=["dqn"], resume=True
    )
    bench_models = {row["model"] for row in res2["benchmark"]}
    assert {"ResUNet", "PPO", "DQN"}.issubset(bench_models)
    assert (tmp_path / "patrol_kpis.csv").exists()
    assert any(row["model"] == "DQN" for row in res2["patrol_kpis"])

    # 3. Inference-only predict without retraining
    pred_res = run_prediction_pipeline(model_name="res_unet", use_synthetic=True, device="cpu")
    assert Path(pred_res["cog_path"]).exists()
    assert Path(pred_res["binary_cog_path"]).exists()
    assert Path(pred_res["confusion_cog_path"]).exists()
    assert Path(pred_res["geojson_path"]).exists()


def test_firms_rasterization_and_hybrid_target(tmp_path: Path):
    import pandas as pd
    from wildfire.data.dataset import compute_target_mask
    from wildfire.data.firms_fetcher import rasterize_firms_hotspots

    arr = np.random.rand(64, 64).astype(np.float32)
    cog = export_cog_raster(arr, None, tmp_path / "ref.tif")

    # Convert center pixel to WGS84 for synthetic FIRMS point
    import rasterio
    from rasterio.warp import transform

    with rasterio.open(cog) as src:
        gx, gy = src.transform @ (32.0, 32.0)
        lons, lats = transform(src.crs, "EPSG:4326", [gx], [gy])

    df_firms = pd.DataFrame({"latitude": lats, "longitude": lons})
    f_mask = rasterize_firms_hotspots(df_firms, cog, buffer_pixels=1, out_shape=(32, 32))
    assert f_mask.shape == (32, 32)
    assert f_mask.sum() > 0

    vm = np.ones((32, 32), dtype=bool)
    th = np.zeros((32, 32), dtype=np.float32)
    th[2:5, 2:5] = 80.0
    only_firms = compute_target_mask(th, vm, mode="firms", firms_mask=f_mask)
    hybrid = compute_target_mask(th, vm, mode="hybrid", firms_mask=f_mask)
    assert only_firms.sum() == f_mask.sum()
    assert hybrid.sum() > f_mask.sum()


def test_multiseed_benchmark_and_onnx_zero_tracer_warnings(tmp_path: Path, monkeypatch):
    import warnings
    from wildfire.pipeline import run_multiseed_benchmark
    from wildfire.training.trainer import export_unet_to_onnx
    import wildfire.pipeline as pl

    net = LightweightResUNet(in_channels=12, base_channels=8)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always", category=torch.jit.TracerWarning)
        export_unet_to_onnx(net, in_channels=12, onnx_path=tmp_path / "unet.onnx", patch_size=64)
    wildfire_tracer_warnings = [w for w in ws if "segmentation.py" in str(w.filename)]
    assert len(wildfire_tracer_warnings) == 0

    cfg = load_yaml_config()
    cfg["project"]["output_dir"] = str(tmp_path)
    cfg["data"]["patch_size"] = 64
    cfg["data"]["stride"] = 32
    monkeypatch.setattr(pl, "load_yaml_config", lambda *_args, **_kwargs: cfg)

    class _TmpPaths:
        root = tmp_path
        thermal_raw = tmp_path / "none.tif"
        landcover_raw = tmp_path / "none_lc.tif"
        landcover_aligned = tmp_path / "none_lc_a.tif"
        weather_raw = {}
        weather_aligned = {}
        firms_csv = tmp_path / "firms.csv"
        output_dir = tmp_path

    monkeypatch.setattr(pl, "PlatformPaths", lambda: _TmpPaths())

    ms_res = run_multiseed_benchmark(
        seeds=(11, 22), use_synthetic=True, episodes=1, device="cpu", models=["lightgbm"]
    )
    assert (tmp_path / "multiseed_summary.csv").exists()
    assert ms_res["summary"][0]["num_seeds"] == 2
    assert "pr_auc_mean" in ms_res["summary"][0] and "pr_auc_std" in ms_res["summary"][0]
