"""Systematized pipeline orchestration: fetch-data, align, train (selective/resume), evaluate, predict, simulate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from wildfire.config import PlatformPaths, load_yaml_config, seed_everything
from wildfire.data.alignment import align_all_rasters
from wildfire.data.boundary import extract_boundary_geojson
from wildfire.data.dataset import (
    compute_target_mask,
    generate_synthetic_scene,
    prepare_spatial_datasets,
    read_windowed_rasters,
)
from wildfire.data.features import build_feature_stack, get_feature_names
from wildfire.data.firms_fetcher import (
    fetch_nasa_firms_csv,
    fetch_open_meteo_wind_direction,
    rasterize_firms_hotspots,
)
from wildfire.data.scaler import RobustChannelScaler
from wildfire.envs.fire_spread_sim import FireSpreadSimulator
from wildfire.inference.exporters import (
    export_classification_cogs,
    export_cog_raster,
    extract_hotspots_geojson,
)
from wildfire.inference.tiled_predictor import TiledWildfirePredictor
from wildfire.training.evaluator import evaluate_all_models, evaluate_patrol_kpis
from wildfire.training.trainer import (
    load_trained_models,
    train_drl_model,
    train_segmentation_model,
    train_tabular_model,
)
from wildfire.viz.animations import animate_fire_spread, animate_uav_patrol
from wildfire.viz.plots import (
    plot_benchmark_comparison,
    plot_drl_saliency,
    plot_drl_training_curves,
    plot_prediction_panel,
    plot_spatial_split_map,
)


ALL_MODEL_KEYS = ["res_unet", "lightgbm", "ppo", "sac", "a3c", "dqn"]


def _load_scene(
    cfg: dict,
    paths: PlatformPaths,
    use_synthetic: bool = False,
    downsample: int = 16,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Optional[np.ndarray], np.ndarray, Optional[Path], Optional[np.ndarray], float]:
    """Load either synthetic scene or real GeoTIFF rasters (preferring aligned files)."""
    if use_synthetic:
        thermal, weather, landcover = generate_synthetic_scene(
            height=384, width=384, seed=int(cfg["project"]["seed"])
        )
        return thermal, weather, landcover, np.ones_like(thermal, dtype=bool), None, None, 30.0

    if not paths.thermal_raw.exists():
        raise FileNotFoundError(f"Thermal raster not found: {paths.thermal_raw}")

    if not paths.boundary_vector.exists():
        extract_boundary_geojson(paths.thermal_raw, paths.boundary_vector, downsample=16)

    w_paths = {
        k: (v if v.exists() else paths.weather_raw[k])
        for k, v in paths.weather_aligned.items()
    }
    lc_path = paths.landcover_aligned if paths.landcover_aligned.exists() else paths.landcover_raw
    thermal, weather, landcover, valid_mask = read_windowed_rasters(
        thermal_path=paths.thermal_raw,
        weather_paths=w_paths,
        landcover_path=lc_path,
        boundary_vector=paths.boundary_vector,
        stride_downsample=max(1, downsample),
    )

    firms_mask: Optional[np.ndarray] = None
    if paths.firms_csv.exists():
        import pandas as pd

        firms_df = pd.read_csv(paths.firms_csv)
        firms_mask = rasterize_firms_hotspots(
            firms_df=firms_df,
            raster_path=paths.thermal_raw,
            buffer_pixels=max(1, 2 if downsample >= 8 else 4),
            out_shape=thermal.shape,
        )

    return thermal, weather, landcover, valid_mask, paths.thermal_raw, firms_mask, 30.0 * max(1, downsample)


def _resolve_wind_direction(cfg: dict, out_dir: Path, override_deg: Optional[float] = None) -> float:
    if override_deg is not None:
        return float(override_deg)
    wind_dir_deg = float(cfg["simulation"].get("wind_direction_deg", 45.0))
    wind_meta_path = out_dir / "external_wind_metadata.json"
    if wind_meta_path.exists():
        with open(wind_meta_path, "r", encoding="utf-8") as f:
            wind_dir_deg = float(json.load(f).get("wind_direction_deg", wind_dir_deg))
    return wind_dir_deg


def run_alignment_pipeline(config_path: Optional[str] = None) -> dict:
    cfg = load_yaml_config(config_path)
    paths = PlatformPaths()
    report_path = paths.output_dir / "alignment_audit.json"
    return align_all_rasters(
        thermal_ref_path=paths.thermal_raw,
        landcover_raw_path=paths.landcover_raw,
        weather_raw_paths=paths.weather_raw,
        landcover_aligned_path=paths.landcover_aligned,
        weather_aligned_paths=paths.weather_aligned,
        clip_bounds={k: tuple(v) for k, v in (cfg["data"].get("clip_bounds") or {}).items()},
        report_path=report_path,
    )


def run_fetch_external_data(
    firms_key: Optional[str] = None,
    start_date: str = "2024-03-01",
    end_date: str = "2024-03-07",
) -> dict:
    """Fetch Open-Meteo wind direction and (optionally) NASA FIRMS active fire hotspots."""
    paths = PlatformPaths()
    if not paths.thermal_raw.exists():
        raise FileNotFoundError(f"Reference thermal raster not found: {paths.thermal_raw}")

    result: dict = {}
    wind_info = fetch_open_meteo_wind_direction(paths.thermal_raw, start_date=start_date, end_date=end_date)
    result["open_meteo_wind"] = wind_info

    wind_meta_path = paths.output_dir / "external_wind_metadata.json"
    wind_meta_path.parent.mkdir(parents=True, exist_ok=True)
    with open(wind_meta_path, "w", encoding="utf-8") as f:
        json.dump(wind_info, f, indent=2)

    if firms_key:
        df_firms = fetch_nasa_firms_csv(paths.thermal_raw, map_key=firms_key, save_path=paths.firms_csv)
        result["firms_hotspots_count"] = int(len(df_firms))
        result["firms_source"] = "nasa-firms-api-key"
    else:
        try:
            df_firms = fetch_nasa_firms_csv(paths.thermal_raw, map_key=None, save_path=paths.firms_csv)
            result["firms_hotspots_count"] = int(len(df_firms))
            result["firms_source"] = "nasa-firms-public-se-asia-7d"
            if df_firms.empty:
                result["firms_note"] = (
                    "0 active fires in public 7-day SE Asia feed for study bbox right now; "
                    "pass --firms-key (FIRMS_MAP_KEY) to query historical archive dates."
                )
        except Exception as exc:
            result["firms_hotspots_count"] = 0
            result["firms_note"] = f"Public FIRMS fallback failed ({exc}); provide FIRMS_MAP_KEY."
    return result


def run_training_pipeline(
    config_path: Optional[str] = None,
    use_synthetic: bool = False,
    downsample: int = 16,
    episodes: Optional[int] = None,
    epochs: Optional[int] = None,
    device: Optional[str] = None,
    models: Optional[List[str]] = None,
    resume: bool = False,
) -> Dict[str, object]:
    """
    Train all or a selected subset of models (res_unet, lightgbm, ppo, sac, a3c, dqn)
    on a leak-free Spatial Split, merging with any existing checkpoints for unified benchmarking.
    """
    import torch

    cfg = load_yaml_config(config_path)
    seed_everything(int(cfg["project"]["seed"]))
    paths = PlatformPaths()
    out_dir = paths.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if epochs is not None:
        cfg["segmentation"]["epochs"] = int(epochs)

    requested = {m.strip().lower() for m in (models or ["all"])}
    if "all" in requested:
        selected = set(ALL_MODEL_KEYS)
    else:
        unknown = requested - set(ALL_MODEL_KEYS)
        if unknown:
            raise ValueError(f"Unknown models: {sorted(unknown)}. Valid options: {ALL_MODEL_KEYS}")
        selected = requested

    thermal, weather, landcover, valid_mask, ref_raster_path, firms_mask, pixel_size_m = _load_scene(
        cfg, paths, use_synthetic=use_synthetic, downsample=downsample
    )

    splits, scaler, feature_names, blocks, target_map = prepare_spatial_datasets(
        thermal=thermal,
        weather=weather,
        landcover=landcover,
        valid_mask=valid_mask,
        cfg=cfg,
        firms_mask=firms_mask,
        pixel_size_m=pixel_size_m,
    )

    scaler.save(out_dir / "scaler.json")
    with open(out_dir / "feature_names.json", "w", encoding="utf-8") as f:
        json.dump(feature_names, f, indent=2)

    train_patches, val_patches, test_patches = splits["train"], splits["val"], splits["test"]
    if not train_patches:
        raise RuntimeError("No valid training patches generated. Check patch_size or valid_mask.")

    plot_spatial_split_map(
        target_map,
        blocks,
        out_dir / "visuals" / "spatial_split_map.png",
        valid_mask=valid_mask,
        dem=weather.get("dem"),
    )

    in_channels = len(feature_names)
    # Preload existing checkpoints so partial --models runs preserve full benchmark table
    models_bundle = load_trained_models(cfg, out_dir, in_channels=in_channels, device=device)

    if "res_unet" in selected:
        models_bundle["ResUNet"] = train_segmentation_model(
            train_patches, val_patches, cfg, out_dir, device=device, resume=resume
        )

    if "lightgbm" in selected:
        models_bundle["LightGBM"] = train_tabular_model(
            train_patches, val_patches, feature_names, cfg, out_dir
        )

    for algo in cfg["drl"]["algorithms"]:
        if algo.lower() in selected:
            models_bundle[algo.upper()] = train_drl_model(
                algorithm=algo,
                train_patches=train_patches,
                val_patches=val_patches,
                cfg=cfg,
                output_dir=out_dir,
                device=device,
                episodes_override=episodes,
                resume=resume,
            )

    eval_patches = test_patches if test_patches else val_patches
    df_bench = evaluate_all_models(
        test_patches=eval_patches,
        models_bundle=models_bundle,
        obs_patch=int(cfg["data"]["obs_patch_size"]),
        device=device,
        output_dir=out_dir,
    )
    df_patrol = evaluate_patrol_kpis(
        test_patches=eval_patches,
        models_bundle=models_bundle,
        obs_patch=int(cfg["data"]["obs_patch_size"]),
        device=device,
        seed=int(cfg["project"]["seed"]),
        output_dir=out_dir,
    )
    if not df_bench.empty:
        plot_benchmark_comparison(df_bench, out_dir / "visuals" / "benchmark_comparison.png")

    sample_patch = max((test_patches or train_patches), key=lambda p: p.fire_ratio)

    # Export spatial risk products using top-scoring DRL agent (or ResUNet if DRL absent)
    drl_candidates = [m for m in ("SAC", "PPO", "DQN", "A3C") if m in models_bundle]
    best_model_key = None
    if not df_bench.empty:
        drl_rows = df_bench[df_bench["model"].isin(drl_candidates)]
        if not drl_rows.empty:
            best_model_key = str(drl_rows.iloc[0]["model"])
    if best_model_key is None:
        best_model_key = drl_candidates[0] if drl_candidates else ("ResUNet" if "ResUNet" in models_bundle else None)

    # Remove stale legacy ResUNet saliency / outdated UAV GIFs so visuals/ & animations/ stay clean
    stale_saliency = out_dir / "visuals" / "res_unet_saliency.png"
    if stale_saliency.exists():
        stale_saliency.unlink()
    plot_drl_training_curves(out_dir, out_dir / "visuals" / "drl_training_curves.png")

    if best_model_key is not None and "agent" in models_bundle[best_model_key]:
        plot_drl_saliency(
            models_bundle[best_model_key]["agent"],
            sample_patch.features,
            feature_names,
            out_dir / "visuals" / "drl_feature_saliency.png",
            device=device,
        )

    if best_model_key is not None:
        _export_risk_products(
            cfg=cfg,
            out_dir=out_dir,
            scaler=scaler,
            feature_names=feature_names,
            weather=weather,
            landcover=landcover,
            thermal=thermal,
            valid_mask=valid_mask,
            target_map=target_map,
            ref_raster_path=ref_raster_path,
            pixel_size_m=pixel_size_m,
            model_entry=models_bundle[best_model_key],
            model_name=best_model_key.lower(),
            device=device,
        )

    # Animations (prefer best-scoring DRL agent for UAV patrol)
    _generate_animations(
        cfg,
        out_dir,
        models_bundle,
        sample_patch,
        feature_names,
        patrol_model=(best_model_key or "sac").lower(),
    )

    return {
        "output_dir": str(out_dir),
        "trained_models": sorted(selected),
        "resume": resume,
        "benchmark": df_bench.to_dict(orient="records") if not df_bench.empty else [],
        "patrol_kpis": df_patrol.to_dict(orient="records") if not df_patrol.empty else [],
        "num_train_patches": len(train_patches),
        "num_val_patches": len(val_patches),
        "num_test_patches": len(test_patches),
    }


def _export_risk_products(
    cfg: dict,
    out_dir: Path,
    scaler: RobustChannelScaler,
    feature_names: List[str],
    weather: Dict[str, np.ndarray],
    landcover: Optional[np.ndarray],
    thermal: np.ndarray,
    valid_mask: np.ndarray,
    target_map: np.ndarray,
    ref_raster_path: Optional[Path],
    pixel_size_m: float,
    model_entry: dict,
    model_name: str,
    device: str,
    threshold_override: Optional[float] = None,
) -> dict:
    raw_stack, _ = build_feature_stack(
        weather=weather,
        landcover=landcover,
        thermal=thermal if cfg["data"].get("include_thermal_input", False) else None,
        include_thermal=bool(cfg["data"].get("include_thermal_input", False)),
        include_terrain=bool(cfg["features"].get("include_terrain_derivatives", True)),
        include_landcover=bool(cfg["features"].get("include_landcover_features", True)),
        pixel_size_m=pixel_size_m,
    )
    predictor = TiledWildfirePredictor(
        scaler=scaler,
        feature_names=feature_names,
        tile_size=int(cfg["inference"]["tile_size"]),
        halo=int(cfg["inference"]["halo"]),
        device=device,
        use_amp=bool(cfg["inference"]["use_amp"]),
    )

    key = model_name.lower()
    if key == "res_unet":
        pred_fn = predictor.make_unet_fn(model_entry["model"])
    elif key == "lightgbm":
        pred_fn = predictor.make_lgbm_fn(model_entry["model"])
    else:
        pred_fn = predictor.make_drl_fn(
            model_entry["agent"], obs_patch=int(cfg["data"]["obs_patch_size"])
        )

    risk_map = predictor.predict_array(raw_stack, pred_fn)
    risk_map_masked = np.where(valid_mask, risk_map, 0.0).astype(np.float32)

    threshold = float(threshold_override if threshold_override is not None else model_entry.get("threshold", 0.5))
    cogs = export_classification_cogs(
        risk_map=risk_map_masked,
        ground_truth=target_map,
        valid_mask=valid_mask,
        threshold=threshold,
        ref_raster_path=ref_raster_path,
        products_dir=out_dir / "products",
    )
    gj_path = extract_hotspots_geojson(
        risk_map_masked,
        threshold=threshold,
        output_path=out_dir / "products" / "wildfire_hotspots.geojson",
        ref_raster_path=ref_raster_path,
        min_pixels=int(cfg["inference"]["min_hotspot_pixels"]),
    )
    panel_path = plot_prediction_panel(
        risk_map_masked,
        target_map,
        threshold,
        out_dir / "visuals" / "risk_prediction_panel.png",
        title=f"Wildfire Risk Map ({model_name.upper()}) vs Ground Truth",
        valid_mask=valid_mask,
        dem=weather.get("dem"),
    )
    return {
        "model": model_name,
        "threshold": threshold,
        "cog_path": str(cogs["risk_cog"]),
        "binary_cog_path": str(cogs["binary_cog"]),
        "confusion_cog_path": str(cogs["confusion_cog"]),
        "geojson_path": str(gj_path),
        "panel_path": str(panel_path),
    }


def _generate_animations(
    cfg: dict,
    out_dir: Path,
    models_bundle: Dict[str, dict],
    sample_patch,
    feature_names: List[str],
    patrol_model: str = "ppo",
    wind_dir_override: Optional[float] = None,
    steps_override: Optional[int] = None,
) -> Dict[str, str]:
    anims: Dict[str, str] = {}
    agent_entry = models_bundle.get(patrol_model.upper()) or models_bundle.get("SAC") or models_bundle.get("PPO")
    if agent_entry is not None and "agent" in agent_entry:
        uav_gif = animate_uav_patrol(
            agent=agent_entry["agent"],
            feature_stack=sample_patch.features,
            ground_truth=sample_patch.target,
            output_gif=out_dir / "animations" / f"uav_patrol_{agent_entry['agent'].name}.gif",
            valid_mask=sample_patch.valid_mask,
            feature_names=feature_names,
            det_threshold=float(agent_entry.get("threshold", 0.5)),
            obs_patch_size=int(cfg["data"]["obs_patch_size"]),
            max_steps=100,
            seed=int(cfg["project"]["seed"]),
        )
        anims["uav_patrol_gif"] = str(uav_gif)

    sim_cfg = cfg["simulation"]
    wind_dir_deg = _resolve_wind_direction(cfg, out_dir, wind_dir_override)
    steps = int(steps_override if steps_override is not None else sim_cfg.get("steps", 60))

    h_s, w_s = sample_patch.target.shape
    fuel_idx = sample_patch.features[feature_names.index("fuel_index")] * 0.5 + 0.5 if "fuel_index" in feature_names else np.full((h_s, w_s), 0.75, dtype=np.float32)
    moist_idx = sample_patch.features[feature_names.index("ndmi")] * 0.5 + 0.5 if "ndmi" in feature_names else np.full((h_s, w_s), 0.3, dtype=np.float32)
    wind_idx = sample_patch.features[feature_names.index("wind_speed")] * 0.5 + 0.5 if "wind_speed" in feature_names else np.full((h_s, w_s), 0.5, dtype=np.float32)
    slope_idx = (sample_patch.features[feature_names.index("slope")] * 0.5 + 0.5) * 35.0 if "slope" in feature_names else None
    asp_sin = sample_patch.features[feature_names.index("aspect_sin")] if "aspect_sin" in feature_names else None
    asp_cos = sample_patch.features[feature_names.index("aspect_cos")] if "aspect_cos" in feature_names else None

    sim = FireSpreadSimulator(
        fuel_index=fuel_idx,
        moisture_index=moist_idx,
        wind_speed=wind_idx,
        slope_deg=slope_idx,
        aspect_sin=asp_sin,
        aspect_cos=asp_cos,
        valid_mask=sample_patch.valid_mask,
        wind_direction_deg=wind_dir_deg,
        base_spread_prob=float(sim_cfg.get("base_spread_prob", 0.24)),
        seed=int(cfg["project"]["seed"]),
    )
    fire_pts = np.argwhere(sample_patch.target > 0.5)
    ignitions = [(int(fire_pts[0][0]), int(fire_pts[0][1]))] if len(fire_pts) > 0 else [(h_s // 2, w_s // 2)]
    spread_history = sim.simulate(ignitions, steps=steps)
    spread_gif = animate_fire_spread(
        spread_history,
        terrain_bg=sample_patch.features[feature_names.index("dem")] if "dem" in feature_names else None,
        output_gif=out_dir / "animations" / "fire_spread_simulation.gif",
        wind_direction_deg=wind_dir_deg,
    )
    anims["fire_spread_gif"] = str(spread_gif)
    return anims


def run_evaluate_pipeline(
    config_path: Optional[str] = None,
    use_synthetic: bool = False,
    downsample: int = 16,
    device: Optional[str] = None,
) -> dict:
    """Evaluate all saved checkpoints on Spatial Test Split without retraining."""
    import torch

    cfg = load_yaml_config(config_path)
    paths = PlatformPaths()
    out_dir = paths.output_dir
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    thermal, weather, landcover, valid_mask, _, firms_mask, pixel_size_m = _load_scene(
        cfg, paths, use_synthetic=use_synthetic, downsample=downsample
    )
    splits, _, feature_names, blocks, target_map = prepare_spatial_datasets(
        thermal, weather, landcover, valid_mask, cfg, firms_mask=firms_mask, pixel_size_m=pixel_size_m
    )
    models_bundle = load_trained_models(cfg, out_dir, in_channels=len(feature_names), device=device)
    if not models_bundle:
        raise RuntimeError(f"No trained checkpoints found in {out_dir / 'checkpoints'}. Run `wildfire train` first.")

    plot_spatial_split_map(
        target_map,
        blocks,
        out_dir / "visuals" / "spatial_split_map.png",
        valid_mask=valid_mask,
        dem=weather.get("dem"),
    )

    eval_patches = splits["test"] or splits["val"]
    df_bench = evaluate_all_models(
        test_patches=eval_patches,
        models_bundle=models_bundle,
        obs_patch=int(cfg["data"]["obs_patch_size"]),
        device=device,
        output_dir=out_dir,
    )
    df_patrol = evaluate_patrol_kpis(
        test_patches=eval_patches,
        models_bundle=models_bundle,
        obs_patch=int(cfg["data"]["obs_patch_size"]),
        device=device,
        seed=int(cfg["project"]["seed"]),
        output_dir=out_dir,
    )
    if not df_bench.empty:
        plot_benchmark_comparison(df_bench, out_dir / "visuals" / "benchmark_comparison.png")
    plot_drl_training_curves(out_dir, out_dir / "visuals" / "drl_training_curves.png")
    stale_saliency = out_dir / "visuals" / "res_unet_saliency.png"
    if stale_saliency.exists():
        stale_saliency.unlink()
    drl_top = next((m for m in (df_bench["model"].tolist() if not df_bench.empty else ["SAC", "DQN", "PPO", "A3C"]) if m in models_bundle and "agent" in models_bundle[m]), None)
    if drl_top is not None and eval_patches:
        best_patch = max(eval_patches, key=lambda p: p.fire_ratio)
        plot_drl_saliency(
            models_bundle[drl_top]["agent"],
            best_patch.features,
            feature_names,
            out_dir / "visuals" / "drl_feature_saliency.png",
            device=device,
        )
    return {
        "benchmark": df_bench.to_dict(orient="records") if not df_bench.empty else [],
        "patrol_kpis": df_patrol.to_dict(orient="records") if not df_patrol.empty else [],
    }


def run_prediction_pipeline(
    config_path: Optional[str] = None,
    model_name: str = "res_unet",
    use_synthetic: bool = False,
    downsample: int = 16,
    threshold: Optional[float] = None,
    device: Optional[str] = None,
) -> dict:
    """Run inference-only tiled prediction + COG/GeoJSON export using saved checkpoints and scaler.json."""
    import torch

    cfg = load_yaml_config(config_path)
    paths = PlatformPaths()
    out_dir = paths.output_dir
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    scaler_path = out_dir / "scaler.json"
    feat_path = out_dir / "feature_names.json"
    if not scaler_path.exists() or not feat_path.exists():
        raise FileNotFoundError("scaler.json or feature_names.json missing. Run `wildfire train` first.")

    scaler = RobustChannelScaler.load(scaler_path)
    with open(feat_path, "r", encoding="utf-8") as f:
        feature_names = json.load(f)

    models_bundle = load_trained_models(cfg, out_dir, in_channels=len(feature_names), device=device)
    lookup = {k.lower().replace("_", ""): v for k, v in models_bundle.items()}
    norm_name = model_name.lower().replace("_", "")
    if norm_name not in lookup:
        raise ValueError(f"Model '{model_name}' not found in trained checkpoints: {list(models_bundle.keys())}")

    thermal, weather, landcover, valid_mask, ref_raster_path, firms_mask, pixel_size_m = _load_scene(
        cfg, paths, use_synthetic=use_synthetic, downsample=downsample
    )
    tgt_cfg = cfg["data"]["target"]
    target_map = compute_target_mask(
        thermal=thermal,
        valid_mask=valid_mask,
        mode=str(tgt_cfg.get("mode", "thermal_anomaly")),
        thermal_quantile=float(tgt_cfg.get("thermal_quantile", 0.92)),
        thermal_z_threshold=float(tgt_cfg.get("thermal_z_threshold", 1.5)),
        firms_mask=firms_mask,
    )

    return _export_risk_products(
        cfg=cfg,
        out_dir=out_dir,
        scaler=scaler,
        feature_names=feature_names,
        weather=weather,
        landcover=landcover,
        thermal=thermal,
        valid_mask=valid_mask,
        target_map=target_map,
        ref_raster_path=ref_raster_path,
        pixel_size_m=pixel_size_m,
        model_entry=lookup[norm_name],
        model_name=model_name.lower(),
        device=device,
        threshold_override=threshold,
    )


def run_simulation_pipeline(
    config_path: Optional[str] = None,
    patrol_model: str = "ppo",
    wind_dir_deg: Optional[float] = None,
    steps: Optional[int] = None,
    use_synthetic: bool = False,
    downsample: int = 16,
    device: Optional[str] = None,
) -> dict:
    """Generate UAV Patrol & Dynamic Fire Spread animations from saved checkpoints."""
    import torch

    cfg = load_yaml_config(config_path)
    paths = PlatformPaths()
    out_dir = paths.output_dir
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    thermal, weather, landcover, valid_mask, _, firms_mask, pixel_size_m = _load_scene(
        cfg, paths, use_synthetic=use_synthetic, downsample=downsample
    )
    splits, _, feature_names, _, _ = prepare_spatial_datasets(
        thermal, weather, landcover, valid_mask, cfg, firms_mask=firms_mask, pixel_size_m=pixel_size_m
    )
    models_bundle = load_trained_models(cfg, out_dir, in_channels=len(feature_names), device=device)
    eval_pool = splits["test"] or splits["val"] or splits["train"]
    # Pick the richest fire-containing patch for illustrative simulation
    sample_patch = max(eval_pool, key=lambda p: p.fire_ratio)
    return _generate_animations(
        cfg,
        out_dir,
        models_bundle,
        sample_patch,
        feature_names,
        patrol_model=patrol_model,
        wind_dir_override=wind_dir_deg,
        steps_override=steps,
    )


def run_multiseed_benchmark(
    config_path: Optional[str] = None,
    seeds: Tuple[int, ...] = (42, 123, 777),
    use_synthetic: bool = False,
    downsample: int = 16,
    episodes: Optional[int] = None,
    epochs: Optional[int] = None,
    device: Optional[str] = None,
    models: Optional[List[str]] = None,
) -> Dict[str, object]:
    """
    Evaluate model stability across multiple random seeds on a fixed Spatial Test Split,
    aggregating mean +/- std metrics to outputs/multiseed_summary.{csv,json}.
    """
    import copy
    import pandas as pd
    import torch

    base_cfg = load_yaml_config(config_path)
    paths = PlatformPaths()
    out_dir = paths.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if epochs is not None:
        base_cfg["segmentation"]["epochs"] = int(epochs)

    requested = {m.strip().lower() for m in (models or ["all"])}
    selected = set(ALL_MODEL_KEYS) if "all" in requested else requested

    thermal, weather, landcover, valid_mask, _, firms_mask, pixel_size_m = _load_scene(
        base_cfg, paths, use_synthetic=use_synthetic, downsample=downsample
    )
    # Keep the Spatial Test Split constant across seeds for apples-to-apples stability assessment
    splits, _, feature_names, _, _ = prepare_spatial_datasets(
        thermal, weather, landcover, valid_mask, base_cfg, firms_mask=firms_mask, pixel_size_m=pixel_size_m
    )
    train_patches, val_patches, test_patches = splits["train"], splits["val"], splits["test"]
    eval_patches = test_patches if test_patches else val_patches

    all_bench_rows, all_patrol_rows = [], []
    for s in seeds:
        seed_everything(int(s))
        cfg_s = copy.deepcopy(base_cfg)
        cfg_s["project"]["seed"] = int(s)
        seed_dir = out_dir / "multiseed" / f"seed_{int(s)}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        bundle: Dict[str, dict] = {}

        if "res_unet" in selected:
            bundle["ResUNet"] = train_segmentation_model(
                train_patches, val_patches, cfg_s, seed_dir, device=device
            )
        if "lightgbm" in selected:
            bundle["LightGBM"] = train_tabular_model(
                train_patches, val_patches, feature_names, cfg_s, seed_dir
            )
        for algo in cfg_s["drl"]["algorithms"]:
            if algo.lower() in selected:
                bundle[algo.upper()] = train_drl_model(
                    algo, train_patches, val_patches, cfg_s, seed_dir, device=device, episodes_override=episodes
                )

        df_b = evaluate_all_models(eval_patches, bundle, obs_patch=int(cfg_s["data"]["obs_patch_size"]), device=device)
        if not df_b.empty:
            df_b["seed"] = int(s)
            all_bench_rows.append(df_b)
        df_p = evaluate_patrol_kpis(
            eval_patches, bundle, obs_patch=int(cfg_s["data"]["obs_patch_size"]), device=device, seed=int(s)
        )
        if not df_p.empty:
            df_p["seed"] = int(s)
            all_patrol_rows.append(df_p)

    summary_rows = []
    if all_bench_rows:
        df_all = pd.concat(all_bench_rows, ignore_index=True)
        df_p_all = pd.concat(all_patrol_rows, ignore_index=True) if all_patrol_rows else pd.DataFrame()
        metrics = ["roc_auc", "pr_auc", "f1", "precision", "recall", "iou", "brier"]
        for model_name, grp in df_all.groupby("model"):
            row: Dict[str, object] = {"model": str(model_name), "num_seeds": int(len(grp))}
            for m in metrics:
                row[f"{m}_mean"] = float(grp[m].mean())
                row[f"{m}_std"] = float(grp[m].std(ddof=0))
            if not df_p_all.empty and model_name in set(df_p_all["model"]):
                p_grp = df_p_all[df_p_all["model"] == model_name]
                row["discovery_rate_mean"] = float(p_grp["discovery_rate"].mean())
                row["discovery_rate_std"] = float(p_grp["discovery_rate"].std(ddof=0))
            summary_rows.append(row)

        df_summary = pd.DataFrame(summary_rows).sort_values(by="pr_auc_mean", ascending=False).reset_index(drop=True)
        df_summary.to_csv(out_dir / "multiseed_summary.csv", index=False)
        with open(out_dir / "multiseed_summary.json", "w", encoding="utf-8") as f:
            json.dump(df_summary.to_dict(orient="records"), f, indent=2)
        summary_rows = df_summary.to_dict(orient="records")

    return {"seeds": list(seeds), "summary": summary_rows}
