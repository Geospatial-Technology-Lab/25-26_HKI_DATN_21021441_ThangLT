"""CLI entrypoint for Wildfire Geospatial AI Platform."""

from __future__ import annotations

import argparse
import json
import os

from wildfire.pipeline import (
    ALL_MODEL_KEYS,
    run_alignment_pipeline,
    run_evaluate_pipeline,
    run_fetch_external_data,
    run_multiseed_benchmark,
    run_prediction_pipeline,
    run_simulation_pipeline,
    run_training_pipeline,
)


def main() -> None:
    parser = argparse.ArgumentParser(prog="wildfire", description="Wildfire Geospatial AI Platform CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch-data", help="Fetch Open-Meteo wind direction and optional NASA FIRMS CSV")
    p_fetch.add_argument("--firms-key", type=str, default=os.environ.get("FIRMS_MAP_KEY"))
    p_fetch.add_argument("--start-date", type=str, default="2024-03-01")
    p_fetch.add_argument("--end-date", type=str, default="2024-03-07")

    p_align = sub.add_parser("align", help="Reproject & mask all raw rasters cleanly onto thermal grid")
    p_align.add_argument("--config", type=str, default=None)

    p_bound = sub.add_parser("extract-boundary", help="Extract study_boundary.geojson polygon from thermal raster")
    p_bound.add_argument("--downsample", type=int, default=16)

    p_train = sub.add_parser("train", help="Train all or selected models (--models) with optional --resume")
    p_train.add_argument("--config", type=str, default=None)
    p_train.add_argument(
        "--models",
        type=str,
        default="all",
        help=f"Comma-separated list or 'all'. Choices: {', '.join(ALL_MODEL_KEYS)}",
    )
    p_train.add_argument("--resume", action="store_true", help="Resume/fine-tune from existing best.pt checkpoints")
    p_train.add_argument("--synthetic", action="store_true", help="Run on synthetic scene")
    p_train.add_argument("--downsample", type=int, default=16, help="Spatial decimation factor for real rasters")
    p_train.add_argument("--episodes", type=int, default=None, help="Override DRL episodes")
    p_train.add_argument("--epochs", type=int, default=None, help="Override ResUNet epochs")
    p_train.add_argument("--device", type=str, default=None, help="cuda | cpu")

    p_eval = sub.add_parser("evaluate", help="Evaluate all saved checkpoints on Spatial Test Split")
    p_eval.add_argument("--config", type=str, default=None)
    p_eval.add_argument("--synthetic", action="store_true")
    p_eval.add_argument("--downsample", type=int, default=16)
    p_eval.add_argument("--device", type=str, default=None)

    p_pred = sub.add_parser("predict", help="Run tiled inference only and export COG + GeoJSON hotspots")
    p_pred.add_argument("--config", type=str, default=None)
    p_pred.add_argument("--model", type=str, default="res_unet", choices=ALL_MODEL_KEYS)
    p_pred.add_argument("--threshold", type=float, default=None)
    p_pred.add_argument("--synthetic", action="store_true")
    p_pred.add_argument("--downsample", type=int, default=16)
    p_pred.add_argument("--device", type=str, default=None)

    p_sim = sub.add_parser("simulate", help="Generate Fire Spread & UAV Patrol GIF animations")
    p_sim.add_argument("--config", type=str, default=None)
    p_sim.add_argument("--model", type=str, default="ppo", choices=["ppo", "sac", "a3c", "dqn"])
    p_sim.add_argument("--wind-dir", type=float, default=None, help="Override wind direction (deg)")
    p_sim.add_argument("--steps", type=int, default=None, help="Simulation timesteps")
    p_sim.add_argument("--synthetic", action="store_true")
    p_sim.add_argument("--downsample", type=int, default=16)
    p_sim.add_argument("--device", type=str, default=None)

    p_ms = sub.add_parser("multiseed", help="Run multi-seed stability benchmark (mean +/- std)")
    p_ms.add_argument("--config", type=str, default=None)
    p_ms.add_argument("--seeds", type=str, default="42,123,777")
    p_ms.add_argument("--models", type=str, default="all")
    p_ms.add_argument("--synthetic", action="store_true")
    p_ms.add_argument("--downsample", type=int, default=16)
    p_ms.add_argument("--episodes", type=int, default=30)
    p_ms.add_argument("--epochs", type=int, default=10)
    p_ms.add_argument("--device", type=str, default=None)

    args = parser.parse_args()

    if args.command == "fetch-data":
        res = run_fetch_external_data(
            firms_key=args.firms_key,
            start_date=args.start_date,
            end_date=args.end_date,
        )
    elif args.command == "align":
        res = run_alignment_pipeline(args.config)
    elif args.command == "extract-boundary":
        from wildfire.config import PlatformPaths
        from wildfire.data.boundary import extract_boundary_geojson

        paths = PlatformPaths()
        out_gj = extract_boundary_geojson(paths.thermal_raw, paths.boundary_vector, downsample=args.downsample)
        res = {"boundary_geojson": str(out_gj)}
    elif args.command == "train":
        model_list = [m.strip() for m in args.models.split(",") if m.strip()]
        res = run_training_pipeline(
            config_path=args.config,
            use_synthetic=args.synthetic,
            downsample=args.downsample,
            episodes=args.episodes,
            epochs=args.epochs,
            device=args.device,
            models=model_list,
            resume=args.resume,
        )
    elif args.command == "evaluate":
        res = run_evaluate_pipeline(
            config_path=args.config,
            use_synthetic=args.synthetic,
            downsample=args.downsample,
            device=args.device,
        )
    elif args.command == "predict":
        res = run_prediction_pipeline(
            config_path=args.config,
            model_name=args.model,
            use_synthetic=args.synthetic,
            downsample=args.downsample,
            threshold=args.threshold,
            device=args.device,
        )
    elif args.command == "simulate":
        res = run_simulation_pipeline(
            config_path=args.config,
            patrol_model=args.model,
            wind_dir_deg=args.wind_dir,
            steps=args.steps,
            use_synthetic=args.synthetic,
            downsample=args.downsample,
            device=args.device,
        )
    elif args.command == "multiseed":
        seed_tuple = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
        model_list = [m.strip() for m in args.models.split(",") if m.strip()]
        res = run_multiseed_benchmark(
            config_path=args.config,
            seeds=seed_tuple,
            use_synthetic=args.synthetic,
            downsample=args.downsample,
            episodes=args.episodes,
            epochs=args.epochs,
            device=args.device,
            models=model_list,
        )
    else:
        raise ValueError(f"Unsupported command: {args.command}")

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
