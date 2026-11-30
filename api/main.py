"""FastAPI backend service for Wildfire Geospatial AI Platform."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional
import uuid

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from wildfire.config import PlatformPaths, load_yaml_config
from wildfire.envs.fire_spread_sim import FireSpreadSimulator
from wildfire.pipeline import (
    run_fetch_external_data,
    run_prediction_pipeline,
    run_simulation_pipeline,
    run_training_pipeline,
)
from wildfire.viz.animations import animate_fire_spread

app = FastAPI(
    title="Wildfire Geospatial AI API",
    version="2.0.0",
    description="REST API for wildfire risk mapping, spatial benchmarking, and dynamic spread simulation.",
)

JOBS: Dict[str, dict] = {}


class TrainRequest(BaseModel):
    use_synthetic: bool = True
    downsample: int = Field(default=16, ge=1, le=64)
    episodes: int = Field(default=30, ge=5, le=2000)
    epochs: int = Field(default=8, ge=1, le=200)
    models: Optional[List[str]] = None
    resume: bool = False


class PredictRequest(BaseModel):
    model_name: str = Field(default="sac")
    use_synthetic: bool = False
    downsample: int = Field(default=16, ge=1, le=64)
    threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class FetchDataRequest(BaseModel):
    firms_key: Optional[str] = None
    start_date: str = "2024-03-01"
    end_date: str = "2024-03-07"


class SimulateRequest(BaseModel):
    grid_size: int = Field(default=96, ge=32, le=256)
    steps: int = Field(default=60, ge=10, le=200)
    wind_direction_deg: float = Field(default=45.0, ge=0.0, le=360.0)
    moisture_level: float = Field(default=0.30, ge=0.0, le=1.0)
    wind_speed: float = Field(default=0.55, ge=0.0, le=1.0)


class UAVSimulateRequest(BaseModel):
    patrol_model: str = Field(default="sac")
    wind_dir_deg: Optional[float] = Field(default=None, ge=0.0, le=360.0)
    steps: Optional[int] = Field(default=60, ge=10, le=200)
    use_synthetic: bool = False
    downsample: int = Field(default=16, ge=1, le=64)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "wildfire-api", "version": "2.0.0"}


@app.get("/api/v1/models")
def list_models() -> dict:
    cfg = load_yaml_config()
    return {
        "segmentation": cfg["segmentation"]["model"],
        "tabular": cfg["tabular"]["model"],
        "drl_core": cfg["drl"]["algorithms"],
    }


@app.get("/api/v1/benchmark")
def get_benchmark() -> dict:
    paths = PlatformPaths()
    bench_file = paths.output_dir / "benchmark_summary.json"
    if not bench_file.exists():
        return {"benchmark": [], "message": "No benchmark found yet. Trigger /api/v1/train first."}
    with open(bench_file, "r", encoding="utf-8") as f:
        return {"benchmark": json.load(f)}


@app.get("/api/v1/patrol-kpis")
def get_patrol_kpis() -> dict:
    paths = PlatformPaths()
    kpi_file = paths.output_dir / "patrol_kpis.json"
    if not kpi_file.exists():
        return {"patrol_kpis": [], "message": "No patrol KPIs found yet. Trigger /api/v1/train first."}
    with open(kpi_file, "r", encoding="utf-8") as f:
        return {"patrol_kpis": json.load(f)}


@app.get("/api/v1/multiseed")
def get_multiseed_summary() -> dict:
    paths = PlatformPaths()
    ms_file = paths.output_dir / "multiseed_summary.json"
    if not ms_file.exists():
        return {"multiseed": [], "message": "No multi-seed benchmark found yet."}
    with open(ms_file, "r", encoding="utf-8") as f:
        return {"multiseed": json.load(f)}


@app.get("/api/v1/hotspots")
def get_hotspots() -> dict:
    paths = PlatformPaths()
    gj = paths.output_dir / "products" / "wildfire_hotspots.geojson"
    if not gj.exists():
        return {"type": "FeatureCollection", "features": []}
    with open(gj, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/v1/boundary")
def get_boundary() -> dict:
    paths = PlatformPaths()
    if not paths.boundary_vector.exists():
        return {"type": "FeatureCollection", "features": []}
    with open(paths.boundary_vector, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/v1/wind")
def get_wind_metadata() -> dict:
    paths = PlatformPaths()
    wind_file = paths.output_dir / "external_wind_metadata.json"
    if wind_file.exists():
        with open(wind_file, "r", encoding="utf-8") as f:
            return json.load(f)
    cfg = load_yaml_config()
    return {
        "wind_direction_deg": float(cfg["simulation"].get("wind_direction_deg", 45.0)),
        "source": "config-default",
    }


@app.get("/api/v1/firms")
def get_firms_points() -> dict:
    paths = PlatformPaths()
    if not paths.firms_csv.exists():
        return {"type": "FeatureCollection", "count": 0, "features": []}
    df = pd.read_csv(paths.firms_csv)
    features = []
    for idx, row in df.head(2000).iterrows():
        lat = row.get("latitude")
        lon = row.get("longitude")
        if pd.isna(lat) or pd.isna(lon):
            continue
        props = {k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for k, v in row.items()}
        props["point_id"] = int(idx)
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [float(lon), float(lat)]},
            "properties": props,
        })
    return {"type": "FeatureCollection", "count": len(features), "features": features}


@app.post("/api/v1/fetch-data")
def fetch_external_data(req: FetchDataRequest) -> dict:
    try:
        return run_fetch_external_data(
            firms_key=req.firms_key or None,
            start_date=req.start_date,
            end_date=req.end_date,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def _run_job(job_id: str, req: TrainRequest) -> None:
    JOBS[job_id]["status"] = "running"
    try:
        res = run_training_pipeline(
            use_synthetic=req.use_synthetic,
            downsample=req.downsample,
            episodes=req.episodes,
            epochs=req.epochs,
            models=req.models,
            resume=req.resume,
        )
        JOBS[job_id]["status"] = "completed"
        JOBS[job_id]["result"] = res
    except Exception as exc:
        JOBS[job_id]["status"] = "failed"
        JOBS[job_id]["error"] = str(exc)


@app.post("/api/v1/train")
def trigger_training(req: TrainRequest, background_tasks: BackgroundTasks) -> dict:
    job_id = str(uuid.uuid4())[:8]
    JOBS[job_id] = {"job_id": job_id, "status": "queued"}
    background_tasks.add_task(_run_job, job_id, req)
    return JOBS[job_id]


@app.post("/api/v1/predict")
def predict_risk_map(req: PredictRequest) -> dict:
    try:
        return run_prediction_pipeline(
            model_name=req.model_name,
            use_synthetic=req.use_synthetic,
            downsample=req.downsample,
            threshold=req.threshold,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/v1/simulate-uav")
def simulate_uav_patrol(req: UAVSimulateRequest) -> dict:
    try:
        return run_simulation_pipeline(
            patrol_model=req.patrol_model,
            wind_dir_deg=req.wind_dir_deg,
            steps=req.steps,
            use_synthetic=req.use_synthetic,
            downsample=req.downsample,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/v1/jobs/{job_id}")
def get_job_status(job_id: str) -> dict:
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    return JOBS[job_id]


@app.post("/api/v1/simulate")
def simulate_fire_spread(req: SimulateRequest) -> dict:
    paths = PlatformPaths()
    h = w = req.grid_size
    rng = np.random.default_rng(42)
    fuel = np.clip(0.7 + 0.25 * rng.random((h, w)), 0.1, 1.0).astype(np.float32)
    moisture = np.full((h, w), req.moisture_level, dtype=np.float32)
    wind = np.full((h, w), req.wind_speed, dtype=np.float32)

    sim = FireSpreadSimulator(
        fuel_index=fuel,
        moisture_index=moisture,
        wind_speed=wind,
        wind_direction_deg=req.wind_direction_deg,
    )
    history = sim.simulate([(h // 2, w // 2)], steps=req.steps)
    gif_path = paths.output_dir / "animations" / f"sim_api_{int(req.wind_direction_deg)}.gif"
    animate_fire_spread(history, terrain_bg=fuel, output_gif=gif_path, wind_direction_deg=req.wind_direction_deg)

    final_state = history[-1]
    return {
        "steps": len(history) - 1,
        "burned_ratio": float(np.mean(final_state > 0)),
        "active_front_pixels": int(np.sum(final_state == 1)),
        "gif_path": str(gif_path),
    }


@app.get("/api/v1/artifacts/{subdir}/{filename}")
def get_artifact(subdir: str, filename: str):
    if subdir not in {"visuals", "animations", "products"}:
        raise HTTPException(status_code=400, detail="Invalid artifact directory")
    paths = PlatformPaths()
    target = (paths.output_dir / subdir / filename).resolve()
    if not target.exists() or not str(target).startswith(str(paths.output_dir.resolve())):
        raise HTTPException(status_code=404, detail="Artifact not found")
    return FileResponse(path=target)
