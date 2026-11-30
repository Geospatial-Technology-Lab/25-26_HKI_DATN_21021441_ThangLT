"""Interactive Geospatial Wildfire AI Dashboard (Streamlit + Folium + Plotly)."""

from __future__ import annotations

import json
from pathlib import Path

import folium
import numpy as np
import pandas as pd
import plotly.express as px
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import calculate_default_transform, reproject
import requests
import streamlit as st
from streamlit_folium import st_folium

from wildfire.config import PlatformPaths
from wildfire.envs.fire_spread_sim import FireSpreadSimulator
from wildfire.pipeline import (
    run_fetch_external_data,
    run_prediction_pipeline,
    run_simulation_pipeline,
    run_training_pipeline,
)
from wildfire.viz.animations import animate_fire_spread


st.set_page_config(page_title="Wildfire Geospatial AI Platform", page_icon="🔥", layout="wide")

st.title("🔥 Wildfire Geospatial AI Platform")
st.caption("Factored Multi-Scale DRL (SAC/DQN/PPO/A3C) · ResUNet & LightGBM Baselines · Dynamic Fire Spread & UAV Simulation")

paths = PlatformPaths()
out_dir = paths.output_dir
ALL_MODELS = ["sac", "dqn", "ppo", "a3c", "res_unet", "lightgbm"]


@st.cache_data(show_spinner=False)
def _cog_to_wgs84_rgba(cog_path_str: str, mtime: float, max_dim: int = 640):
    cog_path = Path(cog_path_str)
    if not cog_path.exists():
        return None
    with rasterio.open(cog_path) as src:
        dst_crs = "EPSG:4326"
        transform, width, height = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds
        )
        scale = max(width / float(max_dim), height / float(max_dim), 1.0)
        out_w = max(1, int(round(width / scale)))
        out_h = max(1, int(round(height / scale)))
        scaled_transform = transform * Affine.scale(width / float(out_w), height / float(out_h))

        dst_band = np.full((out_h, out_w), 255, dtype=np.uint8)
        reproject(
            source=rasterio.band(src, 1),
            destination=dst_band,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=scaled_transform,
            dst_crs=dst_crs,
            src_nodata=src.nodata if src.nodata is not None else 255,
            dst_nodata=255,
            resampling=Resampling.nearest,
        )
        try:
            cmap = src.colormap(1)
        except ValueError:
            cmap = {}
        lut = np.zeros((256, 4), dtype=np.uint8)
        if cmap:
            for val, (r, g, b, a) in cmap.items():
                if 0 <= val < 255 and a > 0:
                    lut[val] = (r, g, b, min(a, 190))
        else:
            lut[:255, 0] = np.arange(255, dtype=np.uint8)
            lut[:255, 3] = 175
        rgba = lut[np.clip(dst_band, 0, 255)]
        west, south, east, north = rasterio.transform.array_bounds(out_h, out_w, scaled_transform)
        return rgba, [[south, west], [north, east]]


def _load_default_wind_deg() -> float:
    wind_meta = out_dir / "external_wind_metadata.json"
    if wind_meta.exists():
        with open(wind_meta, "r", encoding="utf-8") as f:
            return float(json.load(f).get("wind_direction_deg", 45.0))
    return 45.0


with st.sidebar:
    st.header("⚙️ Pipeline Controls")
    exec_mode = st.radio("Execution Mode", ["Local Direct", "FastAPI HTTP"], horizontal=True)
    api_url = st.text_input("FastAPI Base URL", value="http://127.0.0.1:8000", disabled=(exec_mode == "Local Direct"))
    use_synth = st.checkbox("Use Synthetic Demo Scene", value=False)
    downsample = st.slider("Real Raster Downsample Factor", min_value=4, max_value=32, value=8, step=4)
    selected_models = st.multiselect("Models to Train", ALL_MODELS, default=ALL_MODELS)
    resume_train = st.checkbox("Resume from Existing Checkpoints", value=False)
    epochs = st.slider("ResUNet Epochs", min_value=3, max_value=40, value=15)
    episodes = st.slider("DRL Patrol Episodes", min_value=10, max_value=400, value=60, step=10)

    if st.button("🚀 Run Training & Export Pipeline", use_container_width=True):
        with st.spinner("Training selected models + Exporting COGs/GeoJSON/GIFs..."):
            if exec_mode == "FastAPI HTTP":
                resp = requests.post(
                    f"{api_url.rstrip('/')}/api/v1/train",
                    json={
                        "use_synthetic": use_synth,
                        "downsample": downsample,
                        "episodes": episodes,
                        "epochs": epochs,
                        "models": selected_models or ALL_MODELS,
                        "resume": resume_train,
                    },
                    timeout=15,
                )
                resp.raise_for_status()
                job = resp.json()
                st.info(f"Queued FastAPI job `{job['job_id']}` (`{job['status']}`). Poll `/api/v1/jobs/{job['job_id']}`.")
            else:
                res = run_training_pipeline(
                    use_synthetic=use_synth,
                    downsample=downsample,
                    episodes=episodes,
                    epochs=epochs,
                    models=selected_models or ALL_MODELS,
                    resume=resume_train,
                )
                st.success(f"Completed! Test patches: {res['num_test_patches']}")

    st.divider()
    st.subheader("🎯 Inference Only (No Retraining)")
    pred_model = st.selectbox("Inference Model", ALL_MODELS, index=0)
    if st.button("🗺️ Re-export Risk COG & GeoJSON", use_container_width=True):
        try:
            with st.spinner(f"Running tiled inference with {pred_model.upper()}..."):
                if exec_mode == "FastAPI HTTP":
                    r = requests.post(
                        f"{api_url.rstrip('/')}/api/v1/predict",
                        json={"model_name": pred_model, "use_synthetic": use_synth, "downsample": downsample},
                        timeout=300,
                    )
                    r.raise_for_status()
                    pred_res = r.json()
                else:
                    pred_res = run_prediction_pipeline(
                        model_name=pred_model,
                        use_synthetic=use_synth,
                        downsample=downsample,
                    )
            st.success(f"Exported {pred_res['model'].upper()}! Calibrated threshold: {pred_res['threshold']:.3f}")
        except Exception as exc:
            st.error(f"Inference failed: {exc}")

    st.divider()
    st.subheader("🛰️ External Data & NASA FIRMS")
    firms_key = st.text_input("NASA FIRMS MAP_KEY (Optional)", type="password")
    if st.button("Fetch Open-Meteo Wind & FIRMS", use_container_width=True):
        try:
            if exec_mode == "FastAPI HTTP":
                r = requests.post(
                    f"{api_url.rstrip('/')}/api/v1/fetch-data",
                    json={"firms_key": firms_key or None},
                    timeout=30,
                )
                r.raise_for_status()
                ext = r.json()
            else:
                ext = run_fetch_external_data(firms_key=firms_key or None)
            st.json(ext)
        except Exception as exc:
            st.error(f"Fetch failed: {exc}")

    uploaded_firms = st.file_uploader("Upload firms_active_fires.csv", type=["csv"])
    if uploaded_firms is not None:
        paths.firms_csv.parent.mkdir(parents=True, exist_ok=True)
        paths.firms_csv.write_bytes(uploaded_firms.getvalue())
        st.success(f"Saved {paths.firms_csv.name}! Overlay updated (retrain only needed if target.mode='hybrid'/'firms').")


tab_gis, tab_bench, tab_sim, tab_xai = st.tabs([
    "🗺️ GIS Hotspots & Risk Map",
    "📊 Spatial Benchmark",
    "🎞️ Fire Spread & UAV Animations",
    "🧠 Explainability & Audit",
])

with tab_gis:
    st.subheader("Detected Wildfire Hotspots & Raster Layers (WGS84)")
    gj_path = out_dir / "products" / "wildfire_hotspots.geojson"
    risk_cog = out_dir / "products" / "wildfire_risk_cog.tif"
    conf_cog = out_dir / "products" / "wildfire_confusion_cog.tif"

    feats = []
    if gj_path.exists():
        with open(gj_path, "r", encoding="utf-8") as f:
            feats = json.load(f).get("features", [])

    firms_df = pd.read_csv(paths.firms_csv) if paths.firms_csv.exists() else pd.DataFrame()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Detected Hotspot Clusters", len(feats))
    total_ha = sum(ft["properties"].get("area_ha", 0.0) for ft in feats)
    c2.metric("Total High-Risk Area (ha)", f"{total_ha:,.1f}")
    high_cnt = sum(1 for ft in feats if ft["properties"].get("severity") == "HIGH")
    c3.metric("Severe Hotspots (≥0.85)", high_cnt)
    c4.metric("FIRMS Points Loaded", len(firms_df))

    if feats or risk_cog.exists() or not firms_df.empty:
        center_lat = float(np.mean([ft["properties"]["lat"] for ft in feats])) if feats else 13.32
        center_lon = float(np.mean([ft["properties"]["lon"] for ft in feats])) if feats else 108.08
        basemap_choice = st.selectbox(
            "Basemap Layer (Key-Free)",
            ["OpenStreetMap", "Esri.WorldImagery (Satellite)", "None (Offline)"],
            index=0,
        )
        init_tiles = None if basemap_choice.startswith("None") else ("Esri.WorldImagery" if basemap_choice.startswith("Esri") else "OpenStreetMap")
        m = folium.Map(location=[center_lat, center_lon], zoom_start=8, tiles=init_tiles)
        if init_tiles == "OpenStreetMap":
            folium.TileLayer("Esri.WorldImagery", name="Satellite (Esri)", show=False).add_to(m)
        elif init_tiles == "Esri.WorldImagery":
            folium.TileLayer("OpenStreetMap", name="OpenStreetMap", show=False).add_to(m)

        if risk_cog.exists():
            overlay = _cog_to_wgs84_rgba(str(risk_cog), risk_cog.stat().st_mtime)
            if overlay is not None:
                rgba, bnds = overlay
                folium.raster_layers.ImageOverlay(
                    image=rgba,
                    bounds=bnds,
                    name="Wildfire Risk COG",
                    opacity=0.72,
                    interactive=False,
                ).add_to(m)

        if conf_cog.exists():
            overlay_c = _cog_to_wgs84_rgba(str(conf_cog), conf_cog.stat().st_mtime)
            if overlay_c is not None:
                rgba_c, bnds_c = overlay_c
                folium.raster_layers.ImageOverlay(
                    image=rgba_c,
                    bounds=bnds_c,
                    name="Confusion Overlay COG (TP/FP/FN)",
                    opacity=0.65,
                    show=False,
                ).add_to(m)

        if paths.boundary_vector.exists():
            with open(paths.boundary_vector, "r", encoding="utf-8") as bf:
                folium.GeoJson(
                    json.load(bf),
                    name="Study Boundary",
                    style_function=lambda _: {"color": "#38bdf8", "weight": 2, "fillOpacity": 0.03},
                ).add_to(m)

        if feats:
            hs_group = folium.FeatureGroup(name="Predicted Hotspot Clusters")
            for ft in feats[:300]:
                props = ft["properties"]
                color = "#ef4444" if props["severity"] == "HIGH" else "#f59e0b"
                folium.CircleMarker(
                    location=[props["lat"], props["lon"]],
                    radius=5,
                    color=color,
                    fill=True,
                    fill_opacity=0.85,
                    popup=f"ID #{props['hotspot_id']} | Max Risk: {props['max_risk']:.2f} | Area: {props['area_ha']} ha",
                ).add_to(hs_group)
            hs_group.add_to(m)

        if not firms_df.empty and {"latitude", "longitude"}.issubset(firms_df.columns):
            firms_group = folium.FeatureGroup(name="NASA FIRMS Points")
            for _, row in firms_df.head(500).iterrows():
                if pd.isna(row["latitude"]) or pd.isna(row["longitude"]):
                    continue
                folium.CircleMarker(
                    location=[float(row["latitude"]), float(row["longitude"])],
                    radius=4,
                    color="#22d3ee",
                    fill=True,
                    fill_opacity=0.9,
                    popup=f"FIRMS ({row.get('acq_date', 'N/A')}) | Bright: {row.get('bright_ti4', 'N/A')}",
                ).add_to(firms_group)
            firms_group.add_to(m)

        folium.LayerControl(collapsed=False).add_to(m)
        st_folium(m, width=1100, height=540)
    else:
        st.info("Run the pipeline from the sidebar to generate COG risk maps & GeoJSON hotspots.")

    panel_img = out_dir / "visuals" / "risk_prediction_panel.png"
    if panel_img.exists():
        st.image(str(panel_img), caption="Ground Truth vs Predicted Risk vs Error Overlay", use_container_width=True)

    st.divider()
    st.subheader("📥 Download GIS Products (COG GeoTIFFs & GeoJSON)")
    bin_cog = out_dir / "products" / "wildfire_binary_cog.tif"
    dl_cols = st.columns(4)
    for col, (label, fpath, mime) in zip(
        dl_cols,
        [
            ("⬇️ Risk COG (.tif)", risk_cog, "image/tiff"),
            ("⬇️ Binary COG (.tif)", bin_cog, "image/tiff"),
            ("⬇️ Confusion COG (.tif)", conf_cog, "image/tiff"),
            ("⬇️ Hotspots (.geojson)", gj_path, "application/geo+json"),
        ],
    ):
        if fpath.exists():
            col.download_button(label, data=fpath.read_bytes(), file_name=fpath.name, mime=mime, use_container_width=True)

with tab_bench:
    st.subheader("Spatial-Test Model Comparison (Zero Geographic Leakage)")
    bench_csv = out_dir / "benchmark_summary.csv"
    if bench_csv.exists():
        df = pd.read_csv(bench_csv)
        st.dataframe(df, use_container_width=True)
        fig = px.bar(
            df.melt(id_vars=["model"], value_vars=["pr_auc", "roc_auc", "f1", "iou"]),
            x="model",
            y="value",
            color="variable",
            barmode="group",
            title="Spatial Test Metrics across SAC, DQN, PPO, A3C, ResUNet & LightGBM",
        )
        st.plotly_chart(fig, use_container_width=True)

        bench_img = out_dir / "visuals" / "benchmark_comparison.png"
        if bench_img.exists():
            st.image(str(bench_img), use_container_width=True)
    else:
        st.info("No benchmark results yet.")

    patrol_csv = out_dir / "patrol_kpis.csv"
    if patrol_csv.exists():
        st.divider()
        st.subheader("Active UAV Patrol Efficiency KPIs (100-Step Flight Budget)")
        df_p = pd.read_csv(patrol_csv)
        st.dataframe(df_p, use_container_width=True)

    multiseed_csv = out_dir / "multiseed_summary.csv"
    if multiseed_csv.exists():
        st.divider()
        st.subheader("Multi-Seed Stability Benchmark (Mean ± Std across Seeds)")
        st.dataframe(pd.read_csv(multiseed_csv), use_container_width=True)

with tab_sim:
    st.subheader("Interactive Dynamic Fire Spread & DRL UAV Patrol Animations")
    col_l, col_r = st.columns([1, 2])
    default_wind = int(round(_load_default_wind_deg())) % 360
    with col_l:
        wind_deg = st.slider("Wind Direction (°)", 0, 360, default_wind)
        wind_spd = st.slider("Wind Speed (Normalized)", 0.0, 1.0, 0.6)
        moist = st.slider("Fuel Moisture (NDMI Proxy)", 0.0, 1.0, 0.25)
        sim_steps = st.slider("Simulation Steps", 20, 120, 60)
        if st.button("🔥 Run Custom Fire Spread Simulation", use_container_width=True):
            rng = np.random.default_rng(42)
            fuel = np.clip(0.75 + 0.25 * rng.random((96, 96)), 0.1, 1.0).astype(np.float32)
            sim = FireSpreadSimulator(
                fuel_index=fuel,
                moisture_index=np.full((96, 96), moist, dtype=np.float32),
                wind_speed=np.full((96, 96), wind_spd, dtype=np.float32),
                wind_direction_deg=float(wind_deg),
            )
            hist = sim.simulate([(48, 48)], steps=sim_steps)
            custom_gif = out_dir / "animations" / "custom_fire_spread.gif"
            animate_fire_spread(hist, terrain_bg=fuel, output_gif=custom_gif, wind_direction_deg=float(wind_deg))
            st.success("Simulation GIF updated!")

        st.divider()
        uav_model = st.selectbox("DRL Patrol Agent", ["sac", "dqn", "ppo", "a3c"], index=0)
        if st.button("🛸 Run Trained DRL UAV Patrol & Spread GIF", use_container_width=True):
            try:
                with st.spinner(f"Simulating {uav_model.upper()} UAV patrol on spatial test patch..."):
                    sim_res = run_simulation_pipeline(
                        patrol_model=uav_model,
                        wind_dir_deg=float(wind_deg),
                        steps=sim_steps,
                        use_synthetic=use_synth,
                        downsample=downsample,
                    )
                st.success(f"Updated UAV patrol GIF ({uav_model.upper()})!")
            except Exception as exc:
                st.error(f"UAV simulation failed: {exc}")

    with col_r:
        custom_gif = out_dir / "animations" / "custom_fire_spread.gif"
        default_gif = out_dir / "animations" / "fire_spread_simulation.gif"
        uav_gifs = sorted((out_dir / "animations").glob("uav_patrol_*.gif")) if (out_dir / "animations").exists() else []
        if custom_gif.exists():
            st.image(str(custom_gif), caption="Custom Interactive Fire Spread Simulation")
        elif default_gif.exists():
            st.image(str(default_gif), caption="Default Fire Spread Simulation")
        for ug in uav_gifs:
            st.image(str(ug), caption=f"Active UAV Wildfire Patrol ({ug.stem})")

with tab_xai:
    st.subheader("Spatial Block Split Audit, DRL Learning Curves & Feature Attribution")
    c1, c2 = st.columns(2)
    split_img = out_dir / "visuals" / "spatial_split_map.png"
    sal_img = out_dir / "visuals" / "drl_feature_saliency.png"
    curves_img = out_dir / "visuals" / "drl_training_curves.png"
    if split_img.exists():
        c1.image(str(split_img), caption="Non-overlapping Spatial Train/Val/Test Blocks", use_container_width=True)
    if sal_img.exists():
        c2.image(str(sal_img), caption="DRL Gradient Saliency by Environmental Layer", use_container_width=True)
    if curves_img.exists():
        st.image(str(curves_img), caption="DRL Training Reward Progression", use_container_width=True)
