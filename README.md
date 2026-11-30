<div align="center">

# 🔥 Wildfire Geospatial AI Platform

**v2.0 · DRL-First · Production-Grade GIS**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.41-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![CUDA](https://img.shields.io/badge/CUDA-11.8-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-11-8-0-download-archive)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)
[![Tests](https://img.shields.io/badge/Tests-12%20passed-success?style=flat-square&logo=pytest)](tests/)

<br/>

*A production-grade Geospatial AI platform for wildfire susceptibility mapping, active UAV patrolling via Deep Reinforcement Learning, and dynamic fire spread simulation — built on top of an Engineer's Thesis at VNU-UET Hanoi.*

[**Live Demo**](#-running-the-web-platform) · [**Benchmark Results**](#-spatial-test-benchmark) · [**Architecture**](#-system-architecture) · [**Quickstart**](#-installation--quickstart)

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [System Architecture](#-system-architecture)
- [Spatial Test Benchmark](#-spatial-test-benchmark)
- [Key Features](#-key-features)
- [Project Structure](#-project-structure)
- [Installation & Quickstart](#-installation--quickstart)
- [CLI Reference](#-cli-reference)
- [REST API Reference](#-rest-api-reference)
- [Running the Web Platform](#-running-the-web-platform)
- [Configuration](#-configuration)
- [Data Requirements](#-data-requirements)
- [Legacy Thesis Documentation](#-legacy-thesis-documentation-v10)

---

## 🎯 Overview

This platform evolves an original DRL-based wildfire detection thesis into a **complete, leak-free geospatial AI pipeline** that:

- Trains and benchmarks **6 models** side-by-side: 4 Deep Reinforcement Learning agents (SAC, DQN, PPO, A3C) against CNN segmentation (ResUNet) and gradient boosting (LightGBM) baselines.
- Enforces **strict scientific rigor**: zero thermal input leakage, shapefile-exact boundary masking, and non-overlapping geographic spatial splits.
- Exports **production-ready GIS outputs**: 3 Cloud Optimized GeoTIFFs with colormaps & pyramids, WGS84 GeoJSON hotspot clusters, UAV patrol animations, and fire spread simulations.
- Serves results via a **FastAPI REST backend** and an interactive **Streamlit + Folium GIS dashboard** accessible in-browser.

---

## 🏗 System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                      Raw Geospatial Inputs                          │
│  Thermal (Landsat) · DEM · LULC · NDMI · Weather · NASA FIRMS CSV  │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                 ┌─────────────▼──────────────┐
                 │   Data Pipeline (src/data/) │
                 │  • Shapefile boundary clip  │
                 │  • Spatial block split      │
                 │  • Robust channel scaler    │
                 │  • FIRMS rasterization      │
                 │  • 12 leak-free features    │
                 └──────┬──────────┬───────────┘
                        │          │
           ┌────────────▼──┐  ┌────▼────────────────┐
           │  DRL Agents   │  │  Supervised Baselines│
           │  SAC · DQN    │  │  LightweightResUNet  │
           │  PPO · A3C    │  │  LightGBM            │
           │  (27-ch obs)  │  │  (12 features)       │
           └────────┬──────┘  └────────┬─────────────┘
                    │                  │
           ┌────────▼──────────────────▼─────────────┐
           │         Spatial Test Evaluation          │
           │   ROC-AUC · PR-AUC · F1 · IoU · Brier   │
           └────────────────────┬────────────────────┘
                                │
           ┌────────────────────▼────────────────────┐
           │             GIS Outputs                  │
           │  wildfire_risk_cog.tif                   │
           │  wildfire_binary_cog.tif                 │
           │  wildfire_confusion_cog.tif              │
           │  wildfire_hotspots.geojson               │
           └───────┬────────────────────┬────────────┘
                   │                    │
       ┌───────────▼────┐  ┌────────────▼──────────────┐
       │  FastAPI Backend│  │  Streamlit GIS Dashboard   │
       │  api/main.py   │  │  app/dashboard.py          │
       │  :8000/docs    │  │  :8501                     │
       └────────────────┘  └────────────────────────────┘
```

---

## 📊 Spatial Test Benchmark

Evaluated on **453,547 spatially held-out test pixels** (`--downsample 8`, `118` non-overlapping geographic test patches, zero data leakage) using the **3-Scale (`39`-channel) Dual-Stream DRL** architecture.

| Model | Type | ROC-AUC | PR-AUC | F1 | Recall | IoU | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DQN** ⭐ | DRL · Off-policy | 0.8969 | **0.5908** | 0.5678 | 0.5220 | 0.3964 | 0.1649 |
| **SAC** ⭐ | DRL · Off-policy | 0.9216 | **0.5759** | 0.5577 | 0.5391 | 0.3867 | 0.0852 |
| **ResUNet** | CNN Segmentation | **0.9222** | 0.5745 | **0.5762** | **0.6012** | **0.4047** | **0.0837** |
| **PPO** | DRL · On-policy | 0.9054 | 0.4943 | 0.3822 | 0.2964 | 0.2362 | 0.1070 |
| **A3C** | DRL · On-policy | 0.8340 | 0.4819 | 0.5226 | 0.5683 | 0.3537 | 0.1629 |
| **LightGBM** | Gradient Boosting | 0.8774 | 0.4275 | 0.3968 | 0.3683 | 0.2475 | 0.1130 |

> **Both `DQN` (`PR-AUC 0.5908`) and `SAC` (`PR-AUC 0.5759`, `ROC-AUC 0.9216`, calibrated `Brier 0.0852`) outperform `ResUNet` (`PR-AUC 0.5745`)** on precision-recall balance across unseen spatial blocks.

### 🛸 Active UAV Patrol Efficiency (`100`-Step Budget, `6` Spatial Test Episodes)

| Agent | Discovery Rate | Patrol Precision | First Fire Step | Unique Coverage |
| :--- | :---: | :---: | :---: | :---: |
| **DQN** ⭐ | **3.17%** (~7.9× Random) | **88.64%** | **3.00** | 1.01 |
| **SAC** | 2.64% (~6.6× Random) | 81.88% | 8.33 | 1.00 |
| **A3C** | 1.57% (~3.9× Random) | 57.59% | 6.17 | 1.01 |
| **PPO** | 0.85% (~2.1× Random) | 43.17% | 53.50 | 1.01 |
| **RandomWalk** | 0.40% | 54.24% | 6.67 | 0.96 |

### 🔁 Multi-Seed Stability Benchmark (`seeds = [42, 123, 777]`, `--downsample 16`)

| Model | ROC-AUC (Mean ± Std) | PR-AUC (Mean ± Std) | F1 (Mean ± Std) | IoU (Mean ± Std) |
| :--- | :---: | :---: | :---: | :---: |
| **ResUNet** | 0.9195 ± 0.0098 | **0.6399 ± 0.0230** | 0.5439 ± 0.0209 | 0.3738 ± 0.0199 |
| **DQN** ⭐ | 0.9079 ± 0.0087 | 0.6226 ± 0.0231 | **0.5735 ± 0.0262** | **0.4025 ± 0.0260** |
| **SAC** ⭐ | **0.9199 ± 0.0078** | 0.6221 ± 0.0257 | 0.4819 ± 0.0565 | 0.3192 ± 0.0484 |
| **PPO** | 0.9109 ± 0.0066 | 0.5819 ± 0.0311 | 0.2178 ± 0.2724 | 0.1523 ± 0.1970 |
| **A3C** | 0.8665 ± 0.0420 | 0.5033 ± 0.0443 | 0.1903 ± 0.0916 | 0.1081 ± 0.0575 |
| **LightGBM** | 0.8695 ± 0.0033 | 0.4598 ± 0.0146 | 0.4127 ± 0.0293 | 0.2604 ± 0.0236 |

---

## ✨ Key Features

### 🔬 Scientific Rigor
| Feature | Detail |
| :--- | :--- |
| **Zero Thermal Leakage** | Models predict from 12 environmental features (meteorology, NDMI, DEM-derived `slope`, `aspect_sin`, `aspect_cos`, `twi_proxy`, `fuel_index`) — thermal band never used as input |
| **Shapefile Boundary Masking** | All raster ops masked to exact `study_boundary.geojson` polygon — no rectangular bounding-box artifacts |
| **Spatial Block Split** | Non-overlapping 4×4 geographic blocks; `RobustChannelScaler` fitted only on training pixels |
| **Fire Mask Modes** | `thermal_anomaly` (default: `q92` / `mean + 1.5σ`), `firms` (NASA FIRMS only), `hybrid` (union) |
| **Auto FIRMS Integration** | `data/firms_active_fires.csv` auto-loaded in `_load_scene` and rasterized at the correct resolution |

### 🤖 DRL Agents
| Agent | Architecture | Key Features |
| :--- | :--- | :--- |
| **SAC** | Discrete-SAC | Dual-Stream Encoder, Double-Q, `StratifiedReplayBuffer`, Temperature Calibration |
| **DQN** | Dueling-Double-DQN | Dual-Stream Encoder, `StratifiedReplayBuffer`, ICM curiosity, Temperature Calibration |
| **PPO** | PPO-Clip | Dual-Stream Encoder, Masked `nav_masks` GAE updates, GroupNorm, CBAM attention |
| **A3C** | Sync Actor-Critic | Dual-Stream Encoder, Masked `nav_masks` advantage updates, GroupNorm, ICM |

> All agents use a **Dual-Stream Factored `(nav, det)` Architecture**: `det_head` consumes only static **`36`-channel 3-scale** (`1×1` fine + `5×5` local + `15×15` wide-area) terrain/weather layers (invariant between RL patrol and full-raster inference), while `nav_head` fuses environment embeddings with `PatrolMemoryEncoder` over the `3` dynamic patrol memory planes (`visited`, `predictions`, `budget`), forming a `39`-channel multi-scale observation.

### 🗺️ GIS Outputs
| File | Type | Description |
| :--- | :--- | :--- |
| `wildfire_risk_cog.tif` | uint8 COG | Continuous risk probability `[0–254]`, RGBA colormap, pyramids `[2,4,8,16]` |
| `wildfire_binary_cog.tif` | uint8 COG | Binary hotspot mask (`0=bg`, `1=fire`, `255=nodata`) |
| `wildfire_confusion_cog.tif` | uint8 COG | Spatial evaluation overlay (`0=TN`, `1=FP`, `2=FN`, `3=TP`) |
| `wildfire_hotspots.geojson` | GeoJSON | Clustered hotspot polygons in WGS84 with severity & area |
| `uav_patrol_{model}.gif` | GIF | Animated UAV patrol trajectory on spatial test patch |
| `fire_spread_simulation.gif` | GIF | Physics-informed wind-driven fire spread animation |

---

## 📁 Project Structure

```
25-26_HKI_DATN_21021441_ThangLT/
│
├── api/                        # FastAPI REST backend
│   └── main.py                 #   /health, /benchmark, /hotspots, /firms,
│                               #   /wind, /boundary, /train, /predict,
│                               #   /simulate, /simulate-uav, /fetch-data
│
├── app/                        # Streamlit GIS dashboard
│   └── dashboard.py            #   4 tabs: GIS Map · Benchmark · Animations · XAI
│
├── configs/
│   └── default.yaml            # Unified config (paths, splits, models, DRL, simulation)
│
├── data/                       # Raw inputs (not committed to git)
│   ├── thermal_raster_final.tif
│   ├── DEM_region_Clip.tif
│   ├── lulc_area.tif
│   ├── NDMI_Clip_Resample.tif
│   ├── [weather rasters].tif
│   ├── study_boundary.geojson  # Auto-extracted study area polygon
│   └── firms_active_fires.csv  # Optional: NASA FIRMS hotspot CSV
│
├── database/                   # Aligned GeoTIFF stack (output of alignment pipeline)
│
├── outputs/                    # All generated outputs
│   ├── checkpoints/            # Model weights (per algorithm)
│   ├── products/               # 3 COG TIFFs + GeoJSON hotspots
│   ├── visuals/                # Benchmark plots, saliency, split map
│   └── animations/             # UAV patrol & fire spread GIFs
│
├── src/wildfire/               # Core Python package
│   ├── data/
│   │   ├── alignment.py        # Multi-raster alignment & resampling
│   │   ├── boundary.py         # Shapefile boundary masking
│   │   ├── dataset.py          # Patch sampling & fire mask computation
│   │   ├── features.py         # 12 leak-free feature extraction
│   │   ├── firms_fetcher.py    # NASA FIRMS CSV fetch & rasterization
│   │   ├── scaler.py           # RobustChannelScaler
│   │   └── splits.py           # Spatial block split
│   ├── envs/
│   │   ├── active_patrol_env.py  # Factored multi-scale UAV Gymnasium env
│   │   └── fire_spread_sim.py    # Physics-informed fire spread simulator
│   ├── models/
│   │   ├── backbones.py        # CBAM, GroupNorm shared layers
│   │   ├── drl.py              # SAC, DQN, PPO, A3C agents
│   │   ├── segmentation.py     # LightweightResUNet (CBAM + Focal-Dice)
│   │   └── tabular.py          # LightGBM baseline
│   ├── training/
│   │   ├── trainer.py          # Unified training loop (all 6 models)
│   │   └── evaluator.py        # Spatial test evaluation & benchmarking
│   ├── inference/
│   │   ├── tiled_predictor.py  # 512×512+halo tiled inference
│   │   └── exporters.py        # COG, colormap, GeoJSON exporter
│   ├── viz/
│   │   ├── plots.py            # Benchmark, saliency, split map plots
│   │   └── animations.py       # GIF animations (UAV patrol, fire spread)
│   ├── config.py               # PlatformPaths, load_yaml_config
│   ├── pipeline.py             # High-level pipeline runners
│   └── cli.py                  # CLI entry point (wildfire.cli)
│
├── tests/
│   └── test_platform.py        # 11 unit & integration tests
│
├── legacy/                     # Archived v1.0 thesis code
│   ├── algorithms/             # Original DRL implementations
│   ├── core/                   # Original environments & networks
│   ├── scripts/                # Training & evaluation scripts
│   └── results/                # Legacy result CSVs & rasters
│
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── configs/default.yaml
```

---

## ⚡ Installation & Quickstart

### Prerequisites

- Python 3.11, Conda (recommended)
- NVIDIA GPU with ≥4 GB VRAM + CUDA 11.8 (CPU fallback supported)

### Setup

```bash
# 1. Create and activate conda environment
conda create -n wildfire python=3.11 -y
conda activate wildfire

# 2. Install PyTorch with CUDA 11.8
pip install torch==2.5.1+cu118 torchvision==0.20.1+cu118 \
    --index-url https://download.pytorch.org/whl/cu118

# 3. Install the platform package + dev dependencies
pip install -e ".[dev]"

# 4. Run the full test suite (all 11 tests should pass)
pytest -v
```

> **Windows note:** Use `D:\Miniconda\envs\wildfire\python.exe` explicitly if the system Python resolves to the Windows App Store stub.

---

## 🖥 CLI Reference

### Step 0 — Prepare Data

```bash
# Extract study area boundary polygon from thermal raster
python -m wildfire.cli extract-boundary --downsample 16

# Fetch Open-Meteo wind direction & (optionally) NASA FIRMS active fires
# Set FIRMS_MAP_KEY env var or pass --firms-key
python -m wildfire.cli fetch-data
python -m wildfire.cli fetch-data --firms-key YOUR_KEY
```

### Step 1 — Train

```bash
# Train all 6 models (SAC, DQN, PPO, A3C, ResUNet, LightGBM)
python -m wildfire.cli train \
    --models all \
    --downsample 8 \
    --epochs 15 \
    --episodes 60 \
    --device cuda

# Train only specific models
python -m wildfire.cli train --models sac,dqn --epochs 10 --device cuda

# Resume training (loads existing checkpoints, keeps other models in benchmark)
python -m wildfire.cli train --models sac --resume --episodes 80 --device cuda
```

> **Re-training after adding `firms_active_fires.csv`:** Only required if you change `target.mode` in `configs/default.yaml` to `firms` or `hybrid`. The default `thermal_anomaly` mode is unaffected by the CSV.

### Step 2 — Evaluate

```bash
# Evaluate all saved checkpoints on spatial test split
python -m wildfire.cli evaluate --downsample 8 --device cuda
```

### Step 3 — Predict (Inference Only)

```bash
# Export 3 COG TIFFs + GeoJSON hotspots from a saved checkpoint (no retraining)
python -m wildfire.cli predict --model sac --downsample 8 --device cuda
python -m wildfire.cli predict --model res_unet --downsample 8 --device cuda
```

### Step 4 — Animate & Multi-Seed Benchmark

```bash
# Generate UAV patrol + fire spread GIF animations
python -m wildfire.cli simulate --model sac --wind-dir 63.7 --steps 60

# Run multi-seed stability benchmark (mean +/- std)
python -m wildfire.cli multiseed --seeds 42,123,777 --downsample 16 --episodes 20 --epochs 8 --device cuda
```

---

## 🌐 REST API Reference

Start the FastAPI backend then visit **`http://127.0.0.1:8000/docs`** for interactive Swagger UI.

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

| Method | Endpoint | Description |
| :---: | :--- | :--- |
| `GET` | `/health` | Service health check |
| `GET` | `/api/v1/models` | List configured model names |
| `GET` | `/api/v1/benchmark` | Retrieve latest benchmark results |
| `GET` | `/api/v1/patrol-kpis` | Retrieve Active UAV Patrol efficiency KPIs |
| `GET` | `/api/v1/multiseed` | Retrieve Multi-Seed stability benchmark (`mean ± std`) |
| `GET` | `/api/v1/hotspots` | GeoJSON FeatureCollection of predicted hotspots |
| `GET` | `/api/v1/firms` | GeoJSON FeatureCollection of NASA FIRMS points |
| `GET` | `/api/v1/wind` | Prevailing wind direction & speed metadata |
| `GET` | `/api/v1/boundary` | Study area boundary GeoJSON |
| `GET` | `/api/v1/artifacts/{subdir}/{filename}` | Download any output file (visuals, animations, products) |
| `POST` | `/api/v1/fetch-data` | Trigger Open-Meteo + NASA FIRMS data fetch |
| `POST` | `/api/v1/train` | Queue async training job (returns `job_id`) |
| `GET` | `/api/v1/jobs/{job_id}` | Poll async training job status |
| `POST` | `/api/v1/predict` | Run tiled inference → 3 COGs + GeoJSON |
| `POST` | `/api/v1/simulate` | Physics-informed fire spread simulation |
| `POST` | `/api/v1/simulate-uav` | DRL UAV patrol simulation + GIF export |

---

## 🌐 Running the Web Platform

Open **two terminals** in the activated `wildfire` conda environment:

**Terminal 1 — FastAPI Backend:**
```bash
conda activate wildfire
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
# → Swagger UI: http://127.0.0.1:8000/docs
```

**Terminal 2 — Streamlit GIS Dashboard:**
```bash
conda activate wildfire
python -m streamlit run app/dashboard.py --server.port 8501
# → Dashboard:  http://localhost:8501
```

**Or launch both with Docker Compose:**
```bash
docker compose up --build
```

### Dashboard Tabs

| Tab | Contents |
| :--- | :--- |
| **🗺️ GIS Hotspots & Risk Map** | Interactive Folium map with Risk COG overlay, Confusion COG, study boundary, predicted hotspot clusters, NASA FIRMS points, basemap switcher (OpenStreetMap / Esri Satellite) |
| **📊 Spatial Benchmark** | Metric table + grouped bar chart (PR-AUC, ROC-AUC, F1, IoU) for all 6 models |
| **🎞️ Fire Spread & UAV** | Custom fire spread simulator (interactive sliders), trained DRL UAV patrol animation launcher |
| **🧠 Explainability & Audit** | Spatial block split map, DRL training curves, gradient saliency by environmental layer |

---

## ⚙️ Configuration

All behaviour is controlled by [`configs/default.yaml`](configs/default.yaml):

```yaml
data:
  target:
    mode: "thermal_anomaly"   # "thermal_anomaly" | "firms" | "hybrid"
    thermal_quantile: 0.92    # Top 8% hottest valid pixels
    thermal_z_threshold: 1.5  # Also fire if > mean + 1.5σ

  spatial_split:
    block_rows: 4
    block_cols: 4
    val_ratio: 0.2
    test_ratio: 0.2

drl:
  algorithms: ["ppo", "sac", "a3c", "dqn"]
  episodes: 60
  obs_patch_size: 11          # Local observation window

simulation:
  steps: 60
  wind_direction_deg: 63.7    # Overridden by Open-Meteo fetch
```

### Fire Mask Modes

| Mode | Ground Truth Source | Retrain Required? |
| :--- | :--- | :---: |
| `thermal_anomaly` | `thermal >= max(q92, mean + 1.5σ)` | No |
| `firms` | Rasterized NASA FIRMS CSV only | **Yes** |
| `hybrid` | Thermal anomaly **OR** FIRMS (union) | **Yes** |

---

## 📋 Data Requirements

Place raw rasters in `data/` with the following structure. All rasters are automatically aligned to the thermal raster's CRS, resolution, and extent by the alignment pipeline.

```
data/
├── thermal_raster_final.tif    # Landsat 8/9 Band 10 thermal (reference raster)
├── DEM_region_Clip.tif         # Digital Elevation Model (m)
├── lulc_area.tif               # Land Use / Land Cover (categorical)
├── NDMI_Clip_Resample.tif      # Normalized Difference Moisture Index
├── Qair_f_inst_Layer_C_Resam.tif   # Specific humidity (GLDAS)
├── windspeed_raster_Res_1.tif      # Wind speed (m/s)
├── soiltemp_Layer_Clip_Resample.tif # Soil temperature (K, GLDAS)
├── SoilMoist_S_tavg_Cl_Resam.tif   # Soil moisture (kg/m², GLDAS)
├── chirpsv3_Clip_Resample.tif       # Rainfall (mm, CHIRPS)
├── study_boundary.geojson       # Auto-generated by `extract-boundary`
└── firms_active_fires.csv       # Optional: NASA FIRMS VIIRS/MODIS CSV
```

> **Note:** Derived terrain features (`slope`, `aspect_sin`, `aspect_cos`, `twi_proxy`) and `fuel_index` are computed on-the-fly from DEM and LULC — no separate files needed.

---

## 📚 Legacy Thesis Documentation (v1.0)

<details>
<summary>Click to expand — Original v1.0 DRL Thesis (archived in <code>legacy/</code>)</summary>

**Engineer's Thesis** · University of Engineering and Technology, VNU Hanoi
*Deep Reinforcement Learning for Wildfire Hotspot Detection using Satellite Thermal Imagery*

The original thesis compared **11 RL algorithms** (A3C, DDPG, PPO, SAC, DQN, VPG, A2C, Q-Learning, Value Iteration, Policy Iteration, MCTS) in two environment formulations:

| Version | Observation | Network | Exploration |
| :--- | :--- | :--- | :--- |
| Original | 1D vector (16 features) | MLP | ε-greedy |
| Integrated CNN+ICM | 3D tensor [8, 11, 11] | Conv2D | ICM (curiosity) |

### v1.0 Results

| Model | AUC | F1 | PR-AUC | MSE |
| :--- | :---: | :---: | :---: | :---: |
| **A3C** | **0.98** | **0.82** | **0.96** | 0.07 |
| DDPG | 0.97 | 0.67 | 0.86 | 0.10 |
| VPG | 0.96 | 0.60 | 0.83 | 0.02 |
| SAC | 0.95 | 0.58 | 0.80 | **0.007** |
| PPO | 0.87 | 0.33 | 0.48 | 0.07 |
| DQN | 0.87 | 0.41 | 0.32 | 0.13 |

All v1.0 code is preserved in `legacy/` and is **not affected** by the v2.0 platform.

</details>

---

## 👤 Author

**Lê Toàn Thắng** — Student ID 21021441  
University of Engineering and Technology, Vietnam National University Hanoi  
📧 toanthangvietduc@gmail.com

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
