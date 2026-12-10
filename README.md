# Bangkok CCTV Traffic & PM2.5 Analysis

End-to-end pipeline: **CCTV frames → vehicle counts (YOLOv8) → enriched dataset → statistical analysis → interactive dashboard**.

## About

This project asks a simple question: **does traffic actually drive Bangkok's PM2.5?** We count vehicles from CCTV footage with YOLOv8, match each camera to nearby PM2.5 sensors, layer in weather and points of interest, then use statistical analysis to find out what really moves the air. The result is an interactive dashboard that walks through the finding, the expectations, and the evidence — plus an Explore page for digging into the data yourself.

## Live Dashboard

The interactive dashboard is deployed at **[cctv-pm25-dsde-chula.streamlit.app](https://cctv-pm25-dsde-chula.streamlit.app/)**.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place CCTV images (see "Data Setup" below)

# 3. Run dashboard (auto-runs DE → DS if needed)
streamlit run VIZ/main.py
```

## Project Structure

```
dsde-project/
├── DE/                     # Data Engineering — data gathering & enrichment
│   ├── main.py             # Orchestrates: images → counts → weather → PM2.5 → POI
│   ├── api/                # External API clients (OpenAQ, Open-Meteo, Overpass)
│   └── base_and_object_detection/  # YOLOv8 vehicle detection
│
├── DS/                     # Data Science — statistical analysis
│   ├── analyze_pm25.py     # Audit, correlations, regression, dashboard CSVs
│   └── output/             # Generated: dashboard CSVs, model artifacts, plots
│
├── VIZ/                    # Dashboard — Streamlit apps
│   ├── main.py             # Navigation + auto-runs DS if needed
│   ├── story.py            # Guided narrative (6 steps)
│   └── explore.py          # Interactive filters, maps, charts
│
├── data/
│   ├── raw/                # External inputs (cctv_info.csv, OSM PBF)
│   ├── processed/          # DE output (data.csv) + sensor metadata
│   ├── cached/             # API caches (OpenAQ, weather)
│   └── image/cctv_images/  # CCTV frames (see Data Setup)
│
├── requirements.txt        # All Python dependencies
└── .env                    # API keys (OPENAQ_API_KEY)
```

## Data Flow

```
CCTV frames (data/image/cctv_images/)
       ↓ DE/base.py + OD.py (YOLOv8)
Vehicle counts (Carcounts.csv)
       ↓ DE/main.py + api/*.py (OpenAQ, Open-Meteo, Overpass)
Enriched dataset (data/processed/data.csv)
       ↓ DS/analyze_pm25.py
Dashboard CSVs (DS/output/dashboard/*.csv) + model artifacts
       ↓ VIZ/main.py → VIZ/story.py / VIZ/explore.py
Interactive dashboard
```

## Data Setup

### CCTV Images (Required for DE)
- **Size**: ~1.5 GB ZIP
- **Source**: Google Drive (update `CCTV_IMAGES_DRIVE_URL` in `DE/main.py`)
- **Structure after unzipping**:
  ```
  data/image/cctv_images/
    141/141_<location>_20260825_060123.jpg
    142/...
    ...
  ```
- Folder names must match `camera_id` in `data/raw/cctv_info.csv`

### API Keys
Create `.env` in repo root:
```
OPENAQ_API_KEY=your_openaq_key
```

## Running Manually

### DE only (build `data/processed/data.csv`)
```bash
python DE/main.py
# Auto-exits with instructions if CCTV images missing
```

### DS only (statistical analysis → `DS/output/`)
```bash
python DS/analyze_pm25.py
# Auto-runs DE if data/processed/data.csv missing
# Use --no-auto-de to disable
```

### VIZ only (dashboard)
```bash
streamlit run VIZ/main.py
# Auto-runs DS (and DE) if dashboard data missing
# Disable with: DSDE_NO_AUTO_DS=1 streamlit run VIZ/main.py
```

## Auto-Run Pipeline

| Layer | Trigger | Command |
|-------|---------|---------|
| VIZ → DS | Dashboard files missing | `streamlit run VIZ/main.py` |
| DS → DE | `data/processed/data.csv` missing | `python DS/analyze_pm25.py` |
| DE | CCTV images missing | `python DE/main.py` (exits with instructions) |

## Key Outputs

| File | Description |
|------|-------------|
| `DS/output/dashboard/camera_hours.csv` | Per camera-hour: traffic, PM2.5, weather |
| `DS/output/dashboard/cameras.csv` | Per camera: location, averages, PM2.5 source |
| `DS/output/dashboard/correlations.csv` | Spearman ρ vs PM2.5 (BH-corrected) |
| `DS/output/adjusted_model.csv` | OLS coefficients (clustered by sensor) |
| `DS/output/audit.json` | Dataset quality metrics |
| `DS/output/sensitivity_spearman.csv` | Correlation robustness slices |

## Dashboard Pages

| Page | Content |
|------|---------|
| **The story** | 6-step guided narrative: finding, expectation, reality, number, what moves PM2.5, meaning |
| **Explore** | Filters (date, hour, source, camera), map, camera explorer, correlations, data quality |

## Reproducibility

- All analysis numbers computed from `DS/output/` — nothing hardcoded
- `DS/analyze_pm25.py` is the single source of truth for statistics
- Run `python DS/analyze_pm25.py` to regenerate everything from `data/processed/data.csv`

## Limitations

- One week (Aug 25–31, 2026), daytime only (06:00–21:00), rainy season
- PM2.5 from nearest OpenAQ sensor (median ~1 km away; 40% fallback)
- Low-cost sensors read ~50% of Air4Thai reference monitors
- Vehicle counts = YOLOv8 detections per frame (10-min snapshots), not flow counts
- Associational only — no causal identification

## AI Disclosure

See [AI_DISCLOSURE.md](AI_DISCLOSURE.md) for details on how Claude and Nemotron were used in this project.