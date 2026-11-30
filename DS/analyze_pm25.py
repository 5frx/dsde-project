"""Reproducible Component 2 audit and PM2.5 analysis.

Usage:
    python analyze_pm25.py --csv data.csv --out output

Reads the prepared CSV and performs statistical analysis only.
Outputs audit, correlations, regression, and dashboard-ready CSVs.
"""
from pathlib import Path
import argparse
import json
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Configuration: column groups used throughout the analysis
# ---------------------------------------------------------------------------
VEHICLE_COLUMNS = [
    "car_count",
    "motorcycle_count",
    "bus_count",
    "truck_count",
]

WEATHER_COLUMNS = [
    "temperature_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "relative_humidity_2m",
    "cloud_cover",
    "surface_pressure",
]

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = ROOT / "data" / "processed" / "data.csv"

REQUIRED_COLUMNS = [
    "camera_id",
    "hourly_timestamp",
    "pm25",
    "sensor_id",
    "station_distance_m",
    "is_fallback",
    *VEHICLE_COLUMNS,
]


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def load_and_validate(csv_path: Path) -> pd.DataFrame:
    """Load CSV and verify required columns exist."""
    df = pd.read_csv(csv_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add local_time and total_vehicles columns."""
    df = df.copy()
    df["local_time"] = pd.to_datetime(df["hourly_timestamp"], errors="coerce")
    df["total_vehicles"] = df[VEHICLE_COLUMNS].sum(axis=1)
    return df


def aggregate_to_camera_hours(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate image-level rows to one row per camera-hour.

    Returns:
        (camera_hours, consistency_check)
    """
    group_cols = ["camera_id", "hourly_timestamp"]

    # Check for conflicting values within a camera-hour
    consistency = df.groupby(group_cols).agg(
        pm25_values=("pm25", "nunique"),
        source_values=("sensor_id", "nunique"),
    ).reset_index()

    # Mean for vehicle counts; first for metadata (pm25, sensor_id, weather, etc.)
    vehicle_cols = VEHICLE_COLUMNS + ["total_vehicles"]
    metadata_cols = [
        "pm25",
        "sensor_id",
        "location_id",
        "station_distance_m",
        "is_fallback",
        "location_en",
        *WEATHER_COLUMNS,
    ]
    available_metadata = [c for c in metadata_cols if c in df.columns]

    agg_dict = {**{v: "mean" for v in vehicle_cols}, **{v: "first" for v in available_metadata}}
    ch = df.groupby(group_cols, as_index=False).agg(agg_dict)

    # Add time features
    ch["local_time"] = pd.to_datetime(ch["hourly_timestamp"])
    ch["date"] = ch.local_time.dt.strftime("%Y-%m-%d")
    ch["hour_of_day"] = ch.local_time.dt.hour
    ch["total_vehicles"] = ch[VEHICLE_COLUMNS].sum(axis=1)

    return ch, consistency


def build_audit(df: pd.DataFrame, ch: pd.DataFrame, consistency: pd.DataFrame) -> dict:
    """Construct the audit dictionary."""
    pm25_valid_ch = ch[ch.pm25.notna()]

    return {
        "image_rows": len(df),
        "camera_hours": len(ch),
        "cameras": int(df.camera_id.nunique()),
        "stations": int(df.sensor_id.nunique()),
        "pm25_valid_images": int(df.pm25.notna().sum()),
        "pm25_valid_camera_hours": int(ch.pm25.notna().sum()),
        "pm25_missing_images": int(df.pm25.isna().sum()),
        "zero_pm25_camera_hours": int((ch.pm25 == 0).sum()),
        "fallback_share_pm25_camera_hours": float(pm25_valid_ch.is_fallback.mean()),
        "max_station_distance_m": float(ch.station_distance_m.max()),
        "pm25_conflicts_within_camera_hour": int((consistency.pm25_values > 1).sum()),
        "sensor_conflicts_within_camera_hour": int((consistency.source_values > 1).sum()),
        "start": str(df.local_time.min()),
        "end": str(df.local_time.max()),
        "unique_station_utc_hours": int(
            df[["sensor_id", "hour"]].drop_duplicates().shape[0]
        ) if "hour" in df.columns else None,
    }


def write_dashboard_datasets(ch: pd.DataFrame, df: pd.DataFrame, dash_dir: Path) -> None:
    """Write dashboard-ready CSV files to the dashboard directory."""
    dash_dir.mkdir(parents=True, exist_ok=True)

    # One row per camera
    coord_cols = [c for c in ["latitude", "longitude"] if c in df.columns]
    coords = df.groupby("camera_id", as_index=False).agg({c: "first" for c in coord_cols})

    # Camera names from raw cctv_info.csv (authoritative source)
    cctv_info_path = ROOT / "data" / "raw" / "cctv_info.csv"
    if cctv_info_path.exists():
        info = pd.read_csv(cctv_info_path)
        name_map = {}
        for row in info.itertuples():
            label = (
                row.location_en
                if isinstance(row.location_en, str) and "BMAcctv" not in row.location_en
                else row.location
            )
            name_map[row.camera_id] = str(label)
    else:
        name_map = {}

    cameras = ch.groupby("camera_id", as_index=False).agg(
        image_hours=("hourly_timestamp", "size"),
        avg_vehicles_per_frame=("total_vehicles", "mean"),
        avg_car_count=("car_count", "mean"),
        avg_motorcycle_count=("motorcycle_count", "mean"),
        avg_bus_count=("bus_count", "mean"),
        avg_truck_count=("truck_count", "mean"),
        avg_pm25=("pm25", "mean"),
        pm25_hours=("pm25", "count"),
        avg_station_distance_m=("station_distance_m", "mean"),
        fallback_share=("is_fallback", "mean"),
    )
    if len(coords.columns) > 1:
        cameras = cameras.merge(coords, on="camera_id", how="left")
    cameras["name"] = cameras.camera_id.map(lambda c: name_map.get(c, f"Camera {c}"))

    cameras.to_csv(dash_dir / "cameras.csv", index=False)

    # One row per camera-hour (with pm25_available flag)
    dashboard_hours = ch.copy()
    dashboard_hours["pm25_available"] = dashboard_hours.pm25.notna()
    dashboard_hours.to_csv(dash_dir / "camera_hours.csv", index=False)

    # One row per camera and hour-of-day
    hour_grid = ch.groupby(["camera_id", "hour_of_day"], as_index=False).agg(
        avg_vehicles_per_frame=("total_vehicles", "mean"),
        avg_pm25=("pm25", "mean"),
        camera_hours=("hourly_timestamp", "size"),
    )
    hour_grid.to_csv(dash_dir / "camera_hourly_profiles.csv", index=False)


def compute_spearman_correlations(valid: pd.DataFrame, out_dir: Path, dash_dir: Path) -> pd.DataFrame:
    """Compute Spearman correlations between PM2.5 and candidate variables."""
    # valid already has log_total from caller

    candidate_cols = [
        "total_vehicles",
        *VEHICLE_COLUMNS,
        *[c for c in WEATHER_COLUMNS if c in valid.columns],
    ]

    correlations = []
    for col in candidate_cols:
        pair = valid[["pm25", col]].dropna()
        if len(pair) < 30 or pair[col].nunique() < 2:
            continue
        rho, p = spearmanr(pair[col], pair.pm25)
        correlations.append({
            "variable": col,
            "n_camera_hours": len(pair),
            "spearman_rho": float(rho),
            "p_uncorrected": float(p),
        })

    corr_df = pd.DataFrame(correlations)
    if len(corr_df):
        corr_df["q_bh"] = multipletests(corr_df.p_uncorrected, method="fdr_bh")[1]
        corr_df = corr_df.sort_values("spearman_rho", key=abs, ascending=False)

    corr_df.to_csv(out_dir / "camera_hour_spearman.csv", index=False)
    corr_df.to_csv(dash_dir / "correlations.csv", index=False)
    return corr_df


def write_station_hour_summary(valid: pd.DataFrame, out_dir: Path, dash_dir: Path) -> None:
    """Aggregate to station-hour level (one row per sensor-hour)."""
    time_col = "hour" if "hour" in valid.columns else "hourly_timestamp"
    station = valid.groupby(["sensor_id", time_col], as_index=False).agg(
        pm25=("pm25", "first"),
        total_vehicles=("total_vehicles", "mean"),
        cameras=("camera_id", "nunique"),
    )
    station.to_csv(out_dir / "station_hour_summary.csv", index=False)
    station.to_csv(dash_dir / "station_hours.csv", index=False)


def fit_adjusted_model(valid: pd.DataFrame, out_dir: Path) -> tuple[list[dict], dict]:
    """Fit OLS with camera, hour, date FEs + weather, clustered by sensor."""
    formula = "pm25 ~ log_total + C(camera_id) + C(hour_of_day) + C(date)"
    weather_terms = [
        "temperature_2m",
        "precipitation",
        "wind_speed_10m",
        "relative_humidity_2m",
        "cloud_cover",
        "surface_pressure",
    ]
    for v in weather_terms:
        if v in valid.columns:
            formula += f" + {v}"

    model_vars = [
        "pm25",
        "log_total",
        "camera_id",
        "hour_of_day",
        "date",
        "sensor_id",
    ] + [v for v in weather_terms if v in formula]

    mdf = valid.dropna(subset=model_vars).copy()
    mdf["camera_id"] = mdf.camera_id.astype(str)
    mdf["sensor_id"] = mdf.sensor_id.astype(str)

    model = smf.ols(formula, mdf).fit(
        cov_type="cluster",
        cov_kwds={"groups": mdf.sensor_id},
    )

    # Extract key coefficients with clustered SEs
    keys = ["log_total"] + [v for v in weather_terms if v in model.params]
    rows = []
    for v in keys:
        lo, hi = model.conf_int().loc[v]
        rows.append({
            "term": v,
            "coefficient": model.params[v],
            "se_cluster_station": model.bse[v],
            "p_cluster_station": model.pvalues[v],
            "ci_low": lo,
            "ci_high": hi,
        })

    pd.DataFrame(rows).to_csv(out_dir / "adjusted_model.csv", index=False)

    model_info = {
        "n_camera_hours": int(model.nobs),
        "n_station_clusters": int(mdf.sensor_id.nunique()),
        "r_squared_in_sample": float(model.rsquared),
        "formula": formula,
        "warning": (
            "Observational association only; weather, location/time controls do not "
            "identify causal traffic effects. Model fit is in-sample."
        ),
    }
    (out_dir / "model_info.json").write_text(json.dumps(model_info, indent=2))
    return rows, model_info


def write_hourly_profiles(valid: pd.DataFrame, out_dir: Path) -> None:
    """Citywide temporal trend: aggregate by station-hour, then average stations per local hour."""
    v = valid.groupby(["date", "hour_of_day"], as_index=False).agg(
        pm25_mean=("pm25", "mean"),
        traffic_mean=("total_vehicles", "mean"),
        camera_hours=("pm25", "size"),
    )
    v.to_csv(out_dir / "hourly_profiles.csv", index=False)


def create_plots(valid: pd.DataFrame, out_dir: Path) -> None:
    """Generate and save analysis plots."""
    byhr = valid.groupby("hour_of_day").agg(
        pm25=("pm25", "mean"),
        traffic=("total_vehicles", "mean"),
    ).reset_index()

    # Hourly patterns: traffic and PM2.5
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(byhr.hour_of_day, byhr.traffic, marker="o")
    axes[0].set_ylabel("Vehicles per image (mean)")
    axes[0].set_title("Camera-hour traffic and attributed PM2.5 across hours")
    axes[1].plot(byhr.hour_of_day, byhr.pm25, marker="o")
    axes[1].set_ylabel("PM2.5 (OpenAQ reported units)")
    axes[1].set_xlabel("Local hour (Bangkok)")
    fig.tight_layout()
    fig.savefig(out_dir / "hourly_patterns.png", dpi=160)
    plt.close(fig)

    # Hexbin density plot: traffic vs PM2.5
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hexbin(
        valid.total_vehicles,
        valid.pm25,
        gridsize=34,
        mincnt=1,
        bins="log",
    )
    ax.set(
        xlabel="Mean vehicles per CCTV frame, camera-hour",
        ylabel="PM2.5 attributed to camera, station-hour",
        title="Association (density; camera-hour units)",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "traffic_pm25_density.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def ensure_de_output(csv_path: Path) -> None:
    """If DE's processed data.csv doesn't exist, run DE/main.py to generate it."""
    if csv_path.exists():
        return
    print(f"[DS] Input not found: {csv_path}. Running DE pipeline...")
    repo_root = Path(__file__).resolve().parent.parent
    de_main = repo_root / "DE" / "main.py"
    if not de_main.exists():
        raise FileNotFoundError(f"DE/main.py not found at {de_main}")
    result = subprocess.run(
        [sys.executable, str(de_main)],
        cwd=repo_root,
        capture_output=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"DE pipeline failed with return code {result.returncode}")
    if not csv_path.exists():
        raise FileNotFoundError(f"DE pipeline ran but {csv_path} was not created")


def run(src: str, out: str, auto_de: bool = True) -> tuple[dict, pd.DataFrame, list[dict], dict]:
    """Run the full Component 2 analysis pipeline."""
    src_path = Path(src)
    out_path = Path(out)
    out_path.mkdir(parents=True, exist_ok=True)

    if auto_de:
        ensure_de_output(src_path)

    # 1. Load and validate
    df = load_and_validate(src_path)
    df = add_derived_columns(df)

    # 2. Aggregate to camera-hours
    ch, consistency = aggregate_to_camera_hours(df)

    # 3. Audit
    audit = build_audit(df, ch, consistency)
    (out_path / "audit.json").write_text(json.dumps(audit, indent=2))
    ch.to_csv(out_path / "camera_hours.csv", index=False)

    # 4. Dashboard-ready datasets
    write_dashboard_datasets(ch, df, out_path / "dashboard")

    # 5. Correlations (camera-hours with valid PM2.5)
    valid = ch.dropna(subset=["pm25"]).copy()
    valid["log_total"] = np.log1p(valid["total_vehicles"])
    corr_df = compute_spearman_correlations(valid, out_path, out_path / "dashboard")

    # 6. Station-hour summary
    write_station_hour_summary(valid, out_path, out_path / "dashboard")

    # 7. Adjusted regression model
    model_rows, model_info = fit_adjusted_model(valid, out_path)

    # 8. Hourly profiles
    write_hourly_profiles(valid, out_path)

    # 9. Plots
    create_plots(valid, out_path)

    # 10. Print summary
    print(json.dumps({
        "audit": audit,
        "top_correlations": corr_df.head(12).to_dict("records"),
        "adjusted_log_total": model_rows[0],
        "model": model_info,
    }, indent=2, default=str))

    return audit, corr_df, model_rows, model_info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Component 2 PM2.5 analysis")
    parser.add_argument("--csv", default=str(DEFAULT_CSV), help="Input CSV path")
    parser.add_argument("--out", default="output", help="Output directory")
    parser.add_argument("--no-auto-de", action="store_true", help="Disable auto-running DE pipeline if input missing")
    args = parser.parse_args()
    run(args.csv, args.out, auto_de=not args.no_auto_de)