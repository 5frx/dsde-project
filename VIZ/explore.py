"""Component 3: Bangkok CCTV traffic and PM2.5 dashboard (Streamlit).

Opened from VIZ/main.py as the "Explore the data" page.

Reads the visualization-ready CSVs that DS writes to
DS/output/dashboard/, plus VIZ/data/pm25_sensors.csv (who runs each
PM2.5 sensor, from DE/fetch_sensor_metadata.py). Camera names come from
DS/output/dashboard/cameras.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st


# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DASH_DIR = ROOT / "DS" / "output" / "dashboard"
SENSORS_PATH = ROOT / "VIZ" / "data" / "pm25_sensors.csv"  # copy of data/processed/pm25_sensors.csv, which is gitignored

# Column label mappings
VEHICLE_LABELS = {
    "car_count": "Car",
    "motorcycle_count": "Motorcycle",
    "bus_count": "Bus",
    "truck_count": "Truck",
}

WEATHER_LABELS = {
    "temperature_2m": "Temperature (°C)",
    "precipitation": "Rain (mm)",
    "wind_speed_10m": "Wind speed (km/h)",
    "relative_humidity_2m": "Humidity (%)",
    "cloud_cover": "Cloud cover (%)",
    "surface_pressure": "Surface pressure (hPa)",
}

# Color palette
C_BLUE = "#2a78d6"
C_ORANGE = "#eb6834"
C_AQUA = "#1baf7a"
C_VIOLET = "#6250d6"

CLASS_COLORS = {
    "Car": C_BLUE,
    "Motorcycle": C_ORANGE,
    "Bus": C_AQUA,
    "Truck": C_VIOLET,
}

SOURCE_COLORS = {
    "Air4Thai (government)": C_BLUE,
    "Low-cost sensor": C_ORANGE,
    "No reading": "#9b9a94",
}

SEQ_BLUE = ["#dbe9f9", "#9cc3ef", "#5b9be3", "#2a78d6", "#1a539a", "#0f3463"]
GRID_COLOR = "#ebe9e3"
INK = "#1b1b19"
MUTED = "#5f5d56"
FONT = "IBM Plex Sans, IBM Plex Sans Thai, sans-serif"


# ---------------------------------------------------------------------------
# CSS styling
# ---------------------------------------------------------------------------
CSS = """
<style>
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1360px;}
[data-testid="stMetricValue"], [data-testid="stDataFrame"], .js-plotly-plot text {font-variant-numeric: tabular-nums;}
[data-testid="stMetricLabel"] p {font-size: 0.82rem; color: #5f5d56;}
[data-testid="stMetric"] {padding: 0.15rem 0;}
::selection {background: #cfe0f5; color: #1b1b19;}
[role="tablist"] {gap: 1.75rem;}
[data-testid="stTab"] {padding-top: 0.55rem; padding-bottom: 0.55rem;}
[data-testid="stTab"] p {font-size: 0.97rem; font-weight: 500;}
[role="tabpanel"] {padding-top: 1.2rem;}
h2, h3 {margin-top: 0.4rem;}
.lede {color: #3d3c37; font-size: 1rem; line-height: 1.55; max-width: 72ch; margin: -0.35rem 0 0.9rem;}
.dash-sub {color: #5f5d56; font-size: 0.95rem; margin: -0.6rem 0 1.1rem;}
[data-testid="stSidebar"] h2 {font-size: 1.05rem;}
:focus-visible {outline: 2px solid #163a63; outline-offset: 2px;}
@media (max-width: 640px) {
  [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) {flex-flow: row wrap; gap: 0.75rem 1rem;}
  [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"] {flex: 1 1 calc(50% - 0.5rem) !important; min-width: calc(50% - 0.5rem) !important;}
}
</style>
"""


def lede(text: str) -> None:
    """Render a lead paragraph with custom styling."""
    st.markdown(f'<p class="lede">{text}</p>', unsafe_allow_html=True)


st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    """Load and merge all dashboard data sources."""
    # Core dashboard CSVs from Component 2
    hours = pd.read_csv(DASH_DIR / "camera_hours.csv", parse_dates=["hourly_timestamp"])
    cams = pd.read_csv(DASH_DIR / "cameras.csv")
    corr = pd.read_csv(DASH_DIR / "correlations.csv")
    stations = pd.read_csv(DASH_DIR / "station_hours.csv", parse_dates=["hourly_timestamp"])

    # Sensor metadata (provider, type)
    if SENSORS_PATH.exists():
        sensors = pd.read_csv(SENSORS_PATH)
    else:
        # Fallback: create minimal sensor info from the data itself
        sensors = pd.DataFrame({"sensor_id": hours.sensor_id.dropna().unique()})
        sensors["sensor_type"] = "Unknown"
        sensors["station_name"] = sensors.sensor_id.astype("Int64").astype(str)
        sensors["provider"] = "Unknown"

    # Merge sensor info into hours and stations
    sensor_cols = ["sensor_id", "sensor_type", "station_name", "provider"]
    hours = hours.merge(sensors[sensor_cols], on="sensor_id", how="left")
    hours["sensor_type"] = hours["sensor_type"].fillna("No reading")
    hours["date"] = hours.hourly_timestamp.dt.date
    hours["weekday"] = hours.hourly_timestamp.dt.day_name().str[:3]
    stations = stations.merge(sensors, on="sensor_id", how="left")

    # Camera names already come from DS/output/dashboard/cameras.csv

    # Main PM2.5 source per camera (mode across hours)
    main_source = (
        hours.dropna(subset=["pm25"])
        .groupby("camera_id")["sensor_type"]
        .agg(lambda s: s.mode().iat[0])
    )
    cams["pm25_source"] = cams.camera_id.map(main_source).fillna("No reading")

    # Merge camera names into hours
    hours = hours.merge(cams[["camera_id", "name"]], on="camera_id", how="left")

    return hours, cams, corr, stations, sensors


# ---------------------------------------------------------------------------
# Chart styling helpers
# ---------------------------------------------------------------------------
def style_figure(fig: go.Figure, height: int = 340, legend: bool = True) -> go.Figure:
    """Apply consistent styling to Plotly figures."""
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=70 if legend else 40, b=10),
        title_y=0.97,
        title_yanchor="top",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.0, x=0, title=None
        ) if legend else None,
        showlegend=legend,
        hoverlabel=dict(namelength=-1, font_family=FONT, bgcolor="#ffffff", bordercolor=GRID_COLOR),
        font=dict(family=FONT, size=13, color=MUTED),
        title=dict(x=0, xanchor="left", font=dict(family=FONT, size=14, color=INK, weight=600)),
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zeroline=False, linecolor=GRID_COLOR, title_font_size=12)
    fig.update_yaxes(gridcolor=GRID_COLOR, zeroline=False, title_font_size=12)
    return fig


def spearman_corr(a: pd.Series, b: pd.Series) -> float:
    """Compute Spearman rank correlation, returning NaN if insufficient data."""
    ok = a.notna() & b.notna()
    if ok.sum() < 30:
        return np.nan
    return a[ok].rank().corr(b[ok].rank())


def gov_sensor_corr(hours_all: pd.DataFrame, stations_all: pd.DataFrame, sensors: pd.DataFrame) -> float:
    """Compute government-only Spearman ρ on sensor-hours (one row per sensor-hour),
    matching Story's methodology. Deduplicates by sensor_id + hour."""
    # stations_all already has sensor_type from load_data()
    gov = stations_all[stations_all.sensor_type == "Air4Thai (government)"].copy()
    if len(gov) < 30:
        return np.nan
    return spearman_corr(gov.total_vehicles, gov.pm25)


# ---------------------------------------------------------------------------
# Load data (cached)
# ---------------------------------------------------------------------------
hours_all, cams_all, corr_c2, stations_all, sensors = load_data()


# ---------------------------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------------------------
st.sidebar.header("Filters")

# Date range
dates = sorted(hours_all.date.unique())
d0, d1 = st.sidebar.select_slider(
    "Dates",
    options=dates,
    value=(dates[0], dates[-1]),
    format_func=lambda d: pd.Timestamp(d).strftime("%a %d %b"),
)

# Hour range
h0, h1 = st.sidebar.slider("Hours of the day", 6, 21, (6, 21))

# PM2.5 source filter
gov_count = int((sensors.sensor_type == "Air4Thai (government)").sum())
lowcost_count = int((sensors.sensor_type == "Low-cost sensor").sum())
_lc_pm = hours_all.loc[hours_all.sensor_type == "Low-cost sensor", "pm25"].mean()
_gov_pm = hours_all.loc[hours_all.sensor_type == "Air4Thai (government)", "pm25"].mean()
lc_ratio = _lc_pm / _gov_pm if _gov_pm else float("nan")
source_options = ["Air4Thai (government)", "Low-cost sensor"]
sources = st.sidebar.multiselect(
    "PM2.5 source",
    source_options,
    default=["Air4Thai (government)"],
    help=(
        f"Component 2 matched each camera to the nearest OpenAQ PM2.5 sensor. "
        f"{gov_count} of the {len(sensors)} are Air4Thai reference monitors; "
        f"{lowcost_count} are low-cost sensors (AirGradient, Clarity). Low-cost "
        f"sensors read {lc_ratio:.0%} as high as Air4Thai on average. "
        "Default matches the Story's government-only finding."
    ),
)

# Camera selector
cam_labels = {r.camera_id: f"{r.camera_id} · {r.name}" for r in cams_all.itertuples()}
picked = st.sidebar.multiselect(
    "Cameras (empty = all)",
    list(cam_labels),
    format_func=cam_labels.get,
)

# Apply filters
mask = (
    hours_all.date.between(d0, d1)
    & hours_all.hourly_timestamp.dt.hour.between(h0, h1)
)
if picked:
    mask &= hours_all.camera_id.isin(picked)

hours = hours_all[mask].copy()

# Filter PM2.5 by source; keep traffic rows so traffic views are unaffected
pm_ok = hours.sensor_type.isin(sources)
hours["pm25_f"] = hours.pm25.where(pm_ok)

st.sidebar.caption(
    f"{len(hours):,} camera-hours · {hours.camera_id.nunique()} cameras · "
    f"{hours.pm25_f.notna().sum():,} with PM2.5"
)
st.sidebar.divider()
st.sidebar.caption(
    "Vehicle counts are YOLOv8 detections per CCTV frame (a snapshot every 10 min), "
    "averaged per hour. PM2.5 is the matched station's hourly reading (µg/m³), "
    "shared by nearby cameras."
)

if hours.empty:
    st.warning("No data for these filters.")
    st.stop()


# ---------------------------------------------------------------------------
# Header with key metrics
# ---------------------------------------------------------------------------
st.title("Bangkok CCTV traffic and PM2.5")

# Pull observation metadata from the Component 2 audit
_audit_path = ROOT / "DS" / "output" / "audit.json"
if _audit_path.exists():
    import json as _json
    _audit = _json.loads(_audit_path.read_text())
    _start = _audit.get("start", "")
    _end = _audit.get("end", "")
    _cams = _audit.get("cameras", "N/A")
    _start_day = _start[:10] if _start else ""
    _end_day = _end[:10] if _end else ""
    _subtitle = f"{_cams} BMA traffic cameras, {_start_day}–{_end_day}, 06:00–21:00."
else:
    _subtitle = "Bangkok BMA traffic cameras, 25–31 August 2026, 06:00–21:00."

st.markdown(
    f'<p class="dash-sub">{_subtitle} '
    'Vehicle counts from YOLOv8, PM2.5 from the nearest OpenAQ sensor.</p>',
    unsafe_allow_html=True,
)

k1, k2, k3, k4, k5 = st.container(border=True).columns(5)
k1.metric("Cameras", hours.camera_id.nunique())
k2.metric("Camera-hours", f"{len(hours):,}")
k3.metric("Vehicles per frame", f"{hours.total_vehicles.mean():.1f}")
k4.metric(
    "Mean PM2.5",
    f"{hours.pm25_f.mean():.1f} µg/m³" if hours.pm25_f.notna().any() else "–",
)
# Government-only ρ (matches Story): use sensor-hours, not camera-hours
if set(sources) == {"Air4Thai (government)"}:
    rho_display = gov_sensor_corr(hours_all, stations_all, sensors)
    rho_label = "Traffic vs PM2.5 (ρ, gov sensors)"
    rho_help = ("Spearman ρ on government sensor-hours (one row per sensor-hour, "
                "deduplicated). Matches Story's headline finding.")
else:
    rho_display = spearman_corr(hours.total_vehicles, hours.pm25_f)
    rho_label = "Traffic vs PM2.5 (ρ)"
    rho_help = "Spearman rank correlation across the filtered camera-hours. Descriptive only."

k5.metric(
    rho_label,
    "–" if np.isnan(rho_display) else f"{rho_display:+.2f}",
    help=rho_help,
)

# Tab navigation
tab_over, tab_map, tab_cam, tab_rel, tab_q = st.tabs(
    ["Daily patterns", "Map", "Camera explorer", "Traffic vs PM2.5", "Data quality"]
)


# ---------------------------------------------------------------------------
# Tab 1: Daily patterns
# ---------------------------------------------------------------------------
with tab_over:
    st.subheader("When is traffic heaviest, and when is the air worst?")
    lede(
        "Traffic builds through the day and drops after 18:00. PM2.5 climbs in the evening "
        "at low-cost sensors, while Air4Thai-provided readings stay nearly flat all day "
        "(pick Air4Thai in the PM2.5 source filter to see it). That evening rise is what "
        "produces the small negative raw correlation."
    )

    # Aggregate by hour
    by_hour = hours.groupby(hours.hourly_timestamp.dt.hour).agg(
        traffic=("total_vehicles", "mean"),
        pm25=("pm25_f", "mean"),
        **{v: (v, "mean") for v in VEHICLE_LABELS},
    ).reset_index(names="hour")

    c1, c2 = st.columns(2)

    # Stacked bar: vehicles by class
    long = by_hour.melt("hour", list(VEHICLE_LABELS), "cls", "count")
    long["cls"] = long.cls.map(VEHICLE_LABELS)
    fig = px.bar(
        long,
        x="hour",
        y="count",
        color="cls",
        color_discrete_map=CLASS_COLORS,
        labels={"hour": "Hour of day", "count": "Vehicles per frame", "cls": "Class"},
        title="Vehicles per frame by hour",
    )
    fig.update_traces(
        marker_line_width=1,
        marker_line_color="rgba(255,255,255,0.9)",
        hovertemplate="%{x}:00 · %{y:.1f}<extra>%{fullData.name}</extra>",
    )
    c1.plotly_chart(style_figure(fig), width="stretch")

    # Line: PM2.5 by hour
    fig = px.line(
        by_hour,
        x="hour",
        y="pm25",
        markers=True,
        title="PM2.5 by hour",
        labels={"hour": "Hour of day", "pm25": "PM2.5 (µg/m³)"},
    )
    fig.update_traces(
        line_color=C_BLUE,
        line_width=2,
        marker_size=8,
        hovertemplate="%{x}:00 · %{y:.1f} µg/m³<extra></extra>",
    )
    c2.plotly_chart(style_figure(fig, legend=False), width="stretch")

    # Day-by-hour heatmaps
    st.subheader("Day by hour")
    c1, c2 = st.columns(2)
    for col, metric, title, unit in [
        (c1, "total_vehicles", "Vehicles per frame", ""),
        (c2, "pm25_f", "PM2.5", " µg/m³"),
    ]:
        grid = hours.pivot_table(
            index=hours.hourly_timestamp.dt.strftime("%a %d"),
            columns=hours.hourly_timestamp.dt.hour,
            values=metric,
            aggfunc="mean",
        )
        grid = grid.reindex(sorted(grid.index, key=lambda s: s[-2:]))

        fig = go.Figure(
            go.Heatmap(
                z=grid.values,
                x=grid.columns,
                y=grid.index,
                colorscale=SEQ_BLUE,
                xgap=2,
                ygap=2,
                colorbar=dict(thickness=10),
                hovertemplate="%{y} %{x}:00 · %{z:.1f}" + unit + "<extra></extra>",
            )
        )
        fig.update_layout(title=title, xaxis_title="Hour of day")
        col.plotly_chart(style_figure(fig, 300, legend=False), width="stretch")

    st.caption(
        "Blank cells are hours with no frames (for example the camera outage "
        "on the morning of 27 Aug)."
    )


# ---------------------------------------------------------------------------
# Tab 2: Map
# ---------------------------------------------------------------------------
with tab_map:
    metric_names = {
        "total_vehicles": "Vehicles per frame",
        "pm25_f": "PM2.5 (µg/m³)",
        "truck_share": "Truck share (%)",
        "motorcycle_share": "Motorcycle share (%)",
    }

    st.subheader("Where traffic and PM2.5 concentrate")
    lede("Each dot is a camera, sized by vehicles per frame. Pick what the colour shows; hover a dot for details.")

    metric = st.radio(
        "Colour cameras by",
        list(metric_names),
        format_func=metric_names.get,
        horizontal=True,
    )

    # Per-camera aggregates
    per_cam = hours.groupby("camera_id").agg(
        total_vehicles=("total_vehicles", "mean"),
        pm25_f=("pm25_f", "mean"),
        truck=("truck_count", "mean"),
        moto=("motorcycle_count", "mean"),
    ).reset_index()

    per_cam["truck_share"] = 100 * per_cam.truck / per_cam.total_vehicles.replace(0, np.nan)
    per_cam["motorcycle_share"] = 100 * per_cam.moto / per_cam.total_vehicles.replace(0, np.nan)

    per_cam = per_cam.merge(
        cams_all[["camera_id", "name", "latitude", "longitude", "pm25_source"]],
        on="camera_id",
    )
    per_cam = per_cam.dropna(subset=[metric])

    if per_cam.empty:
        st.info("No values for this metric with the current filters.")
    else:
        # Color mapping using SEQ_BLUE palette
        lo, hi = per_cam[metric].quantile([0.02, 0.98])
        normalized = ((per_cam[metric] - lo) / (hi - lo if hi > lo else 1)).clip(0, 1)
        rgb_palette = [
            tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) for h in SEQ_BLUE
        ]
        per_cam["color"] = [
            list(rgb_palette[int(round(v * (len(rgb_palette) - 1)))]) + [230]
            for v in normalized
        ]
        per_cam["radius"] = 90 + 14 * per_cam.total_vehicles
        per_cam["label"] = per_cam[metric].round(1)
        per_cam["metric_name"] = metric_names[metric]

        layers = [
            pdk.Layer(
                "ScatterplotLayer",
                per_cam,
                get_position=["longitude", "latitude"],
                get_fill_color="color",
                get_radius="radius",
                stroked=True,
                get_line_color=[255, 255, 255],
                line_width_min_pixels=1,
                pickable=True,
            )
        ]

        # Add sensor locations when PM2.5 is selected
        if metric == "pm25_f" and "station_lat" in sensors.columns:
            used_sensors = sensors[sensors.sensor_type.isin(sources)].assign(
                name=lambda x: "Sensor: " + x.station_name + " (" + x.provider + ")",
                camera_id="",
                label="",
                metric_name="",
                pm25_source=lambda x: x.sensor_type,
            )
            layers.append(
                pdk.Layer(
                    "ScatterplotLayer",
                    used_sensors,
                    get_position=["station_lon", "station_lat"],
                    get_fill_color=[11, 11, 11, 230],
                    get_radius=70,
                    radius_min_pixels=4,
                    pickable=True,
                )
            )

        st.pydeck_chart(
            pdk.Deck(
                layers=layers,
                map_style=None,
                initial_view_state=pdk.ViewState(
                    latitude=per_cam.latitude.mean(),
                    longitude=per_cam.longitude.mean(),
                    zoom=11.2,
                ),
                tooltip={
                    "html": (
                        "<b>{name}</b><br/>Camera {camera_id}<br/>"
                        "{metric_name}: {label}<br/>PM2.5 source: {pm25_source}"
                    )
                },
            ),
            height=540,
        )
        st.caption(
            f"Colour: {metric_names[metric]}, light = {lo:.1f} to dark = {hi:.1f}. "
            "Marker size = vehicles per frame. With PM2.5 selected, black dots are the matched sensors."
        )

        # Top cameras table
        top_cols = list(dict.fromkeys(["camera_id", "name", metric, "total_vehicles", "pm25_source"]))
        top = per_cam.sort_values(metric, ascending=False)[top_cols]
        rename_map = {**metric_names, "camera_id": "Camera", "name": "Location", "pm25_source": "PM2.5 source"}
        st.dataframe(
            top.rename(columns=rename_map).round(1),
            hide_index=True,
            width="stretch",
            height=260,
        )


# ---------------------------------------------------------------------------
# Tab 3: Camera explorer
# ---------------------------------------------------------------------------
with tab_cam:
    st.subheader("One camera, hour by hour")

    cam = st.selectbox(
        "Camera",
        list(cam_labels),
        format_func=cam_labels.get,
        index=list(cam_labels).index(picked[0]) if picked else 0,
    )

    # Filter to this camera and date range
    ch = hours_all[
        (hours_all.camera_id == cam) & hours_all.date.between(d0, d1)
    ].sort_values("hourly_timestamp")

    # Reindex to hourly grid so gaps (overnight) show as broken lines
    grid_ts = pd.date_range(
        ch.hourly_timestamp.min(), ch.hourly_timestamp.max(), freq="h", name="hourly_timestamp"
    )
    ch_plot = ch.set_index("hourly_timestamp").reindex(grid_ts).reset_index()

    # Key metrics
    a, b, c, d = st.container(border=True).columns(4)
    a.metric("Vehicles per frame", f"{ch.total_vehicles.mean():.1f}")
    b.metric("Mean PM2.5", f"{ch.pm25.mean():.1f} µg/m³")
    c.metric("Sensor distance", f"{ch.station_distance_m.mean() / 1000:.1f} km")
    d.metric("Fallback sensor", f"{100 * ch.is_fallback.mean():.0f}% of hours")

    # Sensor provenance
    sens = (
        ch.dropna(subset=["station_name"])
        .groupby(["station_name", "provider"])
        .size()
        .reset_index(name="hours")
    )
    st.caption(
        "PM2.5 from: "
        + "; ".join(f"{r.station_name} ({r.provider}, {r.hours} h)" for r in sens.itertuples())
    )

    # Vehicles by class (stacked bar)
    long = ch_plot.melt("hourly_timestamp", list(VEHICLE_LABELS), "cls", "count")
    long["cls"] = long.cls.map(VEHICLE_LABELS)
    fig = px.bar(
        long,
        x="hourly_timestamp",
        y="count",
        color="cls",
        color_discrete_map=CLASS_COLORS,
        labels={"hourly_timestamp": "", "count": "Vehicles per frame", "cls": "Class"},
        title="Vehicles per frame (hourly mean)",
    )
    fig.update_traces(
        marker_line_width=0,
        hovertemplate="%{y:.1f}<extra>%{fullData.name}</extra>",
    )
    fig.update_layout(hovermode="x unified", bargap=0.15)
    st.plotly_chart(style_figure(fig, 300), width="stretch")

    # PM2.5 time series
    fig = px.line(
        ch_plot,
        x="hourly_timestamp",
        y="pm25",
        markers=True,
        title="PM2.5 at the matched sensor",
        labels={"hourly_timestamp": "", "pm25": "PM2.5 (µg/m³)"},
    )
    fig.update_traces(
        line_color=C_BLUE,
        line_width=2,
        marker_size=6,
        connectgaps=False,
        hovertemplate="%{x|%a %d %H:00} · %{y:.1f} µg/m³<extra></extra>",
    )
    st.plotly_chart(style_figure(fig, 260, legend=False), width="stretch")

    # Weather variable selector
    w = st.selectbox("Weather variable", list(WEATHER_LABELS), format_func=WEATHER_LABELS.get)
    fig = px.line(
        ch_plot,
        x="hourly_timestamp",
        y=w,
        title=WEATHER_LABELS[w],
        labels={"hourly_timestamp": "", w: WEATHER_LABELS[w]},
    )
    fig.update_traces(
        line_color=C_AQUA if w != "precipitation" else C_BLUE,
        line_width=2,
        hovertemplate="%{x|%a %d %H:00} · %{y:.1f}<extra></extra>",
    )
    st.plotly_chart(style_figure(fig, 220, legend=False), width="stretch")
    st.caption("Gaps are overnight (no frames 21:00–06:00) or hours without a reading.")


# ---------------------------------------------------------------------------
# Tab 4: Traffic vs PM2.5 relationships
# ---------------------------------------------------------------------------
with tab_rel:
    st.subheader("What moves with PM2.5?")
    lede("Wind clears PM2.5 out. Traffic stays weak and slightly negative however the data is sliced.")

    view = st.radio(
        "Correlation view",
        ["Raw (all camera-hours)", "Within each camera, net of hour of day"],
        horizontal=True,
        help=(
            "The second view subtracts each camera's average and the hour-of-day average first, "
            "so it compares a camera with itself at the same time of day."
        ),
    )

    # Combine vehicle and weather variables
    cols = {"total_vehicles": "Total vehicles", **VEHICLE_LABELS, **WEATHER_LABELS}
    d = hours.dropna(subset=["pm25_f"]).copy()

    if view.startswith("Within"):
        for c in ["pm25_f", *cols]:
            d[c] = d[c] - d.groupby("camera_id")[c].transform("mean")
            d[c] = d[c] - d.groupby(d.hourly_timestamp.dt.hour)[c].transform("mean")

    rho = pd.DataFrame(
        {"variable": list(cols.values()), "rho": [spearman_corr(d[c], d.pm25_f) for c in cols]}
    ).dropna().sort_values("rho")

    fig = go.Figure(
        go.Bar(
            x=rho.rho,
            y=rho.variable,
            orientation="h",
            marker_color=np.where(rho.rho < 0, C_ORANGE, C_BLUE),
            hovertemplate="%{y}: ρ = %{x:+.2f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color="#8a8984", line_width=1)
    fig.update_layout(
        title="Correlation with PM2.5 (orange = lower PM2.5, blue = higher)",
        xaxis_title="Spearman ρ",
        xaxis_range=[-0.65, 0.65],
    )
    st.plotly_chart(style_figure(fig, 380, legend=False), width="stretch")
    st.caption(
        f"Spearman ρ over {len(d):,} camera-hours. p-values are not shown because cameras "
        "share sensors, which makes them look far stronger than they are."
    )

    # Density plot + wind bins
    c1, c2 = st.columns(2)

    fig = go.Figure(
        go.Histogram2d(
            x=hours.total_vehicles,
            y=hours.pm25_f,
            nbinsx=40,
            nbinsy=40,
            colorscale=[
                [0, "rgba(0,0,0,0)"],
                [0.001, SEQ_BLUE[0]],
                [1, SEQ_BLUE[-1]],
            ],
            colorbar=dict(
                title=dict(text="Camera-hours", font_size=12), thickness=10
            ),
            hovertemplate="%{x:.0f} vehicles · %{y:.0f} µg/m³ · %{z} camera-hours<extra></extra>",
        )
    )
    fig.update_layout(
        title="Traffic vs PM2.5 (density)",
        xaxis_title="Vehicles per frame",
        yaxis_title="PM2.5 (µg/m³)",
    )
    c1.plotly_chart(style_figure(fig, 360, legend=False), width="stretch")

    # PM2.5 by wind speed bins
    wind = hours.dropna(subset=["pm25_f"]).copy()
    wind["wind_bin"] = pd.cut(
        wind.wind_speed_10m,
        [0, 4, 8, 12, 16, 40],
        labels=["0–4", "4–8", "8–12", "12–16", "16+"],
    )
    wb = wind.groupby("wind_bin", observed=True).agg(
        pm25=("pm25_f", "mean"), n=("pm25_f", "size")
    ).reset_index()
    fig = px.bar(
        wb,
        x="wind_bin",
        y="pm25",
        title="PM2.5 by wind speed",
        text_auto=".1f",
        labels={"wind_bin": "Wind speed (km/h)", "pm25": "Mean PM2.5 (µg/m³)"},
        custom_data=["n"],
    )
    fig.update_traces(
        marker_color=C_BLUE,
        textposition="outside",
        hovertemplate="%{x} km/h · %{y:.1f} µg/m³ · %{customdata[0]:,} camera-hours<extra></extra>",
    )
    c2.plotly_chart(style_figure(fig, 360, legend=False), width="stretch")

    # Component 2 regression summary
    st.subheader("Component 2 regression result")
    model_df = pd.read_csv(ROOT / "DS" / "output" / "adjusted_model.csv")
    log_row = model_df[model_df.term == "log_total"].iloc[0]
    st.markdown(
        "Component 2 fitted *PM2.5 ~ log(1 + vehicles) + camera, hour and date fixed "
        f"effects + weather*, with errors clustered by sensor. Traffic coefficient "
        f"**{log_row.coefficient:+.2f}** (95% CI {log_row.ci_low:+.2f} to {log_row.ci_high:+.2f}, "
        f"p = {log_row.p_cluster_station:.2f}): **no reliable traffic effect** "
        "in this week of data."
    )
    with st.expander("Component 2 correlation table (all sources, raw)"):
        st.dataframe(corr_c2.round(4), hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Tab 5: Data quality
# ---------------------------------------------------------------------------
with tab_q:
    st.subheader("Where does each camera's PM2.5 come from?")
    q = hours.dropna(subset=["pm25"])
    lc_mean = q.loc[q.sensor_type == "Low-cost sensor", "pm25"].mean()
    gov_mean = q.loc[q.sensor_type == "Air4Thai (government)", "pm25"].mean()
    lc_ratio = lc_mean / gov_mean if gov_mean else float("nan")
    lc_zero_share = (q.loc[q.sensor_type == "Low-cost sensor", "pm25"] == 0).mean()
    gov_zero_share = (q.loc[q.sensor_type == "Air4Thai (government)", "pm25"] == 0).mean()
    lede(
        f"Low-cost sensors read {lc_ratio:.0%} as high as Air4Thai-provided readings on average "
        f"({lc_mean:.1f} vs {gov_mean:.1f} µg/m³). Zero readings come from "
        f"{lc_zero_share:.0%} of low-cost sensor hours vs {gov_zero_share:.0%} of "
        "Air4Thai-provided hours. Use the PM2.5 source filter to check that a finding holds on "
        "OpenAQ Air4Thai data alone."
    )

    c1, c2, c3 = st.container(border=True).columns(3)
    c1.metric(
        "From low-cost sensors",
        f"{100 * (q.sensor_type == 'Low-cost sensor').mean():.0f}% of hours",
    )
    c2.metric("From a fallback sensor", f"{100 * q.is_fallback.mean():.0f}% of hours")
    c3.metric("Readings of exactly 0", f"{(q.pm25 == 0).sum():,}")

    c1, c2 = st.columns(2)

    # PM2.5 by sensor type (box plot)
    fig = go.Figure()
    for name in ["Air4Thai (government)", "Low-cost sensor"]:
        fig.add_trace(
            go.Box(
                y=q.pm25[q.sensor_type == name],
                name=name,
                marker_color=SOURCE_COLORS[name],
                boxpoints=False,
                line_width=1.5,
                fillcolor=SOURCE_COLORS[name] + "33",
            )
        )
    fig.update_layout(title="PM2.5 by sensor type", yaxis_title="PM2.5 (µg/m³)")
    c1.plotly_chart(style_figure(fig, 340, legend=False), width="stretch")

    # Camera-to-sensor distance histogram
    fig = px.histogram(
        q.drop_duplicates(["camera_id", "sensor_id"]),
        x="station_distance_m",
        color="sensor_type",
        nbins=20,
        color_discrete_map=SOURCE_COLORS,
        title="Camera-to-sensor distance",
        labels={"station_distance_m": "Distance (m)", "sensor_type": "Sensor"},
    )
    fig.update_traces(marker_line_width=1, marker_line_color="rgba(255,255,255,0.9)")
    fig.update_layout(yaxis_title="Camera–sensor pairs", barmode="stack")
    c2.plotly_chart(style_figure(fig, 340), width="stretch")

    # Sensor detail table
    st.subheader("Sensors")
    sens = (
        q.groupby(["sensor_id", "station_name", "provider", "sensor_type"])
        .agg(
            cameras=("camera_id", "nunique"),
            camera_hours=("pm25", "size"),
            mean_pm25=("pm25", "mean"),
            zero_readings=("pm25", lambda s: int((s == 0).sum())),
            mean_distance_m=("station_distance_m", "mean"),
        )
        .reset_index()
        .sort_values("camera_hours", ascending=False)
    )
    sens["sensor_id"] = sens.sensor_id.astype("int64").astype(str)
    st.dataframe(
        sens.round(1).rename(
            columns={
                "sensor_id": "Sensor",
                "station_name": "Station",
                "provider": "Provider",
                "sensor_type": "Type",
                "cameras": "Cameras",
                "camera_hours": "Camera-hours",
                "mean_pm25": "Mean PM2.5",
                "zero_readings": "Zero readings",
                "mean_distance_m": "Mean distance (m)",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    # Camera coverage table
    st.subheader("Camera coverage")
    cov = hours.groupby("camera_id").agg(
        camera_hours=("hourly_timestamp", "size"),
        pm25_hours=("pm25", "count"),
        fallback=("is_fallback", "mean"),
        vehicles=("total_vehicles", "mean"),
    ).reset_index()

    cov = cov.merge(
        cams_all[["camera_id", "name", "pm25_source"]], on="camera_id"
    )[
        ["camera_id", "name", "pm25_source", "camera_hours", "pm25_hours", "fallback", "vehicles"]
    ]
    cov["fallback"] = (100 * cov.fallback).round(0)
    st.dataframe(
        cov.rename(
            columns={
                "camera_id": "Camera",
                "name": "Location",
                "camera_hours": "Camera-hours",
                "pm25_hours": "Hours with PM2.5",
                "fallback": "Fallback %",
                "vehicles": "Vehicles per frame",
                "pm25_source": "PM2.5 source",
            }
        ).round(1),
        hide_index=True,
        width="stretch",
        height=300,
    )