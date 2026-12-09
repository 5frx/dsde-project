"""The guided story: one week of Bangkok traffic and PM2.5, told one step at a time.

Opened from VIZ/main.py (the default page). Every number on screen is computed below from
DS/output (dashboard CSVs, audit.json, adjusted_model.csv, sensitivity_spearman.csv)
and VIZ/data/pm25_sensors.csv. Nothing is typed in by hand.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots


# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "DS" / "output"
DASH_DIR = OUT_DIR / "dashboard"
SENSORS_PATH = ROOT / "VIZ" / "data" / "pm25_sensors.csv"  # copy of data/processed/pm25_sensors.csv, which is gitignored
GOV_SENSOR = "Air4Thai (government)"

# Colours that work on both light and dark Streamlit themes.
# Text inherits theme colour; muted text is that colour at lower strength.
ACCENT = "#e0662f"  # PM2.5 and the story's message
QUIET = "#8b8a85"   # traffic and anything not being argued
ACCENT_TINT = "rgba(224, 102, 47, 0.10)"
HAIRLINE = "rgba(128, 128, 128, 0.32)"
SANS = "IBM Plex Sans, sans-serif"
SERIF = "IBM Plex Serif, Georgia, serif"

STEPS = [
    "The finding",
    "What we expected",
    "What happened",
    "The number",
    "What does move PM2.5",
    "What it means",
]


# ---------------------------------------------------------------------------
# CSS styling (injected once)
# ---------------------------------------------------------------------------
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Serif:wght@500;600&display=swap');
.block-container {{max-width: 920px; padding-top: 4.6rem; padding-bottom: 4rem;}}
.story, .story p, .story li {{font-family: {SANS};}}

/* Progress bar */
.progress {{margin: 0 0 2.6rem;}}
.progress .bar {{display: grid; grid-template-columns: repeat(6, 1fr); gap: 6px; margin-bottom: .7rem;}}
.progress .bar i {{display: block; height: 5px; overflow: hidden; border-radius: 3px; background: {HAIRLINE};}}
.progress .bar i.done {{background: color-mix(in srgb, {ACCENT} 45%, transparent);}}
.progress .bar i.on {{background: {ACCENT};}}
.progress p {{margin: 0; font-size: 1rem !important; font-weight: 600;}}
.progress p .of {{font-weight: 400; color: color-mix(in srgb, currentColor 72%, transparent);}}

/* Typography */
h1.thesis {{font-family: {SERIF} !important; font-weight: 600; font-size: clamp(2.2rem, 5.6vw, 3.4rem) !important;
           line-height: 1.08; letter-spacing: -0.02em; max-width: 18ch; margin: 0 0 1.6rem; padding: 0;
           text-wrap: balance;}}
h1.thesis em {{font-style: normal; color: {ACCENT};}}
h2.step {{font-family: {SERIF} !important; font-weight: 600; font-size: clamp(1.75rem, 4.2vw, 2.4rem) !important;
         line-height: 1.12; letter-spacing: -0.015em; max-width: 22ch; margin: 0 0 1rem; padding: 0;
         text-wrap: balance;}}
p.lead {{font-size: 1.22rem !important; line-height: 1.55; max-width: 58ch; margin: 0 0 2.2rem; text-wrap: pretty;}}
p.body {{font-size: 1.05rem !important; line-height: 1.6; max-width: 64ch; margin: 0 0 1.2rem; text-wrap: pretty;}}

.chart-head {{margin: 2.4rem 0 .4rem;}}
.chart-head h3 {{font-family: {SERIF} !important; font-weight: 600; font-size: 1.4rem !important; line-height: 1.25;
               margin: 0 0 .45rem; padding: 0; max-width: 34ch; text-wrap: balance;}}
.chart-head p {{font-size: 1rem !important; line-height: 1.55; margin: 0; max-width: 66ch;
              color: color-mix(in srgb, currentColor 72%, transparent); text-wrap: pretty;}}
.chart-head .key {{display: inline-block; width: .8rem; height: .8rem; border-radius: 2px; vertical-align: -1px;
                  margin-right: .15rem;}}
p.note {{font-size: .92rem !important; line-height: 1.5; max-width: 66ch; margin: -.2rem 0 1rem;
        color: color-mix(in srgb, currentColor 72%, transparent);}}

.stats {{display: flex; flex-wrap: wrap; gap: 1.4rem 3rem; margin: 0 0 2.4rem; padding: 1.4rem 0;
        border-top: 1px solid {HAIRLINE}; border-bottom: 1px solid {HAIRLINE};}}
.stats div b {{display: block; font-size: 2.1rem; font-weight: 600; line-height: 1.1; font-variant-numeric: tabular-nums;}}
.stats div span {{font-size: .95rem; color: color-mix(in srgb, currentColor 72%, transparent);}}

.big-num {{font-family: {SANS}; font-size: clamp(4rem, 14vw, 6rem); line-height: 1; font-weight: 600; color: {ACCENT};
           font-variant-numeric: tabular-nums; letter-spacing: -0.03em; margin: .4rem 0 .8rem;}}
.scale {{max-width: 520px; margin: 0 0 2rem;}}
.scale .track {{position: relative; height: 8px; border-radius: 4px; background: {HAIRLINE};}}
.scale .dot {{position: absolute; top: 50%; width: 18px; height: 18px; border-radius: 50%; background: {ACCENT};
             transform: translate(-50%, -50%); box-shadow: 0 0 0 4px color-mix(in srgb, {ACCENT} 25%, transparent);}}
.scale .ticks {{display: flex; justify-content: space-between; font-size: .9rem; margin-top: .55rem;
              color: color-mix(in srgb, currentColor 72%, transparent);}}

.panel {{border: 1px solid {HAIRLINE}; background: {ACCENT_TINT}; border-radius: .6rem; padding: 1.1rem 1.3rem;
         margin: 0 0 1rem;}}
.panel h3 {{font-family: {SERIF} !important; font-weight: 600; font-size: 1.25rem !important; margin: 0 0 .35rem; padding: 0;}}
.panel p {{margin: 0; font-size: 1.02rem !important; line-height: 1.55;}}
.js-plotly-plot text {{font-variant-numeric: tabular-nums;}}
::selection {{background: color-mix(in srgb, {ACCENT} 35%, transparent);}}
:focus-visible {{outline: 2px solid {ACCENT}; outline-offset: 2px;}}
@media (max-width: 640px) {{
  .stats {{gap: 1rem 2rem;}} .stats div b {{font-size: 1.7rem;}}
  .progress p .of {{display: block;}}
}}
</style>
"""


# ---------------------------------------------------------------------------
# Data computation
# ---------------------------------------------------------------------------
def spearman_corr(a: pd.Series, b: pd.Series) -> float:
    """Spearman rank correlation."""
    ok = a.notna() & b.notna()
    return a[ok].rank().corr(b[ok].rank())


def one_way_r2(df: pd.DataFrame, key: str) -> float:
    """Share of PM2.5 variance explained by group means of one variable."""
    fit = df.groupby(key, observed=True).pm25.transform("mean")
    return 1 - ((df.pm25 - fit) ** 2).sum() / ((df.pm25 - df.pm25.mean()) ** 2).sum()


@st.cache_data(show_spinner="Counting the cars and reading the sensors…")
def load_story_data() -> dict:
    """Load and compute all numbers needed for the story."""
    # Load raw data
    hours = pd.read_csv(DASH_DIR / "camera_hours.csv", parse_dates=["hourly_timestamp"])
    stations = pd.read_csv(DASH_DIR / "station_hours.csv", parse_dates=["hourly_timestamp"])
    sensors = pd.read_csv(SENSORS_PATH)
    model = pd.read_csv(OUT_DIR / "adjusted_model.csv").set_index("term")
    sensitivity = pd.read_csv(OUT_DIR / "sensitivity_spearman.csv").set_index("sample")
    audit = json.loads((OUT_DIR / "audit.json").read_text())

    # Camera-hours with valid PM2.5
    cam = hours.dropna(subset=["pm25"]).copy()

    # One row per sensor-hour: cameras sharing a sensor share its reading
    wind = cam.groupby(["sensor_id", "hourly_timestamp"]).wind_speed_10m.mean().rename("wind")
    st_all = (
        stations.merge(sensors[["sensor_id", "sensor_type"]], on="sensor_id", how="left")
        .join(wind, on=["sensor_id", "hourly_timestamp"])
    )
    st_all["hour"] = st_all.hourly_timestamp.dt.hour
    st_all["date"] = st_all.hourly_timestamp.dt.normalize()

    # Government monitors only
    gov = st_all[st_all.sensor_type == GOV_SENSOR].copy()
    gov["traffic_decile"] = pd.qcut(gov.total_vehicles, 10, labels=False) + 1
    gov["wind_decile"] = pd.qcut(gov.wind, 10, labels=False)

    # --- Basic counts ---
    n = {}
    n["frames"] = audit["image_rows"]
    n["cameras"] = hours.camera_id.nunique()
    n["days"] = hours.hourly_timestamp.dt.normalize().nunique()
    n["sensors"] = sensors.sensor_id.nunique()
    n["gov_sensors"] = int((sensors.sensor_type == GOV_SENSOR).sum())
    n["gov_sensor_hours"] = len(gov)
    n["start"], n["end"] = hours.hourly_timestamp.min(), hours.hourly_timestamp.max()
    n["max_km"] = audit["max_station_distance_m"] / 1000
    n["lowcost_share"] = (
        cam.merge(sensors[["sensor_id", "sensor_type"]], on="sensor_id")
        .sensor_type.ne(GOV_SENSOR)
        .mean()
    )

    # --- Daily rhythm ---
    prof = pd.DataFrame({
        "traffic": hours.groupby(hours.hourly_timestamp.dt.hour).total_vehicles.mean(),
        "pm25": gov.groupby("hour").pm25.mean(),
    })
    prof.index.name = "hour"
    n["profile"] = prof
    n["t_peak_h"], n["t_peak"] = prof.traffic.idxmax(), prof.traffic.max()
    n["t_low_h"], n["t_low"] = prof.traffic.idxmin(), prof.traffic.min()
    n["pm_low"], n["pm_high"] = prof.pm25.min(), prof.pm25.max()
    n["pm_band"] = 100 * (prof.pm25 / prof.pm25.mean() - 1).abs().max()

    # --- The number: Spearman on government monitors ---
    n["rho_gov"] = spearman_corr(gov.total_vehicles, gov.pm25)
    dec = gov.groupby("traffic_decile").agg(
        pm25=("pm25", "mean"),
        vehicles=("total_vehicles", "mean"),
        n=("pm25", "size"),
    )
    n["deciles"] = dec

    # --- Robustness slices ---
    x = cam.copy()
    for c in ["pm25", "total_vehicles"]:
        for g in ["camera_id", "hour_of_day", "date"]:
            x[c] = x[c] - x.groupby(g)[c].transform("mean")
    y = cam.copy()
    for c in ["pm25", "total_vehicles"]:
        for g in ["camera_id", "hour_of_day"]:
            y[c] = y[c] - y.groupby(g)[c].transform("mean")

    b = model.loc["log_total"]
    n["robust"] = pd.DataFrame([
        ("Government monitors, each reading counted once", len(gov), n["rho_gov"]),
        (f"All {n['sensors']} sensors, each reading counted once", len(st_all), spearman_corr(st_all.total_vehicles, st_all.pm25)),
        ("Every camera-hour", len(cam), spearman_corr(cam.total_vehicles, cam.pm25)),
        ("Nearest reporting sensor only (Component 2)", *sensitivity.loc["Nearest reporting station only", ["n_camera_hours", "rho_traffic_pm25"]]),
        ("Sensor within 1 km (Component 2)", *sensitivity.loc["Station within 1 km", ["n_camera_hours", "rho_traffic_pm25"]]),
        ("Same camera, same hour of day", len(y), spearman_corr(y.total_vehicles, y.pm25)),
        ("Same camera, same hour, same day", len(x), spearman_corr(x.total_vehicles, x.pm25)),
    ], columns=["Slice of the data", "Rows", "Spearman ρ"])
    n["rho_min"], n["rho_max"] = n["robust"]["Spearman ρ"].min(), n["robust"]["Spearman ρ"].max()
    n["rho_like_with_like"] = n["robust"]["Spearman ρ"].iat[-1]
    n["double_effect"] = np.log(2) * b.coefficient
    n["double_lo"], n["double_hi"] = np.log(2) * b.ci_low, np.log(2) * b.ci_high
    n["double_p"] = b.p_cluster_station
    n["gov_mean"] = gov.pm25.mean()

    # --- What moves PM2.5 ---
    n["r2"] = {k: one_way_r2(gov, k) for k in ["date", "sensor_id", "wind_decile", "traffic_decile", "hour"]}
    wb = pd.cut(gov.wind, [0, 4, 8, 12, 16, 40], labels=["0–4", "4–8", "8–12", "12–16", "16+"])
    n["wind_bins"] = gov.groupby(wb, observed=True).agg(pm25=("pm25", "mean"), n=("pm25", "size"))
    n["rho_wind_gov"] = spearman_corr(gov.wind, gov.pm25)
    n["daily"] = pd.DataFrame({
        "pm25": gov.groupby("date").pm25.mean(),
        "wind": cam.groupby(cam.hourly_timestamp.dt.normalize()).wind_speed_10m.mean(),
        "traffic": hours.groupby(hours.hourly_timestamp.dt.normalize()).total_vehicles.mean(),
    })
    n["weather_rho"] = pd.read_csv(DASH_DIR / "correlations.csv").set_index("variable").spearman_rho

    return n


# ---------------------------------------------------------------------------
# HTML/formatting helpers
# ---------------------------------------------------------------------------
def html(text: str) -> None:
    """Render HTML via st.markdown."""
    st.markdown(text, unsafe_allow_html=True)


def color_key(color: str) -> str:
    """Small colour swatch for chart legends."""
    return f'<span class="key" style="background:{color}"></span>'


def chart_head(takeaway: str, explain: str) -> None:
    """Render a chart header with takeaway and reading guide."""
    html(f'<div class="chart-head story"><h3>{takeaway}</h3><p>{explain}</p></div>')


def note(text: str) -> None:
    """Render a muted note."""
    html(f'<p class="note">{text}</p>')


def fmt_num(v: float) -> str:
    """Format number with one decimal."""
    return f"{v:.1f}"


def fmt_signed(v: float) -> str:
    """Format with sign, using unicode minus."""
    return f"{v:+.2f}".replace("-", "−")


def style_fig(fig: go.Figure, height: int) -> go.Figure:
    """Apply consistent styling to Plotly figures."""
    fig.update_traces(cliponaxis=False, selector=dict(type="bar"))
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=16, b=8),
        showlegend=False,
        font=dict(family=SANS, size=14),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(font_family=SANS),
        uniformtext=dict(minsize=12, mode="show"),
    )
    fig.update_xaxes(zeroline=False, title_font_size=13)
    fig.update_yaxes(zeroline=False, title_font_size=13)
    return fig


def show_fig(fig: go.Figure, height: int = 340) -> None:
    """Render a styled figure."""
    st.plotly_chart(style_fig(fig, height), width="stretch", config={"displayModeBar": False})


def add_callout(fig: go.Figure, x, y, text, ax=0, ay=-44, row=None, col=None, color=None) -> None:
    """Add an arrow annotation to a figure."""
    fig.add_annotation(
        x=x, y=y, text=text, showarrow=True, arrowhead=0, arrowwidth=1.2,
        ax=ax, ay=ay, arrowcolor=QUIET, font=dict(size=14, color=color),
        align="left", row=row, col=col,
    )


def go_to(step_idx: int) -> None:
    """Navigate to a story step."""
    st.session_state.step = step_idx


# ---------------------------------------------------------------------------
# Step renderers
# ---------------------------------------------------------------------------
def render_step_0(N: dict) -> None:
    """The finding."""
    d0 = N["start"].day
    d1 = f'{N["end"].day} {N["end"]:%B %Y}'
    html(
        '<h1 class="thesis">Busier roads did not mean dirtier air. We found '
        '<em>no link between the number of vehicles and PM2.5</em>.</h1>'
    )
    html(
        f'<p class="lead story">We counted the vehicles in {N["frames"]:,} CCTV frames '
        f'from {N["cameras"]} Bangkok traffic cameras ({d0}–{d1}, 06:00–21:00) and '
        f'matched every camera to its nearest PM2.5 sensor via OpenAQ. Hour by hour, '
        f'the amount of traffic told us almost nothing about the air.</p>'
    )
    html(
        f'<div class="stats story">'
        f'<div><b>{N["frames"]:,}</b><span>CCTV frames</span></div>'
        f'<div><b>{N["cameras"]}</b><span>cameras</span></div>'
        f'<div><b>{N["sensors"]}</b><span>PM2.5 sensors, {N["gov_sensors"]} of them government</span></div>'
        f'<div><b>{N["days"]}</b><span>days</span></div>'
        f'</div>'
    )
    html(
        '<p class="body story">The next five steps show what we expected, what the data '
        'showed, and what does move PM2.5 instead.</p>'
    )


def render_step_1(N: dict) -> None:
    """What we expected."""
    hours_x = list(N["profile"].index)
    prof = N["profile"]

    html('<h2 class="step">What we expected: the air would be worst when the roads are busiest.</h2>')
    html(
        '<p class="lead story">Engines burn fuel, and exhaust carries fine particles. '
        'So if traffic drove PM2.5, the air should get dirtier as the roads fill up '
        'and cleaner as they empty.</p>'
    )
    chart_head(
        f'If cars drove PM2.5, it would peak at the {N["t_peak_h"]}:00 rush and clear by {N["t_low_h"]}:00',
        f'{color_key(QUIET)} Grey line: the real average number of vehicles in a camera frame, hour by hour. '
        f'{color_key(ACCENT)} Orange band: the shape PM2.5 would take if it followed traffic. '
        f'The band is a prediction, not a measurement.'
    )

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hours_x, y=prof.traffic, mode="lines",
        line=dict(color=ACCENT, width=16), opacity=0.28, hoverinfo="skip"
    ))
    fig.add_trace(go.Scatter(
        x=hours_x, y=prof.traffic, mode="lines+markers",
        line=dict(color=QUIET, width=3), marker=dict(size=6),
        hovertemplate="%{x}:00 · %{y:.1f} vehicles per frame<extra></extra>"
    ))
    add_callout(fig, N["t_peak_h"], N["t_peak"],
        f"<b>Rush hour {N['t_peak_h']}:00</b><br>{fmt_num(N['t_peak'])} vehicles per frame<br>→ predicted worst air",
        ax=-150, ay=-30
    )
    add_callout(fig, N["t_low_h"], N["t_low"],
        f"<b>{N['t_low_h']}:00</b><br>{fmt_num(N['t_low'])} per frame<br>→ predicted cleanest air",
        ax=-120, ay=36
    )
    fig.update_xaxes(title="Hour of day", dtick=2, ticksuffix=":00")
    fig.update_yaxes(title="Vehicles per frame", rangemode="tozero", range=[0, N["t_peak"] * 1.35])
    show_fig(fig, 380)
    note(f'Traffic is the average over all {N["cameras"]} cameras and all {N["days"]} days.')


def render_step_2(N: dict) -> None:
    """What happened."""
    hours_x = list(N["profile"].index)
    prof = N["profile"]

    html('<h2 class="step">What happened: the air did not follow the traffic.</h2>')
    html(
        f'<p class="lead story">Traffic more than doubled over the day. PM2.5 at the '
        f'government monitors stayed within {N["pm_band"]:.0f}% of its daily average '
        f'the whole time.</p>'
    )
    chart_head(
        'Traffic rose and fell. PM2.5 stayed flat.',
        f'{color_key(QUIET)} Top: vehicles per camera frame. '
        f'{color_key(ACCENT)} Bottom: PM2.5 at the {N["gov_sensors"]} government monitors, '
        f'each reading counted once. Both scales start at zero, so the size of each swing is real.'
    )

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
        subplot_titles=("Traffic (vehicles per frame)", "PM2.5 (µg/m³)")
    )
    fig.add_trace(go.Scatter(
        x=hours_x, y=prof.traffic, mode="lines+markers",
        line=dict(color=QUIET, width=3),
        fill="tozeroy", fillcolor="rgba(139,138,133,0.15)",
        marker=dict(size=6),
        hovertemplate="%{x}:00 · %{y:.1f} vehicles per frame<extra></extra>"
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=hours_x, y=prof.pm25, mode="lines+markers",
        line=dict(color=ACCENT, width=3),
        fill="tozeroy", fillcolor=ACCENT_TINT,
        marker=dict(size=6),
        hovertemplate="%{x}:00 · %{y:.1f} µg/m³<extra></extra>"
    ), row=2, col=1)

    add_callout(fig, N["t_peak_h"], N["t_peak"],
        f"<b>{fmt_num(N['t_peak'])}</b> at {N['t_peak_h']}:00", ax=-80, ay=-22, row=1, col=1)
    add_callout(fig, N["t_low_h"], N["t_low"],
        f"<b>{fmt_num(N['t_low'])}</b> at {N['t_low_h']}:00", ax=-70, ay=28, row=1, col=1)

    fig.add_annotation(
        x=hours_x[len(hours_x) // 2], y=N["pm_high"], yshift=26, showarrow=False,
        row=2, col=1,
        text=f"<b>Every hour between {fmt_num(N['pm_low'])} and {fmt_num(N['pm_high'])} µg/m³</b>",
        font=dict(size=14, color=ACCENT)
    )
    fig.update_yaxes(rangemode="tozero", row=1, col=1, range=[0, N["t_peak"] * 1.3])
    fig.update_yaxes(rangemode="tozero", row=2, col=1, range=[0, N["pm_high"] * 1.45])
    fig.update_xaxes(dtick=2, ticksuffix=":00")
    fig.update_xaxes(title="Hour of day", row=2, col=1)
    fig.update_annotations(selector=dict(text="Traffic (vehicles per frame)"), x=0, xanchor="left", font_size=14)
    fig.update_annotations(selector=dict(text="PM2.5 (µg/m³)"), x=0, xanchor="left", font_size=14)
    show_fig(fig, 520)
    note(
        f'If PM2.5 followed traffic, the bottom line would copy the top one: '
        f'high at {N["t_peak_h"]}:00 and low at {N["t_low_h"]}:00. Hover any point for its value.'
    )


def render_step_3(N: dict) -> None:
    """The number."""
    html('<h2 class="step">The number: almost exactly zero.</h2>')

    pos = 50 + 50 * N["rho_gov"]  # position on −1…+1 track, in %
    html(
        f'<div class="big-num" role="text">ρ = {fmt_signed(N["rho_gov"])}</div>'
        f'<div class="scale story" aria-hidden="true">'
        f'<div class="track"><span class="dot" style="left:{pos:.1f}%"></span></div>'
        f'<div class="ticks">'
        f'<span>−1 · opposite</span><span><b>0 · no link</b></span>'
        f'<span>+1 · busier = dirtier</span>'
        f'</div></div>'
    )
    html(
        f'<p class="lead story">This is the rank correlation between traffic and PM2.5 '
        f'across {N["gov_sensor_hours"]:,} hourly readings from the {N["gov_sensors"]} '
        f'government monitors. A value of +1 would mean the busiest hour always had the '
        f'dirtiest air. We got almost exactly 0.</p>'
    )

    dec = N["deciles"]
    chart_head(
        'The busiest hours were no dirtier than the quietest',
        f'We sorted all {N["gov_sensor_hours"]:,} monitor-hours by how busy the nearby '
        f'roads were and split them into ten equal groups. Each bar is the average PM2.5 '
        f'of one group, and the orange bars show the vehicles per frame in the quietest '
        f'and busiest groups. If traffic mattered, the bars would climb from left to right.'
    )

    ends = (dec.index[0], dec.index[-1])
    fig = go.Figure(go.Bar(
        x=list(dec.index), y=dec.pm25,
        marker_color=[ACCENT if i in ends else QUIET for i in dec.index],
        customdata=np.c_[dec.vehicles, dec.n],
        textposition="outside", textfont_size=14,
        text=[f"<b>{fmt_num(v)}</b><br>{fmt_num(c)} veh." if i in ends else fmt_num(v)
              for i, v, c in zip(dec.index, dec.pm25, dec.vehicles)],
        hovertemplate=(
            "Group %{x} · %{customdata[0]:.1f} vehicles per frame<br>"
            "PM2.5 %{y:.1f} µg/m³ · %{customdata[1]} readings<extra></extra>"
        ),
    ))
    fig.update_xaxes(
        title="Hours grouped by traffic", tickvals=list(dec.index),
        ticktext=["1<br>quietest" if i == ends[0] else "10<br>busiest" if i == ends[1] else str(i)
                  for i in dec.index]
    )
    fig.update_yaxes(title="Average PM2.5 (µg/m³)", range=[0, dec.pm25.max() * 1.5])
    show_fig(fig, 400)

    note(
        f'Going from {fmt_num(dec.vehicles.iat[0])} to {fmt_num(dec.vehicles.iat[-1])} '
        f'vehicles per frame, average PM2.5 went from {fmt_num(dec.pm25.iat[0])} to '
        f'{fmt_num(dec.pm25.iat[-1])} µg/m³: no rise.'
    )

    # Robustness expander
    with st.expander("Does it hold up if we slice the data differently?"):
        rb = N["robust"].iloc[::-1]
        chart_head(
            f'Every slice lands between {fmt_signed(N["rho_min"])} and {fmt_signed(N["rho_max"])}',
            'Each dot is the same correlation measured on a different cut of the data. '
            'None is positive, so in no cut did busier hours have dirtier air. The small '
            'negative values come from timing, not from cars cleaning the air: quiet periods '
            'such as evenings and the weekend happened to have slightly higher PM2.5.'
        )
        fig = go.Figure(go.Scatter(
            x=rb["Spearman ρ"], y=rb["Slice of the data"], mode="markers+text",
            marker=dict(size=13, color=ACCENT),
            text=[fmt_signed(v) for v in rb["Spearman ρ"]],
            textposition="middle left", textfont_size=13, customdata=rb["Rows"],
            hovertemplate="%{y}<br>ρ = %{x:+.2f} · %{customdata:,} rows<extra></extra>"
        ))
        fig.add_vline(x=0, line_color=QUIET, line_width=1.5)
        fig.update_xaxes(range=[-1, 1], dtick=0.5,
            title="Spearman ρ  (−1 opposite · 0 no link · +1 busier = dirtier)")
        fig.update_layout(margin=dict(l=8, r=8, t=8, b=8))
        show_fig(fig, 360)

        note(
            f'Comparing each camera with itself at the same hour on the same day gives '
            f'{fmt_signed(N["rho_like_with_like"])}. Component 2\'s regression (camera, hour '
            f'and date fixed effects plus weather, errors clustered by sensor) says doubling '
            f'traffic goes with {fmt_signed(N["double_effect"])} µg/m³ (95% CI '
            f'{fmt_signed(N["double_lo"])} to {fmt_signed(N["double_hi"])}, p = '
            f'{N["double_p"]:.2f}) against an average of {fmt_num(N["gov_mean"])} µg/m³. '
            f'The interval includes zero.'
        )


def render_step_4(N: dict) -> None:
    """What does move PM2.5."""
    r2 = N["r2"]
    wb = N["wind_bins"]
    dly = N["daily"]

    html('<h2 class="step">What does move PM2.5: the wind, and which day it is.</h2>')
    html(
        f'<p class="lead story">Knowing only the date explains {100 * r2["date"]:.0f}% of '
        f'the variation in government PM2.5 readings. Knowing only how busy the roads '
        f'were explains {100 * r2["traffic_decile"]:.0f}%, and the hour of day '
        f'{100 * r2["hour"]:.1f}%.</p>'
    )

    # Wind bins
    chart_head(
        'Calm hours had the dirtiest air',
        'Average PM2.5 at the government monitors, grouped by wind speed at the camera '
        'sites. Still air lets particles build up; wind carries them away.'
    )
    thin = wb.n < 100
    fig = go.Figure(go.Bar(
        x=[f"{b} km/h" for b in wb.index.astype(str)], y=wb.pm25,
        marker_color=[QUIET if t else ACCENT for t in thin],
        marker_opacity=[0.55 if t else 1 for t in thin],
        text=[
            f"<b>{fmt_num(v)}</b><br>calmest" if i == 0
            else f"{fmt_num(v)}<br>only {n} readings" if t
            else fmt_num(v)
            for i, (v, n, t) in enumerate(zip(wb.pm25, wb.n, thin))
        ],
        textposition="outside", textfont_size=14, customdata=wb.n,
        hovertemplate="%{x} · %{y:.1f} µg/m³ · %{customdata} readings<extra></extra>"
    ))
    fig.update_xaxes(title="Wind speed")
    fig.update_yaxes(title="Average PM2.5 (µg/m³)", range=[0, wb.pm25.max() * 1.45])
    show_fig(fig, 360)
    note(
        f'Wind tracks PM2.5 (ρ = {fmt_signed(N["rho_wind_gov"])}) far more closely than '
        f'traffic does (ρ = {fmt_signed(N["rho_gov"])}).'
    )

    # Daily PM2.5 with wind and traffic
    hi, calm = dly.pm25.idxmax(), dly.wind.idxmin()
    chart_head(
        f'The {"calmest day was also the dirtiest" if hi == calm else "dirtiest day stands out"}: '
        f'{hi:%A} {hi.day} {hi:%B}',
        'Each bar is one day\'s average PM2.5 at the government monitors. Under each day is '
        'its average wind speed and its traffic, so you can see which one moves with the bars.'
    )
    lab = [f"<b>{d:%a} {d.day}</b><br>wind {fmt_num(dly.wind[d])}<br>traffic {fmt_num(dly.traffic[d])}" for d in dly.index]
    fig = go.Figure(go.Bar(
        x=lab, y=dly.pm25,
        marker_color=[ACCENT if d == hi else QUIET for d in dly.index],
        text=[
            (f"<b>{fmt_num(dly.pm25[d])}</b><br>dirtiest" + (",<br>calmest" if hi == calm else ""))
            if d == hi else fmt_num(dly.pm25[d])
            for d in dly.index
        ],
        textposition="outside", textfont_size=14,
        hovertemplate="%{y:.1f} µg/m³<extra></extra>"
    ))
    fig.update_yaxes(title="Average PM2.5 (µg/m³)", range=[0, dly.pm25.max() * 1.4])
    fig.update_layout(margin=dict(l=8, r=8, t=16, b=8))
    show_fig(fig, 400)
    note(
        f'Wind in km/h, traffic in vehicles per frame. Traffic on {hi:%a} {hi.day} '
        f'({fmt_num(dly.traffic[hi])}) was ordinary for the week '
        f'({fmt_num(dly.traffic.min())}–{fmt_num(dly.traffic.max())}).'
    )

    # Weather expander
    with st.expander("How to read the percentages, and the other weather variables"):
        st.markdown(
            f"Each percentage is how much of the hour-to-hour spread in PM2.5 the average "
            f"for that group accounts for on its own. They overlap and do not add up: windy "
            f"and calm days are part of the date effect. For comparison, which monitor took "
            f"the reading explains {100 * r2['sensor_id']:.0f}% and wind (in tenths) "
            f"{100 * r2['wind_decile']:.0f}%. With only {N['days']} days, the date effect is "
            f"{N['days']} averages, so treat it as a strong hint, not a law."
        )
        w = N["weather_rho"]
        st.markdown(
            f"Across all camera-hours, wind has the strongest link (ρ = {fmt_signed(w['wind_speed_10m'])}), "
            f"then cloud cover ({fmt_signed(w['cloud_cover'])}) and humidity "
            f"({fmt_signed(w['relative_humidity_2m'])}). We do not claim temperature: it looks "
            f"negative on its own but flips to positive once the regression controls for the "
            f"rest, so this week cannot say which way it works."
        )


def render_step_5(N: dict) -> None:
    """What it means."""
    d0 = N["start"].day
    d1 = f'{N["end"].day} {N["end"]:%B %Y}'

    html('<h2 class="step">What it means, and how far it stretches.</h2>')
    html(
        '<p class="lead story">Cars still emit particles. What this week shows is narrower: '
        'at these cameras and these sensors, how many vehicles were on the road in a given '
        'hour did not explain how much PM2.5 the nearby monitor read. PM2.5 behaved like a '
        'citywide air mass that wind and the day\'s weather move around, not like a local '
        'plume from the road below the camera.</p>'
    )
    html(
        f'<div class="panel story"><h3>One week, one season</h3>'
        f'<p>{d0}–{d1}, daytime only, in the rainy season. The dry season, when Bangkok\'s '
        f'PM2.5 is usually at its highest, may look different.</p></div>'
    )
    html(
        f'<div class="panel story"><h3>Sensors are not at the kerb</h3>'
        f'<p>Cameras were matched to sensors up to {N["max_km"]:.1f} km away, and several '
        f'cameras share one sensor. {100 * N["lowcost_share"]:.0f}% of camera-hours come from '
        f'low-cost sensors, which tend to read lower than government monitors; the headline '
        f'number uses the government monitors only.</p></div>'
    )
    html(
        '<div class="panel story"><h3>Counts are not emissions</h3>'
        '<p>YOLOv8 counts vehicles in one frame every 10 minutes, 06:00–21:00. It does not '
        'see engine type, speed, idling, or anything on the road overnight.</p></div>'
    )
    html('<p class="body story">These are associations only, not causal estimates.</p>')
    st.page_link("explore.py", label="Explore the data yourself: filters, map and every camera →")


# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------
html(CSS)

try:
    N = load_story_data()
except (FileNotFoundError, KeyError) as e:
    st.error(
        "We couldn't load the data for this story, so the pattern can't be shown yet. "
        "Let's try again: run Component 2 (DS/analyze_pm25.py) so its "
        f"output folder exists, then reload. Missing: {e}"
    )
    st.stop()

step = st.session_state.setdefault("step", 0)

# Progress bar
segs = "".join(
    f'<i class="{"on" if i == step else "done" if i < step else ""}">&#8203;</i>'
    for i in range(len(STEPS))
)
html(
    f'<nav class="progress story" aria-label="Story progress">'
    f'<div class="bar" aria-hidden="true">{segs}</div>'
    f'<p aria-current="step">{STEPS[step]} <span class="of">'
    f'· step {step + 1} of {len(STEPS)}</span></p></nav>'
)

# Render the current step
if step == 0:
    render_step_0(N)
elif step == 1:
    render_step_1(N)
elif step == 2:
    render_step_2(N)
elif step == 3:
    render_step_3(N)
elif step == 4:
    render_step_4(N)
else:
    render_step_5(N)

# Navigation buttons
st.write("")
prev, _, nxt = st.columns([1, 1.2, 1.4])
if step > 0:
    prev.button("← Previous", on_click=go_to, args=(step - 1,), width="stretch")
if step < len(STEPS) - 1:
    nxt.button(f"Next: {STEPS[step + 1]} →", on_click=go_to, args=(step + 1,), type="primary", width="stretch")
else:
    nxt.button("Start over", on_click=go_to, args=(0,), width="stretch")