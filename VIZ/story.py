"""The guided story: one week of Bangkok traffic and PM2.5, told one step at a time.

Opened from VIZ/main.py (the default page). Every number on screen is computed below from
Component2_DataSci/output (dashboard CSVs, audit.json, adjusted_model.csv, sensitivity_spearman.csv)
and VIZ/data/pm25_sensors.csv. Nothing is typed in by hand.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "Component2_DataSci" / "output"
DASH = OUT / "dashboard"
SENSORS = Path(__file__).resolve().parent / "data" / "pm25_sensors.csv"
GOV = "Air4Thai (government)"

# One accent carries the story (PM2.5 and the "no link" message); everything else is grey.
ACCENT, ACCENT_SOFT = "#b4471a", "#f6e3d9"   # 5.3:1 on the page background (WCAG AA)
INK, MUTED, DIM, GRID = "#1b1b19", "#5f5d56", "#a3a29c", "#ebe9e3"
FONT = "IBM Plex Sans, sans-serif"

STEPS = ["The finding", "What we expected", "What happened", "The number", "What does move PM2.5",
         "What it means"]

CSS = f"""
<style>
.block-container {{max-width: 980px; padding-top: 2.5rem; padding-bottom: 4rem;}}
.crumbs {{display: flex; flex-wrap: wrap; gap: .35rem .9rem; margin: 0 0 2.2rem; padding: 0; list-style: none;
          font-size: .85rem; color: {DIM};}}
.crumbs li.on {{color: {ACCENT}; font-weight: 600;}}
.crumbs li.done {{color: {MUTED};}}
.kicker {{font-size: .8rem; letter-spacing: .08em; text-transform: uppercase; color: {MUTED}; margin: 0 0 .5rem;}}
h1.thesis {{font-size: clamp(1.7rem, 4.2vw, 2.4rem) !important; line-height: 1.2; font-weight: 600; color: {INK};
          max-width: 24ch; margin: 0 0 1.2rem; padding: 0;}}
.thesis em {{font-style: normal; color: {ACCENT};}}
h2.headline {{font-size: clamp(1.4rem, 3.2vw, 1.75rem) !important; padding: 0; line-height: 1.25; font-weight: 600; color: {INK};
            max-width: 32ch; margin: 0 0 .8rem;}}
p.body {{font-size: 1.05rem !important; line-height: 1.6; color: #3d3c37; max-width: 62ch; margin: 0 0 1.4rem;}}
.big-num {{font-size: clamp(3.6rem, 12vw, 6rem); line-height: 1; font-weight: 600; color: {ACCENT};
           font-variant-numeric: tabular-nums; margin: .6rem 0 .3rem;}}
p.big-label {{font-size: 1rem !important; color: {MUTED}; max-width: 46ch; margin: 0 0 1.6rem;}}
.stats {{display: flex; flex-wrap: wrap; gap: 1.2rem 2.8rem; margin: 1.2rem 0 2rem;}}
.stats div b {{display: block; font-size: 1.6rem; font-weight: 600; color: {INK}; font-variant-numeric: tabular-nums;}}
.stats div span {{font-size: .88rem; color: {MUTED};}}
.card {{border-left: 3px solid {ACCENT}; background: {ACCENT_SOFT}55; padding: .9rem 1.1rem; margin: 0 0 1rem;
        border-radius: 0 .4rem .4rem 0;}}
.card h3 {{font-size: 1.1rem; margin: 0 0 .3rem; color: {INK};}}
.card p {{margin: 0; color: #3d3c37; line-height: 1.55;}}
.chart-summary {{font-size: .88rem; color: {MUTED}; max-width: 70ch; margin: -.4rem 0 1.4rem;}}
.flag {{font-size: .8rem; font-weight: 600; letter-spacing: .04em; color: {MUTED}; border: 1px dashed {DIM};
        border-radius: .3rem; padding: .1rem .45rem; display: inline-block; margin-bottom: .6rem;}}
[data-testid="stMetricValue"], .js-plotly-plot text {{font-variant-numeric: tabular-nums;}}
:focus-visible {{outline: 2px solid #163a63; outline-offset: 2px;}}
</style>
"""


# --------------------------------------------------------------------------- data
def spearman(a, b):
    ok = a.notna() & b.notna()
    return a[ok].rank().corr(b[ok].rank())


def one_way_r2(df, key):
    """Share of PM2.5 variance explained by the group means of one variable."""
    fit = df.groupby(key, observed=True).pm25.transform("mean")
    return 1 - ((df.pm25 - fit) ** 2).sum() / ((df.pm25 - df.pm25.mean()) ** 2).sum()


@st.cache_data(show_spinner="Counting the cars and reading the sensors…")
def story_numbers():
    hours = pd.read_csv(DASH / "camera_hours.csv", parse_dates=["hourly_timestamp"])
    stations = pd.read_csv(DASH / "station_hours.csv", parse_dates=["hourly_timestamp"])
    sensors = pd.read_csv(SENSORS)
    model = pd.read_csv(OUT / "adjusted_model.csv").set_index("term")
    sens = pd.read_csv(OUT / "sensitivity_spearman.csv").set_index("sample")
    audit = json.loads((OUT / "audit.json").read_text())

    cam = hours.dropna(subset=["pm25"]).copy()
    # One row per sensor-hour: cameras sharing a sensor share its reading, so count it once.
    wind = cam.groupby(["sensor_id", "hourly_timestamp"]).wind_speed_10m.mean().rename("wind")
    st_all = stations.merge(sensors[["sensor_id", "sensor_type"]], on="sensor_id", how="left") \
                     .join(wind, on=["sensor_id", "hourly_timestamp"])
    st_all["hour"] = st_all.hourly_timestamp.dt.hour
    st_all["date"] = st_all.hourly_timestamp.dt.normalize()
    gov = st_all[st_all.sensor_type == GOV].copy()
    gov["traffic_decile"] = pd.qcut(gov.total_vehicles, 10, labels=False) + 1
    gov["wind_decile"] = pd.qcut(gov.wind, 10, labels=False)

    n = {}
    n["frames"] = audit["image_rows"]
    n["cameras"] = hours.camera_id.nunique()
    n["days"] = hours.hourly_timestamp.dt.normalize().nunique()
    n["sensors"] = sensors.sensor_id.nunique()
    n["gov_sensors"] = int((sensors.sensor_type == GOV).sum())
    n["gov_sensor_hours"] = len(gov)
    n["start"], n["end"] = hours.hourly_timestamp.min(), hours.hourly_timestamp.max()
    n["max_km"] = audit["max_station_distance_m"] / 1000
    n["lowcost_share"] = (cam.merge(sensors[["sensor_id", "sensor_type"]], on="sensor_id")
                          .sensor_type.ne(GOV).mean())

    # Daily rhythm: traffic from all camera-hours, PM2.5 from government sensor-hours.
    prof = pd.DataFrame({"traffic": hours.groupby(hours.hourly_timestamp.dt.hour).total_vehicles.mean(),
                         "pm25": gov.groupby("hour").pm25.mean()})
    prof.index.name = "hour"
    n["profile"] = prof
    n["t_peak_h"], n["t_peak"] = prof.traffic.idxmax(), prof.traffic.max()
    n["t_low_h"], n["t_low"] = prof.traffic.idxmin(), prof.traffic.min()
    n["pm_low"], n["pm_high"] = prof.pm25.min(), prof.pm25.max()
    n["pm_band"] = 100 * (prof.pm25 / prof.pm25.mean() - 1).abs().max()

    # The number.
    n["rho_gov"] = spearman(gov.total_vehicles, gov.pm25)
    dec = gov.groupby("traffic_decile").agg(pm25=("pm25", "mean"), vehicles=("total_vehicles", "mean"),
                                            n=("pm25", "size"))
    n["deciles"] = dec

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
        ("All 31 sensors, each reading counted once", len(st_all), spearman(st_all.total_vehicles, st_all.pm25)),
        ("Every camera-hour", len(cam), spearman(cam.total_vehicles, cam.pm25)),
        ("Nearest reporting sensor only (Component 2)", *sens.loc["Nearest reporting station only",
                                                                  ["n_camera_hours", "rho_traffic_pm25"]]),
        ("Sensor within 1 km (Component 2)", *sens.loc["Station within 1 km", ["n_camera_hours", "rho_traffic_pm25"]]),
        ("Same camera, same hour of day", len(y), spearman(y.total_vehicles, y.pm25)),
        ("Same camera, same hour, same day", len(x), spearman(x.total_vehicles, x.pm25)),
    ], columns=["Slice of the data", "Rows", "Spearman ρ"])
    n["rho_min"], n["rho_max"] = n["robust"]["Spearman ρ"].min(), n["robust"]["Spearman ρ"].max()
    n["rho_like_with_like"] = n["robust"]["Spearman ρ"].iat[-1]
    n["double_effect"] = np.log(2) * b.coefficient
    n["double_lo"], n["double_hi"] = np.log(2) * b.ci_low, np.log(2) * b.ci_high
    n["double_p"] = b.p_cluster_station
    n["gov_mean"] = gov.pm25.mean()

    # What does move PM2.5.
    n["r2"] = {k: one_way_r2(gov, k) for k in ["date", "sensor_id", "wind_decile", "traffic_decile", "hour"]}
    wb = pd.cut(gov.wind, [0, 4, 8, 12, 16, 40], labels=["0–4", "4–8", "8–12", "12–16", "16+"])
    n["wind_bins"] = gov.groupby(wb, observed=True).agg(pm25=("pm25", "mean"), n=("pm25", "size"))
    n["rho_wind_gov"] = spearman(gov.wind, gov.pm25)
    n["daily"] = pd.DataFrame({"pm25": gov.groupby("date").pm25.mean(),
                               "wind": cam.groupby(cam.hourly_timestamp.dt.normalize()).wind_speed_10m.mean(),
                               "traffic": hours.groupby(hours.hourly_timestamp.dt.normalize()).total_vehicles.mean()})
    n["weather_rho"] = pd.read_csv(DASH / "correlations.csv").set_index("variable").spearman_rho
    return n


# --------------------------------------------------------------------------- helpers
def html(s):
    st.markdown(s, unsafe_allow_html=True)


def summary(text):
    """Plain-language sentence under each chart, so the point does not depend on seeing it."""
    html(f'<p class="chart-summary">{text}</p>')


def fig_style(fig, height=340):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=30, b=8), font=dict(family=FONT, size=13, color=MUTED),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title=None),
                      hoverlabel=dict(font_family=FONT, bgcolor="#ffffff", bordercolor=GRID))
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def show(fig, height=340):
    st.plotly_chart(fig_style(fig, height), width="stretch", config={"displayModeBar": False})


def rhythm_chart(prof, real_pm25):
    """Both lines as % of their own daily average, so traffic and PM2.5 share one axis honestly."""
    t = 100 * prof.traffic / prof.traffic.mean()
    fig = go.Figure()
    if not real_pm25:  # a wide pale band under the traffic line: the shape the hypothesis says PM2.5 would take
        fig.add_trace(go.Scatter(x=prof.index, y=t, name="Hypothesis: PM2.5 would trace this shape (not data)",
                                 mode="lines", line=dict(color=ACCENT, width=14), opacity=0.25, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=prof.index, y=t, name="Traffic (vehicles per frame)", mode="lines+markers",
                             line=dict(color=DIM, width=3), marker=dict(size=6), customdata=prof.traffic,
                             hovertemplate="%{x}:00 · %{customdata:.1f} vehicles per frame<extra></extra>"))
    if real_pm25:
        p = 100 * prof.pm25 / prof.pm25.mean()
        fig.add_trace(go.Scatter(x=prof.index, y=p, name="PM2.5 measured (µg/m³)", mode="lines+markers",
                                 line=dict(color=ACCENT, width=3), marker=dict(size=7), customdata=prof.pm25,
                                 hovertemplate="%{x}:00 · %{customdata:.1f} µg/m³<extra></extra>"))
    fig.add_hline(y=100, line_color=GRID, line_width=1)
    fig.update_xaxes(title="Hour of day", dtick=2)
    fig.update_yaxes(title="% of its own daily average", ticksuffix="%")
    return fig


def go_to(i):
    st.session_state.step = i


# --------------------------------------------------------------------------- page
html(CSS)
try:
    N = story_numbers()
except (FileNotFoundError, KeyError) as e:
    st.error("We couldn't load the data for this story, so the pattern can't be shown yet. Let's try again: "
             "run Component 2 (Component2_DataSci/analyze_pm25.py) so its output folder exists, then reload. "
             f"Missing: {e}")
    st.stop()

step = st.session_state.setdefault("step", 0)
crumbs = "".join(f'<li class="{"on" if i == step else "done" if i < step else ""}"'
                 f'{" aria-current=step" if i == step else ""}>{i + 1}. {s}</li>' for i, s in enumerate(STEPS))
html(f'<nav aria-label="Story progress"><p class="kicker">Step {step + 1} of {len(STEPS)}</p>'
     f'<ol class="crumbs">{crumbs}</ol></nav>')

d0, d1 = N["start"].day, f'{N["end"].day} {N["end"]:%B %Y}'  # no %-d: it fails on Windows

if step == 0:
    html('<p class="kicker">One week of Bangkok traffic cameras</p>'
         '<h1 class="thesis">Busier roads did not mean dirtier air: we found <em>no link between the number of '
         'vehicles and PM2.5</em>.</h1>')
    html(f'<p class="body">We counted the vehicles in {N["frames"]:,} CCTV frames from {N["cameras"]} BMA traffic '
         f'cameras ({d0}–{d1}, 06:00–21:00) and matched every camera to the nearest of {N["sensors"]} PM2.5 sensors. '
         'Hour by hour, the amount of traffic told us almost nothing about the air.</p>')
    html(f'<div class="stats"><div><b>{N["frames"]:,}</b><span>CCTV frames</span></div>'
         f'<div><b>{N["cameras"]}</b><span>cameras</span></div>'
         f'<div><b>{N["sensors"]}</b><span>PM2.5 sensors ({N["gov_sensors"]} government)</span></div>'
         f'<div><b>{N["days"]}</b><span>days</span></div></div>')
    html('<p class="body">Here is how we got there, and what does move PM2.5 instead.</p>')

elif step == 1:
    html('<h2 class="headline">What we expected: the air would be worst when the roads are busiest.</h2>')
    html('<p class="body">Engines burn fuel and exhaust carries fine particles. If traffic drove PM2.5, the PM2.5 '
         'line would rise and fall with the traffic line below: up into the '
         f'{N["t_peak_h"]}:00 rush, down when the roads empty in the evening.</p>')
    html('<span class="flag">HYPOTHESIS, NOT DATA</span>')
    show(rhythm_chart(N["profile"], real_pm25=False))
    summary(f'The grey line is real: average vehicles per frame by hour, peaking at {N["t_peak_h"]}:00 '
            f'({N["t_peak"]:.1f} per frame). The wide pale band is only what the hypothesis predicts; it copies the '
            'traffic line and contains no PM2.5 measurements.')

elif step == 2:
    html('<h2 class="headline">What happened: the air did not follow the traffic.</h2>')
    html(f'<p class="body">Over the day, traffic swung from {N["t_low"]:.1f} vehicles per frame ({N["t_low_h"]}:00) '
         f'to {N["t_peak"]:.1f} ({N["t_peak_h"]}:00), more than double. PM2.5 at the government monitors barely moved: '
         f'every hour averaged between {N["pm_low"]:.1f} and {N["pm_high"]:.1f} µg/m³, within '
         f'{N["pm_band"]:.0f}% of its daily average.</p>')
    show(rhythm_chart(N["profile"], real_pm25=True))
    summary(f'Both lines are shown as a percentage of their own daily average so they fit on one axis; hover for '
            f'the real values. Traffic is the average over all {N["cameras"]} cameras. PM2.5 here is the average of the {N["gov_sensors"]} government monitors, each '
            'reading counted once.')

elif step == 3:
    html('<h2 class="headline">The number: almost exactly zero.</h2>')
    rho_txt = f"{N['rho_gov']:+.2f}".replace("-", "−")  # typographic minus
    html(f'<div class="big-num" role="text">ρ = {rho_txt}</div>'
         f'<p class="big-label">Rank correlation between traffic and PM2.5 across {N["gov_sensor_hours"]:,} hourly '
         f'readings from the {N["gov_sensors"]} government monitors. 0 means no link; +1 would mean busier hours '
         'always had dirtier air.</p>')
    dec = N["deciles"]
    fig = go.Figure(go.Bar(x=dec.index, y=dec.pm25, marker_color=[ACCENT if i in (1, 10) else DIM for i in dec.index],
                           customdata=np.c_[dec.vehicles, dec.n], text=dec.pm25.round(1), textposition="outside",
                           hovertemplate="Traffic tenth %{x} · %{customdata[0]:.1f} vehicles per frame<br>"
                                         "PM2.5 %{y:.1f} µg/m³ · %{customdata[1]} readings<extra></extra>"))
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title="Hours by traffic: quietest tenth (1) to busiest (10)", dtick=1)
    fig.update_yaxes(title="Average PM2.5 (µg/m³)", range=[0, dec.pm25.max() * 1.25])
    show(fig, 320)
    summary(f'The quietest tenth of hours averaged {dec.pm25.iat[0]:.1f} µg/m³ and the busiest tenth '
            f'{dec.pm25.iat[-1]:.1f} µg/m³. Going from {dec.vehicles.iat[0]:.1f} to {dec.vehicles.iat[-1]:.1f} '
            'vehicles per frame did not raise PM2.5.')
    with st.expander("Does it hold up if we slice the data differently?"):
        st.markdown(f"Every slice lands between **{N['rho_min']:+.2f}** and **{N['rho_max']:+.2f}**. None is "
                    "positive, so in no slice did busier hours have dirtier air. The small negative values come "
                    "from timing, not from cars cleaning the air: quiet periods such as evenings and the weekend "
                    "happened to have slightly higher PM2.5. Comparing each camera with itself at the same hour "
                    f"on the same day brings ρ to "
                    f"**{N['rho_like_with_like']:+.2f}**.")
        st.dataframe(N["robust"], hide_index=True, width="stretch", column_config={
            "Rows": st.column_config.NumberColumn(format="localized"),
            "Spearman ρ": st.column_config.NumberColumn(format="%+.2f")})
        st.markdown(f"Component 2's regression (camera, hour and date fixed effects plus weather, errors clustered by "
                    f"sensor) says doubling traffic goes with **{N['double_effect']:+.2f} µg/m³** "
                    f"(95% CI {N['double_lo']:+.2f} to {N['double_hi']:+.2f}, p = {N['double_p']:.2f}), against an "
                    f"average of {N['gov_mean']:.1f} µg/m³ at the government monitors. The interval includes zero.")

elif step == 4:
    html('<h2 class="headline">What does move PM2.5: the wind, and which day it is.</h2>')
    r2 = N["r2"]
    wb = N["wind_bins"]
    html(f'<div class="card"><h3>Calm air holds the particles</h3><p>Hours with wind under 4 km/h averaged '
         f'{wb.pm25.iat[0]:.1f} µg/m³ at the government monitors; at 8–16 km/h it was '
         f'{wb.pm25.iloc[2:4].min():.1f}–{wb.pm25.iloc[2:4].max():.1f}. Wind tracks PM2.5 (ρ = '
         f'{N["rho_wind_gov"]:+.2f}) far more closely than traffic (ρ = {N["rho_gov"]:+.2f}).</p></div>')
    html(f'<div class="card"><h3>The day matters more than the hour</h3><p>Knowing only the date explains '
         f'{100 * r2["date"]:.0f}% of the variation in government PM2.5 readings. Knowing only how busy the roads '
         f'were explains {100 * r2["traffic_decile"]:.0f}%, and the hour of day {100 * r2["hour"]:.1f}%.</p></div>')
    dly = N["daily"]
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(go.Bar(x=wb.index.astype(str), y=wb.pm25, marker_color=ACCENT, customdata=wb.n,
                               text=wb.pm25.round(1), textposition="outside",
                               hovertemplate="%{x} km/h · %{y:.1f} µg/m³ · %{customdata} readings<extra></extra>"))
        html("**PM2.5 by wind speed**")
        fig.update_layout(showlegend=False)
        fig.update_xaxes(title="Wind speed (km/h)")
        fig.update_yaxes(title="Average PM2.5 (µg/m³)", range=[0, wb.pm25.max() * 1.25])
        show(fig, 320)
        summary(f'PM2.5 falls as the wind picks up. The 16+ km/h bar rests on only {wb.n.iat[-1]} readings.')
    with c2:
        html("**Day by day**")
        lab = [f"{d:%a} {d.day}" for d in dly.index]
        fig = go.Figure(go.Bar(x=lab, y=dly.pm25, name="PM2.5 (µg/m³)", marker_color=ACCENT,
                               hovertemplate="%{x} · %{y:.1f} µg/m³<extra></extra>"))
        fig.add_trace(go.Scatter(x=lab, y=dly.wind, name="Wind (km/h)", mode="lines+markers", yaxis="y2",
                                 line=dict(color=MUTED, width=2), hovertemplate="%{x} · %{y:.1f} km/h<extra></extra>"))
        fig.update_layout(yaxis=dict(title="PM2.5 (µg/m³)", rangemode="tozero"),
                          yaxis2=dict(title="Wind (km/h)", overlaying="y", side="right", rangemode="tozero",
                                      showgrid=False, dtick=3))
        show(fig, 320)
        hi, calm = dly.pm25.idxmax(), dly.wind.idxmin()
        summary(f'The dirtiest day, {hi:%a} {hi.day} {hi:%b} ({dly.pm25[hi]:.1f} µg/m³), '
                + (f'was also the calmest, with {dly.wind[calm]:.1f} km/h of wind on average. ' if hi == calm else
                   f'was not the calmest ({calm:%a} {calm.day}, {dly.wind[calm]:.1f} km/h). ')
                + f'Traffic that day was {dly.traffic[hi]:.1f} '
                f'vehicles per frame, against {dly.traffic.min():.1f}–{dly.traffic.max():.1f} over the week.')
    with st.expander("How to read these percentages, and the other weather variables"):
        st.markdown(f"Each percentage is how much of the hour-to-hour spread in PM2.5 the average for that group "
                    f"accounts for on its own. They overlap and do not add up: windy and calm days are part of "
                    f"the date effect. For comparison, which monitor took the reading explains "
                    f"{100 * r2['sensor_id']:.0f}% and wind (in tenths) {100 * r2['wind_decile']:.0f}%. "
                    f"With only {N['days']} days, the date effect is {N['days']} averages, so treat it as a strong hint, not a law.")
        w = N["weather_rho"]
        st.markdown(f"Across all camera-hours, wind has the strongest link (ρ = {w['wind_speed_10m']:+.2f}), then "
                    f"cloud cover ({w['cloud_cover']:+.2f}) and humidity ({w['relative_humidity_2m']:+.2f}). "
                    "We do not claim temperature: it looks negative on its own but flips to positive once the "
                    "regression controls for the rest, so this week cannot say which way it works.")

else:
    html('<h2 class="headline">What it means, and how far it stretches.</h2>')
    html('<p class="body">Cars still emit particles. What this week shows is narrower: at these cameras and these '
         'sensors, how many vehicles were on the road in a given hour did not explain how much PM2.5 the nearby '
         'monitor read. PM2.5 behaved like a citywide air mass that wind and the day\'s weather move around, '
         'not like a local plume from the road below the camera.</p>')
    html(f'<div class="card"><h3>One week, one season</h3><p>{d0}–{d1}, daytime only, in the rainy season. '
         'The dry season, when Bangkok’s PM2.5 is usually at its highest, may look different.</p></div>')
    html(f'<div class="card"><h3>Sensors are not at the kerb</h3><p>Cameras were matched to sensors up to '
         f'{N["max_km"]:.1f} km away, and several cameras share one sensor. '
         f'{100 * N["lowcost_share"]:.0f}% of camera-hours come from low-cost sensors, which read about half as '
         'high; the headline number uses the government monitors only.</p></div>')
    html('<div class="card"><h3>Counts are not emissions</h3><p>YOLOv8 counts vehicles in one frame every 10 '
         'minutes, 06:00–21:00. It does not see engine type, speed, idling, or anything on the road overnight.</p></div>')
    html('<p class="body">Associations only: none of this is a causal estimate.</p>')
    st.page_link("explore.py", label="Explore the data yourself: filters, map and every camera →")

st.write("")
prev, _, nxt = st.columns([1, 2, 1])
if step > 0:
    prev.button("← Previous", on_click=go_to, args=(step - 1,), width="stretch")
if step < len(STEPS) - 1:
    nxt.button(f"Next: {STEPS[step + 1]} →", on_click=go_to, args=(step + 1,), type="primary", width="stretch")
else:
    nxt.button("Start over", on_click=go_to, args=(0,), width="stretch")
