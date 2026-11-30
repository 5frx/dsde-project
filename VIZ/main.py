"""Component 3: Bangkok CCTV traffic and PM2.5 dashboard (Streamlit).

Run from the repo root:
    pip install -r requirements.txt
    streamlit run VIZ/main.py

Opens on the guided story (VIZ/story.py); the full filterable dashboard is VIZ/explore.py.
"""
import os
import subprocess
import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# Dashboard output files that DS produces
DASHBOARD_DIR = ROOT / "DS" / "output" / "dashboard"
REQUIRED_DASHBOARD_FILES = [
    DASHBOARD_DIR / "camera_hours.csv",
    DASHBOARD_DIR / "cameras.csv",
    DASHBOARD_DIR / "correlations.csv",
    DASHBOARD_DIR / "station_hours.csv",
    DASHBOARD_DIR / "camera_hourly_profiles.csv",
]


def ensure_ds_output() -> None:
    """If DS dashboard output doesn't exist, run DS/analyze_pm25.py to generate it."""
    missing = [f for f in REQUIRED_DASHBOARD_FILES if not f.exists()]
    if not missing:
        return

    print(f"[VIZ] Dashboard data missing: {len(missing)} files. Running DS pipeline...")
    ds_main = ROOT / "DS" / "analyze_pm25.py"
    if not ds_main.exists():
        raise FileNotFoundError(f"DS/analyze_pm25.py not found at {ds_main}")

    result = subprocess.run(
        [sys.executable, str(ds_main), "--csv", "data/processed/data.csv", "--out", "DS/output"],
        cwd=ROOT,
        capture_output=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"DS pipeline failed with return code {result.returncode}")

    # Verify output was created
    still_missing = [f for f in REQUIRED_DASHBOARD_FILES if not f.exists()]
    if still_missing:
        raise FileNotFoundError(f"DS pipeline ran but files still missing: {still_missing}")


# Auto-run DS if needed (unless disabled via env var)
if not os.environ.get("DSDE_NO_AUTO_DS"):
    ensure_ds_output()

st.set_page_config(page_title="Bangkok CCTV traffic & PM2.5", layout="wide")
st.navigation([
    st.Page(HERE / "story.py", title="The story", default=True),
    st.Page(HERE / "explore.py", title="Explore the data", url_path="explore"),
], position="top").run()
