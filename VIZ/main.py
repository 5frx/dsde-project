"""Component 3: Bangkok CCTV traffic and PM2.5 dashboard (Streamlit).

Run from the repo root:
    pip install -r VIZ/requirements.txt
    streamlit run VIZ/main.py

Opens on the guided story (VIZ/story.py); the full filterable dashboard is VIZ/explore.py.
"""
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent

st.set_page_config(page_title="Bangkok CCTV traffic & PM2.5", layout="wide")
st.navigation([
    st.Page(HERE / "story.py", title="The story", default=True),
    st.Page(HERE / "explore.py", title="Explore the data", url_path="explore"),
], position="top").run()
