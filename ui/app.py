"""Dashboard entry point: `streamlit run ui/app.py`. All data comes from the REST API."""

import sys
from pathlib import Path

import streamlit as st

# `streamlit run` puts only this folder on the path; the pages import the `ui` package.
if (root := str(Path(__file__).parents[1])) not in sys.path:
    sys.path.insert(0, root)

st.set_page_config(page_title="RAG evaluation", page_icon=":material/monitoring:", layout="wide")

st.navigation(
    [
        st.Page("views/overview.py", title="Overview", icon=":material/home:", default=True),
        st.Page("views/datasets.py", title="Datasets", icon=":material/folder_open:"),
        st.Page("views/pipelines.py", title="Pipelines", icon=":material/tune:"),
        st.Page("views/experiments.py", title="Experiments", icon=":material/science:"),
        st.Page("views/compare.py", title="Compare", icon=":material/compare_arrows:"),
        st.Page("views/diagnostics.py", title="Diagnostics", icon=":material/troubleshoot:"),
    ]
).run()
