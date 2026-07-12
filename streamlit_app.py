"""Agent Architecture Playground — Streamlit entry point.

One sidebar drives navigation; the main workspace changes per architecture.
Each agent is a real LangGraph implementation; configure keys in ``.env``.
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="Agent Architecture Playground",
    page_icon=":material/hub:",
    layout="wide",
    initial_sidebar_state="expanded",
)

from playground.core.events import ArchitectureType  # noqa: E402
from playground.ui.arch_page import render_arch_page  # noqa: E402
from playground.ui.overview import render_overview  # noqa: E402
from playground.ui.session import init_session  # noqa: E402
from playground.ui.sidebar import render_sidebar  # noqa: E402
from playground.ui.styles import inject as inject_styles  # noqa: E402

inject_styles()
init_session()
render_sidebar()

page = st.session_state.get("page", "overview")
if page == "overview":
    render_overview()
else:
    try:
        render_arch_page(ArchitectureType(page))
    except ValueError:
        st.session_state["page"] = "overview"
        st.rerun()
