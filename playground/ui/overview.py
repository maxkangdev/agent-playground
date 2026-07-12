"""Overview page: a scannable comparison of the five architectures."""

from __future__ import annotations

import streamlit as st

from playground.core.registry import all_specs
from playground.ui.session import goto


def render_overview() -> None:
    st.markdown("## Agent Architecture Playground")
    st.write(
        "Five real LangGraph agents, one per architecture. Pick one from the sidebar, "
        "run its example, and watch how it executes — the **architecture determines the "
        "experience**, not just the wording."
    )
    st.info(
        "**Single LLM is a baseline, not necessarily an autonomous agent** — it maps input to "
        "output in one call. The other four add tools, loops, or self-correction.",
        icon=":material/info:",
    )

    rows = [
        {
            "Architecture": s.title,
            "Decision pattern": s.decision_pattern,
            "Tools": "Yes" if s.tools else "No",
            "Iterative": "Yes" if s.iterative else "No",
            "Best for": s.best_for,
        }
        for s in all_specs()
    ]
    st.dataframe(rows, width="stretch", hide_index=True)

    st.markdown("#### The five agents")
    for s in all_specs():
        with st.container(border=True):
            head = st.container(horizontal=True, vertical_alignment="center")
            head.markdown(f"**{s.icon} {s.title} — {s.agent_name}**")
            if head.button(
                "Open",
                icon=":material/arrow_forward:",
                key=f"open_{s.type.value}",
                type="secondary",
            ):
                goto(s.type.value)
                st.rerun()
            st.caption(s.use_case)
            st.markdown(f"Pattern:  `{s.pattern}`")
