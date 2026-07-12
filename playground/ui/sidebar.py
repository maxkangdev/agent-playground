"""Sidebar: primary navigation + recent runs. Config lives in ``.env``."""

from __future__ import annotations

import streamlit as st

from playground.core.config import get_settings
from playground.core.registry import all_specs
from playground.ui.session import goto

# A curated set of OpenAI chat models. This list goes stale as OpenAI ships new
# models, so "Custom…" lets you type any model id (e.g. a newer gpt-5.x) without a
# code change; the .env default (OPENAI_MODEL) is added if it isn't listed.
_MODEL_OPTIONS = [
    "gpt-5",
    "gpt-5-mini",
    "gpt-4.1",
    "gpt-4.1-mini",
    "gpt-4o",
    "gpt-4o-mini",
]
_CUSTOM_MODEL = "✏️ Custom…"


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("### :material/hub: Agent Playground")
        _model_picker()
        st.divider()

        current = st.session_state.get("page", "overview")
        if st.button(
            "Overview",
            icon=":material/dashboard:",
            width="stretch",
            type="primary" if current == "overview" else "secondary",
        ):
            goto("overview")
            st.rerun()
        for spec in all_specs():
            active = current == spec.type.value
            if st.button(
                spec.title,
                icon=spec.icon,
                width="stretch",
                type="primary" if active else "secondary",
                key=f"nav_{spec.type.value}",
            ):
                goto(spec.type.value)
                st.rerun()

        _recent_runs()


def _model_picker() -> None:
    """Choose the OpenAI model every agent uses (non-secret; config stays in .env).

    Sets ``st.session_state['model_name']``, which ``session.build_context`` reads.
    """
    default = get_settings().model_for()
    options = list(_MODEL_OPTIONS)
    if default not in options:
        options.insert(0, default)
    options.append(_CUSTOM_MODEL)

    idx = options.index(default) if default in options else 0
    choice = st.selectbox(
        "Model",
        options,
        index=idx,
        key="model_choice",
        help="OpenAI model every agent uses. Pick 'Custom…' to type any model id.",
    )
    if choice == _CUSTOM_MODEL:
        typed = st.text_input(
            "Custom model id",
            key="model_custom",
            placeholder="e.g. gpt-5.1 — any valid OpenAI model id",
        ).strip()
        st.session_state["model_name"] = typed or default
    else:
        st.session_state["model_name"] = choice


def _recent_runs() -> None:
    recents = st.session_state.get("recent_runs", [])
    if not recents:
        return
    st.markdown("###### Recent runs")
    for r in recents:
        icon = ":material/check:" if r["status"] == "completed" else ":material/error:"
        if st.button(
            f"{r['label']}",
            icon=icon,
            width="stretch",
            type="tertiary",
            key=f"recent_{r['run_id']}",
        ):
            goto(r["arch"])
            st.rerun()
