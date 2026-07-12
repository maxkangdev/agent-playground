"""Session-state helpers: navigation, context building, recents.

Centralizes ``st.session_state`` access so pages stay simple and Streamlit reruns
never reset or duplicate a run. All credentials/config come from ``.env`` via
``get_settings()`` — there is no in-UI key entry.
"""

from __future__ import annotations

import streamlit as st

from playground.core.config import get_settings
from playground.core.context import ExecutionContext
from playground.core.runner import AgentRun

_MAX_RECENT = 6


def init_session() -> None:
    st.session_state.setdefault("page", "overview")
    st.session_state.setdefault("recent_runs", [])
    st.session_state.setdefault("model_name", get_settings().model_for())


def build_context(max_iterations: int) -> tuple[ExecutionContext, str | None]:
    """Build the execution context from ``.env``. Returns ``(ctx, error)`` where
    ``error`` is a message when no OpenAI key is configured."""
    settings = get_settings()
    key = settings.key_for()
    model = st.session_state.get("model_name") or settings.model_for()
    ctx = ExecutionContext(
        max_iterations=max_iterations,
        openai_model=model,
        openai_key=key,
    )
    error = None if key else "No OpenAI API key found. Set OPENAI_API_KEY in your .env file."
    return ctx, error


def add_recent(label: str, arch_value: str, run: AgentRun) -> None:
    recents = st.session_state.get("recent_runs", [])
    recents.insert(
        0, {"label": label, "arch": arch_value, "run_id": run.id, "status": run.status.value}
    )
    st.session_state["recent_runs"] = recents[:_MAX_RECENT]


def goto(page: str) -> None:
    st.session_state["page"] = page
