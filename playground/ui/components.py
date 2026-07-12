"""Reusable page widgets shared across architecture pages.

The main workspace controls: header, example picker + input, run/reset controls,
status line, and metrics. The raw-events debug panel lives in ``debug_panel.py``;
flow/trace/result rendering live in ``flow.py`` / ``trace_renderer.py`` /
``result_renderer.py``.
"""

from __future__ import annotations

import streamlit as st

from playground.core.events import AgentEvent, AgentMetrics, EventType
from playground.core.registry import ArchitectureSpec
from playground.core.runner import AgentRun
from playground.ui.styles import status_badge

_CUSTOM_LABEL = "✏️ Custom (직접 입력)"


def page_header(spec: ArchitectureSpec) -> None:
    st.markdown(f"### {spec.icon} {spec.title} · {spec.agent_name}")
    st.markdown(f"*{spec.definition}*")
    if spec.description:
        st.write(spec.description)
    row = st.container(horizontal=True)
    row.markdown(f":green-badge[:material/check: Best for] {spec.best_for}")
    row = st.container(horizontal=True)
    row.markdown(f":orange-badge[:material/block: Avoid when] {spec.avoid_when}")
    st.caption(f"Pattern:  `{spec.pattern}`")


def example_selector(spec: ArchitectureSpec, state_key: str) -> str:
    """Example picker + input. Presets are read-only; 'Custom' lets you type freely."""
    labels = [ex.label for ex in spec.examples] + [_CUSTOM_LABEL]
    picked = st.selectbox("Example", labels, key=f"{state_key}_example")
    is_custom = picked == _CUSTOM_LABEL

    # On switching to a preset, load its (locked) text. Custom keeps the current
    # text so you can start from a preset and edit it, or clear it and type your own.
    load_key = f"{state_key}_loadedfor"
    if not is_custom and st.session_state.get(load_key) != picked:
        example = next(ex for ex in spec.examples if ex.label == picked)
        st.session_state[f"{state_key}_input"] = example.text
    st.session_state[load_key] = picked

    return st.text_area(
        "Task input",
        key=f"{state_key}_input",
        height=140,
        label_visibility="visible",
        disabled=not is_custom,
        placeholder="질문이나 요청을 직접 입력하세요…" if is_custom else None,
        help=None
        if is_custom
        else "미리 정의된 예시입니다. 직접 입력하려면 'Custom'을 선택하세요.",
    )


def controls(spec: ArchitectureSpec, state_key: str, *, running: bool) -> dict:
    """Render Run / Reset (+ optional max-iterations). Returns clicked flags + config."""
    config: dict = {}
    if spec.supports_max_iterations:
        config["max_iterations"] = st.slider(
            "Max iterations",
            1,
            10,
            5,
            key=f"{state_key}_maxiter",
            help=spec.config_note or "Iteration budget for this architecture.",
        )
    row = st.container(horizontal=True)
    run = row.button(
        "Run",
        icon=":material/play_arrow:",
        type="primary",
        disabled=running,
        key=f"{state_key}_run",
        width="stretch",
    )
    reset = row.button(
        "Reset",
        icon=":material/restart_alt:",
        disabled=running,
        key=f"{state_key}_reset",
        width="stretch",
    )
    return {"run": run, "reset": reset, "config": config}


def run_status_line(run: AgentRun) -> None:
    stop = f" · stop reason: `{run.stop_reason}`" if run.stop_reason else ""
    st.markdown(f"**Status** {status_badge(run.status.value)}{stop}")
    if run.error:
        st.error(run.error, icon=":material/error:")


def metrics_row(metrics: AgentMetrics) -> None:
    a, b, c, d, e = st.columns(5)
    a.metric("Duration", f"{metrics.duration_ms:.0f} ms")
    b.metric("LLM calls", metrics.llm_calls)
    c.metric("Tool calls", metrics.tool_calls)
    d.metric("Iterations", metrics.iterations)
    e.metric("Tokens", metrics.tokens.total if metrics.tokens_available else "Unavailable")


def events_of(run: AgentRun, *types: EventType) -> list[AgentEvent]:
    return [e for e in run.events if e.type in types]
