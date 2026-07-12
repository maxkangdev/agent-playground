"""The "Raw events & debug" panel + the LangSmith deep link.

This is the collapsed, developer-facing view: the exact ``tools`` array sent to the
model, each event's raw input/output payload, and a link to the full LangSmith
trace. Kept out of ``components.py`` so the main page widgets stay uncluttered.
The concise, educational trace lives in ``trace_renderer.py``; LangSmith owns the
detailed observability.
"""

from __future__ import annotations

import streamlit as st

from playground.core.events import AgentEvent, EventType
from playground.core.runner import AgentRun

# Event type → (short label, badge color) for a scannable per-event header.
_EVENT_BADGE: dict[EventType, tuple[str, str]] = {
    EventType.run_started: ("INPUT", "gray"),
    EventType.llm_started: ("LLM", "blue"),
    EventType.llm_completed: ("LLM", "blue"),
    EventType.tool_requested: ("TOOL", "orange"),
    EventType.tool_started: ("TOOL", "orange"),
    EventType.tool_completed: ("TOOL", "orange"),
    EventType.observation_received: ("OBSERVE", "violet"),
    EventType.plan_created: ("PLAN", "violet"),
    EventType.step_started: ("STEP", "violet"),
    EventType.step_completed: ("STEP", "violet"),
    EventType.validation_completed: ("CHECK", "violet"),
    EventType.replan_created: ("REPLAN", "violet"),
    EventType.reflection_created: ("REFLECT", "violet"),
    EventType.revision_created: ("REVISE", "violet"),
    EventType.run_completed: ("OUTPUT", "green"),
    EventType.run_stopped: ("STOP", "red"),
    EventType.run_failed: ("FAILED", "red"),
}


def langsmith_link(run: AgentRun) -> None:
    """Deep link to this run's full trace in LangSmith (prompts, tokens, latency)."""
    if not run.langsmith_url:
        return
    st.link_button(
        "View this run in LangSmith",
        run.langsmith_url,
        icon=":material/open_in_new:",
        type="secondary",
    )


def raw_events_expander(run: AgentRun) -> None:
    with st.expander("Raw events & debug", icon=":material/data_object:"):
        if run.langsmith_url:
            st.caption("Full trace — exact prompts, tokens, latency — is in LangSmith:")
            langsmith_link(run)
            st.divider()
        _tools_block(run)
        st.caption(f"{len(run.events)} events.")
        for i, e in enumerate(run.events):
            _render_event(i, e)


def _tools_block(run: AgentRun) -> None:
    """Show the exact ``tools`` array the model was given (from run_started)."""
    start = next((e for e in run.events if e.type == EventType.run_started), None)
    tools = (start.input or {}).get("tools") if start else None
    if not tools:
        return
    st.markdown("**Tools available to the model** — the `tools` array sent with every request")
    for t in tools:
        fn = t.get("function", t)
        params = ", ".join((fn.get("parameters", {}).get("properties", {}) or {}).keys())
        st.markdown(f"- `{fn.get('name')}({params})` — {fn.get('description', '')}")
    with st.popover("Full JSON schema"):
        st.json(tools)
    st.divider()


def _render_event(i: int, e: AgentEvent) -> None:
    label, color = _EVENT_BADGE.get(e.type, ("EVENT", "gray"))
    header = f"`{i:02d}` :{color}-badge[{label}] **{e.title}**"
    if e.duration_ms:
        header += f" · {e.duration_ms:.0f} ms"
    st.markdown(header)
    if e.summary:
        st.caption(e.summary)
    payload = _payload(e)
    if payload:
        st.json(payload, expanded=False)


def _payload(e: AgentEvent) -> dict:
    """Only the non-empty parts of an event, so the view isn't a wall of ``{}``."""
    out: dict = {}
    # `tools` is rendered separately in _tools_block; don't repeat the big schema.
    inp = {k: v for k, v in (e.input or {}).items() if k != "tools"}
    if inp:
        out["input"] = inp
    if e.output:
        out["output"] = e.output
    if e.metadata:
        out["metadata"] = e.metadata
    if e.tokens:
        out["tokens"] = {"in": e.tokens.input_tokens, "out": e.tokens.output_tokens}
    return out
