"""A single architecture page: two-column workspace + hierarchical output."""

from __future__ import annotations

import streamlit as st

from playground.core.events import ArchitectureType, ExecutionStatus
from playground.core.registry import get_spec
from playground.core.runner import AgentRun, execute_run, new_run_id
from playground.ui.components import (
    controls,
    example_selector,
    metrics_row,
    page_header,
    run_status_line,
)
from playground.ui.debug_panel import langsmith_link, raw_events_expander
from playground.ui.flow import render_flow
from playground.ui.result_renderer import render_result
from playground.ui.session import add_recent, build_context
from playground.ui.trace_renderer import render_trace


def render_arch_page(arch: ArchitectureType) -> None:
    spec = get_spec(arch)
    state_key = f"arch_{arch.value}"
    run_key = f"run_{arch.value}"

    page_header(spec)

    # The actual prompts this agent sends to the model (from its prompts.py).
    if spec.prompts:
        with st.expander("Prompts sent to the model", icon=":material/description:"):
            for label, text in spec.prompts:
                st.caption(label)
                st.code(text, language="text")

    left, right = st.columns([0.4, 0.6], gap="large")

    with left, st.container(border=True):
        input_text = example_selector(spec, state_key)
        ctrl = controls(spec, state_key, running=False)

    # Reset clears this architecture's run only.
    if ctrl["reset"]:
        st.session_state.pop(run_key, None)
        st.rerun()

    # Run executes exactly once per click (button is True only on the click rerun).
    if ctrl["run"] and input_text.strip():
        max_iters = ctrl["config"].get("max_iterations", 5)
        ctx, ctx_error = build_context(max_iters)
        if ctx_error:
            with left:
                st.warning(ctx_error, icon=":material/vpn_key:")
        rid = new_run_id()
        with right, st.status(f"Running {spec.title}…", expanded=True) as status:
            run = execute_run(
                arch,
                input_text,
                ctx,
                run_id=rid,
                on_event=lambda ev: status.write(f"{ev.title}"),
            )
            ok = run.status == ExecutionStatus.COMPLETED
            status.update(
                label=f"{spec.title} finished ({run.status.value})",
                state="complete" if ok else "error",
            )
        st.session_state[run_key] = run
        label = st.session_state.get(f"{state_key}_example", spec.title)
        add_recent(label, arch.value, run)

    stored: AgentRun | None = st.session_state.get(run_key)

    with right:
        render_flow(spec, stored)
        st.divider()
        render_trace(spec, stored)

    # Below the workspace: result → metrics → raw (collapsed), in that order.
    if stored is not None:
        st.divider()
        run_status_line(stored)
        langsmith_link(stored)
        render_result(spec, stored)
        st.markdown("#### Metrics")
        metrics_row(stored.metrics)
        raw_events_expander(stored)
