"""Execution-trace rendering — one architecture-aware view per type.

Pure Streamlit reading only the :class:`AgentRun` event stream. Each ``_trace_*``
turns the events into the *shape* of its architecture (iterations, plan steps,
revision rounds …). Distinct on purpose — only the dispatch is shared.
"""

from __future__ import annotations

import difflib
import json

import streamlit as st

from playground.core.events import ArchitectureType, EventType
from playground.core.registry import ArchitectureSpec
from playground.core.runner import AgentRun
from playground.ui.components import events_of
from playground.ui.styles import status_badge

SAMPLE_DATA_NOTE = "Sample data — not a live source."


def _fmt(obj: object) -> str:
    try:
        return json.dumps(obj, ensure_ascii=False, indent=2)
    except TypeError:
        return str(obj)


def render_trace(spec: ArchitectureSpec, run: AgentRun | None) -> None:
    st.markdown("**Execution trace**")
    if run is None or not run.events:
        st.caption("Run an example to see the execution trace here.")
        return
    {
        ArchitectureType.SINGLE_LLM: _trace_single,
        ArchitectureType.TOOL_CALLING: _trace_tools,
        ArchitectureType.REACT: _trace_react,
        ArchitectureType.PLAN_EXECUTE: _trace_plan,
        ArchitectureType.REFLECTION: _trace_reflection,
        ArchitectureType.REFLEXION: _trace_reflexion,
    }[spec.type](run)


def _trace_single(run: AgentRun) -> None:
    for e in run.events:
        if e.type == EventType.llm_completed:
            st.markdown(f":blue-badge[:material/bolt: model] {e.title} — {e.summary}")
        elif e.type == EventType.validation_completed:
            st.markdown(f"{status_badge(e.status.value)} {e.title}")
            if e.output.get("errors"):
                st.caption("; ".join(e.output["errors"]))


def _trace_tools(run: AgentRun) -> None:
    requests = events_of(run, EventType.tool_requested)
    completed = events_of(run, EventType.tool_completed)
    selection = next(
        (e for e in run.events if e.type == EventType.llm_completed and "tool_calls" in e.output),
        None,
    )
    if selection:
        st.markdown(f":blue-badge[:material/bolt: model] {selection.title}")
    for i, done in enumerate(completed):
        args = requests[i].input.get("arguments", {}) if i < len(requests) else {}
        tool_name = done.input.get("tool") or done.title.split(": ")[-1]
        with st.container(border=True):
            head = st.container(horizontal=True, vertical_alignment="center")
            head.markdown(f":violet-badge[:material/build: tool] `{tool_name}`")
            head.markdown(status_badge(done.status.value))
            if done.duration_ms:
                head.markdown(f":gray-badge[{done.duration_ms:.0f} ms]")
            a, b = st.columns(2)
            a.caption("Arguments")
            a.code(_fmt(args), language="json")
            b.caption("Result")
            b.write(
                done.output.get("result")
                if done.output.get("result") is not None
                else done.output.get("error", "—")
            )
        st.caption(SAMPLE_DATA_NOTE)
    final = [e for e in run.events if e.type == EventType.llm_completed and "answer" in e.output]
    if final:
        st.markdown(f":blue-badge[:material/bolt: model] {final[-1].title}")


def _trace_react(run: AgentRun) -> None:
    iters: dict[int, list] = {}
    for e in run.events:
        it = e.metadata.get("iteration")
        if it:
            iters.setdefault(it, []).append(e)
    total = len(iters)
    for i in sorted(iters):
        evs = iters[i]
        decision = next((e for e in evs if e.type == EventType.llm_completed), None)
        obs = next((e for e in evs if e.type == EventType.observation_received), None)
        tool = next((e for e in evs if e.type == EventType.tool_completed), None)
        goal = decision.metadata.get("goal", f"Step {i}") if decision else f"Step {i}"
        with st.container(border=True):
            head = st.container(horizontal=True, vertical_alignment="center")
            head.markdown(f":indigo-badge[Iteration {i}]")
            head.markdown(f"**{goal}**")
            if tool:
                head.markdown(status_badge(tool.status.value))
            action = decision.metadata.get("action") if decision else None
            if isinstance(action, dict):
                st.caption("Action")
                st.code(_fmt(action), language="json")
            if obs:
                st.caption("Observation")
                st.markdown(f"> {obs.summary}")
    st.caption(f"Iterations used: {total} / max {run.metrics.iterations or total}")


def _trace_plan(run: AgentRun) -> None:
    plan_ev = next((e for e in run.events if e.type == EventType.plan_created), None)
    if plan_ev and plan_ev.summary:
        st.caption(f":material/lightbulb: Planner strategy: {plan_ev.summary}")
    steps = {s["id"]: dict(s) for s in (plan_ev.output.get("plan", []) if plan_ev else [])}
    order = list(steps)
    for e in run.events:
        sid = e.metadata.get("step_id")
        if e.type == EventType.step_started and sid:
            steps.setdefault(sid, {"id": sid, "title": e.title.split(": ", 1)[-1]})
            steps[sid].update({k: v for k, v in (e.input or {}).items() if k in ("tool", "reason")})
            steps[sid]["status"] = "running"
            if sid not in order:
                order.append(sid)
        elif e.type == EventType.step_completed and sid:
            steps[sid]["status"] = "completed"
            steps[sid]["result"] = e.summary

    icons = {
        "completed": ":material/check_circle:",
        "running": ":material/pending:",
        "failed": ":material/cancel:",
        "pending": ":material/radio_button_unchecked:",
    }
    for sid in order:
        s = steps[sid]
        status = s.get("status", "pending")
        row = st.container(horizontal=True, vertical_alignment="center")
        row.markdown(icons.get(status, ":material/radio_button_unchecked:"))
        row.markdown(f"**{s['title']}**")
        if s.get("tool"):
            row.markdown(f":gray-badge[{s['tool']}]")
        if s.get("reason"):
            st.caption(f"↳ 왜: {s['reason']}")
        if s.get("result"):
            st.caption(f"↳ 결과: {s['result']}")

    for e in run.events:  # validation + replan, shown explicitly
        if e.type == EventType.validation_completed:
            st.markdown(f"{status_badge(e.status.value)} {e.title} — {e.summary}")
        elif e.type == EventType.replan_created:
            with st.container(border=True):
                st.markdown(f":orange-badge[:material/autorenew: re-plan] {e.title}")
                st.caption("Reason: " + (e.summary or ""))
                added = [
                    s.get("title", s.get("tool", "?")) for s in e.output.get("added_steps", [])
                ]
                st.caption("Added steps: " + ", ".join(added))


def _trace_reflection(run: AgentRun) -> None:
    revs: dict[int, dict] = {}
    for e in run.events:
        r = e.metadata.get("revision")
        if not r:
            continue
        slot = revs.setdefault(r, {})
        if e.type in (EventType.llm_completed, EventType.revision_created):
            slot["email"] = e.output.get("email", slot.get("email", ""))
        if e.type == EventType.reflection_created:
            slot["critique"] = e.output.get("critique")
            slot["approved"] = "승인됨" in e.title

    ordered = sorted(revs)
    for idx, r in enumerate(ordered):
        slot = revs[r]
        with st.container(border=True):
            head = st.container(horizontal=True, vertical_alignment="center")
            head.markdown(f":violet-badge[draft v{r}]")
            if slot.get("approved"):
                head.markdown(":green-badge[:material/verified: approved]")
            with st.expander("Email", expanded=(idx == len(ordered) - 1)):
                st.markdown(slot.get("email", ""))
            critique = slot.get("critique")
            if critique and not slot.get("approved"):
                st.markdown(f":orange-badge[:material/rate_review: critique] {critique}")
        if idx > 0:  # diff to the previous revision
            prev = revs[ordered[idx - 1]].get("email", "")
            diff = "\n".join(
                difflib.unified_diff(
                    prev.splitlines(),
                    slot.get("email", "").splitlines(),
                    fromfile=f"v{ordered[idx - 1]}",
                    tofile=f"v{r}",
                    lineterm="",
                )
            )
            if diff:
                with st.expander(f"Diff v{ordered[idx - 1]} → v{r}", icon=":material/difference:"):
                    st.code(diff, language="diff")


def _trace_reflexion(run: AgentRun) -> None:
    revs: dict[int, dict] = {}
    all_sources: list[dict] = []
    for e in run.events:
        if e.type == EventType.tool_completed:
            for s in e.output.get("searches", []):
                all_sources.extend(s.get("results", []))
        r = e.metadata.get("revision")
        if not r:
            continue
        slot = revs.setdefault(r, {})
        if e.type in (EventType.llm_completed, EventType.revision_created):
            slot["answer"] = e.output.get("answer", slot.get("answer", ""))
            slot["references"] = e.output.get("references", slot.get("references", []))
        if e.type == EventType.reflection_created:
            slot["reflection"] = e.output.get("reflection", {})
            slot["queries"] = e.output.get("queries", [])

    ordered = sorted(revs)
    for idx, r in enumerate(ordered):
        slot = revs[r]
        with st.container(border=True):
            st.markdown(
                f":violet-badge[v{r}]" + (" :green-badge[final]" if idx == len(ordered) - 1 else "")
            )
            with st.expander("Answer", expanded=(idx == len(ordered) - 1)):
                st.markdown(slot.get("answer", ""))
            refl = slot.get("reflection") or {}
            if refl.get("missing"):
                st.markdown(f":orange-badge[:material/add_circle: missing] {refl['missing']}")
            if refl.get("superfluous"):
                st.markdown(
                    f":gray-badge[:material/remove_circle: superfluous] {refl['superfluous']}"
                )
            if slot.get("queries"):
                st.caption(":material/search: " + "  ·  ".join(slot["queries"]))
    if all_sources:
        with st.expander(
            f"Sources searched ({len(all_sources)})", icon=":material/travel_explore:"
        ):
            for s in all_sources:
                st.markdown(f"- [{s.get('title') or s.get('url')}]({s.get('url')})")
