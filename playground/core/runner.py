"""Execute an architecture and collect a complete :class:`AgentRun`.

Executors are generators; this drives one to completion, optionally invoking a
callback per event (used by the UI for progressive status). All exceptions are
normalized into a ``run_failed`` event so the page never crashes.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from contextlib import nullcontext, suppress
from dataclasses import dataclass, field

from playground.core.config import get_settings
from playground.core.context import ExecutionContext
from playground.core.events import (
    AgentEvent,
    AgentMetrics,
    ArchitectureType,
    Emitter,
    EventType,
    ExecutionStatus,
    aggregate_metrics,
)
from playground.core.registry import get_spec

_TERMINAL = {EventType.run_completed, EventType.run_failed, EventType.run_stopped}


@dataclass
class AgentRun:
    id: str
    architecture: ArchitectureType
    input: str
    status: ExecutionStatus = ExecutionStatus.IDLE
    events: list[AgentEvent] = field(default_factory=list)
    result: dict = field(default_factory=dict)
    stop_reason: str = ""
    error: str | None = None
    metrics: AgentMetrics = field(default_factory=AgentMetrics)
    langsmith_url: str | None = None


def new_run_id() -> str:
    return uuid.uuid4().hex[:12]


def execute_run(
    architecture: ArchitectureType,
    user_input: str,
    ctx: ExecutionContext,
    *,
    run_id: str | None = None,
    on_event: Callable[[AgentEvent], None] | None = None,
) -> AgentRun:
    spec = get_spec(architecture)
    rid = run_id or new_run_id()
    em = Emitter(rid, architecture)
    run = AgentRun(id=rid, architecture=architecture, input=user_input)
    run.status = ExecutionStatus.RUNNING

    # When LangSmith tracing is on, wrap the WHOLE run in one parent trace so every
    # LLM call (constraint extraction, planner, revisor, …) nests under a single tree
    # instead of scattering into separate top-level traces.
    with _parent_trace(architecture, user_input) as run_tree:
        try:
            for event in spec.run(user_input, ctx, em):
                run.events.append(event)
                if on_event is not None:
                    on_event(event)
                if event.type in _TERMINAL:
                    run.status = event.status
                    run.stop_reason = event.metadata.get("stop_reason", "")
                    if event.type in (EventType.run_completed, EventType.run_failed):
                        run.result = event.output
        except Exception as exc:  # noqa: BLE001 - normalized into an error event
            failure = em.make(
                EventType.run_failed,
                "Execution error",
                summary=f"{type(exc).__name__}: {exc}",
                status=ExecutionStatus.FAILED,
                metadata={"stop_reason": "exception"},
            )
            run.events.append(failure)
            if on_event is not None:
                on_event(failure)
            run.status = ExecutionStatus.FAILED
            run.error = f"{type(exc).__name__}: {exc}"
            run.stop_reason = "exception"
        if run_tree is not None:
            with suppress(Exception):  # best-effort
                run_tree.add_outputs({"status": run.status.value, "stop_reason": run.stop_reason})

    run.langsmith_url = _trace_url(run_tree)
    run.metrics = aggregate_metrics(run.events)
    return run


def _parent_trace(architecture: ArchitectureType, user_input: str):
    """One LangSmith parent run for the whole agent run (else a no-op context)."""
    if not get_settings().langsmith_enabled:
        return nullcontext(None)
    try:
        from langsmith import trace

        return trace(
            name=f"agent:{architecture.value}",
            run_type="chain",
            project_name=get_settings().langsmith_project,
            inputs={"input": user_input},
        )
    except Exception:  # noqa: BLE001 - tracing is best-effort
        return nullcontext(None)


def _trace_url(run_tree) -> str | None:
    """Deep-link URL for the parent trace (best-effort)."""
    if run_tree is None:
        return None
    try:
        return run_tree.get_url()
    except Exception:  # noqa: BLE001 - never fail a run over a missing link
        return None
