"""Shared execution-event model used by every architecture.

Executors are pure Python: they emit a stream of :class:`AgentEvent` objects and
never import Streamlit. UI renderers consume these events, so the execution logic
stays completely decoupled from the presentation layer.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class ArchitectureType(StrEnum):
    SINGLE_LLM = "single_llm"
    TOOL_CALLING = "tool_calling"
    REACT = "react"
    PLAN_EXECUTE = "plan_execute"
    REFLECTION = "reflection"
    REFLEXION = "reflexion"


class ExecutionStatus(StrEnum):
    IDLE = "idle"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    STOPPED = "stopped"


class EventType(StrEnum):
    run_started = "run_started"
    llm_started = "llm_started"
    llm_completed = "llm_completed"
    tool_requested = "tool_requested"
    tool_started = "tool_started"
    tool_completed = "tool_completed"
    observation_received = "observation_received"
    plan_created = "plan_created"
    step_started = "step_started"
    step_completed = "step_completed"
    validation_completed = "validation_completed"
    replan_created = "replan_created"
    reflection_created = "reflection_created"
    revision_created = "revision_created"
    run_completed = "run_completed"
    run_stopped = "run_stopped"
    run_failed = "run_failed"


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
        )


@dataclass
class AgentEvent:
    """One normalized step in an execution. Never contains hidden chain-of-thought."""

    type: EventType
    architecture: ArchitectureType
    title: str
    summary: str = ""
    status: ExecutionStatus = ExecutionStatus.COMPLETED
    duration_ms: float | None = None
    input: dict[str, Any] = field(default_factory=dict)
    output: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    tokens: TokenUsage | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    run_id: str = ""
    created_at: float = field(default_factory=time.time)


@dataclass
class AgentMetrics:
    duration_ms: float = 0.0
    llm_calls: int = 0
    tool_calls: int = 0
    iterations: int = 0
    tokens: TokenUsage = field(default_factory=TokenUsage)
    tokens_available: bool = False


def aggregate_metrics(events: list[AgentEvent]) -> AgentMetrics:
    """Compute run metrics from the event stream."""
    metrics = AgentMetrics()
    total_tokens = TokenUsage()
    any_tokens = False
    for event in events:
        if event.type == EventType.llm_completed:
            metrics.llm_calls += 1
        if event.type == EventType.tool_completed:
            metrics.tool_calls += 1
        if event.type in (EventType.observation_received, EventType.step_completed):
            metrics.iterations = max(metrics.iterations, event.metadata.get("iteration", 0))
        if event.type == EventType.revision_created:
            metrics.iterations = max(metrics.iterations, event.metadata.get("revision", 0))
        if event.tokens is not None:
            total_tokens = total_tokens + event.tokens
            any_tokens = True
    metrics.tokens = total_tokens
    metrics.tokens_available = any_tokens
    if events:
        metrics.duration_ms = sum(e.duration_ms or 0 for e in events)
    return metrics


class Emitter:
    """Stamps events with a run id and measures durations for one run."""

    def __init__(self, run_id: str, architecture: ArchitectureType) -> None:
        self.run_id = run_id
        self.architecture = architecture

    def make(
        self,
        type: EventType,
        title: str,
        *,
        summary: str = "",
        status: ExecutionStatus = ExecutionStatus.COMPLETED,
        duration_ms: float | None = None,
        input: dict[str, Any] | None = None,
        output: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        tokens: TokenUsage | None = None,
    ) -> AgentEvent:
        return AgentEvent(
            type=type,
            architecture=self.architecture,
            title=title,
            summary=summary,
            status=status,
            duration_ms=duration_ms,
            input=input or {},
            output=output or {},
            metadata=metadata or {},
            tokens=tokens,
            run_id=self.run_id,
        )

    # --- Semantic helpers -------------------------------------------------- #
    # Thin wrappers over make() so executors read as a story instead of a wall
    # of EventType constants. Each returns an AgentEvent the executor yields.

    def run_started(self, agent: str, **payload: Any) -> AgentEvent:
        return self.make(EventType.run_started, "Run started", summary=agent, input=payload)

    def llm_start(
        self, title: str, *, input: dict[str, Any] | None = None, **metadata: Any
    ) -> AgentEvent:
        return self.make(EventType.llm_started, title, input=input, metadata=metadata)

    def llm_end(
        self,
        title: str,
        *,
        summary: str = "",
        input: dict[str, Any] | None = None,
        output: dict[str, Any] | None = None,
        tokens: TokenUsage | None = None,
        duration_ms: float | None = None,
        **metadata: Any,
    ) -> AgentEvent:
        return self.make(
            EventType.llm_completed,
            title,
            summary=summary,
            input=input,
            output=output,
            tokens=tokens,
            duration_ms=duration_ms,
            metadata=metadata,
        )

    def tool_requested(self, name: str, args: dict[str, Any], **metadata: Any) -> AgentEvent:
        return self.make(
            EventType.tool_requested,
            f"Tool requested: {name}",
            summary=f"arguments: {args}",
            input={"tool": name, "arguments": args},
            metadata=metadata,
        )

    def tool_start(self, title: str, *, input: dict[str, Any] | None = None, **metadata: Any):
        return self.make(EventType.tool_started, title, input=input, metadata=metadata)

    def tool_end(
        self,
        title: str,
        *,
        ok: bool = True,
        summary: str = "",
        output: dict[str, Any] | None = None,
        duration_ms: float | None = None,
        **metadata: Any,
    ) -> AgentEvent:
        return self.make(
            EventType.tool_completed,
            title,
            summary=summary,
            status=ExecutionStatus.COMPLETED if ok else ExecutionStatus.FAILED,
            output=output,
            duration_ms=duration_ms,
            metadata=metadata,
        )

    def observe(
        self,
        title: str,
        summary: str,
        *,
        ok: bool = True,
        output: dict[str, Any] | None = None,
        **metadata: Any,
    ) -> AgentEvent:
        return self.make(
            EventType.observation_received,
            title,
            summary=summary,
            status=ExecutionStatus.COMPLETED if ok else ExecutionStatus.FAILED,
            output=output,
            metadata=metadata,
        )

    def plan(self, title: str, *, plan: list[dict[str, Any]], summary: str = "") -> AgentEvent:
        return self.make(EventType.plan_created, title, summary=summary, output={"plan": plan})

    def step_start(
        self, title: str, *, step_id: str, input: dict[str, Any] | None = None
    ) -> AgentEvent:
        return self.make(EventType.step_started, title, input=input, metadata={"step_id": step_id})

    def step_end(
        self, title: str, *, step_id: str, summary: str = "", output: dict[str, Any] | None = None
    ) -> AgentEvent:
        return self.make(
            EventType.step_completed,
            title,
            summary=summary,
            output=output,
            metadata={"step_id": step_id},
        )

    def validation(
        self, title: str, *, ok: bool, summary: str = "", output: dict[str, Any] | None = None
    ) -> AgentEvent:
        return self.make(
            EventType.validation_completed,
            title,
            summary=summary,
            status=ExecutionStatus.COMPLETED if ok else ExecutionStatus.FAILED,
            output=output,
        )

    def replan(self, title: str, *, summary: str = "", output: dict[str, Any] | None = None):
        return self.make(EventType.replan_created, title, summary=summary, output=output)

    def reflection(
        self,
        title: str,
        *,
        summary: str = "",
        input: dict[str, Any] | None = None,
        output: dict[str, Any] | None = None,
        **metadata: Any,
    ) -> AgentEvent:
        return self.make(
            EventType.reflection_created,
            title,
            summary=summary,
            input=input,
            output=output,
            metadata=metadata,
        )

    def revision(
        self,
        title: str,
        *,
        summary: str = "",
        input: dict[str, Any] | None = None,
        output: dict[str, Any] | None = None,
        **metadata: Any,
    ) -> AgentEvent:
        return self.make(
            EventType.revision_created,
            title,
            summary=summary,
            input=input,
            output=output,
            metadata=metadata,
        )

    def completed(
        self,
        title: str,
        *,
        output: dict[str, Any] | None = None,
        stop_reason: str = "completed",
        status: ExecutionStatus = ExecutionStatus.COMPLETED,
        **metadata: Any,
    ) -> AgentEvent:
        return self.make(
            EventType.run_completed,
            title,
            status=status,
            output=output,
            metadata={"stop_reason": stop_reason, **metadata},
        )

    def stopped(self, title: str, *, stop_reason: str, summary: str = "", **metadata: Any):
        return self.make(
            EventType.run_stopped,
            title,
            summary=summary,
            status=ExecutionStatus.STOPPED,
            metadata={"stop_reason": stop_reason, **metadata},
        )

    def failed(
        self,
        title: str,
        *,
        summary: str = "",
        stop_reason: str = "",
        output: dict[str, Any] | None = None,
    ) -> AgentEvent:
        return self.make(
            EventType.run_failed,
            title,
            summary=summary,
            status=ExecutionStatus.FAILED,
            output=output,
            metadata={"stop_reason": stop_reason},
        )
