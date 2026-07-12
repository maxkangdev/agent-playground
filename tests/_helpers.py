from __future__ import annotations

from playground.core.context import ExecutionContext
from playground.core.events import AgentEvent, EventType


def dummy_ctx(**kwargs) -> ExecutionContext:
    """A context with a fake key — enough to build/compile graphs offline
    (ChatOpenAI construction and bind_tools do no network until invoked)."""
    kwargs.setdefault("openai_key", "sk-test-000")
    return ExecutionContext(**kwargs)


def of(events: list[AgentEvent], type_: EventType) -> list[AgentEvent]:
    return [e for e in events if e.type == type_]


def has_stop_reason(events: list[AgentEvent], reason: str) -> bool:
    return any(e.metadata.get("stop_reason") == reason for e in events)
