from __future__ import annotations

from playground.core.context import ExecutionContext
from playground.core.events import (
    AgentEvent,
    ArchitectureType,
    Emitter,
    EventType,
    ExecutionStatus,
    TokenUsage,
    aggregate_metrics,
)
from playground.core.runner import execute_run


def test_emitter_stamps_run_id() -> None:
    em = Emitter("run123", ArchitectureType.REACT)
    ev = em.make(EventType.run_started, "hi")
    assert ev.run_id == "run123"
    assert ev.architecture == ArchitectureType.REACT


def test_aggregate_metrics_counts() -> None:
    events = [
        AgentEvent(
            EventType.llm_completed,
            ArchitectureType.REACT,
            "a",
            tokens=TokenUsage(10, 5),
            duration_ms=100,
        ),
        AgentEvent(EventType.tool_completed, ArchitectureType.REACT, "b", duration_ms=50),
        AgentEvent(
            EventType.observation_received, ArchitectureType.REACT, "c", metadata={"iteration": 2}
        ),
    ]
    m = aggregate_metrics(events)
    assert m.llm_calls == 1
    assert m.tool_calls == 1
    assert m.iterations == 2
    assert m.tokens_available and m.tokens.total == 15
    assert m.duration_ms == 150


def test_tokens_unavailable_without_usage() -> None:
    events = [AgentEvent(EventType.llm_completed, ArchitectureType.SINGLE_LLM, "a")]
    assert aggregate_metrics(events).tokens_available is False


def test_runner_normalizes_missing_key_to_failure() -> None:
    # No key -> the real agent raises when it builds ChatOpenAI; the runner must
    # normalize that into a run_failed event rather than propagating the error.
    run = execute_run(ArchitectureType.SINGLE_LLM, "hello", ExecutionContext(openai_key=None))
    assert run.status == ExecutionStatus.FAILED
    assert run.stop_reason == "exception"
    assert run.events[0].type == EventType.run_started
