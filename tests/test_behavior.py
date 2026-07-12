"""End-to-end behavior tests through the real ``execute_run``, offline.

Uses FakeContext (canned structured outputs) so structured-output architectures
run their full control flow with no API calls. Protects: terminal state, event
ordering, and the runner's error-to-event conversion.
"""

from __future__ import annotations

import pytest
from playground.agents.plan_execute.planner import (
    AVAILABLE_TOOLS,
    Constraints,
    ExecutionPlan,
    PlanStep,
)
from playground.agents.reflexion.agent import AnswerQuestion, Reflection, ReviseAnswer
from playground.agents.single_llm.agent import ReviewAnalysis
from playground.core.context import ExecutionContext
from playground.core.events import ArchitectureType, EventType, ExecutionStatus
from playground.core.runner import execute_run

from tests._fakes import FakeContext

_TERMINAL = {EventType.run_completed, EventType.run_failed, EventType.run_stopped}


def _assert_valid_stream(run) -> None:
    assert run.events, "no events emitted"
    assert run.events[0].type == EventType.run_started
    terminals = [e for e in run.events if e.type in _TERMINAL]
    assert len(terminals) == 1, "exactly one terminal event expected"
    assert run.events[-1].type in _TERMINAL, "stream must end on a terminal event"


def test_single_llm_stream_and_terminal() -> None:
    analysis = ReviewAnalysis(
        sentiment="positive", summary="s", positive_aspects=["배송"], negative_aspects=[]
    )
    run = execute_run(
        ArchitectureType.SINGLE_LLM, "좋아요", FakeContext({ReviewAnalysis: analysis})
    )
    _assert_valid_stream(run)
    assert run.status == ExecutionStatus.COMPLETED
    assert run.metrics.llm_calls == 1 and run.metrics.tool_calls == 0


def _plan(*tools: str) -> ExecutionPlan:
    steps = [PlanStep(id=t, title=t, tool=t, reason="x") for t in tools]
    return ExecutionPlan(goal="g", strategy="s", steps=steps)


def test_plan_execute_stream_and_registered_tools() -> None:
    plan = _plan(
        "select_transport",
        "select_hotel",
        "select_attractions",
        "build_itinerary",
        "calculate_budget",
        "validate_constraints",
    )
    ctx = FakeContext({Constraints: Constraints(), ExecutionPlan: plan})
    run = execute_run(ArchitectureType.PLAN_EXECUTE, "도쿄 여행", ctx)
    _assert_valid_stream(run)
    assert any(e.type == EventType.plan_created for e in run.events)
    assert any(e.type == EventType.validation_completed for e in run.events)
    # Planner may only use registered tools.
    for step in plan.steps:
        assert step.tool in AVAILABLE_TOOLS


def test_reflexion_uses_feedback_and_converges(monkeypatch) -> None:
    monkeypatch.setattr(
        "playground.agents.reflexion.agent.web_search",
        lambda queries, **_: [
            {"query": q, "results": [{"title": "T", "url": "https://a.com", "content": "c"}]}
            for q in queries
        ],
    )
    actor = AnswerQuestion(
        answer="draft", reflection=Reflection(missing="depth", superfluous=""), search_queries=["q"]
    )
    revised = ReviseAnswer(
        answer="grounded [1]",
        reflection=Reflection(missing="", superfluous=""),  # signals done
        search_queries=[],
        references=["https://a.com"],
    )
    ctx = FakeContext({AnswerQuestion: actor, ReviseAnswer: revised}, max_iterations=5)
    run = execute_run(ArchitectureType.REFLEXION, "질문?", ctx)
    _assert_valid_stream(run)
    # A later revision actually incorporated the search feedback (converged early).
    assert any(e.type == EventType.revision_created for e in run.events)
    assert run.result["answer"] == "grounded [1]"
    assert run.stop_reason == "converged"


def test_runner_converts_missing_key_to_failed_event() -> None:
    # Real context, no key -> chat_model() raises -> runner emits run_failed (no traceback leak).
    run = execute_run(ArchitectureType.SINGLE_LLM, "x", ExecutionContext(openai_key=None))
    _assert_valid_stream(run)
    assert run.status == ExecutionStatus.FAILED
    assert run.stop_reason == "exception"
    assert "OpenAI API key" in (run.error or "")


@pytest.mark.parametrize("arch", [a.value for a in ArchitectureType])
def test_every_architecture_is_registered(arch: str) -> None:
    from playground.core.registry import get_spec

    spec = get_spec(ArchitectureType(arch))
    assert spec.examples and spec.run is not None
