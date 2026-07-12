from __future__ import annotations

from playground.agents.reflexion.agent import (
    AnswerQuestion,
    Reflection,
    ReviseAnswer,
    run,
)
from playground.agents.reflexion.tools import web_search
from playground.core.events import ArchitectureType, Emitter, EventType


def test_models_validate() -> None:
    ans = AnswerQuestion(
        answer="a", reflection=Reflection(missing="m", superfluous="s"), search_queries=["q"]
    )
    assert ans.search_queries == ["q"]
    rev = ReviseAnswer(
        answer="a",
        reflection=Reflection(missing="", superfluous=""),
        search_queries=[],
        references=["https://x"],
    )
    assert rev.references == ["https://x"]  # revisor adds citations


def test_web_search_degrades_without_key() -> None:
    # conftest clears TAVILY_API_KEY -> degraded (empty) results, same shape.
    out = web_search(["q1", "q2"])
    assert [s["query"] for s in out] == ["q1", "q2"]
    assert all(s["results"] == [] for s in out)


class _FakeStructured:
    def __init__(self, obj):
        self._obj = obj

    def invoke(self, _messages):
        return self._obj


class _FakeChat:
    def __init__(self, mapping):
        self._mapping = mapping

    def with_structured_output(self, model):
        return _FakeStructured(self._mapping[model])


class _FakeCtx:
    max_iterations = 2

    def __init__(self, mapping):
        self._mapping = mapping

    def chat_model(self, **_kwargs):
        return _FakeChat(self._mapping)


def test_run_actor_then_search_then_revise(monkeypatch) -> None:
    ans = AnswerQuestion(
        answer="draft answer",
        reflection=Reflection(missing="depth", superfluous="fluff"),
        search_queries=["q1"],
    )
    rev = ReviseAnswer(
        answer="revised answer [1]",
        reflection=Reflection(missing="", superfluous=""),
        search_queries=[],
        references=["https://a.com"],
    )
    ctx = _FakeCtx({AnswerQuestion: ans, ReviseAnswer: rev})
    # Patch the tool so no network is needed.
    monkeypatch.setattr(
        "playground.agents.reflexion.agent.web_search",
        lambda queries, **_: [
            {"query": q, "results": [{"title": "T", "url": "https://a.com", "content": "c"}]}
            for q in queries
        ],
    )

    events = list(run("What is X?", ctx, Emitter("t", ArchitectureType.REFLEXION)))
    types = [e.type for e in events]
    assert EventType.tool_completed in types  # search happened between actor and revisor
    assert EventType.revision_created in types
    final = next(e for e in events if e.type == EventType.run_completed)
    assert final.output["answer"] == "revised answer [1]"
    assert final.output["references"] == ["https://a.com"]


def test_planstep_run_is_registered() -> None:
    from playground.core.registry import all_specs

    assert ArchitectureType.REFLEXION in {s.type for s in all_specs()}
