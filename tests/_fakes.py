"""Offline fakes: a drop-in ExecutionContext whose ``chat_model()`` returns canned
structured outputs, so agents that use ``with_structured_output`` can run through
the real ``execute_run`` with no network / no API key."""

from __future__ import annotations

from typing import Any


class _FakeStructured:
    def __init__(self, obj: Any) -> None:
        self._obj = obj

    def invoke(self, _messages: Any) -> Any:
        return self._obj


class _FakeChat:
    def __init__(self, by_model: dict[type, Any]) -> None:
        self._by_model = by_model

    def with_structured_output(self, model: type) -> _FakeStructured:
        if model not in self._by_model:
            raise KeyError(f"FakeContext has no canned output for {model.__name__}")
        return _FakeStructured(self._by_model[model])


class FakeContext:
    """Duck-typed ExecutionContext for structured-output agents (no LLM calls)."""

    def __init__(self, by_model: dict[type, Any], *, max_iterations: int = 5) -> None:
        self._by_model = by_model
        self.max_iterations = max_iterations
        self.temperature = 0.0
        self.openai_model = "fake"
        self.openai_key = "sk-fake"

    def chat_model(self, **_kwargs: Any) -> _FakeChat:
        return _FakeChat(self._by_model)
