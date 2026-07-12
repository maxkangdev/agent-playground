"""Execution context passed to every agent's runner.

Holds the iteration/temperature settings and the OpenAI config each LangGraph
agent uses to build its own ``ChatOpenAI`` (bind_tools, structured output, ...).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ExecutionContext:
    max_iterations: int = 5
    temperature: float = 0.0
    should_stop: Callable[[], bool] = field(default=lambda: False)
    openai_model: str = "gpt-4o-mini"
    openai_key: str | None = None

    def chat_model(self, **kwargs: Any) -> Any:
        """Build a LangChain ChatOpenAI (raises if no key is configured)."""
        from langchain_openai import ChatOpenAI

        if not self.openai_key:
            raise RuntimeError("An OpenAI API key is required (set OPENAI_API_KEY in .env).")
        params: dict[str, Any] = {"model": self.openai_model, "api_key": self.openai_key, **kwargs}
        # Only the gpt-4 / gpt-3.5 families accept a custom temperature. Reasoning
        # models (o-series, gpt-5) reject it, so we send it only when supported and
        # otherwise fall back to the model's default — keeps any model id working.
        if self.openai_model.startswith(("gpt-4", "gpt-3.5")):
            params["temperature"] = self.temperature
        return ChatOpenAI(**params)
