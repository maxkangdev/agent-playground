"""Configuration — everything comes from the environment / ``.env``.

``load_dotenv()`` loads ``.env`` into ``os.environ`` so libraries that read their
own env vars work automatically: OpenAI (``OPENAI_API_KEY``), Tavily
(``TAVILY_API_KEY``), Pinecone (``PINECONE_API_KEY`` / ``PINECONE_INDEX_NAME``),
and LangSmith tracing (``LANGSMITH_TRACING`` / ``LANGSMITH_API_KEY`` / ``LANGSMITH_PROJECT``).
"""

from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = "gpt-4o-mini"


class Settings:
    """Thin, read-only view over environment variables (loaded from ``.env``)."""

    @property
    def openai_api_key(self) -> str | None:
        return os.getenv("OPENAI_API_KEY")

    def key_for(self) -> str | None:
        return self.openai_api_key

    def model_for(self) -> str:
        return os.getenv("OPENAI_MODEL") or DEFAULT_MODEL

    @property
    def langsmith_enabled(self) -> bool:
        return os.getenv("LANGSMITH_TRACING", "").lower() in ("1", "true", "yes")

    @property
    def langsmith_project(self) -> str:
        return os.getenv("LANGSMITH_PROJECT", "agent-playground")


@lru_cache
def get_settings() -> Settings:
    return Settings()
