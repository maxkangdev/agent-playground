"""Keep tests hermetic: clear optional API keys (loaded from a dev's .env) so
graph-compile/tool-build tests never construct Tavily/Pinecone or emit traces."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _clear_optional_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "TAVILY_API_KEY",
        "PINECONE_API_KEY",
        "PINECONE_INDEX_NAME",
        "LANGSMITH_TRACING",
        "LANGSMITH_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
