from __future__ import annotations

from playground.agents.react.agent import build_graph
from playground.agents.react.tools import build_tools, tool_schemas

from tests._helpers import dummy_ctx


def test_graph_compiles() -> None:
    app, captures = build_graph(dummy_ctx())
    assert app is not None
    assert captures == []


def test_default_tools_are_wikipedia() -> None:
    tools = build_tools(None)  # optional keys cleared by conftest -> wiki only
    names = [t.name for t in tools]
    assert "search_wikipedia" in names
    assert "get_wikipedia_page" in names
    schemas = {t["function"]["name"] for t in tool_schemas(tools)}
    assert {"search_wikipedia", "get_wikipedia_page"} <= schemas
