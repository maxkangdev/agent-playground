from __future__ import annotations

from playground.agents.tool_calling.agent import build_graph
from playground.agents.tool_calling.tools import TOOLS

from tests._helpers import dummy_ctx


def test_graph_compiles_and_starts_empty() -> None:
    app, captures = build_graph(dummy_ctx())
    assert app is not None
    assert captures == []


def test_bound_tools() -> None:
    assert [t.name for t in TOOLS] == ["get_weather", "convert_currency", "calc"]
