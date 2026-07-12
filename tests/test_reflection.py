from __future__ import annotations

from playground.agents.reflection.agent import build_graph

from tests._helpers import dummy_ctx


def test_graph_compiles() -> None:
    app = build_graph(dummy_ctx())
    assert app is not None
    # draft -> critique -> revise loop nodes are present (LLM-as-critic, no tools)
    assert {"draft", "critique", "revise"} <= set(app.get_graph().nodes)
