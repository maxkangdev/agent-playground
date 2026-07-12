from __future__ import annotations

import pytest
from playground.agents.tool_calling.tools import ToolError, calculator, tool_schemas


@pytest.mark.parametrize("expr,expected", [("2+2", 4), ("(12+8)*3", 60), ("2**10", 1024)])
def test_calculator_ok(expr: str, expected: float) -> None:
    assert calculator(expr) == expected


def test_calculator_rejects_unsafe() -> None:
    for expr in ["__import__('os')", "abs(-1)", "1/0"]:
        with pytest.raises(ToolError):
            calculator(expr)


def test_tool_schemas_expose_params() -> None:
    schemas = {t["function"]["name"]: t["function"] for t in tool_schemas()}
    assert set(schemas) == {"get_weather", "convert_currency", "calc"}
    assert "city" in schemas["get_weather"]["parameters"]["properties"]
    assert set(schemas["convert_currency"]["parameters"]["properties"]) == {
        "amount",
        "base_currency",
        "target_currency",
    }
