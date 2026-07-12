"""Tools for the Weather & Currency Assistant (this agent owns them).

- calculator: safe arithmetic via ``ast`` (no eval/exec).
- Live, key-free APIs: Open-Meteo (weather) + Frankfurter/ECB (currency).
- The ``@tool`` wrappers in ``TOOLS`` are what the LLM binds to in agent.py.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable
from typing import Any

import httpx
from langchain_core.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool


class ToolError(RuntimeError):
    """Raised when a tool cannot fulfil a request (bad args, unknown entity)."""


# --------------------------------------------------------------------------- #
# calculator (safe AST eval — used in both modes)
# --------------------------------------------------------------------------- #
_BIN: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ToolError(f"Unsupported constant: {node.value!r}")
        return float(node.value)
    if isinstance(node, ast.BinOp):
        op = type(node.op)
        if op not in _BIN:
            raise ToolError(f"Unsupported operator: {op.__name__}")
        left, right = _eval(node.left), _eval(node.right)
        if op is ast.Pow and abs(right) > 1000:
            raise ToolError("Exponent too large")
        try:
            return float(_BIN[op](left, right))
        except ZeroDivisionError as exc:
            raise ToolError("Division by zero") from exc
    if isinstance(node, ast.UnaryOp):
        uop = type(node.op)
        if uop not in _UNARY:
            raise ToolError(f"Unsupported unary operator: {uop.__name__}")
        return float(_UNARY[uop](_eval(node.operand)))
    raise ToolError(f"Unsupported expression: {type(node).__name__}")


def calculator(expression: str) -> float:
    """Evaluate a basic arithmetic expression safely."""
    if not expression or not expression.strip():
        raise ToolError("Empty expression")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"Invalid expression: {exc.msg}") from exc
    return round(_eval(tree), 6)


# --------------------------------------------------------------------------- #
# Live, key-free APIs (Open-Meteo weather, Frankfurter/ECB FX)
# --------------------------------------------------------------------------- #
_TIMEOUT = 12.0
_WEATHER_CODES = {
    0: "Clear",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Rime fog",
    51: "Light drizzle",
    53: "Drizzle",
    55: "Dense drizzle",
    61: "Light rain",
    63: "Rain",
    65: "Heavy rain",
    71: "Light snow",
    73: "Snow",
    75: "Heavy snow",
    80: "Rain showers",
    81: "Rain showers",
    82: "Violent showers",
    95: "Thunderstorm",
    96: "Thunderstorm w/ hail",
}


def _get(url: str, params: dict) -> dict:
    try:
        resp = httpx.get(url, params=params, timeout=_TIMEOUT, follow_redirects=True)
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPError as exc:
        raise ToolError(f"network error: {exc}") from exc


def real_get_weather(city: str) -> dict:
    geo = _get(
        "https://geocoding-api.open-meteo.com/v1/search",
        {"name": city, "count": 1, "language": "en", "format": "json"},
    )
    results = geo.get("results") or []
    if not results:
        raise ToolError(f"Unknown city: {city}")
    place = results[0]
    data = _get(
        "https://api.open-meteo.com/v1/forecast",
        {
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m,relative_humidity_2m,weather_code",
        },
    )
    cur = data.get("current", {})
    return {
        "city": place.get("name", city),
        "country": place.get("country", ""),
        "temp_c": cur.get("temperature_2m"),
        "humidity": cur.get("relative_humidity_2m"),
        "condition": _WEATHER_CODES.get(cur.get("weather_code"), "Unknown"),
    }


def real_convert_currency(amount: float, base_currency: str, target_currency: str) -> dict:
    base, target = base_currency.upper(), target_currency.upper()
    data = _get(
        "https://api.frankfurter.dev/v1/latest", {"amount": amount, "from": base, "to": target}
    )
    rates = data.get("rates", {})
    if target not in rates:
        raise ToolError(f"Unsupported currency pair {base}->{target}")
    return {
        "amount": amount,
        "base_currency": base,
        "target_currency": target,
        "converted": round(float(rates[target]), 2),
    }


# --------------------------------------------------------------------------- #
# LangChain tools bound to the LLM (via bind_tools in agent.py)
# --------------------------------------------------------------------------- #
@tool
def get_weather(city: str) -> dict:
    """Get the current weather for a city (real Open-Meteo data)."""
    return real_get_weather(city)


@tool
def convert_currency(amount: float, base_currency: str, target_currency: str) -> dict:
    """Convert money between currencies, e.g. 100 USD to KRW (real ECB rates)."""
    return real_convert_currency(amount, base_currency, target_currency)


@tool
def calc(expression: str) -> float:
    """Evaluate a basic arithmetic expression such as '(12 + 8) * 3'."""
    return calculator(expression)


TOOLS = [get_weather, convert_currency, calc]


def tool_schemas() -> list[dict]:
    """The exact ``tools`` array (name + description + parameter schema) the model
    receives via ``bind_tools`` — this is how the LLM learns each tool's params."""
    return [convert_to_openai_tool(t) for t in TOOLS]
