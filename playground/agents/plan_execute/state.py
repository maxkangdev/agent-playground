"""The shared state every travel tool reads from and writes to.

A ``TypedDict`` (``total=False`` — tools fill it in progressively) so the 11 fields
are documented in ONE place instead of being discoverable only by reading every
tool. Kept plain-dict-compatible so tools stay simple ``state[...]`` accessors.
"""

from __future__ import annotations

from typing import Any, TypedDict


class PlanState(TypedDict, total=False):
    user_request: str
    constraints: dict[str, Any]  # the extracted Constraints, as a dict
    plan: dict[str, Any]  # the ExecutionPlan, as a dict
    step_results: dict[str, dict]  # step id -> {title, tool, reason, result}
    transport: dict[str, Any] | None
    hotel: dict[str, Any] | None
    attractions: list[dict[str, Any]]
    restaurants: list[dict[str, Any]]
    selected_places: list[dict[str, Any]]  # attractions and/or restaurants to schedule
    grouped_places: dict[str, list[dict[str, Any]]]  # area -> places
    itinerary: list[dict[str, Any]]  # [{day, places: [...]}]
    cost: dict[str, int]
    validation_checks: list[dict[str, Any]]
    violations: list[dict[str, Any]]


def new_state(user_input: str, constraints: dict, plan: dict) -> PlanState:
    """A fresh state seeded with the request, constraints, and plan."""
    return {
        "user_request": user_input,
        "constraints": constraints,
        "plan": plan,
        "step_results": {},
        "transport": None,
        "hotel": None,
        "attractions": [],
        "restaurants": [],
        "selected_places": [],
        "grouped_places": {},
        "itinerary": [],
        "cost": {},
        "violations": [],
    }
