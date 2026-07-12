"""Deterministic Executor + Tools + Validator (the Planner is the LLM part, needs
a key). These drive hand-built plans — standing in for what the Planner would emit
for each scenario — to prove the executor runs only the planned tools and that
different plans produce different state."""

from __future__ import annotations

import pytest
from playground.agents.plan_execute.executor import build_final_output, execute_step, new_state
from playground.agents.plan_execute.planner import Constraints, ExecutionPlan, PlanStep
from pydantic import ValidationError


def _plan(*tool_names: str) -> ExecutionPlan:
    steps = [
        PlanStep(id=f"s{i}", title=t, tool=t, reason="") for i, t in enumerate(tool_names, start=1)
    ]
    return ExecutionPlan(goal="g", strategy="s", steps=steps)


def _run(constraints: dict, plan: ExecutionPlan) -> dict:
    state = new_state("req", constraints, plan.model_dump())
    for step in plan.steps:
        execute_step(step, state)
    return state


SIGHT = Constraints(
    trip_type="sightseeing", nights=3, days=4, budget_krw=1_000_000, max_attractions_per_day=3
).model_dump()
FOOD = Constraints(
    trip_type="food",
    nights=2,
    days=3,
    budget_krw=1_000_000,
    max_attractions_per_day=3,
    preferences=["sushi", "ramen"],
    wants_attractions=False,
    wants_restaurants=True,
    preferred_area="Shibuya",
).model_dump()
BIZ = Constraints(
    trip_type="business",
    nights=2,
    days=3,
    budget_krw=1_500_000,
    max_attractions_per_day=2,
    wants_attractions=False,
    meeting_location="Shinjuku",
    available_time="evenings",
).model_dump()


def test_executor_runs_only_planned_tools() -> None:
    # Sightseeing plan includes attractions; food plan does NOT.
    sight = _run(
        SIGHT,
        _plan("select_transport", "select_hotel", "select_attractions", "build_itinerary"),
    )
    food = _run(FOOD, _plan("select_transport", "select_restaurants", "build_itinerary"))

    assert sight["attractions"] and not sight["restaurants"]
    assert food["restaurants"] and not food["attractions"]
    # Only the planned tools left a mark in step_results.
    assert "select_attractions" not in {r["tool"] for r in food["step_results"].values()}


def test_business_hotel_matches_meeting_location() -> None:
    state = _run(BIZ, _plan("select_hotel"))
    assert state["hotel"]["area"] == "Shinjuku"


def test_validation_flags_budget_exceeded() -> None:
    tight = {**SIGHT, "budget_krw": 100_000}
    state = _run(
        tight,
        _plan(
            "select_transport",
            "select_hotel",
            "select_attractions",
            "build_itinerary",
            "calculate_budget",
            "validate_constraints",
        ),
    )
    types = {v["type"] for v in state["violations"]}
    assert "budget_exceeded" in types


def test_validation_flags_unwanted_attractions() -> None:
    # wants_attractions is False, but the plan selected attractions anyway.
    state = _run(
        FOOD,
        _plan("select_attractions", "build_itinerary", "calculate_budget", "validate_constraints"),
    )
    types = {v["type"] for v in state["violations"]}
    assert "unwanted_attractions" in types


def test_happy_path_passes_validation() -> None:
    state = _run(
        SIGHT,
        _plan(
            "select_transport",
            "select_hotel",
            "select_attractions",
            "build_itinerary",
            "calculate_budget",
            "validate_constraints",
        ),
    )
    assert state["violations"] == []
    out = build_final_output(state)
    assert out["itinerary"] and out["cost"]["total_krw"] > 0
    assert all(len(p) <= SIGHT["max_attractions_per_day"] for p in out["itinerary"].values())


def test_execute_step_rejects_missing_dependency() -> None:
    state = new_state("req", SIGHT, {})
    step = PlanStep(
        id="s1", title="itinerary", tool="build_itinerary", reason="", depends_on=["nope"]
    )
    with pytest.raises(ValueError, match="unresolved dependencies"):
        execute_step(step, state)


def test_planstep_rejects_unknown_tool() -> None:
    with pytest.raises(ValidationError):
        PlanStep(id="s1", title="x", tool="teleport", reason="")
