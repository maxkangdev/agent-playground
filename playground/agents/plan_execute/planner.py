"""The LLM layer: Constraint Extractor, Dynamic Planner, and Replanner.

Three *separate* structured-output LLM calls. None of them solve the trip — the
extractor structures the request, the planner decides which tools run and in what
order, and the replanner (only on validation failure) adds repair steps. The
deterministic work happens in ``tools.py`` and is orchestrated by ``executor.py``.
"""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from playground.agents.plan_execute.prompts import (
    CONSTRAINT_SYSTEM,
    PLANNER_SYSTEM,
    REPLANNER_SYSTEM,
)
from playground.agents.plan_execute.state import PlanState
from playground.core.context import ExecutionContext

# Tool names the Planner may use. The Literal below is derived from these keys, so
# the model literally cannot invent a tool that isn't registered here.
AVAILABLE_TOOLS: dict[str, dict] = {
    "select_transport": {
        "description": "Select transport/flight options from the local dataset.",
        "requires": ["constraints"],
    },
    "select_hotel": {
        "description": "Select a hotel based on area, budget, and trip purpose.",
        "requires": ["constraints"],
    },
    "select_attractions": {
        "description": "Select attractions based on preferences and trip duration.",
        "requires": ["constraints"],
    },
    "select_restaurants": {
        "description": "Select restaurants based on food preferences and area.",
        "requires": ["constraints"],
    },
    "group_places_by_area": {
        "description": "Group selected places by geographic area (minimize travel).",
        "requires": ["selected_places"],
    },
    "build_itinerary": {
        "description": "Build a day-by-day itinerary from selected places.",
        "requires": ["selected_places"],
    },
    "calculate_budget": {
        "description": "Calculate total cost from transport, hotel, food, and activities.",
        "requires": ["constraints"],
    },
    "validate_constraints": {
        "description": "Validate the result against the user's constraints.",
        "requires": ["constraints", "itinerary", "cost"],
    },
}

ToolName = Literal[
    "select_transport",
    "select_hotel",
    "select_attractions",
    "select_restaurants",
    "group_places_by_area",
    "build_itinerary",
    "calculate_budget",
    "validate_constraints",
]


class Constraints(BaseModel):
    """Structured trip constraints (the Constraint Extractor's only output)."""

    destination: str = Field(default="도쿄", description="Destination city.")
    nights: int = Field(default=3, description="Number of nights.")
    days: int = Field(default=4, description="Number of days.")
    budget_krw: int = Field(default=1_000_000, description="Total budget in KRW.")
    max_attractions_per_day: int = Field(default=3, description="Max places visited per day.")

    trip_type: Literal["general", "sightseeing", "food", "business", "relaxation"] = "general"
    preferences: list[str] = Field(default_factory=list, description="e.g. sushi, ramen, temples.")

    needs_transport: bool = True
    needs_hotel: bool = True
    wants_attractions: bool = True
    wants_restaurants: bool = False

    preferred_area: str | None = Field(default=None, description="Preferred neighborhood.")
    meeting_location: str | None = Field(default=None, description="Business meeting area, if any.")
    available_time: str | None = Field(default=None, description="e.g. 'evenings only'.")


class PlanStep(BaseModel):
    """One executable step the Planner decides to run."""

    id: str
    title: str
    tool: ToolName
    reason: str = Field(description="Why this step is needed for THIS request.")
    depends_on: list[str] = Field(default_factory=list, description="ids of earlier steps needed.")


class ExecutionPlan(BaseModel):
    """The Planner's structured output — a strategy plus an ordered list of steps."""

    goal: str
    strategy: str
    steps: list[PlanStep]


class ReplanDecision(BaseModel):
    """The Replanner's structured output — repair steps for a validation failure."""

    should_replan: bool
    reason: str
    added_steps: list[PlanStep] = Field(default_factory=list)


def _tool_registry_text() -> str:
    return "\n".join(
        f"- {name}: {meta['description']} (requires: {', '.join(meta['requires'])})"
        for name, meta in AVAILABLE_TOOLS.items()
    )


def constraint_user_message(user_input: str) -> str:
    return f"Request:\n{user_input}"


def planner_user_message(user_input: str, constraints: Constraints) -> str:
    return (
        f"User request:\n{user_input}\n\n"
        f"Extracted constraints:\n{constraints.model_dump_json(indent=2)}\n\n"
        f"Available tools:\n{_tool_registry_text()}\n\n"
        "Create the execution plan."
    )


def replanner_user_message(
    user_input: str, constraints: Constraints, plan: ExecutionPlan, state: PlanState
) -> str:
    done = ", ".join(f"{r['tool']}({sid})" for sid, r in state.get("step_results", {}).items())
    violations = "\n".join(f"- {v['type']}: {v['message']}" for v in state.get("violations", []))
    return (
        f"User request:\n{user_input}\n\n"
        f"Constraints:\n{constraints.model_dump_json(indent=2)}\n\n"
        f"Original plan:\n{plan.model_dump_json(indent=2)}\n\n"
        f"Completed steps: {done}\n\n"
        f"Validation violations:\n{violations}\n\n"
        f"Available tools:\n{_tool_registry_text()}\n\n"
        "Decide whether to replan and which steps to add."
    )


def extract_constraints(user_input: str, ctx: ExecutionContext) -> Constraints:
    """LLM call #1 — structure the request. Does NOT plan."""
    llm = ctx.chat_model().with_structured_output(Constraints)
    return llm.invoke(
        [SystemMessage(CONSTRAINT_SYSTEM), HumanMessage(constraint_user_message(user_input))]
    )


def create_plan(user_input: str, constraints: Constraints, ctx: ExecutionContext) -> ExecutionPlan:
    """LLM call #2 — decide the tools + order. Does NOT solve the trip."""
    llm = ctx.chat_model().with_structured_output(ExecutionPlan)
    return llm.invoke(
        [SystemMessage(PLANNER_SYSTEM), HumanMessage(planner_user_message(user_input, constraints))]
    )


def create_repair_plan(
    user_input: str,
    constraints: Constraints,
    plan: ExecutionPlan,
    state: PlanState,
    ctx: ExecutionContext,
) -> ReplanDecision:
    """LLM call #3 (only on validation failure) — repair steps for the violation."""
    llm = ctx.chat_model().with_structured_output(ReplanDecision)
    return llm.invoke(
        [
            SystemMessage(REPLANNER_SYSTEM),
            HumanMessage(replanner_user_message(user_input, constraints, plan, state)),
        ]
    )
