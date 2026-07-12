"""The Executor: plain Python orchestration — NOT an LLM.

Its only job is to read the Planner's ``PlanStep``s and call the matching Python
tool function. It makes no decisions, chooses no tools, and never re-plans.
"""

from __future__ import annotations

from playground.agents.plan_execute import tools
from playground.agents.plan_execute.planner import PlanStep
from playground.agents.plan_execute.state import PlanState, new_state

__all__ = ["TOOL_HANDLERS", "execute_step", "build_final_output", "new_state"]

# tool name → deterministic Python function (all share the (state) -> dict shape)
TOOL_HANDLERS = {
    "select_transport": tools.select_transport,
    "select_hotel": tools.select_hotel,
    "select_attractions": tools.select_attractions,
    "select_restaurants": tools.select_restaurants,
    "group_places_by_area": tools.group_places_by_area,
    "build_itinerary": tools.build_itinerary,
    "calculate_budget": tools.calculate_budget,
    "validate_constraints": tools.validate_constraints,
}


def execute_step(step: PlanStep, state: PlanState) -> dict:
    """Run the Python function for ``step.tool`` and record its result in state."""
    handler = TOOL_HANDLERS.get(step.tool)
    if handler is None:
        raise ValueError(f"Unknown tool: {step.tool}")

    missing = [dep for dep in step.depends_on if dep not in state["step_results"]]
    if missing:
        raise ValueError(f"Step {step.id} has unresolved dependencies: {missing}")

    result = handler(state)
    state["step_results"][step.id] = {
        "title": step.title,
        "tool": step.tool,
        "reason": step.reason,
        "result": result,
    }
    return result


def build_final_output(state: PlanState) -> dict:
    """Assemble the user-facing result from the accumulated state."""
    itinerary = state.get("itinerary", [])
    return {
        "constraints": state["constraints"],
        "trip_type": state["constraints"].get("trip_type"),
        "strategy": state.get("plan", {}).get("strategy"),
        "transport": state.get("transport"),
        "hotel": state.get("hotel"),
        "itinerary": {f"Day {d['day']}": [p["name"] for p in d["places"]] for d in itinerary},
        "attractions": [
            {"name": a["name"], "area": a.get("area", "")} for a in state.get("attractions", [])
        ],
        "restaurants": [
            {"name": r["name"], "area": r.get("area", ""), "cuisine": r.get("cuisine", "")}
            for r in state.get("restaurants", [])
        ],
        "cost": state.get("cost", {}),
        "validations": state.get("validation_checks", []),
        "violations": state.get("violations", []),
    }
