"""Plan & Execute agent metadata."""

from __future__ import annotations

from playground.agents.plan_execute.agent import run
from playground.agents.plan_execute.prompts import (
    CONSTRAINT_SYSTEM,
    PLANNER_SYSTEM,
    REPLANNER_SYSTEM,
)
from playground.core.events import ArchitectureType
from playground.core.registry import ArchitectureSpec, Example, register

SPEC = register(
    ArchitectureSpec(
        type=ArchitectureType.PLAN_EXECUTE,
        title="Plan & Execute",
        agent_name="Travel Plan-and-Execute Agent",
        icon=":material/checklist:",
        definition="A planner decides the steps for each request; an executor runs them.",
        description=(
            "Two separate LLM calls plus a plain-Python executor. The **Constraint Extractor** "
            "structures the request; the **Dynamic Planner** decides which tools to run and in "
            "what order (no hardcoded plan — different requests get different plans); the "
            "**Executor** calls the matching Python tool for each step; a **Validator** step "
            "checks the constraints; and a **Replanner** adds repair steps once if validation "
            "fails. Selection stays dataset-driven (no free flights/hotels API)."
        ),
        best_for="Requests whose required steps vary and must satisfy explicit constraints.",
        avoid_when="A single step or a fixed workflow would suffice.",
        pattern="Extract → Plan → Execute → Validate → (Replan) → Done",
        use_case="Turn a free-form trip request into a request-specific, validated plan.",
        decision_pattern="Extract → Plan → Execute → Validate → Replan",
        tools=(
            "select_transport",
            "select_hotel",
            "select_attractions",
            "select_restaurants",
            "build_itinerary",
            "calculate_budget",
            "validate_constraints",
        ),
        run=run,
        iterative=True,
        supports_max_iterations=False,
        prompts=(
            ("Constraint Extractor (system)", CONSTRAINT_SYSTEM),
            ("Dynamic Planner (system)", PLANNER_SYSTEM),
            ("Replanner (system)", REPLANNER_SYSTEM),
        ),
        examples=(
            Example(
                "관광 여행",
                "도쿄 3박 4일 여행을 계획해줘. 예산은 100만 원이고 하루 관광지는 최대 3곳이야. "
                "숙소와 항공편을 포함해줘.",
            ),
            Example(
                "맛집 여행",
                "도쿄에서 2박 3일 맛집 여행을 계획해줘. 스시와 라멘을 좋아하고 관광지는 필요 없어. "
                "지역 간 이동을 최소화해줘.",
            ),
            Example(
                "출장 여행",
                "도쿄 출장을 계획해줘. 신주쿠에서 오전 10시에 회의가 있어. "
                "회의 장소 근처 숙소와 저녁 시간 일정만 추천해줘.",
            ),
        ),
    )
)
