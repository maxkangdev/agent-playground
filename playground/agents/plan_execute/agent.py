"""Travel Plan-and-Execute agent — a real Planner/Executor separation.

Flow: Constraint Extractor (LLM) → Dynamic Planner (LLM) → Python Executor →
deterministic Tools → Validator (a tool step) → optional Replanner (LLM, once).

The plan is NOT a hardcoded constant — the Planner decides which tools run and in
what order based on the user's request, so different requests produce different
plans. The Executor only orchestrates; it makes no decisions.
"""

from __future__ import annotations

from collections.abc import Iterator

from playground.agents.plan_execute.executor import (
    build_final_output,
    execute_step,
    new_state,
)
from playground.agents.plan_execute.planner import (
    Constraints,
    ExecutionPlan,
    PlanStep,
    constraint_user_message,
    create_plan,
    create_repair_plan,
    extract_constraints,
    planner_user_message,
)
from playground.agents.plan_execute.prompts import CONSTRAINT_SYSTEM, PLANNER_SYSTEM
from playground.agents.plan_execute.state import PlanState
from playground.core.context import ExecutionContext
from playground.core.events import AgentEvent, Emitter

MAX_REPLANS = 1


def _run_steps(
    steps: list[PlanStep], state: PlanState, em: Emitter, *, label: str
) -> Iterator[AgentEvent]:
    """Execute a list of planned steps in order, emitting step + validation events."""
    for step in steps:
        yield em.step_start(
            f"{label}: {step.title}",
            step_id=step.id,
            input={"tool": step.tool, "reason": step.reason, "depends_on": step.depends_on},
        )
        result = execute_step(step, state)
        yield em.step_end(
            f"완료: {step.title}",
            step_id=step.id,
            summary=str(result)[:200],
            output={"tool": step.tool, "result": result},
        )
        if step.tool == "validate_constraints":
            passed = result["passed"]
            issues = "; ".join(v["message"] for v in result["violations"])
            yield em.validation(
                "제약 조건 검증 " + ("통과" if passed else "실패"),
                ok=passed,
                summary=issues or "모든 제약을 만족합니다.",
                output={"checks": result["checks"], "violations": result["violations"]},
            )


def run(user_input: str, ctx: ExecutionContext, em: Emitter) -> Iterator[AgentEvent]:
    yield em.run_started("Travel Plan-and-Execute Agent", request=user_input)

    # 1. Constraint extraction (LLM call #1 — structure only, no planning).
    c_input = {"system": CONSTRAINT_SYSTEM, "user": constraint_user_message(user_input)}
    yield em.llm_start("제약 조건 추출 (Constraint Extractor)", input=c_input)
    constraints: Constraints = extract_constraints(user_input, ctx)
    cdata = constraints.model_dump()
    yield em.llm_end(
        "제약 조건 파악 완료",
        summary=f"{constraints.trip_type} · {constraints.days}일 · 예산 {constraints.budget_krw:,}",
        input=c_input,
        output={"raw": cdata},
    )

    # 2. Dynamic planning (LLM call #2 — decide tools + order for THIS request).
    p_input = {"system": PLANNER_SYSTEM, "user": planner_user_message(user_input, constraints)}
    yield em.llm_start("실행 계획 생성 (Dynamic Planner)", input=p_input)
    plan: ExecutionPlan = create_plan(user_input, constraints, ctx)
    yield em.llm_end(
        "계획 생성 완료",
        summary=plan.strategy,
        input=p_input,
        output={"raw": plan.model_dump()},
    )
    yield em.plan(
        "Planner created a dynamic execution plan",
        summary=plan.strategy,
        plan=[
            {
                "id": s.id,
                "title": s.title,
                "tool": s.tool,
                "reason": s.reason,
                "depends_on": s.depends_on,
                "status": "pending",
            }
            for s in plan.steps
        ],
    )

    # 3. Execute the dynamic plan (Python Executor + deterministic tools).
    state = new_state(user_input, cdata, plan.model_dump())
    yield from _run_steps(plan.steps, state, em, label="실행")

    # 4. Replan once if validation failed (LLM call #3, only on failure).
    if state.get("violations"):
        decision = create_repair_plan(user_input, constraints, plan, state, ctx)
        if decision.should_replan and decision.added_steps:
            yield em.replan(
                "Planner created a repair plan",
                summary=decision.reason,
                output={"added_steps": [s.model_dump() for s in decision.added_steps]},
            )
            yield from _run_steps(decision.added_steps, state, em, label="재실행")

    # 5. Final output.
    output = build_final_output(state)
    if not state.get("violations"):
        yield em.completed("여행 계획 완성", output=output)
    else:
        yield em.failed(
            "제약을 만족하는 계획을 찾지 못함",
            output=output,
            stop_reason="constraints_unsatisfied",
        )
