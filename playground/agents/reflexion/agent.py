"""Reflexion research agent — actor → search → revisor, grounded in web evidence.

The difference from the plain Reflection agent: between critiquing and revising,
Reflexion runs the model's own search queries against the web (Tavily) and revises
using that evidence, adding citations. Structured output forces the model to emit,
each round, an answer + a self-reflection (missing/superfluous) + search queries.
"""

from __future__ import annotations

from collections.abc import Iterator

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from playground.agents.reflexion.prompts import ACTOR_SYSTEM, REVISOR_SYSTEM
from playground.agents.reflexion.tools import web_search
from playground.core.context import ExecutionContext
from playground.core.events import AgentEvent, Emitter


class Reflection(BaseModel):
    """The actor's self-critique."""

    missing: str = Field(description="What is missing or needs more detail.")
    superfluous: str = Field(description="What is unnecessary and should be cut.")


class AnswerQuestion(BaseModel):
    """The actor's structured output: answer + reflection + what to search next."""

    answer: str = Field(description="~250-word answer to the question.")
    reflection: Reflection
    search_queries: list[str] = Field(description="1-3 queries to research improvements.")


class ReviseAnswer(AnswerQuestion):
    """The revisor's output: like AnswerQuestion, plus citations."""

    references: list[str] = Field(default_factory=list, description="Source URLs cited.")


def _search_block(searches: list[dict]) -> str:
    lines = []
    for s in searches:
        lines.append(f"Query: {s['query']}")
        for r in s["results"]:
            lines.append(f"  - {r['title']} <{r['url']}>: {r['content']}")
    return "\n".join(lines) or "(no results)"


def run(user_input: str, ctx: ExecutionContext, em: Emitter) -> Iterator[AgentEvent]:
    yield em.run_started("Reflexion Research Agent", question=user_input)
    rounds = max(ctx.max_iterations, 1)

    # 1. Actor — initial answer + reflection + search queries.
    actor_input = {"system": ACTOR_SYSTEM, "user": f"Question: {user_input}"}
    yield em.llm_start("초안 답변 + 자기성찰 (Actor)", input=actor_input)
    actor = ctx.chat_model().with_structured_output(AnswerQuestion)
    current: AnswerQuestion = actor.invoke(
        [SystemMessage(ACTOR_SYSTEM), HumanMessage(f"Question: {user_input}")]
    )
    yield em.llm_end(
        "초안 생성 (v1)",
        summary=current.answer[:160],
        input=actor_input,
        output={"answer": current.answer, "raw": current.model_dump()},
        revision=1,
    )
    yield em.reflection(
        "자기성찰 (v1)",
        summary=f"부족: {current.reflection.missing[:120]}",
        output={"reflection": current.reflection.model_dump(), "queries": current.search_queries},
        revision=1,
    )

    references: list[str] = []
    revisor = ctx.chat_model().with_structured_output(ReviseAnswer)

    # 2. Revision rounds. End conditions: (a) the model signals done (no more
    # search_queries or nothing 'missing'), (b) the answer stops changing, or
    # (c) the round budget (max_iterations) is exhausted.
    rev = 1
    stop_reason = "converged"
    for rev in range(2, rounds + 1):
        if not current.search_queries:  # nothing left to research → done
            break

        yield em.tool_requested("web_search", {"queries": current.search_queries})
        yield em.tool_start("웹 검색 (Tavily)", input={"queries": current.search_queries})
        searches = web_search(current.search_queries)
        hit_count = sum(len(s["results"]) for s in searches)
        yield em.tool_end(
            f"검색 완료: {hit_count}건",
            ok=hit_count > 0,
            summary=f"{len(searches)}개 쿼리, {hit_count}건 결과",
            output={"searches": searches},
        )

        prev_answer = current.answer
        human = (
            f"Question: {user_input}\n\n"
            f"Your previous answer:\n{current.answer}\n\n"
            f"Your previous reflection — missing: {current.reflection.missing}; "
            f"superfluous: {current.reflection.superfluous}\n\n"
            f"Web search results:\n{_search_block(searches)}\n\n"
            "Revise the answer using this evidence and add citations."
        )
        rev_input = {"system": REVISOR_SYSTEM, "user": human}
        yield em.llm_start(f"답변 수정 (Revisor v{rev})", input=rev_input)
        current = revisor.invoke([SystemMessage(REVISOR_SYSTEM), HumanMessage(human)])
        references = getattr(current, "references", []) or references
        yield em.revision(
            f"답변 수정 (v{rev})",
            summary=current.answer[:160],
            input=rev_input,
            output={
                "answer": current.answer,
                "references": references,
                "raw": current.model_dump(),
            },
            revision=rev,
        )
        yield em.reflection(
            f"자기성찰 (v{rev})",
            summary=f"부족: {current.reflection.missing[:120]}"
            if current.reflection.missing
            else "완료",
            output={
                "reflection": current.reflection.model_dump(),
                "queries": current.search_queries,
            },
            revision=rev,
        )

        # Converged: model signals done, or the answer didn't change.
        if not current.search_queries or not current.reflection.missing.strip():
            break
        if current.answer.strip() == prev_answer.strip():
            break
    else:
        stop_reason = "max_revisions"  # exhausted the budget without converging

    yield em.completed(
        "최종 답변 완성",
        output={"answer": current.answer, "references": references, "revisions": rev},
        stop_reason=stop_reason,
        revisions=rev,
    )
