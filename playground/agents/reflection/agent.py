"""Self-Improving Email Writer — a genuine LangGraph generate→reflect→revise loop.

The classic Reflection pattern with an LLM-as-critic (no external tools): the model
drafts an email, a reviewer node critiques it, and a revise node rewrites it using
that feedback. The loop stops when the reviewer replies ``APPROVED`` or the revision
budget is reached. Works for any email request the user types.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from playground.agents.reflection.prompts import GEN_SYSTEM, REVIEW_SYSTEM
from playground.core.context import ExecutionContext
from playground.core.events import AgentEvent, Emitter

_REVISE_HUMAN = (
    "Request: {request}\n\nPrevious draft:\n{draft}\n\nReviewer feedback:\n{critique}\n\n"
    "Rewrite the email so it fully addresses the feedback. Output only the email."
)


class State(TypedDict, total=False):
    request: str
    draft: str
    critique: str
    revision: int
    history: list[dict]
    max_revisions: int


def _approved(critique: str) -> bool:
    return critique.strip().upper().startswith("APPROVED")


def build_graph(ctx: ExecutionContext):
    llm = ctx.chat_model()
    generate_chain = (
        ChatPromptTemplate.from_messages([("system", GEN_SYSTEM), ("human", "{request}")]) | llm
    )
    reflect_chain = (
        ChatPromptTemplate.from_messages(
            [("system", REVIEW_SYSTEM), ("human", "Email draft:\n{draft}")]
        )
        | llm
    )
    revise_chain = (
        ChatPromptTemplate.from_messages([("system", GEN_SYSTEM), ("human", _REVISE_HUMAN)]) | llm
    )

    def generate_initial_draft(state: State) -> dict:
        draft = generate_chain.invoke({"request": state["request"]}).content
        return {"draft": draft, "revision": 1, "history": [{"revision": 1, "draft": draft}]}

    def critique_draft(state: State) -> dict:
        critique = reflect_chain.invoke({"draft": state["draft"]}).content
        history = state["history"]
        history[-1] = {**history[-1], "critique": critique}
        return {"critique": critique, "history": history}

    def revise_draft(state: State) -> dict:
        draft = revise_chain.invoke(
            {"request": state["request"], "draft": state["draft"], "critique": state["critique"]}
        ).content
        rev = state["revision"] + 1
        return {
            "draft": draft,
            "revision": rev,
            "history": [*state["history"], {"revision": rev, "draft": draft}],
        }

    def route_after_critique(state: State) -> str:
        # Stop when the reviewer approves or the revision budget is spent.
        if _approved(state["critique"]) or state["revision"] >= state["max_revisions"]:
            return END
        return "revise"

    graph = StateGraph(State)
    graph.add_node("draft", generate_initial_draft)
    graph.add_node("critique", critique_draft)
    graph.add_node("revise", revise_draft)
    graph.add_edge(START, "draft")
    graph.add_edge("draft", "critique")
    graph.add_conditional_edges("critique", route_after_critique, {"revise": "revise", END: END})
    graph.add_edge("revise", "critique")
    return graph.compile()


def run(user_input: str, ctx: ExecutionContext, em: Emitter) -> Iterator[AgentEvent]:
    yield em.run_started("Self-Improving Email Writer", request=user_input)
    max_revisions = max(ctx.max_iterations, 1)
    app = build_graph(ctx)

    final: dict[str, Any] = app.invoke(
        {"request": user_input, "max_revisions": max_revisions, "history": []},
        config={"recursion_limit": max_revisions * 3 + 8},
    )
    history = final.get("history", [])
    approved = _approved(final.get("critique", ""))

    # Reconstruct the per-revision trace from the graph's recorded history.
    for entry in history:
        rev, draft, critique = entry["revision"], entry["draft"], entry.get("critique", "")
        if rev == 1:
            yield em.llm_end(
                f"초안 작성 (v{rev})",
                summary=f"{len(draft.splitlines())} lines",
                input={"system": GEN_SYSTEM, "user": user_input},
                output={"email": draft},
                revision=rev,
            )
        else:
            yield em.revision(
                f"이메일 개선 (v{rev})",
                summary="리뷰 피드백을 반영해 다시 작성했습니다.",
                input={"system": GEN_SYSTEM, "user": "이전 초안 + 리뷰 피드백"},
                output={"email": draft},
                revision=rev,
            )
        if not critique:
            continue
        title = f"리뷰 (v{rev}): 승인됨" if _approved(critique) else f"리뷰 (v{rev})"
        summary = (
            "추가 수정 없이 충분히 좋은 이메일입니다." if _approved(critique) else critique[:200]
        )
        yield em.reflection(
            title,
            summary=summary,
            input={"system": REVIEW_SYSTEM, "user": f"Email draft:\n{draft}"},
            output={"critique": critique},
            revision=rev,
        )

    last = history[-1] if history else {"draft": final.get("draft", ""), "revision": 1}
    yield em.completed(
        "이메일 완성",
        output={
            "final_email": last["draft"],
            "history": history,
            "approved": approved,
            "revisions": last.get("revision", 1),
        },
        stop_reason="approved" if approved else "max_revisions",
        revisions=last.get("revision", 1),
    )
