"""ReAct — a multi-hop ``decide → act → observe`` loop.

Distinctive step: the model takes ONE tool action per iteration, chosen from its
latest observation, and repeats until it can answer. Tools are tried in priority
order (knowledge_base RAG → web_search → Wikipedia). ``max_iterations`` is a real
tool-call budget: at the budget the agent makes one final call with NO tools bound,
so it is forced to answer instead of searching forever.

Citation parsing lives in ``citations.py``; message helpers in ``agents/_langgraph``.
"""

from __future__ import annotations

from collections.abc import Iterator

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from playground.agents._langgraph import message_text, serialize_messages, token_usage
from playground.agents.react.citations import dedupe, sources_from
from playground.agents.react.prompts import SYSTEM
from playground.agents.react.tools import build_tools, tool_schemas
from playground.core.context import ExecutionContext
from playground.core.events import AgentEvent, Emitter


def build_graph(ctx: ExecutionContext):
    """Compile the ``agent ↔ tools`` graph. Returns ``(app, captures)`` where
    ``captures`` records each LLM call's exact prompt + raw output for Raw events."""
    tools = build_tools(ctx.openai_key)
    llm_with_tools = ctx.chat_model().bind_tools(tools)
    llm_final = ctx.chat_model()  # no tools -> cannot search, must answer
    max_iters = max(ctx.max_iterations, 1)
    captures: list[dict] = []

    def _tool_turns(messages: list) -> int:
        return sum(1 for m in messages if isinstance(m, AIMessage) and m.tool_calls)

    def agent(state: MessagesState) -> dict:
        messages = [SystemMessage(SYSTEM), *state["messages"]]
        if _tool_turns(state["messages"]) >= max_iters:  # budget spent → force an answer
            messages.append(
                HumanMessage(
                    "You have used your search budget. Answer the question now using only "
                    "what you have gathered. Do NOT ask for more searches. If the evidence "
                    "is insufficient, say clearly that you could not find the answer."
                )
            )
            response = llm_final.invoke(messages)
        else:
            response = llm_with_tools.invoke(messages)
        captures.append(
            {
                "prompt": serialize_messages(messages),
                "raw_output": {"content": response.content, "tool_calls": response.tool_calls},
            }
        )
        return {"messages": [response]}

    def route(state: MessagesState) -> str:
        return "tools" if getattr(state["messages"][-1], "tool_calls", None) else END

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile(), captures


def run(user_input: str, ctx: ExecutionContext, em: Emitter) -> Iterator[AgentEvent]:
    yield em.run_started(
        "Developer Research Agent",
        question=user_input,
        tools=tool_schemas(build_tools(ctx.openai_key)),
    )
    app, captures = build_graph(ctx)
    config = {"recursion_limit": ctx.max_iterations * 3 + 8}

    iteration = 0
    step = 0
    final_answer = ""
    evidence: list[str] = []
    sources: list[dict] = []
    stream = app.stream(
        {"messages": [HumanMessage(user_input)]}, stream_mode="updates", config=config
    )
    try:
        for update in stream:
            for node, delta in update.items():
                for message in delta.get("messages", []):
                    if node == "agent" and isinstance(message, AIMessage):
                        cap = captures[step] if step < len(captures) else {}
                        step += 1
                        llm_input = {"system": SYSTEM, "messages": cap.get("prompt", [])}
                        if message.tool_calls:  # decide: take one action
                            iteration += 1
                            first = message.tool_calls[0]
                            goal = f"{first['name']} 호출"
                            yield em.llm_end(
                                f"Iteration {iteration}: {goal}",
                                summary=f"action: {first['name']}({first.get('args', {})})",
                                iteration=iteration,
                                goal=goal,
                                action=first,
                                input=llm_input,
                                output={"raw": cap.get("raw_output")},
                                tokens=token_usage(message),
                            )
                            for call in message.tool_calls:
                                yield em.tool_requested(call["name"], call.get("args", {}))
                        else:  # no action → final answer
                            final_answer = message_text(message)
                            yield em.llm_end(
                                f"Iteration {iteration + 1}: 최종 답변",
                                summary=final_answer[:160],
                                input=llm_input,
                                output={"answer": final_answer, "raw": cap.get("raw_output")},
                                iteration=iteration + 1,
                                goal="최종 답변",
                                action="final_answer",
                                tokens=token_usage(message),
                            )
                    elif node == "tools" and isinstance(message, ToolMessage):  # observe
                        ok = message.status != "error"
                        if ok:
                            evidence.append(str(message.name))
                            sources.extend(sources_from(message.name or "", str(message.content)))
                        yield em.tool_end(
                            f"{message.name} {'완료' if ok else '실패'}",
                            ok=ok,
                            summary=str(message.content)[:120],
                            output={"observation": message.content},
                            iteration=iteration,
                        )
                        yield em.observe(
                            f"Iteration {iteration}: 관찰",
                            str(message.content)[:200],
                            ok=ok,
                            output={"observation": str(message.content)},
                            iteration=iteration,
                        )
    except GraphRecursionError:
        # The model kept acting without answering — stop cleanly with a partial
        # result instead of surfacing LangGraph's raw recursion error.
        uniq = list(dict.fromkeys(evidence))
        gathered = "; ".join(uniq) or "없음"
        yield em.stopped(
            "반복 한도에 도달해 탐색을 중단했습니다.",
            stop_reason="max_iterations",
            iteration=iteration,
        )
        yield em.completed(
            "Partial result",
            output={
                "answer": final_answer
                or f"반복 한도 내에 확실한 답을 찾지 못했습니다. 수집한 근거: {gathered}",
                "evidence": uniq,
                "sources": dedupe(sources),
                "verified": False,
            },
            stop_reason="max_iterations",
        )
        return

    yield em.completed(
        "Answer found",
        output={
            "answer": final_answer,
            "evidence": evidence,
            "sources": dedupe(sources),
            "verified": bool(final_answer),
        },
        stop_reason="answered",
    )
