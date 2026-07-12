"""Tool Calling — a LangGraph ``agent ↔ tools`` loop.

Distinctive step: the LLM emits a *structured tool call*, a ``ToolNode`` runs the
tool, and the result is fed back for the final answer. Tools make real key-free
calls (Open-Meteo weather, Frankfurter FX) plus a safe calculator.

Note vs ReAct: both are ``agent ↔ tools`` loops, but Tool Calling lets the model
make decisive (and possibly several) tool calls per turn and then synthesize,
whereas ReAct deliberately takes ONE action per step chosen from the latest
observation. See ARCHITECTURE.md.
"""

from __future__ import annotations

from collections.abc import Iterator

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from playground.agents._langgraph import message_text, serialize_messages, token_usage
from playground.agents.tool_calling.prompts import SYSTEM
from playground.agents.tool_calling.tools import TOOLS, tool_schemas
from playground.core.context import ExecutionContext
from playground.core.events import AgentEvent, Emitter


def build_graph(ctx: ExecutionContext):
    """Compile the ``agent ↔ tools`` LangGraph.

    Returns ``(app, captures)``; ``captures`` records the exact prompt and raw
    output of every LLM call so the UI's Raw events can show them.
    """
    llm = ctx.chat_model().bind_tools(TOOLS)
    captures: list[dict] = []

    def agent(state: MessagesState) -> dict:
        messages = [SystemMessage(SYSTEM), *state["messages"]]
        response = llm.invoke(messages)
        captures.append(
            {
                "prompt": serialize_messages(messages),
                "raw_output": {"content": response.content, "tool_calls": response.tool_calls},
            }
        )
        return {"messages": [response]}

    def route(state: MessagesState) -> str:
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) else END

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile(), captures


def run(user_input: str, ctx: ExecutionContext, em: Emitter) -> Iterator[AgentEvent]:
    yield em.run_started("Weather & Currency Assistant", request=user_input, tools=tool_schemas())
    app, captures = build_graph(ctx)

    final_answer = ""
    tool_results: list[dict] = []
    step = 0  # index into `captures` (one per agent LLM call)
    for update in app.stream({"messages": [HumanMessage(user_input)]}, stream_mode="updates"):
        for node, delta in update.items():
            for message in delta.get("messages", []):
                if node == "agent" and isinstance(message, AIMessage):
                    cap = captures[step] if step < len(captures) else {}
                    step += 1
                    llm_input = {"system": SYSTEM, "messages": cap.get("prompt", [])}
                    if message.tool_calls:
                        for call in message.tool_calls:
                            yield em.tool_requested(call["name"], call.get("args", {}))
                        names = ", ".join(c["name"] for c in message.tool_calls)
                        yield em.llm_end(
                            f"Model requested tools: {names}",
                            input=llm_input,
                            output={"tool_calls": message.tool_calls, "raw": cap.get("raw_output")},
                            tokens=token_usage(message),
                        )
                    else:
                        final_answer = message_text(message)
                        yield em.llm_end(
                            "Model produced an answer",
                            summary=final_answer[:160],
                            input=llm_input,
                            output={"answer": final_answer, "raw": cap.get("raw_output")},
                            tokens=token_usage(message),
                        )
                elif node == "tools" and isinstance(message, ToolMessage):
                    ok = message.status != "error"
                    tool_results.append({"name": message.name, "ok": ok, "result": message.content})
                    yield em.tool_end(
                        f"Tool {'completed' if ok else 'failed'}: {message.name}",
                        ok=ok,
                        summary=str(message.content)[:160],
                        output={"result": message.content, "tool": message.name},
                    )

    yield em.completed(
        "Run complete", output={"answer": final_answer, "tool_results": tool_results}
    )
