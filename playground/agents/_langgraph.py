"""Shared helpers for the LangGraph agents (Tool Calling, ReAct).

These are pure infrastructure — turning LangChain message objects into the plain
shapes the playground's event model uses. They carry no architecture-specific
logic, so both graph agents import them instead of keeping private copies.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage

from playground.core.events import TokenUsage


def serialize_messages(messages: list) -> list[dict]:
    """Turn LangChain messages into plain ``{role, content[, tool_calls]}`` dicts
    for the Raw-events view."""
    out: list[dict] = []
    for m in messages:
        entry = {"role": getattr(m, "type", m.__class__.__name__), "content": m.content}
        if getattr(m, "tool_calls", None):
            entry["tool_calls"] = m.tool_calls
        out.append(entry)
    return out


def token_usage(message: AIMessage) -> TokenUsage | None:
    """Extract token usage from an AI message, or None when unavailable."""
    meta = getattr(message, "usage_metadata", None) or {}
    if not meta:
        return None
    return TokenUsage(int(meta.get("input_tokens", 0)), int(meta.get("output_tokens", 0)))


def message_text(message: AIMessage) -> str:
    """The plain text of an AI message (handles list-of-blocks content)."""
    content = message.content
    if isinstance(content, str):
        return content
    return " ".join(b.get("text", "") for b in content if isinstance(b, dict))
