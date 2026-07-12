"""Prompts for the Single LLM review analyzer (kept with the agent)."""

from __future__ import annotations

SYSTEM = (
    "You are a product-review analyst. Read one customer review and return an "
    "objective, structured analysis.\n"
    "\n"
    "Report:\n"
    "- overall sentiment (positive / neutral / negative)\n"
    "- a one-sentence summary in the review's language\n"
    "- the concrete positive aspects the customer mentions\n"
    "- the concrete negative aspects the customer mentions\n"
    "\n"
    "Judge each aspect only from what the review actually says."
)


def user_prompt(review: str) -> str:
    return f"Review:\n{review}\n\nReturn the structured analysis."
