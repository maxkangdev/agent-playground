"""Single LLM — the baseline: one model call, no tools, no loop.

``ChatOpenAI.with_structured_output(ReviewAnalysis)`` forces the model to return a
validated Pydantic object in a single request. This is the reference point the
other five architectures build on.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from playground.agents.single_llm.prompts import SYSTEM, user_prompt
from playground.core.context import ExecutionContext
from playground.core.events import AgentEvent, Emitter


class ReviewAnalysis(BaseModel):
    """Structured analysis of a product review."""

    sentiment: Literal["positive", "neutral", "negative"] = Field(
        description="Overall sentiment of the review."
    )
    summary: str = Field(description="One-sentence summary in the review's language.")
    positive_aspects: list[str] = Field(description="Short labels the customer praised.")
    negative_aspects: list[str] = Field(description="Short labels the customer complained about.")


def run(user_input: str, ctx: ExecutionContext, em: Emitter) -> Iterator[AgentEvent]:
    yield em.run_started("Product Review Analyzer", review=user_input)
    prompt = user_prompt(user_input)
    llm_input = {"system": SYSTEM, "user": prompt}
    yield em.llm_start("Analyzing the review", input=llm_input)

    llm = ctx.chat_model().with_structured_output(ReviewAnalysis)
    analysis: ReviewAnalysis = llm.invoke([SystemMessage(SYSTEM), HumanMessage(prompt)])
    data = analysis.model_dump()

    yield em.llm_end(
        "Structured analysis produced",
        summary=f"sentiment: {data['sentiment']}",
        input=llm_input,
        output={"raw": data},
    )
    yield em.validation(
        "Schema validation passed (structured output)", ok=True, output={"errors": []}
    )
    yield em.completed(
        "Analysis complete", output={"result": data, "prompt": prompt, "system_prompt": SYSTEM}
    )
