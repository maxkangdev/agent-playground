"""Reflexion agent metadata."""

from __future__ import annotations

from playground.agents.reflexion.agent import run
from playground.agents.reflexion.prompts import ACTOR_SYSTEM, REVISOR_SYSTEM
from playground.core.events import ArchitectureType
from playground.core.registry import ArchitectureSpec, Example, register

SPEC = register(
    ArchitectureSpec(
        type=ArchitectureType.REFLEXION,
        title="Reflexion",
        agent_name="Reflexion Research Agent",
        icon=":material/search_insights:",
        definition="Self-critiques, searches the web on its own gaps, then revises with citations.",
        description=(
            "Reflexion (Shinn et al., 2023): unlike plain Reflection's pure self-critique, each "
            "round the model emits an answer PLUS a structured self-reflection (what's missing / "
            "superfluous) AND its own search queries. A tool node runs those queries on the web "
            "(Tavily), and a revisor rewrites the answer grounded in that evidence, adding "
            "citations — repeating for a few rounds. Needs TAVILY_API_KEY for grounding."
        ),
        best_for="Open-ended questions that get better with self-directed research.",
        avoid_when="A one-shot answer suffices, or no external evidence is needed.",
        pattern="Answer + reflect + query → search → revise with citations → repeat",
        use_case="Draft an answer, research its own gaps, and revise into a cited answer.",
        decision_pattern="Actor → Reflect → Search → Revise",
        tools=("web_search (Tavily)",),
        run=run,
        iterative=True,
        supports_max_iterations=True,
        config_note="Max revision rounds (stops early when the model says it's done).",
        prompts=(
            ("Actor (system)", ACTOR_SYSTEM),
            ("Revisor (system)", REVISOR_SYSTEM),
        ),
        examples=(
            Example(
                "AI 에이전트 아키텍처",
                "What are the main types of LLM agent architectures, and how do they differ?",
            ),
            Example(
                "RAG vs long context",
                "Is retrieval-augmented generation still worth it now that models have long "
                "context windows? Summarize the current trade-offs.",
            ),
            Example(
                "최신 동향",
                "What are the most notable open-source LLMs released recently and their strengths?",
            ),
        ),
    )
)
