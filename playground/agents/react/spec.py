"""ReAct agent metadata."""

from __future__ import annotations

from playground.agents.react.agent import run
from playground.agents.react.prompts import SYSTEM
from playground.core.events import ArchitectureType
from playground.core.registry import ArchitectureSpec, Example, register

SPEC = register(
    ArchitectureSpec(
        type=ArchitectureType.REACT,
        title="ReAct",
        agent_name="Developer Research Agent",
        icon=":material/travel_explore:",
        definition="Chooses the next action based on the latest observation.",
        description=(
            "A real multi-hop LangGraph loop (`agent ↔ tools`). The model picks one tool per "
            "step from its latest observation until it can answer, then cites sources. Tools "
            "are tried in priority order: a private Pinecone knowledge base of Python PEPs (RAG) "
            "first, then Tavily web search, then live Wikipedia — RAG and web search activate "
            "when their keys are set; Wikipedia is always available. Seed the knowledge base with "
            "`python -m playground.agents.react.ingest`."
        ),
        best_for="Adaptive multi-step information gathering.",
        avoid_when="The complete workflow is known in advance.",
        pattern="RAG → (fallback) web/wiki → Observe → Select next action → Answer",
        use_case="Answer a developer question from the PEP knowledge base, else search.",
        decision_pattern="Act → Observe → Select next action",
        tools=(
            "knowledge_base (Pinecone RAG · Python PEPs)",
            "web_search (Tavily)",
            "search_wikipedia",
        ),
        run=run,
        iterative=True,
        supports_max_iterations=True,
        prompts=(("System prompt (agent node)", SYSTEM),),
        examples=(
            Example(
                "PEP by number (exact lookup)",
                "What does PEP 621 standardize, and which file does it apply to?",
            ),
            Example(
                "Concept query (semantic RAG)",
                "What naming conventions does Python recommend for functions, classes, "
                "and constants?",
            ),
            Example(
                "Off-corpus → web fallback",
                "What is the latest stable Python release and its headline feature?",
            ),
        ),
    )
)
