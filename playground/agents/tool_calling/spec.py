"""Tool Calling agent metadata (registered into the architecture registry)."""

from __future__ import annotations

from playground.agents.tool_calling.agent import run
from playground.agents.tool_calling.prompts import SYSTEM
from playground.core.events import ArchitectureType
from playground.core.registry import ArchitectureSpec, Example, register

SPEC = register(
    ArchitectureSpec(
        type=ArchitectureType.TOOL_CALLING,
        title="Tool Calling",
        agent_name="Weather & Currency Assistant",
        icon=":material/build:",
        definition="Selects and calls deterministic functions, then answers from their results.",
        description=(
            "A real LangGraph `agent ↔ tools` loop. The model chooses tools and the ToolNode "
            "runs them; the tools make genuine calls — live weather (Open-Meteo) and live "
            "exchange rates (Frankfurter/ECB), both key-free — plus a safe calculator."
        ),
        best_for="Accessing deterministic capabilities (APIs, calculators, lookups).",
        avoid_when="The task is open-ended reasoning with no callable tools.",
        pattern="Request → agent picks tools → ToolNode runs → agent answers",
        use_case="Answer a request needing a live weather lookup and a currency conversion.",
        decision_pattern="Select function → Execute → Respond",
        tools=("get_weather", "convert_currency", "calculator"),
        run=run,
        iterative=False,
        prompts=(("System prompt (agent node)", SYSTEM),),
        examples=(
            Example(
                "Weather + currency",
                "What's the weather in Seoul, and how much is 100 USD in KRW?",
            ),
            Example("Tokyo weather", "What's the weather in Tokyo?"),
            Example("Currency only", "How much is 50 EUR in KRW?"),
            Example("Calculator", "Calculate (12 + 8) * 3"),
            Example("Unknown city (tool fails)", "What's the weather in Wakanda?"),
        ),
    )
)
