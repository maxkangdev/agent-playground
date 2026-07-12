"""Reflection agent metadata."""

from __future__ import annotations

from playground.agents.reflection.agent import run
from playground.agents.reflection.prompts import GEN_SYSTEM, REVIEW_SYSTEM
from playground.core.events import ArchitectureType
from playground.core.registry import ArchitectureSpec, Example, register

SPEC = register(
    ArchitectureSpec(
        type=ArchitectureType.REFLECTION,
        title="Reflection",
        agent_name="Self-Improving Email Writer",
        icon=":material/rate_review:",
        definition="Drafts an output, critiques it, and revises — improving over rounds.",
        description=(
            "A real LangGraph loop: generate → reflect → revise, with an LLM-as-critic (no "
            "external tools). The model drafts an email for whatever you ask, a reviewer node "
            "critiques tone/clarity/completeness, and a revise node rewrites it using that "
            "feedback. It stops when the reviewer approves or the revision budget is hit. You "
            "see every draft, the critique, and the diff between revisions."
        ),
        best_for="Improving open-ended writing through self-critique.",
        avoid_when="A single pass is enough, or you need objective external verification.",
        pattern="Draft → Critique → Revise → (approved?) → Final",
        use_case="Turn a rough request into a polished email over a few self-review rounds.",
        decision_pattern="Generate → Reflect → Revise",
        tools=(),
        run=run,
        iterative=True,
        supports_max_iterations=True,
        config_note="Max iterations = maximum number of revision rounds.",
        prompts=(
            ("Generate / revise (system)", GEN_SYSTEM),
            ("Critique (system)", REVIEW_SYSTEM),
        ),
        examples=(
            Example(
                "집주인에게 수리 요청",
                "집주인에게 보일러가 고장 나서 빨리 고쳐달라고 요청하는 이메일을 써줘.",
            ),
            Example(
                "면접 후 감사 메일",
                "어제 소프트웨어 엔지니어 면접을 봤는데, 면접관에게 보내는 감사 이메일을 써줘.",
            ),
            Example(
                "Cold outreach",
                "Write a short cold email to a potential client introducing our AI consulting "
                "service and asking for a 15-minute call.",
            ),
        ),
    )
)
