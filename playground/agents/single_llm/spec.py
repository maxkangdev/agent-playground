"""Single LLM agent metadata."""

from __future__ import annotations

from playground.agents.single_llm.agent import run
from playground.agents.single_llm.prompts import SYSTEM, user_prompt
from playground.core.events import ArchitectureType
from playground.core.registry import ArchitectureSpec, Example, register

SPEC = register(
    ArchitectureSpec(
        type=ArchitectureType.SINGLE_LLM,
        title="Single LLM",
        agent_name="Product Review Analyzer",
        icon=":material/bolt:",
        definition="Transforms an input into an output in a single model call.",
        description=(
            "The baseline: one model call, no tools, no loop. It uses "
            "`ChatOpenAI.with_structured_output(ReviewAnalysis)` so the model is forced to "
            "return a validated Pydantic object (sentiment, summary, positive/negative aspects)."
        ),
        best_for="Transformation and classification (sentiment, extraction, rewriting).",
        avoid_when="The task needs tools, external facts, or multiple steps.",
        pattern="Input → Prompt → LLM (structured output) → Validated result",
        use_case="Turn a free-text product review into validated structured JSON.",
        decision_pattern="Input → Output",
        tools=(),
        run=run,
        iterative=False,
        prompts=(
            ("System prompt", SYSTEM),
            ("User message template", user_prompt("{review}")),
        ),
        examples=(
            Example(
                "배터리·발열 불만 리뷰",
                "배송은 빨랐지만 배터리가 생각보다 빨리 닳고 발열도 심했습니다.",
            ),
            Example(
                "긍정 리뷰",
                "가격도 저렴하고 디자인이 훌륭해서 아주 만족스럽습니다. 배송도 빨랐어요.",
            ),
            Example(
                "화면 품질 불만",
                "화면이 생각보다 별로였고 품질이 아쉬웠지만 배송은 괜찮았습니다.",
            ),
        ),
    )
)
