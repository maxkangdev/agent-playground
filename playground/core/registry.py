"""Shared framework: the agent spec type + registry.

This is framework code (like ``events.py`` / ``runner.py``), not an agent. Each
agent package under ``playground/agents/`` calls :func:`register` with its
``ArchitectureSpec``. Importing this module loads all agents so the registry is
populated.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

from playground.core.context import ExecutionContext
from playground.core.events import AgentEvent, ArchitectureType, Emitter

# An agent runner: a pure generator of events (no Streamlit).
Runner = Callable[[str, ExecutionContext, Emitter], Iterator[AgentEvent]]


@dataclass(frozen=True)
class Example:
    label: str
    text: str


@dataclass(frozen=True)
class ArchitectureSpec:
    type: ArchitectureType
    title: str
    agent_name: str
    icon: str
    definition: str
    description: str  # 2-3 sentences: what this agent concretely does
    best_for: str
    avoid_when: str
    pattern: str
    use_case: str
    decision_pattern: str  # for the Overview table
    tools: tuple[str, ...]
    iterative: bool
    examples: tuple[Example, ...]
    run: Runner
    supports_max_iterations: bool = False
    config_note: str = ""
    # (label, text) pairs of the actual prompts this agent sends to the model,
    # shown in the UI so you can read exactly what the LLM receives.
    prompts: tuple[tuple[str, str], ...] = ()

    @property
    def default_input(self) -> str:
        return self.examples[0].text


_REGISTRY: dict[ArchitectureType, ArchitectureSpec] = {}


def register(spec: ArchitectureSpec) -> ArchitectureSpec:
    _REGISTRY[spec.type] = spec
    return spec


def get_spec(arch: ArchitectureType) -> ArchitectureSpec:
    return _REGISTRY[arch]


def all_specs() -> list[ArchitectureSpec]:
    order = [
        ArchitectureType.SINGLE_LLM,
        ArchitectureType.TOOL_CALLING,
        ArchitectureType.REACT,
        ArchitectureType.PLAN_EXECUTE,
        ArchitectureType.REFLECTION,
        ArchitectureType.REFLEXION,
    ]
    return [_REGISTRY[a] for a in order if a in _REGISTRY]


def _load_agents() -> None:
    """Import every agent package so it registers its spec (idempotent)."""
    import importlib

    for name in ("single_llm", "tool_calling", "react", "plan_execute", "reflection", "reflexion"):
        importlib.import_module(f"playground.agents.{name}")


_load_agents()
