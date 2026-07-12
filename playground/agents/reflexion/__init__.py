"""Reflexion agent — a research answer grounded and improved via web search.

Actor drafts an answer + self-reflection + search queries; a tool node runs the
searches (Tavily); a revisor rewrites the answer using the evidence and adds
citations. Repeats for a few rounds. (Shinn et al., 2023 — the emarco177 pattern.)
"""

from playground.agents.reflexion.spec import SPEC

__all__ = ["SPEC"]
