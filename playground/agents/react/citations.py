"""Turn ReAct tool observations into typed citations for the result UI.

The tools emit cite-friendly ``Label <url>: text`` lines (angle brackets so a
Wikipedia title like ``Foo_(disambiguation)`` can't truncate the URL). This module
parses those into ``{type, label, url}`` and dedupes them — kept separate from the
agent loop so ``agent.py`` reads as pure control flow.
"""

from __future__ import annotations

import re

_CITE_RE = re.compile(r"-?\s*(.+?)\s*<(https?://[^>]+)>")
_SOURCE_TYPE = {
    "knowledge_base": "kb",
    "web_search": "web",
    "search_wikipedia": "wikipedia",
    "get_wikipedia_page": "wikipedia",
}


def sources_from(tool_name: str, observation: str) -> list[dict]:
    """Extract typed citations from one tool's observation text."""
    source_type = _SOURCE_TYPE.get(tool_name)
    if not source_type:
        return []
    return [
        {"type": source_type, "label": label.strip(), "url": url}
        for label, url in _CITE_RE.findall(observation)
    ]


def dedupe(sources: list[dict]) -> list[dict]:
    """Drop duplicate citations by URL, preserving order."""
    seen: set[str] = set()
    unique: list[dict] = []
    for source in sources:
        if source["url"] not in seen:
            seen.add(source["url"])
            unique.append(source)
    return unique
