"""Web-search tool for Reflexion (Tavily). Grounds each revision in real evidence.

Reflexion's whole point is *tool-grounded* self-correction, so this uses live web
search. Without a TAVILY_API_KEY it degrades to no results (the revisor then works
from its reflection alone) — verified offline; the live path needs the key.
"""

from __future__ import annotations

import os
import sys


def tavily_available() -> bool:
    return bool(os.getenv("TAVILY_API_KEY"))


def web_search(queries: list[str], max_results: int = 3) -> list[dict]:
    """Run each query through Tavily; return ``[{query, results:[{title,url,content}]}]``."""
    if not tavily_available():
        return [{"query": q, "results": []} for q in queries[:3]]
    try:
        from langchain_tavily import TavilySearch

        tavily = TavilySearch(max_results=max_results)
    except Exception as exc:  # noqa: BLE001 - search is best-effort
        print(
            f"[reflexion.tools] web_search disabled: {exc} (try `uv sync --extra search`)",
            file=sys.stderr,
        )
        return [{"query": q, "results": []} for q in queries[:3]]

    out: list[dict] = []
    for query in queries[:3]:
        res = tavily.invoke({"query": query})
        hits = res.get("results", []) if isinstance(res, dict) else []
        out.append(
            {
                "query": query,
                "results": [
                    {
                        "title": h.get("title", ""),
                        "url": h.get("url", ""),
                        "content": (h.get("content") or "")[:300],
                    }
                    for h in hits
                ],
            }
        )
    return out
