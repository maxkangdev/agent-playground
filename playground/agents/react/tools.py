"""Tools for the Developer Research Agent (this agent owns them).

Priority order used by ``build_tools``:
  1. knowledge_base — Pinecone RAG (when PINECONE_* keys are set), hybrid
     exact-PEP-number + semantic retrieval.
  2. web_search — Tavily (when TAVILY_API_KEY is set).
  3. Wikipedia — live, key-free, always available as the final fallback.

A key set but its package missing logs a warning via ``_warn`` instead of
silently dropping the tool.
"""

from __future__ import annotations

import os
import re
import sys

import httpx
from langchain_core.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool


class ToolError(RuntimeError):
    """Raised when a tool cannot fulfil a request."""


# Matches "PEP 621", "pep-8", "PEP0008" → the numeric id for exact metadata lookup.
_PEP_RE = re.compile(r"\bpep[\s\-]?0*(\d{1,4})\b", re.IGNORECASE)


def _warn(message: str) -> None:
    """Surface an optional-tool misconfiguration to the console (key set but unusable)."""
    print(f"[react.tools] {message}", file=sys.stderr)


# --------------------------------------------------------------------------- #
# Live Wikipedia (key-free)
# --------------------------------------------------------------------------- #
_TIMEOUT = 12.0
_HEADERS = {"User-Agent": "agent-playground/0.1 (educational demo)"}


def real_search_wikipedia(query: str, limit: int = 4) -> list[dict]:
    try:
        resp = httpx.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": limit,
                "format": "json",
            },
            timeout=_TIMEOUT,
            headers=_HEADERS,
            follow_redirects=True,
        )
        resp.raise_for_status()
        hits = resp.json().get("query", {}).get("search", [])
    except httpx.HTTPError as exc:
        raise ToolError(f"network error: {exc}") from exc
    return [
        {"title": h["title"], "snippet": re.sub(r"<[^>]+>", "", h.get("snippet", ""))} for h in hits
    ]


def real_get_wikipedia_page(title: str) -> dict:
    slug = title.replace(" ", "_")
    try:
        resp = httpx.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}",
            timeout=_TIMEOUT,
            headers=_HEADERS,
            follow_redirects=True,
        )
        if resp.status_code == 404:
            return {"title": title, "summary": ""}
        resp.raise_for_status()
        data = resp.json()
    except httpx.HTTPError as exc:
        raise ToolError(f"network error: {exc}") from exc
    return {"title": data.get("title", title), "summary": data.get("extract", "")}


# --------------------------------------------------------------------------- #
# LangChain tools bound to the LLM (via bind_tools in agent.py)
# --------------------------------------------------------------------------- #
def _wiki_url(title: str) -> str:
    return "https://en.wikipedia.org/wiki/" + title.replace(" ", "_")


@tool
def search_wikipedia(query: str) -> str:
    """Search Wikipedia. Returns matching articles as 'Title <url>: snippet' lines."""
    hits = real_search_wikipedia(query, limit=4)
    if not hits:
        return "No Wikipedia results."
    return "\n".join(f"- {h['title']} <{_wiki_url(h['title'])}>: {h['snippet']}" for h in hits)


@tool
def get_wikipedia_page(title: str) -> str:
    """Read a Wikipedia article summary. Returns 'Title <url>: summary'."""
    page = real_get_wikipedia_page(title)
    if not page.get("summary"):
        return f"No Wikipedia page found for '{title}'."
    return f"{page['title']} <{_wiki_url(page['title'])}>: {page['summary']}"


def _knowledge_base_tool(openai_key: str | None):
    """The Pinecone RAG tool — the PRIMARY source when it is configured."""
    if not (os.getenv("PINECONE_API_KEY") and os.getenv("PINECONE_INDEX_NAME")):
        return None
    try:
        from langchain_openai import OpenAIEmbeddings
        from langchain_pinecone import PineconeVectorStore

        if openai_key:
            os.environ["OPENAI_API_KEY"] = openai_key
        store = PineconeVectorStore(
            index_name=os.environ["PINECONE_INDEX_NAME"],
            embedding=OpenAIEmbeddings(model="text-embedding-3-small"),
        )

        @tool
        def knowledge_base(query: str) -> str:
            """Search the private knowledge base (vector store / RAG). Try this FIRST.
            Hybrid retrieval: if the query names a PEP number (e.g. 'PEP 621') it is
            looked up by exact metadata filter; otherwise it is a semantic concept
            search. Returns 'Label (url): text' lines, or NO_RESULTS when nothing
            matches (then fall back to web_search)."""
            docs = []
            m = _PEP_RE.search(query)
            if m:  # exact-number lookup — what pure vector search is weak at
                docs = store.similarity_search(query, k=3, filter={"pep": str(int(m.group(1)))})
            if not docs:  # concept / semantic path (and fallback if the number missed)
                docs = store.similarity_search(query, k=3)
            if not docs:
                return "NO_RESULTS: knowledge base has nothing relevant — fall back to web_search."
            lines = []
            for d in docs:
                pep = d.metadata.get("pep")
                title = d.metadata.get("title", "")
                url = d.metadata.get("source", "")
                label = f"PEP {pep} — {title}".strip(" —") if pep else "document"
                lines.append(f"- {label} <{url}>: {d.page_content[:400]}")
            return "\n".join(lines)

        return knowledge_base
    except Exception as exc:  # noqa: BLE001 - Pinecone is best-effort
        _warn(
            f"knowledge_base disabled despite Pinecone keys: {exc} (try `uv sync --extra pinecone`)"
        )
        return None


def _web_search_tool():
    """Tavily web search wrapped under a stable ``web_search`` name — the fallback."""
    if not os.getenv("TAVILY_API_KEY"):
        return None
    try:
        from langchain_tavily import TavilySearch

        tavily = TavilySearch(max_results=3)

        @tool
        def web_search(query: str) -> str:
            """Search the public web (Tavily). Use when the knowledge base lacks the
            answer. Returns 'Title (url): snippet' lines."""
            res = tavily.invoke({"query": query})
            results = res.get("results", []) if isinstance(res, dict) else []
            if not results:
                return "No web results."
            return "\n".join(
                f"- {r.get('title', '')} <{r.get('url', '')}>: {(r.get('content') or '')[:200]}"
                for r in results
            )

        return web_search
    except Exception as exc:  # noqa: BLE001 - Tavily optional
        _warn(f"web_search disabled despite TAVILY_API_KEY: {exc} (try `uv sync --extra search`)")
        return None


def build_tools(openai_key: str | None) -> list:
    """Priority order: knowledge_base (RAG) → web_search (Tavily) → Wikipedia.

    RAG and web search each appear only when their keys are configured; Wikipedia
    is always available as the final fallback.
    """
    tools: list = []
    kb = _knowledge_base_tool(openai_key)
    if kb is not None:
        tools.append(kb)
    web = _web_search_tool()
    if web is not None:
        tools.append(web)
    tools += [search_wikipedia, get_wikipedia_page]
    return tools


def tool_schemas(tools: list) -> list[dict]:
    """The ``tools`` array (name + description + params) bound to the LLM."""
    return [convert_to_openai_tool(t) for t in tools]
