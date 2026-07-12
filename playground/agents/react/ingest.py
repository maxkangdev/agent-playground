"""Create the Pinecone index (if needed) and ingest a real knowledge base for the
ReAct RAG tool: the **Python Enhancement Proposals (PEPs)**.

Why PEPs? They are a real, authoritative, dev-relevant corpus whose details the
model misremembers — exactly where RAG beats both the model's memory and web
search. Ask "what does PEP 621 standardize?" and the agent answers from the
knowledge base; ask something off-corpus and it falls back to web search.

Prerequisites in ``.env``:
    OPENAI_API_KEY=...            # embeddings (text-embedding-3-small)
    PINECONE_API_KEY=...
    PINECONE_INDEX_NAME=agent-playground

Install the optional deps once:  ``uv sync --extra pinecone``

Usage:
    uv run python -m playground.agents.react.ingest                 # all PEPs
    uv run python -m playground.agents.react.ingest --limit 60      # first 60 PEPs
    uv run python -m playground.agents.react.ingest ./docs          # local .md/.txt/.rst

Sizing (well within the Pinecone free tier: 2GB storage / 2M write units):
    ~650 PEPs → ~8-15k chunks → <100 MB, a few hundred k write units.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from playground.core.config import get_settings  # noqa: F401 - imported for load_dotenv side effect

_EMBED_MODEL = "text-embedding-3-small"
_DIM = 1536  # text-embedding-3-small vector size
_PEPS_REPO = "https://github.com/python/peps.git"
_MAX_CHARS = 1000  # target chunk size


def _chunk(text: str, max_chars: int = _MAX_CHARS) -> list[str]:
    """Pack blank-line-separated paragraphs into ~``max_chars`` chunks.

    A single paragraph longer than ``max_chars`` (e.g. a big literal block or table
    in a PEP) is hard-split so no chunk can blow past the embedding token limit.
    """
    chunks: list[str] = []
    buf = ""
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        while len(para) > max_chars:  # hard-split oversized paragraphs
            if buf:
                chunks.append(buf)
                buf = ""
            chunks.append(para[:max_chars])
            para = para[max_chars:]
        if len(buf) + len(para) + 2 > max_chars and buf:
            chunks.append(buf)
            buf = para
        else:
            buf = f"{buf}\n\n{para}" if buf else para
    if buf:
        chunks.append(buf)
    return chunks


def _pep_meta(raw: str) -> tuple[str, str]:
    """Pull the PEP number and title from the RST header (``PEP:`` / ``Title:``)."""
    num = re.search(r"^PEP:\s*(\d+)", raw, re.MULTILINE)
    title = re.search(r"^Title:\s*(.+)", raw, re.MULTILINE)
    return (num.group(1) if num else "?"), (title.group(1).strip() if title else "")


def _pep_records(limit: int | None) -> list[tuple[str, str, dict]]:
    """Clone python/peps and turn each proposal into ``(id, chunk_text, metadata)``.

    IDs are deterministic (``pep-<num>-<chunk>``) so re-running upserts in place
    instead of creating duplicate vectors.
    """
    records: list[tuple[str, str, dict]] = []
    with tempfile.TemporaryDirectory() as tmp:
        print("Cloning python/peps (shallow)…")
        subprocess.run(
            ["git", "clone", "--depth", "1", _PEPS_REPO, tmp],
            check=True,
            capture_output=True,
        )
        files = sorted(Path(tmp, "peps").glob("pep-*.rst"))
        if limit:
            # NOTE: files are numeric-sorted, so this keeps the LOWEST-numbered PEPs.
            # A specific high PEP (e.g. 621) needs a full ingest (no --limit).
            files = files[:limit]
            print(f"--limit {limit}: ingesting the {len(files)} lowest-numbered PEPs only.")
        for path in files:
            raw = path.read_text(encoding="utf-8", errors="ignore")
            number, title = _pep_meta(raw)
            url = f"https://peps.python.org/pep-{int(number):04d}/" if number.isdigit() else ""
            for i, chunk in enumerate(_chunk(raw)):
                header = f"PEP {number} — {title}\n\n" if title else ""
                records.append(
                    (
                        f"pep-{number}-{i}",
                        header + chunk,
                        {"pep": number, "title": title, "source": url, "chunk": i},
                    )
                )
    peps = sorted({int(m["pep"]) for _, _, m in records if m["pep"].isdigit()})
    if peps:
        print(f"Covering PEPs {peps[0]}–{peps[-1]} ({len(peps)} proposals).")
    return records


def _file_records(root: Path) -> list[tuple[str, str, dict]]:
    exts = ("*.md", "*.txt", "*.rst")
    files = [root] if root.is_file() else [f for e in exts for f in root.glob(f"**/{e}")]
    records: list[tuple[str, str, dict]] = []
    for f in files:
        text = f.read_text(encoding="utf-8", errors="ignore").strip()
        for i, chunk in enumerate(_chunk(text)):
            records.append((f"{f.stem}-{i}", chunk, {"source": str(f), "chunk": i}))
    return records


def _ensure_index(index_name: str) -> None:
    from pinecone import Pinecone, ServerlessSpec

    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    if pc.has_index(index_name):
        dim = getattr(pc.describe_index(index_name), "dimension", None)
        if dim not in (None, _DIM):
            raise SystemExit(
                f"Index '{index_name}' has dimension {dim}, but this ingest uses "
                f"text-embedding-3-small ({_DIM}-dim). It was likely created by a different "
                f"embedding model or the Pinecone quickstart (an integrated index). Fix: delete "
                f"it (`pc.delete_index('{index_name}')`) or set PINECONE_INDEX_NAME to a new "
                f"name, then re-run this ingest so it creates a clean {_DIM}-dim index."
            )
        return
    print(f"Creating Pinecone index '{index_name}' (dim={_DIM}, cosine)…")
    pc.create_index(
        name=index_name,
        dimension=_DIM,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )


def main(argv: list[str]) -> int:
    settings = get_settings()
    index_name = os.getenv("PINECONE_INDEX_NAME")
    if not (settings.openai_api_key and os.getenv("PINECONE_API_KEY") and index_name):
        print("Set OPENAI_API_KEY, PINECONE_API_KEY and PINECONE_INDEX_NAME in .env first.")
        return 1

    limit: int | None = None
    path_arg: str | None = None
    if argv and argv[0] == "--limit":
        limit = int(argv[1])
    elif argv:
        path_arg = argv[0]

    records = _file_records(Path(path_arg)) if path_arg else _pep_records(limit)
    if not records:
        print("No documents to ingest.")
        return 1

    from langchain_openai import OpenAIEmbeddings
    from langchain_pinecone import PineconeVectorStore

    _ensure_index(index_name)
    store = PineconeVectorStore(
        index_name=index_name, embedding=OpenAIEmbeddings(model=_EMBED_MODEL)
    )
    ids = [r[0] for r in records]
    texts = [r[1] for r in records]
    metadatas = [r[2] for r in records]
    print(f"Embedding + upserting {len(texts)} chunks…")
    failed = 0
    for start in range(0, len(texts), 100):  # batch to keep requests small
        end = min(start + 100, len(texts))
        try:
            # async_req=False → synchronous upserts: each write is confirmed and the
            # free tier applies backpressure instead of silently dropping under burst.
            store.add_texts(
                texts[start:end],
                metadatas=metadatas[start:end],
                ids=ids[start:end],
                async_req=False,
            )
            print(f"  {end}/{len(texts)}")
        except Exception as exc:  # noqa: BLE001 - one bad batch shouldn't abort the run
            failed += end - start
            print(f"  batch {start}-{end} FAILED (continuing): {exc}")
    upserted = len(texts) - failed
    print(f"Sent {upserted} upserts, {failed} failed → '{index_name}'.")

    # Pinecone serverless indexes asynchronously, so describe_index_stats lags right
    # after a bulk upsert. Poll until it catches up so a premature count doesn't look
    # like data loss.
    import time

    from pinecone import Pinecone

    index = Pinecone(api_key=os.environ["PINECONE_API_KEY"]).Index(index_name)
    target = len(texts)
    print("Waiting for Pinecone to finish indexing (eventual consistency)…")
    total = 0
    for _ in range(30):  # up to ~2.5 min
        total = index.describe_index_stats().get("total_vector_count") or 0
        print(f"  indexed {total}/{target}")
        if total >= target * 0.99:
            break
        time.sleep(5)
    if total < target * 0.99:
        print("Still catching up — re-check the count in a minute; all writes were accepted.")
    print(f"Done. '{index_name}' reports {total} vectors.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
