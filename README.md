# Agent Architecture Playground

**A visual Streamlit playground that implements six LLM agent architectures on one
shared event-driven runtime — showing *how* each one plans, calls tools, and
self-corrects, not just the final answer.**

<img src="assets/overview.png" alt="Overview — the six architectures and how they differ" width="820">


## Agents

| Architecture (in-app agent) | What it does | Techniques & stack |
|---|---|---|
| **Single LLM** · Product Review Analyzer | One model call → validated review analysis | `ChatOpenAI.with_structured_output` (Pydantic); no tools, no loop |
| **Tool Calling** · Weather & Currency Assistant | Model picks a tool, runs it, answers | LangGraph `bind_tools` + `ToolNode`; live Open-Meteo & Frankfurter (httpx), AST-safe calculator |
| **ReAct** · Developer Research Agent | One action → observation per step, until it can answer | LangGraph `agent ↔ ToolNode` loop + iteration budget; tool priority **Pinecone RAG → Tavily → Wikipedia** |
| **Plan-and-Execute** · Travel Agent | LLM plans the steps; Python executes; validate + optional replan | 2× structured-output (Pydantic `Constraints`/`ExecutionPlan`); deterministic tool dispatch; one repair-replan on failure |
| **Reflection** · Self-Improving Email Writer | Draft → critique → revise, until approved | LangGraph `StateGraph`, LLM-as-critic (no tools), LCEL chains |
| **Reflexion** · Research Agent | Answer → reflect → **web search** → revise + cite | Structured-output reflection + Tavily search; converges on self-reflection with citations |

**Shared across all:** Python 3.12 · Streamlit · Pydantic · LangGraph / LangChain ·
OpenAI · LangSmith (optional tracing).

## Demos

Each clip shows the **execution trace** — the decisions, not just the final answer.

**Single LLM** — one structured-output call → sentiment + validated JSON.

<img src="assets/single_llm.gif" alt="Single LLM run" width="760">

**Tool Calling** — the model's tool decision, the tool result, then the answer.

<img src="assets/tool_calling.gif" alt="Tool Calling run" width="760">

**ReAct** — one action → observation per iteration; RAG-first tool priority with cited sources.

<img src="assets/react_1.gif" alt="ReAct run" width="760">

<details><summary>More ReAct (fallback to web search)</summary><br>

<img src="assets/react_2.gif" alt="ReAct falling back to web search" width="760">

</details>

**Plan-and-Execute** — a request-specific plan, deterministic execution, and constraint validation.

<img src="assets/plan_and_execute.gif" alt="Plan-and-Execute run" width="760">

**Reflection** — draft → critique → revised draft (with a diff).

<img src="assets/reflection.gif" alt="Reflection run" width="760">

**Reflexion** — self-reflection (missing / superfluous) + web search + a cited revision.

<img src="assets/reflexion_1.gif" alt="Reflexion run" width="760">

<details><summary>More Reflexion (iterations + citations)</summary><br>

<img src="assets/reflexion_2.gif" alt="Reflexion iteration" width="760">

<img src="assets/reflexion_3.gif" alt="Reflexion citations" width="760">

</details>

## How it works

Every agent is a generator that yields one shared `AgentEvent` stream
(`run_started → llm/tool/plan/step/reflection/… → run_completed|failed`). The
runner collects it into an `AgentRun`, normalizes errors into events, and wraps the
run in a single LangSmith parent trace. One set of renderers then displays every
architecture, so the UI shows the *shape* of each run — iterations, plan steps,
revision rounds — while LangSmith holds the detailed traces.

Deep dive with diagrams: [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Local setup

Not publicly hosted — some demos call third-party model/search/tracing APIs that
need your own keys. Uses [`uv`](https://docs.astral.sh/uv/) + `pyproject.toml`.

```bash
git clone <repository-url>
cd agent-playground
cp .env.example .env                      # then add OPENAI_API_KEY
uv sync                                    # core deps
uv run streamlit run streamlit_app.py      # → http://localhost:8501
```

Optional tools (web search + RAG):

```bash
uv sync --extra search --extra pinecone
uv run python -m playground.agents.react.ingest --limit 60   # seed ReAct's PEP knowledge base
```

| Key | Needed for |
|---|---|
| `OPENAI_API_KEY` | **Required** — every agent's LLM (+ RAG embeddings) |
| `TAVILY_API_KEY` | Web search in ReAct & Reflexion (both degrade without it) |
| `PINECONE_API_KEY` + `PINECONE_INDEX_NAME` | ReAct's knowledge-base (RAG) tool |
| `LANGSMITH_API_KEY` + `LANGSMITH_TRACING=true` | **Optional** tracing (local runs work with it off) |

Weather, currency, and Wikipedia are real and need **no key**.

<details>
<summary>Run with Docker / pip</summary>

```bash
# Docker
docker build -t agent-playground .
docker run --rm -p 8501:8501 --env-file .env agent-playground

# pip
pip install -e ".[search,pinecone]" && streamlit run streamlit_app.py
```
</details>

## Tests

```bash
uv run pytest -q        # offline tests (fakes; no paid API calls)
uv run ruff check .
uv run mypy playground
```

---

Educational and portfolio project. Architecture details: [`ARCHITECTURE.md`](ARCHITECTURE.md).
