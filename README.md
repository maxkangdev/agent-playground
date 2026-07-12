# Agent Architecture Playground

**Six LLM agent architectures on one shared runtime — a visual playground that
shows *how* each one plans, uses tools, and self-corrects, not just the final answer.**

<img src="assets/overview.png" alt="Overview" width="820">

## Agents

| Architecture | Flow | Stack |
|---|---|---|
| **Single LLM** | `input → structured output` | `Pydantic` |
| **Tool Calling** | `decide → call tool → answer` | `LangGraph` |
| **ReAct** | `act → observe → repeat` | `LangGraph` · `Pinecone` · `Tavily` |
| **Plan-and-Execute** | `plan → execute → validate → replan` | `Pydantic` · `LangChain` |
| **Reflection** | `draft → critique → revise` | `LangGraph` |
| **Reflexion** | `answer → reflect → search → revise` | `Tavily` |

Python · Streamlit · LangGraph / LangChain · OpenAI · LangSmith.

## Demos

**Single LLM** — review → structured sentiment JSON

<img src="assets/single_llm.gif" width="760">

**Tool Calling** — picks a tool, runs it, answers

<img src="assets/tool_calling.gif" width="760">

**ReAct** — one action / observation per step, with cited sources

<img src="assets/react_1.gif" width="760">

<details><summary>ReAct — fallback to web search</summary><br>

<img src="assets/react_2.gif" width="760">

</details>

**Plan-and-Execute** — a request-specific plan, executed and validated

<img src="assets/plan_and_execute.gif" width="760">

**Reflection** — draft → critique → revise

<img src="assets/reflection.gif" width="760">

**Reflexion** — reflect → web search → cited revision

<img src="assets/reflexion_1.gif" width="760">

<details><summary>Reflexion — iterations + citations</summary><br>

<img src="assets/reflexion_2.gif" width="760">
<img src="assets/reflexion_3.gif" width="760">

</details>

## Run locally

```bash
git clone https://github.com/maxkangdev/agent-playground
cd agent-playground
cp .env.example .env          # add OPENAI_API_KEY
uv sync
uv run streamlit run streamlit_app.py
```

Optional keys: `TAVILY_API_KEY` (web search) · `PINECONE_API_KEY` (RAG) ·
`LANGSMITH_API_KEY` (tracing). Weather, currency, and Wikipedia need no key.

---

**How it works & design decisions →** [`ARCHITECTURE.md`](ARCHITECTURE.md)
