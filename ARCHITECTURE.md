# ARCHITECTURE.md — Agent Architecture Playground

How the playground is built and what each of the six architectures actually
demonstrates. Educational repo: the goal is that you can open one agent's
`run()` and follow its whole control flow.

> Not committed to git (design doc), per repo convention.

---

## 1. High-level system

```mermaid
flowchart LR
    User([User]) --> App[streamlit_app.py]
    App --> Sidebar[ui/sidebar.py<br/>nav + model]
    App --> Page[ui/arch_page.py]
    Page -->|build_context| Session[ui/session.py]
    Page -->|execute_run| Runner[core/runner.py]
    Runner -->|get_spec| Registry[core/registry.py]
    Registry -->|spec.run| Agent[agents/&lt;x&gt;/agent.py]
    Agent -->|yields AgentEvent| Runner
    Runner -->|AgentRun| Page
    Page --> Flow[ui/flow.py]
    Page --> Trace[ui/trace_renderer.py]
    Page --> Result[ui/result_renderer.py]
    Page --> Debug[ui/debug_panel.py]
    Runner -.LangSmith parent trace.-> LS[(LangSmith)]
```

**Layers**
- `playground/core/` — shared framework: `events` (AgentEvent/Emitter/metrics),
  `runner` (drives a run, normalizes errors, wraps one LangSmith parent trace),
  `context` (builds `ChatOpenAI`), `registry` (spec + registration), `config`
  (`.env` settings).
- `playground/agents/<x>/` — one self-contained architecture each. Shared graph
  helpers in `agents/_langgraph.py`; nothing architecture-specific is centralized.
- `playground/ui/` — pure Streamlit; reads `AgentRun`, never executes.

---

## 2. Shared runtime responsibilities

| Concern | Where | Note |
|---|---|---|
| Build the LLM | `core/context.py` `chat_model()` | Only place that constructs `ChatOpenAI`; raises a clear error if no key. |
| Event vocabulary | `core/events.py` `Emitter` | Semantic helpers (`llm_start`, `tool_end`, `plan`, `reflection`, …) so agents read as a story. |
| Run the agent | `core/runner.py` `execute_run` | Drives the generator, collects events into `AgentRun`, converts any exception into a `run_failed` event, wraps everything in one LangSmith parent trace. |
| Register agents | `core/registry.py` | Each `agents/<x>/__init__.py` imports its `spec.SPEC`; `_load_agents()` imports all six. |
| Message helpers | `agents/_langgraph.py` | `serialize_messages` / `token_usage` / `message_text` (shared by the two graph agents). |

---

## 3. Agent lifecycle & event flow

```mermaid
sequenceDiagram
    participant P as arch_page
    participant R as runner.execute_run
    participant A as agent.run() (generator)
    P->>R: execute_run(arch, input, ctx)
    R->>A: spec.run(input, ctx, emitter)
    loop each step
        A-->>R: yield AgentEvent (run_started / llm / tool / … )
        R->>R: append to AgentRun, update status on terminal
    end
    A-->>R: yield run_completed | run_failed | run_stopped
    R-->>P: AgentRun (events, result, metrics, langsmith_url)
```

Every run starts with `run_started` and ends with exactly one terminal event
(`run_completed` / `run_failed` / `run_stopped`). Metrics (`aggregate_metrics`)
are derived from the stream. Events never carry hidden chain-of-thought — only
short, user-facing activity plus the exact prompt/output in the debug panel.

---

## 4. The six architectures

Each `run()` is a plain generator of events. Decision point, state, LLM/tool
calls, and stop condition are listed so you can map code → concept.

### Single LLM — `single_llm/agent.py`
```mermaid
flowchart LR
    I([review]) --> L[LLM.with_structured_output] --> O([ReviewAnalysis])
```
One structured-output call. No tools, no loop. Stop: after the call. The baseline.

### Tool Calling — `tool_calling/agent.py`
```mermaid
flowchart LR
    I([request]) --> A[agent LLM]
    A -->|tool calls| T[ToolNode]
    T -->|results| A
    A -->|no tool calls| O([answer])
```
LangGraph `agent ↔ tools`. Decision: `route()` (any tool calls?). State:
`MessagesState`. Stop: model answers with no tool calls.

### ReAct — `react/agent.py`
```mermaid
flowchart LR
    D[decide LLM] -->|one action| Act[tool]
    Act --> Obs[observe]
    Obs --> D
    D -->|have answer / budget| F([final answer])
```
One action per iteration, chosen from the latest observation. Tool priority:
knowledge_base (RAG) → web_search → Wikipedia. Stop: model answers, **or** the
`max_iterations` budget forces a no-tools final call, **or** `GraphRecursionError`
→ graceful partial. Citations parsed in `react/citations.py`.

### Plan-and-Execute — `plan_execute/{planner,executor,tools,state}.py`
```mermaid
flowchart LR
    C[extract constraints<br/>LLM] --> P[dynamic planner<br/>LLM → ExecutionPlan]
    P --> E[Python executor<br/>dispatch by step.tool]
    E --> Tools[deterministic tools]
    Tools --> V[validate step]
    V -->|violations| RP[replanner LLM<br/>once]
    RP --> E
    V -->|ok| O([final plan])
```
Two separate LLM calls (extract, plan) + a plain-Python executor. The **planner
creates a request-specific plan** (no hardcoded constant); the **executor is a
readable dispatcher** (`TOOL_HANDLERS[step.tool](state)`), not a black box.
`validate_constraints` is a real plan step. Stop: plan done → `run_completed`, or
unsatisfiable → `run_failed`; replan capped at once.

### Reflection — `reflection/agent.py`
```mermaid
flowchart LR
    G[generate_initial_draft] --> C[critique_draft]
    C -->|needs work| Rv[revise_draft]
    Rv --> C
    C -->|APPROVED / budget| O([final email])
```
Pure self-critique (LLM-as-critic, **no tools**). Named nodes:
`generate_initial_draft` → `critique_draft` → `revise_draft`. Stop: reviewer
replies `APPROVED`, or revision budget.

### Reflexion — `reflexion/agent.py`
```mermaid
flowchart LR
    Act[actor: answer + reflect<br/>+ search queries] --> S[web_search Tavily]
    S --> Rev[revisor: revise + cite]
    Rev -->|more research?| S
    Rev -->|done / budget| O([cited answer])
```
Iterative improvement grounded in **external evidence**. Each round: answer +
structured reflection (`missing`/`superfluous`) + search queries → Tavily search →
revise with citations. Stop: converged (empty queries / nothing missing /
unchanged answer) or budget.

---

## 5. Planner vs Executor vs Tool (Plan-and-Execute)

- **Planner (LLM)** — decides *which* tools run and *in what order* for this
  request (`ExecutionPlan` structured output; `PlanStep.tool` is a `Literal`, so it
  can only pick registered tools).
- **Executor (Python)** — reads `plan.steps` and calls the matching handler. Makes
  **no decisions**, chooses no tools, never re-plans. This boundary is the whole
  point: the *intelligence* is in the plan, the *execution* is deterministic.
- **Tools (Python)** — deterministic dataset operations, all `def t(state: PlanState) -> dict`.

---

## 6. Reflection vs Reflexion

| | Reflection | Reflexion |
|---|---|---|
| Loop | draft → critique → revise | answer → reflect → **search** → revise |
| External info | none (model only) | **Tavily web search** each round |
| Output | free-text critique | structured `missing`/`superfluous` + queries + **citations** |
| Stop | reviewer `APPROVED` / budget | converged / budget |
| Fits | improving writing/style | factual answers that improve with research |

Reflection is pure self-assessment; Reflexion adds a **tool step** that grounds
each revision in fresh evidence.

---

## 7. Tool Calling vs ReAct

Both are `agent ↔ tools` loops. The distinction is behavioral (and documented in
each module's docstring): **Tool Calling** makes decisive — possibly several —
tool calls per turn and synthesizes; **ReAct** deliberately takes **one** action
per step, chosen from its latest observation, and repeats. They're kept as
separate architectures because they teach different points.

---

## 8. Streamlit trace vs LangSmith

- **Streamlit trace** (`ui/trace_renderer.py`) — concise and *educational*: it shows
  the shape of the architecture (iterations, plan steps, revision rounds), not raw
  payloads.
- **Debug panel** (`ui/debug_panel.py`) — collapsed: exact tool schemas, per-event
  raw input/output, and a deep link to LangSmith.
- **LangSmith** — detailed observability (nested runs, tokens, latency). The runner
  wraps each run in one parent trace so all LLM calls nest under a single tree.

The playground does **not** try to replicate LangSmith inside Streamlit.

---

## 9. Deliberate simplifications

- **Datasets, not live APIs** for travel (no free flights/hotels API) — the "real"
  part is the LLM turning free text into a validated plan.
- **One replan** in Plan-and-Execute (teaching clarity, not exhaustive search).
- **Teaching-grade** convergence heuristics (Reflexion) and budget caps (ReAct).
- **Optional tools degrade gracefully**: no Tavily/Pinecone key → those tools are
  simply omitted (ReAct) or return empty (Reflexion), never a crash.
- Structured output + `Literal` tool names mean the planner can't invent tools.
