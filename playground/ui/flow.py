"""Architecture flow diagrams (graphviz). One shape per architecture.

Every diagram shares the same node style; only the *shape of the flow* differs.
Nodes are type-coded: llm=#e0e7ff, tool=#fef9c3, decision=#f3e8ff,
output=#dcfce7, input=#eef2f7 — and each label names the step AND its kind.
"""

from __future__ import annotations

import streamlit as st

from playground.core.events import ArchitectureType
from playground.core.registry import ArchitectureSpec
from playground.core.runner import AgentRun

_NODE = 'node[shape=box style="rounded,filled" fontname=Helvetica color="#c7cbd1"];'

_DOT = {
    ArchitectureType.SINGLE_LLM: f"""
digraph {{ rankdir=LR; bgcolor="transparent"; {_NODE}
  i[label="user review\\n[INPUT]" fillcolor="#eef2f7"];
  p[label="build prompt\\n[DECISION]" fillcolor="#f3e8ff"];
  m[label="LLM generates JSON\\n[LLM]" fillcolor="#e0e7ff"];
  v[label="validate schema\\n[DECISION]" fillcolor="#f3e8ff"];
  o[label="structured result\\n[OUTPUT]" fillcolor="#dcfce7"];
  i->p->m->v->o; }}
""",
    ArchitectureType.TOOL_CALLING: f"""
digraph {{ rankdir=LR; bgcolor="transparent"; {_NODE}
  i[label="user request\\n[INPUT]" fillcolor="#eef2f7"];
  a[label="agent (LLM)\\n[LLM]" fillcolor="#e0e7ff"];
  t[label="ToolNode: run tools\\n[TOOL]" fillcolor="#fef9c3"];
  o[label="final answer\\n[OUTPUT]" fillcolor="#dcfce7"];
  i->a; a->t[label="tool calls"]; t->a[label="results"]; a->o[label="no tool calls"]; }}
""",
    ArchitectureType.REACT: f"""
digraph {{ rankdir=LR; bgcolor="transparent"; {_NODE}
  s[label="decide\\n[LLM]" fillcolor="#e0e7ff"];
  a[label="act: call tool\\n[TOOL]" fillcolor="#fef9c3"];
  o[label="observe result\\n[DECISION]" fillcolor="#f3e8ff"];
  f[label="final answer\\n[LLM → OUTPUT]" fillcolor="#dcfce7"];
  s->a[label="use tool"]; a->o; o->s[label="next action"]; s->f[label="have answer"]; }}
""",
    ArchitectureType.PLAN_EXECUTE: f"""
digraph {{ rankdir=LR; bgcolor="transparent"; {_NODE}
  x[label="extract constraints\\n[LLM]" fillcolor="#e0e7ff"];
  p[label="dynamic planner\\n[LLM]" fillcolor="#e0e7ff"];
  e[label="execute step\\n[TOOL/data]" fillcolor="#fef9c3"];
  v[label="validate\\n[DECISION]" fillcolor="#f3e8ff"];
  r[label="re-plan\\n[LLM]" fillcolor="#e0e7ff"];
  d[label="final plan\\n[OUTPUT]" fillcolor="#dcfce7"];
  x->p; p->e; e->v; v->r[label="fail"]; r->e; v->d[label="pass"]; }}
""",
    ArchitectureType.REFLECTION: f"""
digraph {{ rankdir=LR; bgcolor="transparent"; {_NODE}
  g[label="draft email\\n[LLM]" fillcolor="#e0e7ff"];
  c[label="critique\\n[LLM]" fillcolor="#e0e7ff"];
  rv[label="revise email\\n[LLM]" fillcolor="#e0e7ff"];
  d[label="final email\\n[OUTPUT]" fillcolor="#dcfce7"];
  g->c; c->d[label="approved"]; c->rv[label="needs work"]; rv->c; }}
""",
    ArchitectureType.REFLEXION: f"""
digraph {{ rankdir=LR; bgcolor="transparent"; {_NODE}
  a[label="actor: answer\\n+ reflect [LLM]" fillcolor="#e0e7ff"];
  s[label="web search\\n[TOOL/Tavily]" fillcolor="#fef9c3"];
  rv[label="revisor:\\nrevise + cite [LLM]" fillcolor="#e0e7ff"];
  d[label="cited answer\\n[OUTPUT]" fillcolor="#dcfce7"];
  a->s[label="queries"]; s->rv[label="evidence"]; rv->s[label="more?"]; rv->d[label="done"]; }}
""",
}


def flow_legend() -> None:
    """Shared legend explaining the type-coded nodes used in every flow diagram."""
    st.markdown(
        ":blue-badge[LLM step] &nbsp;:orange-badge[Tool / deterministic] &nbsp;"
        ":violet-badge[Decision / observe] &nbsp;:green-badge[Output] &nbsp;:gray-badge[Input]"
    )


def render_flow(spec: ArchitectureSpec, run: AgentRun | None) -> None:
    st.markdown("**Architecture flow**")
    flow_legend()
    st.graphviz_chart(_DOT[spec.type], width="stretch")
