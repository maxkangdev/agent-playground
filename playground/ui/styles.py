"""Centralized styling. One static CSS block (no dynamic content → injection-safe).

We rely on native Streamlit components and stable ``data-testid`` selectors, and
only add restrained polish: neutral surfaces, subtle borders, monospace for code.
"""

from __future__ import annotations

import streamlit as st

_CSS = """
<style>
:root {
  --bg: #f6f7f9;
  --surface: #ffffff;
  --border: #e5e7eb;
  --text: #1f2937;
  --muted: #6b7280;
  --accent: #4f46e5;
}
[data-testid="stAppViewContainer"] { background: var(--bg); }
[data-testid="stSidebar"] { background: var(--surface); border-right: 1px solid var(--border); }
[data-testid="stSidebar"] .stButton button { text-align: left; justify-content: flex-start; }

/* Tighten default vertical rhythm a little */
[data-testid="stVerticalBlock"] { gap: 0.7rem; }
h1 { font-size: 1.6rem !important; }
h2 { font-size: 1.2rem !important; }
h3 { font-size: 1.02rem !important; }

/* Bordered containers read as cards */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--surface);
  border-radius: 10px;
}

/* Monospace surfaces for code / JSON */
code, pre, .stCode { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
</style>
"""


def inject() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


# status -> (streamlit badge color, label)
STATUS_TONE = {
    "completed": ("green", "completed"),
    "running": ("blue", "running"),
    "failed": ("red", "failed"),
    "stopped": ("orange", "stopped"),
    "idle": ("gray", "idle"),
    "pending": ("gray", "pending"),
    "revised": ("violet", "revised"),
    "skipped": ("gray", "skipped"),
}


def status_badge(status: str) -> str:
    color, label = STATUS_TONE.get(status, ("gray", status))
    return f":{color}-badge[{label}]"
