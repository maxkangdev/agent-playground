"""In-process UI tests via Streamlit's AppTest (renders pages; does not run agents,
which would need an OpenAI key + network)."""

from __future__ import annotations

import pytest
from playground.core.events import ArchitectureType
from streamlit.testing.v1 import AppTest

APP = "streamlit_app.py"


def _run_button(at: AppTest, arch: str):
    return next((b for b in at.button if b.key == f"arch_{arch}_run"), None)


def test_overview_renders() -> None:
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("Agent Architecture Playground" in (m.value or "") for m in at.markdown)


@pytest.mark.parametrize("arch", [a.value for a in ArchitectureType])
def test_each_page_renders(arch: str) -> None:
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["page"] = arch
    at.run()
    assert not at.exception, at.exception
    assert _run_button(at, arch) is not None
