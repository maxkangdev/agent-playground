from __future__ import annotations

import pytest
from playground.agents.single_llm.agent import ReviewAnalysis
from playground.agents.single_llm.prompts import SYSTEM, user_prompt


def test_review_analysis_validates_sentiment() -> None:
    m = ReviewAnalysis(
        sentiment="positive", summary="s", positive_aspects=["a"], negative_aspects=[]
    )
    assert m.sentiment == "positive"
    with pytest.raises(ValueError):
        ReviewAnalysis(sentiment="great", summary="s", positive_aspects=[], negative_aspects=[])


def test_user_prompt_embeds_review() -> None:
    assert "battery drains fast" in user_prompt("battery drains fast")
    assert "analyst" in SYSTEM.lower()
