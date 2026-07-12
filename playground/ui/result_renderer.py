"""Final-result rendering — one bespoke view per architecture.

Pure Streamlit reading only ``run.result``. Each ``_result_*`` shows the artifact
that architecture produces (structured analysis, cited answer, itinerary, email …).
"""

from __future__ import annotations

import streamlit as st

from playground.core.events import ArchitectureType
from playground.core.registry import ArchitectureSpec
from playground.core.runner import AgentRun
from playground.ui.styles import status_badge
from playground.ui.trace_renderer import SAMPLE_DATA_NOTE

# source type -> (badge color, material icon, human label)
_SOURCE_STYLE = {
    "kb": ("green", ":material/menu_book:", "Knowledge base"),
    "web": ("blue", ":material/public:", "Web"),
    "wikipedia": ("violet", ":material/article:", "Wikipedia"),
}


def render_result(spec: ArchitectureSpec, run: AgentRun) -> None:
    if not run.result:
        return
    st.markdown("#### Result")
    {
        ArchitectureType.SINGLE_LLM: _result_single,
        ArchitectureType.TOOL_CALLING: _result_tools,
        ArchitectureType.REACT: _result_react,
        ArchitectureType.PLAN_EXECUTE: _result_plan,
        ArchitectureType.REFLECTION: _result_reflection,
        ArchitectureType.REFLEXION: _result_reflexion,
    }[spec.type](run)


def _result_single(run: AgentRun) -> None:
    data = run.result.get("result", {})
    if not data:
        st.warning("No valid structured output was produced.")
        return
    sentiment = data.get("sentiment", "neutral")
    tone = {"positive": "green", "negative": "red"}.get(sentiment, "gray")
    with st.container(border=True):
        st.markdown(f"**Sentiment** :{tone}-badge[{sentiment}]")
        st.markdown(f"**Summary** — {data.get('summary', '')}")
        pos, neg = st.columns(2)
        pos.caption("Positive aspects")
        pos.markdown(
            " ".join(f":green-badge[{a}]" for a in data.get("positive_aspects", [])) or "—"
        )
        neg.caption("Negative aspects")
        neg.markdown(" ".join(f":red-badge[{a}]" for a in data.get("negative_aspects", [])) or "—")
    with st.expander("Final prompt (actual messages sent)"):
        st.caption("System message")
        st.code(run.result.get("system_prompt", ""), language="text")
        st.caption("User message")
        st.code(run.result.get("prompt", ""), language="text")
    with st.expander("Raw JSON"):
        st.json(data)


def _result_tools(run: AgentRun) -> None:
    st.success(run.result.get("answer", ""), icon=":material/check_circle:")
    st.caption(SAMPLE_DATA_NOTE)


def _result_react(run: AgentRun) -> None:
    verified = run.result.get("verified")
    answer = run.result.get("answer", "")
    if verified:
        st.success(answer, icon=":material/verified:")
    else:
        st.warning(answer, icon=":material/help:")

    sources = run.result.get("sources", [])
    if sources:
        st.markdown("**Sources**")
        for s in sources:
            color, icon, label = _SOURCE_STYLE.get(
                s.get("type", ""), ("gray", ":material/link:", "Source")
            )
            st.markdown(f":{color}-badge[{icon} {label}] [{s['label']}]({s['url']})")
    else:
        st.caption("No external sources were cited.")


def _result_plan(run: AgentRun) -> None:
    r = run.result
    hotel = (r.get("hotel") or {}).get("name")
    transport = (r.get("transport") or {}).get("route")
    meta = st.container(horizontal=True)
    if r.get("trip_type"):
        meta.markdown(f":violet-badge[{r['trip_type']}]")
    if transport:
        meta.markdown(f":gray-badge[:material/flight: {transport}]")
    if hotel:
        meta.markdown(f":gray-badge[:material/hotel: {hotel}]")

    itinerary = r.get("itinerary", {})
    has_places = any(items for items in itinerary.values())
    if has_places:
        st.markdown("**추천 일정 (day-by-day)**")
        cols = st.columns(max(len(itinerary), 1))
        for col, (day, items) in zip(cols, itinerary.items(), strict=False):
            with col.container(border=True):
                st.markdown(f"**{day}**")
                for item in items:
                    st.markdown(f"- {item}")

    # Recommendations (also shown when the itinerary itself is sparse).
    restaurants = r.get("restaurants", [])
    if restaurants:
        st.markdown("**추천 맛집**")
        row = st.container(horizontal=True)
        for rst in restaurants:
            tag = f" · {rst['cuisine']}" if rst.get("cuisine") else ""
            row.markdown(
                f":orange-badge[:material/restaurant: {rst['name']}] `{rst.get('area', '')}{tag}`"
            )
    attractions = r.get("attractions", [])
    if attractions and not has_places:
        st.markdown("**추천 관광지**")
        row = st.container(horizontal=True)
        for att in attractions:
            row.markdown(
                f":green-badge[:material/attractions: {att['name']}] `{att.get('area', '')}`"
            )

    cost = r.get("cost", {})
    if cost:
        st.markdown("**Cost breakdown** (sample prices, KRW)")
        a, b, c, d, e, f = st.columns(6)
        a.metric("Transport", f"{cost.get('transport_krw', 0):,}")
        b.metric("Hotel", f"{cost.get('hotel_krw', 0):,}")
        c.metric("Local", f"{cost.get('local_transport_krw', 0):,}")
        d.metric("Attractions", f"{cost.get('attractions_krw', 0):,}")
        e.metric("Food", f"{cost.get('food_krw', 0):,}")
        f.metric("Total", f"{cost.get('total_krw', 0):,}")
    for v in r.get("validations", []):
        badge = status_badge("completed" if v["passed"] else "failed")
        detail = f" ({v['detail']})" if v.get("detail") else ""
        st.markdown(f"{badge} {v['rule']}{detail}")
    st.caption(SAMPLE_DATA_NOTE)


def _result_reflection(run: AgentRun) -> None:
    approved = run.result.get("approved")
    revisions = run.result.get("revisions", 1)
    st.markdown(
        status_badge("completed" if approved else "revised")
        + (" reviewer approved" if approved else f" stopped at revision budget (v{revisions})")
    )
    st.caption("Final email")
    with st.container(border=True):
        st.markdown(run.result.get("final_email", ""))


def _result_reflexion(run: AgentRun) -> None:
    revisions = run.result.get("revisions", 1)
    st.markdown(status_badge("completed") + f" answer after {revisions} round(s)")
    with st.container(border=True):
        st.markdown(run.result.get("answer", ""))
    refs = run.result.get("references", [])
    if refs:
        st.markdown("**References**")
        for i, url in enumerate(refs, start=1):
            if isinstance(url, str) and url.startswith("http"):
                st.markdown(f"{i}. [{url}]({url})")
            else:
                st.markdown(f"{i}. {url}")
    else:
        st.caption("No citations (set TAVILY_API_KEY to ground revisions in web sources).")
