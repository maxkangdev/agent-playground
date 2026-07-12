"""Deterministic tool functions + mock datasets for the Travel agent (Tokyo).

Every tool has the SAME shape — ``def tool(state: PlanState) -> dict`` — so the Python
Executor can call any of them uniformly. Each tool reads what it needs from
``state["constraints"]`` (and prior results), writes its result back into ``state``,
and returns a small result dict. No LLM calls happen here — this is the plain,
deterministic layer the Planner orchestrates.

Prices are fixed sample values in KRW, not live availability or fares.
"""

from __future__ import annotations

from typing import Any

from playground.agents.plan_execute.state import PlanState

# --------------------------------------------------------------------------- #
# Mock datasets
# --------------------------------------------------------------------------- #
FLIGHTS: list[dict[str, Any]] = [
    {"airline": "Air Seoul", "route": "ICN→NRT", "round_trip_krw": 320_000},
    {"airline": "Korean Air", "route": "ICN→HND", "round_trip_krw": 410_000},
]

HOTELS: list[dict[str, Any]] = [
    {"name": "Shinjuku Business Hotel", "area": "Shinjuku", "per_night_krw": 95_000},
    {"name": "Asakusa Riverside Inn", "area": "Asakusa", "per_night_krw": 78_000},
    {"name": "Ginza Capsule Stay", "area": "Ginza", "per_night_krw": 64_000},
]

ATTRACTIONS: list[dict[str, Any]] = [
    {"name": "Senso-ji Temple", "area": "Asakusa", "fee_krw": 0},
    {"name": "TeamLab Planets", "area": "Toyosu", "fee_krw": 32_000},
    {"name": "Shibuya Sky", "area": "Shibuya", "fee_krw": 20_000},
    {"name": "Meiji Shrine", "area": "Harajuku", "fee_krw": 0},
    {"name": "Tokyo Skytree", "area": "Sumida", "fee_krw": 21_000},
    {"name": "Ueno Park & Museums", "area": "Ueno", "fee_krw": 6_000},
    {"name": "Akihabara Electric Town", "area": "Akihabara", "fee_krw": 0},
    {"name": "Odaiba Seaside", "area": "Odaiba", "fee_krw": 0},
    {"name": "Ghibli Museum", "area": "Mitaka", "fee_krw": 15_000},
]

RESTAURANTS: list[dict[str, Any]] = [
    {"name": "Sushi Dai", "area": "Toyosu", "cuisine": "sushi", "price_krw": 45_000},
    {"name": "Uobei Sushi", "area": "Shibuya", "cuisine": "sushi", "price_krw": 20_000},
    {"name": "Ichiran Ramen", "area": "Shibuya", "cuisine": "ramen", "price_krw": 12_000},
    {"name": "Afuri Ramen", "area": "Harajuku", "cuisine": "ramen", "price_krw": 13_000},
    {"name": "Tsuta Soba", "area": "Sugamo", "cuisine": "ramen", "price_krw": 15_000},
    {"name": "Sukiyabashi Jiro", "area": "Ginza", "cuisine": "sushi", "price_krw": 90_000},
]

TRANSPORT_PER_DAY_KRW = 12_000  # subway/bus day estimate


def _area_match(query: str, area: str) -> bool:
    q, a = query.lower(), area.lower()
    return q in a or a in q


# --------------------------------------------------------------------------- #
# Tool functions (deterministic; each reads/writes `state`)
# --------------------------------------------------------------------------- #
def select_transport(state: PlanState) -> dict:
    """Pick the cheapest round-trip flight in the dataset."""
    flight = min(FLIGHTS, key=lambda f: f["round_trip_krw"])
    state["transport"] = flight
    return flight


def select_hotel(state: PlanState) -> dict:
    """Pick a hotel — near the preferred area / meeting location if given, else cheapest."""
    c = state["constraints"]
    area = c.get("preferred_area") or c.get("meeting_location")
    hotel = None
    if area:
        hotel = next((h for h in HOTELS if _area_match(area, h["area"])), None)
    if hotel is None:
        hotel = min(HOTELS, key=lambda h: h["per_night_krw"])
    state["hotel"] = hotel
    return hotel


def select_attractions(state: PlanState) -> dict:
    """Pick attractions matching preferences, up to days × max_attractions_per_day."""
    c = state["constraints"]
    prefs = [p.lower() for p in c.get("preferences", [])]
    limit = max(c["days"] * c["max_attractions_per_day"], 1)
    picks = ATTRACTIONS
    if prefs:
        matched = [
            a
            for a in ATTRACTIONS
            if any(p in a["name"].lower() or p in a["area"].lower() for p in prefs)
        ]
        picks = matched or ATTRACTIONS
    result = picks[:limit]
    state["attractions"] = result
    state.setdefault("selected_places", []).extend(result)
    return {"selected": [a["name"] for a in result]}


def select_restaurants(state: PlanState) -> dict:
    """Pick restaurants matching cuisine preferences and preferred area."""
    c = state["constraints"]
    prefs = [p.lower() for p in c.get("preferences", [])]
    area = c.get("preferred_area")
    picks = RESTAURANTS
    if prefs:
        matched = [
            r
            for r in RESTAURANTS
            if any(p in r["cuisine"] or p in r["name"].lower() for p in prefs)
        ]
        picks = matched or RESTAURANTS
    if area:
        picks = [r for r in picks if _area_match(area, r["area"])] or picks
    limit = max(c["days"] * 2, 2)
    result = picks[:limit]
    state["restaurants"] = result
    state.setdefault("selected_places", []).extend(result)
    return {"selected": [r["name"] for r in result]}


def group_places_by_area(state: PlanState) -> dict:
    """Group the selected places by area (to minimize cross-area travel)."""
    grouped: dict[str, list] = {}
    for place in state.get("selected_places", []):
        grouped.setdefault(place["area"], []).append(place)
    state["grouped_places"] = grouped
    return {area: [p["name"] for p in items] for area, items in grouped.items()}


def build_itinerary(state: PlanState) -> dict:
    """Split the selected places across days, ≤ max_attractions_per_day per day.

    If places were grouped by area, keep same-area places adjacent so each day
    stays in one neighborhood.
    """
    c = state["constraints"]
    per_day = max(c["max_attractions_per_day"], 1)
    days = max(c["days"], 1)
    if state.get("grouped_places"):
        places = [p for items in state["grouped_places"].values() for p in items]
    else:
        places = list(state.get("selected_places", []))

    itinerary: list[dict[str, Any]] = []
    idx = 0
    for day in range(1, days + 1):
        itinerary.append({"day": day, "places": places[idx : idx + per_day]})
        idx += per_day
    itinerary = [d for d in itinerary if d["places"]] or [{"day": 1, "places": []}]
    state["itinerary"] = itinerary
    return {f"Day {d['day']}": [p["name"] for p in d["places"]] for d in itinerary}


def calculate_budget(state: PlanState) -> dict:
    """Total the cost from transport, hotel, local transport, attractions, and food."""
    c = state["constraints"]
    transport = (state.get("transport") or {}).get("round_trip_krw", 0)
    hotel = (state.get("hotel") or {}).get("per_night_krw", 0) * c["nights"]
    local = TRANSPORT_PER_DAY_KRW * c["days"]
    attractions = sum(a.get("fee_krw", 0) for a in state.get("attractions", []))
    food = sum(r.get("price_krw", 0) for r in state.get("restaurants", []))
    cost = {
        "transport_krw": transport,
        "hotel_krw": hotel,
        "local_transport_krw": local,
        "attractions_krw": attractions,
        "food_krw": food,
        "total_krw": transport + hotel + local + attractions + food,
    }
    state["cost"] = cost
    return cost


def validate_constraints(state: PlanState) -> dict:
    """Check the assembled trip against the user's constraints (deterministic rules)."""
    c = state["constraints"]
    violations: list[dict] = []
    checks: list[dict] = []

    total_cost = state.get("cost", {}).get("total_krw")
    if total_cost is not None:
        budget_ok = total_cost <= c["budget_krw"]
        checks.append(
            {
                "rule": f"총예산 ≤ {c['budget_krw']:,}원",
                "passed": budget_ok,
                "detail": f"총비용 {total_cost:,}원",
            }
        )
        if not budget_ok:
            msg = f"총비용 {total_cost:,}원이 예산 {c['budget_krw']:,}원을 초과합니다."
            violations.append({"type": "budget_exceeded", "message": msg})

    itinerary = state.get("itinerary", [])
    per_day = max(c["max_attractions_per_day"], 1)
    daily_ok = all(len(day.get("places", [])) <= per_day for day in itinerary)
    checks.append({"rule": f"하루 방문 장소 ≤ {per_day}곳", "passed": daily_ok})
    if not daily_ok:
        violations.append(
            {"type": "daily_limit_exceeded", "message": "하루 방문 장소 제한을 초과했습니다."}
        )

    if c.get("wants_attractions") is False:
        no_attr = not state.get("attractions")
        checks.append({"rule": "관광지 제외 요청 준수", "passed": no_attr})
        if not no_attr:
            violations.append(
                {
                    "type": "unwanted_attractions",
                    "message": "사용자가 관광지를 원하지 않았지만 관광지가 포함되었습니다.",
                }
            )

    state["violations"] = violations
    state["validation_checks"] = checks
    return {"passed": not violations, "checks": checks, "violations": violations}
