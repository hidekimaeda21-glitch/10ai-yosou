"""Tests for WIN5 race reuse and 3-tier combination/budget validation."""

from __future__ import annotations

import math

from src.agents import run_race_meeting
from src.gemini_client import MockGeminiClient
from src.sample_data import build_sample_races
from src.storage import default_learning_memory
from src.win5 import collect_win5_predictions, generate_win5_plans


def test_win5_reuses_overlapping_predictions_without_duplicate_llm_calls() -> None:
    races = build_sample_races()
    client = MockGeminiClient()
    memory = default_learning_memory()

    # Pre-run only 3 of the 5 WIN5 races (simulating overlap with 9R-12R)
    win5_races = sorted([r for r in races if r.is_win5], key=lambda r: r.win5_leg or 99)
    win5_ids = [r.race_id for r in win5_races]
    existing = {}
    for r in win5_races[:3]:
        existing[r.race_id] = run_race_meeting(r, client, memory)

    calls_before = len(client.call_history)
    assert calls_before == 30  # 3 races * 10 calls

    race_map = {r.race_id: r for r in races}
    collected = collect_win5_predictions(
        win5_race_ids=win5_ids,
        existing_predictions=existing,
        race_loader=lambda rid, leg: race_map[rid],
        client=client,
        learning_memory=memory,
    )
    assert len(collected) == 5
    # Only the 2 missing races should trigger 10AI meetings (20 calls, not 50)
    assert len(client.call_history) - calls_before == 20


def test_win5_generates_3_plans_with_exact_combination_math() -> None:
    races = build_sample_races()
    client = MockGeminiClient()
    memory = default_learning_memory()
    win5_races = sorted([r for r in races if r.is_win5], key=lambda r: r.win5_leg or 99)
    preds = [run_race_meeting(r, client, memory) for r in win5_races]

    win5_pred = generate_win5_plans(
        race_date=races[0].race_date,
        phase="morning",
        win5_predictions=preds,
        client=client,
        learning_memory=memory,
    )
    assert len(win5_pred.plans) == 3
    ids = [p.plan_id for p in win5_pred.plans]
    assert ids == ["compact", "standard", "wide"]

    costs = []
    for plan in win5_pred.plans:
        assert len(plan.legs) == 5
        expected_combos = math.prod(len(l.horses) for l in plan.legs)
        assert plan.combinations == expected_combos
        assert plan.total_cost == expected_combos * 100
        costs.append(plan.total_cost)

    assert costs[0] < costs[1] < costs[2]

    # Verify enriched horse metadata (mark and win_odds) for dashboard chips
    all_horses = [h for plan in win5_pred.plans for leg in plan.legs for h in leg.horses]
    assert all("mark" in h and "win_odds" in h and "popularity" in h for h in all_horses)
    assert any(h["mark"] == "◎" for h in all_horses)

