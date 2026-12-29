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
    assert len(win5_pred.plans) == 4
    ids = [p.plan_id for p in win5_pred.plans]
    assert ids == ["compact", "select16", "standard", "wide"]

    costs = []
    for plan in win5_pred.plans:
        assert len(plan.legs) == 5
        expected_combos = math.prod(len(l.horses) for l in plan.legs)
        assert plan.combinations == expected_combos
        assert plan.total_cost == expected_combos * 100
        costs.append(plan.total_cost)

    assert costs[0] < costs[1] < costs[2] < costs[3]

    # Verify enriched horse metadata (mark and win_odds) for dashboard chips
    all_horses = [h for plan in win5_pred.plans for leg in plan.legs for h in leg.horses]
    assert all("mark" in h and "win_odds" in h and "popularity" in h for h in all_horses)
    assert any(h["mark"] == "◎" for h in all_horses)


def test_win5_select16_plan_fixes_highest_confidence_leg_and_has_metadata() -> None:
    races = build_sample_races()
    client = MockGeminiClient()
    memory = default_learning_memory()
    win5_races = sorted([r for r in races if r.is_win5], key=lambda r: r.win5_leg or 99)
    preds = [run_race_meeting(r, client, memory) for r in win5_races]

    # Make leg 3 (index 2) clearly the highest-confidence race
    confidences = [68, 72, 86, 74, 70]
    for p, conf in zip(preds, confidences):
        p.chair_decision.confidence = conf

    # Verify deterministic enforcement even if LLM omits select16 or gives wrong leg counts
    class BadSelect16Client(MockGeminiClient):
        def generate_json(self, system_prompt: str, user_prompt: str, model: str | None = None, max_output_tokens: int = 1200):
            resp = super().generate_json(system_prompt, user_prompt, model=model, max_output_tokens=max_output_tokens)
            if "[ROLE:WIN5]" in system_prompt:
                resp["plans"] = [p for p in resp["plans"] if p.get("plan_id") != "select16"]
            return resp

    win5_pred = generate_win5_plans(
        race_date=races[0].race_date,
        phase="morning",
        win5_predictions=preds,
        client=BadSelect16Client(),
        learning_memory=memory,
    )
    select16 = next(p for p in win5_pred.plans if p.plan_id == "select16")
    assert select16.name == "厳選16点プラン"
    assert select16.strategy_label == "コスパ重視"
    assert select16.concept == "最も自信度の高い1鞍を1頭固定し、残り4鞍を2頭ずつカバーする実戦・コスパ重視プラン。"
    assert [len(l.horses) for l in select16.legs] == [2, 2, 1, 2, 2]
    assert select16.combinations == 16
    assert select16.total_cost == 1600

    for leg in select16.legs:
        for h in leg.horses:
            assert "mark" in h and "win_odds" in h and "popularity" in h
    assert select16.legs[2].horses[0]["mark"] == "◎"


