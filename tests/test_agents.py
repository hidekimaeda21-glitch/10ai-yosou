"""Tests for sequential 10AI meeting execution, memory injection, and Chair AI sanitization."""

from __future__ import annotations

from src.agents import run_race_meeting, sanitize_chair_decision
from src.config import SPECIALIST_AGENTS
from src.gemini_client import MockGeminiClient
from src.sample_data import build_single_sample_race
from src.storage import default_learning_memory


def test_10ai_runs_9_specialists_then_chair_in_exact_order() -> None:
    race = build_single_sample_race()
    client = MockGeminiClient()
    memory = default_learning_memory()
    memory.total_reflections = 2
    memory.recent_lessons = [
        {"race_date": "20270102", "race": "中山11R テスト", "lesson": "逃げ馬不在時は先行を重視せよ"}
    ]

    pred = run_race_meeting(race, client, memory, phase="morning")
    assert len(client.call_history) == 10
    assert len(pred.specialist_reports) == 9

    for idx, agent in enumerate(SPECIALIST_AGENTS):
        assert pred.specialist_reports[idx].agent_id == agent["id"]
        assert f"[AGENT:{agent['id']}]" in client.call_history[idx]["system_prompt"]

    chair_call = client.call_history[9]
    assert "[ROLE:CHAIR]" in chair_call["system_prompt"]
    # Verify learning memory lesson was injected into Chair prompt
    assert "逃げ馬不在時は先行を重視せよ" in chair_call["user_prompt"]
    assert pred.phase == "morning"
    assert pred.chair_decision.decision in ("BUY", "SKIP")


def test_sanitize_chair_decision_enforces_skip_and_valid_horses() -> None:
    race = build_single_sample_race()
    # Invalid horse number (99), non-100 yen amount (550), valid ticket
    raw_buy = {
        "decision": "BUY",
        "confidence": 120,
        "marks": {"◎": {"horse_no": 1}, "○": {"horse_no": 99}},
        "recommended_bets": [
            {"bet_type": "単勝", "horses": [99], "amount": 500, "rationale": "invalid horse"},
            {"bet_type": "馬連", "horses": [3, 1], "amount": 550, "rationale": "valid"},
            {"bet_type": "INVALID", "horses": [1], "amount": 100, "rationale": "bad type"},
        ],
        "summary": "テスト要約",
    }
    decision = sanitize_chair_decision(raw_buy, race)
    assert decision.decision == "BUY"
    assert decision.confidence == 100
    assert "◎" in decision.marks and "○" not in decision.marks
    assert len(decision.recommended_bets) == 1
    bet = decision.recommended_bets[0]
    assert bet.bet_type == "馬連"
    assert bet.horses == [1, 3]
    assert bet.combination == "1-3"
    assert bet.amount == 500
    assert decision.total_stake == 500

    # SKIP forces zero bets & zero stake
    raw_skip = {
        "decision": "SKIP",
        "confidence": 40,
        "recommended_bets": [{"bet_type": "単勝", "horses": [1], "amount": 1000}],
    }
    skip_decision = sanitize_chair_decision(raw_skip, race)
    assert skip_decision.decision == "SKIP"
    assert skip_decision.recommended_bets == []
    assert skip_decision.total_stake == 0


def test_sanitize_chair_decision_forces_skip_below_confidence_threshold() -> None:
    race = build_single_sample_race()
    raw_low_conf_buy = {
        "decision": "BUY",
        "confidence": 69,
        "marks": {"◎": {"horse_no": 1}},
        "recommended_bets": [
            {"bet_type": "ワイド", "horses": [1, 2], "amount": 500, "rationale": "borderline"},
        ],
    }
    decision_low = sanitize_chair_decision(raw_low_conf_buy, race)
    assert decision_low.decision == "SKIP"
    assert decision_low.confidence == 69
    assert decision_low.recommended_bets == []
    assert decision_low.total_stake == 0

    raw_threshold_buy = dict(raw_low_conf_buy, confidence=70)
    decision_ok = sanitize_chair_decision(raw_threshold_buy, race)
    assert decision_ok.decision == "BUY"
    assert decision_ok.confidence == 70
    assert decision_ok.total_stake == 500


def test_chair_prompt_contains_skip_rubric_and_betting_guidelines() -> None:
    from src.agents import _chair_system_prompt

    prompt = _chair_system_prompt()
    assert "40〜60%" in prompt
    assert "SKIP" in prompt
    assert "基本点: **50点**" in prompt
    assert "70点未満" in prompt
    assert "ワイド軸流し（相手3〜4点）" in prompt
    assert "馬連流し（相手4〜5点）" in prompt
    assert "単勝または複勝" in prompt


def test_chair_payload_includes_consensus_metrics() -> None:
    import json
    import re

    race = build_single_sample_race()
    client = MockGeminiClient()
    run_race_meeting(race, client, default_learning_memory(), phase="morning")

    chair_prompt = client.call_history[9]["user_prompt"]
    match = re.search(r"```json\s*(\{.*?\})\s*```", chair_prompt, re.DOTALL)
    assert match is not None
    payload = json.loads(match.group(1))
    cm = payload["consensus_metrics"]
    assert "max_top1_agreement" in cm
    assert "distinct_top1_horses" in cm
    assert "top1_vote_counts" in cm
    assert "top3_vote_counts" in cm
    assert "avg_specialist_confidence" in cm
    assert sum(cm["top1_vote_counts"].values()) == 9

