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
    from src.agents import MAX_RACE_STAKE as AGENTS_MAX_RACE_STAKE
    from src.agents import MIN_BUY_CONFIDENCE as AGENTS_MIN_BUY_CONFIDENCE
    from src.config import MAX_RACE_STAKE as CONFIG_MAX_RACE_STAKE
    from src.config import MIN_BUY_CONFIDENCE as CONFIG_MIN_BUY_CONFIDENCE

    assert CONFIG_MIN_BUY_CONFIDENCE == 70
    assert AGENTS_MIN_BUY_CONFIDENCE == 70
    assert CONFIG_MAX_RACE_STAKE == 3000
    assert AGENTS_MAX_RACE_STAKE == 3000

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
    assert "SKIP" in prompt
    assert "基本点: **50点**" in prompt
    assert "70点未満" in prompt
    assert "max_top1_agreement <= 2" in prompt
    assert "減点対象外" in prompt
    assert "単勝の購入は廃止" in prompt
    assert "合計11点" in prompt
    assert "2,000円" in prompt
    assert "3,000円" in prompt
    assert "ワイド 2点・計800円" in prompt
    assert "ワイド3点以上の薄利多点買いは厳禁" in prompt
    assert "馬連 3点・計600円" in prompt
    assert "3連複 6点・計600円" in prompt
    assert "トリガミ" in prompt
    assert "各100円" in prompt


def test_mock_chair_outputs_11_ticket_2000_yen_hybrid_nagashi() -> None:
    race = build_single_sample_race()
    client = MockGeminiClient()
    pred = run_race_meeting(race, client, default_learning_memory(), phase="morning")
    chair = pred.chair_decision
    assert chair.decision == "BUY"

    bets = chair.recommended_bets
    assert len(bets) == 11
    assert chair.total_stake == 2000
    assert sum(b.amount for b in bets) == 2000

    wide_bets = [b for b in bets if b.bet_type == "ワイド"]
    uma_bets = [b for b in bets if b.bet_type == "馬連"]
    trio_bets = [b for b in bets if b.bet_type == "3連複"]
    win_bets = [b for b in bets if b.bet_type == "単勝"]

    assert len(wide_bets) == 2 and sum(b.amount for b in wide_bets) == 800
    assert len(uma_bets) == 3 and sum(b.amount for b in uma_bets) == 600
    assert len(trio_bets) == 6 and sum(b.amount for b in trio_bets) == 600
    assert len(win_bets) == 0

    unique_keys = {(b.bet_type, b.combination) for b in bets}
    assert len(unique_keys) == 11

    honmei_no = chair.marks["◎"]["horse_no"]
    assert all(honmei_no in b.horses for b in bets)
    assert all(b.amount == 100 for b in trio_bets)
    assert all(b.amount == 200 for b in uma_bets)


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


def test_odds_blind_for_8_specialists_only_odds_ev_and_chair_see_odds() -> None:
    import json
    import re

    race = build_single_sample_race()
    client = MockGeminiClient()
    run_race_meeting(race, client, default_learning_memory(), phase="morning")

    for idx, agent in enumerate(SPECIALIST_AGENTS):
        prompt = client.call_history[idx]["user_prompt"]
        sys_prompt = client.call_history[idx]["system_prompt"]
        match = re.search(r"```json\s*(\{.*?\})\s*```", prompt, re.DOTALL)
        assert match is not None
        payload = json.loads(match.group(1))
        if agent["id"] == "odds_ev":
            assert any("win_odds" in h for h in payload["horses"])
            assert any("popularity" in h for h in payload["horses"])
        else:
            assert all("win_odds" not in h for h in payload["horses"]), f"win_odds leaked to {agent['id']}"
            assert all("popularity" not in h for h in payload["horses"]), f"popularity leaked to {agent['id']}"
            assert "オッズ・人気は意図的に非公開" in sys_prompt

    # Chair AI MUST receive win_odds and popularity to cross-check pure ability vs EV
    chair_prompt = client.call_history[9]["user_prompt"]
    match_chair = re.search(r"```json\s*(\{.*?\})\s*```", chair_prompt, re.DOTALL)
    assert match_chair is not None
    chair_payload = json.loads(match_chair.group(1))
    assert any("win_odds" in h for h in chair_payload["horses"])


def test_specialist_role_differentiation_and_missing_data_prompt() -> None:
    import json
    import re

    from src.agents import _chair_system_prompt, _specialist_system_prompt, build_race_context

    race = build_single_sample_race()
    track_ctx = json.loads(build_race_context(race, "track_weather"))
    course_ctx = json.loads(build_race_context(race, "course_draw"))
    pace_ctx = json.loads(build_race_context(race, "pace_flow"))

    assert "same_surface_runs" in track_ctx["horses"][0]
    assert "heavy_track_runs" in track_ctx["horses"][0]
    assert "draw_zone" in course_ctx["horses"][0]
    assert "same_venue_runs" in course_ctx["horses"][0]
    assert "same_distance_runs" in course_ctx["horses"][0]
    assert "pace_distribution" in pace_ctx["race"]
    assert "recent_passing_orders" in pace_ctx["horses"][0]

    # Structural missing-data no-penalty rule & anti-torigami guidance
    sp_prompt = _specialist_system_prompt(SPECIALIST_AGENTS[0])
    assert "推測・創作せず中立評価" in sp_prompt
    assert "減点ペナルティ（40〜55への引き下げ）は絶対に行わない" in sp_prompt
    assert "新馬戦・未勝利戦" in sp_prompt
    chair_prompt = _chair_system_prompt()
    assert "トリガミ厳禁" in chair_prompt
    assert "合成オッズ" in chair_prompt


def test_sanitize_chair_merges_duplicate_bets_and_caps_total_stake() -> None:
    race = build_single_sample_race()
    raw = {
        "decision": "BUY",
        "confidence": 82,
        "marks": {"◎": {"horse_no": 1}},
        "recommended_bets": [
            {"bet_type": "ワイド", "horses": [3, 1], "amount": 2000, "rationale": "本線A"},
            {"bet_type": "ワイド", "horses": [1, 3], "amount": 1500, "rationale": "重複B"},
            {"bet_type": "馬連", "horses": [1, 2], "amount": 2500, "rationale": "馬連本線"},
            {"bet_type": "単勝", "horses": [1], "amount": 2000, "rationale": "単勝"},
        ],
    }
    decision = sanitize_chair_decision(raw, race, max_total_stake=5000)
    assert decision.decision == "BUY"
    # Duplicate ワイド 1-3 merged -> total 3 unique tickets
    assert len(decision.recommended_bets) == 3
    combos = [(b.bet_type, b.combination) for b in decision.recommended_bets]
    assert combos == [("ワイド", "1-3"), ("馬連", "1-2"), ("単勝", "1")]
    # Total capped <= 5000 and exact multiple of 100
    assert decision.total_stake == sum(b.amount for b in decision.recommended_bets)
    assert decision.total_stake <= 5000
    assert all(b.amount >= 100 and b.amount % 100 == 0 for b in decision.recommended_bets)

    # Default cap enforces MAX_RACE_STAKE == 3000
    default_capped = sanitize_chair_decision(raw, race)
    assert default_capped.total_stake <= 3000
    assert default_capped.total_stake == sum(b.amount for b in default_capped.recommended_bets)
    assert all(b.amount >= 100 and b.amount % 100 == 0 for b in default_capped.recommended_bets)


