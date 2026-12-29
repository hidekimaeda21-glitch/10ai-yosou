"""Unit tests for isolated, leak-free, resumable backtest engine."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.backtest import (
    DEFAULT_BACKTEST_DIR,
    aggregate_backtest_metrics,
    load_completed_records,
    render_report_markdown,
    run_backtest,
    sanitize_race_for_backtest,
    verify_no_data_leak,
)
from src.config import DATA_DIR, DOCS_DATA_DIR
from src.gemini_client import GeminiRateLimitError, MockGeminiClient
from src.models import PastRun, RaceResult
from src.sample_data import build_single_sample_race
from src.scraper import NetkeibaScraper


class RecordingMockClient(MockGeminiClient):
    """MockGeminiClient subclass that also records optional 429 failures."""

    def __init__(self, fail_on_call_range: tuple[int, int] | None = None) -> None:
        super().__init__()
        self.fail_on_call_range = fail_on_call_range
        self._total_calls = 0

    def generate_json(self, system_prompt: str, user_prompt: str, model: str | None = None, max_output_tokens: int = 1200):
        self._total_calls += 1
        if self.fail_on_call_range is not None:
            lo, hi = self.fail_on_call_range
            if lo <= self._total_calls <= hi:
                raise GeminiRateLimitError("429 RESOURCE_EXHAUSTED: daily quota exceeded")
        return super().generate_json(system_prompt, user_prompt, model=model, max_output_tokens=max_output_tokens)


def test_no_data_leak_in_prompts() -> None:
    race = build_single_sample_race("20260614")
    h0 = race.horses[0]
    h0.past_runs = [
        PastRun(date="20260510", venue="東京", race_name="PAST_VALID_SENTINEL", finish_pos=2, last_3f=33.7, passing_order="4-4-3"),
        PastRun(date="20260614", venue="東京", race_name="SAME_DAY_LEAK_SENTINEL", finish_pos=1, last_3f=32.9),
        PastRun(date="20260701", venue="福島", race_name="FUTURE_LEAK_SENTINEL", finish_pos=1, last_3f=33.1),
        PastRun(date="", venue="中山", race_name="UNDATED_LEAK_SENTINEL", finish_pos=3, last_3f=34.0),
    ]
    # Shuffle horses in reverse finishing-order style to verify sorting by horse_no
    race.horses = list(reversed(race.horses))

    clean = sanitize_race_for_backtest(race)
    verify_no_data_leak(clean)
    assert [h.horse_no for h in clean.horses] == sorted(h.horse_no for h in race.horses)
    assert [p.race_name for p in clean.horses[0].past_runs] == ["PAST_VALID_SENTINEL"]

    # Also ensure prompt sent through run_race_meeting has zero leaked strings
    from src.agents import run_race_meeting
    from src.storage import default_learning_memory

    client = MockGeminiClient()
    run_race_meeting(clean, client, default_learning_memory(), phase="morning")
    assert len(client.call_history) == 10
    combined_prompts = "\n".join(c["user_prompt"] for c in client.call_history)
    assert "PAST_VALID_SENTINEL" in combined_prompts
    assert "SAME_DAY_LEAK_SENTINEL" not in combined_prompts
    assert "FUTURE_LEAK_SENTINEL" not in combined_prompts
    assert "UNDATED_LEAK_SENTINEL" not in combined_prompts
    assert "1:33.1" not in combined_prompts
    assert "payouts" not in combined_prompts

    # verify_no_data_leak must raise if an unsanitized future run slips in
    bad_race = build_single_sample_race("20260614")
    bad_race.horses[0].past_runs = [PastRun(date="20260620", race_name="future")]
    with pytest.raises(ValueError, match="Data leak detected"):
        verify_no_data_leak(bad_race)


def test_production_data_and_docs_untouched(tmp_path: Path) -> None:
    def snapshot(root: Path, exclude_subdir: str | None = None) -> dict[str, bytes]:
        snap: dict[str, bytes] = {}
        if not root.exists():
            return snap
        for p in sorted(root.rglob("*")):
            if p.is_file():
                rel = p.relative_to(root).as_posix()
                if exclude_subdir and (rel == exclude_subdir or rel.startswith(exclude_subdir + "/")):
                    continue
                snap[rel] = p.read_bytes()
        return snap

    assert DEFAULT_BACKTEST_DIR == DATA_DIR / "backtest"
    before_data = snapshot(DATA_DIR, exclude_subdir="backtest")
    before_docs = snapshot(DOCS_DATA_DIR)

    bt_dir = tmp_path / "backtest"
    run_backtest(
        start_date="2025-12-29",
        end_date="2026-12-29",
        sample_n=4,
        with_learning=True,
        use_mock=True,
        backtest_dir=bt_dir,
    )

    assert snapshot(DATA_DIR, exclude_subdir="backtest") == before_data
    assert snapshot(DOCS_DATA_DIR) == before_docs
    assert (bt_dir / "results.jsonl").exists()
    assert (bt_dir / "learning_memory.json").exists()
    assert (bt_dir / "report.md").exists()


def test_resume_skips_completed_races_and_appends_jsonl(tmp_path: Path) -> None:
    bt_dir = tmp_path / "bt_resume"

    # Run 1: first 2 of 6 races
    c1 = MockGeminiClient()
    run_backtest(
        start_date="2025-12-29",
        end_date="2026-12-29",
        sample_n=6,
        max_races=2,
        use_mock=True,
        backtest_dir=bt_dir,
        client=c1,
    )
    recs1 = load_completed_records(bt_dir / "results.jsonl")
    assert len(recs1) == 2
    assert len(c1.call_history) == 20  # 2 races * 10 AI calls

    # Run 2: resume, process next 2 races (first 2 skipped with zero calls)
    c2 = MockGeminiClient()
    run_backtest(
        start_date="2025-12-29",
        end_date="2026-12-29",
        sample_n=6,
        max_races=2,
        use_mock=True,
        backtest_dir=bt_dir,
        client=c2,
    )
    recs2 = load_completed_records(bt_dir / "results.jsonl")
    assert len(recs2) == 4
    assert len(c2.call_history) == 20

    # Run 3: finish remaining 2 races
    c3 = MockGeminiClient()
    metrics = run_backtest(
        start_date="2025-12-29",
        end_date="2026-12-29",
        sample_n=6,
        use_mock=True,
        backtest_dir=bt_dir,
        client=c3,
    )
    recs3 = load_completed_records(bt_dir / "results.jsonl")
    assert len(recs3) == 6
    assert len(c3.call_history) == 20
    assert metrics["overall"]["total_races"] == 6
    assert (bt_dir / "report.md").exists()


def test_safe_stop_on_consecutive_429_and_resume_message(tmp_path: Path, capsys) -> None:
    bt_dir = tmp_path / "bt_429"
    # Race 1 succeeds (calls 1..10); races 2 and 3 fail with 429 (calls 11, 12)
    client = RecordingMockClient(fail_on_call_range=(11, 12))

    metrics = run_backtest(
        start_date="2025-12-29",
        end_date="2026-12-29",
        sample_n=5,
        stop_on_429=2,
        use_mock=True,
        backtest_dir=bt_dir,
        client=client,
    )
    out = capsys.readouterr().out
    recs = load_completed_records(bt_dir / "results.jsonl")
    assert len(recs) == 1
    assert metrics["overall"]["total_races"] == 1
    assert (bt_dir / "report.md").exists()
    assert "429レート制限" in out
    assert "残りレース数: 4 / 5 鞍" in out
    assert "python -m src.backtest" in out
    assert "--sample 5" in out


def test_with_learning_chronological_and_isolated(tmp_path: Path) -> None:
    bt_dir = tmp_path / "bt_learn"
    client = MockGeminiClient()

    # Span 2 months -> 2 distinct race dates, even sample of 2 races picks start & end dates
    run_backtest(
        start_date="2026-01-01",
        end_date="2026-03-31",
        sample_n=2,
        with_learning=True,
        use_mock=True,
        backtest_dir=bt_dir,
        client=client,
    )

    mem_path = bt_dir / "learning_memory.json"
    assert mem_path.exists()
    mem = json.loads(mem_path.read_text(encoding="utf-8"))
    assert mem["total_reflections"] >= 1

    # Verify Chair AI call for date 2 received lessons learned from date 1
    chair_calls = [c for c in client.call_history if "[ROLE:CHAIR]" in c["system_prompt"]]
    assert len(chair_calls) == 2
    assert "初回運用フェーズ" in chair_calls[0]["user_prompt"]
    assert "最新の教訓" in chair_calls[1]["user_prompt"]


def test_report_aggregation_accuracy() -> None:
    records = [
        {
            "race_id": "202606010109",
            "race_date": "20260110",
            "decision": "BUY",
            "confidence": 65,
            "total_stake": 1000,
            "total_return": 0,
            "profit": -1000,
            "is_hit": False,
            "bets": [
                {"bet_type": "単勝", "combination": "1", "amount": 500, "is_hit": False, "return": 0},
                {"bet_type": "馬連", "combination": "1-2", "amount": 500, "is_hit": False, "return": 0},
            ],
            "specialist_model": "gemini-3.5-flash-lite",
            "chair_model": "gemini-3.8-flash",
        },
        {
            "race_id": "202606010211",
            "race_date": "20260111",
            "decision": "SKIP",
            "confidence": 42,
            "total_stake": 0,
            "total_return": 0,
            "profit": 0,
            "is_hit": False,
            "bets": [],
            "specialist_model": "gemini-3.5-flash-lite",
            "chair_model": "gemini-3.8-flash",
        },
        {
            "race_id": "202605010111",
            "race_date": "20260208",
            "decision": "BUY",
            "confidence": 82,
            "total_stake": 2000,
            "total_return": 4800,
            "profit": 2800,
            "is_hit": True,
            "bets": [
                {"bet_type": "単勝", "combination": "5", "amount": 1000, "is_hit": True, "return": 3000},
                {"bet_type": "ワイド", "combination": "5-8", "amount": 1000, "is_hit": True, "return": 1800},
            ],
            "specialist_model": "gemini-3.5-flash-lite",
            "chair_model": "gemini-3.8-flash",
        },
        {
            "race_id": "202608010110",
            "race_date": "20260215",
            "decision": "BUY",
            "confidence": 74,
            "total_stake": 1000,
            "total_return": 0,
            "profit": -1000,
            "is_hit": False,
            "bets": [
                {"bet_type": "3連複", "combination": "1-3-7", "amount": 1000, "is_hit": False, "return": 0},
            ],
            "specialist_model": "gemini-3.5-flash-lite",
            "chair_model": "gemini-3.8-flash",
        },
    ]

    metrics = aggregate_backtest_metrics(
        records,
        start_ymd="20260101",
        end_ymd="20260228",
        target_count=4,
        with_learning=True,
    )
    ov = metrics["overall"]
    assert ov["total_races"] == 4
    assert ov["buy_races"] == 3
    assert ov["skip_races"] == 1
    assert ov["select_rate"] == 75.0
    assert ov["hit_races"] == 1
    assert ov["hit_rate"] == 33.3
    assert ov["hit_rate_achieved"] is True
    assert ov["total_stake"] == 4000
    assert ov["total_return"] == 4800
    assert ov["profit"] == 800
    assert ov["roi"] == 120.0
    assert ov["roi_achieved"] is True

    bt_map = {b["bet_type"]: b for b in metrics["by_bet_type"]}
    assert bt_map["単勝"]["count"] == 2
    assert bt_map["単勝"]["hits"] == 1
    assert bt_map["単勝"]["hit_rate"] == 50.0
    assert bt_map["単勝"]["roi"] == 200.0
    assert bt_map["ワイド"]["roi"] == 180.0
    assert bt_map["馬連"]["roi"] == 0.0
    assert bt_map["3連複"]["roi"] == 0.0

    conf_map = {c["band"]: c for c in metrics["by_confidence"]}
    assert conf_map["60〜69%"]["races"] == 1
    assert conf_map["70〜79%"]["races"] == 1
    assert conf_map["80%以上"]["races"] == 1
    assert conf_map["80%以上"]["hit_rate"] == 100.0
    assert conf_map["80%以上"]["roi"] == 240.0

    assert len(metrics["monthly"]) == 2
    assert metrics["monthly"][0]["month"] == "2026-01"
    assert metrics["monthly"][0]["skip"] == 1
    assert metrics["monthly"][1]["month"] == "2026-02"
    assert metrics["monthly"][1]["roi"] == 160.0

    md = render_report_markdown(metrics)
    assert "gemini-3.5-flash-lite" in md
    assert "gemini-3.8-flash" in md
    assert "33.3%" in md
    assert "120.0%" in md
    assert "2026-02" in md


def test_scraper_db_archive_parser_strips_future_fields() -> None:
    html = """
    <html><body>
      <div class="data_intro">
        <h1>テスト特別</h1>
        <p>芝右2000m / 天候 : 晴 / 芝 : 良 / 発走 : 15:30</p>
        <p class="smalltxt">2026年5月10日 2回東京6日目 3勝クラス</p>
      </div>
      <table class="race_table_01">
        <tr>
          <th>着順</th><th>枠番</th><th>馬番</th><th>馬名</th><th>性齢</th><th>斤量</th>
          <th>騎手</th><th>タイム</th><th>着差</th><th>通過</th><th>上り</th><th>単勝</th><th>人気</th><th>馬体重</th><th>調教師</th>
        </tr>
        <tr>
          <td>1</td><td>5</td><td>9</td><td>勝ち馬</td><td>牡4</td><td>57</td>
          <td>C.ルメール</td><td>1:58.9</td><td></td><td>2-2-2</td><td>33.4</td><td>2.8</td><td>1</td><td>488(+4)</td><td>木村哲也</td>
        </tr>
        <tr>
          <td>2</td><td>1</td><td>2</td><td>二着馬</td><td>牝4</td><td>55</td>
          <td>川田将雅</td><td>1:59.1</td><td>1.1/4</td><td>5-5-4</td><td>33.6</td><td>4.5</td><td>2</td><td>462(-2)</td><td>中内田充正</td>
        </tr>
      </table>
      <table class="pay_table_01">
        <tr><th>単勝</th><td>9</td><td>280</td></tr>
        <tr><th>複勝</th><td>9<br>2</td><td>130<br>180</td></tr>
        <tr><th>馬連</th><td>2 - 9</td><td>760</td></tr>
      </table>
      <table class="pay_table_01">
        <tr><th>ワイド</th><td>2 - 9<br>1 - 9</td><td>320<br>850</td></tr>
        <tr><th>三連単</th><td>9 → 2 → 1</td><td>9,400</td></tr>
      </table>
    </body></html>
    """
    race_info, race_result = NetkeibaScraper.parse_db_race_archive(html, "202605020611", "20260510")
    assert race_info is not None
    assert race_result is not None
    # Horses MUST be sorted by horse_no (2 before 9), NOT finishing rank (9 before 2)!
    assert [h.horse_no for h in race_info.horses] == [2, 9]
    assert race_info.horses[0].horse_name == "二着馬"
    assert race_info.horses[1].horse_weight == 488
    assert race_info.horses[1].weight_diff == 4
    # Pre-race RaceInfo must NOT contain result time/passing/last_3f anywhere
    info_json = json.dumps(race_info.model_dump(), ensure_ascii=False)
    assert "1:58.9" not in info_json
    assert "33.4" not in info_json
    assert "2-2-2" not in info_json
    # RaceResult retains full finishing order & <br>-split payouts
    assert race_result.finishing_order[0]["horse_no"] == 9
    assert race_result.finishing_order[0]["time"] == "1:58.9"
    assert race_result.payouts["複勝"] == [
        {"horses": [9], "payout": 130},
        {"horses": [2], "payout": 180},
    ]
    assert race_result.payouts["ワイド"] == [
        {"horses": [2, 9], "payout": 320},
        {"horses": [1, 9], "payout": 850},
    ]
    assert race_result.payouts["3連単"] == [{"horses": [9, 2, 1], "payout": 9400}]


def test_backtest_with_learning_mid_day_resume_restores_specialist_picks(tmp_path: Path) -> None:
    bt_dir = tmp_path / "bt_midday_resume"

    # Single weekend date (2026-01-10) produces 8 races on the exact same race_date
    c1 = MockGeminiClient()
    run_backtest(
        start_date="2026-01-10",
        end_date="2026-01-12",
        max_races=1,
        with_learning=True,
        use_mock=True,
        backtest_dir=bt_dir,
        client=c1,
    )
    recs1 = load_completed_records(bt_dir / "results.jsonl")
    assert len(recs1) == 1
    first_rid, first_rec = next(iter(recs1.items()))
    assert len(first_rec["specialist_top3"]) == 9
    # Partial day must NOT have been prematurely flushed to learning_memory.json
    assert not (bt_dir / "learning_memory.json").exists()

    # Resume to finish remaining 7 races on 2026-01-10
    c2 = MockGeminiClient()
    run_backtest(
        start_date="2026-01-10",
        end_date="2026-01-12",
        with_learning=True,
        use_mock=True,
        backtest_dir=bt_dir,
        client=c2,
    )
    recs2 = load_completed_records(bt_dir / "results.jsonl")
    assert len(recs2) == 8
    # Prediction calls must only cover the 7 newly resumed races (not race 1)
    chair_calls_r2 = [c for c in c2.call_history if "[ROLE:CHAIR]" in c["system_prompt"]]
    assert len(chair_calls_r2) == 7

    # All 8 races (including restored race 1) must now be learned!
    mem = json.loads((bt_dir / "learning_memory.json").read_text(encoding="utf-8"))
    assert first_rid in mem["learned_race_ids"]
    assert len(mem["learned_race_ids"]) == 8
    for entry in mem["agent_weights"].values():
        assert entry["evaluated"] == 8


def test_backtest_aggregation_excludes_refunded_tickets() -> None:
    records = [
        {
            "race_id": "202605010109",
            "race_date": "20260110",
            "decision": "BUY",
            "confidence": 75,
            "total_stake": 500,
            "total_return": 1500,
            "profit": 1000,
            "refunded_stake": 1000,
            "is_hit": True,
            "bets": [
                {"bet_type": "単勝", "combination": "1", "amount": 500, "is_hit": True, "return": 1500, "is_refunded": False},
                {"bet_type": "馬連", "combination": "1-9", "amount": 1000, "is_hit": False, "return": 0, "is_refunded": True},
            ],
        },
        {
            "race_id": "202605010110",
            "race_date": "20260110",
            "decision": "BUY",
            "confidence": 72,
            "total_stake": 0,
            "total_return": 0,
            "profit": 0,
            "refunded_stake": 1000,
            "is_hit": False,
            "bets": [
                {"bet_type": "ワイド", "combination": "2-9", "amount": 1000, "is_hit": False, "return": 0, "is_refunded": True},
            ],
        },
    ]
    m = aggregate_backtest_metrics(records)
    assert m["overall"]["total_races"] == 2
    assert m["overall"]["buy_races"] == 1
    assert m["overall"]["hit_races"] == 1
    assert m["overall"]["hit_rate"] == 100.0
    assert m["overall"]["total_stake"] == 500
    assert m["overall"]["total_return"] == 1500
    # Refunded tickets must not appear in bet-type loss stats
    assert len(m["by_bet_type"]) == 1
    assert m["by_bet_type"][0]["bet_type"] == "単勝"

