"""Tests for Reflection AI updates, specialist weight bounds, and end-to-end pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from src.agents import run_race_meeting
from src.config import MAX_RECENT_LESSONS, WEIGHT_MAX, WEIGHT_MIN
from src.gemini_client import MockGeminiClient
from src.learning import format_learning_memory_for_prompt, update_learning_memory
from src.main import run_demo
from src.sample_data import build_sample_races, build_sample_results
from src.settlement import settle_race
from src.storage import default_learning_memory


def test_learning_memory_updates_weights_and_caps_lessons() -> None:
    races = build_sample_races()[:2]
    results_map, _ = build_sample_results(races)
    client = MockGeminiClient()
    memory = default_learning_memory()
    # Pre-seed lessons to verify capping
    memory.recent_lessons = [{"race_date": "20261201", "race": f"過去{i}", "lesson": f"教訓{i}"} for i in range(MAX_RECENT_LESSONS)]

    preds = [run_race_meeting(r, client, memory) for r in races]
    settlements = [settle_race(p, results_map[p.race.race_id]) for p in preds]

    updated = update_learning_memory(memory, preds, results_map, settlements, client)
    assert updated.total_reflections >= 1
    assert len(updated.recent_lessons) <= MAX_RECENT_LESSONS

    for entry in updated.agent_weights.values():
        assert WEIGHT_MIN <= entry["weight"] <= WEIGHT_MAX
        assert entry["evaluated"] == 2

    prompt_text = format_learning_memory_for_prompt(updated)
    assert "専門AI信頼度重み" in prompt_text
    assert "最新の教訓" in prompt_text


def _snapshot_tree(root: Path) -> dict[str, bytes]:
    snap: dict[str, bytes] = {}
    if not root.exists():
        return snap
    for p in sorted(root.rglob("*")):
        if p.is_file():
            snap[p.relative_to(root).as_posix()] = p.read_bytes()
    return snap


def _sandbox_storage(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    import src.storage as storage_mod

    data_dir = tmp_path / "data"
    hist_dir = data_dir / "history"
    docs_data_dir = tmp_path / "docs" / "data"
    monkeypatch.setattr(storage_mod, "DATA_DIR", data_dir)
    monkeypatch.setattr(storage_mod, "HISTORY_DIR", hist_dir)
    monkeypatch.setattr(storage_mod, "DOCS_DATA_DIR", docs_data_dir)
    return data_dir, docs_data_dir


def test_end_to_end_demo_pipeline_writes_valid_json(tmp_path: Path, monkeypatch) -> None:
    root = Path(__file__).resolve().parent.parent
    before_data = _snapshot_tree(root / "data")
    before_docs = _snapshot_tree(root / "docs" / "data")

    data_dir, docs_data_dir = _sandbox_storage(tmp_path, monkeypatch)
    rc = run_demo("20270109")
    assert rc == 0

    required_files = [
        data_dir / "predictions_latest.json",
        data_dir / "win5_latest.json",
        data_dir / "results_latest.json",
        data_dir / "performance.json",
        data_dir / "learning_memory.json",
        docs_data_dir / "dashboard.json",
        docs_data_dir / "predictions.json",
        docs_data_dir / "win5.json",
        docs_data_dir / "results.json",
        docs_data_dir / "performance.json",
        docs_data_dir / "learning_memory.json",
    ]
    for path in required_files:
        assert path.exists(), f"Missing {path}"
        parsed = json.loads(path.read_text(encoding="utf-8"))
        assert parsed is not None

    dash = json.loads((docs_data_dir / "dashboard.json").read_text(encoding="utf-8"))
    assert dash["is_sample"] is True
    assert len(dash["predictions"]["races"]) == 8
    assert len(dash["win5"]["plans"]) == 3
    assert dash["performance"]["total_races"] == 8
    assert dash["learning_memory"]["total_reflections"] >= 1
    assert dash["learning_memory"]["is_sample"] is True

    # Confirm real repository data/ and docs/data/ are completely untouched
    assert _snapshot_tree(root / "data") == before_data
    assert _snapshot_tree(root / "docs" / "data") == before_docs


def test_live_mode_requires_api_key(tmp_path: Path, monkeypatch) -> None:
    import pytest

    from src.main import run_predict, run_settle

    _sandbox_storage(tmp_path, monkeypatch)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY is not set"):
        run_predict(phase="eve", race_date="20270110", use_mock=False)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY is not set"):
        run_settle(race_date="20270110", use_mock=False)


def test_live_transition_resets_sample_state(tmp_path: Path, monkeypatch) -> None:
    from src.main import run_predict

    data_dir, docs_data_dir = _sandbox_storage(tmp_path, monkeypatch)
    # 1. Seed sample state first (sets is_sample=True on memory, perf, results, win5)
    assert run_demo("20270109") == 0
    mem_sample = json.loads((data_dir / "learning_memory.json").read_text(encoding="utf-8"))
    assert mem_sample["is_sample"] is True
    assert mem_sample["total_reflections"] >= 1

    # 2. Run a live prediction with stubbed scraper and injected MockGeminiClient
    sample_races = build_sample_races("20270116")

    class StubScraper:
        def fetch_race_list(self, race_date: str, only_target_races: bool = True):
            return [
                {
                    "race_id": r.race_id,
                    "race_date": race_date,
                    "venue": r.venue,
                    "venue_code": r.race_id[4:6],
                    "race_no": r.race_no,
                    "race_name": r.race_name,
                }
                for r in sample_races[:2]
            ]

        def fetch_win5_races(self, race_date: str):
            return []

        def fetch_race_card(self, race_id: str, race_date: str, is_win5: bool = False, win5_leg=None):
            for r in sample_races:
                if r.race_id == race_id:
                    return r
            raise KeyError(race_id)

    client = MockGeminiClient()
    rc = run_predict(
        phase="eve",
        race_date="20270116",
        use_mock=False,
        client=client,
        scraper=StubScraper(),  # type: ignore[arg-type]
    )
    assert rc == 0

    mem_live = json.loads((data_dir / "learning_memory.json").read_text(encoding="utf-8"))
    perf_live = json.loads((data_dir / "performance.json").read_text(encoding="utf-8"))
    dash_live = json.loads((docs_data_dir / "dashboard.json").read_text(encoding="utf-8"))

    assert mem_live["is_sample"] is False
    assert mem_live["total_reflections"] == 0
    assert perf_live["is_sample"] is False
    assert perf_live["total_races"] == 0
    assert not (data_dir / "results_latest.json").exists()
    assert not (data_dir / "win5_latest.json").exists()
    assert dash_live["is_sample"] is False


def test_normal_predictions_saved_when_win5_fails(tmp_path: Path, monkeypatch) -> None:
    import src.main as main_mod

    data_dir, docs_data_dir = _sandbox_storage(tmp_path, monkeypatch)

    def boom(*args, **kwargs):
        raise RuntimeError("WIN5 API outage")

    monkeypatch.setattr(main_mod, "generate_win5_plans", boom)
    rc = main_mod.run_predict(phase="morning", race_date="20270109", use_mock=True)
    assert rc == 0

    preds = json.loads((data_dir / "predictions_latest.json").read_text(encoding="utf-8"))
    dash = json.loads((docs_data_dir / "dashboard.json").read_text(encoding="utf-8"))
    assert len(preds["races"]) == 8
    assert len(dash["predictions"]["races"]) == 8
    assert dash["win5"] is None


def test_evaluate_specialist_accuracy_first_place_dead_heat() -> None:
    from src.config import SPECIALIST_AGENTS
    from src.learning import evaluate_specialist_accuracy
    from src.models import ChairDecision, RacePrediction, RaceResult, SpecialistPick, SpecialistReport
    from src.sample_data import build_single_sample_race

    race = build_single_sample_race("20260614")
    result = RaceResult(
        race_id=race.race_id,
        race_date=race.race_date,
        venue=race.venue,
        race_no=race.race_no,
        race_name=race.race_name,
        finishing_order=[
            {"rank": 1, "horse_no": 3, "horse_name": "同着馬A"},
            {"rank": 1, "horse_no": 7, "horse_name": "同着馬B"},
            {"rank": 3, "horse_no": 9, "horse_name": "三着馬"},
        ],
        payouts={
            "単勝": [{"horses": [3], "payout": 220}, {"horses": [7], "payout": 410}],
            "複勝": [
                {"horses": [3], "payout": 130},
                {"horses": [7], "payout": 180},
                {"horses": [9], "payout": 250},
            ],
        },
    )
    reports = [
        SpecialistReport(
            agent_id=SPECIALIST_AGENTS[0]["id"],
            agent_name=SPECIALIST_AGENTS[0]["name"],
            top_picks=[SpecialistPick(horse_no=3, score=90)],
        ),
        SpecialistReport(
            agent_id=SPECIALIST_AGENTS[1]["id"],
            agent_name=SPECIALIST_AGENTS[1]["name"],
            top_picks=[SpecialistPick(horse_no=7, score=88)],
        ),
        SpecialistReport(
            agent_id=SPECIALIST_AGENTS[2]["id"],
            agent_name=SPECIALIST_AGENTS[2]["name"],
            top_picks=[SpecialistPick(horse_no=9, score=80)],
        ),
    ]
    pred = RacePrediction(race=race, phase="morning", specialist_reports=reports, chair_decision=ChairDecision(decision="SKIP"))
    ev = evaluate_specialist_accuracy(pred, result)
    assert ev[SPECIALIST_AGENTS[0]["id"]]["hit_top1"] is True
    assert ev[SPECIALIST_AGENTS[1]["id"]]["hit_top1"] is True
    assert ev[SPECIALIST_AGENTS[2]["id"]]["hit_top1"] is False
    assert ev[SPECIALIST_AGENTS[2]["id"]]["hit_top3"] is True


def test_relative_weight_normalization_prevents_ceiling_inflation() -> None:
    from src.config import SPECIALIST_AGENTS
    from src.models import ChairDecision, RacePrediction, RaceResult, SpecialistPick, SpecialistReport
    from src.sample_data import build_single_sample_race

    client = MockGeminiClient()
    memory = default_learning_memory()
    base_race = build_single_sample_race("20260614")

    for idx in range(20):
        race = base_race.model_copy(deep=True)
        race.race_id = f"2026050101{idx:02d}"
        race.race_date = f"202605{(idx % 20) + 1:02d}"
        reports = []
        for a_idx, agent in enumerate(SPECIALIST_AGENTS):
            if a_idx == 0:
                picks = [1, 2, 3]  # Consistently picks winner & top 3
            elif a_idx == 8:
                picks = [10, 11, 12]  # Consistently misses
            else:
                picks = [2, 3, 10]  # Average (top3 partial)
            reports.append(
                SpecialistReport(
                    agent_id=agent["id"],
                    agent_name=agent["name"],
                    top_picks=[SpecialistPick(horse_no=h, score=85 - i * 5) for i, h in enumerate(picks)],
                )
            )
        pred = RacePrediction(race=race, phase="morning", specialist_reports=reports, chair_decision=ChairDecision(decision="SKIP", confidence=50))
        res = RaceResult(
            race_id=race.race_id,
            race_date=race.race_date,
            venue=race.venue,
            race_no=race.race_no,
            race_name=race.race_name,
            finishing_order=[
                {"rank": 1, "horse_no": 1, "horse_name": "H1"},
                {"rank": 2, "horse_no": 2, "horse_name": "H2"},
                {"rank": 3, "horse_no": 3, "horse_name": "H3"},
            ],
            payouts={
                "単勝": [{"horses": [1], "payout": 450}],
                "複勝": [
                    {"horses": [1], "payout": 170},
                    {"horses": [2], "payout": 140},
                    {"horses": [3], "payout": 190},
                ],
            },
        )
        sett = settle_race(pred, res)
        update_learning_memory(memory, [pred], {race.race_id: res}, [sett], client)

    weights = [entry["weight"] for entry in memory.agent_weights.values()]
    mean_w = sum(weights) / len(weights)
    assert 0.99 <= mean_w <= 1.01
    assert all(WEIGHT_MIN <= w <= WEIGHT_MAX for w in weights)
    assert memory.agent_weights[SPECIALIST_AGENTS[0]["id"]]["weight"] > 1.05
    assert memory.agent_weights[SPECIALIST_AGENTS[8]["id"]]["weight"] < 0.95
    assert max(weights) < WEIGHT_MAX or min(weights) > WEIGHT_MIN


def test_skip_calibration_cumulative_averages() -> None:
    from src.models import ChairDecision, RacePrediction, RaceResult
    from src.sample_data import build_single_sample_race

    client = MockGeminiClient()
    memory = default_learning_memory()

    def run_day(day_idx: int, buy_conf: int, skip_conf: int) -> None:
        r_buy = build_single_sample_race(f"2026070{day_idx}")
        r_buy.race_id = f"202605010{day_idx}11"
        r_skip = build_single_sample_race(f"2026070{day_idx}")
        r_skip.race_id = f"202605010{day_idx}12"
        p_buy = RacePrediction(race=r_buy, phase="morning", chair_decision=ChairDecision(decision="BUY", confidence=buy_conf))
        p_skip = RacePrediction(race=r_skip, phase="morning", chair_decision=ChairDecision(decision="SKIP", confidence=skip_conf))
        res_buy = RaceResult(race_id=r_buy.race_id, race_date=r_buy.race_date, venue=r_buy.venue, race_no=11, race_name="BUY")
        res_skip = RaceResult(race_id=r_skip.race_id, race_date=r_skip.race_date, venue=r_skip.venue, race_no=12, race_name="SKIP")
        update_learning_memory(
            memory,
            [p_buy, p_skip],
            {r_buy.race_id: res_buy, r_skip.race_id: res_skip},
            [settle_race(p_buy, res_buy), settle_race(p_skip, res_skip)],
            client,
        )

    run_day(1, buy_conf=80, skip_conf=50)
    run_day(2, buy_conf=70, skip_conf=40)

    cal = memory.skip_calibration
    assert cal["total_skips"] == 2
    assert cal["buy_count"] == 2
    assert cal["avg_buy_confidence"] == 75.0
    assert cal["avg_skip_confidence"] == 45.0


def test_venue_surface_pattern_filtering() -> None:
    memory = default_learning_memory()
    memory.total_reflections = 5
    memory.venue_patterns = [
        "[東京/芝] 高速馬場で内枠先行有利",
        "[東京/ダート] 外枠砂被り回避が有効",
        "[中山/芝] 急坂でパワー型差し馬優勢",
    ]
    text_tokyo_turf = format_learning_memory_for_prompt(memory, venue="東京", surface="芝")
    assert "[東京/芝]" in text_tokyo_turf
    assert "[東京/ダート]" not in text_tokyo_turf
    assert "[中山/芝]" not in text_tokyo_turf

    text_tokyo_dirt = format_learning_memory_for_prompt(memory, venue="東京", surface="ダート")
    assert "[東京/ダート]" in text_tokyo_dirt
    assert "[東京/芝]" not in text_tokyo_dirt


def test_periodic_lesson_consolidation() -> None:
    from src.config import CONSOLIDATE_EVERY_N
    from src.models import ChairDecision, RacePrediction, RaceResult
    from src.sample_data import build_single_sample_race

    client = MockGeminiClient()
    memory = default_learning_memory()
    base_race = build_single_sample_race("20260801")

    for i in range(CONSOLIDATE_EVERY_N):
        race = base_race.model_copy(deep=True)
        race.race_id = f"2026080101{i:02d}"
        race.race_date = f"202608{(i % 20) + 1:02d}"
        pred = RacePrediction(race=race, phase="morning", chair_decision=ChairDecision(decision="BUY", confidence=75))
        res = RaceResult(race_id=race.race_id, race_date=race.race_date, venue=race.venue, race_no=11, race_name=f"R{i}")
        update_learning_memory(memory, [pred], {race.race_id: res}, [settle_race(pred, res)], client)

    consolidate_calls = [c for c in client.call_history if "[ROLE:CONSOLIDATE]" in c["system_prompt"]]
    assert len(consolidate_calls) == 1
    assert memory.last_consolidated_at_reflections >= CONSOLIDATE_EVERY_N
    assert len(memory.consolidated_lessons) >= 1
    prompt_text = format_learning_memory_for_prompt(memory, venue=base_race.venue, surface=base_race.surface)
    assert "統合ルール（長期教訓）" in prompt_text


def test_publish_docs_data_exports_per_date_history_and_summaries(tmp_path: Path, monkeypatch) -> None:
    from src.main import run_predict, run_settle
    from src.storage import publish_docs_data

    _data_dir, docs_data_dir = _sandbox_storage(tmp_path, monkeypatch)

    # Seed 2 dates: 20270109 (settled with WIN5) and 20270110 (eve predictions only)
    assert run_predict(phase="morning", race_date="20270109", use_mock=True) == 0
    assert run_settle(race_date="20270109", use_mock=True) == 0
    assert run_predict(phase="eve", race_date="20270110", use_mock=True, limit=3) == 0
    publish_docs_data()

    hist_09 = docs_data_dir / "history" / "20270109.json"
    hist_10 = docs_data_dir / "history" / "20270110.json"
    assert hist_09.exists()
    assert hist_10.exists()

    snap_09 = json.loads(hist_09.read_text(encoding="utf-8"))
    snap_10 = json.loads(hist_10.read_text(encoding="utf-8"))
    assert snap_09["race_date"] == "20270109"
    assert len(snap_09["predictions"]["races"]) == 8
    assert snap_09["win5"] is not None
    assert len(snap_09["results"]["settlements"]) == 8
    assert snap_10["race_date"] == "20270110"
    assert len(snap_10["predictions"]["races"]) == 3
    assert snap_10["results"] is None

    dash = json.loads((docs_data_dir / "dashboard.json").read_text(encoding="utf-8"))
    dates_doc = json.loads((docs_data_dir / "dates.json").read_text(encoding="utf-8"))
    assert dash["dates"] == ["20270110", "20270109"]
    assert dates_doc["dates"] == ["20270110", "20270109"]

    s_10, s_09 = dash["date_summaries"]
    assert s_10 == {
        "race_date": "20270110",
        "phase": "eve",
        "race_count": 3,
        "has_results": False,
        "has_win5": False,
        "is_sample": True,
    }
    assert s_09 == {
        "race_date": "20270109",
        "phase": "morning",
        "race_count": 8,
        "has_results": True,
        "has_win5": True,
        "is_sample": True,
    }
    assert dates_doc["date_summaries"] == dash["date_summaries"]


def test_run_predict_checkpoints_per_race_and_resumes_same_phase(tmp_path: Path, monkeypatch) -> None:
    from src.main import run_predict

    data_dir, _docs_data_dir = _sandbox_storage(tmp_path, monkeypatch)

    class FailOnThirdRaceClient(MockGeminiClient):
        def __init__(self) -> None:
            super().__init__()
            self._n = 0

        def generate_json(self, system_prompt: str, user_prompt: str, model: str | None = None, max_output_tokens: int = 1200):
            self._n += 1
            if self._n == 21:
                raise RuntimeError("simulated network drop on race 3")
            return super().generate_json(system_prompt, user_prompt, model=model, max_output_tokens=max_output_tokens)

    # Run 1: fails on race 3 (first call of race 3 is #21); races 1 & 2 MUST already be checkpointed
    c1 = FailOnThirdRaceClient()
    assert run_predict(phase="eve", race_date="20270117", use_mock=True, limit=4, client=c1) == 0
    hist_path = data_dir / "history" / "20270117_predictions.json"
    assert hist_path.exists()
    saved_r1 = json.loads(hist_path.read_text(encoding="utf-8"))
    assert saved_r1["phase"] == "eve"
    assert len(saved_r1["races"]) == 3  # races 1, 2, and 4 succeeded; race 3 failed
    latest_r1 = json.loads((data_dir / "predictions_latest.json").read_text(encoding="utf-8"))
    assert len(latest_r1["races"]) == 3

    # Run 2: resume same phase ("eve") -> reuses races 1, 2, 4 and ONLY runs missing race 3 (10 calls)
    c2 = MockGeminiClient()
    assert run_predict(phase="eve", race_date="20270117", use_mock=True, limit=4, client=c2) == 0
    assert len(c2.call_history) == 10
    saved_r2 = json.loads(hist_path.read_text(encoding="utf-8"))
    assert len(saved_r2["races"]) == 4

    # Run 3: different phase ("morning") MUST NOT reuse "eve" checkpoint -> all 4 races run (40 calls)
    c3 = MockGeminiClient()
    assert run_predict(phase="morning", race_date="20270117", use_mock=True, limit=4, client=c3) == 0
    assert len(c3.call_history) == 40
    saved_r3 = json.loads(hist_path.read_text(encoding="utf-8"))
    assert saved_r3["phase"] == "morning"
    assert len(saved_r3["races"]) == 4

    # Run 4: force=True MUST bypass same-phase checkpoint -> all 4 races run (40 calls)
    c4 = MockGeminiClient()
    assert run_predict(phase="morning", race_date="20270117", use_mock=True, limit=4, client=c4, force=True) == 0
    assert len(c4.call_history) == 40


