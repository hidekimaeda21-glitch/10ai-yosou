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
