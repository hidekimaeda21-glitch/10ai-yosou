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


def test_end_to_end_demo_pipeline_writes_valid_json(tmp_path: Path, monkeypatch) -> None:
    # Run demo in isolated repo paths? Test actual run_demo outputs are valid JSON
    rc = run_demo("20270109")
    assert rc == 0

    root = Path(__file__).resolve().parent.parent
    required_files = [
        root / "data" / "predictions_latest.json",
        root / "data" / "win5_latest.json",
        root / "data" / "results_latest.json",
        root / "data" / "performance.json",
        root / "data" / "learning_memory.json",
        root / "docs" / "data" / "dashboard.json",
        root / "docs" / "data" / "predictions.json",
        root / "docs" / "data" / "win5.json",
        root / "docs" / "data" / "results.json",
        root / "docs" / "data" / "performance.json",
        root / "docs" / "data" / "learning_memory.json",
    ]
    for path in required_files:
        assert path.exists(), f"Missing {path}"
        parsed = json.loads(path.read_text(encoding="utf-8"))
        assert parsed is not None

    dash = json.loads((root / "docs" / "data" / "dashboard.json").read_text(encoding="utf-8"))
    assert dash["is_sample"] is True
    assert len(dash["predictions"]["races"]) == 8
    assert len(dash["win5"]["plans"]) == 3
    assert dash["performance"]["total_races"] == 8
    assert dash["learning_memory"]["total_reflections"] >= 1
