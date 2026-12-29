"""Atomic JSON storage and GitHub Pages snapshot publishing."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from src.config import (
    DATA_DIR,
    DOCS_DATA_DIR,
    FRAME_COLORS,
    HISTORY_DIR,
    SPECIALIST_AGENTS,
    TARGET_HIT_RATE,
    TARGET_ROI,
    now_jst_iso,
)
from src.models import (
    LearningMemory,
    PerformanceStats,
    RacePrediction,
    RaceResult,
    RaceSettlement,
    Win5Prediction,
    Win5Result,
)


def _resolve_data_dir(data_dir: Path | None) -> Path:
    return DATA_DIR if data_dir is None else data_dir


def _resolve_docs_data_dir(docs_data_dir: Path | None) -> Path:
    return DOCS_DATA_DIR if docs_data_dir is None else docs_data_dir


def ensure_dirs(data_dir: Path | None = None, docs_data_dir: Path | None = None) -> None:
    d_dir = _resolve_data_dir(data_dir)
    h_dir = d_dir / "history" if data_dir is not None else HISTORY_DIR
    doc_dir = _resolve_docs_data_dir(docs_data_dir)
    d_dir.mkdir(parents=True, exist_ok=True)
    h_dir.mkdir(parents=True, exist_ok=True)
    doc_dir.mkdir(parents=True, exist_ok=True)


def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def default_learning_memory(is_sample: bool = False) -> LearningMemory:
    weights = {
        agent["id"]: {
            "name": agent["name"],
            "weight": 1.0,
            "evaluated": 0,
            "top1_hits": 0,
            "top3_hits": 0,
        }
        for agent in SPECIALIST_AGENTS
    }
    return LearningMemory(updated_at=now_jst_iso(), is_sample=is_sample, agent_weights=weights)


def default_performance_stats(is_sample: bool = False) -> PerformanceStats:
    return PerformanceStats(
        updated_at=now_jst_iso(),
        is_sample=is_sample,
        target_hit_rate=TARGET_HIT_RATE,
        target_roi=TARGET_ROI,
    )


def reset_sample_state_for_live(data_dir: Path | None = None) -> None:
    """Reset sample-flagged state files before writing live production data."""
    d_dir = _resolve_data_dir(data_dir)
    mem_raw = load_json(d_dir / "learning_memory.json")
    if mem_raw and mem_raw.get("is_sample"):
        save_learning_memory(default_learning_memory(is_sample=False), data_dir=d_dir)

    perf_raw = load_json(d_dir / "performance.json")
    if perf_raw and perf_raw.get("is_sample"):
        save_performance_stats(default_performance_stats(is_sample=False), data_dir=d_dir)

    for fname in ("results_latest.json", "win5_latest.json"):
        path = d_dir / fname
        raw = load_json(path)
        if raw and raw.get("is_sample") and path.exists():
            path.unlink()


def load_learning_memory(data_dir: Path | None = None) -> LearningMemory:
    d_dir = _resolve_data_dir(data_dir)
    raw = load_json(d_dir / "learning_memory.json")
    if not raw:
        return default_learning_memory()
    memory = LearningMemory.model_validate(raw)
    # Ensure all 9 specialists are present
    for agent in SPECIALIST_AGENTS:
        aid = agent["id"]
        if aid not in memory.agent_weights:
            memory.agent_weights[aid] = {
                "name": agent["name"],
                "weight": 1.0,
                "evaluated": 0,
                "top1_hits": 0,
                "top3_hits": 0,
            }
    return memory


def save_learning_memory(
    memory: LearningMemory,
    data_dir: Path | None = None,
    is_sample: bool | None = None,
) -> None:
    d_dir = _resolve_data_dir(data_dir)
    if is_sample is not None:
        memory.is_sample = is_sample
    memory.updated_at = now_jst_iso()
    save_json(d_dir / "learning_memory.json", memory.model_dump())


def load_performance_stats(data_dir: Path | None = None) -> PerformanceStats:
    d_dir = _resolve_data_dir(data_dir)
    raw = load_json(d_dir / "performance.json")
    if not raw:
        return default_performance_stats()
    return PerformanceStats.model_validate(raw)


def save_performance_stats(stats: PerformanceStats, data_dir: Path | None = None) -> None:
    d_dir = _resolve_data_dir(data_dir)
    stats.updated_at = now_jst_iso()
    save_json(d_dir / "performance.json", stats.model_dump())


def save_predictions(
    race_date: str,
    phase: str,
    predictions: list[RacePrediction],
    is_sample: bool = False,
    data_dir: Path | None = None,
) -> None:
    d_dir = _resolve_data_dir(data_dir)
    payload = {
        "race_date": race_date,
        "phase": phase,
        "is_sample": is_sample,
        "updated_at": now_jst_iso(),
        "races": [p.model_dump() for p in predictions],
    }
    save_json(d_dir / "predictions_latest.json", payload)
    save_json(d_dir / "history" / f"{race_date}_predictions.json", payload)


def load_predictions_for_date(
    race_date: str,
    data_dir: Path | None = None,
) -> tuple[list[RacePrediction], str, bool]:
    d_dir = _resolve_data_dir(data_dir)
    raw = load_json(d_dir / "history" / f"{race_date}_predictions.json")
    if not raw:
        latest = load_json(d_dir / "predictions_latest.json")
        if latest and latest.get("race_date") == race_date:
            raw = latest
    if not raw:
        return [], "eve", False
    preds = [RacePrediction.model_validate(r) for r in raw.get("races", [])]
    return preds, raw.get("phase", "eve"), bool(raw.get("is_sample", False))


def save_win5_prediction(
    win5: Win5Prediction,
    is_sample: bool = False,
    data_dir: Path | None = None,
) -> None:
    d_dir = _resolve_data_dir(data_dir)
    payload = win5.model_dump()
    payload["is_sample"] = is_sample
    save_json(d_dir / "win5_latest.json", payload)
    save_json(d_dir / "history" / f"{win5.race_date}_win5.json", payload)


def load_win5_for_date(race_date: str, data_dir: Path | None = None) -> Win5Prediction | None:
    d_dir = _resolve_data_dir(data_dir)
    raw = load_json(d_dir / "history" / f"{race_date}_win5.json")
    if not raw:
        latest = load_json(d_dir / "win5_latest.json")
        if latest and latest.get("race_date") == race_date:
            raw = latest
    if not raw:
        return None
    return Win5Prediction.model_validate(raw)


def save_results_and_settlements(
    race_date: str,
    results: list[RaceResult],
    settlements: list[RaceSettlement],
    win5_result: Win5Result | None,
    win5_settlement: dict[str, Any] | None,
    is_sample: bool = False,
    data_dir: Path | None = None,
) -> None:
    d_dir = _resolve_data_dir(data_dir)
    payload = {
        "race_date": race_date,
        "is_sample": is_sample,
        "updated_at": now_jst_iso(),
        "results": [r.model_dump() for r in results],
        "settlements": [s.model_dump() for s in settlements],
        "win5_result": win5_result.model_dump() if win5_result else None,
        "win5_settlement": win5_settlement,
    }
    save_json(d_dir / "results_latest.json", payload)
    save_json(d_dir / "history" / f"{race_date}_results.json", payload)


def list_history_dates(data_dir: Path | None = None) -> list[str]:
    d_dir = _resolve_data_dir(data_dir)
    hist = d_dir / "history"
    if not hist.exists():
        return []
    dates = set()
    for p in hist.glob("*_predictions.json"):
        dates.add(p.name.split("_predictions.json")[0])
    for p in hist.glob("*_results.json"):
        dates.add(p.name.split("_results.json")[0])
    return sorted(dates, reverse=True)


def publish_docs_data(
    data_dir: Path | None = None,
    docs_data_dir: Path | None = None,
) -> Path:
    """Publish consolidated snapshots into docs/data/ for GitHub Pages."""
    d_dir = _resolve_data_dir(data_dir)
    doc_dir = _resolve_docs_data_dir(docs_data_dir)
    doc_dir.mkdir(parents=True, exist_ok=True)
    predictions = load_json(
        d_dir / "predictions_latest.json",
        default={"race_date": "", "phase": "eve", "is_sample": False, "races": []},
    )
    win5 = load_json(d_dir / "win5_latest.json", default=None)
    results = load_json(d_dir / "results_latest.json", default=None)
    performance = load_performance_stats(d_dir).model_dump()
    learning_memory = load_learning_memory(d_dir).model_dump()
    dates = list_history_dates(d_dir)
    hist_src_dir = d_dir / "history"
    hist_doc_dir = doc_dir / "history"
    hist_doc_dir.mkdir(parents=True, exist_ok=True)

    date_summaries: list[dict[str, Any]] = []
    for ymd in dates:
        day_pred = load_json(hist_src_dir / f"{ymd}_predictions.json", default=None)
        day_win5 = load_json(hist_src_dir / f"{ymd}_win5.json", default=None)
        day_res = load_json(hist_src_dir / f"{ymd}_results.json", default=None)
        day_is_sample = bool(
            (day_pred and day_pred.get("is_sample"))
            or (day_win5 and day_win5.get("is_sample"))
            or (day_res and day_res.get("is_sample"))
        )
        day_snapshot = {
            "race_date": ymd,
            "is_sample": day_is_sample,
            "predictions": day_pred,
            "win5": day_win5,
            "results": day_res,
        }
        save_json(hist_doc_dir / f"{ymd}.json", day_snapshot)
        date_summaries.append(
            {
                "race_date": ymd,
                "phase": (day_pred or {}).get("phase", ""),
                "race_count": len((day_pred or {}).get("races") or []),
                "has_results": bool(day_res and (day_res.get("settlements") or [])),
                "has_win5": bool(day_win5 and (day_win5.get("plans") or [])),
                "is_sample": day_is_sample,
            }
        )

    save_json(doc_dir / "predictions.json", predictions)
    save_json(doc_dir / "win5.json", win5)
    save_json(doc_dir / "results.json", results)
    save_json(doc_dir / "performance.json", performance)
    save_json(doc_dir / "learning_memory.json", learning_memory)
    save_json(doc_dir / "dates.json", {"dates": dates, "date_summaries": date_summaries})

    dashboard = {
        "generated_at": now_jst_iso(),
        "is_sample": bool(
            predictions.get("is_sample")
            or performance.get("is_sample")
            or learning_memory.get("is_sample")
            or (results and results.get("is_sample"))
        ),
        "target_hit_rate": TARGET_HIT_RATE,
        "target_roi": TARGET_ROI,
        "frame_colors": {str(k): v for k, v in FRAME_COLORS.items()},
        "specialists": [
            {"id": a["id"], "name": a["name"], "short_name": a["short_name"]}
            for a in SPECIALIST_AGENTS
        ],
        "dates": dates,
        "date_summaries": date_summaries,
        "predictions": predictions,
        "win5": win5,
        "results": results,
        "performance": performance,
        "learning_memory": learning_memory,
    }
    out_path = doc_dir / "dashboard.json"
    save_json(out_path, dashboard)
    return out_path
