"""WIN5 target reuse and 3-tier budget plan generator."""

from __future__ import annotations

import json
import math
from typing import Any, Callable

from src.agents import run_race_meeting
from src.config import GEMINI_CHAIR_MODEL, GEMINI_MODEL, WIN5_PLAN_BOUNDS, now_jst_iso
from src.gemini_client import BaseGeminiClient
from src.learning import format_learning_memory_for_prompt
from src.models import (
    LearningMemory,
    RaceInfo,
    RacePrediction,
    Win5LegPick,
    Win5Plan,
    Win5Prediction,
)


def collect_win5_predictions(
    win5_race_ids: list[str],
    existing_predictions: dict[str, RacePrediction],
    race_loader: Callable[[str, int], RaceInfo],
    client: BaseGeminiClient,
    learning_memory: LearningMemory,
    phase: str = "eve",
    on_prediction: Callable[[RacePrediction], None] | None = None,
) -> list[RacePrediction]:
    """Reuse existing 9R-12R 10AI predictions for WIN5 races; run meetings only when missing."""
    results: list[RacePrediction] = []
    for leg_no, race_id in enumerate(win5_race_ids[:5], start=1):
        if race_id in existing_predictions:
            pred = existing_predictions[race_id]
            pred.race.is_win5 = True
            pred.race.win5_leg = leg_no
            results.append(pred)
        else:
            race = race_loader(race_id, leg_no)
            race.is_win5 = True
            race.win5_leg = leg_no
            pred = run_race_meeting(
                race=race,
                client=client,
                learning_memory=learning_memory,
                phase=phase,
                specialist_model=GEMINI_MODEL,
                chair_model=GEMINI_CHAIR_MODEL,
            )
            existing_predictions[race_id] = pred
            if on_prediction is not None:
                on_prediction(pred)
            results.append(pred)
    return results


def _mark_map(pred: RacePrediction) -> dict[int, str]:
    """Map horse_no to its Chair AI mark symbol (◎/○/▲/△/☆)."""
    mapping: dict[int, str] = {}
    for sym in ("◎", "○", "▲", "△", "☆"):
        entry = pred.chair_decision.marks.get(sym)
        if isinstance(entry, dict) and entry.get("horse_no") is not None:
            no = int(entry["horse_no"])
            if no not in mapping:
                mapping[no] = sym
        elif isinstance(entry, int) and entry not in mapping:
            mapping[entry] = sym
    return mapping


def _candidate_ranking(pred: RacePrediction) -> list[dict[str, Any]]:
    """Build ordered candidate horses from Chair marks and specialist weighted scores."""
    horses_by_no = {h.horse_no: h for h in pred.race.horses}
    marks = _mark_map(pred)
    ordered_nos: list[int] = []
    for sym in ("◎", "○", "▲", "△", "☆"):
        entry = pred.chair_decision.marks.get(sym)
        if isinstance(entry, dict) and entry.get("horse_no") in horses_by_no:
            no = int(entry["horse_no"])
            if no not in ordered_nos:
                ordered_nos.append(no)

    # Supplement with specialist consensus scores
    scores: dict[int, float] = {}
    for rep in pred.specialist_reports:
        for idx, pick in enumerate(rep.top_picks):
            scores[pick.horse_no] = scores.get(pick.horse_no, 0.0) + pick.score * (1.0 - idx * 0.1)
    for no in sorted(scores.keys(), key=lambda x: scores[x], reverse=True):
        if no in horses_by_no and no not in ordered_nos:
            ordered_nos.append(no)
    for h in pred.race.horses:
        if h.horse_no not in ordered_nos:
            ordered_nos.append(h.horse_no)

    return [
        {
            "horse_no": no,
            "horse_name": horses_by_no[no].horse_name,
            "frame_no": horses_by_no[no].frame_no,
            "win_odds": horses_by_no[no].win_odds,
            "popularity": horses_by_no[no].popularity,
            "mark": marks.get(no, ""),
        }
        for no in ordered_nos[:6]
    ]


def _win5_system_prompt() -> str:
    return (
        "[ROLE:WIN5]\n"
        "あなたはJRAのWIN5予想プランナーAIです。\n"
        "5レースそれぞれの10AI会議結果・自信度・候補馬をもとに、予算別・点数別の4プランを作成してください。\n"
        "1. `compact`（少点数プラン）: 目安 800円前後（4〜16点）。自信度が高い2鞍を1点固定。\n"
        "2. `select16`（厳選16点プラン）: 固定 1,600円（16点）。最も自信度の高い1鞍を1頭固定、残り4鞍を2頭ずつ（1×2×2×2×2=16点）。コスパ重視。\n"
        "3. `standard`（標準プラン）: 目安 3,200円前後（18〜42点）。バランス重視。\n"
        "4. `wide`（広めプラン）: 目安 7,200円前後（45〜108点）。穴・波乱まで網羅。\n"
        "点数は 5レースそれぞれの選定頭数の積 × 100円 です。\n"
        "出力は必ず以下のJSON形式のみとしてください。\n"
        "{\n"
        '  "plans": [\n'
        "    {\n"
        '      "plan_id": "compact" | "select16" | "standard" | "wide",\n'
        '      "name": "プラン名",\n'
        '      "strategy_label": "本命寄り / コスパ重視 / バランス重視 / 穴狙い 等",\n'
        '      "concept": "狙いの簡潔な説明（60字以内）",\n'
        '      "legs": [\n'
        '        {"leg_no": 1, "race_id": "...", "horses": [{"horse_no": 整数, "horse_name": "馬名"}]}\n'
        "      ]\n"
        "    }\n"
        "  ]\n"
        "}"
    )


def _normalize_plan(
    raw_plan: dict[str, Any],
    plan_id: str,
    win5_preds: list[RacePrediction],
    candidates_per_leg: list[list[dict[str, Any]]],
) -> Win5Plan:
    defaults = {
        "compact": ("少点数プラン", "本命寄り", "自信度の高い軸を固定し少点数で的中を狙う。"),
        "select16": (
            "厳選16点プラン",
            "コスパ重視",
            "最も自信度の高い1鞍を1頭固定し、残り4鞍を2頭ずつカバーする実戦・コスパ重視プラン。",
        ),
        "standard": ("標準プラン", "バランス重視", "軸と混戦を見極めて配分する王道プラン。"),
        "wide": ("広めプラン", "穴狙い・波乱対応", "伏兵まで押さえて高配当決着を取り切る。"),
    }
    def_name, def_label, def_concept = defaults[plan_id]
    bounds = WIN5_PLAN_BOUNDS[plan_id]
    raw_legs = {int(l.get("leg_no", i + 1)): l for i, l in enumerate(raw_plan.get("legs") or []) if isinstance(l, dict)}

    fixed_idx = (
        max(range(len(win5_preds)), key=lambda i: (win5_preds[i].chair_decision.confidence, -i))
        if (plan_id == "select16" and win5_preds)
        else -1
    )

    legs: list[Win5LegPick] = []
    for idx, pred in enumerate(win5_preds):
        valid_horses = {h.horse_no: h for h in pred.race.horses}
        marks = _mark_map(pred)
        selected: list[dict[str, Any]] = []
        seen: set[int] = set()
        raw_leg = raw_legs.get(idx + 1, {})
        for h in raw_leg.get("horses") or []:
            try:
                no = int(h["horse_no"]) if isinstance(h, dict) else int(h)
            except (KeyError, ValueError, TypeError):
                continue
            if no in valid_horses and no not in seen:
                seen.add(no)
                he = valid_horses[no]
                selected.append(
                    {
                        "horse_no": no,
                        "horse_name": he.horse_name,
                        "frame_no": he.frame_no,
                        "win_odds": he.win_odds,
                        "popularity": he.popularity,
                        "mark": marks.get(no, ""),
                    }
                )

        if plan_id == "select16":
            target_n = min(len(valid_horses), 1 if idx == fixed_idx else 2)
            for cand in candidates_per_leg[idx]:
                if len(selected) >= target_n:
                    break
                if cand["horse_no"] not in seen:
                    seen.add(cand["horse_no"])
                    selected.append(cand)
            selected = selected[:target_n]
        elif not selected and candidates_per_leg[idx]:
            selected.append(candidates_per_leg[idx][0])

        legs.append(
            Win5LegPick(
                leg_no=idx + 1,
                race_id=pred.race.race_id,
                venue=pred.race.venue,
                race_no=pred.race.race_no,
                race_name=pred.race.race_name,
                horses=selected,
            )
        )

    # Guard combination bounds cleanly
    def combos(ls: list[Win5LegPick]) -> int:
        return math.prod(len(l.horses) for l in ls) if ls else 0

    if plan_id != "select16":
        while combos(legs) * 100 > bounds["max_cost"]:
            # Trim 1 horse from the leg with the most selections (keeping >= 1)
            trimmable = [l for l in legs if len(l.horses) > 1]
            if not trimmable:
                break
            target = max(
                trimmable,
                key=lambda l: (len(l.horses), win5_preds[l.leg_no - 1].chair_decision.confidence),
            )
            target.horses.pop()

        while combos(legs) * 100 < bounds["min_cost"]:
            # Add 1 candidate to the lowest-confidence leg with room
            expandable = [
                l for l in legs if len(l.horses) < min(4, len(candidates_per_leg[l.leg_no - 1]))
            ]
            if not expandable:
                break
            target = min(
                expandable,
                key=lambda l: (len(l.horses), win5_preds[l.leg_no - 1].chair_decision.confidence),
            )
            existing_nos = {h["horse_no"] for h in target.horses}
            for cand in candidates_per_leg[target.leg_no - 1]:
                if cand["horse_no"] not in existing_nos:
                    target.horses.append(cand)
                    break

    total_combos = combos(legs)
    if plan_id == "select16":
        plan_name = def_name
        plan_label = def_label
        plan_concept = def_concept
    else:
        plan_name = str(raw_plan.get("name") or def_name)
        plan_label = str(raw_plan.get("strategy_label") or def_label)
        plan_concept = str(raw_plan.get("concept") or def_concept)

    return Win5Plan(
        plan_id=plan_id,  # type: ignore[arg-type]
        name=plan_name,
        strategy_label=plan_label,
        concept=plan_concept,
        legs=legs,
        combinations=total_combos,
        total_cost=total_combos * 100,
    )


def generate_win5_plans(
    race_date: str,
    phase: str,
    win5_predictions: list[RacePrediction],
    client: BaseGeminiClient,
    learning_memory: LearningMemory,
    model: str = GEMINI_CHAIR_MODEL,
) -> Win5Prediction:
    """Generate 4 WIN5 budget/combination plans from 5 race predictions."""
    if len(win5_predictions) != 5:
        raise ValueError(f"WIN5 requires exactly 5 predictions, got {len(win5_predictions)}")

    candidates_per_leg = [_candidate_ranking(p) for p in win5_predictions]
    legs_payload = []
    target_races = []
    for idx, (pred, cands) in enumerate(zip(win5_predictions, candidates_per_leg), start=1):
        legs_payload.append(
            {
                "leg_no": idx,
                "race_id": pred.race.race_id,
                "venue": pred.race.venue,
                "race_no": pred.race.race_no,
                "race_name": pred.race.race_name,
                "decision": pred.chair_decision.decision,
                "confidence": pred.chair_decision.confidence,
                "candidates": cands,
            }
        )
        target_races.append(
            {
                "leg_no": idx,
                "race_id": pred.race.race_id,
                "venue": pred.race.venue,
                "race_no": pred.race.race_no,
                "race_name": pred.race.race_name,
                "course": f"{pred.race.surface}{pred.race.distance}m",
                "confidence": pred.chair_decision.confidence,
            }
        )

    user_prompt = (
        "以下のWIN5対象5レースの10AI会議結果をもとに、4プランを作成してください。\n\n"
        f"{format_learning_memory_for_prompt(learning_memory)}\n\n"
        f"```json\n{json.dumps({'race_date': race_date, 'legs': legs_payload}, ensure_ascii=False, indent=2)}\n```"
    )
    raw = client.generate_json(
        system_prompt=_win5_system_prompt(),
        user_prompt=user_prompt,
        model=model,
        max_output_tokens=1800,
    )
    raw_plans_map = {
        str(p.get("plan_id", "")): p
        for p in (raw.get("plans") or [])
        if isinstance(p, dict)
    }

    plans = [
        _normalize_plan(raw_plans_map.get(pid, {}), pid, win5_predictions, candidates_per_leg)
        for pid in ("compact", "select16", "standard", "wide")
    ]
    return Win5Prediction(
        race_date=race_date,
        phase="morning" if phase == "morning" else "eve",
        generated_at=now_jst_iso(),
        plans=plans,
        target_races=target_races,
    )
