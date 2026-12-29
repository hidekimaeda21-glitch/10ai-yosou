"""Self-evolving reflection AI and learning memory manager."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from src.config import (
    CONSOLIDATE_EVERY_N,
    GEMINI_MODEL,
    MAX_CONSOLIDATED_LESSONS,
    MAX_RECENT_LESSONS,
    MAX_VENUE_PATTERNS,
    SPECIALIST_AGENTS,
    WEIGHT_MAX,
    WEIGHT_MIN,
    now_jst_iso,
)
from src.gemini_client import BaseGeminiClient
from src.models import LearningMemory, RacePrediction, RaceResult, RaceSettlement
from src.settlement import is_ticket_hit, is_ticket_refunded

logger = logging.getLogger(__name__)


def evaluate_specialist_accuracy(
    prediction: RacePrediction,
    result: RaceResult,
) -> dict[str, dict[str, Any]]:
    """Measure each specialist AI's accuracy (dead-heat safe) and payout-based ROI score."""
    winners: set[int] = set()
    top3: set[int] = set()
    for row in result.finishing_order:
        rank = row.get("rank")
        hno = row.get("horse_no")
        if rank == 1 and hno is not None:
            winners.add(int(hno))
        if rank in (1, 2, 3) and hno is not None:
            top3.add(int(hno))

    win_payouts = {
        int(e["horses"][0]): int(e.get("payout", 0))
        for e in result.payouts.get("単勝", [])
        if e.get("horses")
    }
    place_payouts = {
        int(e["horses"][0]): int(e.get("payout", 0))
        for e in result.payouts.get("複勝", [])
        if e.get("horses")
    }

    eval_map: dict[str, dict[str, Any]] = {}
    for rep in prediction.specialist_reports:
        picked_nos = [p.horse_no for p in rep.top_picks]
        top1_pick = picked_nos[0] if picked_nos else None
        top3_picks = picked_nos[:3]
        hit_top1 = top1_pick is not None and top1_pick in winners
        top3_match_count = len(set(top3_picks) & top3)
        hit_top3 = top3_match_count > 0

        if win_payouts:
            win_return = win_payouts.get(top1_pick, 0) if top1_pick is not None else 0
        else:
            win_return = 300 if hit_top1 else 0

        if place_payouts:
            place_returns = [place_payouts.get(h, 0) for h in top3_picks]
        else:
            place_returns = [150 if h in top3 else 0 for h in top3_picks]

        place_return_sum = sum(place_returns)
        place_stake = 100 * len(top3_picks)
        avg_place_roi = (place_return_sum / place_stake) if place_stake > 0 else 0.0

        # Cap single-race ROI ratios so one longshot does not destabilize weights
        win_roi_capped = min(5.0, win_return / 100.0)
        place_roi_capped = min(3.0, avg_place_roi)
        perf_score = round(
            0.55 * win_roi_capped
            + 0.45 * place_roi_capped
            + (0.25 if hit_top1 else 0.0)
            + 0.10 * top3_match_count,
            4,
        )

        eval_map[rep.agent_id] = {
            "agent_name": rep.agent_name,
            "top1_pick": top1_pick,
            "hit_top1": hit_top1,
            "hit_top3": hit_top3,
            "win_return": win_return,
            "place_stake": place_stake,
            "place_return_sum": place_return_sum,
            "perf_score": perf_score,
        }
    return eval_map


def _normalize_agent_weights(agent_weights: dict[str, dict[str, Any]], target_mean: float = 1.0) -> None:
    """Keep all specialist weights within [WEIGHT_MIN, WEIGHT_MAX] with mean centered at target_mean."""
    keys = list(agent_weights.keys())
    if not keys:
        return
    vals = {k: max(WEIGHT_MIN, min(WEIGHT_MAX, float(agent_weights[k].get("weight", target_mean)))) for k in keys}
    for _ in range(10):
        cur_mean = sum(vals.values()) / len(vals)
        diff = target_mean - cur_mean
        if abs(diff) < 1e-6:
            break
        adjustable = [
            k
            for k in keys
            if (diff > 0 and vals[k] < WEIGHT_MAX - 1e-9) or (diff < 0 and vals[k] > WEIGHT_MIN + 1e-9)
        ]
        if not adjustable:
            break
        step = diff * len(vals) / len(adjustable)
        for k in adjustable:
            vals[k] = max(WEIGHT_MIN, min(WEIGHT_MAX, vals[k] + step))

    for k in keys:
        agent_weights[k]["weight"] = round(vals[k], 3)


def _reflection_system_prompt() -> str:
    return (
        "[ROLE:REFLECTION]\n"
        "あなたは10AI予想会議の「振り返りAI」です。\n"
        "レース予想・結果・払戻・各専門AIの的中状況をもとに、自己進化のための教訓をJSONで出力してください。\n"
        "{\n"
        '  "reflection_summary": "的中/不的中の主要因の分析（80字以内）",\n'
        '  "lesson": "次回の10AI会議で必ず活かす具体的な教訓（70字以内）",\n'
        '  "venue_pattern": "競馬場・条件に関するバイアス知見（60字以内）",\n'
        '  "key_factor": "短い英語スネークケースタグ"\n'
        "}"
    )


def _consolidate_system_prompt() -> str:
    return (
        "[ROLE:CONSOLIDATE]\n"
        "あなたは10AI予想会議の「教訓統合AI」です。\n"
        "直近の振り返り教訓一覧から、1レース限りの偶然（ノイズ）を排除し、"
        "繰り返し再現される普遍的な戦略原則を3〜5個に要約してJSONで出力してください。\n"
        "{\n"
        '  "consolidated_lessons": ["原則1（70字以内）", "原則2（70字以内）", "原則3（70字以内）"]\n'
        "}"
    )


def consolidate_lessons(
    memory: LearningMemory,
    client: BaseGeminiClient,
    model: str = GEMINI_MODEL,
) -> list[str]:
    """Distill recent race-by-race lessons into stable long-term principles."""
    payload = {
        "total_reflections": memory.total_reflections,
        "previous_consolidated": memory.consolidated_lessons,
        "recent_lessons": memory.recent_lessons[:MAX_RECENT_LESSONS],
    }
    user_prompt = (
        "以下の直近の教訓から過学習を避け、次回以降の10AI会議で安定して効く原則を3〜5個に統合してください。\n"
        f"```json\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n```"
    )
    resp = client.generate_json(
        system_prompt=_consolidate_system_prompt(),
        user_prompt=user_prompt,
        model=model,
        max_output_tokens=600,
    )
    raw = resp.get("consolidated_lessons") or []
    cleaned = [str(item).strip()[:120] for item in raw if str(item).strip()][:MAX_CONSOLIDATED_LESSONS]
    if cleaned:
        memory.consolidated_lessons = cleaned
        memory.last_consolidated_at_reflections = memory.total_reflections
    return memory.consolidated_lessons


def run_reflection_ai(
    prediction: RacePrediction,
    result: RaceResult,
    settlement: RaceSettlement,
    specialist_eval: dict[str, dict[str, Any]],
    client: BaseGeminiClient,
    model: str = GEMINI_MODEL,
) -> dict[str, Any]:
    """Call Reflection AI to analyze hit/miss drivers and extract reusable lessons."""
    payload = {
        "race": f"{prediction.race.venue}{prediction.race.race_no}R {prediction.race.race_name} ({prediction.race.surface}{prediction.race.distance}m {prediction.race.track.condition})",
        "decision": settlement.decision,
        "confidence": prediction.chair_decision.confidence,
        "is_hit": settlement.is_hit,
        "stake": settlement.total_stake,
        "return": settlement.total_return,
        "profit": settlement.profit,
        "marks": prediction.chair_decision.marks,
        "top3_result": [
            {"rank": r.get("rank"), "horse_no": r.get("horse_no"), "horse_name": r.get("horse_name"), "pop": r.get("popularity")}
            for r in settlement.finishing_top3
        ],
        "hit_agents": [v["agent_name"] for v in specialist_eval.values() if v["hit_top3"]],
        "miss_agents": [v["agent_name"] for v in specialist_eval.values() if not v["hit_top3"]],
    }
    user_prompt = (
        "以下の予想結果と専門AIの的中状況を振り返り、次回会議で精度・回収率を高める教訓を抽出してください。\n"
        f"```json\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n```"
    )
    return client.generate_json(
        system_prompt=_reflection_system_prompt(),
        user_prompt=user_prompt,
        model=model,
        max_output_tokens=600,
    )


def update_learning_memory(
    memory: LearningMemory,
    predictions: list[RacePrediction],
    results_map: dict[str, RaceResult],
    settlements: list[RaceSettlement],
    client: BaseGeminiClient,
    model: str = GEMINI_MODEL,
) -> LearningMemory:
    """Update specialist weights (zero-sum relative), bet-type stats, skip calibration, and lessons."""
    pred_map = {p.race.race_id: p for p in predictions}

    # Ensure every specialist entry exists with ROI tracking fields
    for agent in SPECIALIST_AGENTS:
        aid = agent["id"]
        entry = memory.agent_weights.setdefault(
            aid,
            {
                "name": agent["name"],
                "weight": 1.0,
                "evaluated": 0,
                "top1_hits": 0,
                "top3_hits": 0,
                "win_stake": 0,
                "win_return": 0,
                "place_stake": 0,
                "place_return": 0,
                "roi": 0.0,
            },
        )
        entry.setdefault("win_stake", 0)
        entry.setdefault("win_return", 0)
        entry.setdefault("place_stake", 0)
        entry.setdefault("place_return", 0)
        entry.setdefault("roi", 0.0)

    learned_set = set(memory.learned_race_ids)
    buy_confs: list[int] = []
    skip_confs: list[int] = []

    for settlement in settlements:
        pred = pred_map.get(settlement.race_id)
        result = results_map.get(settlement.race_id)
        if not pred or not result:
            continue

        if settlement.race_id not in learned_set:
            memory.learned_race_ids.append(settlement.race_id)
            learned_set.add(settlement.race_id)

        if settlement.decision == "BUY":
            buy_confs.append(pred.chair_decision.confidence)
        else:
            skip_confs.append(pred.chair_decision.confidence)

        # 1. Update specialist reliability weights via zero-sum relative ROI performance
        spec_eval = evaluate_specialist_accuracy(pred, result)
        hit_agents: list[str] = []
        mean_score = (
            sum(info["perf_score"] for info in spec_eval.values()) / len(spec_eval)
            if spec_eval
            else 0.0
        )
        for aid, info in spec_eval.items():
            entry = memory.agent_weights[aid]
            entry["evaluated"] = int(entry.get("evaluated", 0)) + 1
            if info["hit_top1"]:
                entry["top1_hits"] = int(entry.get("top1_hits", 0)) + 1
            if info["hit_top3"]:
                entry["top3_hits"] = int(entry.get("top3_hits", 0)) + 1
                hit_agents.append(info["agent_name"])

            if info["top1_pick"] is not None:
                entry["win_stake"] = int(entry.get("win_stake", 0)) + 100
                entry["win_return"] = int(entry.get("win_return", 0)) + int(info["win_return"])
            entry["place_stake"] = int(entry.get("place_stake", 0)) + int(info["place_stake"])
            entry["place_return"] = int(entry.get("place_return", 0)) + int(info["place_return_sum"])
            total_sp_stake = int(entry["win_stake"]) + int(entry["place_stake"])
            total_sp_ret = int(entry["win_return"]) + int(entry["place_return"])
            entry["roi"] = round((total_sp_ret / total_sp_stake) * 100.0, 1) if total_sp_stake > 0 else 0.0

            rel_score = info["perf_score"] - mean_score
            delta = max(-0.08, min(0.08, rel_score * 0.05))
            entry["weight"] = float(entry.get("weight", 1.0)) + delta

        _normalize_agent_weights(memory.agent_weights, target_mean=1.0)
        settlement.hit_agents = hit_agents

        # 2. Update bet-type stats for BUY races (skipping refunded tickets)
        if settlement.decision == "BUY":
            for ticket in pred.chair_decision.recommended_bets:
                if is_ticket_refunded(ticket, result):
                    continue
                bstat = memory.bet_type_stats.setdefault(
                    ticket.bet_type,
                    {"count": 0, "hits": 0, "stake": 0, "return": 0, "roi": 0.0},
                )
                bstat["count"] += 1
                bstat["stake"] += ticket.amount
                hit, ret = is_ticket_hit(ticket, result)
                if hit:
                    bstat["hits"] += 1
                    bstat["return"] += ret
                bstat["roi"] = round((bstat["return"] / bstat["stake"]) * 100.0, 1) if bstat["stake"] > 0 else 0.0

        # 3. Call Reflection AI for BUY races (and up to 1 SKIP check per race day when small)
        if settlement.decision == "BUY" or len(settlements) <= 4:
            ref = run_reflection_ai(pred, result, settlement, spec_eval, client, model=model)
            summary = str(ref.get("reflection_summary", "")).strip()
            lesson = str(ref.get("lesson", "")).strip()
            venue_pat = str(ref.get("venue_pattern", "")).strip()

            settlement.reflection_summary = summary
            memory.total_reflections += 1

            if lesson:
                memory.recent_lessons.insert(
                    0,
                    {
                        "race_date": settlement.race_date,
                        "race": f"{settlement.venue}{settlement.race_no}R {settlement.race_name}",
                        "decision": settlement.decision,
                        "is_hit": settlement.is_hit,
                        "lesson": lesson,
                        "key_factor": str(ref.get("key_factor", "")),
                    },
                )
            if venue_pat:
                tagged = f"[{settlement.venue}/{pred.race.surface}] {venue_pat}"
                if tagged not in memory.venue_patterns:
                    memory.venue_patterns.insert(0, tagged)
        else:
            settlement.reflection_summary = "見送り判定（SKIP）として資金を温存。"

    # Cap memory lists to keep future prompts concise
    memory.recent_lessons = memory.recent_lessons[:MAX_RECENT_LESSONS]
    memory.venue_patterns = memory.venue_patterns[:MAX_VENUE_PATTERNS]

    # Periodic meta-distillation to suppress overfitting to single-race noise
    if (
        memory.recent_lessons
        and memory.total_reflections - memory.last_consolidated_at_reflections >= CONSOLIDATE_EVERY_N
    ):
        try:
            consolidate_lessons(memory, client, model=model)
        except Exception as exc:
            logger.warning("Lesson consolidation failed (continuing with recent lessons): %s", exc)

    # Update skip calibration stats with true cumulative averages (backward-compatible)
    cal = memory.skip_calibration
    prev_skip_count = int(cal.get("skip_count", cal.get("total_skips", 0)))
    prev_skip_sum = float(
        cal.get("skip_conf_sum", round(prev_skip_count * float(cal.get("avg_skip_confidence", 0.0)), 2))
    )
    prev_buy_count = int(cal.get("buy_count", 0))
    prev_buy_sum = float(
        cal.get("buy_conf_sum", round(prev_buy_count * float(cal.get("avg_buy_confidence", 0.0)), 2))
    )

    new_skip_count = prev_skip_count + len(skip_confs)
    new_skip_sum = prev_skip_sum + sum(skip_confs)
    new_buy_count = prev_buy_count + len(buy_confs)
    new_buy_sum = prev_buy_sum + sum(buy_confs)

    cal["skip_count"] = new_skip_count
    cal["skip_conf_sum"] = round(new_skip_sum, 2)
    cal["buy_count"] = new_buy_count
    cal["buy_conf_sum"] = round(new_buy_sum, 2)
    cal["total_skips"] = new_skip_count
    if new_buy_count > 0:
        cal["avg_buy_confidence"] = round(new_buy_sum / new_buy_count, 1)
    if new_skip_count > 0:
        cal["avg_skip_confidence"] = round(new_skip_sum / new_skip_count, 1)
    cal["avoided_losses_note"] = (
        f"累計見送り {cal['total_skips']}鞍。"
        f"BUY平均自信度 {cal['avg_buy_confidence']} / SKIP平均自信度 {cal['avg_skip_confidence']}。"
    )
    memory.updated_at = now_jst_iso()
    return memory


def _filter_venue_patterns(patterns: list[str], venue: str = "", surface: str = "") -> list[str]:
    """Return up to 3 venue patterns matching the target venue and surface."""
    if not venue and not surface:
        return patterns[:3]

    opposite_surface = "ダート" if surface == "芝" else ("芝" if surface == "ダート" else "")
    exact: list[str] = []
    fallback: list[str] = []

    for pat in patterns:
        tag_m = re.match(r"^\[([^/\]]+)(?:/([^\]]+))?\]", pat)
        tag_venue = tag_m.group(1) if tag_m else ""
        tag_surface = tag_m.group(2) if (tag_m and tag_m.group(2)) else ""

        # Skip explicitly tagged patterns for a different venue or surface
        if venue and tag_venue and tag_venue != venue:
            continue
        if surface and tag_surface and tag_surface != surface:
            continue

        has_venue = (not venue) or (tag_venue == venue) or (venue in pat)
        has_surface = (not surface) or (tag_surface == surface) or (surface in pat)

        if venue and surface and tag_venue == venue and tag_surface == surface:
            exact.append(pat)
        elif has_venue and has_surface:
            exact.append(pat)
        elif has_venue and (not opposite_surface or opposite_surface not in pat):
            fallback.append(pat)

    return (exact + fallback)[:3]


def format_learning_memory_for_prompt(
    memory: LearningMemory,
    venue: str = "",
    surface: str = "",
) -> str:
    """Format compact Japanese summary of learning memory for prompt injection."""
    lines: list[str] = ["【過去の学習メモリ（自己進化データ）】"]
    if memory.total_reflections == 0:
        lines.append("- 初回運用フェーズのため全専門AIの信頼度重みは均等(1.00)です。")
        return "\n".join(lines)

    # Top and bottom specialist weights
    sorted_agents = sorted(
        memory.agent_weights.values(),
        key=lambda a: float(a.get("weight", 1.0)),
        reverse=True,
    )
    lines.append("- 専門AI信頼度重み（平均1.00の相対評価）:")
    for a in sorted_agents:
        ev = int(a.get("evaluated", 0))
        t3 = int(a.get("top3_hits", 0))
        rate = f"{(t3 / ev * 100):.0f}%" if ev > 0 else "-"
        roi_str = f", 回収 {float(a.get('roi', 0.0)):.0f}%" if (ev > 0 and "roi" in a) else ""
        lines.append(f"  - {a.get('name')}: 重み {float(a.get('weight', 1.0)):.2f} (上位3着率 {rate}{roi_str}, {ev}戦)")

    if memory.bet_type_stats:
        lines.append("- 券種別実績:")
        for btype, st in memory.bet_type_stats.items():
            lines.append(
                f"  - {btype}: {st.get('hits', 0)}/{st.get('count', 0)}的中 / 回収率 {st.get('roi', 0.0)}%"
            )

    if memory.consolidated_lessons:
        lines.append("- 統合ルール（長期教訓）:")
        for principle in memory.consolidated_lessons[:MAX_CONSOLIDATED_LESSONS]:
            lines.append(f"  - {principle}")

    if memory.recent_lessons:
        lines.append("- 最新の教訓:")
        limit = 3 if memory.consolidated_lessons else 5
        for item in memory.recent_lessons[:limit]:
            lines.append(f"  - [{item.get('race')}] {item.get('lesson')}")

    filtered_patterns = _filter_venue_patterns(memory.venue_patterns, venue=venue, surface=surface)
    if filtered_patterns:
        label = f"- 競馬場バイアス知見（{venue}{'・' + surface if surface else ''}）:" if venue else "- 競馬場バイアス知見:"
        lines.append(label)
        for pat in filtered_patterns:
            lines.append(f"  - {pat}")

    return "\n".join(lines)
