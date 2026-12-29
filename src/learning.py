"""Self-evolving reflection AI and learning memory manager."""

from __future__ import annotations

import json
from typing import Any

from src.config import (
    GEMINI_MODEL,
    MAX_RECENT_LESSONS,
    MAX_VENUE_PATTERNS,
    SPECIALIST_AGENTS,
    WEIGHT_MAX,
    WEIGHT_MIN,
    now_jst_iso,
)
from src.gemini_client import BaseGeminiClient
from src.models import LearningMemory, RacePrediction, RaceResult, RaceSettlement
from src.settlement import is_ticket_hit


def evaluate_specialist_accuracy(
    prediction: RacePrediction,
    result: RaceResult,
) -> dict[str, dict[str, Any]]:
    """Measure whether each specialist AI's top picks finished 1st or top 3."""
    winner = None
    top3: set[int] = set()
    for row in result.finishing_order:
        rank = row.get("rank")
        hno = row.get("horse_no")
        if rank == 1 and hno is not None:
            winner = int(hno)
        if rank in (1, 2, 3) and hno is not None:
            top3.add(int(hno))

    eval_map: dict[str, dict[str, Any]] = {}
    for rep in prediction.specialist_reports:
        picked_nos = [p.horse_no for p in rep.top_picks]
        top1_pick = picked_nos[0] if picked_nos else None
        hit_top1 = winner is not None and top1_pick == winner
        hit_top3 = bool(set(picked_nos[:3]) & top3)
        eval_map[rep.agent_id] = {
            "agent_name": rep.agent_name,
            "top1_pick": top1_pick,
            "hit_top1": hit_top1,
            "hit_top3": hit_top3,
        }
    return eval_map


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
    """Update specialist weights, bet-type ROI stats, skip calibration, and lessons."""
    pred_map = {p.race.race_id: p for p in predictions}

    # Ensure every specialist entry exists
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

    buy_confs: list[int] = []
    skip_confs: list[int] = []

    for settlement in settlements:
        pred = pred_map.get(settlement.race_id)
        result = results_map.get(settlement.race_id)
        if not pred or not result:
            continue

        if settlement.decision == "BUY":
            buy_confs.append(pred.chair_decision.confidence)
        else:
            skip_confs.append(pred.chair_decision.confidence)

        # 1. Update specialist reliability weights smoothly within [WEIGHT_MIN, WEIGHT_MAX]
        spec_eval = evaluate_specialist_accuracy(pred, result)
        hit_agents: list[str] = []
        for aid, info in spec_eval.items():
            entry = memory.agent_weights[aid]
            entry["evaluated"] = int(entry.get("evaluated", 0)) + 1
            if info["hit_top1"]:
                entry["top1_hits"] = int(entry.get("top1_hits", 0)) + 1
            if info["hit_top3"]:
                entry["top3_hits"] = int(entry.get("top3_hits", 0)) + 1
                hit_agents.append(info["agent_name"])
            delta = 0.0
            if info["hit_top1"]:
                delta += 0.08
            elif info["hit_top3"]:
                delta += 0.03
            else:
                delta -= 0.025
            new_w = float(entry.get("weight", 1.0)) + delta
            entry["weight"] = round(max(WEIGHT_MIN, min(WEIGHT_MAX, new_w)), 3)

        settlement.hit_agents = hit_agents

        # 2. Update bet-type stats for BUY races
        if settlement.decision == "BUY":
            for ticket in pred.chair_decision.recommended_bets:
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
            if venue_pat and venue_pat not in memory.venue_patterns:
                memory.venue_patterns.insert(0, f"[{settlement.venue}] {venue_pat}")
        else:
            settlement.reflection_summary = "見送り判定（SKIP）として資金を温存。"

    # Cap memory lists to keep future prompts concise
    memory.recent_lessons = memory.recent_lessons[:MAX_RECENT_LESSONS]
    memory.venue_patterns = memory.venue_patterns[:MAX_VENUE_PATTERNS]

    # Update skip calibration stats
    cal = memory.skip_calibration
    cal["total_skips"] = int(cal.get("total_skips", 0)) + len(skip_confs)
    if buy_confs:
        cal["avg_buy_confidence"] = round(sum(buy_confs) / len(buy_confs), 1)
    if skip_confs:
        cal["avg_skip_confidence"] = round(sum(skip_confs) / len(skip_confs), 1)
    cal["avoided_losses_note"] = (
        f"累計見送り {cal['total_skips']}鞍。"
        f"BUY平均自信度 {cal['avg_buy_confidence']} / SKIP平均自信度 {cal['avg_skip_confidence']}。"
    )
    memory.updated_at = now_jst_iso()
    return memory


def format_learning_memory_for_prompt(memory: LearningMemory) -> str:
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
    lines.append("- 専門AI信頼度重み:")
    for a in sorted_agents:
        ev = int(a.get("evaluated", 0))
        t3 = int(a.get("top3_hits", 0))
        rate = f"{(t3 / ev * 100):.0f}%" if ev > 0 else "-"
        lines.append(f"  - {a.get('name')}: 重み {float(a.get('weight', 1.0)):.2f} (上位3着率 {rate}, {ev}戦)")

    if memory.bet_type_stats:
        lines.append("- 券種別実績:")
        for btype, st in memory.bet_type_stats.items():
            lines.append(
                f"  - {btype}: {st.get('hits', 0)}/{st.get('count', 0)}的中 / 回収率 {st.get('roi', 0.0)}%"
            )

    if memory.recent_lessons:
        lines.append("- 最新の教訓:")
        for item in memory.recent_lessons[:5]:
            lines.append(f"  - [{item.get('race')}] {item.get('lesson')}")

    if memory.venue_patterns:
        lines.append("- 競馬場バイアス知見:")
        for pat in memory.venue_patterns[:3]:
            lines.append(f"  - {pat}")

    return "\n".join(lines)
