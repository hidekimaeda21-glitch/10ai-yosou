"""Sequential 10AI meeting engine (9 specialist AIs + 1 Chair AI)."""

from __future__ import annotations

import json
from typing import Any

from src.config import (
    ALLOWED_BET_TYPES,
    BET_REQUIRED_HORSES,
    GEMINI_CHAIR_MODEL,
    GEMINI_MODEL,
    ORDERED_BET_TYPES,
    SPECIALIST_AGENTS,
    TARGET_HIT_RATE,
    TARGET_ROI,
    now_jst_iso,
)
from src.gemini_client import BaseGeminiClient
from src.learning import format_learning_memory_for_prompt
from src.models import (
    BetTicket,
    ChairDecision,
    HorseEntry,
    LearningMemory,
    RaceInfo,
    RacePrediction,
    SpecialistPick,
    SpecialistReport,
)


def _compact_horse_for_agent(h: HorseEntry, agent_id: str) -> dict[str, Any]:
    """Select concise fields relevant to each specialist to minimize free-tier TPM."""
    base: dict[str, Any] = {
        "horse_no": h.horse_no,
        "frame_no": h.frame_no,
        "horse_name": h.horse_name,
        "sex_age": h.sex_age,
        "weight_carried": h.weight_carried,
    }
    if agent_id in ("track_weather", "course_draw", "pace_flow"):
        base["running_style"] = h.running_style
        base["win_odds"] = h.win_odds
        base["past_summary"] = [
            f"{p.surface}{p.distance}m({p.track_condition}) {p.finish_pos}着 通過:{p.passing_order} 上り:{p.last_3f}"
            for p in h.past_runs[:3]
        ]
    elif agent_id == "form_time":
        base["win_odds"] = h.win_odds
        base["past_runs"] = [
            {
                "date": p.date,
                "venue": p.venue,
                "race": p.race_name,
                "cond": f"{p.surface}{p.distance}m {p.track_condition}",
                "pos": f"{p.finish_pos}/{p.runners}" if p.finish_pos else "",
                "time": p.time_str,
                "margin": p.margin,
                "last_3f": p.last_3f,
            }
            for p in h.past_runs[:4]
        ]
    elif agent_id == "pedigree":
        base["sire"] = h.sire
        base["damsire"] = h.damsire
        base["win_odds"] = h.win_odds
    elif agent_id == "jockey_trainer":
        base["jockey"] = h.jockey
        base["trainer"] = h.trainer
        base["win_odds"] = h.win_odds
        base["prev_jockey"] = h.past_runs[0].jockey if h.past_runs else ""
    elif agent_id == "training_body":
        base["horse_weight"] = h.horse_weight
        base["weight_diff"] = h.weight_diff
        base["training_eval"] = h.training_eval
        base["training_detail"] = h.training_detail
        base["win_odds"] = h.win_odds
    elif agent_id == "odds_ev":
        base["win_odds"] = h.win_odds
        base["popularity"] = h.popularity
        base["jockey"] = h.jockey
        base["recent_pos"] = [p.finish_pos for p in h.past_runs[:3]]
    elif agent_id == "race_replay":
        base["running_style"] = h.running_style
        base["win_odds"] = h.win_odds
        base["replay_logs"] = [
            {
                "race": f"{p.venue}{p.surface}{p.distance}m {p.race_name}",
                "pos": f"{p.finish_pos}着 (差:{p.margin})",
                "passing": p.passing_order,
                "last_3f": p.last_3f,
                "laps": p.lap_times,
                "pace": p.pace_note,
                "trouble": p.trouble_note,
            }
            for p in h.past_runs[:3]
        ]
    return base


def build_race_context(race: RaceInfo, agent_id: str) -> str:
    """Build a compact JSON context string tailored to a specialist AI."""
    payload = {
        "race": {
            "race_id": race.race_id,
            "venue": race.venue,
            "race_no": race.race_no,
            "race_name": race.race_name,
            "grade_class": race.grade_class,
            "course": f"{race.surface}{race.distance}m ({race.direction})",
            "post_time": race.post_time,
            "is_win5": race.is_win5,
            "track": race.track.model_dump(),
        },
        "horses": [_compact_horse_for_agent(h, agent_id) for h in race.horses],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _specialist_system_prompt(agent: dict[str, Any]) -> str:
    return (
        f"[AGENT:{agent['id']}]\n"
        f"あなたはJRA競馬予想会議に参加する専門AI「{agent['name']}」です。\n"
        f"役割: {agent['role']}\n"
        f"重点分析項目: {agent['focus']}\n"
        "出力は必ず以下のJSON形式のみとしてください。\n"
        "{\n"
        '  "top_picks": [\n'
        '    {"horse_no": 整数, "horse_name": "馬名", "score": 0〜100整数, "reason": "40字以内の根拠"}\n'
        "  ],  // 上位3〜4頭\n"
        '  "key_insight": "レース全体の専門的見解（80字以内）",\n'
        '  "risk_flags": ["懸念点1", "懸念点2"],\n'
        '  "confidence": 0〜100整数\n'
        "}\n"
        "※存在しない馬番は絶対に出力しないでください。"
    )


def _chair_system_prompt() -> str:
    allowed = " / ".join(ALLOWED_BET_TYPES)
    return (
        "[ROLE:CHAIR]\n"
        "あなたは9体の専門AIの議論を統合する「議長AI」です。\n"
        f"絶対目標KPI: **的中率{TARGET_HIT_RATE:.0f}%以上・回収率{TARGET_ROI:.0f}%以上**。\n"
        "人間側からの固定買い目ルールはありません。レース構造・9体の意見の一致/対立・"
        "過去の学習メモリ（専門AIの信頼度重み・券種別成績・最新教訓）を踏まえて、\n"
        "1. 自信があるレースのみ `BUY`、期待値や確度が不足するレースは迷わず `SKIP` と自律判断してください。\n"
        f"2. `BUY` の場合、最適な券種（{allowed} から自律選択）・買い目・資金配分（100円単位・推奨合計1,000〜5,000円程度）を決定してください。\n"
        "3. `SKIP` の場合、`recommended_bets` は空配列 `[]`、`total_stake` は `0` にしてください。\n"
        "4. 根拠の要約（`summary`）は3〜5行の簡潔で読みやすい日本語にしてください。\n"
        "出力は必ず以下のJSON形式のみとしてください。\n"
        "{\n"
        '  "decision": "BUY" または "SKIP",\n'
        '  "confidence": 0〜100整数,\n'
        '  "marks": {\n'
        '    "◎": {"horse_no": 整数, "horse_name": "馬名"},\n'
        '    "○": {"horse_no": 整数, "horse_name": "馬名"},\n'
        '    "▲": {"horse_no": 整数, "horse_name": "馬名"},\n'
        '    "△": {"horse_no": 整数, "horse_name": "馬名"},\n'
        '    "☆": {"horse_no": 整数, "horse_name": "馬名"}\n'
        "  },\n"
        '  "recommended_bets": [\n'
        '    {"bet_type": "単勝|複勝|馬連|ワイド|馬単|3連複|3連単", "horses": [整数...], "combination": "例: 5-12", "amount": 100円単位整数, "rationale": "狙い"}\n'
        "  ],\n"
        '  "total_stake": 合計金額整数,\n'
        '  "summary": "3〜5行の要約",\n'
        '  "consensus_points": ["一致点1", "一致点2"],\n'
        '  "conflict_points": ["対立点1"]\n'
        "}"
    )


def _format_combination(bet_type: str, horses: list[int]) -> str:
    if bet_type in ORDERED_BET_TYPES:
        return "→".join(str(h) for h in horses)
    return "-".join(str(h) for h in sorted(horses))


def sanitize_chair_decision(raw: dict[str, Any], race: RaceInfo) -> ChairDecision:
    """Validate and sanitize Chair AI output against actual race entries and bet rules."""
    valid_map = {h.horse_no: h.horse_name for h in race.horses}

    decision_raw = str(raw.get("decision", "SKIP")).upper().strip()
    decision: str = "BUY" if decision_raw == "BUY" else "SKIP"
    confidence = max(0, min(100, int(raw.get("confidence", 50) or 50)))

    # Normalize marks (◎ ○ ▲ △ ☆)
    marks: dict[str, dict[str, Any]] = {}
    raw_marks = raw.get("marks") or {}
    if isinstance(raw_marks, dict):
        for symbol in ("◎", "○", "▲", "△", "☆"):
            entry = raw_marks.get(symbol)
            if isinstance(entry, dict) and entry.get("horse_no") is not None:
                hno = int(entry["horse_no"])
                if hno in valid_map:
                    marks[symbol] = {"horse_no": hno, "horse_name": valid_map[hno]}
            elif isinstance(entry, int) and entry in valid_map:
                marks[symbol] = {"horse_no": entry, "horse_name": valid_map[entry]}

    # Normalize bets
    clean_bets: list[BetTicket] = []
    if decision == "BUY":
        for item in raw.get("recommended_bets") or []:
            if not isinstance(item, dict):
                continue
            btype = str(item.get("bet_type", "")).strip()
            if btype not in ALLOWED_BET_TYPES:
                continue
            raw_horses = item.get("horses") or []
            if not isinstance(raw_horses, list):
                continue
            try:
                horses = [int(x) for x in raw_horses]
            except (ValueError, TypeError):
                continue
            req = BET_REQUIRED_HORSES[btype]
            if len(horses) != req or len(set(horses)) != req:
                continue
            if not all(h in valid_map for h in horses):
                continue
            if btype not in ORDERED_BET_TYPES:
                horses = sorted(horses)
            try:
                raw_amt = int(item.get("amount", 0))
            except (ValueError, TypeError):
                continue
            if raw_amt < 100:
                continue
            amount = (raw_amt // 100) * 100
            clean_bets.append(
                BetTicket(
                    bet_type=btype,
                    horses=horses,
                    combination=_format_combination(btype, horses),
                    amount=amount,
                    rationale=str(item.get("rationale", "")).strip()[:120],
                )
            )

    if decision == "BUY" and not clean_bets:
        decision = "SKIP"

    total_stake = sum(b.amount for b in clean_bets) if decision == "BUY" else 0
    if decision == "SKIP":
        clean_bets = []

    summary = str(raw.get("summary", "")).strip()
    consensus = [str(x).strip() for x in (raw.get("consensus_points") or []) if str(x).strip()][:5]
    conflicts = [str(x).strip() for x in (raw.get("conflict_points") or []) if str(x).strip()][:5]

    return ChairDecision(
        decision="BUY" if decision == "BUY" else "SKIP",
        confidence=confidence,
        marks=marks,
        recommended_bets=clean_bets,
        total_stake=total_stake,
        summary=summary,
        consensus_points=consensus,
        conflict_points=conflicts,
    )


def run_race_meeting(
    race: RaceInfo,
    client: BaseGeminiClient,
    learning_memory: LearningMemory,
    phase: str = "eve",
    specialist_model: str = GEMINI_MODEL,
    chair_model: str = GEMINI_CHAIR_MODEL,
) -> RacePrediction:
    """Run the sequential 10AI meeting: 9 specialist AIs followed by 1 Chair AI."""
    valid_map = {h.horse_no: h.horse_name for h in race.horses}
    specialist_reports: list[SpecialistReport] = []

    # Step 1-9: Sequential specialist AI calls
    for agent in SPECIALIST_AGENTS:
        aid = agent["id"]
        sys_prompt = _specialist_system_prompt(agent)
        ctx = build_race_context(race, aid)
        weight_info = learning_memory.agent_weights.get(aid, {})
        current_weight = weight_info.get("weight", 1.0)
        user_prompt = (
            f"以下のレースデータをもとに「{agent['name']}」として専門分析してください。"
            f"（現在のあなたの信頼度重み: {current_weight:.2f}）\n"
            f"```json\n{ctx}\n```"
        )
        raw = client.generate_json(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            model=specialist_model,
            max_output_tokens=900,
        )

        picks: list[SpecialistPick] = []
        for p in (raw.get("top_picks") or [])[:4]:
            if not isinstance(p, dict):
                continue
            try:
                hno = int(p["horse_no"])
            except (KeyError, ValueError, TypeError):
                continue
            if hno not in valid_map:
                continue
            picks.append(
                SpecialistPick(
                    horse_no=hno,
                    horse_name=valid_map[hno],
                    score=max(0, min(100, int(p.get("score", 70) or 70))),
                    reason=str(p.get("reason", "")).strip()[:80],
                )
            )

        specialist_reports.append(
            SpecialistReport(
                agent_id=aid,
                agent_name=agent["name"],
                top_picks=picks,
                key_insight=str(raw.get("key_insight", "")).strip()[:160],
                risk_flags=[str(x).strip()[:80] for x in (raw.get("risk_flags") or [])[:4]],
                confidence=max(0, min(100, int(raw.get("confidence", 50) or 50))),
                model_used=str(raw.get("model_used") or specialist_model),
            )
        )

    # Step 10: Chair AI synthesis with injected learning memory
    memory_text = format_learning_memory_for_prompt(learning_memory)
    chair_payload = {
        "race": {
            "race_id": race.race_id,
            "venue": race.venue,
            "race_no": race.race_no,
            "race_name": race.race_name,
            "course": f"{race.surface}{race.distance}m ({race.direction})",
            "track": race.track.model_dump(),
            "is_win5": race.is_win5,
        },
        "horses": [
            {
                "horse_no": h.horse_no,
                "frame_no": h.frame_no,
                "horse_name": h.horse_name,
                "jockey": h.jockey,
                "win_odds": h.win_odds,
                "popularity": h.popularity,
            }
            for h in race.horses
        ],
        "specialist_reports": [
            {
                "agent_id": r.agent_id,
                "agent_name": r.agent_name,
                "reliability_weight": learning_memory.agent_weights.get(r.agent_id, {}).get("weight", 1.0),
                "confidence": r.confidence,
                "top_picks": [p.model_dump() for p in r.top_picks],
                "key_insight": r.key_insight,
                "risk_flags": r.risk_flags,
            }
            for r in specialist_reports
        ],
    }
    chair_user_prompt = (
        "以下は9体の専門AI会議レポートと過去の学習メモリです。"
        "信頼度重みの高いAIの意見と過去の教訓を重視して、BUY/SKIP判定・予想印・推奨買い目・根拠要約をJSONで出力してください。\n\n"
        f"{memory_text}\n\n"
        f"```json\n{json.dumps(chair_payload, ensure_ascii=False, indent=2)}\n```"
    )
    chair_raw = client.generate_json(
        system_prompt=_chair_system_prompt(),
        user_prompt=chair_user_prompt,
        model=chair_model,
        max_output_tokens=1500,
    )
    chair_decision = sanitize_chair_decision(chair_raw, race)

    return RacePrediction(
        race=race,
        phase="morning" if phase == "morning" else "eve",
        generated_at=now_jst_iso(),
        specialist_reports=specialist_reports,
        chair_decision=chair_decision,
    )
