"""Sequential 10AI meeting engine (9 specialist AIs + 1 Chair AI)."""

from __future__ import annotations

import json
from typing import Any

from src.config import (
    ALLOWED_BET_TYPES,
    BET_REQUIRED_HORSES,
    GEMINI_CHAIR_MODEL,
    GEMINI_MODEL,
    MAX_RACE_STAKE,
    MIN_BUY_CONFIDENCE,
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


def _draw_zone(frame_no: int) -> str:
    if frame_no <= 2:
        return "内枠"
    if frame_no <= 5:
        return "中枠"
    return "外枠"


def _compact_horse_for_agent(
    h: HorseEntry,
    agent_id: str,
    race: RaceInfo | None = None,
) -> dict[str, Any]:
    """Select concise, role-differentiated fields per specialist; hide odds from all except odds_ev."""
    base: dict[str, Any] = {
        "horse_no": h.horse_no,
        "frame_no": h.frame_no,
        "horse_name": h.horse_name,
        "sex_age": h.sex_age,
        "weight_carried": h.weight_carried,
    }
    target_surface = race.surface if race else ""
    target_venue = race.venue if race else ""
    target_dist = race.distance if race else 0

    if agent_id == "track_weather":
        base["running_style"] = h.running_style or "不明"
        same_surf = [p for p in h.past_runs if not target_surface or p.surface == target_surface][:4]
        heavy = [p for p in h.past_runs if p.track_condition in ("稍重", "重", "不良")][:4]
        base["same_surface_runs"] = [
            f"{p.date} {p.surface}{p.distance}m({p.track_condition}) {p.finish_pos}着 差:{p.margin}"
            for p in same_surf
        ]
        base["heavy_track_runs"] = [
            f"{p.date} {p.surface}{p.distance}m({p.track_condition}) {p.finish_pos}着 差:{p.margin}"
            for p in heavy
        ]
    elif agent_id == "course_draw":
        base["draw_zone"] = _draw_zone(h.frame_no)
        base["running_style"] = h.running_style or "不明"
        same_venue = [p for p in h.past_runs if target_venue and p.venue == target_venue][:4]
        same_dist = [
            p
            for p in h.past_runs
            if target_dist and p.distance and abs(p.distance - target_dist) <= 200
        ][:4]
        base["same_venue_runs"] = [
            f"{p.surface}{p.distance}m {p.finish_pos}着 通過:{p.passing_order}"
            for p in same_venue
        ]
        base["same_distance_runs"] = [
            f"{p.venue}{p.surface}{p.distance}m {p.finish_pos}着 タイム:{p.time_str}"
            for p in same_dist
        ]
    elif agent_id == "pace_flow":
        base["running_style"] = h.running_style or "不明"
        base["recent_passing_orders"] = [p.passing_order for p in h.past_runs[:4] if p.passing_order]
        base["recent_last_3f"] = [p.last_3f for p in h.past_runs[:4] if p.last_3f is not None]
    elif agent_id == "form_time":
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
    elif agent_id == "jockey_trainer":
        prev_jockey = h.past_runs[0].jockey if h.past_runs else ""
        base["jockey"] = h.jockey
        base["trainer"] = h.trainer
        base["prev_jockey"] = prev_jockey
        base["jockey_changed"] = bool(prev_jockey and h.jockey and prev_jockey != h.jockey)
    elif agent_id == "training_body":
        base["horse_weight"] = h.horse_weight
        base["weight_diff"] = h.weight_diff
        base["training_eval"] = h.training_eval
        base["training_detail"] = h.training_detail
    elif agent_id == "odds_ev":
        # ONLY odds_ev receives win_odds and popularity (M-1 odds-blind design)
        base["win_odds"] = h.win_odds
        base["popularity"] = h.popularity
        base["jockey"] = h.jockey
        base["recent_pos"] = [p.finish_pos for p in h.past_runs[:3]]
    elif agent_id == "race_replay":
        base["running_style"] = h.running_style or "不明"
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
    race_block: dict[str, Any] = {
        "race_id": race.race_id,
        "venue": race.venue,
        "race_no": race.race_no,
        "race_name": race.race_name,
        "grade_class": race.grade_class,
        "course": f"{race.surface}{race.distance}m ({race.direction})",
        "post_time": race.post_time,
        "is_win5": race.is_win5,
        "track": race.track.model_dump(),
    }
    if agent_id == "pace_flow":
        dist: dict[str, int] = {"逃げ": 0, "先行": 0, "差し": 0, "追込": 0, "不明": 0}
        for h in race.horses:
            key = h.running_style if h.running_style in dist else "不明"
            dist[key] += 1
        race_block["pace_distribution"] = dist

    payload = {
        "race": race_block,
        "horses": [_compact_horse_for_agent(h, agent_id, race=race) for h in race.horses],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _specialist_system_prompt(agent: dict[str, Any]) -> str:
    odds_note = (
        "※単勝オッズ・人気と実力の乖離から期待値の高い馬を評価してください。\n"
        if agent["id"] == "odds_ev"
        else "※人気バイアス（アンカリング）を防ぐため、オッズ・人気は意図的に非公開です。純粋に担当分野の実力・適性だけで評価してください。\n"
    )
    return (
        f"[AGENT:{agent['id']}]\n"
        f"あなたはJRA競馬予想会議に参加する専門AI「{agent['name']}」です。\n"
        f"役割: {agent['role']}\n"
        f"重点分析項目: {agent['focus']}\n"
        f"{odds_note}"
        "※「調教評価」「当日馬体重」「クッション値・含水率」は前日予想や過去アーカイブでは構造上取得できない正常仕様です。"
        "これらの項目が空欄・nullでも推測・創作せず中立評価にとどめ、**それらを理由とした `confidence` の減点ペナルティ（40〜55への引き下げ）は絶対に行わないでください**。"
        "取得できているデータ（過去走・血統・斤量・オッズ・枠順・馬場状態）のみで正当に採点してください。\n"
        "※`confidence` の減点（40〜55）は、過去走データが極端に少ない新馬戦・未勝利戦や大混戦など、本質的な判断材料が本当に不足している場合のみに限定してください（必要に応じ `risk_flags` に明記）。\n"
        "出力は必ず以下のJSON形式のみとしてください。\n"
        "{\n"
        '  "top_picks": [\n'
        '    {"horse_no": 整数, "horse_name": "馬名", "score": 0〜100整数, "reason": "40字以内の根拠"}\n'
        "  ],  // 上位3〜4頭\n"
        '  "key_insight": "レース全体の専門的見解（80字以内）",\n'
        '  "risk_flags": ["懸念点1", "懸念点2"],\n'
        '  "confidence": 0〜100整数\n'
        "}\n"
        "※confidenceは漠然と固定せず、取得済みデータの根拠の強さ・上位勢の差に応じて40〜90の範囲でメリハリをつけて採点してください（新馬・未勝利等の過去走極少や大混戦は40〜55、明確な抜け馬がいる場合は75〜90）。\n"
        "※存在しない馬番は絶対に出力しないでください。"
    )


def _chair_system_prompt() -> str:
    allowed = " / ".join(ALLOWED_BET_TYPES)
    return (
        "[ROLE:CHAIR]\n"
        "あなたは9体の専門AIの議論を統合する「議長AI」です。\n"
        f"絶対目標KPI: **的中率{TARGET_HIT_RATE:.0f}%以上・回収率{TARGET_ROI:.0f}%以上**。\n"
        "※オッズ担当（`odds_ev`）を除く8体の専門AIは**オッズ非公開（ブラインド）**で純粋な実力・適性のみを評価しています。"
        "あなたはここで初めて「8体の純粋実力評価」と「`odds_ev`・`horses[].win_odds` の妙味評価」を突き合わせ、"
        "実力上位なのにオッズが美味しい馬で勝負し、過剰人気馬は厳しく見送ってください。\n"
        "レース構造・9体の意見の一致/対立・`consensus_metrics` の客観数値・過去の学習メモリ（専門AIの信頼度重み・券種別成績・最新教訓）を踏まえて、メリハリよく判断してください。\n\n"
        "【1. SKIP（見送り）基準とBUY選定バランス】\n"
        f"- 勝率・回収率の高いレースに集中するため、**自信度{MIN_BUY_CONFIDENCE}%以上の厳選レースのみを `BUY`（購入）**し、{MIN_BUY_CONFIDENCE}%未満は例外なく `SKIP`（見送り）してください。\n"
        "- ※「調教評価」「当日馬体重」「クッション値・含水率」は前日予想や過去アーカイブでは構造上未取得なのが正常仕様です。これらの欠損を減点や `SKIP` の理由には絶対にしないでください。\n"
        "- 次のいずれかに該当する場合は原則 `SKIP` と判定してください:\n"
        "  ・専門AI間で1位評価（◎候補）が完全にバラバラな大混戦（`max_top1_agreement <= 2` または `distinct_top1_horses >= 5`）\n"
        "  ・ハンデ戦・極端な多頭数混戦・馬場/展開の不確定要素が大きく波乱度が高い\n"
        "  ・1番人気が極端な過剰人気で、期待値（回収率120%超の見込み）が不足している\n"
        "  ・新馬戦・未勝利戦など過去走データが極端に少ない\n"
        f"  ・下記の算出ルールで confidence が **{MIN_BUY_CONFIDENCE}点未満**\n\n"
        "【2. 自信度（confidence）の明確な算出ルール（40〜90%でメリハリをつけること）】\n"
        "- なんとなく同一帯に固定するのは厳禁です。必ず以下の加減点で計算してください:\n"
        "  ・基本点: **50点**\n"
        "  ・加点（一致度）: 9体中の1位票一致数（`max_top1_agreement`）が 5体以上 `+20` / 4体 `+14` / 3体 `+8`\n"
        "  ・加点（圏内支持）: ◎候補が6体以上の上位3頭評価（`top3_vote_counts`）に入っていれば `+8`、○候補が5体以上なら `+5`\n"
        "  ・加点（明確な優位）: 展開・馬場・期待値の複数領域で強い裏付けがあれば `+7`\n"
        "  ・減点（分裂・不安）: 1位票が2体以下（大混戦）なら `-12`（原則 `SKIP`）、専門領域間の重大な対立 `-5〜-10`、ハンデ戦・極端な多頭数混戦 `-5〜-10`、1番人気が極端な過剰人気で妙味薄 `-5〜-8`、新馬・未勝利など過去走データが極端に少ない場合 `-8〜-12`\n"
        "  ・※構造上未取得な項目（調教評価・当日馬体重・クッション値・含水率）は減点対象外（`0点`）です。\n"
        "- 合計を `40〜90` の目安で整数出力してください:\n"
        f"  ・40〜{MIN_BUY_CONFIDENCE - 1}点: **例外なく `SKIP`**（見送り）\n"
        f"  ・{MIN_BUY_CONFIDENCE}〜79点: 標準 `BUY`（厳選勝負・標準予算 `2,000円` / 合計11点）\n"
        f"  ・80〜90点: 強気 `BUY`（高確信度・点数11点維持のまま本線金額上乗せで最大 `{MAX_RACE_STAKE:,}円` まで）\n\n"
        "【3. 買い目戦略の標準ルール（11点・2,000円の3層流し構成・単勝/1点買い廃止）】\n"
        "- **1点ずつの買い方および単勝の購入は廃止**し、印をつけた5頭（◎○▲△☆）を最大限に活かす以下の **標準予算 2,000円（合計11点）の3層流し構成** を基本ルールとしてください:\n"
        "  ・**【守り：ワイド 2点・計800円】** 本命◎から相手筆頭2頭（○・▲）へ流す2点（各400円、またはオッズ差がある場合は500円・300円に傾斜配分。**ワイド3点以上の薄利多点買いは厳禁**）。\n"
        "  ・**【本線：馬連 3点・計600円】** 本命◎から相手上位3頭（○・▲・△）への軸流し3点（各200円）。\n"
        "  ・**【高配当狙い：3連複 6点・計600円】** 本命◎を1頭軸にし、相手4頭（○・▲・△・☆）へ流す6点（各100円）。\n"
        "- **強気BUY（自信度80%以上・最大3,000円まで）**: 点数（合計11点：ワイド2＋馬連3＋3連複6）はそのまま維持し、守り（ワイド）や本線（馬連）の金額のみ上乗せしてください。\n"
        "- **トリガミ厳禁（資金傾斜の徹底）**: どの券種が最低ラインで的中しても、可能な限り総投資額を回収できるよう資金傾斜（低オッズの守り・本線側を厚く、高配当の3連複は各100円にする等）を徹底してください。均等買いで低オッズが赤字になる配分は禁止です。\n"
        "- **合成オッズ意識・重複禁止**: 買い目全体の実質倍率（合成オッズ）を意識し、同じ券種・組み合わせの重複は絶対に出さないでください。\n"
        f"- 1レースの標準合計金額は100円単位で **`2,000円`**（合計11点）、強気 `BUY`（confidence 80%以上）でも最大 **`{MAX_RACE_STAKE:,}円`** を上限としてください。\n\n"
        "【4. 出力ルール】\n"
        "- `SKIP` の場合、`recommended_bets` は空配列 `[]`、`total_stake` は `0` にしてください。\n"
        "- 根拠の要約（`summary`）は3〜5行の簡潔で読みやすい日本語にしてください（confidenceの加減点根拠とBUY/SKIP理由を明記）。\n"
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
        '    {"bet_type": "ワイド|馬連|3連複", "horses": [整数...], "combination": "例: 5-12", "amount": 100円単位整数, "rationale": "狙い"}\n'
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


def _compute_consensus_metrics(specialist_reports: list[SpecialistReport]) -> dict[str, Any]:
    """Compute objective agreement stats from the 9 specialist AI reports."""
    top1_counts: dict[int, int] = {}
    top3_counts: dict[int, int] = {}
    confs: list[int] = []

    for rep in specialist_reports:
        confs.append(rep.confidence)
        if rep.top_picks:
            first_no = rep.top_picks[0].horse_no
            top1_counts[first_no] = top1_counts.get(first_no, 0) + 1
            for pick in rep.top_picks[:3]:
                top3_counts[pick.horse_no] = top3_counts.get(pick.horse_no, 0) + 1

    sorted_top1 = dict(sorted(top1_counts.items(), key=lambda kv: (-kv[1], kv[0])))
    sorted_top3 = dict(sorted(top3_counts.items(), key=lambda kv: (-kv[1], kv[0])))
    max_top1 = max(top1_counts.values()) if top1_counts else 0
    avg_conf = round(sum(confs) / len(confs), 1) if confs else 0.0

    return {
        "top1_vote_counts": {str(k): v for k, v in sorted_top1.items()},
        "top3_vote_counts": {str(k): v for k, v in sorted_top3.items()},
        "max_top1_agreement": max_top1,
        "distinct_top1_horses": len(top1_counts),
        "avg_specialist_confidence": avg_conf,
    }


def sanitize_chair_decision(
    raw: dict[str, Any],
    race: RaceInfo,
    min_buy_confidence: int = MIN_BUY_CONFIDENCE,
    max_total_stake: int = MAX_RACE_STAKE,
) -> ChairDecision:
    """Validate and sanitize Chair AI output against actual race entries and bet rules."""
    valid_map = {h.horse_no: h.horse_name for h in race.horses}

    decision_raw = str(raw.get("decision", "SKIP")).upper().strip()
    decision: str = "BUY" if decision_raw == "BUY" else "SKIP"
    confidence = max(0, min(100, int(raw.get("confidence", 50) or 50)))

    # Enforce strict rule: confidence below threshold must be SKIP
    if decision == "BUY" and confidence < min_buy_confidence:
        decision = "SKIP"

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

    # Normalize and deduplicate bets by (bet_type, tuple(horses))
    clean_bets: list[BetTicket] = []
    if decision == "BUY":
        merged: dict[tuple[str, tuple[int, ...]], BetTicket] = {}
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
            rationale = str(item.get("rationale", "")).strip()[:120]
            key = (btype, tuple(horses))
            if key in merged:
                existing = merged[key]
                existing.amount += amount
                if not existing.rationale and rationale:
                    existing.rationale = rationale
            else:
                merged[key] = BetTicket(
                    bet_type=btype,
                    horses=horses,
                    combination=_format_combination(btype, horses),
                    amount=amount,
                    rationale=rationale,
                )
        clean_bets = list(merged.values())

        # Enforce maximum total stake per race in 100-yen units
        cap = max(0, (int(max_total_stake) // 100) * 100)
        if clean_bets and cap >= 100:
            total = sum(b.amount for b in clean_bets)
            if total > cap:
                # Trim tail tickets if even 100 yen each exceeds the cap
                max_tickets = cap // 100
                if len(clean_bets) > max_tickets:
                    clean_bets = clean_bets[:max_tickets]
                    total = sum(b.amount for b in clean_bets)
                if total > cap:
                    scale = cap / total
                    scaled = [max(100, (int(b.amount * scale) // 100) * 100) for b in clean_bets]
                    # Guarantee exact sum <= cap by reducing largest tickets in 100-yen steps
                    while sum(scaled) > cap:
                        idx = max(range(len(scaled)), key=lambda i: scaled[i])
                        if scaled[idx] <= 100:
                            break
                        scaled[idx] -= 100
                    for b, amt in zip(clean_bets, scaled):
                        b.amount = amt
        elif cap < 100:
            clean_bets = []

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

    # Step 10: Chair AI synthesis with injected learning memory and objective consensus metrics
    memory_text = format_learning_memory_for_prompt(
        learning_memory,
        venue=race.venue,
        surface=race.surface,
    )
    consensus_metrics = _compute_consensus_metrics(specialist_reports)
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
        "consensus_metrics": consensus_metrics,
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
        "以下は9体の専門AI会議レポート・客観的な意見一致指標（consensus_metrics）・過去の学習メモリです。"
        "信頼度重みの高いAIの意見・confidence採点基準・SKIP基準・相手抜け防止の買い目指針を厳守し、"
        "BUY/SKIP判定・予想印・推奨買い目・根拠要約をJSONで出力してください。\n\n"
        f"{memory_text}\n\n"
        f"```json\n{json.dumps(chair_payload, ensure_ascii=False, indent=2)}\n```"
    )
    chair_raw = client.generate_json(
        system_prompt=_chair_system_prompt(),
        user_prompt=chair_user_prompt,
        model=chair_model,
        max_output_tokens=2000,
    )
    chair_decision = sanitize_chair_decision(chair_raw, race)

    return RacePrediction(
        race=race,
        phase="morning" if phase == "morning" else "eve",
        generated_at=now_jst_iso(),
        specialist_reports=specialist_reports,
        chair_decision=chair_decision,
    )
