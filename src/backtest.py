"""Isolated, leak-free, resumable 1-year backtest engine for 10AI予想."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from src.agents import run_race_meeting
from src.config import (
    ALLOWED_BET_TYPES,
    DATA_DIR,
    GEMINI_API_KEY,
    GEMINI_CHAIR_MODEL,
    GEMINI_MODEL,
    SPECIALIST_MAP,
    TARGET_HIT_RATE,
    TARGET_ROI,
    now_jst,
    now_jst_iso,
)
from src.gemini_client import (
    BaseGeminiClient,
    GeminiClient,
    GeminiRateLimitError,
    MockGeminiClient,
    is_rate_limit_error,
)
from src.learning import update_learning_memory
from src.models import (
    BetTicket,
    ChairDecision,
    LearningMemory,
    PastRun,
    RaceInfo,
    RacePrediction,
    RaceResult,
    RaceSettlement,
    SpecialistPick,
    SpecialistReport,
)
from src.sample_data import build_sample_races, build_sample_results
from src.scraper import NetkeibaScraper, classify_running_style
from src.settlement import is_ticket_hit, is_ticket_refunded, settle_race
from src.storage import default_learning_memory, load_json, save_json

DEFAULT_BACKTEST_DIR = DATA_DIR / "backtest"
CONFIDENCE_BANDS: tuple[tuple[str, int, int], ...] = (
    ("〜59%", 0, 59),
    ("60〜69%", 60, 69),
    ("70〜79%", 70, 79),
    ("80%以上", 80, 100),
)


# ---------------------------------------------------------------------------
# Strict date normalization & anti-leakage helpers
# ---------------------------------------------------------------------------


def normalize_ymd(raw: str) -> str:
    """Normalize YYYY-MM-DD, YYYY/MM/DD, YYYY.MM.DD, or YYYYMMDD to YYYYMMDD (or '')."""
    if not raw:
        return ""
    text = str(raw).strip()
    m = re.match(r"^(20\d{2})[/.\-]?(\d{1,2})[/.\-]?(\d{1,2})$", text)
    if m:
        return f"{m.group(1)}{int(m.group(2)):02d}{int(m.group(3)):02d}"
    digits = re.sub(r"\D", "", text)
    if len(digits) == 8 and digits.startswith("20"):
        return digits
    return ""


def parse_cli_date(raw: str) -> str:
    """Parse YYYY-MM-DD or YYYYMMDD CLI date argument to YYYYMMDD."""
    ymd = normalize_ymd(raw)
    if not ymd:
        raise ValueError(f"Invalid date format: {raw!r} (expected YYYY-MM-DD or YYYYMMDD)")
    # Validate calendar date
    date(int(ymd[:4]), int(ymd[4:6]), int(ymd[6:8]))
    return ymd


def format_iso_date(ymd: str) -> str:
    """Format YYYYMMDD as YYYY-MM-DD."""
    if len(ymd) != 8:
        return ymd
    return f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}"


def sanitize_race_for_backtest(race: RaceInfo) -> RaceInfo:
    """Strip any same-day, future, or undated past runs and sort horses strictly by horse_no."""
    clean = race.model_copy(deep=True)
    race_ymd = normalize_ymd(clean.race_date)
    if not race_ymd:
        raise ValueError(f"Invalid race_date on race {clean.race_id}: {clean.race_date!r}")
    clean.race_date = race_ymd

    for horse in clean.horses:
        safe_runs = []
        for run in horse.past_runs:
            run_ymd = normalize_ymd(run.date)
            if run_ymd and run_ymd < race_ymd:
                run.date = run_ymd
                safe_runs.append(run)
        horse.past_runs = safe_runs

    # Never pass horses in finishing order
    clean.horses = sorted(clean.horses, key=lambda h: h.horse_no)
    return clean


def verify_no_data_leak(race: RaceInfo) -> None:
    """Raise ValueError if any past run on race is same-day, future, or undated."""
    race_ymd = normalize_ymd(race.race_date)
    for horse in race.horses:
        for run in horse.past_runs:
            run_ymd = normalize_ymd(run.date)
            if not run_ymd or run_ymd >= race_ymd:
                raise ValueError(
                    f"Data leak detected in {race.race_id} horse {horse.horse_no}: "
                    f"past_run.date={run.date!r} vs race_date={race.race_date!r}"
                )


# ---------------------------------------------------------------------------
# Backtest-only JSONL persistence & learning memory helpers
# ---------------------------------------------------------------------------


def load_completed_records(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    """Load completed race records keyed by race_id, ignoring trailing truncated lines."""
    records: dict[str, dict[str, Any]] = {}
    if not jsonl_path.exists():
        return records
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            rid = obj.get("race_id")
            if rid:
                records[str(rid)] = obj
    return records


def append_result_record(jsonl_path: Path, record: dict[str, Any]) -> None:
    """Append a single completed race record to JSONL with immediate flush + fsync."""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def load_backtest_learning_memory(backtest_dir: Path) -> LearningMemory:
    """Load isolated learning memory from backtest_dir (never touches production data/)."""
    raw = load_json(backtest_dir / "learning_memory.json")
    if not raw:
        return default_learning_memory()
    return LearningMemory.model_validate(raw)


def save_backtest_learning_memory(memory: LearningMemory, backtest_dir: Path) -> None:
    """Save isolated learning memory exclusively inside backtest_dir."""
    memory.updated_at = now_jst_iso()
    save_json(backtest_dir / "learning_memory.json", memory.model_dump())


# ---------------------------------------------------------------------------
# Race discovery, caching, and deterministic sampling
# ---------------------------------------------------------------------------


def _build_mock_period_dataset(
    start_ymd: str, end_ymd: str
) -> tuple[list[dict[str, Any]], dict[str, tuple[RaceInfo, RaceResult]]]:
    """Generate deterministic multi-month JRA 9R-12R mock races spanning [start_ymd, end_ymd]."""
    s_dt = date(int(start_ymd[:4]), int(start_ymd[4:6]), int(start_ymd[6:8]))
    e_dt = date(int(end_ymd[:4]), int(end_ymd[4:6]), int(end_ymd[6:8]))

    # Pick up to 1 weekend day per month across [s_dt, e_dt]
    cur = date(s_dt.year, s_dt.month, 1)
    sample_dates: list[str] = []
    while cur <= e_dt:
        # First Saturday on or after the 8th (or clamped within range)
        candidate = cur + timedelta(days=7)
        while candidate.weekday() != 5:
            candidate += timedelta(days=1)
        if candidate < s_dt:
            candidate = s_dt
        if candidate <= e_dt:
            sample_dates.append(candidate.strftime("%Y%m%d"))
        if cur.month == 12:
            cur = date(cur.year + 1, 1, 1)
        else:
            cur = date(cur.year, cur.month + 1, 1)

    if not sample_dates:
        sample_dates = [start_ymd]

    race_list: list[dict[str, Any]] = []
    data_map: dict[str, tuple[RaceInfo, RaceResult]] = {}

    for idx, ymd in enumerate(sample_dates):
        races = build_sample_races(ymd)
        results_map, _ = build_sample_results(races)
        race_dt = date(int(ymd[:4]), int(ymd[4:6]), int(ymd[6:8]))
        for r in races:
            # Make race_id unique per date
            unique_rid = f"{ymd[:4]}{r.race_id[4:6]}{int(ymd[4:6]):02d}{int(ymd[6:8]):02d}{r.race_no:02d}"
            r.race_id = unique_rid
            # Ensure mock past_runs are strictly before race_date
            for h in r.horses:
                for p_idx, p in enumerate(h.past_runs):
                    p.date = (race_dt - timedelta(days=28 * (p_idx + 1) + idx)).strftime("%Y%m%d")
            orig_key = [k for k in results_map if k.endswith(f"{r.race_no:02d}") and k[4:6] == unique_rid[4:6]][0]
            res = results_map[orig_key].model_copy(deep=True)
            res.race_id = unique_rid
            res.race_date = ymd
            data_map[unique_rid] = (r, res)
            race_list.append(
                {
                    "race_id": unique_rid,
                    "race_date": ymd,
                    "venue": r.venue,
                    "venue_code": unique_rid[4:6],
                    "race_no": r.race_no,
                    "race_name": r.race_name,
                }
            )

    race_list.sort(key=lambda x: (x["race_date"], x["venue_code"], x["race_no"], x["race_id"]))
    return race_list, data_map


def discover_target_races(
    start_ymd: str,
    end_ymd: str,
    cache_dir: Path,
    scraper: NetkeibaScraper | None = None,
) -> list[dict[str, Any]]:
    """Discover all JRA 9R-12R races in [start_ymd, end_ymd] with per-month/per-date caching."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    if scraper is None:
        scraper = NetkeibaScraper()

    year, month = int(start_ymd[:4]), int(start_ymd[4:6])
    end_year, end_month = int(end_ymd[:4]), int(end_ymd[4:6])
    kaisai_dates: set[str] = set()

    while (year, month) <= (end_year, end_month):
        cal_cache = cache_dir / f"calendar_{year:04d}_{month:02d}.json"
        month_dates = load_json(cal_cache)
        if month_dates is None:
            m_start = f"{year:04d}{month:02d}01"
            next_m = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
            m_end = (next_m - timedelta(days=1)).strftime("%Y%m%d")
            month_dates = scraper.fetch_kaisai_dates(m_start, m_end)
            save_json(cal_cache, month_dates)
        for d in month_dates:
            if start_ymd <= d <= end_ymd:
                kaisai_dates.add(d)
        if month == 12:
            year += 1
            month = 1
        else:
            month += 1

    all_races: list[dict[str, Any]] = []
    for ymd in sorted(kaisai_dates):
        list_cache = cache_dir / f"race_list_{ymd}.json"
        day_races = load_json(list_cache)
        if day_races is None:
            day_races = scraper.fetch_race_list(ymd, only_target_races=True)
            save_json(list_cache, day_races)
        all_races.extend(day_races)

    all_races.sort(key=lambda r: (r["race_date"], r.get("venue_code", ""), r["race_no"], r["race_id"]))
    return all_races


def enrich_race_from_horse_cache(
    race: RaceInfo,
    cache_dir: Path,
    scraper: NetkeibaScraper | None = None,
    allow_network: bool = True,
) -> RaceInfo:
    """Enrich missing pedigree and strictly pre-race past runs from cached db.netkeiba horse profiles."""
    race_ymd = normalize_ymd(race.race_date)
    if not race_ymd:
        return race

    horses_cache_dir = cache_dir / "horses"
    for horse in race.horses:
        needs_pedigree = not horse.sire or not horse.damsire
        needs_past = not horse.past_runs
        if not horse.horse_id or (not needs_pedigree and not needs_past):
            continue

        profile_path = horses_cache_dir / f"{horse.horse_id}.json"
        profile = load_json(profile_path)
        if profile is None and allow_network and scraper is not None:
            profile = scraper.fetch_horse_profile(horse.horse_id)
            if profile and (profile.get("sire") or profile.get("past_runs")):
                save_json(profile_path, profile)

        if not profile:
            continue

        if not horse.sire and profile.get("sire"):
            horse.sire = str(profile["sire"])
        if not horse.damsire and profile.get("damsire"):
            horse.damsire = str(profile["damsire"])

        if not horse.past_runs and profile.get("past_runs"):
            pre_race_runs: list[PastRun] = []
            for raw_run in profile["past_runs"]:
                run = PastRun.model_validate(raw_run)
                run_ymd = normalize_ymd(run.date)
                # CRITICAL anti-leakage filter: strictly before race_date only
                if run_ymd and run_ymd < race_ymd:
                    run.date = run_ymd
                    pre_race_runs.append(run)
            pre_race_runs.sort(key=lambda r: r.date, reverse=True)
            horse.past_runs = pre_race_runs[:5]

        if not horse.running_style and horse.past_runs:
            horse.running_style = classify_running_style(horse.past_runs)

    return race


def load_or_fetch_race_bundle(
    race_meta: dict[str, Any],
    cache_dir: Path,
    scraper: NetkeibaScraper,
) -> tuple[RaceInfo | None, RaceResult | None]:
    """Load (RaceInfo, RaceResult) from cache or fetch via netkeiba (with db.netkeiba fallback)."""
    rid = race_meta["race_id"]
    ymd = race_meta["race_date"]
    race_cache = cache_dir / "races" / f"{rid}.json"
    cached = load_json(race_cache)
    if cached and cached.get("race") and cached.get("result"):
        race_info = RaceInfo.model_validate(cached["race"])
        race_result = RaceResult.model_validate(cached["result"])
        # Backfill missing pedigree/past runs if cached race has horse_ids
        if any(h.horse_id and (not h.sire or not h.past_runs) for h in race_info.horses):
            enrich_race_from_horse_cache(race_info, cache_dir, scraper=scraper, allow_network=True)
            save_json(
                race_cache,
                {"race": race_info.model_dump(), "result": race_result.model_dump()},
            )
        return race_info, race_result

    race_info = None
    race_result = None

    try:
        race_info = scraper.fetch_race_card(rid, ymd)
    except Exception:
        race_info = None

    try:
        race_result = scraper.fetch_race_result(rid, ymd)
    except Exception:
        race_result = None

    # Fallback to db.netkeiba.com archive for older historical races
    if race_info is None or not race_info.horses or race_result is None or not race_result.payouts:
        db_info, db_result = scraper.fetch_db_race_archive(rid, ymd)
        if db_info is not None and (race_info is None or not race_info.horses):
            race_info = db_info
        if db_result is not None and (race_result is None or not race_result.payouts):
            race_result = db_result

    if race_info is not None and race_info.horses:
        enrich_race_from_horse_cache(race_info, cache_dir, scraper=scraper, allow_network=True)

    if race_info is not None and race_result is not None:
        save_json(
            race_cache,
            {
                "race": race_info.model_dump(),
                "result": race_result.model_dump(),
            },
        )
    return race_info, race_result


def select_sample_races(
    races: list[dict[str, Any]],
    sample_n: int | None,
    sample_mode: str = "even",
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically select N races from chronologically sorted race list."""
    if not sample_n or sample_n >= len(races):
        return list(races)
    if sample_n <= 0:
        return []
    if sample_mode == "random":
        rng = random.Random(seed)
        chosen = rng.sample(races, sample_n)
        return sorted(chosen, key=lambda r: (r["race_date"], r.get("venue_code", ""), r["race_no"], r["race_id"]))
    # Default: evenly spaced indices across the entire period
    if sample_n == 1:
        return [races[0]]
    n = len(races)
    indices = [round(i * (n - 1) / (sample_n - 1)) for i in range(sample_n)]
    # Ensure uniqueness in edge cases
    seen: set[int] = set()
    selected: list[dict[str, Any]] = []
    for idx in indices:
        while idx in seen and idx + 1 < n:
            idx += 1
        if idx not in seen:
            seen.add(idx)
            selected.append(races[idx])
    return selected


# ---------------------------------------------------------------------------
# Aggregation & Markdown report generation
# ---------------------------------------------------------------------------


def _pct(num: int | float, den: int | float) -> float:
    return round((num / den) * 100.0, 1) if den > 0 else 0.0


def _is_all_refunded(rec: dict[str, Any]) -> bool:
    """Return True if a BUY record had every ticket refunded (stake=0, refunded_stake>0)."""
    return (
        rec.get("decision") == "BUY"
        and int(rec.get("total_stake", 0)) == 0
        and int(rec.get("refunded_stake", 0)) > 0
    )


def aggregate_backtest_metrics(
    records: list[dict[str, Any]],
    *,
    start_ymd: str = "",
    end_ymd: str = "",
    target_count: int = 0,
    with_learning: bool = False,
    specialist_model: str = GEMINI_MODEL,
    chair_model: str = GEMINI_CHAIR_MODEL,
) -> dict[str, Any]:
    """Compute overall, per-bet-type, confidence-band, and monthly backtest KPIs."""
    sorted_recs = sorted(records, key=lambda r: (r.get("race_date", ""), r.get("race_id", "")))
    total = len(sorted_recs)
    buy_recs = [r for r in sorted_recs if r.get("decision") == "BUY" and not _is_all_refunded(r)]
    skip_recs = [r for r in sorted_recs if r.get("decision") == "SKIP"]

    buy_count = len(buy_recs)
    skip_count = len(skip_recs)
    hit_count = sum(1 for r in buy_recs if r.get("is_hit"))
    total_stake = sum(int(r.get("total_stake", 0)) for r in buy_recs)
    total_return = sum(int(r.get("total_return", 0)) for r in buy_recs)
    profit = total_return - total_stake
    hit_rate = _pct(hit_count, buy_count)
    roi = _pct(total_return, total_stake)
    select_rate = _pct(buy_count, total)

    # Bet-type breakdown (skip refunded tickets)
    bt_raw: dict[str, dict[str, int]] = defaultdict(lambda: {"count": 0, "hits": 0, "stake": 0, "return": 0})
    for r in buy_recs:
        for b in r.get("bets") or []:
            if b.get("is_refunded"):
                continue
            bt = str(b.get("bet_type", "不明"))
            bt_raw[bt]["count"] += 1
            if b.get("is_hit"):
                bt_raw[bt]["hits"] += 1
            bt_raw[bt]["stake"] += int(b.get("amount", 0))
            bt_raw[bt]["return"] += int(b.get("return", 0))

    bet_types_order = list(ALLOWED_BET_TYPES) + [k for k in bt_raw if k not in ALLOWED_BET_TYPES]
    by_bet_type: list[dict[str, Any]] = []
    for bt in bet_types_order:
        if bt not in bt_raw:
            continue
        st = bt_raw[bt]
        by_bet_type.append(
            {
                "bet_type": bt,
                "count": st["count"],
                "hits": st["hits"],
                "hit_rate": _pct(st["hits"], st["count"]),
                "stake": st["stake"],
                "return": st["return"],
                "profit": st["return"] - st["stake"],
                "roi": _pct(st["return"], st["stake"]),
            }
        )

    # Confidence-band breakdown (BUY races)
    by_confidence: list[dict[str, Any]] = []
    for label, lo, hi in CONFIDENCE_BANDS:
        band_recs = [r for r in buy_recs if lo <= int(r.get("confidence", 0)) <= hi]
        b_hits = sum(1 for r in band_recs if r.get("is_hit"))
        b_stake = sum(int(r.get("total_stake", 0)) for r in band_recs)
        b_ret = sum(int(r.get("total_return", 0)) for r in band_recs)
        by_confidence.append(
            {
                "band": label,
                "races": len(band_recs),
                "hits": b_hits,
                "hit_rate": _pct(b_hits, len(band_recs)),
                "stake": b_stake,
                "return": b_ret,
                "profit": b_ret - b_stake,
                "roi": _pct(b_ret, b_stake),
            }
        )

    # Monthly trend
    month_raw: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "buy": 0, "skip": 0, "hits": 0, "stake": 0, "return": 0}
    )
    for r in sorted_recs:
        d = normalize_ymd(r.get("race_date", ""))
        ym = f"{d[:4]}-{d[4:6]}" if len(d) == 8 else "不明"
        m = month_raw[ym]
        m["total"] += 1
        if r.get("decision") == "BUY" and not _is_all_refunded(r):
            m["buy"] += 1
            if r.get("is_hit"):
                m["hits"] += 1
            m["stake"] += int(r.get("total_stake", 0))
            m["return"] += int(r.get("total_return", 0))
        elif r.get("decision") == "SKIP":
            m["skip"] += 1

    monthly = []
    for ym in sorted(month_raw.keys()):
        m = month_raw[ym]
        monthly.append(
            {
                "month": ym,
                "total": m["total"],
                "buy": m["buy"],
                "skip": m["skip"],
                "hits": m["hits"],
                "hit_rate": _pct(m["hits"], m["buy"]),
                "stake": m["stake"],
                "return": m["return"],
                "profit": m["return"] - m["stake"],
                "roi": _pct(m["return"], m["stake"]),
            }
        )

    # Infer recorded models if available in records
    spec_models = sorted({str(r["specialist_model"]) for r in sorted_recs if r.get("specialist_model")})
    chair_models = sorted({str(r["chair_model"]) for r in sorted_recs if r.get("chair_model")})

    return {
        "generated_at": now_jst_iso(),
        "start_date": start_ymd,
        "end_date": end_ymd,
        "target_count": target_count or total,
        "with_learning": with_learning,
        "specialist_models": spec_models or [specialist_model],
        "chair_models": chair_models or [chair_model],
        "overall": {
            "total_races": total,
            "buy_races": buy_count,
            "skip_races": skip_count,
            "select_rate": select_rate,
            "hit_races": hit_count,
            "hit_rate": hit_rate,
            "hit_rate_diff": round(hit_rate - TARGET_HIT_RATE, 1),
            "hit_rate_achieved": hit_count > 0 and hit_rate >= TARGET_HIT_RATE,
            "total_stake": total_stake,
            "total_return": total_return,
            "profit": profit,
            "roi": roi,
            "roi_diff": round(roi - TARGET_ROI, 1),
            "roi_achieved": total_stake > 0 and roi >= TARGET_ROI,
        },
        "by_bet_type": by_bet_type,
        "by_confidence": by_confidence,
        "monthly": monthly,
    }


def render_report_markdown(metrics: dict[str, Any]) -> str:
    """Render backtest aggregation metrics as a clean Japanese Markdown report."""
    ov = metrics["overall"]
    hit_flag = "達成" if ov["hit_rate_achieved"] else "未達"
    roi_flag = "達成" if ov["roi_achieved"] else "未達"
    period_str = (
        f"{format_iso_date(metrics['start_date'])} 〜 {format_iso_date(metrics['end_date'])}"
        if metrics.get("start_date") and metrics.get("end_date")
        else "—"
    )

    lines = [
        "# 10AI予想 バックテスト検証レポート",
        "",
        f"- **生成日時**: {metrics['generated_at']}",
        f"- **検証期間**: {period_str}",
        f"- **進捗**: {ov['total_races']} / {metrics['target_count']} レース",
        f"- **自己進化モード (`--with-learning`)**: {'ON' if metrics['with_learning'] else 'OFF'}",
        f"- **使用モデル（専門AI）**: `{', '.join(metrics['specialist_models'])}`",
        f"- **使用モデル（議長AI）**: `{', '.join(metrics['chair_models'])}`",
        "",
        "## 1. 全体成績サマリー",
        "",
        "| 項目 | 実績 | 目標 / 備考 |",
        "| --- | ---: | --- |",
        f"| 対象レース数 | {ov['total_races']} 鞍 | — |",
        f"| BUY（購入）数 | {ov['buy_races']} 鞍 | 購入厳選率 {ov['select_rate']:.1f}% |",
        f"| SKIP（見送り）数 | {ov['skip_races']} 鞍 | — |",
        f"| 的中数 | {ov['hit_races']} 鞍 | — |",
        f"| 的中率 | **{ov['hit_rate']:.1f}%** | 目標 {TARGET_HIT_RATE:.0f}%（{ov['hit_rate_diff']:+.1f}pt / {hit_flag}） |",
        f"| 回収率 | **{ov['roi']:.1f}%** | 目標 {TARGET_ROI:.0f}%（{ov['roi_diff']:+.1f}pt / {roi_flag}） |",
        f"| 総投資額 | ¥{ov['total_stake']:,} | — |",
        f"| 総払戻額 | ¥{ov['total_return']:,} | — |",
        f"| 純収支 | **¥{ov['profit']:+,d}** | — |",
        "",
        "## 2. 券種別成績",
        "",
    ]
    if metrics["by_bet_type"]:
        lines += [
            "| 券種 | 点数 | 的中数 | 的中率 | 投資額 | 払戻額 | 収支 | 回収率 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for b in metrics["by_bet_type"]:
            lines.append(
                f"| {b['bet_type']} | {b['count']} | {b['hits']} | {b['hit_rate']:.1f}% "
                f"| ¥{b['stake']:,} | ¥{b['return']:,} | ¥{b['profit']:+,d} | {b['roi']:.1f}% |"
            )
    else:
        lines.append("該当データなし")

    lines += ["", "## 3. 自信度帯別成績（BUYレース）", ""]
    lines += [
        "| 自信度帯 | BUY鞍数 | 的中数 | 的中率 | 投資額 | 払戻額 | 収支 | 回収率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in metrics["by_confidence"]:
        lines.append(
            f"| {c['band']} | {c['races']} | {c['hits']} | {c['hit_rate']:.1f}% "
            f"| ¥{c['stake']:,} | ¥{c['return']:,} | ¥{c['profit']:+,d} | {c['roi']:.1f}% |"
        )

    lines += ["", "## 4. 月別成績推移", ""]
    if metrics["monthly"]:
        lines += [
            "| 年月 | 対象 | BUY | SKIP | 的中 | 的中率 | 投資額 | 払戻額 | 収支 | 回収率 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for m in metrics["monthly"]:
            lines.append(
                f"| {m['month']} | {m['total']} | {m['buy']} | {m['skip']} | {m['hits']} "
                f"| {m['hit_rate']:.1f}% | ¥{m['stake']:,} | ¥{m['return']:,} | ¥{m['profit']:+,d} | {m['roi']:.1f}% |"
            )
    else:
        lines.append("該当データなし")

    lines.append("")
    return "\n".join(lines)


def _format_resume_command(
    start_ymd: str,
    end_ymd: str,
    sample_n: int | None,
    sample_mode: str,
    seed: int,
    max_races: int | None,
    with_learning: bool,
    use_mock: bool,
    backtest_dir: Path,
) -> str:
    parts = [
        "python -m src.backtest",
        f"--start {format_iso_date(start_ymd)}",
        f"--end {format_iso_date(end_ymd)}",
    ]
    if sample_n:
        parts.append(f"--sample {sample_n}")
        if sample_mode != "even":
            parts.append(f"--sample-mode {sample_mode}")
        if seed != 42:
            parts.append(f"--seed {seed}")
    if max_races:
        parts.append(f"--max-races {max_races}")
    if with_learning:
        parts.append("--with-learning")
    if use_mock:
        parts.append("--mock")
    if backtest_dir != DEFAULT_BACKTEST_DIR:
        parts.append(f'--backtest-dir "{backtest_dir}"')
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Main backtest runner
# ---------------------------------------------------------------------------


def run_backtest(
    *,
    start_date: str,
    end_date: str,
    sample_n: int | None = None,
    sample_mode: str = "even",
    seed: int = 42,
    max_races: int | None = None,
    with_learning: bool = False,
    stop_on_429: int = 2,
    use_mock: bool = False,
    report_only: bool = False,
    backtest_dir: Path = DEFAULT_BACKTEST_DIR,
    client: BaseGeminiClient | None = None,
    scraper: NetkeibaScraper | None = None,
    specialist_model: str = GEMINI_MODEL,
    chair_model: str = GEMINI_CHAIR_MODEL,
) -> dict[str, Any]:
    """Execute or resume a leak-free isolated backtest and write report.md."""
    start_ymd = parse_cli_date(start_date)
    end_ymd = parse_cli_date(end_date)
    if start_ymd > end_ymd:
        raise ValueError(f"--start ({start_date}) must be <= --end ({end_date})")

    backtest_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = backtest_dir / "cache"
    jsonl_path = backtest_dir / "results.jsonl"
    report_path = backtest_dir / "report.md"

    completed = load_completed_records(jsonl_path)

    if report_only:
        metrics = aggregate_backtest_metrics(
            list(completed.values()),
            start_ymd=start_ymd,
            end_ymd=end_ymd,
            target_count=len(completed),
            with_learning=with_learning,
            specialist_model=specialist_model,
            chair_model=chair_model,
        )
        md = render_report_markdown(metrics)
        report_path.write_text(md, encoding="utf-8")
        print(md)
        return metrics

    if client is None:
        if use_mock or not GEMINI_API_KEY:
            if not use_mock:
                print("[WARN] GEMINI_API_KEY が未設定のため MockGeminiClient を使用します。")
            client = MockGeminiClient()
            specialist_model = client.default_model
            chair_model = client.default_model
        else:
            client = GeminiClient()
    elif isinstance(client, MockGeminiClient):
        specialist_model = client.default_model
        chair_model = client.default_model

    # Discover target races
    mock_data_map: dict[str, tuple[RaceInfo, RaceResult]] = {}
    if use_mock:
        all_races, mock_data_map = _build_mock_period_dataset(start_ymd, end_ymd)
    else:
        if scraper is None:
            scraper = NetkeibaScraper()
        all_races = discover_target_races(start_ymd, end_ymd, cache_dir, scraper=scraper)

    target_races = select_sample_races(all_races, sample_n, sample_mode=sample_mode, seed=seed)
    target_total = len(target_races)

    # Filter already-completed races for resume
    pending_races = [r for r in target_races if r["race_id"] not in completed]
    print(
        f"[Backtest] 期間: {format_iso_date(start_ymd)} 〜 {format_iso_date(end_ymd)} | "
        f"対象: {target_total}鞍 | 完了済: {len(target_races) - len(pending_races)}鞍 | "
        f"未処理: {len(pending_races)}鞍 | with-learning: {with_learning}"
    )

    learning_memory = load_backtest_learning_memory(backtest_dir) if with_learning else default_learning_memory()
    day_buffer_preds: list[RacePrediction] = []
    day_buffer_results: dict[str, RaceResult] = {}
    day_buffer_settlements: list[RaceSettlement] = []
    current_date: str | None = None

    def flush_learning_day() -> None:
        nonlocal learning_memory
        if not with_learning or not day_buffer_settlements:
            return
        update_learning_memory(
            memory=learning_memory,
            predictions=day_buffer_preds,
            results_map=day_buffer_results,
            settlements=day_buffer_settlements,
            client=client,
            model=specialist_model,
        )
        save_backtest_learning_memory(learning_memory, backtest_dir)
        day_buffer_preds.clear()
        day_buffer_results.clear()
        day_buffer_settlements.clear()

    def _load_result_for_resume(race_meta: dict[str, Any]) -> RaceResult | None:
        rid = race_meta["race_id"]
        if use_mock:
            pair = mock_data_map.get(rid)
            return pair[1] if pair else None
        # Read strictly from cache first to avoid unnecessary re-scraping on resume
        cached_path = cache_dir / f"{rid}.json"
        cached = load_json(cached_path)
        if cached and isinstance(cached, dict) and cached.get("result"):
            try:
                return RaceResult.model_validate(cached["result"])
            except Exception:
                pass
        if scraper is not None:
            _, res = load_or_fetch_race_bundle(race_meta, cache_dir, scraper)
            return res
        return None

    def _reconstruct_for_learning(rec: dict[str, Any], race_result: RaceResult) -> tuple[RacePrediction, RaceSettlement]:
        raw_top3 = rec.get("specialist_top3") or {}
        spec_reports: list[SpecialistReport] = []
        for aid, hnos in raw_top3.items():
            meta = SPECIALIST_MAP.get(aid, {})
            picks = [
                SpecialistPick(horse_no=int(h), horse_name="", score=max(50, 80 - i * 5))
                for i, h in enumerate(hnos[:3])
            ]
            spec_reports.append(
                SpecialistReport(
                    agent_id=aid,
                    agent_name=str(meta.get("name", aid)),
                    top_picks=picks,
                    confidence=int(rec.get("confidence", 50)),
                    model_used=str(rec.get("specialist_model", specialist_model)),
                )
            )

        rebuilt_bets: list[BetTicket] = []
        for b in rec.get("bets") or []:
            hs = [int(x) for x in re.findall(r"\d+", str(b.get("combination", "")))]
            amt = int(b.get("amount", 0))
            if hs and amt >= 100:
                rebuilt_bets.append(
                    BetTicket(
                        bet_type=str(b.get("bet_type", "単勝")),
                        horses=hs,
                        combination=str(b.get("combination", "")),
                        amount=amt,
                    )
                )

        race_info = RaceInfo(
            race_id=str(rec["race_id"]),
            race_date=str(rec["race_date"]),
            venue=str(rec.get("venue", "")),
            race_no=int(rec.get("race_no", 1)),
            race_name=str(rec.get("race_name", "")),
            surface=str(rec.get("surface", "芝")),
        )
        decision = str(rec.get("decision", "SKIP"))
        chair = ChairDecision(
            decision="BUY" if decision == "BUY" else "SKIP",
            confidence=int(rec.get("confidence", 50)),
            marks=rec.get("marks") or {},
            recommended_bets=rebuilt_bets,
            total_stake=int(rec.get("total_stake", 0)),
        )
        pred = RacePrediction(
            race=race_info,
            phase="morning",
            generated_at=str(rec.get("processed_at", "")),
            specialist_reports=spec_reports,
            chair_decision=chair,
        )
        top3 = sorted(
            [r for r in race_result.finishing_order if r.get("rank") in (1, 2, 3)],
            key=lambda r: int(r["rank"]),
        )
        settlement = RaceSettlement(
            race_id=race_info.race_id,
            race_date=race_info.race_date,
            venue=race_info.venue,
            race_no=race_info.race_no,
            race_name=race_info.race_name,
            decision=chair.decision,
            total_stake=int(rec.get("total_stake", 0)),
            total_return=int(rec.get("total_return", 0)),
            profit=int(rec.get("profit", 0)),
            is_hit=bool(rec.get("is_hit", False)),
            refunded_stake=int(rec.get("refunded_stake", 0)),
            finishing_top3=top3,
        )
        return pred, settlement

    target_by_date: dict[str, set[str]] = defaultdict(set)
    for rm in target_races:
        target_by_date[rm["race_date"]].add(rm["race_id"])

    processed_now = 0
    consecutive_429 = 0
    stopped_by_429 = False
    stopped_by_max = False
    unavailable_ids: set[str] = set()

    # Restore unlearned completed races on --with-learning resume
    if with_learning:
        learned_ids = set(learning_memory.learned_race_ids)
        unlearned_by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rm in target_races:
            rid = rm["race_id"]
            if rid in completed and rid not in learned_ids:
                unlearned_by_date[rm["race_date"]].append(rm)

        first_pending_ymd = pending_races[0]["race_date"] if pending_races else None
        for ymd in sorted(unlearned_by_date.keys()):
            if first_pending_ymd is not None and ymd > first_pending_ymd:
                continue
            restored_count = 0
            for rm in unlearned_by_date[ymd]:
                res = _load_result_for_resume(rm)
                if res is None:
                    continue
                pred, sett = _reconstruct_for_learning(completed[rm["race_id"]], res)
                day_buffer_preds.append(pred)
                day_buffer_results[rm["race_id"]] = res
                day_buffer_settlements.append(sett)
                restored_count += 1
            if restored_count > 0:
                print(f"[Resume] 未学習の完了済レース {restored_count}鞍 ({format_iso_date(ymd)}) を復元しました。")
            if first_pending_ymd is None or ymd < first_pending_ymd:
                try:
                    flush_learning_day()
                except Exception as exc:
                    if is_rate_limit_error(exc):
                        print(f"[STOP] 復元データの振り返りAIで429エラーが発生しました: {exc}")
                        stopped_by_429 = True
                        break
                    print(f"[WARN] 復元データの振り返りAI更新失敗 ({ymd}): {exc}")
                    day_buffer_preds.clear()
                    day_buffer_results.clear()
                    day_buffer_settlements.clear()
            else:
                current_date = ymd

    if not stopped_by_429:
        for race_meta in pending_races:
            if max_races is not None and processed_now >= max_races:
                stopped_by_max = True
                break

            rid = race_meta["race_id"]
            ymd = race_meta["race_date"]

            # Chronological day boundary: flush previous day's learning BEFORE predicting new day
            if with_learning and current_date is not None and ymd != current_date:
                try:
                    flush_learning_day()
                except Exception as exc:
                    if is_rate_limit_error(exc):
                        print(f"[STOP] 振り返りAIで429エラーが発生したため安全に停止します: {exc}")
                        stopped_by_429 = True
                        break
                    print(f"[WARN] 振り返りAI更新失敗 ({current_date}): {exc}")
            current_date = ymd

            # Load race card & official result
            if use_mock:
                race_raw, race_result = mock_data_map[rid]
            else:
                assert scraper is not None
                race_raw, race_result = load_or_fetch_race_bundle(race_meta, cache_dir, scraper)

            if race_raw is None or race_result is None:
                print(f"[SKIP] データ取得不可のためスキップ: {rid} ({race_meta.get('venue', '')}{race_meta.get('race_no', '')}R)")
                unavailable_ids.add(rid)
                continue

            # Strict anti-leakage sanitization & assertion
            clean_race = sanitize_race_for_backtest(race_raw)
            verify_no_data_leak(clean_race)

            try:
                prediction = run_race_meeting(
                    race=clean_race,
                    client=client,
                    learning_memory=learning_memory,
                    phase="morning",
                    specialist_model=specialist_model,
                    chair_model=chair_model,
                )
                consecutive_429 = 0
            except Exception as exc:
                if is_rate_limit_error(exc):
                    consecutive_429 += 1
                    print(
                        f"[429] レート制限エラー ({consecutive_429}/{stop_on_429}) race={rid}: {exc}"
                    )
                    if consecutive_429 >= stop_on_429:
                        stopped_by_429 = True
                        break
                    continue
                print(f"[ERROR] 予想会議失敗 race={rid}: {exc}")
                continue

            settlement = settle_race(prediction, race_result)

            # Capture per-ticket outcomes for bet-type aggregation (including refund flag)
            bet_details = []
            for ticket in prediction.chair_decision.recommended_bets:
                t_refunded = is_ticket_refunded(ticket, race_result)
                if t_refunded:
                    t_hit, t_ret = False, 0
                else:
                    t_hit, t_ret = is_ticket_hit(ticket, race_result)
                bet_details.append(
                    {
                        "bet_type": ticket.bet_type,
                        "combination": ticket.combination,
                        "amount": ticket.amount,
                        "is_hit": t_hit,
                        "return": t_ret,
                        "is_refunded": t_refunded,
                    }
                )

            specialist_top3 = {
                rep.agent_id: [p.horse_no for p in rep.top_picks[:3]]
                for rep in prediction.specialist_reports
            }

            record = {
                "race_id": rid,
                "race_date": ymd,
                "venue": clean_race.venue,
                "race_no": clean_race.race_no,
                "race_name": clean_race.race_name,
                "surface": clean_race.surface,
                "decision": settlement.decision,
                "confidence": prediction.chair_decision.confidence,
                "marks": prediction.chair_decision.marks,
                "total_stake": settlement.total_stake,
                "total_return": settlement.total_return,
                "profit": settlement.profit,
                "refunded_stake": settlement.refunded_stake,
                "is_hit": settlement.is_hit,
                "bets": bet_details,
                "specialist_top3": specialist_top3,
                "specialist_model": specialist_model,
                "chair_model": chair_model,
                "with_learning": with_learning,
                "processed_at": now_jst_iso(),
            }
            append_result_record(jsonl_path, record)
            completed[rid] = record
            processed_now += 1

            status_label = (
                "SKIP"
                if settlement.decision == "SKIP"
                else ("HIT" if settlement.is_hit else "MISS")
            )
            print(
                f"  [{processed_now}] {format_iso_date(ymd)} {clean_race.venue}{clean_race.race_no}R "
                f"{clean_race.race_name} -> {status_label} (自信{prediction.chair_decision.confidence}%, "
                f"投資¥{settlement.total_stake:,}, 回収¥{settlement.total_return:,})"
            )

            if with_learning:
                day_buffer_preds.append(prediction)
                day_buffer_results[rid] = race_result
                day_buffer_settlements.append(settlement)

    # Flush remaining day buffer ONLY if that race_date is fully completed
    date_complete = (not stopped_by_max and not stopped_by_429) or (
        current_date is not None
        and target_by_date.get(current_date, set()).issubset(set(completed.keys()) | unavailable_ids)
    )
    if with_learning and not stopped_by_429 and day_buffer_settlements and date_complete:
        try:
            flush_learning_day()
        except Exception as exc:
            if is_rate_limit_error(exc):
                print(f"[STOP] 振り返りAIで429エラーが発生しました: {exc}")
                stopped_by_429 = True
            else:
                print(f"[WARN] 最終日の振り返りAI更新失敗: {exc}")

    # Generate & save report (including partial/stopped progress)
    target_id_set = {r["race_id"] for r in target_races}
    scoped_records = [v for k, v in completed.items() if k in target_id_set] if target_id_set else list(completed.values())
    metrics = aggregate_backtest_metrics(
        scoped_records,
        start_ymd=start_ymd,
        end_ymd=end_ymd,
        target_count=target_total,
        with_learning=with_learning,
        specialist_model=specialist_model,
        chair_model=chair_model,
    )
    md = render_report_markdown(metrics)
    report_path.write_text(md, encoding="utf-8")

    print("\n" + md)
    print(f"[Saved] 逐次結果: {jsonl_path}")
    print(f"[Saved] レポート: {report_path}")

    remaining = max(0, target_total - len(scoped_records))
    if remaining > 0 or stopped_by_429 or stopped_by_max:
        resume_cmd = _format_resume_command(
            start_ymd=start_ymd,
            end_ymd=end_ymd,
            sample_n=sample_n,
            sample_mode=sample_mode,
            seed=seed,
            max_races=max_races,
            with_learning=with_learning,
            use_mock=use_mock,
            backtest_dir=backtest_dir,
        )
        reason = "429レート制限（1日上限等）" if stopped_by_429 else (
            f"--max-races {max_races} 到達" if stopped_by_max else "一部未完了"
        )
        print(f"\n[RESUME] 安全停止しました（理由: {reason}）")
        print(f"[RESUME] 残りレース数: {remaining} / {target_total} 鞍")
        print(f"[RESUME] 再開コマンド: {resume_cmd}")

    return metrics


def main(argv: list[str] | None = None) -> int:
    today_jst = now_jst().date()
    default_end = today_jst.strftime("%Y-%m-%d")
    default_start = (today_jst - timedelta(days=365)).strftime("%Y-%m-%d")

    parser = argparse.ArgumentParser(description="10AI予想 過去1年バックテスト（隔離・リーク防止・レジューム対応）")
    parser.add_argument("--start", default=default_start, help="検証開始日 YYYY-MM-DD")
    parser.add_argument("--end", default=default_end, help="検証終了日 YYYY-MM-DD")
    parser.add_argument("--sample", type=int, default=None, help="指定期間から N レース抽出")
    parser.add_argument("--sample-mode", choices=["even", "random"], default="even", help="抽出方式 (default: even)")
    parser.add_argument("--seed", type=int, default=42, help="random 抽出時のシード値")
    parser.add_argument("--max-races", type=int, default=None, help="1回の実行で処理する最大レース数")
    parser.add_argument("--with-learning", action="store_true", help="バックテスト専用 learning_memory.json を時系列更新")
    parser.add_argument("--stop-on-429", type=int, default=2, help="連続429エラーでこの回数に達したら安全停止")
    parser.add_argument("--mock", action="store_true", help="モックデータとMockGeminiClientで検証")
    parser.add_argument("--report-only", action="store_true", help="既存 results.jsonl からレポートのみ再生成")
    parser.add_argument("--backtest-dir", type=Path, default=DEFAULT_BACKTEST_DIR, help="バックテスト出力先ディレクトリ")

    args = parser.parse_args(argv)
    run_backtest(
        start_date=args.start,
        end_date=args.end,
        sample_n=args.sample,
        sample_mode=args.sample_mode,
        seed=args.seed,
        max_races=args.max_races,
        with_learning=args.with_learning,
        stop_on_429=args.stop_on_429,
        use_mock=args.mock,
        report_only=args.report_only,
        backtest_dir=args.backtest_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
