"""CLI entrypoint for 10AI予想 (predict / settle / demo / publish)."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Any

from src.agents import run_race_meeting
from src.config import (
    GEMINI_CHAIR_MODEL,
    GEMINI_MODEL,
    LOGS_DIR,
    default_race_date,
)
from src.gemini_client import BaseGeminiClient, GeminiClient, MockGeminiClient
from src.learning import update_learning_memory
from src.models import RaceInfo, RacePrediction, RaceResult, Win5Result
from src.sample_data import SAMPLE_DATE, build_sample_races, build_sample_results
from src.scraper import NetkeibaScraper
from src.settlement import settle_race, settle_win5, update_performance_stats
from src.storage import (
    default_learning_memory,
    ensure_dirs,
    load_learning_memory,
    load_performance_stats,
    load_predictions_for_date,
    load_win5_for_date,
    publish_docs_data,
    reset_sample_state_for_live,
    save_learning_memory,
    save_performance_stats,
    save_predictions,
    save_results_and_settlements,
    save_win5_prediction,
)
from src.win5 import collect_win5_predictions, generate_win5_plans


def _get_logger() -> logging.Logger:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("10ai.main")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fh = logging.FileHandler(LOGS_DIR / "pipeline.log", encoding="utf-8")
        sh = logging.StreamHandler(sys.stdout)
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        fh.setFormatter(fmt)
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)
        logger.propagate = False
    return logger


def _create_client(use_mock: bool) -> BaseGeminiClient:
    if use_mock:
        return MockGeminiClient()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        msg = "GEMINI_API_KEY is not set. Pass --mock to run with mock data."
        _get_logger().error(msg)
        raise RuntimeError(msg)
    return GeminiClient(api_key=api_key)


def run_predict(
    phase: str,
    race_date: str | None = None,
    use_mock: bool = False,
    limit: int | None = None,
    client: BaseGeminiClient | None = None,
    scraper: NetkeibaScraper | None = None,
    force: bool = False,
) -> int:
    ensure_dirs()
    logger = _get_logger()
    target_date = race_date or default_race_date(phase)
    active_client = client if client is not None else _create_client(use_mock)
    is_sample = use_mock

    if not is_sample:
        reset_sample_state_for_live()
    learning_memory = load_learning_memory()

    logger.info("Starting predict phase=%s date=%s mock=%s force=%s", phase, target_date, use_mock, force)

    if use_mock:
        races = build_sample_races(target_date)
        if limit:
            races = races[:limit]
        win5_ids = [r.race_id for r in sorted([x for x in races if x.is_win5], key=lambda x: x.win5_leg or 99)]
        race_map = {r.race_id: r for r in races}

        def load_race(rid: str, leg_no: int) -> RaceInfo:
            r = race_map[rid]
            r.win5_leg = leg_no
            return r
    else:
        active_scraper = scraper if scraper is not None else NetkeibaScraper()
        race_list = active_scraper.fetch_race_list(target_date, only_target_races=True)
        if not race_list:
            logger.info("No target JRA races found for %s. Exiting cleanly without modifying existing data.", target_date)
            return 0
        if limit:
            race_list = race_list[:limit]
        win5_ids = active_scraper.fetch_win5_races(target_date)
        win5_leg_map = {rid: idx for idx, rid in enumerate(win5_ids, start=1)}
        races = []
        for item in race_list:
            rid = item["race_id"]
            try:
                races.append(
                    active_scraper.fetch_race_card(
                        race_id=rid,
                        race_date=target_date,
                        is_win5=(rid in win5_leg_map),
                        win5_leg=win5_leg_map.get(rid),
                    )
                )
            except Exception as exc:
                logger.error("Skipping race %s due to fetch error: %s", rid, exc)

        if not races:
            logger.warning("Failed to fetch any race cards for %s.", target_date)
            return 0

        def load_race(rid: str, leg_no: int) -> RaceInfo:
            return active_scraper.fetch_race_card(rid, target_date, is_win5=True, win5_leg=leg_no)

    # Load existing same-date / same-phase / same-mode checkpoint to skip already-completed races
    predictions_by_id: dict[str, RacePrediction] = {}
    if not force:
        existing_preds, existing_phase, existing_is_sample = load_predictions_for_date(target_date)
        if existing_preds and existing_phase == phase and existing_is_sample == is_sample:
            predictions_by_id = {p.race.race_id: p for p in existing_preds}
            logger.info(
                "Loaded %d checkpointed predictions for date=%s phase=%s",
                len(predictions_by_id),
                target_date,
                phase,
            )

    def _checkpoint_predictions() -> list[RacePrediction]:
        ordered = sorted(
            predictions_by_id.values(),
            key=lambda p: (p.race.race_id[4:6], p.race.race_no),
        )
        save_predictions(target_date, phase, ordered, is_sample=is_sample)
        return ordered

    for race in races:
        if race.race_id in predictions_by_id:
            logger.info("Reusing checkpointed prediction for %s (%s %dR)", race.race_id, race.venue, race.race_no)
            continue
        logger.info("Running 10AI meeting: %s %dR %s", race.venue, race.race_no, race.race_name)
        try:
            pred = run_race_meeting(
                race=race,
                client=active_client,
                learning_memory=learning_memory,
                phase=phase,
                specialist_model=GEMINI_MODEL,
                chair_model=GEMINI_CHAIR_MODEL,
            )
            predictions_by_id[race.race_id] = pred
            _checkpoint_predictions()
        except Exception as exc:
            logger.error("10AI meeting failed for %s: %s", race.race_id, exc)

    if not predictions_by_id:
        logger.warning("No predictions generated for %s.", target_date)
        return 0

    ordered_preds = _checkpoint_predictions()

    # Publish normal 9R-12R predictions BEFORE WIN5 planning so WIN5 errors cannot lose them
    publish_docs_data()
    logger.info("Saved normal predictions (%d races) for %s", len(ordered_preds), target_date)

    # WIN5 planning isolated in try/except (reusing 9R-12R 10AI meetings whenever they overlap)
    if len(win5_ids) == 5 and (not limit or limit >= 5):
        try:
            logger.info("Collecting WIN5 predictions (reusing overlapping 9R-12R meetings)...")
            w5_preds = collect_win5_predictions(
                win5_race_ids=win5_ids,
                existing_predictions=predictions_by_id,
                race_loader=load_race,
                client=active_client,
                learning_memory=learning_memory,
                phase=phase,
                on_prediction=lambda _p: _checkpoint_predictions(),
            )
            ordered_preds = _checkpoint_predictions()
            win5_pred = generate_win5_plans(
                race_date=target_date,
                phase=phase,
                win5_predictions=w5_preds,
                client=active_client,
                learning_memory=learning_memory,
                model=GEMINI_CHAIR_MODEL,
            )
            save_win5_prediction(win5_pred, is_sample=is_sample)
            publish_docs_data()
            logger.info(
                "WIN5 plans generated: %s",
                ", ".join(f"{p.name}={p.combinations}点(¥{p.total_cost:,})" for p in win5_pred.plans),
            )
        except Exception as exc:
            logger.error("WIN5 planning failed for %s (normal predictions preserved): %s", target_date, exc)

    logger.info("Completed predict phase=%s date=%s races=%d", phase, target_date, len(ordered_preds))
    return 0


def run_settle(
    race_date: str | None = None,
    use_mock: bool = False,
    client: BaseGeminiClient | None = None,
    scraper: NetkeibaScraper | None = None,
) -> int:
    ensure_dirs()
    logger = _get_logger()
    target_date = race_date or default_race_date("settle")
    predictions, _, pred_is_sample = load_predictions_for_date(target_date)
    if not predictions:
        if not use_mock and client is None:
            # Fail fast if API key is missing in live mode even before checking results
            _create_client(False)
        logger.info("No saved predictions found for %s. Exiting cleanly.", target_date)
        return 0

    is_sample = use_mock or pred_is_sample
    active_client = client if client is not None else _create_client(use_mock)
    results_map: dict[str, RaceResult] = {}
    win5_result: Win5Result | None = None

    if use_mock:
        results_map, win5_result = build_sample_results([p.race for p in predictions])
    else:
        active_scraper = scraper if scraper is not None else NetkeibaScraper()
        for pred in predictions:
            res = active_scraper.fetch_race_result(pred.race.race_id, target_date)
            if res:
                results_map[pred.race.race_id] = res
        win5_result = active_scraper.fetch_win5_result(target_date)

    if not results_map:
        logger.info("No race results available yet for %s.", target_date)
        return 0

    settlements = []
    for pred in predictions:
        res = results_map.get(pred.race.race_id)
        if not res:
            continue
        settlements.append(settle_race(pred, res))

    # WIN5 settlement
    win5_pred = load_win5_for_date(target_date)
    win5_settlement: dict[str, Any] | None = None
    if win5_pred and win5_result:
        win5_settlement = settle_win5(win5_pred, win5_result)

    # Update self-evolving learning memory (reset sample state when transitioning to live)
    memory = load_learning_memory()
    if not is_sample and memory.is_sample:
        memory = default_learning_memory(is_sample=False)
    memory = update_learning_memory(
        memory=memory,
        predictions=predictions,
        results_map=results_map,
        settlements=settlements,
        client=active_client,
        model=GEMINI_MODEL,
    )
    save_learning_memory(memory, is_sample=is_sample)

    # Update cumulative KPI performance stats
    perf = load_performance_stats()
    perf = update_performance_stats(
        existing=perf,
        settlements=settlements,
        win5_settlement=win5_settlement,
        race_date=target_date,
        is_sample=is_sample,
    )
    save_performance_stats(perf)

    save_results_and_settlements(
        race_date=target_date,
        results=list(results_map.values()),
        settlements=settlements,
        win5_result=win5_result,
        win5_settlement=win5_settlement,
        is_sample=is_sample,
    )
    publish_docs_data()
    logger.info(
        "Settled %d races for %s | hit_rate=%.1f%% roi=%.1f%% profit=¥%s",
        len(settlements),
        target_date,
        perf.hit_rate,
        perf.roi,
        f"{perf.profit:+,d}",
    )
    return 0


def run_demo(race_date: str = SAMPLE_DATE) -> int:
    """Seed realistic sample predictions, WIN5 plans, settlement, and learning memory."""
    rc = run_predict(phase="morning", race_date=race_date, use_mock=True)
    if rc != 0:
        return rc
    return run_settle(race_date=race_date, use_mock=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="10AI予想 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_pred = sub.add_parser("predict", help="Run 10AI predictions for target races and WIN5")
    p_pred.add_argument("--phase", choices=["eve", "morning"], default="eve")
    p_pred.add_argument("--date", default=None, help="Target race date YYYYMMDD (JST)")
    p_pred.add_argument("--mock", action="store_true", help="Use sample race data and mock Gemini client")
    p_pred.add_argument("--limit", type=int, default=None, help="Limit number of races")
    p_pred.add_argument("--force", action="store_true", help="Ignore existing same-phase checkpoints and re-run all races")

    p_settle = sub.add_parser("settle", help="Fetch race results, settle KPIs, and update learning memory")
    p_settle.add_argument("--date", default=None, help="Target race date YYYYMMDD (JST)")
    p_settle.add_argument("--mock", action="store_true", help="Use sample results and mock Reflection AI")

    p_demo = sub.add_parser("demo", help="Run full sample race day demo (predict + WIN5 + settle + learn)")
    p_demo.add_argument("--date", default=SAMPLE_DATE)

    sub.add_parser("publish", help="Re-export docs/data/ snapshots from data/")

    args = parser.parse_args(argv)
    if args.command == "predict":
        return run_predict(
            phase=args.phase,
            race_date=args.date,
            use_mock=args.mock,
            limit=args.limit,
            force=args.force,
        )
    if args.command == "settle":
        return run_settle(race_date=args.date, use_mock=args.mock)
    if args.command == "demo":
        return run_demo(race_date=args.date)
    if args.command == "publish":
        ensure_dirs()
        path = publish_docs_data()
        _get_logger().info("Published dashboard data to %s", path)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
