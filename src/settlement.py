"""Race & WIN5 settlement, payout calculation, and cumulative KPI aggregation."""

from __future__ import annotations

from typing import Any

from src.config import ORDERED_BET_TYPES, TARGET_HIT_RATE, TARGET_ROI, now_jst_iso
from src.models import (
    BetTicket,
    PerformanceStats,
    RacePrediction,
    RaceResult,
    RaceSettlement,
    Win5Prediction,
    Win5Result,
)


def is_ticket_refunded(ticket: BetTicket, result: RaceResult) -> bool:
    """Return True if any horse on the ticket was scratched/excluded (取消/除外)."""
    if not result.scratched_horses:
        return False
    scratched_set = {int(h) for h in result.scratched_horses}
    return bool(set(ticket.horses) & scratched_set)


def is_ticket_hit(ticket: BetTicket, result: RaceResult) -> tuple[bool, int]:
    """Check whether a bet ticket hit against RaceResult payouts and return (hit, return_yen)."""
    if is_ticket_refunded(ticket, result):
        return False, 0

    entries = result.payouts.get(ticket.bet_type, [])
    if not entries:
        return False, 0

    ordered = ticket.bet_type in ORDERED_BET_TYPES
    target = list(ticket.horses) if ordered else sorted(ticket.horses)

    for entry in entries:
        raw_horses = entry.get("horses") or []
        win_horses = [int(h) for h in raw_horses] if ordered else sorted(int(h) for h in raw_horses)
        if target == win_horses:
            payout_per_100 = int(entry.get("payout", 0))
            units = ticket.amount // 100
            return True, units * payout_per_100
    return False, 0


def settle_race(prediction: RacePrediction, result: RaceResult) -> RaceSettlement:
    """Settle a single race prediction against its official result."""
    race = prediction.race
    decision = prediction.chair_decision.decision
    top3 = sorted(
        [r for r in result.finishing_order if r.get("rank") in (1, 2, 3)],
        key=lambda r: int(r["rank"]),
    )

    if decision == "SKIP":
        return RaceSettlement(
            race_id=race.race_id,
            race_date=race.race_date,
            venue=race.venue,
            race_no=race.race_no,
            race_name=race.race_name,
            decision="SKIP",
            total_stake=0,
            total_return=0,
            profit=0,
            is_hit=False,
            hit_tickets=[],
            refunded_stake=0,
            refunded_tickets=[],
            finishing_top3=top3,
        )

    total_stake = 0
    total_return = 0
    refunded_stake = 0
    hit_tickets: list[dict[str, Any]] = []
    refunded_tickets: list[dict[str, Any]] = []
    for ticket in prediction.chair_decision.recommended_bets:
        if is_ticket_refunded(ticket, result):
            refunded_stake += ticket.amount
            refunded_tickets.append(
                {
                    "bet_type": ticket.bet_type,
                    "combination": ticket.combination,
                    "amount": ticket.amount,
                }
            )
            continue
        total_stake += ticket.amount
        hit, ret = is_ticket_hit(ticket, result)
        if hit:
            total_return += ret
            hit_tickets.append(
                {
                    "bet_type": ticket.bet_type,
                    "combination": ticket.combination,
                    "amount": ticket.amount,
                    "return": ret,
                }
            )

    return RaceSettlement(
        race_id=race.race_id,
        race_date=race.race_date,
        venue=race.venue,
        race_no=race.race_no,
        race_name=race.race_name,
        decision="BUY",
        total_stake=total_stake,
        total_return=total_return,
        profit=total_return - total_stake,
        is_hit=len(hit_tickets) > 0,
        hit_tickets=hit_tickets,
        refunded_stake=refunded_stake,
        refunded_tickets=refunded_tickets,
        finishing_top3=top3,
    )


def settle_win5(win5_pred: Win5Prediction, win5_result: Win5Result) -> dict[str, Any]:
    """Evaluate all 3 WIN5 plans against the official WIN5 winning horses."""
    winners_by_leg = {
        int(w.get("leg_no", idx + 1)): int(w["horse_no"])
        for idx, w in enumerate(win5_result.winning_horses)
        if "horse_no" in w
    }
    plan_results: list[dict[str, Any]] = []
    for plan in win5_pred.plans:
        matched_legs = 0
        for leg in plan.legs:
            win_no = winners_by_leg.get(leg.leg_no)
            picked_nos = {int(h["horse_no"]) for h in leg.horses}
            if win_no is not None and win_no in picked_nos:
                matched_legs += 1
        is_hit = len(plan.legs) == 5 and matched_legs == 5
        ret = win5_result.payout if is_hit else 0
        plan_results.append(
            {
                "plan_id": plan.plan_id,
                "name": plan.name,
                "cost": plan.total_cost,
                "matched_legs": matched_legs,
                "is_hit": is_hit,
                "return": ret,
                "profit": ret - plan.total_cost,
            }
        )
    return {
        "race_date": win5_pred.race_date,
        "payout": win5_result.payout,
        "winning_horses": win5_result.winning_horses,
        "plans": plan_results,
    }


def update_performance_stats(
    existing: PerformanceStats,
    settlements: list[RaceSettlement],
    win5_settlement: dict[str, Any] | None,
    race_date: str,
    is_sample: bool = False,
) -> PerformanceStats:
    """Update cumulative KPI stats idempotently per race_date."""
    # Transition cleanly from sample data to live data
    if existing.is_sample and not is_sample:
        history: list[dict[str, Any]] = []
    else:
        history = [d for d in existing.daily_history if d.get("race_date") != race_date]

    # Exclude BUY races where every ticket was refunded (stake=0, refunded_stake>0) from hit-rate denominator
    buy_list = [
        s
        for s in settlements
        if s.decision == "BUY" and not (s.total_stake == 0 and s.refunded_stake > 0)
    ]
    skip_list = [s for s in settlements if s.decision == "SKIP"]
    day_stake = sum(s.total_stake for s in buy_list)
    day_return = sum(s.total_return for s in buy_list)
    day_hits = sum(1 for s in buy_list if s.is_hit)

    day_entry: dict[str, Any] = {
        "race_date": race_date,
        "total_races": len(settlements),
        "buy_races": len(buy_list),
        "skip_races": len(skip_list),
        "hit_races": day_hits,
        "stake": day_stake,
        "return": day_return,
        "profit": day_return - day_stake,
        "win5": win5_settlement,
    }
    history.append(day_entry)
    history.sort(key=lambda d: d["race_date"])

    total_races = sum(d["total_races"] for d in history)
    buy_races = sum(d["buy_races"] for d in history)
    skip_races = sum(d["skip_races"] for d in history)
    hit_races = sum(d["hit_races"] for d in history)
    total_stake = sum(d["stake"] for d in history)
    total_return = sum(d["return"] for d in history)
    hit_rate = round((hit_races / buy_races) * 100.0, 1) if buy_races > 0 else 0.0
    roi = round((total_return / total_stake) * 100.0, 1) if total_stake > 0 else 0.0

    # Aggregate WIN5 stats
    w5_days = 0
    w5_hits = {"compact": 0, "select16": 0, "standard": 0, "wide": 0}
    w5_stake = 0
    w5_return = 0
    for d in history:
        w5 = d.get("win5")
        if not w5:
            continue
        w5_days += 1
        for p in w5.get("plans", []):
            pid = p.get("plan_id")
            if pid in w5_hits and p.get("is_hit"):
                w5_hits[pid] += 1
            w5_stake += int(p.get("cost", 0))
            w5_return += int(p.get("return", 0))
    w5_roi = round((w5_return / w5_stake) * 100.0, 1) if w5_stake > 0 else 0.0

    return PerformanceStats(
        updated_at=now_jst_iso(),
        is_sample=is_sample,
        target_hit_rate=TARGET_HIT_RATE,
        target_roi=TARGET_ROI,
        total_races=total_races,
        buy_races=buy_races,
        skip_races=skip_races,
        hit_races=hit_races,
        hit_rate=hit_rate,
        total_stake=total_stake,
        total_return=total_return,
        profit=total_return - total_stake,
        roi=roi,
        win5_stats={
            "total_days": w5_days,
            "compact_hits": w5_hits["compact"],
            "select16_hits": w5_hits["select16"],
            "standard_hits": w5_hits["standard"],
            "wide_hits": w5_hits["wide"],
            "total_stake": w5_stake,
            "total_return": w5_return,
            "roi": w5_roi,
        },
        daily_history=history,
    )
