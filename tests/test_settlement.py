"""Tests for exact JRA payout settlement, WIN5 evaluation, and idempotent KPI aggregation."""

from __future__ import annotations

import pytest

from src.models import BetTicket, ChairDecision, RacePrediction, RaceResult, Win5LegPick, Win5Plan, Win5Prediction, Win5Result
from src.sample_data import build_single_sample_race
from src.settlement import is_ticket_hit, settle_race, settle_win5, update_performance_stats
from src.storage import default_performance_stats


def _sample_result() -> RaceResult:
    race = build_single_sample_race()
    return RaceResult(
        race_id=race.race_id,
        race_date=race.race_date,
        venue=race.venue,
        race_no=race.race_no,
        race_name=race.race_name,
        finishing_order=[
            {"rank": 1, "horse_no": 5, "horse_name": "馬5"},
            {"rank": 2, "horse_no": 2, "horse_name": "馬2"},
            {"rank": 3, "horse_no": 8, "horse_name": "馬8"},
        ],
        payouts={
            "単勝": [{"horses": [5], "payout": 450}],
            "複勝": [{"horses": [5], "payout": 170}, {"horses": [2], "payout": 130}, {"horses": [8], "payout": 280}],
            "馬連": [{"horses": [2, 5], "payout": 1200}],
            "ワイド": [{"horses": [2, 5], "payout": 480}, {"horses": [5, 8], "payout": 920}],
            "馬単": [{"horses": [5, 2], "payout": 2300}],
            "3連複": [{"horses": [2, 5, 8], "payout": 3800}],
            "3連単": [{"horses": [5, 2, 8], "payout": 18500}],
        },
    )


@pytest.mark.parametrize(
    "bet_type,horses,amount,expected_hit,expected_return",
    [
        ("単勝", [5], 500, True, 2250),
        ("単勝", [2], 500, False, 0),
        ("複勝", [8], 300, True, 840),
        ("馬連", [5, 2], 400, True, 4800),  # unordered match
        ("ワイド", [8, 5], 200, True, 1840),  # unordered match
        ("馬単", [5, 2], 100, True, 2300),  # ordered hit
        ("馬単", [2, 5], 100, False, 0),  # ordered miss
        ("3連複", [8, 2, 5], 200, True, 7600),
        ("3連単", [5, 2, 8], 100, True, 18500),
        ("3連単", [2, 5, 8], 100, False, 0),
    ],
)
def test_is_ticket_hit_all_bet_types(
    bet_type: str, horses: list[int], amount: int, expected_hit: bool, expected_return: int
) -> None:
    ticket = BetTicket(bet_type=bet_type, horses=horses, combination="-".join(map(str, horses)), amount=amount)
    hit, ret = is_ticket_hit(ticket, _sample_result())
    assert hit is expected_hit
    assert ret == expected_return


def test_settle_race_and_idempotent_performance_stats() -> None:
    race = build_single_sample_race()
    result = _sample_result()
    pred = RacePrediction(
        race=race,
        phase="morning",
        chair_decision=ChairDecision(
            decision="BUY",
            confidence=80,
            recommended_bets=[
                BetTicket(bet_type="単勝", horses=[5], combination="5", amount=500),
                BetTicket(bet_type="馬連", horses=[2, 5], combination="2-5", amount=500),
            ],
            total_stake=1000,
        ),
    )
    settlement = settle_race(pred, result)
    assert settlement.is_hit is True
    assert settlement.total_stake == 1000
    assert settlement.total_return == 2250 + 6000
    assert settlement.profit == 7250

    stats = update_performance_stats(default_performance_stats(), [settlement], None, race.race_date)
    # Re-running the same race_date must not double-count
    stats_again = update_performance_stats(stats, [settlement], None, race.race_date)
    assert stats_again.total_races == 1
    assert stats_again.buy_races == 1
    assert stats_again.hit_races == 1
    assert stats_again.total_stake == 1000
    assert stats_again.roi == 825.0


def test_settle_win5_plans() -> None:
    def make_legs(pick_lists: list[list[int]]) -> list[Win5LegPick]:
        return [
            Win5LegPick(
                leg_no=i + 1,
                race_id=f"r{i+1}",
                venue="中山",
                race_no=9 + i,
                race_name=f"R{i+1}",
                horses=[{"horse_no": h, "horse_name": f"H{h}"} for h in hs],
            )
            for i, hs in enumerate(pick_lists)
        ]

    win5_pred = Win5Prediction(
        race_date="20270109",
        plans=[
            Win5Plan(plan_id="compact", name="少点数", strategy_label="本命", concept="", legs=make_legs([[1], [2], [3], [4], [5]]), combinations=1, total_cost=100),
            Win5Plan(plan_id="standard", name="標準", strategy_label="標準", concept="", legs=make_legs([[1], [2, 9], [3], [4], [5, 6]]), combinations=4, total_cost=400),
            Win5Plan(plan_id="wide", name="広め", strategy_label="広め", concept="", legs=make_legs([[1], [2, 9], [3], [4], [5, 6]]), combinations=4, total_cost=400),
        ],
    )
    win5_result = Win5Result(
        race_date="20270109",
        winning_horses=[{"leg_no": i + 1, "horse_no": h} for i, h in enumerate([1, 9, 3, 4, 6])],
        payout=500000,
    )
    out = settle_win5(win5_pred, win5_result)
    assert out["plans"][0]["is_hit"] is False
    assert out["plans"][0]["matched_legs"] == 3
    assert out["plans"][1]["is_hit"] is True
    assert out["plans"][1]["return"] == 500000
    assert out["plans"][1]["profit"] == 499600


def test_settle_race_scratched_horse_refund() -> None:
    race = build_single_sample_race()
    result = _sample_result()
    result.scratched_horses = [9]

    # Partial refund: 5-9 refunded (1000 yen), 2-5 hits (500 yen -> 6000 return)
    pred_partial = RacePrediction(
        race=race,
        phase="morning",
        chair_decision=ChairDecision(
            decision="BUY",
            confidence=78,
            recommended_bets=[
                BetTicket(bet_type="馬連", horses=[5, 9], combination="5-9", amount=1000),
                BetTicket(bet_type="馬連", horses=[2, 5], combination="2-5", amount=500),
            ],
            total_stake=1500,
        ),
    )
    sett_partial = settle_race(pred_partial, result)
    assert sett_partial.refunded_stake == 1000
    assert len(sett_partial.refunded_tickets) == 1
    assert sett_partial.total_stake == 500
    assert sett_partial.total_return == 6000
    assert sett_partial.profit == 5500
    assert sett_partial.is_hit is True

    # All-refunded BUY race must NOT be counted as a missed BUY race in hit_rate
    pred_all_refunded = RacePrediction(
        race=race,
        phase="morning",
        chair_decision=ChairDecision(
            decision="BUY",
            confidence=76,
            recommended_bets=[
                BetTicket(bet_type="単勝", horses=[9], combination="9", amount=1000),
            ],
            total_stake=1000,
        ),
    )
    sett_all = settle_race(pred_all_refunded, result)
    assert sett_all.refunded_stake == 1000
    assert sett_all.total_stake == 0
    assert sett_all.total_return == 0
    assert sett_all.profit == 0
    assert sett_all.is_hit is False

    stats = update_performance_stats(default_performance_stats(), [sett_partial, sett_all], None, race.race_date)
    assert stats.total_races == 2
    assert stats.buy_races == 1
    assert stats.hit_races == 1
    assert stats.hit_rate == 100.0
    assert stats.total_stake == 500


def test_update_performance_stats_tracks_select16_and_legacy_3plan_history() -> None:
    legacy_stats = default_performance_stats()
    legacy_stats.daily_history = [
        {
            "race_date": "20270102",
            "total_races": 4,
            "buy_races": 2,
            "skip_races": 2,
            "hit_races": 1,
            "stake": 2000,
            "return": 3000,
            "profit": 1000,
            "win5": {
                "race_date": "20270102",
                "payout": 500000,
                "winning_horses": [],
                "plans": [
                    {"plan_id": "compact", "name": "少点数プラン", "cost": 800, "matched_legs": 4, "is_hit": False, "return": 0, "profit": -800},
                    {"plan_id": "standard", "name": "標準プラン", "cost": 3200, "matched_legs": 5, "is_hit": True, "return": 500000, "profit": 496800},
                    {"plan_id": "wide", "name": "広めプラン", "cost": 7200, "matched_legs": 5, "is_hit": True, "return": 500000, "profit": 492800},
                ],
            },
        }
    ]
    new_win5_settlement = {
        "race_date": "20270109",
        "payout": 250000,
        "winning_horses": [],
        "plans": [
            {"plan_id": "compact", "name": "少点数プラン", "cost": 800, "matched_legs": 4, "is_hit": False, "return": 0, "profit": -800},
            {"plan_id": "select16", "name": "厳選16点プラン", "cost": 1600, "matched_legs": 5, "is_hit": True, "return": 250000, "profit": 248400},
            {"plan_id": "standard", "name": "標準プラン", "cost": 3200, "matched_legs": 5, "is_hit": True, "return": 250000, "profit": 246800},
            {"plan_id": "wide", "name": "広めプラン", "cost": 7200, "matched_legs": 5, "is_hit": True, "return": 250000, "profit": 242800},
        ],
    }
    updated = update_performance_stats(legacy_stats, [], new_win5_settlement, "20270109")
    w5s = updated.win5_stats
    assert w5s["total_days"] == 2
    assert w5s["compact_hits"] == 0
    assert w5s["select16_hits"] == 1
    assert w5s["standard_hits"] == 2
    assert w5s["wide_hits"] == 2
    assert w5s["total_stake"] == (800 + 3200 + 7200) + (800 + 1600 + 3200 + 7200)
    assert w5s["total_return"] == 1000000 + 750000


