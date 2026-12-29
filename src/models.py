"""Pydantic v2 data models for 10AI予想."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class PastRun(BaseModel):
    date: str = ""
    venue: str = ""
    race_name: str = ""
    surface: str = ""
    distance: int = 0
    track_condition: str = ""
    finish_pos: int | None = None
    runners: int | None = None
    time_str: str = ""
    margin: str = ""
    last_3f: float | None = None
    passing_order: str = ""
    lap_times: str = ""
    pace_note: str = ""
    horse_weight: str = ""
    jockey: str = ""
    odds: float | None = None
    trouble_note: str = ""


class HorseEntry(BaseModel):
    horse_id: str = ""
    horse_no: int
    frame_no: int = 1
    horse_name: str
    sex_age: str = ""
    weight_carried: float = 55.0
    jockey: str = ""
    trainer: str = ""
    horse_weight: int | None = None
    weight_diff: int | None = None
    win_odds: float | None = None
    popularity: int | None = None
    sire: str = ""
    damsire: str = ""
    running_style: str = ""
    training_eval: str = ""
    training_detail: str = ""
    past_runs: list[PastRun] = Field(default_factory=list)


class TrackCondition(BaseModel):
    surface: str = "芝"
    condition: str = "良"
    weather: str = "晴"
    cushion_value: float | None = None
    moisture_rate: str | None = None
    bias_note: str = ""


class RaceInfo(BaseModel):
    race_id: str
    race_date: str  # YYYYMMDD
    venue: str
    race_no: int
    race_name: str
    grade_class: str = ""
    surface: str = "芝"
    distance: int = 1600
    direction: str = "右"
    post_time: str = ""
    is_win5: bool = False
    win5_leg: int | None = None
    track: TrackCondition = Field(default_factory=TrackCondition)
    horses: list[HorseEntry] = Field(default_factory=list)


class SpecialistPick(BaseModel):
    horse_no: int
    horse_name: str = ""
    score: int = Field(default=70, ge=0, le=100)
    reason: str = ""


class SpecialistReport(BaseModel):
    agent_id: str
    agent_name: str
    top_picks: list[SpecialistPick] = Field(default_factory=list)
    key_insight: str = ""
    risk_flags: list[str] = Field(default_factory=list)
    confidence: int = Field(default=50, ge=0, le=100)
    model_used: str = ""


class BetTicket(BaseModel):
    bet_type: str
    horses: list[int]
    combination: str
    amount: int = Field(ge=100)
    rationale: str = ""


class ChairDecision(BaseModel):
    decision: Literal["BUY", "SKIP"]
    confidence: int = Field(default=50, ge=0, le=100)
    marks: dict[str, Any] = Field(default_factory=dict)
    recommended_bets: list[BetTicket] = Field(default_factory=list)
    total_stake: int = Field(default=0, ge=0)
    summary: str = ""
    consensus_points: list[str] = Field(default_factory=list)
    conflict_points: list[str] = Field(default_factory=list)


class RacePrediction(BaseModel):
    race: RaceInfo
    phase: Literal["eve", "morning"] = "eve"
    generated_at: str = ""
    specialist_reports: list[SpecialistReport] = Field(default_factory=list)
    chair_decision: ChairDecision


class Win5LegPick(BaseModel):
    leg_no: int = Field(ge=1, le=5)
    race_id: str
    venue: str
    race_no: int
    race_name: str
    horses: list[dict[str, Any]] = Field(default_factory=list)


class Win5Plan(BaseModel):
    plan_id: Literal["compact", "select16", "standard", "wide"]
    name: str
    strategy_label: str
    concept: str
    legs: list[Win5LegPick] = Field(default_factory=list)
    combinations: int = Field(default=0, ge=0)
    total_cost: int = Field(default=0, ge=0)


class Win5Prediction(BaseModel):
    race_date: str
    phase: Literal["eve", "morning"] = "eve"
    generated_at: str = ""
    plans: list[Win5Plan] = Field(default_factory=list)
    target_races: list[dict[str, Any]] = Field(default_factory=list)


class RaceResult(BaseModel):
    race_id: str
    race_date: str
    venue: str
    race_no: int
    race_name: str
    finishing_order: list[dict[str, Any]] = Field(default_factory=list)
    scratched_horses: list[int] = Field(default_factory=list)
    lap_times: list[str] = Field(default_factory=list)
    payouts: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)


class Win5Result(BaseModel):
    race_date: str
    winning_horses: list[dict[str, Any]] = Field(default_factory=list)
    payout: int = 0  # per 100 yen
    winning_tickets: int | None = None


class RaceSettlement(BaseModel):
    race_id: str
    race_date: str
    venue: str
    race_no: int
    race_name: str
    decision: Literal["BUY", "SKIP"]
    total_stake: int = 0
    total_return: int = 0
    profit: int = 0
    is_hit: bool = False
    hit_tickets: list[dict[str, Any]] = Field(default_factory=list)
    refunded_stake: int = 0
    refunded_tickets: list[dict[str, Any]] = Field(default_factory=list)
    finishing_top3: list[dict[str, Any]] = Field(default_factory=list)
    reflection_summary: str = ""
    hit_agents: list[str] = Field(default_factory=list)


class LearningMemory(BaseModel):
    updated_at: str = ""
    is_sample: bool = False
    total_reflections: int = 0
    agent_weights: dict[str, dict[str, Any]] = Field(default_factory=dict)
    bet_type_stats: dict[str, dict[str, Any]] = Field(default_factory=dict)
    skip_calibration: dict[str, Any] = Field(
        default_factory=lambda: {
            "total_skips": 0,
            "skip_count": 0,
            "skip_conf_sum": 0.0,
            "buy_count": 0,
            "buy_conf_sum": 0.0,
            "avoided_losses_note": "",
            "avg_buy_confidence": 0.0,
            "avg_skip_confidence": 0.0,
        }
    )
    venue_patterns: list[str] = Field(default_factory=list)
    recent_lessons: list[dict[str, Any]] = Field(default_factory=list)
    consolidated_lessons: list[str] = Field(default_factory=list)
    last_consolidated_at_reflections: int = 0
    learned_race_ids: list[str] = Field(default_factory=list)


class PerformanceStats(BaseModel):
    updated_at: str = ""
    is_sample: bool = False
    target_hit_rate: float = 30.0
    target_roi: float = 120.0
    total_races: int = 0
    buy_races: int = 0
    skip_races: int = 0
    hit_races: int = 0
    hit_rate: float = 0.0
    total_stake: int = 0
    total_return: int = 0
    profit: int = 0
    roi: float = 0.0
    win5_stats: dict[str, Any] = Field(
        default_factory=lambda: {
            "total_days": 0,
            "compact_hits": 0,
            "select16_hits": 0,
            "standard_hits": 0,
            "wide_hits": 0,
            "total_stake": 0,
            "total_return": 0,
            "roi": 0.0,
        }
    )
    daily_history: list[dict[str, Any]] = Field(default_factory=list)
