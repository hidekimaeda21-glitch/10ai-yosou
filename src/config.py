"""Configuration and domain constants for 10AI予想."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

# Base paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
HISTORY_DIR = DATA_DIR / "history"
DOCS_DIR = ROOT_DIR / "docs"
DOCS_DATA_DIR = DOCS_DIR / "data"
LOGS_DIR = ROOT_DIR / "logs"

# Timezone (Japan Standard Time)
JST = timezone(timedelta(hours=9))

# Target KPIs and race selection
TARGET_HIT_RATE = 30.0  # %
TARGET_ROI = 120.0  # %
TARGET_RACE_NUMBERS: tuple[int, ...] = (9, 10, 11, 12)
MIN_BUY_CONFIDENCE = 70
MAX_RACE_STAKE = 3000

# Gemini API settings (free-tier aware)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
GEMINI_CHAIR_MODEL = os.getenv("GEMINI_CHAIR_MODEL", "gemini-3.8-flash").strip()
GEMINI_FALLBACK_MODELS: tuple[str, ...] = tuple(
    m.strip()
    for m in os.getenv(
        "GEMINI_FALLBACK_MODELS",
        "gemini-3.5-flash-lite,gemini-3.6-flash,gemini-3.8-flash",
    ).split(",")
    if m.strip()
)
GEMINI_MIN_INTERVAL_SEC = float(os.getenv("GEMINI_MIN_INTERVAL_SEC", "4.5"))
GEMINI_MAX_RETRIES = int(os.getenv("GEMINI_MAX_RETRIES", "5"))
GEMINI_BACKOFF_BASE_SEC = float(os.getenv("GEMINI_BACKOFF_BASE_SEC", "8.0"))

# Polite scraper settings (hard floor >= 3.0s enforced in PoliteHttpClient)
SCRAPER_MIN_INTERVAL_SEC = max(3.0, float(os.getenv("SCRAPER_MIN_INTERVAL_SEC", "3.2")))
SCRAPER_TIMEOUT_SEC = int(os.getenv("SCRAPER_TIMEOUT_SEC", "20"))
SCRAPER_USER_AGENT = os.getenv(
    "SCRAPER_USER_AGENT",
    "10AI-Yosou/1.0 (+https://github.com/hidekimaeda21-glitch/10ai-yosou)",
)

# JRA venue code <-> name mapping
JRA_VENUE_CODES: dict[str, str] = {
    "01": "札幌",
    "02": "函館",
    "03": "福島",
    "04": "新潟",
    "05": "東京",
    "06": "中山",
    "07": "中京",
    "08": "京都",
    "09": "阪神",
    "10": "小倉",
}
JRA_VENUE_NAMES: dict[str, str] = {v: k for k, v in JRA_VENUE_CODES.items()}

# Allowed JRA bet types
ALLOWED_BET_TYPES: tuple[str, ...] = (
    "単勝",
    "複勝",
    "馬連",
    "ワイド",
    "馬単",
    "3連複",
    "3連単",
)
ORDERED_BET_TYPES: frozenset[str] = frozenset({"馬単", "3連単"})
BET_REQUIRED_HORSES: dict[str, int] = {
    "単勝": 1,
    "複勝": 1,
    "馬連": 2,
    "ワイド": 2,
    "馬単": 2,
    "3連複": 3,
    "3連単": 3,
}

# JRA official frame colors (1..8)
FRAME_COLORS: dict[int, dict[str, str]] = {
    1: {"bg": "#FFFFFF", "fg": "#1C1917", "border": "#D6D3D1", "name": "白"},
    2: {"bg": "#1F2937", "fg": "#FFFFFF", "border": "#1F2937", "name": "黒"},
    3: {"bg": "#DC2626", "fg": "#FFFFFF", "border": "#DC2626", "name": "赤"},
    4: {"bg": "#2563EB", "fg": "#FFFFFF", "border": "#2563EB", "name": "青"},
    5: {"bg": "#EAB308", "fg": "#1C1917", "border": "#CA8A04", "name": "黄"},
    6: {"bg": "#16A34A", "fg": "#FFFFFF", "border": "#16A34A", "name": "緑"},
    7: {"bg": "#EA580C", "fg": "#FFFFFF", "border": "#EA580C", "name": "橙"},
    8: {"bg": "#EC4899", "fg": "#FFFFFF", "border": "#EC4899", "name": "桃"},
}

# Ordered 9 Specialist AI definitions
SPECIALIST_AGENTS: tuple[dict[str, Any], ...] = (
    {
        "id": "track_weather",
        "name": "馬場・天候AI",
        "short_name": "馬場天候",
        "role": "馬場状態・クッション値・含水率・天候・トラックバイアス（内外/前後の有利不利）を分析する専門家。",
        "focus": "馬場適性、道悪巧拙、内外トラックバイアス、含水率やクッション値との相性",
    },
    {
        "id": "form_time",
        "name": "過去成績・タイムAI",
        "short_name": "過去時計",
        "role": "持ち時計、近走の着順推移、着差、クラス実績、上がりタイム水準を分析する専門家。",
        "focus": "同距離・同コースの持ち時計、安定感、クラス通用度、昇級初戦や降級的な強み",
    },
    {
        "id": "pedigree",
        "name": "血統AI",
        "short_name": "血統",
        "role": "種牡馬・母父のコース適性、距離適性、馬場適性、成長曲線や季節適性を分析する専門家。",
        "focus": "父系・母父系の芝/ダート・距離・道悪適性、コース特注血統、血統的な上昇余地",
    },
    {
        "id": "pace_flow",
        "name": "展開・ペースAI",
        "short_name": "展開ペース",
        "role": "出走馬の脚質分布からハナ争い・ペース（ハイ/ミドル/スロー）を予測し、逃げ・先行・差し・追込の有利不利を判定する専門家。",
        "focus": "先行馬の数、ペース想定、展開が向く脚質、単騎逃げや差し決着の可能性",
    },
    {
        "id": "jockey_trainer",
        "name": "騎手・調教師AI",
        "short_name": "騎手調教師",
        "role": "騎手・調教師のコース別勝率、コンビ相性、乗り替わり（強化/弱化）、厩舎の勝負気配を分析する専門家。",
        "focus": "鞍上強化、コース得意騎手、勝負仕上げの厩舎パターン、継続騎乗のプラス要素",
    },
    {
        "id": "course_draw",
        "name": "コース・枠順AI",
        "short_name": "コース枠順",
        "role": "競馬場ごとのコース形態（坂・直線の長さ・コーナー角度）と枠順の有利不利を分析する専門家。",
        "focus": "内枠/外枠の有利不利、距離ロス、急坂・小回り・大箱との相性",
    },
    {
        "id": "training_body",
        "name": "調教・馬体AI",
        "short_name": "調教馬体",
        "role": "最終追い切り・中間調整の評価、馬体重の増減傾向、仕上がり状態を分析する専門家。",
        "focus": "調教の動きと本数、適正馬体重レンジ、休み明けの仕上がり、上積みや疲労サイン",
    },
    {
        "id": "odds_ev",
        "name": "オッズ・期待値AI",
        "short_name": "オッズ期待値",
        "role": "単勝オッズ・人気と実力・勝率推定のギャップを評価し、過剰人気馬と期待値の高い穴馬を発掘する専門家。",
        "focus": "期待値（勝率×オッズ）、妙味のある中穴・大穴、危険な人気馬の指摘",
    },
    {
        "id": "race_replay",
        "name": "レース映像再現AI",
        "short_name": "映像再現",
        "role": "動画は使わず、過去走のラップタイム・コーナー通過順・上がり3F・着差・不利メモ等のテキストデータからレース展開を脳内再現し、「強い負け方」「次走狙える馬」を評価する専門家。",
        "focus": "前残り・ハイペース巻き込まれ・詰まり/外回し等の不利、ラップに逆らった末脚、着順以上に強い内容",
    },
)

SPECIALIST_MAP: dict[str, dict[str, Any]] = {a["id"]: a for a in SPECIALIST_AGENTS}

# Learning memory bounds
MAX_RECENT_LESSONS = 30
MAX_VENUE_PATTERNS = 20
CONSOLIDATE_EVERY_N = 10
MAX_CONSOLIDATED_LESSONS = 5
WEIGHT_MIN = 0.50
WEIGHT_MAX = 1.80

# WIN5 budget targets (for reference and validation)
WIN5_PLAN_BOUNDS: dict[str, dict[str, int]] = {
    "compact": {"min_cost": 400, "max_cost": 1600, "target_cost": 800},
    "select16": {"min_cost": 1600, "max_cost": 1600, "target_cost": 1600},
    "standard": {"min_cost": 1800, "max_cost": 4200, "target_cost": 3200},
    "wide": {"min_cost": 4500, "max_cost": 10800, "target_cost": 7200},
}


def now_jst() -> datetime:
    """Return current datetime in JST."""
    return datetime.now(JST)


def now_jst_iso() -> str:
    """Return current timestamp formatted as ISO-8601 in JST."""
    return now_jst().isoformat(timespec="seconds")


def default_race_date(phase: str) -> str:
    """Compute default YYYYMMDD race date in JST for the given workflow phase."""
    today = now_jst().date()
    if phase == "eve":
        return (today + timedelta(days=1)).strftime("%Y%m%d")
    return today.strftime("%Y%m%d")
