"""Rate-limited Gemini API client with exponential backoff and deterministic mock client."""

from __future__ import annotations

import json
import logging
import random
import re
import time
from abc import ABC, abstractmethod
from itertools import combinations
from pathlib import Path
from typing import Any, Callable

from src.config import (
    GEMINI_API_KEY,
    GEMINI_BACKOFF_BASE_SEC,
    GEMINI_FALLBACK_MODELS,
    GEMINI_MAX_RETRIES,
    GEMINI_MIN_INTERVAL_SEC,
    GEMINI_MODEL,
    LOGS_DIR,
)


def _setup_logger(name: str, filename: str) -> logging.Logger:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fh = logging.FileHandler(LOGS_DIR / filename, encoding="utf-8")
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.propagate = False
    return logger


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse JSON from raw model text, stripping markdown fences if needed."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Empty response from model")
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
        return {"data": parsed}
    except json.JSONDecodeError:
        pass

    # Strip ```json ... ``` fences
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        return json.loads(fence_match.group(1))

    # Fallback: first outermost {...} block
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        return json.loads(cleaned[start : end + 1])

    raise ValueError(f"Could not extract JSON object from response: {cleaned[:200]}")


def _extract_retry_after(exc: Exception) -> float | None:
    """Extract Retry-After delay (seconds) from API exceptions when available."""
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else None
    if headers:
        raw = headers.get("Retry-After") or headers.get("retry-after")
        if raw:
            try:
                return max(0.0, float(raw))
            except ValueError:
                pass
    match = re.search(r"retry\s*(?:after|in)?\s*[:=]?\s*(\d+(?:\.\d+)?)\s*s", str(exc), re.IGNORECASE)
    if match:
        return float(match.group(1))
    return None


class GeminiRateLimitError(RuntimeError):
    """Raised when Gemini API retries are exhausted due to HTTP 429 / quota exhaustion."""


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    return code == 429 or "429" in msg or "RESOURCE_EXHAUSTED" in msg or "RATE LIMIT" in msg


def is_rate_limit_error(exc: Exception) -> bool:
    """Public helper to detect Gemini HTTP 429 / quota exhaustion errors."""
    return isinstance(exc, GeminiRateLimitError) or _is_rate_limit_error(exc)


def _is_daily_quota_error(exc: Exception) -> bool:
    """Detect daily quota (RPD) exhaustion where sleeping a few seconds will not help."""
    msg = str(exc).upper()
    return any(
        k in msg
        for k in (
            "PERDAY",
            "PER_DAY",
            "DAILY",
            "RPD",
            "GENERATE_REQUESTS_PER_MODEL_PER_DAY",
            "QUOTA EXCEEDED FOR QUOTA METRIC",
        )
    )


def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    return code in (500, 502, 503, 504) or any(
        k in msg for k in ("UNAVAILABLE", "DEADLINE_EXCEEDED", "TIMEOUT", "503", "500")
    )


def _is_model_unavailable_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    return code == 404 or "NOT_FOUND" in msg or "NOT FOUND" in msg or "INVALID MODEL" in msg


class BaseGeminiClient(ABC):
    """Abstract interface for structured JSON generation."""

    @abstractmethod
    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        max_output_tokens: int = 1200,
    ) -> dict[str, Any]:
        """Generate and return a parsed JSON object."""


class GeminiClient(BaseGeminiClient):
    """Rate-limited Google Gemini API client using the official google-genai SDK."""

    def __init__(
        self,
        api_key: str | None = None,
        default_model: str = GEMINI_MODEL,
        min_interval_sec: float = GEMINI_MIN_INTERVAL_SEC,
        max_retries: int = GEMINI_MAX_RETRIES,
        backoff_base_sec: float = GEMINI_BACKOFF_BASE_SEC,
        fallback_models: tuple[str, ...] | list[str] | None = None,
        fallback_switch_after: int = 2,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        raw_caller: Callable[[str, str, str, int], str] | None = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else GEMINI_API_KEY).strip()
        self.default_model = default_model
        self.fallback_models: tuple[str, ...] = tuple(
            m.strip() for m in (fallback_models if fallback_models is not None else GEMINI_FALLBACK_MODELS) if m.strip()
        )
        self.fallback_switch_after = max(1, int(fallback_switch_after))
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self.max_retries = max(1, int(max_retries))
        self.backoff_base_sec = max(0.1, float(backoff_base_sec))
        self._clock = clock_fn
        self._sleep = sleep_fn
        self._raw_caller = raw_caller
        self._last_call_at: float | None = None
        self.last_used_model: str = ""
        self._client: Any = None
        self.logger = _setup_logger("10ai.gemini", "gemini.log")

    def _build_candidate_models(self, requested_model: str) -> list[str]:
        candidates: list[str] = []
        for m in (requested_model, self.default_model, *self.fallback_models):
            name = (m or "").strip()
            if name and name not in candidates:
                candidates.append(name)
        return candidates

    def _ensure_sdk_client(self) -> Any:
        if self._client is None:
            if not self.api_key:
                raise RuntimeError("GEMINI_API_KEY is not set.")
            from google import genai

            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _wait_rate_limit_slot(self) -> None:
        if self._last_call_at is not None and self.min_interval_sec > 0:
            elapsed = self._clock() - self._last_call_at
            remaining = self.min_interval_sec - elapsed
            if remaining > 0:
                self.logger.info("Sleeping %.2fs to respect Gemini RPM limit", remaining)
                self._sleep(remaining)
        self._last_call_at = self._clock()

    def _invoke_model(
        self, model_name: str, system_prompt: str, user_prompt: str, max_output_tokens: int
    ) -> str:
        if self._raw_caller is not None:
            return self._raw_caller(model_name, system_prompt, user_prompt, max_output_tokens)
        from google.genai import types

        client = self._ensure_sdk_client()
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            max_output_tokens=max_output_tokens,
        )
        response = client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=config,
        )
        return getattr(response, "text", "") or ""

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        max_output_tokens: int = 1200,
    ) -> dict[str, Any]:
        requested_model = (model or self.default_model).strip()
        candidates = self._build_candidate_models(requested_model)
        candidate_idx = 0
        target_model = candidates[candidate_idx]
        model_failures = 0
        json_retry_used = False
        attempt = 0
        max_total_attempts = max(self.max_retries, len(candidates) * 2)
        last_exc: Exception | None = None

        while attempt < max_total_attempts:
            self._wait_rate_limit_slot()
            t0 = self._clock()
            try:
                text = self._invoke_model(target_model, system_prompt, user_prompt, max_output_tokens)
                elapsed = self._clock() - t0
                self.last_used_model = target_model
                self.logger.info(
                    "Gemini call ok model=%s attempt=%d elapsed=%.2fs",
                    target_model,
                    attempt + 1,
                    elapsed,
                )
                return extract_json_object(text)
            except (json.JSONDecodeError, ValueError) as exc:
                last_exc = exc
                self.logger.warning(
                    "Malformed JSON from model=%s attempt=%d: %s",
                    target_model,
                    attempt + 1,
                    exc,
                )
                if not json_retry_used and attempt + 1 < max_total_attempts:
                    json_retry_used = True
                    user_prompt = user_prompt + "\n\n【重要】必ず有効なJSONオブジェクトのみを出力してください。"
                    attempt += 1
                    continue
                raise
            except Exception as exc:
                last_exc = exc
                has_next_model = candidate_idx + 1 < len(candidates)

                # 404 / model unavailable -> immediate fallback with 0 sleep
                if _is_model_unavailable_error(exc) and has_next_model:
                    next_model = candidates[candidate_idx + 1]
                    self.logger.warning(
                        "Model %s unavailable (%s); falling back immediately to %s",
                        target_model,
                        exc,
                        next_model,
                    )
                    candidate_idx += 1
                    target_model = next_model
                    model_failures = 0
                    attempt += 1
                    continue

                # Daily quota (RPD) exhaustion -> immediate fallback with 0 sleep, or fast fail
                if _is_rate_limit_error(exc) and _is_daily_quota_error(exc):
                    if has_next_model:
                        next_model = candidates[candidate_idx + 1]
                        self.logger.warning(
                            "Daily quota exhausted on model=%s (%s); switching immediately to %s",
                            target_model,
                            exc,
                            next_model,
                        )
                        candidate_idx += 1
                        target_model = next_model
                        model_failures = 0
                        attempt += 1
                        continue
                    self.logger.error(
                        "Daily quota exhausted on all candidate models (last=%s): %s",
                        target_model,
                        exc,
                    )
                    raise GeminiRateLimitError(
                        f"Gemini daily rate limit exceeded across all models ({', '.join(candidates)}): {exc}"
                    ) from exc

                # 503/transient or RPM 429 -> backoff retry, switching model after fallback_switch_after failures
                if (_is_rate_limit_error(exc) or _is_transient_error(exc)) and attempt + 1 < self.max_retries:
                    model_failures += 1
                    retry_after = _extract_retry_after(exc)
                    exp_delay = self.backoff_base_sec * (2**attempt)
                    jitter = random.uniform(0.0, 1.5) if self._sleep is time.sleep else 0.0
                    delay = retry_after if retry_after is not None else exp_delay + jitter

                    if model_failures >= self.fallback_switch_after and has_next_model:
                        next_model = candidates[candidate_idx + 1]
                        self.logger.warning(
                            "Model %s hit %d consecutive errors (%s); switching to fallback %s after %.2fs",
                            target_model,
                            model_failures,
                            exc,
                            next_model,
                            delay,
                        )
                        candidate_idx += 1
                        target_model = next_model
                        model_failures = 0
                    else:
                        self.logger.warning(
                            "Retrying model=%s attempt=%d/%d after %.2fs due to: %s",
                            target_model,
                            attempt + 1,
                            self.max_retries,
                            delay,
                            exc,
                        )
                    self._sleep(delay)
                    attempt += 1
                    continue

                # If retries reached max_retries but another model still exists for transient/429 errors, try it
                if (_is_rate_limit_error(exc) or _is_transient_error(exc)) and has_next_model:
                    model_failures += 1
                    if model_failures >= self.fallback_switch_after:
                        next_model = candidates[candidate_idx + 1]
                        self.logger.warning(
                            "Switching from exhausted model=%s to fallback %s: %s",
                            target_model,
                            next_model,
                            exc,
                        )
                        candidate_idx += 1
                        target_model = next_model
                        model_failures = 0
                        attempt += 1
                        continue

                self.logger.error(
                    "Gemini call failed model=%s attempt=%d: %s",
                    target_model,
                    attempt + 1,
                    exc,
                )
                if _is_rate_limit_error(exc):
                    raise GeminiRateLimitError(
                        f"Gemini rate limit exceeded for model={target_model}: {exc}"
                    ) from exc
                raise

        if last_exc is not None and _is_rate_limit_error(last_exc):
            raise GeminiRateLimitError(
                f"Gemini rate limit exceeded for model={target_model}: {last_exc}"
            ) from last_exc
        raise RuntimeError(f"Gemini call exhausted retries for model={target_model}")


class MockGeminiClient(BaseGeminiClient):
    """Deterministic data-driven mock client for tests and offline demo runs."""

    def __init__(self, default_model: str = "mock-gemini-flash") -> None:
        self.default_model = default_model
        self.call_history: list[dict[str, Any]] = []

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        max_output_tokens: int = 1200,
    ) -> dict[str, Any]:
        used_model = model or self.default_model
        self.call_history.append(
            {"model": used_model, "system_prompt": system_prompt, "user_prompt": user_prompt}
        )

        # Dispatch based on role marker in system_prompt
        if "[ROLE:CHAIR]" in system_prompt:
            return self._mock_chair(user_prompt)
        if "[ROLE:WIN5]" in system_prompt:
            return self._mock_win5(user_prompt)
        if "[ROLE:REFLECTION]" in system_prompt:
            return self._mock_reflection(user_prompt)
        if "[ROLE:CONSOLIDATE]" in system_prompt:
            return self._mock_consolidate(user_prompt)
        return self._mock_specialist(system_prompt, user_prompt, used_model)

    def _extract_horses(self, user_prompt: str) -> list[dict[str, Any]]:
        """Extract horse entries from JSON embedded in the prompt."""
        match = re.search(r"```json\s*(\{.*?\})\s*```", user_prompt, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(1))
                if isinstance(data, dict) and isinstance(data.get("horses"), list):
                    return data["horses"]
            except json.JSONDecodeError:
                pass
        # Fallback: parse horse numbers from lines like "1番 馬名"
        horses = []
        for m in re.finditer(r"(\d{1,2})番\s*([^\s(,（]+)", user_prompt):
            horses.append({"horse_no": int(m.group(1)), "horse_name": m.group(2), "win_odds": 5.0 + int(m.group(1))})
        return horses or [{"horse_no": i, "horse_name": f"サンプル馬{i}", "win_odds": 3.0 * i} for i in range(1, 9)]

    def _extract_agent_id(self, system_prompt: str) -> str:
        m = re.search(r"\[AGENT:([a-z_]+)\]", system_prompt)
        return m.group(1) if m else "specialist"

    def _mock_specialist(self, system_prompt: str, user_prompt: str, model: str) -> dict[str, Any]:
        agent_id = self._extract_agent_id(system_prompt)
        horses = self._extract_horses(user_prompt)

        # Deterministic varied ranking per specialist role
        role_offsets = {
            "track_weather": 0,
            "form_time": 1,
            "pedigree": 2,
            "pace_flow": 3,
            "jockey_trainer": 1,
            "course_draw": 0,
            "training_body": 2,
            "odds_ev": 4,
            "race_replay": 3,
        }
        offset = role_offsets.get(agent_id, 0)

        def score_horse(h: dict[str, Any]) -> float:
            odds = float(h.get("win_odds") or 10.0)
            base = max(45.0, 95.0 - odds * 1.4)
            hno = int(h.get("horse_no", 1))
            # Introduce deterministic diversity so specialists have realistic consensus & debate
            if agent_id == "odds_ev":
                ev_bonus = 18.0 if 6.0 <= odds <= 25.0 else (0.0 if odds < 6.0 else -5.0)
                return base + ev_bonus + ((hno + offset) % 5) * 1.8
            if agent_id == "race_replay":
                bonus = 10.0 if (hno % 3 == 1) else 0.0
                return base + bonus + ((hno * 3 + offset) % 7) * 1.5
            if agent_id == "form_time":
                return base + (12.0 if hno in (1, 2, 3, 5, 7, 9) else 4.0)
            return base + ((hno * 7 + offset * 3) % 9) * 1.6

        ranked = sorted(horses, key=score_horse, reverse=True)[:4]
        reasons_map = {
            "track_weather": "当日の馬場状態と内外バイアスに最も合致する脚質・走法",
            "form_time": "同条件の持ち時計と近走着順推移が上位で安定感抜群",
            "pedigree": "父・母父のコース適性と距離適性が舞台設定と高相性",
            "pace_flow": "想定ペースで最もロスなく脚を伸ばせるポジション取りが可能",
            "jockey_trainer": "コース得意騎手とのコンビで勝負気配が濃厚",
            "course_draw": "枠順の利を活かしてコーナーで距離ロスを抑えられる配置",
            "training_body": "最終追い切りの伸びが抜群で馬体も理想的な仕上がり",
            "odds_ev": "単勝オッズに対して推定好走率が高く期待値十分",
            "race_replay": "前走はラップに逆らう強い差し足で不利もあり着順以上の評価",
        }
        top_picks = []
        for idx, h in enumerate(ranked):
            top_picks.append(
                {
                    "horse_no": int(h["horse_no"]),
                    "horse_name": h.get("horse_name", ""),
                    "score": max(62, 92 - idx * 6),
                    "reason": reasons_map.get(agent_id, "データ総合評価で上位"),
                }
            )
        insights = {
            "track_weather": "含水率とクッション値から内〜中目の先行勢がやや有利な馬場想定。",
            "form_time": "上位人気勢の持ち時計は拮抗しており、近走のクラス実績差が明暗を分ける。",
            "pedigree": "パワーと持続力を兼ね備えた配合馬が直線の坂で粘りを発揮しやすい。",
            "pace_flow": "先行意欲のある馬が複数おり平均〜やや速めのペース。好位差しが理想。",
            "jockey_trainer": "有力厩舎の勝負仕上げとコース実績上位騎手の起用が目立つ。",
            "course_draw": "ロスなく立ち回れる内〜中枠が優勢。外枠は発馬後の位置取りが鍵。",
            "training_body": "好調教組と平行線組の差がはっきりしており、動きの軽い馬を重視。",
            "odds_ev": "1番人気がやや過剰人気気味で、中穴クラスの連下・単勝に妙味あり。",
            "race_replay": "前走でハイペースを先行して粘った馬と、直線で詰まり脚を余した馬に注目。",
        }
        conf = 68 + (offset * 3)
        return {
            "top_picks": top_picks,
            "key_insight": insights.get(agent_id, "各ファクターから総合的に上位馬を選定。"),
            "risk_flags": ["発馬遅れによる位置取り悪化リスク", "馬場変化時の展開ズレ"],
            "confidence": min(88, conf),
            "model_used": model,
        }

    def _mock_chair(self, user_prompt: str) -> dict[str, Any]:
        # Extract race_no and horses from embedded JSON
        match = re.search(r"```json\s*(\{.*?\})\s*```", user_prompt, re.DOTALL)
        race_no = 11
        horses: list[dict[str, Any]] = []
        if match:
            try:
                payload = json.loads(match.group(1))
                race_no = int(payload.get("race", {}).get("race_no", 11))
                horses = payload.get("horses", [])
                reports = payload.get("specialist_reports", [])
                # Tally weighted mentions
                scores: dict[int, float] = {}
                for rep in reports:
                    for rank, pick in enumerate(rep.get("top_picks", [])):
                        hno = int(pick["horse_no"])
                        scores[hno] = scores.get(hno, 0.0) + float(pick.get("score", 70)) * (1.0 - rank * 0.12)
                if scores:
                    horses_by_no = {int(h["horse_no"]): h for h in horses}
                    ordered_nos = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
                    horses = [horses_by_no[no] for no in ordered_nos if no in horses_by_no]
            except json.JSONDecodeError:
                pass

        if not horses:
            horses = [{"horse_no": i, "horse_name": f"サンプル馬{i}", "win_odds": 3.0 + i * 2} for i in range(1, 6)]

        # Make 10R skip in mock mode when >= 5 horses so BUY/SKIP mix is visible
        is_skip = (race_no == 10 and "京都" in user_prompt) or (race_no == 9 and "阪神" in user_prompt)

        marks_keys = ["◎", "○", "▲", "△", "☆"]
        marks = {}
        for k, h in zip(marks_keys, horses[:5]):
            marks[k] = {"horse_no": int(h["horse_no"]), "horse_name": h.get("horse_name", "")}

        if is_skip:
            return {
                "decision": "SKIP",
                "confidence": 46,
                "marks": marks,
                "recommended_bets": [],
                "total_stake": 0,
                "summary": (
                    "専門AI間で本命候補の評価が大きく割れ、展開次第で波乱度が高い一戦。\n"
                    "人気馬と穴馬の期待値差が小さく、的中率30%・回収率120%の目標に対して優位性が不十分。\n"
                    "無理に手を出さず資金温存を優先し、今回は見送り（SKIP）と判断する。"
                ),
                "consensus_points": ["混戦模様で上位陣の能力差が小さい"],
                "conflict_points": ["馬場・展開派とオッズ期待値派で軸馬の評価が不一致"],
            }

        top_horses = horses[:5]
        top_nos = [int(h["horse_no"]) for h in top_horses]
        top1 = top_nos[0]
        opponents = top_nos[1:]

        bets: list[dict[str, Any]] = []

        # 【守り：ワイド 2点・計800円】 ◎から○・▲へ流す2点（オッズ差>=2.0なら500/300に傾斜）
        wide_opps = opponents[:2]
        if len(wide_opps) == 2:
            o2 = top_horses[1].get("win_odds")
            o3 = top_horses[2].get("win_odds")
            if o2 is not None and o3 is not None and float(o3) - float(o2) >= 2.0:
                wide_amounts = [500, 300]
            else:
                wide_amounts = [400, 400]
            wide_labels = ["対抗○との厚めワイドで基礎回収を確保", "単穴▲とのワイドで中穴決着もカバー"]
            for opp, amt, label in zip(wide_opps, wide_amounts, wide_labels):
                pair = sorted([top1, opp])
                bets.append(
                    {
                        "bet_type": "ワイド",
                        "horses": pair,
                        "combination": f"{pair[0]}-{pair[1]}",
                        "amount": amt,
                        "rationale": label,
                    }
                )
        elif len(wide_opps) == 1:
            pair = sorted([top1, wide_opps[0]])
            bets.append(
                {
                    "bet_type": "ワイド",
                    "horses": pair,
                    "combination": f"{pair[0]}-{pair[1]}",
                    "amount": 800,
                    "rationale": "対抗○との厚めワイドで基礎回収を確保",
                }
            )

        # 【本線：馬連 3点・計600円】 ◎から○・▲・△への軸流し3点（各200円）
        uma_opps = opponents[:3]
        uma_marks = ["○", "▲", "△"]
        for opp, m in zip(uma_opps, uma_marks):
            pair = sorted([top1, opp])
            bets.append(
                {
                    "bet_type": "馬連",
                    "horses": pair,
                    "combination": f"{pair[0]}-{pair[1]}",
                    "amount": 200,
                    "rationale": f"本線馬連流し（◎-{m}）で回収力と安定感を両立",
                }
            )

        # 【高配当狙い：3連複 6点・計600円】 ◎1頭軸→○・▲・△・☆流し6点（各100円）
        mark_by_no = {no: sym for no, sym in zip(top_nos, ["◎", "○", "▲", "△", "☆"])}
        for a, b in combinations(opponents[:4], 2):
            tri = sorted([top1, a, b])
            bets.append(
                {
                    "bet_type": "3連複",
                    "horses": tri,
                    "combination": "-".join(str(x) for x in tri),
                    "amount": 100,
                    "rationale": f"◎1頭軸3連複流し（相手{mark_by_no.get(a, '')}・{mark_by_no.get(b, '')}）で高配当をカバー",
                }
            )

        total_stake = sum(b["amount"] for b in bets)
        return {
            "decision": "BUY",
            "confidence": 74 if race_no != 11 else 81,
            "marks": marks,
            "recommended_bets": bets,
            "total_stake": total_stake,
            "summary": (
                f"過去成績・馬場・展開の各AIが◎{top1}番を高評価で一致。\n"
                f"印をつけた上位5頭（◎○▲△☆）を活かし、単勝や1点買いを廃して3層流し構成を採用。\n"
                "守り＝ワイド2点（計800円）、本線＝馬連軸流し3点（計600円）、"
                "高配当狙い＝3連複1頭軸流し6点（計600円）の計11点・2,000円で購入（BUY）する。"
            ),
            "consensus_points": [
                f"◎{top1}番が複数の専門領域で上位評価",
                f"○{opponents[0] if opponents else top1}番の安定感に対する高評価が一致",
            ],
            "conflict_points": [
                "ハイペース想定派と平均ペース想定派で差し馬の重みに若干の差あり"
            ],
        }

    def _mock_win5(self, user_prompt: str) -> dict[str, Any]:
        match = re.search(r"```json\s*(\{.*?\})\s*```", user_prompt, re.DOTALL)
        legs_meta: list[dict[str, Any]] = []
        if match:
            try:
                data = json.loads(match.group(1))
                legs_meta = data.get("legs", [])
            except json.JSONDecodeError:
                pass

        def build_plan(plan_id: str, name: str, label: str, concept: str, counts: list[int]) -> dict[str, Any]:
            legs = []
            for idx, leg in enumerate(legs_meta):
                take = counts[idx] if idx < len(counts) else 1
                candidates = leg.get("candidates", [])[:take]
                if not candidates:
                    candidates = [{"horse_no": 1, "horse_name": "サンプル馬1"}]
                legs.append(
                    {
                        "leg_no": idx + 1,
                        "race_id": leg.get("race_id", ""),
                        "horses": [
                            {"horse_no": int(c["horse_no"]), "horse_name": c.get("horse_name", "")}
                            for c in candidates
                        ],
                    }
                )
            return {
                "plan_id": plan_id,
                "name": name,
                "strategy_label": label,
                "concept": concept,
                "legs": legs,
            }

        fixed_idx = (
            max(range(len(legs_meta)), key=lambda i: (int(legs_meta[i].get("confidence", 0)), -i))
            if legs_meta
            else 0
        )
        select16_counts = [1 if i == fixed_idx else 2 for i in range(5)]

        return {
            "plans": [
                build_plan(
                    "compact",
                    "少点数プラン",
                    "本命・絞り込み",
                    "自信度の高い2鞍を1頭固定し、混戦3鞍を2頭に絞って低投資で的中を狙う堅実プラン。",
                    [1, 2, 1, 2, 2],
                ),
                build_plan(
                    "select16",
                    "厳選16点プラン",
                    "コスパ重視",
                    "最も自信度の高い1鞍を1頭固定し、残り4鞍を2頭ずつカバーする実戦・コスパ重視プラン。",
                    select16_counts,
                ),
                build_plan(
                    "standard",
                    "標準プラン",
                    "バランス重視",
                    "軸信頼度の高いレースを1〜2頭、難解レースを2〜3頭でカバーする王道配分。",
                    [2, 2, 2, 2, 2],
                ),
                build_plan(
                    "wide",
                    "広めプラン",
                    "穴狙い・波乱対応",
                    "オッズ期待値AI・映像再現AIが推す伏兵まで幅広く網羅し、高配当決着を取り切る攻めプラン。",
                    [2, 3, 2, 2, 3],
                ),
            ]
        }

    def _mock_reflection(self, user_prompt: str) -> dict[str, Any]:
        is_hit = '"is_hit": true' in user_prompt.lower()
        if is_hit:
            return {
                "reflection_summary": "複数の専門AIが一致して高評価した馬が期待通りに好走。馬場バイアスと展開読みが機能した。",
                "lesson": "馬場天候AIと展開ペースAIの合意度が高いレースは単勝・馬連の本線配分を厚めにする。",
                "venue_pattern": "良馬場時は好位〜中団からロスなく立ち回れる内〜中枠が優勢。",
                "key_factor": "track_and_pace_consensus",
            }
        return {
            "reflection_summary": "想定よりペースが緩み前残りの展開となったことで、差し馬寄りの評価が裏目に出た。",
            "lesson": "逃げ馬が手薄なメンバー構成では、映像再現AIの前走不利評価より展開ペースAIの先行利を優先する。",
            "venue_pattern": "スロー想定日は前半の位置取りと上がり最速候補の取捨を厳格化する。",
            "key_factor": "pace_mismatch",
        }

    def _mock_consolidate(self, user_prompt: str) -> dict[str, Any]:
        return {
            "consolidated_lessons": [
                "専門AI間の本命一致度が低い混戦レースは積極的にSKIPし資金を守る。",
                "馬場・天候AIと展開・ペースAIの合意が高い条件を優先して軸馬を選定する。",
                "単一レースの偶発的な高配当に過度に適応せず、回収率120%基準の資金配分を維持する。",
            ]
        }
