"""Tests for Gemini API rate limiting, 429 exponential backoff, and scraper polite spacing."""

from __future__ import annotations

import pytest

from src.gemini_client import GeminiClient, extract_json_object
from src.scraper import PoliteHttpClient


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, sec: float) -> None:
        self.sleeps.append(sec)
        self.t += sec


class FakeResponse:
    def __init__(self, text: str, status_code: int = 200, headers: dict | None = None) -> None:
        self.content = text.encode("utf-8")
        self.encoding = "utf-8"
        self.status_code = status_code
        self.headers = headers or {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeSession:
    def __init__(self, responses: list[FakeResponse]) -> None:
        self.headers: dict[str, str] = {}
        self._responses = list(responses)
        self.calls: list[str] = []

    def get(self, url: str, timeout: int = 20) -> FakeResponse:
        self.calls.append(url)
        return self._responses.pop(0)


def test_gemini_enforces_min_interval() -> None:
    clock = FakeClock()
    client = GeminiClient(
        api_key="dummy",
        min_interval_sec=4.5,
        clock_fn=clock.now,
        sleep_fn=clock.sleep,
        raw_caller=lambda m, s, u, t: '{"ok": true}',
    )
    client.generate_json("sys", "u1")
    client.generate_json("sys", "u2")
    client.generate_json("sys", "u3")
    assert len(clock.sleeps) == 2
    assert all(s == pytest.approx(4.5) for s in clock.sleeps)


def test_gemini_retries_429_with_exponential_backoff() -> None:
    clock = FakeClock()
    attempts = {"n": 0}

    def caller(model: str, sys_p: str, usr_p: str, tok: int) -> str:
        attempts["n"] += 1
        if attempts["n"] <= 2:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return '{"ok": true, "attempts": 3}'

    client = GeminiClient(
        api_key="dummy",
        min_interval_sec=0.0,
        backoff_base_sec=5.0,
        max_retries=4,
        clock_fn=clock.now,
        sleep_fn=clock.sleep,
        raw_caller=caller,
    )
    out = client.generate_json("sys", "usr")
    assert out == {"ok": True, "attempts": 3}
    assert clock.sleeps == [5.0, 10.0]


def test_gemini_honors_retry_after_header() -> None:
    clock = FakeClock()
    attempts = {"n": 0}

    class RateLimitErr(Exception):
        code = 429

        def __init__(self) -> None:
            super().__init__("429 Too Many Requests")
            self.response = type("R", (), {"headers": {"Retry-After": "12"}})()

    def caller(model: str, sys_p: str, usr_p: str, tok: int) -> str:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RateLimitErr()
        return '{"recovered": true}'

    client = GeminiClient(
        api_key="dummy",
        min_interval_sec=0.0,
        backoff_base_sec=2.0,
        max_retries=3,
        clock_fn=clock.now,
        sleep_fn=clock.sleep,
        raw_caller=caller,
    )
    out = client.generate_json("sys", "usr")
    assert out["recovered"] is True
    assert clock.sleeps == [12.0]


def test_gemini_model_fallback_on_404() -> None:
    clock = FakeClock()
    called_models: list[str] = []

    def caller(model: str, sys_p: str, usr_p: str, tok: int) -> str:
        called_models.append(model)
        if model == "chair-missing":
            raise RuntimeError("404 NOT_FOUND model chair-missing")
        return '{"fallback": true}'

    client = GeminiClient(
        api_key="dummy",
        default_model="gemini-3.5-flash-lite",
        min_interval_sec=0.0,
        clock_fn=clock.now,
        sleep_fn=clock.sleep,
        raw_caller=caller,
    )
    out = client.generate_json("sys", "usr", model="chair-missing")
    assert out["fallback"] is True
    assert called_models == ["chair-missing", "gemini-3.5-flash-lite"]


def test_extract_json_handles_fences() -> None:
    raw = "```json\n{\"decision\": \"BUY\", \"confidence\": 75}\n```"
    assert extract_json_object(raw) == {"decision": "BUY", "confidence": 75}


def test_scraper_rejects_interval_below_3_seconds() -> None:
    with pytest.raises(ValueError, match=">= 3.0"):
        PoliteHttpClient(min_interval_sec=1.5)


def test_scraper_sleeps_at_least_3_seconds_between_requests() -> None:
    clock = FakeClock()
    session = FakeSession([FakeResponse("<html>a</html>"), FakeResponse("<html>b</html>")])
    http = PoliteHttpClient(
        min_interval_sec=3.2,
        clock_fn=clock.now,
        sleep_fn=clock.sleep,
        session=session,
    )
    assert "a" in http.get_html("https://example.com/1")
    assert "b" in http.get_html("https://example.com/2")
    assert len(clock.sleeps) == 1
    assert clock.sleeps[0] == pytest.approx(3.2)


def test_gemini_fallback_on_503_unavailable() -> None:
    clock = FakeClock()
    called_models: list[str] = []

    def caller(model: str, sys_p: str, usr_p: str, tok: int) -> str:
        called_models.append(model)
        if model == "gemini-3.8-flash":
            raise RuntimeError("503 UNAVAILABLE: service overloaded")
        return '{"ok": true, "via": "fallback"}'

    client = GeminiClient(
        api_key="dummy",
        default_model="gemini-3.5-flash-lite",
        fallback_models=("gemini-3.5-flash-lite", "gemini-3.6-flash"),
        fallback_switch_after=2,
        min_interval_sec=0.0,
        backoff_base_sec=3.0,
        max_retries=5,
        clock_fn=clock.now,
        sleep_fn=clock.sleep,
        raw_caller=caller,
    )
    out = client.generate_json("sys", "usr", model="gemini-3.8-flash")
    assert out == {"ok": True, "via": "fallback"}
    assert called_models == ["gemini-3.8-flash", "gemini-3.8-flash", "gemini-3.5-flash-lite"]
    assert client.last_used_model == "gemini-3.5-flash-lite"


def test_gemini_immediate_fallback_on_daily_rpd_429() -> None:
    clock = FakeClock()
    called_models: list[str] = []

    def caller(model: str, sys_p: str, usr_p: str, tok: int) -> str:
        called_models.append(model)
        if model == "gemini-3.8-flash":
            raise RuntimeError("429 RESOURCE_EXHAUSTED: GenerateRequestsPerModelPerDay quota exceeded")
        return '{"ok": true, "via": "lite"}'

    client = GeminiClient(
        api_key="dummy",
        default_model="gemini-3.5-flash-lite",
        fallback_models=("gemini-3.5-flash-lite", "gemini-3.6-flash"),
        min_interval_sec=0.0,
        backoff_base_sec=8.0,
        clock_fn=clock.now,
        sleep_fn=clock.sleep,
        raw_caller=caller,
    )
    out = client.generate_json("sys", "usr", model="gemini-3.8-flash")
    assert out == {"ok": True, "via": "lite"}
    assert called_models == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
    assert clock.sleeps == []


def test_gemini_raises_rate_limit_error_when_all_models_exhausted_daily() -> None:
    from src.gemini_client import GeminiRateLimitError

    clock = FakeClock()
    called_models: list[str] = []

    def caller(model: str, sys_p: str, usr_p: str, tok: int) -> str:
        called_models.append(model)
        raise RuntimeError("429 RESOURCE_EXHAUSTED: PerDay limit exceeded")

    client = GeminiClient(
        api_key="dummy",
        default_model="gemini-3.5-flash-lite",
        fallback_models=("gemini-3.5-flash-lite", "gemini-3.6-flash"),
        min_interval_sec=0.0,
        backoff_base_sec=8.0,
        clock_fn=clock.now,
        sleep_fn=clock.sleep,
        raw_caller=caller,
    )
    with pytest.raises(GeminiRateLimitError, match="daily rate limit"):
        client.generate_json("sys", "usr", model="gemini-3.8-flash")
    assert called_models == ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.6-flash"]
    assert clock.sleeps == []
