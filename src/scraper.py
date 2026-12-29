"""Polite JRA / netkeiba scraper with strict >=3s request spacing and error logging."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

import requests
from bs4 import BeautifulSoup

from src.config import (
    ALLOWED_BET_TYPES,
    JRA_VENUE_CODES,
    LOGS_DIR,
    SCRAPER_MIN_INTERVAL_SEC,
    SCRAPER_TIMEOUT_SEC,
    SCRAPER_USER_AGENT,
    TARGET_RACE_NUMBERS,
)
from src.models import HorseEntry, PastRun, RaceInfo, RaceResult, TrackCondition, Win5Result

_JRA_VENUE_LIST: tuple[str, ...] = tuple(JRA_VENUE_CODES.values())


def _extract_horse_id(href: str) -> str:
    """Extract 10-digit netkeiba horse_id from /horse/{id}/ link."""
    if not href:
        return ""
    m = re.search(r"/horse/(?:ped/)?(\d{8,12})", href)
    return m.group(1) if m else ""


def classify_running_style(past_runs: list[PastRun]) -> str:
    """Classify running style (逃げ/先行/差し/追込) from up to 4 recent passing orders."""
    raw_positions: list[int] = []
    rel_positions: list[float] = []

    for run in past_runs[:4]:
        po = (run.passing_order or "").strip()
        if not po:
            continue
        nums = [int(x) for x in re.findall(r"\d+", po)]
        if not nums:
            continue
        first_pos = nums[0]
        runners = run.runners if (run.runners and run.runners > 0) else 14
        raw_positions.append(first_pos)
        rel_positions.append(first_pos / runners)

    if not raw_positions:
        return ""

    avg_raw = sum(raw_positions) / len(raw_positions)
    avg_rel = sum(rel_positions) / len(rel_positions)
    if avg_raw <= 1.6:
        return "逃げ"
    if avg_rel <= 0.35 or avg_raw <= 4.5:
        return "先行"
    if avg_rel <= 0.72 or avg_raw <= 10.0:
        return "差し"
    return "追込"


def _setup_scraper_logger() -> logging.Logger:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("10ai.scraper")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fh = logging.FileHandler(LOGS_DIR / "scraper.log", encoding="utf-8")
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.propagate = False
    return logger


def _decode_html(content: bytes, declared_encoding: str | None = None) -> str:
    """Decode netkeiba HTML reliably (UTF-8 / EUC-JP / CP932)."""
    candidates = []
    head = content[:2048].decode("ascii", errors="ignore").lower()
    if "euc-jp" in head:
        candidates.append("euc_jp")
    elif "shift_jis" in head or "cp932" in head:
        candidates.append("cp932")
    elif "utf-8" in head:
        candidates.append("utf-8")

    if declared_encoding and declared_encoding.lower() not in ("iso-8859-1", "latin-1"):
        candidates.append(declared_encoding)
    candidates.extend(["utf-8", "euc_jp", "cp932"])

    for enc in candidates:
        try:
            return content.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return content.decode("utf-8", errors="replace")


def _parse_int(text: str, default: int | None = None) -> int | None:
    cleaned = re.sub(r"[^\d\-]", "", text.replace(",", ""))
    if not cleaned or cleaned == "-":
        return default
    try:
        return int(cleaned)
    except ValueError:
        return default


def _parse_float(text: str, default: float | None = None) -> float | None:
    m = re.search(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    if not m:
        return default
    try:
        return float(m.group(0))
    except ValueError:
        return default


class PoliteHttpClient:
    """HTTP client enforcing >= 3.0s spacing between requests."""

    def __init__(
        self,
        min_interval_sec: float = SCRAPER_MIN_INTERVAL_SEC,
        timeout_sec: int = SCRAPER_TIMEOUT_SEC,
        user_agent: str = SCRAPER_USER_AGENT,
        max_retries: int = 3,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        session: requests.Session | None = None,
        allow_fast_for_test: bool = False,
    ) -> None:
        if not allow_fast_for_test and min_interval_sec < 3.0:
            raise ValueError("min_interval_sec must be >= 3.0 seconds for polite scraping.")
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self._clock = clock_fn
        self._sleep = sleep_fn
        self._last_request_at: float | None = None
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": user_agent, "Accept-Language": "ja,en;q=0.8"})
        self.logger = _setup_scraper_logger()

    def _wait_turn(self) -> None:
        if self._last_request_at is not None and self.min_interval_sec > 0:
            elapsed = self._clock() - self._last_request_at
            remaining = self.min_interval_sec - elapsed
            if remaining > 0:
                self._sleep(remaining)
        self._last_request_at = self._clock()

    def get_html(self, url: str) -> str:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            self._wait_turn()
            try:
                resp = self.session.get(url, timeout=self.timeout_sec)
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise requests.HTTPError(f"HTTP {resp.status_code} for {url}", response=resp)
                resp.raise_for_status()
                return _decode_html(resp.content, resp.encoding)
            except Exception as exc:
                last_exc = exc
                self.logger.warning(
                    "HTTP fetch failed (attempt %d/%d) url=%s err=%s",
                    attempt + 1,
                    self.max_retries,
                    url,
                    exc,
                )
                if attempt + 1 < self.max_retries:
                    self._sleep(3.0 * (2**attempt))
        self.logger.error("HTTP fetch permanently failed url=%s err=%s", url, last_exc)
        raise RuntimeError(f"Failed to fetch {url}: {last_exc}") from last_exc


class NetkeibaScraper:
    """Scraper for JRA race cards, WIN5 targets, results, and payouts on netkeiba."""

    BASE_URL = "https://race.netkeiba.com"

    def __init__(self, http_client: PoliteHttpClient | None = None) -> None:
        self.http = http_client or PoliteHttpClient()
        self.logger = _setup_scraper_logger()

    @staticmethod
    def _extract_race_id(href: str) -> str | None:
        if "race_id=" in href:
            qs = parse_qs(urlparse(href).query)
            vals = qs.get("race_id")
            if vals and re.fullmatch(r"\d{12}", vals[0]):
                return vals[0]
        m = re.search(r"(\d{12})", href)
        return m.group(1) if m else None

    def fetch_race_list(self, race_date: str, only_target_races: bool = True) -> list[dict[str, Any]]:
        """Fetch JRA race list for YYYYMMDD."""
        url = f"{self.BASE_URL}/top/race_list_sub.html?kaisai_date={race_date}"
        html = self.http.get_html(url)
        soup = BeautifulSoup(html, "lxml")

        seen: set[str] = set()
        races: list[dict[str, Any]] = []
        for link in soup.select("a[href*='race_id=']"):
            race_id = self._extract_race_id(link.get("href", ""))
            if not race_id or race_id in seen:
                continue
            venue_code = race_id[4:6]
            if venue_code not in JRA_VENUE_CODES:
                continue
            race_no = int(race_id[10:12])
            if only_target_races and race_no not in TARGET_RACE_NUMBERS:
                continue
            seen.add(race_id)
            title_el = link.select_one(".ItemTitle") or link
            races.append(
                {
                    "race_id": race_id,
                    "race_date": race_date,
                    "venue": JRA_VENUE_CODES[venue_code],
                    "venue_code": venue_code,
                    "race_no": race_no,
                    "race_name": title_el.get_text(" ", strip=True),
                }
            )
        races.sort(key=lambda r: (r["venue_code"], r["race_no"]))
        self.logger.info("Found %d races for %s", len(races), race_date)
        return races

    def fetch_win5_races(self, race_date: str) -> list[str]:
        """Fetch the 5 WIN5 target race_ids if available for race_date."""
        url = f"{self.BASE_URL}/top/win5.html"
        try:
            html = self.http.get_html(url)
        except Exception as exc:
            self.logger.warning("WIN5 page fetch failed: %s", exc)
            return []

        soup = BeautifulSoup(html, "lxml")
        page_text = soup.get_text(" ", strip=True)
        # Verify date matches YYYY年M月D日 if date text appears
        y, m, d = int(race_date[:4]), int(race_date[4:6]), int(race_date[6:8])
        date_pat = f"{y}年{m}月{d}日"
        alt_pat = f"{m}月{d}日"
        if "年" in page_text and date_pat not in page_text and alt_pat not in page_text:
            self.logger.info("WIN5 page does not match %s; skipping WIN5 targets", race_date)
            return []

        race_ids: list[str] = []
        for link in soup.select("a[href*='race_id=']"):
            rid = self._extract_race_id(link.get("href", ""))
            if rid and rid not in race_ids and rid[4:6] in JRA_VENUE_CODES:
                race_ids.append(rid)
            if len(race_ids) == 5:
                break
        return race_ids if len(race_ids) == 5 else []

    def fetch_race_card(
        self,
        race_id: str,
        race_date: str,
        is_win5: bool = False,
        win5_leg: int | None = None,
    ) -> RaceInfo:
        """Fetch race card (shutuba) and enrich with past runs (shutuba_past)."""
        url = f"{self.BASE_URL}/race/shutuba.html?race_id={race_id}"
        html = self.http.get_html(url)
        soup = BeautifulSoup(html, "lxml")

        venue_code = race_id[4:6]
        venue = JRA_VENUE_CODES.get(venue_code, "不明")
        race_no = int(race_id[10:12])

        name_el = soup.select_one(".RaceName")
        race_name = name_el.get_text(" ", strip=True) if name_el else f"{venue}{race_no}R"
        data01 = soup.select_one(".RaceData01")
        data01_text = data01.get_text(" ", strip=True) if data01 else ""
        data02 = soup.select_one(".RaceData02")
        data02_text = data02.get_text(" ", strip=True) if data02 else ""

        surface = "芝"
        if "ダ" in data01_text:
            surface = "ダート"
        elif "障" in data01_text:
            surface = "障害"

        dist_match = re.search(r"(\d{3,4})\s*m", data01_text)
        distance = int(dist_match.group(1)) if dist_match else 1600

        direction = "右"
        if "左" in data01_text:
            direction = "左"
        elif "直" in data01_text:
            direction = "直線"

        time_match = re.search(r"(\d{1,2}:\d{2})\s*発走", data01_text)
        post_time = time_match.group(1) if time_match else ""

        weather_match = re.search(r"天候\s*:\s*([^\s/]+)", data01_text)
        weather = weather_match.group(1) if weather_match else "晴"

        cond_match = re.search(r"馬場\s*:\s*([^\s/]+)", data01_text)
        condition = cond_match.group(1) if cond_match else "良"

        # Header-aware column index for 斤量 (prevents grabbing checkbox or sex/age td.Txt_C)
        kinryo_col_idx: int | None = None
        for header_tr in soup.select("table.Shutuba_Table tr"):
            ths = header_tr.select("th")
            if ths:
                for idx, th in enumerate(ths):
                    if "斤量" in th.get_text(strip=True):
                        kinryo_col_idx = idx
                        break
                if kinryo_col_idx is not None:
                    break

        horses: list[HorseEntry] = []
        for row in soup.select("tr.HorseList"):
            hno_el = row.select_one("td[class^='Umaban']")
            name_cell = row.select_one(".HorseName a, .HorseName")
            if not hno_el or not name_cell:
                continue
            horse_no = _parse_int(hno_el.get_text(strip=True))
            if horse_no is None:
                continue
            horse_link = row.select_one(".HorseName a[href*='/horse/']")
            horse_id = _extract_horse_id(horse_link.get("href", "")) if horse_link else ""
            frame_el = row.select_one("td[class^='Waku']")
            frame_no = _parse_int(frame_el.get_text(strip=True), 1) or 1
            barei_el = row.select_one(".Barei")

            # Accurate 斤量 lookup: header column index first, then validated td.Txt_C scan
            weight_carried = 55.0
            row_tds = row.select("td")
            kinryo_found = False
            if kinryo_col_idx is not None and kinryo_col_idx < len(row_tds):
                k_txt = row_tds[kinryo_col_idx].get_text(strip=True)
                if re.fullmatch(r"\d{2}(?:\.\d)?", k_txt):
                    val = float(k_txt)
                    if 48.0 <= val <= 65.0:
                        weight_carried = val
                        kinryo_found = True
            if not kinryo_found:
                for td in row.select("td.Txt_C"):
                    t_txt = td.get_text(strip=True)
                    if re.fullmatch(r"\d{2}(?:\.\d)?", t_txt):
                        val = float(t_txt)
                        if 48.0 <= val <= 65.0:
                            weight_carried = val
                            break

            jockey_el = row.select_one(".Jockey a, .Jockey")
            trainer_el = row.select_one(".Trainer a, .Trainer")
            weight_el = row.select_one(".Weight")
            odds_el = row.select_one(".Popular .Odds, span[id^='odds-']")
            pop_el = row.select_one(".Popular_Ninki, span[id^='ninki-']")

            horse_weight = None
            weight_diff = None
            if weight_el:
                wt_txt = weight_el.get_text(strip=True)
                wm = re.search(r"(\d{3})\s*\(([+\-]?\d+)\)", wt_txt)
                if wm:
                    horse_weight = int(wm.group(1))
                    weight_diff = int(wm.group(2))

            horses.append(
                HorseEntry(
                    horse_id=horse_id,
                    horse_no=horse_no,
                    frame_no=frame_no,
                    horse_name=name_cell.get_text(" ", strip=True),
                    sex_age=barei_el.get_text(strip=True) if barei_el else "",
                    weight_carried=weight_carried,
                    jockey=jockey_el.get_text(strip=True) if jockey_el else "",
                    trainer=trainer_el.get_text(strip=True) if trainer_el else "",
                    horse_weight=horse_weight,
                    weight_diff=weight_diff,
                    win_odds=_parse_float(odds_el.get_text(strip=True)) if odds_el else None,
                    popularity=_parse_int(pop_el.get_text(strip=True)) if pop_el else None,
                )
            )

        # Fetch public win odds JSON API if any horse is missing win_odds (shutuba loads odds via JS)
        if any(h.win_odds is None for h in horses):
            odds_map = self.fetch_jra_win_odds(race_id)
            if odds_map:
                for h in horses:
                    if h.horse_no in odds_map:
                        odds_val, pop_val = odds_map[h.horse_no]
                        if h.win_odds is None:
                            h.win_odds = odds_val
                        if h.popularity is None and pop_val is not None:
                            h.popularity = pop_val

        # Optional past-runs enrichment (best effort)
        try:
            past_map = self._fetch_past_runs_rich(race_id)
            for h in horses:
                if h.horse_no in past_map:
                    info = past_map[h.horse_no]
                    if info.get("past_runs"):
                        h.past_runs = info["past_runs"]
                    if not h.sire and info.get("sire"):
                        h.sire = info["sire"]
                    if not h.damsire and info.get("damsire"):
                        h.damsire = info["damsire"]
                    if h.win_odds is None and info.get("win_odds") is not None:
                        h.win_odds = info["win_odds"]
                    if h.popularity is None and info.get("popularity") is not None:
                        h.popularity = info["popularity"]
                    if not h.horse_id and info.get("horse_id"):
                        h.horse_id = info["horse_id"]
        except Exception as exc:
            self.logger.warning("Past runs enrichment skipped for %s: %s", race_id, exc)

        # Classify running style from past passing orders when empty
        for h in horses:
            if not h.running_style and h.past_runs:
                h.running_style = classify_running_style(h.past_runs)

        return RaceInfo(
            race_id=race_id,
            race_date=race_date,
            venue=venue,
            race_no=race_no,
            race_name=race_name,
            grade_class=data02_text[:60],
            surface=surface,
            distance=distance,
            direction=direction,
            post_time=post_time,
            is_win5=is_win5,
            win5_leg=win5_leg,
            track=TrackCondition(
                surface=surface,
                condition=condition,
                weather=weather,
            ),
            horses=sorted(horses, key=lambda h: h.horse_no),
        )

    @staticmethod
    def parse_jra_win_odds_json(raw_text: str) -> dict[int, tuple[float, int | None]]:
        """Parse netkeiba api_get_jra_odds.html JSON into {horse_no: (win_odds, popularity)}."""
        text = (raw_text or "").strip()
        if not text:
            return {}
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            # Handle optional JSONP wrapper
            m = re.search(r"(\{.*\})", text, re.DOTALL)
            if not m:
                return {}
            try:
                payload = json.loads(m.group(1))
            except json.JSONDecodeError:
                return {}

        if not isinstance(payload, dict):
            return {}
        data = payload.get("data")
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except json.JSONDecodeError:
                return {}
        if not isinstance(data, dict):
            return {}

        odds_root = data.get("odds")
        if not isinstance(odds_root, dict):
            return {}
        win_block = odds_root.get("1")
        if not isinstance(win_block, dict):
            return {}

        out: dict[int, tuple[float, int | None]] = {}
        for k, val in win_block.items():
            hno = _parse_int(str(k))
            if hno is None or not isinstance(val, (list, tuple)) or not val:
                continue
            odds_val = _parse_float(str(val[0]))
            if odds_val is None or odds_val <= 0:
                continue
            pop_val = _parse_int(str(val[2])) if len(val) >= 3 else None
            out[hno] = (odds_val, pop_val)
        return out

    def fetch_jra_win_odds(self, race_id: str) -> dict[int, tuple[float, int | None]]:
        """Fetch live/latest JRA single-win odds & popularity from netkeiba public JSON API."""
        url = (
            f"{self.BASE_URL}/api/api_get_jra_odds.html"
            f"?pid=api_get_jra_odds&input=UTF-8&output=json&race_id={race_id}"
            "&type=1&action=init&sort=odds&compress=0"
        )
        try:
            raw = self.http.get_html(url)
        except Exception as exc:
            self.logger.warning("JRA odds API fetch failed for %s: %s", race_id, exc)
            return {}
        return self.parse_jra_win_odds_json(raw)

    @staticmethod
    def parse_shutuba_past(html: str) -> dict[int, dict[str, Any]]:
        """Parse shutuba_past.html into rich past runs, optional pedigree, and odds per horse_no."""
        soup = BeautifulSoup(html, "lxml")
        result: dict[int, dict[str, Any]] = {}
        for row in soup.select("tr.HorseList"):
            hno_el = row.select_one("td[class^='Umaban'], td.Waku ~ td.Umaban, td.Txt_C")
            if not hno_el:
                continue
            hno = _parse_int(hno_el.get_text(strip=True))
            if hno is None:
                continue

            horse_link = row.select_one(".Horse02 a[href*='/horse/'], .HorseName a[href*='/horse/'], a[href*='/horse/']")
            horse_id = _extract_horse_id(horse_link.get("href", "")) if horse_link else ""

            sire_el = row.select_one(".Horse01")
            damsire_el = row.select_one(".Horse04")
            sire = sire_el.get_text(" ", strip=True) if sire_el else ""
            damsire = damsire_el.get_text(" ", strip=True).strip("()") if damsire_el else ""
            if damsire.startswith("母父"):
                damsire = damsire.replace("母父", "").strip(":： ")

            odds_el = row.select_one(".Popular .Odds, .Odds_Ninki .Odds, span[id^='odds-']")
            pop_el = row.select_one(".Popular_Ninki, span[id^='ninki-']")
            win_odds = _parse_float(odds_el.get_text(strip=True)) if odds_el else None
            popularity = _parse_int(pop_el.get_text(strip=True)) if pop_el else None

            runs: list[PastRun] = []
            for cell in row.select("td.Past")[:5]:
                txt = cell.get_text(" ", strip=True)
                if not txt:
                    continue
                d1_el = cell.select_one(".Data01")
                d1 = d1_el.get_text(" ", strip=True) if d1_el else txt
                d2_el = cell.select_one(".Data02")
                d2 = d2_el.get_text(" ", strip=True) if d2_el else ""
                d3_el = cell.select_one(".Data03")
                d3 = d3_el.get_text(" ", strip=True) if d3_el else ""
                d5_el = cell.select_one(".Data05")
                d5 = d5_el.get_text(" ", strip=True) if d5_el else ""
                d6_el = cell.select_one(".Data06")
                d6 = d6_el.get_text(" ", strip=True) if d6_el else ""

                date_m = re.search(r"(20\d{2})[./\-](\d{1,2})[./\-](\d{1,2})", d1)
                run_date = (
                    f"{date_m.group(1)}{int(date_m.group(2)):02d}{int(date_m.group(3)):02d}"
                    if date_m
                    else ""
                )
                venue = next((v for v in _JRA_VENUE_LIST if v in d1), "")
                pos_el = cell.select_one(".Data01 .Num")
                finish_pos = _parse_int(pos_el.get_text(strip=True)) if pos_el else None

                runners_m = re.search(r"(\d{1,2})\s*頭", d3)
                runners = int(runners_m.group(1)) if runners_m else None

                jockey = ""
                if d3:
                    # Often "14頭 5番 1人気 ルメール 57.0"
                    j_m = re.search(r"(?:\d+人気\s+)?([^\s\d]+(?:\.[^\s\d]+)?)\s+\d{2}(?:\.\d)?", d3)
                    if j_m:
                        jockey = j_m.group(1).strip()

                dist_src = d5 or txt
                dist_m = re.search(r"(芝|ダ|障)(\d{3,4})", dist_src)
                surface = {"芝": "芝", "ダ": "ダート", "障": "障害"}.get(dist_m.group(1), "") if dist_m else ""
                distance = int(dist_m.group(2)) if dist_m else 0

                cond_m = re.search(r"(良|稍重|稍|重|不良|不)", d5 or txt)
                cond_map = {"稍": "稍重", "不": "不良"}
                track_cond = cond_map.get(cond_m.group(1), cond_m.group(1)) if cond_m else ""

                time_m = re.search(r"(\d:\d{2}\.\d|\d{2}\.\d)", d5 or txt)
                time_str = time_m.group(1) if time_m else ""

                pass_src = d6 or txt
                passing_m = re.search(r"(\d{1,2}(?:-\d{1,2})+)", pass_src)
                passing_order = passing_m.group(1) if passing_m else ""

                last3f_m = re.search(r"\((\d{2}\.\d)\)", pass_src) or re.search(r"\((\d{2}\.\d)\)", txt)
                last_3f = float(last3f_m.group(1)) if last3f_m else None

                margin = ""
                margin_m = re.search(r"\(\s*([+\-]?\d+\.\d+)\s*\)\s*$", d6)
                if margin_m:
                    margin = margin_m.group(1)
                else:
                    alt_margin = re.search(r"差[:：]?\s*([+\-]?\d+\.\d+)", txt)
                    if alt_margin:
                        margin = alt_margin.group(1)

                runs.append(
                    PastRun(
                        date=run_date,
                        venue=venue,
                        race_name=(d2 or txt)[:40],
                        surface=surface,
                        distance=distance,
                        track_condition=track_cond,
                        finish_pos=finish_pos,
                        runners=runners,
                        time_str=time_str,
                        margin=margin,
                        last_3f=last_3f,
                        passing_order=passing_order,
                        jockey=jockey,
                    )
                )

            result[hno] = {
                "horse_id": horse_id,
                "sire": sire,
                "damsire": damsire,
                "win_odds": win_odds,
                "popularity": popularity,
                "past_runs": runs,
            }
        return result

    def _fetch_past_runs_rich(self, race_id: str) -> dict[int, dict[str, Any]]:
        url = f"{self.BASE_URL}/race/shutuba_past.html?race_id={race_id}"
        html = self.http.get_html(url)
        return self.parse_shutuba_past(html)

    def _fetch_past_runs(self, race_id: str) -> dict[int, list[PastRun]]:
        """Backward-compatible wrapper returning {horse_no: [PastRun, ...]}."""
        rich = self._fetch_past_runs_rich(race_id)
        return {hno: info["past_runs"] for hno, info in rich.items() if info.get("past_runs")}

    def fetch_race_result(self, race_id: str, race_date: str) -> RaceResult | None:
        """Fetch race finishing order and payout table."""
        url = f"{self.BASE_URL}/race/result.html?race_id={race_id}"
        try:
            html = self.http.get_html(url)
        except Exception as exc:
            self.logger.warning("Failed to fetch result for %s: %s", race_id, exc)
            return None
        return self.parse_race_result(html, race_id=race_id, race_date=race_date)

    @classmethod
    def parse_race_result(cls, html: str, race_id: str, race_date: str) -> RaceResult | None:
        """Parse netkeiba result.html with header-based columns and scratched-horse detection."""
        soup = BeautifulSoup(html, "lxml")
        table = soup.select_one("table#All_Result_Table, table.RaceTable01")
        if not table:
            return None

        order_rows = table.select("tbody tr") or table.select("tr")
        if not order_rows:
            return None

        # Build header-name -> column index map
        header_row = table.select_one("thead tr") or table.select_one("tr")
        headers = [th.get_text(strip=True) for th in header_row.select("th")] if header_row else []

        def col_idx(*names: str, fallback: int | None = None) -> int | None:
            for name in names:
                for i, h in enumerate(headers):
                    if name == h or name in h:
                        return i
            return fallback

        idx_rank = col_idx("着順", fallback=0)
        idx_horse_no = col_idx("馬番", fallback=2)
        idx_name = col_idx("馬名", fallback=3)
        idx_time = col_idx("タイム", fallback=7)
        idx_pop = col_idx("人気", fallback=9)
        idx_odds = col_idx("単勝", "オッズ", fallback=10)
        idx_last3f = col_idx("後3F", "上り", "上がり", fallback=11)
        idx_passing = col_idx("コーナー", "通過", fallback=12)

        venue_code = race_id[4:6]
        venue = JRA_VENUE_CODES.get(venue_code, "不明")
        race_no = int(race_id[10:12])
        name_el = soup.select_one(".RaceName")
        race_name = name_el.get_text(" ", strip=True) if name_el else f"{venue}{race_no}R"

        finishing_order: list[dict[str, Any]] = []
        scratched_horses: list[int] = []
        for tr in order_rows:
            tds = tr.select("td")
            if len(tds) < 4:
                continue

            def cell(i: int | None) -> str:
                if i is None or i >= len(tds):
                    return ""
                return tds[i].get_text(" ", strip=True)

            rank_text = cell(idx_rank)
            horse_no = _parse_int(cell(idx_horse_no))
            if horse_no is None:
                continue

            # JRA refunds apply ONLY to 出走取消 (取消) and 競走除外 (除外), NOT 競走中止 (中止)
            if "取消" in rank_text or "除外" in rank_text:
                scratched_horses.append(horse_no)
                continue

            rank = _parse_int(rank_text)
            if rank is None:
                continue

            finishing_order.append(
                {
                    "rank": rank,
                    "horse_no": horse_no,
                    "horse_name": cell(idx_name),
                    "time": cell(idx_time),
                    "passing_order": cell(idx_passing),
                    "last_3f": _parse_float(cell(idx_last3f)),
                    "odds": _parse_float(cell(idx_odds)),
                    "popularity": _parse_int(cell(idx_pop)),
                }
            )

        payouts = cls._parse_payout_table(soup)
        if not finishing_order and not payouts and not scratched_horses:
            return None

        return RaceResult(
            race_id=race_id,
            race_date=race_date,
            venue=venue,
            race_no=race_no,
            race_name=race_name,
            finishing_order=finishing_order,
            scratched_horses=sorted(set(scratched_horses)),
            payouts=payouts,
        )

    @staticmethod
    def _extract_payout_groups(res_td: Any, bet_type: str, num_payouts: int) -> list[list[int]]:
        """Extract ordered horse-number groups from a payout cell handling <ul>, <br>, <div>, and spans."""
        if num_payouts <= 0:
            return []

        if bet_type in ("単勝", "複勝"):
            # Split explicitly on <br> first (ignore empty <span></span> placeholders)
            raw_html = res_td.decode_contents()
            if re.search(r"<br\s*/?>", raw_html, flags=re.IGNORECASE):
                groups: list[list[int]] = []
                for frag in re.split(r"<br\s*/?>", raw_html, flags=re.IGNORECASE):
                    text = BeautifulSoup(frag, "lxml").get_text(" ", strip=True)
                    nums = [int(x) for x in re.findall(r"\d+", text)]
                    if nums:
                        groups.append([nums[0]])
                if len(groups) == num_payouts:
                    return groups
            # Check explicit block children (div / li / p)
            for tag in ("li", "div", "p"):
                elems = res_td.select(tag)
                groups = []
                for el in elems:
                    nums = [int(x) for x in re.findall(r"\d+", el.get_text(" ", strip=True))]
                    if nums:
                        groups.append([nums[0]])
                if len(groups) == num_payouts:
                    return groups
            # Check non-empty span elements
            spans = [
                [int(x) for x in re.findall(r"\d+", sp.get_text(" ", strip=True))]
                for sp in res_td.select("span")
            ]
            span_groups = [[nums[0]] for nums in spans if nums]
            if len(span_groups) == num_payouts:
                return span_groups
            # Final fallback: all integers found in order
            all_nums = [int(x) for x in re.findall(r"\d+", res_td.get_text(" ", strip=True))]
            return [[n] for n in all_nums[:num_payouts]]

        expected_n = 3 if bet_type in ("3連複", "3連単") else 2

        # Tier 1: non-empty <ul> elements
        ul_groups: list[list[int]] = []
        for ul in res_td.select("ul"):
            lis = ul.select("li")
            if lis:
                hs = [
                    h
                    for h in (_parse_int(li.get_text(strip=True)) for li in lis)
                    if h is not None
                ]
            else:
                hs = [int(x) for x in re.findall(r"\d+", ul.get_text(" ", strip=True))]
            if hs:
                ul_groups.append(hs)
        if len(ul_groups) == num_payouts:
            return ul_groups

        # Tier 2: explicit <br> split on inner HTML
        raw_html = res_td.decode_contents()
        if re.search(r"<br\s*/?>", raw_html, flags=re.IGNORECASE):
            br_groups: list[list[int]] = []
            for frag in re.split(r"<br\s*/?>", raw_html, flags=re.IGNORECASE):
                text = BeautifulSoup(frag, "lxml").get_text(" ", strip=True)
                hs = [int(x) for x in re.findall(r"\d+", text)]
                if hs:
                    br_groups.append(hs)
            if len(br_groups) == num_payouts:
                return br_groups

        # Tier 3: direct <div> or <p> children
        for tag in ("div", "p"):
            child_groups: list[list[int]] = []
            for el in res_td.find_all(tag, recursive=False):
                hs = [int(x) for x in re.findall(r"\d+", el.get_text(" ", strip=True))]
                if hs:
                    child_groups.append(hs)
            if len(child_groups) == num_payouts:
                return child_groups

        # Tier 4: line split, then fixed-size integer chunking fallback
        line_groups = [
            [int(x) for x in re.findall(r"\d+", line)]
            for line in res_td.get_text("\n", strip=True).split("\n")
        ]
        line_groups = [g for g in line_groups if g]
        if len(line_groups) == num_payouts:
            return line_groups

        all_nums = [int(x) for x in re.findall(r"\d+", res_td.get_text(" ", strip=True))]
        if len(all_nums) == num_payouts * expected_n:
            return [all_nums[i : i + expected_n] for i in range(0, len(all_nums), expected_n)]

        return line_groups

    @classmethod
    def _parse_payout_table(cls, soup: BeautifulSoup) -> dict[str, list[dict[str, Any]]]:
        """Parse netkeiba Payout_Detail_Table rows into normalized payouts dict."""
        label_map = {
            "単勝": "単勝",
            "複勝": "複勝",
            "馬連": "馬連",
            "ワイド": "ワイド",
            "馬単": "馬単",
            "3連複": "3連複",
            "三連複": "3連複",
            "3連単": "3連単",
            "三連単": "3連単",
        }
        payouts: dict[str, list[dict[str, Any]]] = {}
        for tr in soup.select("table.Payout_Detail_Table tr"):
            th = tr.select_one("th")
            if not th:
                continue
            raw_type = th.get_text(strip=True)
            bet_type = label_map.get(raw_type)
            if not bet_type or bet_type not in ALLOWED_BET_TYPES:
                continue
            res_td = tr.select_one("td.Result")
            pay_td = tr.select_one("td.Payout")
            if not res_td or not pay_td:
                continue

            pay_chunks = [
                p
                for p in (_parse_int(m) for m in re.findall(r"[\d,]+円", pay_td.get_text(" ", strip=True)))
                if p is not None
            ]
            if not pay_chunks:
                raw_pay_html = pay_td.decode_contents()
                for frag in re.split(r"<br\s*/?>", raw_pay_html, flags=re.IGNORECASE):
                    text = BeautifulSoup(frag, "lxml").get_text(" ", strip=True)
                    pv = _parse_int(text)
                    if pv is not None:
                        pay_chunks.append(pv)
            if not pay_chunks:
                continue

            groups = cls._extract_payout_groups(res_td, bet_type, len(pay_chunks))
            entries: list[dict[str, Any]] = []
            for hs_clean, pay in zip(groups, pay_chunks):
                if hs_clean and pay is not None:
                    entries.append({"horses": hs_clean, "payout": pay})
            if entries:
                payouts.setdefault(bet_type, []).extend(entries)
        return payouts

    def fetch_win5_result(self, race_date: str) -> Win5Result | None:
        """Fetch WIN5 result and payout for race_date."""
        url = f"{self.BASE_URL}/top/win5.html"
        try:
            html = self.http.get_html(url)
        except Exception as exc:
            self.logger.warning("WIN5 result fetch failed: %s", exc)
            return None

        soup = BeautifulSoup(html, "lxml")
        y, m, d = int(race_date[:4]), int(race_date[4:6]), int(race_date[6:8])
        page_text = soup.get_text(" ", strip=True)
        if f"{y}年{m}月{d}日" not in page_text and f"{m}月{d}日" not in page_text:
            return None

        payout_match = re.search(r"払戻金?\s*[:：]?\s*([\d,]+)\s*円", page_text)
        payout = _parse_int(payout_match.group(1), 0) if payout_match else 0
        if not payout:
            return None

        tickets_match = re.search(r"的中票数\s*[:：]?\s*([\d,]+)\s*票", page_text)
        winning_tickets = _parse_int(tickets_match.group(1)) if tickets_match else None

        winning_horses: list[dict[str, Any]] = []
        for idx, td in enumerate(soup.select("table.Win5_Table tr.Winner td, .Win5ResultHorse")[:5], start=1):
            txt = td.get_text(" ", strip=True)
            num_m = re.search(r"(\d{1,2})", txt)
            if num_m:
                winning_horses.append({"leg_no": idx, "horse_no": int(num_m.group(1)), "raw": txt})

        if len(winning_horses) != 5:
            return None
        return Win5Result(
            race_date=race_date,
            winning_horses=winning_horses,
            payout=payout,
            winning_tickets=winning_tickets,
        )

    def fetch_kaisai_dates(self, start_date: str, end_date: str) -> list[str]:
        """Fetch sorted unique JRA kaisai dates (YYYYMMDD) within [start_date, end_date]."""
        s_ymd = re.sub(r"\D", "", start_date)
        e_ymd = re.sub(r"\D", "", end_date)
        if len(s_ymd) != 8 or len(e_ymd) != 8 or s_ymd > e_ymd:
            raise ValueError(f"Invalid date range: {start_date} ~ {end_date}")

        year, month = int(s_ymd[:4]), int(s_ymd[4:6])
        end_year, end_month = int(e_ymd[:4]), int(e_ymd[4:6])
        found: set[str] = set()

        while (year, month) <= (end_year, end_month):
            url = f"{self.BASE_URL}/top/calendar.html?year={year}&month={month}"
            try:
                html = self.http.get_html(url)
                for m in re.finditer(r"kaisai_date=(\d{8})", html):
                    d = m.group(1)
                    if s_ymd <= d <= e_ymd:
                        found.add(d)
            except Exception as exc:
                self.logger.warning("Failed to fetch calendar %04d-%02d: %s", year, month, exc)
            if month == 12:
                year += 1
                month = 1
            else:
                month += 1

        dates = sorted(found)
        self.logger.info("Found %d kaisai dates between %s and %s", len(dates), s_ymd, e_ymd)
        return dates

    def fetch_db_race_archive(
        self, race_id: str, race_date: str
    ) -> tuple[RaceInfo | None, RaceResult | None]:
        """Fallback fetch from db.netkeiba.com/race/{race_id}/ returning strictly split (RaceInfo, RaceResult)."""
        url = f"https://db.netkeiba.com/race/{race_id}/"
        try:
            html = self.http.get_html(url)
        except Exception as exc:
            self.logger.warning("Failed to fetch db archive for %s: %s", race_id, exc)
            return None, None
        return self.parse_db_race_archive(html, race_id, race_date)

    @staticmethod
    def parse_db_race_archive(
        html: str, race_id: str, race_date: str
    ) -> tuple[RaceInfo | None, RaceResult | None]:
        """Parse db.netkeiba.com race HTML into leak-free RaceInfo and full RaceResult."""
        soup = BeautifulSoup(html, "lxml")
        table = soup.select_one("table.race_table_01")
        if not table:
            return None, None

        venue_code = race_id[4:6]
        venue = JRA_VENUE_CODES.get(venue_code, "不明")
        race_no = int(race_id[10:12])
        name_el = soup.select_one(".racedata h1, .data_intro h1, .RaceName")
        race_name = name_el.get_text(" ", strip=True) if name_el else f"{venue}{race_no}R"

        meta_el = soup.select_one(".racedata p, .data_intro p")
        meta_text = meta_el.get_text(" ", strip=True) if meta_el else ""
        small_el = soup.select_one(".smalltxt")
        small_text = small_el.get_text(" ", strip=True) if small_el else ""

        surface = "芝"
        if "ダ" in meta_text:
            surface = "ダート"
        elif "障" in meta_text:
            surface = "障害"

        dist_match = re.search(r"(\d{3,4})\s*m", meta_text)
        distance = int(dist_match.group(1)) if dist_match else 1600

        direction = "右"
        if "左" in meta_text:
            direction = "左"
        elif "直" in meta_text:
            direction = "直線"

        time_match = re.search(r"発走\s*[:：]?\s*(\d{1,2}:\d{2})", meta_text)
        post_time = time_match.group(1) if time_match else ""
        weather_match = re.search(r"天候\s*[:：]\s*([^\s/]+)", meta_text)
        weather = weather_match.group(1) if weather_match else "晴"
        cond_match = re.search(r"(?:芝|ダート|障害|馬場)\s*[:：]\s*(良|稍重|重|不良)", meta_text)
        condition = cond_match.group(1) if cond_match else "良"

        # Header-driven column mapping for table.race_table_01
        header_row = table.select_one("tr")
        headers = [th.get_text(strip=True) for th in header_row.select("th")] if header_row else []

        def col_idx(*names: str) -> int | None:
            for name in names:
                for i, h in enumerate(headers):
                    if name == h or name in h:
                        return i
            return None

        idx_rank = col_idx("着順")
        idx_frame = col_idx("枠番")
        idx_horse_no = col_idx("馬番")
        idx_name = col_idx("馬名")
        idx_sex_age = col_idx("性齢")
        idx_weight_c = col_idx("斤量")
        idx_jockey = col_idx("騎手")
        idx_time = col_idx("タイム")
        idx_passing = col_idx("通過")
        idx_last3f = col_idx("上り", "上がり")
        idx_odds = col_idx("単勝")
        idx_pop = col_idx("人気")
        idx_body = col_idx("馬体重")
        idx_trainer = col_idx("調教師")

        horses: list[HorseEntry] = []
        finishing_order: list[dict[str, Any]] = []
        scratched_horses: list[int] = []

        for tr in table.select("tr")[1:]:
            tds = tr.select("td")
            if not tds or len(tds) < 5:
                continue

            def cell(i: int | None) -> str:
                if i is None or i >= len(tds):
                    return ""
                return tds[i].get_text(" ", strip=True)

            horse_no = _parse_int(cell(idx_horse_no))
            horse_name = cell(idx_name)
            if horse_no is None or not horse_name:
                continue

            horse_id = ""
            if idx_name is not None and idx_name < len(tds):
                h_link = tds[idx_name].select_one("a[href*='/horse/']")
                if h_link:
                    horse_id = _extract_horse_id(h_link.get("href", ""))

            frame_no = _parse_int(cell(idx_frame), 1) or 1
            wt_txt = cell(idx_body)
            horse_weight = None
            weight_diff = None
            wm = re.search(r"(\d{3})\s*\(([+\-]?\d+)\)", wt_txt)
            if wm:
                horse_weight = int(wm.group(1))
                weight_diff = int(wm.group(2))

            # Pre-race fields ONLY (NO rank, time, margin, passing_order, or last_3f!)
            win_odds = _parse_float(cell(idx_odds))
            popularity = _parse_int(cell(idx_pop))
            horses.append(
                HorseEntry(
                    horse_id=horse_id,
                    horse_no=horse_no,
                    frame_no=frame_no,
                    horse_name=horse_name,
                    sex_age=cell(idx_sex_age),
                    weight_carried=_parse_float(cell(idx_weight_c), 55.0) or 55.0,
                    jockey=cell(idx_jockey),
                    trainer=cell(idx_trainer),
                    horse_weight=horse_weight,
                    weight_diff=weight_diff,
                    win_odds=win_odds,
                    popularity=popularity,
                )
            )

            rank_text = cell(idx_rank)
            if "取消" in rank_text or "除外" in rank_text:
                scratched_horses.append(horse_no)
                continue

            rank = _parse_int(rank_text)
            if rank is not None:
                finishing_order.append(
                    {
                        "rank": rank,
                        "horse_no": horse_no,
                        "horse_name": horse_name,
                        "time": cell(idx_time),
                        "passing_order": cell(idx_passing),
                        "last_3f": _parse_float(cell(idx_last3f)),
                        "odds": win_odds,
                        "popularity": popularity,
                    }
                )

        if not horses:
            return None, None

        # CRITICAL: sort by horse_no (NEVER by finishing rank) to prevent row-order leakage!
        race_info = RaceInfo(
            race_id=race_id,
            race_date=race_date,
            venue=venue,
            race_no=race_no,
            race_name=race_name,
            grade_class=small_text[:60],
            surface=surface,
            distance=distance,
            direction=direction,
            post_time=post_time,
            track=TrackCondition(
                surface=surface,
                condition=condition,
                weather=weather,
            ),
            horses=sorted(horses, key=lambda h: h.horse_no),
        )

        # Parse payouts from db.netkeiba.com pay_table_01 tables (handling <br>/<ul> splits)
        label_map = {
            "単勝": "単勝",
            "複勝": "複勝",
            "馬連": "馬連",
            "ワイド": "ワイド",
            "馬単": "馬単",
            "3連複": "3連複",
            "三連複": "3連複",
            "3連単": "3連単",
            "三連単": "3連単",
        }
        payouts: dict[str, list[dict[str, Any]]] = {}
        for pay_table in soup.select("table.pay_table_01"):
            for tr in pay_table.select("tr"):
                th = tr.select_one("th")
                tds = tr.select("td")
                if not th or len(tds) < 2:
                    continue
                bet_type = label_map.get(th.get_text(strip=True))
                if not bet_type or bet_type not in ALLOWED_BET_TYPES:
                    continue
                raw_pay_html = tds[1].decode_contents()
                pay_lines: list[int] = []
                for frag in re.split(r"<br\s*/?>", raw_pay_html, flags=re.IGNORECASE):
                    txt = BeautifulSoup(frag, "lxml").get_text(" ", strip=True)
                    pv = _parse_int(txt)
                    if pv is not None:
                        pay_lines.append(pv)
                if not pay_lines:
                    pay_lines = [
                        p
                        for p in (_parse_int(x) for x in tds[1].get_text("\n", strip=True).split("\n"))
                        if p is not None
                    ]
                if not pay_lines:
                    continue
                groups = NetkeibaScraper._extract_payout_groups(tds[0], bet_type, len(pay_lines))
                entries: list[dict[str, Any]] = []
                for hs, pay_val in zip(groups, pay_lines):
                    if hs and pay_val is not None:
                        entries.append({"horses": hs, "payout": pay_val})
                if entries:
                    payouts.setdefault(bet_type, []).extend(entries)

        race_result = (
            RaceResult(
                race_id=race_id,
                race_date=race_date,
                venue=venue,
                race_no=race_no,
                race_name=race_name,
                finishing_order=sorted(finishing_order, key=lambda r: int(r["rank"])),
                scratched_horses=sorted(set(scratched_horses)),
                payouts=payouts,
            )
            if (finishing_order or payouts or scratched_horses)
            else None
        )
        return race_info, race_result

    def fetch_horse_profile(self, horse_id: str) -> dict[str, Any]:
        """Fetch horse pedigree (sire/damsire) and past race history from db.netkeiba.com."""
        if not horse_id:
            return {"horse_id": "", "sire": "", "damsire": "", "past_runs": []}
        url = f"https://db.netkeiba.com/horse/{horse_id}/"
        try:
            html = self.http.get_html(url)
        except Exception as exc:
            self.logger.warning("Failed to fetch horse profile for %s: %s", horse_id, exc)
            return {"horse_id": horse_id, "sire": "", "damsire": "", "past_runs": []}
        return self.parse_horse_profile(html, horse_id=horse_id)

    @staticmethod
    def parse_horse_profile(html: str, horse_id: str = "") -> dict[str, Any]:
        """Parse db.netkeiba.com/horse/{id}/ HTML into sire, damsire, and PastRun dicts."""
        soup = BeautifulSoup(html, "lxml")

        # Pedigree from table.blood_table (row 0 td 0 = sire, row 2 td 1 = damsire)
        sire = ""
        damsire = ""
        blood_table = soup.select_one("table.blood_table")
        if blood_table:
            rows = blood_table.select("tr")
            if len(rows) >= 1:
                tds0 = rows[0].select("td")
                if tds0:
                    sire = tds0[0].get_text(" ", strip=True)
            if len(rows) >= 3:
                tds2 = rows[2].select("td")
                if len(tds2) >= 2:
                    damsire = tds2[1].get_text(" ", strip=True)
                elif tds2:
                    damsire = tds2[0].get_text(" ", strip=True)

        # Past runs from table.db_h_race_results (header-driven)
        past_runs: list[dict[str, Any]] = []
        res_table = soup.select_one("table.db_h_race_results")
        if res_table:
            header_tr = res_table.select_one("tr")
            headers = [th.get_text(strip=True) for th in header_tr.select("th")] if header_tr else []

            def cidx(*names: str) -> int | None:
                for n in names:
                    for i, h in enumerate(headers):
                        if n == h or n in h:
                            return i
                return None

            idx_date = cidx("日付")
            idx_venue = cidx("開催")
            idx_race = cidx("レース名")
            idx_runners = cidx("頭数")
            idx_rank = cidx("着順")
            idx_jockey = cidx("騎手")
            idx_dist = cidx("距離")
            idx_cond = cidx("馬場")
            idx_time = cidx("タイム")
            idx_margin = cidx("着差")
            idx_passing = cidx("通過")
            idx_pace = cidx("ペース")
            idx_last3f = cidx("上り", "上がり")
            idx_wt = cidx("馬体重")
            idx_odds = cidx("単勝")

            for tr in res_table.select("tbody tr") or res_table.select("tr")[1:]:
                tds = tr.select("td")
                if not tds or len(tds) < 5:
                    continue

                def cell(i: int | None) -> str:
                    if i is None or i >= len(tds):
                        return ""
                    return tds[i].get_text(" ", strip=True)

                raw_date = cell(idx_date)
                dm = re.search(r"(20\d{2})[/.\-](\d{1,2})[/.\-](\d{1,2})", raw_date)
                if not dm:
                    continue
                run_date = f"{dm.group(1)}{int(dm.group(2)):02d}{int(dm.group(3)):02d}"

                raw_dist = cell(idx_dist)
                dist_m = re.search(r"(芝|ダ|障)(\d{3,4})", raw_dist)
                surface = {"芝": "芝", "ダ": "ダート", "障": "障害"}.get(dist_m.group(1), "") if dist_m else ""
                distance = int(dist_m.group(2)) if dist_m else 0

                venue_raw = cell(idx_venue)
                venue = next((v for v in _JRA_VENUE_LIST if v in venue_raw), venue_raw[:4])

                run = PastRun(
                    date=run_date,
                    venue=venue,
                    race_name=cell(idx_race)[:40],
                    surface=surface,
                    distance=distance,
                    track_condition=cell(idx_cond),
                    finish_pos=_parse_int(cell(idx_rank)),
                    runners=_parse_int(cell(idx_runners)),
                    time_str=cell(idx_time),
                    margin=cell(idx_margin),
                    last_3f=_parse_float(cell(idx_last3f)),
                    passing_order=cell(idx_passing),
                    pace_note=cell(idx_pace),
                    horse_weight=cell(idx_wt),
                    jockey=cell(idx_jockey),
                    odds=_parse_float(cell(idx_odds)),
                )
                past_runs.append(run.model_dump())

        return {
            "horse_id": horse_id,
            "sire": sire,
            "damsire": damsire,
            "past_runs": past_runs,
        }


