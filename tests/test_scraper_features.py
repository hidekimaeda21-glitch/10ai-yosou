"""Unit tests for H-1 scraper feature extraction, odds API, past runs, and leak-free horse cache."""

from __future__ import annotations

import json
from pathlib import Path

from src.backtest import enrich_race_from_horse_cache
from src.models import HorseEntry, PastRun, RaceInfo
from src.scraper import NetkeibaScraper, PoliteHttpClient, classify_running_style


class _StaticHttp:
    def __init__(self, responses: dict[str, str]) -> None:
        self._responses = responses
        self.calls: list[str] = []

    def get_html(self, url: str) -> str:
        self.calls.append(url)
        for key, body in self._responses.items():
            if key in url:
                return body
        raise RuntimeError(f"Unexpected URL: {url}")


def test_shutuba_kinryo_extraction_ignores_non_weight_txt_c() -> None:
    shutuba_html = """
    <html><body>
      <div class="RaceName">テスト記念</div>
      <div class="RaceData01">15:40発走 / 芝2000m (右) / 天候:晴 / 馬場:良</div>
      <table class="Shutuba_Table">
        <tr>
          <th>枠</th><th>馬番</th><th>印</th><th>馬名</th><th>性齢</th><th>斤量</th><th>騎手</th><th>厩舎</th><th>馬体重</th><th>単勝</th>
        </tr>
        <tr class="HorseList">
          <td class="Waku1">1</td>
          <td class="Umaban1">1</td>
          <td class="Txt_C"><input type="checkbox" /></td>
          <td class="HorseName"><a href="https://db.netkeiba.com/horse/2022101234/">テストホース</a></td>
          <td class="Barei Txt_C">牡4</td>
          <td class="Txt_C">57.5</td>
          <td class="Jockey"><a>C.ルメール</a></td>
          <td class="Trainer"><a>木村哲也</a></td>
          <td class="Weight">486(+2)</td>
          <td class="Popular"><span id="odds-1_01">---</span></td>
        </tr>
      </table>
    </body></html>
    """
    odds_json = json.dumps(
        {
            "status": "OK",
            "data": {
                "odds": {
                    "1": {"01": ["3.4", "1.4", "1"]},
                }
            },
        }
    )
    past_html = """
    <html><body>
      <table class="Shutuba_Past5_Table">
        <tr class="HorseList">
          <td class="Waku1">1</td>
          <td class="Umaban1">1</td>
          <td class="Horse02"><a href="https://db.netkeiba.com/horse/2022101234/">テストホース</a></td>
          <td class="Horse01">キタサンブラック</td>
          <td class="Horse04">(キングカメハメハ)</td>
          <td class="Past">
            <div class="Data01">2026.11.20 東京 <span class="Num">2</span></div>
            <div class="Data02">東京スポーツ杯</div>
            <div class="Data03">14頭 5番 1人気 ルメール 57.0</div>
            <div class="Data05">芝2000 良 1:58.9</div>
            <div class="Data06">2-2-2 (33.8) (0.2)</div>
          </td>
        </tr>
      </table>
    </body></html>
    """
    http = _StaticHttp(
        {
            "shutuba.html": shutuba_html,
            "api_get_jra_odds.html": odds_json,
            "shutuba_past.html": past_html,
        }
    )
    scraper = NetkeibaScraper(http_client=http)  # type: ignore[arg-type]
    race = scraper.fetch_race_card("202605050111", "20261220")

    assert len(race.horses) == 1
    h = race.horses[0]
    assert h.horse_id == "2022101234"
    assert h.weight_carried == 57.5
    assert h.win_odds == 3.4
    assert h.popularity == 1
    assert h.sire == "キタサンブラック"
    assert h.damsire == "キングカメハメハ"
    assert h.running_style == "先行"
    assert len(h.past_runs) == 1
    p = h.past_runs[0]
    assert p.date == "20261120"
    assert p.venue == "東京"
    assert p.race_name == "東京スポーツ杯"
    assert p.surface == "芝"
    assert p.distance == 2000
    assert p.track_condition == "良"
    assert p.time_str == "1:58.9"
    assert p.margin == "0.2"
    assert p.passing_order == "2-2-2"
    assert p.last_3f == 33.8
    assert p.runners == 14
    assert p.jockey == "ルメール"


def test_fetch_jra_win_odds_parses_json_api() -> None:
    dict_payload = json.dumps(
        {
            "status": "OK",
            "data": {"odds": {"1": {"01": ["2.5", "1.2", "1"], "12": ["18.7", "4.3", "7"]}}},
        }
    )
    parsed1 = NetkeibaScraper.parse_jra_win_odds_json(dict_payload)
    assert parsed1 == {1: (2.5, 1), 12: (18.7, 7)}

    # String-encoded data field
    str_payload = json.dumps(
        {
            "status": "OK",
            "data": json.dumps({"odds": {"1": {"03": ["5.9", "2.0", "3"]}}}),
        }
    )
    parsed2 = NetkeibaScraper.parse_jra_win_odds_json(str_payload)
    assert parsed2 == {3: (5.9, 3)}

    # Closed / empty response falls back cleanly to {}
    assert NetkeibaScraper.parse_jra_win_odds_json('{"status":"middle","data":""}') == {}
    assert NetkeibaScraper.parse_jra_win_odds_json("") == {}


def test_classify_running_style_categories() -> None:
    assert classify_running_style([PastRun(passing_order="1-1-1", runners=16)]) == "逃げ"
    assert classify_running_style([PastRun(passing_order="3-3-2", runners=16)]) == "先行"
    assert classify_running_style([PastRun(passing_order="8-8-7", runners=16)]) == "差し"
    assert classify_running_style([PastRun(passing_order="14-14-12", runners=16)]) == "追込"
    assert classify_running_style([]) == ""


def test_horse_profile_enrichment_is_leak_free_and_cached(tmp_path: Path) -> None:
    horse_html = """
    <html><body>
      <table class="blood_table">
        <tr><td rowspan="2">ロードカナロア</td><td>キングカメハメハ</td></tr>
        <tr><td>レディブラッサム</td></tr>
        <tr><td rowspan="2">母馬名</td><td>ディープインパクト</td></tr>
      </table>
      <table class="db_h_race_results">
        <tr>
          <th>日付</th><th>開催</th><th>レース名</th><th>頭数</th><th>着順</th>
          <th>騎手</th><th>距離</th><th>馬場</th><th>タイム</th><th>着差</th>
          <th>通過</th><th>ペース</th><th>上り</th><th>馬体重</th><th>単勝</th>
        </tr>
        <tr>
          <td>2026/07/01</td><td>福島</td><td>FUTURE_LEAK_RACE</td><td>16</td><td>1</td>
          <td>C.ルメール</td><td>芝1800</td><td>良</td><td>1:46.0</td><td>-0.2</td>
          <td>2-2-1</td><td>35.0-34.5</td><td>33.9</td><td>476(+2)</td><td>2.1</td>
        </tr>
        <tr>
          <td>2026/05/10</td><td>東京</td><td>SAME_DAY_LEAK_RACE</td><td>16</td><td>2</td>
          <td>C.ルメール</td><td>芝2000</td><td>良</td><td>1:59.0</td><td>0.1</td>
          <td>3-3-3</td><td>35.5-34.0</td><td>33.5</td><td>474(0)</td><td>3.2</td>
        </tr>
        <tr>
          <td>2026/04/05</td><td>中山</td><td>VALID_PAST_RACE</td><td>14</td><td>1</td>
          <td>川田将雅</td><td>芝2000</td><td>稍</td><td>1:59.8</td><td>-0.1</td>
          <td>1-1-1</td><td>36.0-34.8</td><td>34.8</td><td>474(-2)</td><td>4.1</td>
        </tr>
      </table>
    </body></html>
    """
    http = _StaticHttp({"db.netkeiba.com/horse/2021109999/": horse_html})
    scraper = NetkeibaScraper(http_client=http)  # type: ignore[arg-type]

    race = RaceInfo(
        race_id="202605020611",
        race_date="20260510",
        venue="東京",
        race_no=11,
        race_name="テストS",
        horses=[HorseEntry(horse_id="2021109999", horse_no=1, frame_no=1, horse_name="テスト馬")],
    )
    enrich_race_from_horse_cache(race, tmp_path / "cache", scraper=scraper, allow_network=True)
    h = race.horses[0]
    assert h.sire == "ロードカナロア"
    assert h.damsire == "ディープインパクト"
    assert [r.race_name for r in h.past_runs] == ["VALID_PAST_RACE"]
    assert h.running_style == "逃げ"
    assert len(http.calls) == 1

    # Second enrichment uses disk cache with zero additional HTTP requests
    race2 = RaceInfo(
        race_id="202605020612",
        race_date="20260510",
        venue="東京",
        race_no=12,
        race_name="テスト2",
        horses=[HorseEntry(horse_id="2021109999", horse_no=1, frame_no=1, horse_name="テスト馬")],
    )
    enrich_race_from_horse_cache(race2, tmp_path / "cache", scraper=scraper, allow_network=True)
    assert len(http.calls) == 1
    assert [r.race_name for r in race2.horses[0].past_runs] == ["VALID_PAST_RACE"]
