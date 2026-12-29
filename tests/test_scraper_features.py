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


def test_parse_race_result_headers_scratched_and_wide_place_payouts() -> None:
    # Reordered headers + 取消 / 除外 / 中止 rows + <ul> and <br> multi-combo payouts
    html = """
    <html><body>
      <h1 class="RaceName">テスト記念</h1>
      <table id="All_Result_Table">
        <thead>
          <tr>
            <th>着順</th><th>枠</th><th>馬番</th><th>馬名</th>
            <th>人気</th><th>単勝オッズ</th><th>タイム</th><th>後3F</th><th>コーナー通過順</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>1</td><td>1</td><td>3</td><td>勝ち馬</td><td>2</td><td>4.2</td><td>1:33.5</td><td>33.8</td><td>3-3</td></tr>
          <tr><td>2</td><td>2</td><td>7</td><td>二着馬</td><td>1</td><td>2.1</td><td>1:33.7</td><td>33.6</td><td>5-4</td></tr>
          <tr><td>3</td><td>3</td><td>11</td><td>三着馬</td><td>5</td><td>12.0</td><td>1:33.9</td><td>34.0</td><td>2-2</td></tr>
          <tr><td>取消</td><td>4</td><td>5</td><td>取消馬</td><td>-</td><td>-</td><td></td><td></td><td></td></tr>
          <tr><td>除外</td><td>5</td><td>9</td><td>除外馬</td><td>-</td><td>-</td><td></td><td></td><td></td></tr>
          <tr><td>中止</td><td>6</td><td>12</td><td>中止馬</td><td>8</td><td>25.0</td><td></td><td></td><td>8-8</td></tr>
        </tbody>
      </table>
      <table class="Payout_Detail_Table">
        <tr>
          <th>単勝</th>
          <td class="Result"><div><span>3</span></div></td>
          <td class="Payout"><span>420円</span></td>
        </tr>
        <tr>
          <th>複勝</th>
          <td class="Result"><span>3</span><span></span><br><span>7</span><br><span>11</span></td>
          <td class="Payout"><span>180円</span><br><span>120円</span><br><span>340円</span></td>
        </tr>
        <tr>
          <th>ワイド</th>
          <td class="Result">
            <ul><li><span>3</span></li><li><span>7</span></li></ul>
            <ul><li><span>3</span></li><li><span>11</span></li></ul>
            <ul><li><span>7</span></li><li><span>11</span></li></ul>
          </td>
          <td class="Payout"><span>310円</span><br><span>980円</span><br><span>650円</span></td>
        </tr>
        <tr>
          <th>馬連</th>
          <td class="Result">3 - 7<br>3 - 11</td>
          <td class="Payout">580円<br>2,100円</td>
        </tr>
      </table>
    </body></html>
    """
    res = NetkeibaScraper.parse_race_result(html, "202605010111", "20260131")
    assert res is not None
    # 取消 (5) and 除外 (9) are scratched; 中止 (12) MUST NOT be scratched
    assert res.scratched_horses == [5, 9]
    assert [r["horse_no"] for r in res.finishing_order] == [3, 7, 11]
    assert res.finishing_order[0]["odds"] == 4.2
    assert res.finishing_order[0]["popularity"] == 2
    assert res.finishing_order[0]["time"] == "1:33.5"
    assert res.finishing_order[0]["last_3f"] == 33.8
    assert res.finishing_order[0]["passing_order"] == "3-3"

    # All 3 place payouts and all 3 wide combos must be captured cleanly
    assert res.payouts["単勝"] == [{"horses": [3], "payout": 420}]
    assert res.payouts["複勝"] == [
        {"horses": [3], "payout": 180},
        {"horses": [7], "payout": 120},
        {"horses": [11], "payout": 340},
    ]
    assert res.payouts["ワイド"] == [
        {"horses": [3, 7], "payout": 310},
        {"horses": [3, 11], "payout": 980},
        {"horses": [7, 11], "payout": 650},
    ]
    assert res.payouts["馬連"] == [
        {"horses": [3, 7], "payout": 580},
        {"horses": [3, 11], "payout": 2100},
    ]


def test_parse_race_result_wide_br_split() -> None:
    html = """
    <html><body>
      <table class="RaceTable01">
        <tr><th>着順</th><th>枠番</th><th>馬番</th><th>馬名</th></tr>
        <tr><td>1</td><td>1</td><td>2</td><td>A</td></tr>
        <tr><td>2</td><td>2</td><td>4</td><td>B</td></tr>
        <tr><td>3</td><td>3</td><td>6</td><td>C</td></tr>
      </table>
      <table class="Payout_Detail_Table">
        <tr>
          <th>ワイド</th>
          <td class="Result">2 - 4<br>2 - 6<br>4 - 6</td>
          <td class="Payout">240円<br>510円<br>790円</td>
        </tr>
      </table>
    </body></html>
    """
    res = NetkeibaScraper.parse_race_result(html, "202606010111", "20260110")
    assert res is not None
    assert res.payouts["ワイド"] == [
        {"horses": [2, 4], "payout": 240},
        {"horses": [2, 6], "payout": 510},
        {"horses": [4, 6], "payout": 790},
    ]


def test_parse_db_race_archive_records_scratched_horses() -> None:
    html = """
    <html><body>
      <div class="data_intro">
        <h1>テスト特別</h1>
        <p>芝右2000m / 天候 : 晴 / 芝 : 良 / 発走 : 15:30</p>
        <p class="smalltxt">2026年5月10日 2回東京6日目 3勝クラス</p>
      </div>
      <table class="race_table_01">
        <tr>
          <th>着順</th><th>枠番</th><th>馬番</th><th>馬名</th><th>性齢</th><th>斤量</th>
          <th>騎手</th><th>タイム</th><th>着差</th><th>通過</th><th>上り</th><th>単勝</th><th>人気</th><th>馬体重</th><th>調教師</th>
        </tr>
        <tr>
          <td>1</td><td>1</td><td>1</td><td>ホースA</td><td>牡4</td><td>57</td>
          <td>C.ルメール</td><td>1:59.0</td><td></td><td>2-2-2</td><td>33.5</td><td>2.0</td><td>1</td><td>480(+2)</td><td>木村哲也</td>
        </tr>
        <tr>
          <td>取消</td><td>2</td><td>4</td><td>ホースB</td><td>牝4</td><td>55</td>
          <td>川田将雅</td><td></td><td></td><td></td><td></td><td></td><td></td><td>計不</td><td>中内田充正</td>
        </tr>
        <tr>
          <td>除外</td><td>3</td><td>6</td><td>ホースC</td><td>牡4</td><td>57</td>
          <td>戸崎圭太</td><td></td><td></td><td></td><td></td><td></td><td></td><td>490(0)</td><td>国枝栄</td>
        </tr>
        <tr>
          <td>中止</td><td>4</td><td>8</td><td>ホースD</td><td>牡5</td><td>57</td>
          <td>横山武史</td><td></td><td></td><td>10-10</td><td></td><td>15.0</td><td>6</td><td>500(-4)</td><td>手塚貴久</td>
        </tr>
      </table>
      <table class="pay_table_01">
        <tr><th>単勝</th><td>1</td><td>200</td></tr>
      </table>
    </body></html>
    """
    race_info, race_result = NetkeibaScraper.parse_db_race_archive(html, "202605020611", "20260510")
    assert race_info is not None
    assert race_result is not None
    assert race_result.scratched_horses == [4, 6]
    # Pre-race RaceInfo must not leak any post-hoc scratched status label or field
    info_json = race_info.model_dump_json()
    assert "scratched_horses" not in info_json
    assert "取消" not in info_json
    assert "除外" not in info_json
    assert "中止" not in info_json

