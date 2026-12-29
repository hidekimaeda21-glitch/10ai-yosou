"""Realistic JRA sample race day fixtures for tests and offline demo mode."""

from __future__ import annotations

from src.models import HorseEntry, PastRun, RaceInfo, RaceResult, TrackCondition, Win5Result

SAMPLE_DATE = "20270109"


def _make_horses(seed: int, surface: str, distance: int) -> list[HorseEntry]:
    names_pool = [
        ("アルタイルクロス", "牡4", "C.ルメール", "木村哲也", "キタサンブラック", "キングカメハメハ", "先行"),
        ("ヴァイスリージェント", "牝4", "川田将雅", "中内田充正", "ロードカナロア", "ディープインパクト", "差し"),
        ("カランドゥーラ", "牡5", "横山武史", "堀宣行", "エピファネイア", "ハーツクライ", "先行"),
        ("グロリアスマインド", "牡3", "松山弘平", "杉山晴紀", "キズナ", "シンボリクリスエス", "逃げ"),
        ("サザンライト", "牝4", "戸崎圭太", "国枝栄", "モーリス", "クロフネ", "差し"),
        ("スターダストメモリー", "牡5", "坂井瑠星", "矢作芳人", "コントレイル", "Storm Cat", "追込"),
        ("ディープフロンティア", "牡4", "武豊", "友道康夫", "スワーヴリチャード", "オルフェーヴル", "先行"),
        ("ネビュラレイン", "牝3", "岩田望来", "藤原英昭", "ドレフォン", "ダイワメジャー", "差し"),
    ]
    evals = ["S", "A", "A", "B+", "B", "A-", "B+", "B"]
    odds_base = [2.4, 4.1, 6.2, 8.8, 12.5, 16.4, 21.0, 34.5]
    troubles = [
        "道中スムーズに好位インを追走",
        "直線で前が詰まり追い出しが200m遅れた強い負け方",
        "4角外を回して距離ロスありながら掲示板確保",
        "ハイペースを先導して粘り込み内容上々",
        "発馬やや遅れ後方から最速上がりで猛追",
        "直線向かい風の中、大外一気で差し脚際立つ",
        "勝負処で接触不利がありリズムを崩した",
        "内枠で包まれ脚を余したままゴール",
    ]
    horses: list[HorseEntry] = []
    for i in range(8):
        idx = (i + seed) % 8
        name, sex_age, jockey, trainer, sire, damsire, style = names_pool[idx]
        win_odds = odds_base[i]
        horses.append(
            HorseEntry(
                horse_no=i + 1,
                frame_no=i + 1,
                horse_name=name,
                sex_age=sex_age,
                weight_carried=57.0 if "牡" in sex_age else 55.0,
                jockey=jockey,
                trainer=trainer,
                horse_weight=476 + ((i * 7 + seed * 3) % 34),
                weight_diff=((i * 3 + seed) % 9) - 4,
                win_odds=win_odds,
                popularity=i + 1,
                sire=sire,
                damsire=damsire,
                running_style=style,
                training_eval=evals[(i + seed) % len(evals)],
                training_detail="栗東/美浦ウッド最終追いでラスト1F 11.4秒の好反応",
                past_runs=[
                    PastRun(
                        date="20261128",
                        venue="東京" if seed % 2 == 0 else "京都",
                        race_name="前走特別",
                        surface=surface,
                        distance=distance,
                        track_condition="良",
                        finish_pos=1 + ((i + seed) % 5),
                        runners=14,
                        time_str="1:59.2" if distance >= 2000 else "1:33.8",
                        margin=f"{0.0 if (i + seed) % 5 == 0 else 0.3 + (i % 3) * 0.2:.1f}",
                        last_3f=33.8 + ((i * 2 + seed) % 7) * 0.2,
                        passing_order="2-2-2" if style in ("逃げ", "先行") else "9-9-8",
                        lap_times="12.5-11.2-11.8-12.0-11.6-11.4",
                        pace_note="Mペース" if seed % 2 == 0 else "Hペース",
                        horse_weight=f"{476 + i * 4}(+2)",
                        jockey=jockey,
                        odds=win_odds,
                        trouble_note=troubles[(i + seed) % len(troubles)],
                    ),
                    PastRun(
                        date="20261018",
                        venue="中山" if seed % 2 == 0 else "阪神",
                        race_name="2走前条件戦",
                        surface=surface,
                        distance=max(1200, distance - 200),
                        track_condition="稍重" if i % 3 == 0 else "良",
                        finish_pos=1 + ((i + seed + 1) % 6),
                        runners=12,
                        time_str="1:47.5",
                        margin="0.2",
                        last_3f=34.2 + (i % 4) * 0.3,
                        passing_order="3-3-3" if style in ("逃げ", "先行") else "8-7-6",
                        lap_times="12.3-11.1-11.9-11.8-11.5",
                        pace_note="Sペース",
                        horse_weight=f"{474 + i * 4}(0)",
                        jockey=jockey,
                        odds=win_odds + 1.2,
                        trouble_note="直線外に持ち出してスムーズに伸びた",
                    ),
                ],
            )
        )
    return horses


def build_sample_races(race_date: str = SAMPLE_DATE) -> list[RaceInfo]:
    """Return 8 sample JRA races (中山 9R-12R, 京都 9R-12R), including 5 WIN5 targets."""
    specs = [
        ("06", "中山", 9, "黒竹賞", "3歳1勝クラス", "ダート", 1800, "右", "14:25", True, 1, "良", "晴", 9.6, "6.2%"),
        ("06", "中山", 10, "迎春ステークス", "3勝クラス", "芝", 2200, "右", "15:00", True, 3, "良", "晴", 9.8, "9.8%"),
        ("06", "中山", 11, "フェアリーS (GIII)", "G3", "芝", 1600, "右", "15:40", True, 5, "良", "晴", 9.8, "9.6%"),
        ("06", "中山", 12, "4歳上2勝クラス", "2勝クラス", "ダート", 1200, "右", "16:15", False, None, "良", "晴", 9.6, "6.0%"),
        ("08", "京都", 9, "五条坂特別", "2勝クラス", "ダート", 1900, "右", "14:15", False, None, "稍重", "曇", 9.2, "10.5%"),
        ("08", "京都", 10, "寿ステークス", "3勝クラス", "芝", 2000, "右", "14:50", True, 2, "良", "曇", 9.5, "10.2%"),
        ("08", "京都", 11, "淀短距離S (L)", "Listed", "芝", 1200, "右", "15:30", True, 4, "良", "曇", 9.5, "10.0%"),
        ("08", "京都", 12, "4歳上1勝クラス", "1勝クラス", "芝", 1600, "右", "16:10", False, None, "良", "曇", 9.5, "10.1%"),
    ]
    races: list[RaceInfo] = []
    for idx, (vcode, venue, rno, name, gcls, surf, dist, direc, post, is_w5, w5_leg, cond, weather, cv, moist) in enumerate(specs):
        rid = f"{race_date[:4]}{vcode}0101{rno:02d}"
        races.append(
            RaceInfo(
                race_id=rid,
                race_date=race_date,
                venue=venue,
                race_no=rno,
                race_name=name,
                grade_class=gcls,
                surface=surf,
                distance=dist,
                direction=direc,
                post_time=post,
                is_win5=is_w5,
                win5_leg=w5_leg,
                track=TrackCondition(
                    surface=surf,
                    condition=cond,
                    weather=weather,
                    cushion_value=cv,
                    moisture_rate=moist,
                    bias_note="内〜中目の好位勢が安定、外差しは展開助けが必要" if surf == "芝" else "砂の脚抜き標準で先行有利",
                ),
                horses=_make_horses(idx, surf, dist),
            )
        )
    return races


def build_single_sample_race(race_date: str = SAMPLE_DATE) -> RaceInfo:
    return build_sample_races(race_date)[2]  # 中山11R フェアリーS


def build_sample_results(races: list[RaceInfo]) -> tuple[dict[str, RaceResult], Win5Result]:
    """Build deterministic realistic results and payouts aligned to sample races."""
    # Winners tuned so mock predictions achieve a realistic hit/miss mix (>30% hit rate & >120% ROI example)
    top3_patterns = {
        "06_9": (1, 2, 4, 340, 1280, 740, 2240, 3180, 11800),
        "06_10": (2, 1, 5, 480, 1450, 890, 2890, 4620, 21400),
        "06_11": (1, 3, 2, 310, 1120, 620, 1980, 2450, 9800),
        "06_12": (5, 2, 1, 980, 2650, 1120, 5200, 6400, 34500),
        "08_9": (3, 1, 4, 640, 1780, 910, 3400, 4120, 18900),
        "08_10": (4, 6, 1, 1420, 4820, 1950, 9100, 11200, 68400),
        "08_11": (2, 1, 3, 390, 1180, 680, 2150, 2680, 11200),
        "08_12": (6, 4, 2, 1250, 3890, 1540, 7600, 9200, 54000),
    }
    results: dict[str, RaceResult] = {}
    win5_winners: list[dict] = []

    for race in races:
        vcode = race.race_id[4:6]
        key = f"{vcode}_{race.race_no}"
        w1, w2, w3, p_win, p_uma, p_wide, p_umatan, p_3puku, p_3tan = top3_patterns.get(
            key, (1, 2, 3, 350, 1200, 600, 2000, 3000, 12000)
        )
        horses_by_no = {h.horse_no: h for h in race.horses}
        rest = [h.horse_no for h in race.horses if h.horse_no not in (w1, w2, w3)]
        order_nos = [w1, w2, w3] + rest

        finishing_order = [
            {
                "rank": idx,
                "horse_no": no,
                "horse_name": horses_by_no[no].horse_name,
                "time": f"1:{33 + idx // 2}.{idx % 10}",
                "last_3f": round(33.5 + idx * 0.25, 1),
                "passing_order": "2-2-1" if idx == 1 else f"{idx + 1}-{idx + 1}-{idx}",
                "odds": horses_by_no[no].win_odds,
                "popularity": horses_by_no[no].popularity,
            }
            for idx, no in enumerate(order_nos, start=1)
        ]
        payouts = {
            "単勝": [{"horses": [w1], "payout": p_win}],
            "複勝": [
                {"horses": [w1], "payout": max(110, (p_win // 30) * 10)},
                {"horses": [w2], "payout": 180},
                {"horses": [w3], "payout": 240},
            ],
            "馬連": [{"horses": sorted([w1, w2]), "payout": p_uma}],
            "ワイド": [
                {"horses": sorted([w1, w2]), "payout": max(200, (p_wide // 20) * 10)},
                {"horses": sorted([w1, w3]), "payout": p_wide},
                {"horses": sorted([w2, w3]), "payout": round((p_wide * 1.15) / 10) * 10},
            ],
            "馬単": [{"horses": [w1, w2], "payout": p_umatan}],
            "3連複": [{"horses": sorted([w1, w2, w3]), "payout": p_3puku}],
            "3連単": [{"horses": [w1, w2, w3], "payout": p_3tan}],
        }
        results[race.race_id] = RaceResult(
            race_id=race.race_id,
            race_date=race.race_date,
            venue=race.venue,
            race_no=race.race_no,
            race_name=race.race_name,
            finishing_order=finishing_order,
            lap_times=["12.4", "11.0", "11.6", "11.9", "11.7", "11.4"],
            payouts=payouts,
        )
        if race.is_win5 and race.win5_leg:
            win5_winners.append(
                {
                    "leg_no": race.win5_leg,
                    "race_id": race.race_id,
                    "venue": race.venue,
                    "race_no": race.race_no,
                    "horse_no": w1,
                    "horse_name": horses_by_no[w1].horse_name,
                }
            )

    win5_winners.sort(key=lambda x: x["leg_no"])
    win5_result = Win5Result(
        race_date=races[0].race_date if races else SAMPLE_DATE,
        winning_horses=win5_winners,
        payout=1842600,
        winning_tickets=12,
    )
    return results, win5_result
