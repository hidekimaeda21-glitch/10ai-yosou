# 10AI予想（JRA マルチエージェント競馬・WIN5予想システム）

9体の専門AIと1体の議長AIによる「シンプル会議方式」で、JRA（各開催場 9R〜12R および WIN5対象5レース）の予想生成・自律購入判定（`BUY` / `SKIP`）・結果集計・自己進化（学習メモリ更新）を完全自動化する独立アプリです。

Googleスプレッドシートは使用せず、**GitHubリポジトリ内のJSONファイル** + **GitHub Actions** + **GitHub Pages（`docs/`）** だけで完結します。

## 目標KPIと自律方針
- **目標**: **的中率 30% 以上 / 回収率 120% 以上**
- **自律見送り機能**: 10AIが確信を持てるレースのみ `BUY`、優位性が不足するレースは `SKIP`（購入金額 ¥0）。
- **買い目の自律決定**: 券種・点数・金額配分は人間側で固定せず、議長AIが `単勝 / 複勝 / 馬連 / ワイド / 馬単 / 3連複 / 3連単` から最適配分を決定します。

## 10AI構成（シンプル会議方式）
1. 馬場・天候AI (`track_weather`)
2. 過去成績・タイムAI (`form_time`)
3. 血統AI (`pedigree`)
4. 展開・ペースAI (`pace_flow`)
5. 騎手・調教師AI (`jockey_trainer`)
6. コース・枠順AI (`course_draw`)
7. 調教・馬体AI (`training_body`)
8. オッズ・期待値AI (`odds_ev`)
9. レース映像再現AI (`race_replay`) — ラップタイム・通過順・上がり3F・不利メモのテキストから展開を再現し「強い負け方」を評価
10. **議長AI** — 9体のレポートと `data/learning_memory.json` を統合し、`BUY`/`SKIP`・自信度・予想印（◎○▲△☆）・推奨買い目・根拠要約をJSON出力

## WIN5予想
- 9R〜12Rと重複するWIN5対象レースは既存の10AI会議結果を共用（重複API呼び出しなし）。
- 予算別・点数別の **3プラン**（少点数プラン / 標準プラン / 広めプラン）を自動生成します。

## ディレクトリ構成
```text
.
├── .github/workflows/
│   ├── predict_eve.yml       # 金・土 18:00 JST（前日・枠順確定後）
│   ├── predict_morning.yml   # 土・日 07:30 JST（当日朝・最新馬場/オッズ反映）
│   └── settle_and_learn.yml  # 土・日 18:30 JST（結果取得＆振り返りAI学習）
├── data/                     # 正本JSONデータ（history/ に日付別履歴）
├── docs/                     # GitHub Pages 公開ディレクトリ
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   └── data/                 # Web配信用スナップショットJSON
├── src/
│   ├── config.py             # モデル・レート制限・定数
│   ├── models.py             # Pydantic v2 スキーマ
│   ├── storage.py            # アトミックJSON保存・docs/data公開
│   ├── gemini_client.py      # 無料枠レート制限・429指数バックオフ付きクライアント
│   ├── scraper.py            # 3秒以上間隔・エラーログ付きnetkeibaスクレイパー
│   ├── agents.py             # 10AI逐次会議エンジン
│   ├── win5.py               # WIN5データ共用＆3プラン生成
│   ├── settlement.py         # 払戻照合＆累積KPI集計
│   ├── learning.py           # 振り返りAI＆learning_memory.json更新
│   ├── sample_data.py        # テスト・デモ用サンプルデータ
│   └── main.py               # CLIエントリーポイント
├── tests/                    # pytest 自動テスト
└── requirements.txt
```

## セットアップ（GitHub）
1. リポジトリ **Settings → Secrets and variables → Actions** で以下を設定します。
   - **Secret**: `GEMINI_API_KEY`（Google AI Studio で取得した無料枠APIキー）
   - **Variables（任意）**:
     - `GEMINI_MODEL`（既定: `gemini-3.5-flash-lite` — 専門AI・振り返りAI用）
     - `GEMINI_CHAIR_MODEL`（既定: `gemini-3.8-flash` — 議長AI・WIN5プラン用）
2. リポジトリ **Settings → Pages** で以下を設定します。
   - Source: `Deploy from a branch`
   - Branch: `main` / Folder: `/docs`
3. 必要に応じて **Actions** タブから各ワークフローを `Run workflow`（手動実行 / `mock` チェック可）で動作確認できます。

## ローカル実行・テスト
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 自動テスト
.venv/bin/pytest -v

# サンプル1日分のフル動作確認（予想 → WIN5 → 結果 → 振り返り学習 → docs/data更新）
.venv/bin/python -m src.main demo

# 個別実行例
.venv/bin/python -m src.main predict --phase eve --date 20270109 --mock
.venv/bin/python -m src.main settle --date 20270109 --mock
.venv/bin/python -m src.main publish
```

## 無料枠レート制限・スクレイピング配慮
- **Gemini API**: 呼び出し間隔 `GEMINI_MIN_INTERVAL_SEC`（既定 4.5秒）を強制し、HTTP 429 / `RESOURCE_EXHAUSTED` / 5xx 時は `Retry-After` を尊重した指数バックオフ＋リトライを実施します。ログは `logs/gemini.log` に保存されます。
- **Web取得**: リクエスト間隔を **3.0秒以上（既定 3.2秒）** に強制し、失敗時はログ（`logs/scraper.log`）に記録して安全にスキップします。
