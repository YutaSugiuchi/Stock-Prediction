# 日本株スイングトレード支援AI ＆ 仮想口座検証システム (Phase 1)

## 概要
日本株の中期・短期スイングトレード（数日〜数週間）を対象に、データリークを排除したウォークフォワード検証と現実的な仮想資金シミュレーター（SBI証券 S株 1株単位・往復コスト0.3%・翌営業日始値約定・逆指値/利確/タイムストップ）で定量モデルを比較・改善するための基盤です。

## ディレクトリ構成
- `config/default.yaml`: 初期資金（50万円等）、ポジション管理、往復コスト、ウォークフォワード、モデル、採否4基準の設定
- `src/swing/data/`:
  - `provider.py`: `MarketDataProvider` 抽象インターフェース（将来 J-Quants API 等へ差し替え可能）
  - `yfinance_provider.py`: JPX上場銘柄一覧 + `yfinance` 実装（Parquetローカルキャッシュ・レート制限制御・米国指標の時差シフト）
  - `sanitizer.py`: 分割調整済みOHLC (`auto_adjust=True`) の欠損・異常スパイクサニタイズ
  - `universe.py`: 各営業日時点の直近20日平均売買代金 ≧ 5億円・株価 ≧ 500円によるポイント・イン・タイム動的ユニバース抽出
  - `earnings.py`: 決算前後2営業日除外 ＋ 取得不可期間の代替異常ギャップ・ボラティリティ回避フィルター
- `src/swing/features/builder.py`: 銘柄間比較可能な55種の正規化特徴量と翌営業日始値基準ターゲット
- `src/swing/backtest/`:
  - `walk_forward.py`: Purge期間付き時系列ウォークフォワード分割
  - `simulator.py`: 仮想資金ポートフォリオ・シミュレーター
  - `metrics.py`: 年率リターン・最大DD・Sharpe・PF・トレード数と採否4基準の自動判定
- `src/swing/models/`: 全銘柄共通 LightGBM (`lgbm_model.py`)、リーク修正＆全銘柄共通 PyTorch LSTM (`lstm_model.py`)、アンサンブル (`ensemble.py`)
- `src/swing/experiments/`: ウォークフォワード実行エンジンと CSV / Markdown 実験ログ記録
- `scripts/fetch_data.py`: JPX + `yfinance` データ取得＆キャッシュ更新CLI
- `scripts/run_phase1.py`: Phase 1 モデル比較・仮説検証ループ実行CLI
- `tests/`: データリーク防止・仮想口座約定・決算フィルターの自動ユニットテスト

## 実行方法（`venv2` 使用）

```powershell
# 1. ユニットテスト実行（データリーク・約定条件・決算フィルター検証）
.\venv2\Scripts\python.exe -m pytest -v tests/

# 2. データ取得＆Parquetローカルキャッシュ更新
.\venv2\Scripts\python.exe scripts\fetch_data.py

# 3. Phase 1 バックテスト・モデル比較・仮説検証ループ実行
.\venv2\Scripts\python.exe scripts\run_phase1.py

# 初期資金を変更して試す場合（例: 30万円）
.\venv2\Scripts\python.exe scripts\run_phase1.py --initial-capital 300000

# 4. Phase 2 日次スクリーニング ＆ 悪材料Veto ＆ Discord通知
# 初回のみ .env に GEMINI_API_KEY / DISCORD_WEBHOOK_URL を記入
.\venv2\Scripts\python.exe scripts\run_phase2.py --dry-run   # ローカル確認（Discord未送信）
.\venv2\Scripts\python.exe scripts\run_phase2.py             # 本番通知

# 5. Phase 3 1ヶ月リアルタイム試運転（自作ペーパートレード仮想口座）
# 毎日大引け後に1回実行（市場データ差分更新 → 仮想約定/損切り更新 → Phase 2 Veto通知 → 日次口座レポート）
.\venv2\Scripts\python.exe scripts\run_daily_paper.py --dry-run   # ローカル試運転
.\venv2\Scripts\python.exe scripts\run_daily_paper.py             # 本番稼働

# Windowsタスクスケジューラへ平日15:45自動実行を登録（ローカル運用の場合）
.\scripts\register_windows_task.ps1
# 解除する場合
.\scripts\register_windows_task.ps1 -Unregister

# 6. GitHub Actions クラウド自動実行（PC不要・平日1日3回：09:25 / 15:00 / 15:50 JST）
# - ワークフロー:
#   - .github/workflows/intraday_alerts.yml (09:25 寄り付き＆異常ギャップ・逆指値監視 / 15:00 引け前急変監視)
#   - .github/workflows/daily_paper_trade.yml (15:50 大引け確定・SQLite仮想口座更新・Veto＆チャート通知・日次レポート)
# - 土日および日本の祝日・年末年始は自動スキップされます。
# - GitHub リポジトリ Settings -> Secrets and variables -> Actions に以下を登録:
#   - GEMINI_API_KEY
#   - DISCORD_WEBHOOK_URL
```

## 出力先一覧
- Phase 1 実験ログ: `data/experiments/experiments_log.md`, `phase1_final_adoption.md`, `trades_4a_hl25_500k_p30_readable.md`
- Phase 2 日次出力: `data/notifications/<YYYY-MM-DD>/phase2_report.md`, `phase2_report.json`, `chart_<code>_<date>.png`
- Phase 3 仮想口座台帳: `data/paper_trade/paper_account.sqlite3`, `positions.csv`, `trades.csv`, `daily_snapshots.csv`, `reports/daily_report_<YYYY-MM-DD>.md`
