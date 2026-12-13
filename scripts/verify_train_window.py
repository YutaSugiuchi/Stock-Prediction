from __future__ import annotations

import argparse
import copy
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_phase1 import _apply_overheat_filter, _prepare_panel
from src.swing.backtest.metrics import BacktestMetrics, compute_backtest_metrics, evaluate_acceptance
from src.swing.backtest.simulator import SimulationResult, run_portfolio_simulation
from src.swing.backtest.threshold import apply_causal_rolling_quantile_threshold
from src.swing.backtest.walk_forward import WalkForwardFold, generate_walk_forward_folds
from src.swing.config import AppConfig, TargetConfig, load_config
from src.swing.data.storage import cache_exists, load_dataframe, save_dataframe
from src.swing.data.yfinance_provider import YFinanceMarketDataProvider
from src.swing.experiments.runner import generate_oos_walk_forward_signals
from src.swing.models.lgbm_model import GlobalLGBMModel

logger = logging.getLogger(__name__)


def _fetch_or_load_10y_data(cfg: AppConfig, force_refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Download/cache 10-year OHLCV and benchmarks for the existing 450 candidate pool
    without touching the original 5-year cache files.
    """
    base_provider = YFinanceMarketDataProvider(cfg.data)
    if not cache_exists(base_provider.pool_cache_path):
        raise FileNotFoundError("candidate_pool cache not found. Run scripts/fetch_data.py first.")

    pool = load_dataframe(base_provider.pool_cache_path)
    codes = pool["code"].astype(str).tolist()

    # Dedicated 10y provider pointing to separate cache files
    cfg_10y = copy.deepcopy(cfg.data)
    cfg_10y.lookback_years = 10
    p10 = YFinanceMarketDataProvider(cfg_10y)
    p10.ohlcv_cache_path = Path(cfg.data.raw_dir) / "ohlcv_10y.parquet"
    p10.bench_raw_cache_path = Path(cfg.data.raw_dir) / "benchmarks_raw_10y.parquet"

    end_dt = datetime.now().date()
    start_dt = end_dt - timedelta(days=int(10 * 365.25) + 45)
    start_str = start_dt.strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")

    ohlcv_10y = p10.fetch_daily_ohlcv(
        codes=codes,
        start_date=start_str,
        end_date=end_str,
        force_refresh=force_refresh,
    )
    ohlcv_10y["date"] = pd.to_datetime(ohlcv_10y["date"]).dt.tz_localize(None).dt.normalize()
    trading_dates = ohlcv_10y["date"].drop_duplicates().sort_values()

    bench_10y = p10.fetch_benchmarks(
        start_date=start_str,
        end_date=end_str,
        trading_dates=trading_dates,
        force_refresh=force_refresh,
    )
    if cache_exists(base_provider.earnings_cache_path):
        earnings = load_dataframe(base_provider.earnings_cache_path)
    else:
        earnings = pd.DataFrame(columns=["code", "earnings_date", "source"])

    return ohlcv_10y, bench_10y, earnings


def _build_aligned_folds(
    all_dates_10y: np.ndarray,
    ref_folds_5y: list[WalkForwardFold],
    mode: str,
    rolling_train_days: int = 1225,
) -> list[WalkForwardFold]:
    """Construct folds that share the EXACT same OOS test windows as `ref_folds_5y`,
    varying ONLY the training window length/mode.
    """
    dates = pd.DatetimeIndex(all_dates_10y).tz_localize(None).normalize().drop_duplicates().sort_values()
    date_to_idx = {pd.Timestamp(d): i for i, d in enumerate(dates)}

    out: list[WalkForwardFold] = []
    for rf in ref_folds_5y:
        te_start_i = date_to_idx[rf.test_start]
        te_end_i = date_to_idx[rf.test_end]
        tr_end_i = te_start_i - rf.purge_days - 1

        if mode == "expanding_5y":
            tr_start_i = date_to_idx[rf.train_start]
        elif mode == "rolling_5y":
            tr_start_i = max(0, tr_end_i - rolling_train_days + 1)
        elif mode == "expanding_10y":
            tr_start_i = 0
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        out.append(
            WalkForwardFold(
                fold_id=rf.fold_id,
                train_start=pd.Timestamp(dates[tr_start_i]),
                train_end=pd.Timestamp(dates[tr_end_i]),
                test_start=rf.test_start,
                test_end=rf.test_end,
                n_train_days=tr_end_i - tr_start_i + 1,
                n_test_days=rf.n_test_days,
                purge_days=rf.purge_days,
            )
        )
    return out


def _yearly_str(sim: SimulationResult) -> str:
    if sim.trades.empty:
        return "no trades"
    tr = sim.trades.copy()
    tr["year"] = pd.to_datetime(tr["entry_date"]).dt.year
    agg = tr.groupby("year")["pnl_jpy"].agg(["count", "sum"])
    return " / ".join(f"{yr}:{int(r['count'])}({r['sum']:+,.0f})" for yr, r in agg.iterrows())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare 5y Expanding vs 10y Rolling-5y vs 10y Expanding on the EXACT same OOS period."
    )
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--fetch-only", action="store_true", help="Only download/cache 10y data.")
    parser.add_argument("--force-refresh", action="store_true")
    parser.add_argument("--retrain", action="store_true", help="Ignore cached OOS signals and retrain.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    cfg = load_config(args.config)

    ohlcv_10y, bench_10y, earnings = _fetch_or_load_10y_data(cfg, force_refresh=args.force_refresh)
    logger.info(
        "10y OHLCV ready: %d rows, %d tickers (%s .. %s)",
        len(ohlcv_10y),
        ohlcv_10y["code"].nunique(),
        ohlcv_10y["date"].min().strftime("%Y-%m-%d"),
        ohlcv_10y["date"].max().strftime("%Y-%m-%d"),
    )
    if args.fetch_only:
        return

    # Reference 5-year OOS folds (identical to Phase 1)
    base_provider = YFinanceMarketDataProvider(cfg.data)
    ohlcv_5y = load_dataframe(base_provider.ohlcv_cache_path)
    dates_5y = np.sort(pd.to_datetime(ohlcv_5y["date"]).dt.tz_localize(None).dt.normalize().unique())
    wf_10d = copy.deepcopy(cfg.walk_forward)
    wf_10d.purge_days = max(cfg.walk_forward.purge_days, 10)
    ref_folds = generate_walk_forward_folds(dates_5y, wf_10d)
    oos_start, oos_end = ref_folds[0].test_start, ref_folds[-1].test_end
    logger.info(
        "Shared OOS test period across all regimes: %s .. %s (%d folds)",
        oos_start.strftime("%Y-%m-%d"),
        oos_end.strftime("%Y-%m-%d"),
        len(ref_folds),
    )

    # Build 10-year feature panel once (strictly causal per day)
    target_reg = TargetConfig(mode="excess_return_reg", horizon_days=10)
    panel_10y, feat_cols = _prepare_panel(ohlcv_10y, bench_10y, earnings, cfg, target_reg)
    all_dates_10y = np.sort(panel_10y["date"].unique())

    processed_dir = Path(cfg.data.processed_dir)
    lgbm_params = dict(cfg.models.get("lgbm", {}))

    regimes = [
        ("A_5y_expanding", "expanding_5y", "現行 5年データ Expanding (初回2.0年→4.8年)"),
        ("B_10y_rolling_5y", "rolling_5y", "10年データ Rolling 5年 (常に直近5.0年=1225日)"),
        ("C_10y_expanding", "expanding_10y", "10年データ Expanding (初回7.0年→9.8年)"),
    ]

    # Common adopted risk management (Exp10)
    port_base = copy.deepcopy(cfg.portfolio)
    port_base.stop_loss_mode = "hybrid"
    port_base.stop_loss_pct = 0.08
    port_base.atr_stop_mult = 2.5
    port_base.take_profit_pct = 0.15
    port_base.max_holding_days = 15

    summary_rows: list[dict] = []

    for key, mode, desc in regimes:
        folds = _build_aligned_folds(all_dates_10y, ref_folds, mode=mode, rolling_train_days=1225)
        tr_span = f"{folds[0].n_train_days}d -> {folds[-1].n_train_days}d"
        logger.info("=== Regime %s (%s) | Train days: %s ===", key, desc, tr_span)

        cache_path = processed_dir / f"oos_lgbm_10d_reg_{key}.parquet"
        if not args.retrain and cache_exists(cache_path):
            logger.info("Reusing cached OOS signals: %s", cache_path)
            oos_sig = load_dataframe(cache_path)
        else:
            oos_sig = generate_oos_walk_forward_signals(
                panel_df=panel_10y,
                feature_cols=feat_cols,
                folds=folds,
                model_factory=lambda: GlobalLGBMModel(
                    params=lgbm_params,
                    task_type="regression",
                    purge_days=wf_10d.purge_days,
                ),
                label=f"LGBM-10dReg-{key}",
            )
            save_dataframe(oos_sig, cache_path, index=False)

        filtered = _apply_overheat_filter(
            oos_sig,
            panel_10y,
            max_sma_dev_20=0.10,
            max_rsi_14=0.75,
            min_nikkei_sma_dev_20=-0.04,
        )

        # Evaluate 3 threshold policies on the identical OOS period
        eval_configs = [
            ("Fixed th=0.55", None),
            ("Dynamic q=0.995", 0.995),
            ("Dynamic q=0.985", 0.985),
        ]

        for pol_name, q in eval_configs:
            port_cfg = copy.deepcopy(port_base)
            if q is None:
                sig_in = filtered
                port_cfg.min_score_threshold = 0.55
            else:
                dyn_df = apply_causal_rolling_quantile_threshold(
                    filtered,
                    panel_10y,
                    quantile=q,
                    lookback_days=60,
                    min_floor_score=0.50,
                    universe_only=True,
                )
                sig_in = dyn_df[["date", "code", "score"]]
                port_cfg.min_score_threshold = 1e-6

            sim = run_portfolio_simulation(panel_10y, sig_in, port_cfg, oos_start, oos_end)
            m: BacktestMetrics = compute_backtest_metrics(sim)
            dec = evaluate_acceptance(m, cfg.acceptance_criteria, baseline=None)
            row = {
                "regime": key,
                "desc": desc,
                "train_days": tr_span,
                "policy": pol_name,
                "status": "PASS" if dec.accepted else "FAIL",
                "final_jpy": m.final_equity_jpy,
                "net_profit_jpy": m.net_profit_jpy,
                "cagr_pct": m.cagr_pct,
                "max_dd_pct": m.max_drawdown_pct,
                "sharpe": m.sharpe_ratio,
                "pf": m.profit_factor,
                "trades": m.total_trades,
                "win_rate_pct": m.win_rate_pct,
                "yearly": _yearly_str(sim),
            }
            summary_rows.append(row)
            logger.info(
                "[%s | %s] %s | Final=%s (%s, CAGR=%+.2f%%) | MaxDD=%.2f%% | Sharpe=%.3f | PF=%.3f | Trades=%d | %s",
                key,
                pol_name,
                row["status"],
                f"{m.final_equity_jpy:,.0f}",
                f"{m.net_profit_jpy:+,.0f}",
                m.cagr_pct,
                m.max_drawdown_pct,
                m.sharpe_ratio,
                m.profit_factor,
                m.total_trades,
                row["yearly"],
            )

    # Save comparison Markdown report
    out_md = Path(cfg.data.experiments_dir) / "train_window_comparison.md"
    lines = [
        "# 学習期間比較検証（5年 Expanding vs 10年 Rolling 5年 vs 10年 Expanding）",
        "",
        f"- 共通 OOS テスト期間: `{oos_start.strftime('%Y-%m-%d')} .. {oos_end.strftime('%Y-%m-%d')}` (12 Folds / 全パターン完全同一)",
        f"- 初期仮想資金: `{port_base.initial_capital_jpy:,.0f}円` / モデル: Global LightGBM (10日対日経超過リターン回帰 + 過熱/急落回避 + ハイブリッドATR逆指値)",
        "",
        "| 学習方式 | 学習日数 (Fold1→12) | 閾値方式 | 判定 | 最終資産 | 純損益 | CAGR | MaxDD | Sharpe | PF | 回数 | 勝率 | 年別内訳 (年:回数(損益)) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in summary_rows:
        lines.append(
            f"| `{r['regime']}` | `{r['train_days']}` | {r['policy']} | **{r['status']}** | "
            f"{r['final_jpy']:,.0f} | {r['net_profit_jpy']:+,.0f} | {r['cagr_pct']:+.2f}% | "
            f"{r['max_dd_pct']:.2f}% | {r['sharpe']:.3f} | {r['pf']:.3f} | "
            f"{r['trades']} | {r['win_rate_pct']:.1f}% | {r['yearly']} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Saved comparison report to %s", out_md)


if __name__ == "__main__":
    main()
