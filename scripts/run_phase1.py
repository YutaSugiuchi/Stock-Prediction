from __future__ import annotations

import argparse
import copy
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.swing.backtest.metrics import BacktestMetrics, compute_backtest_metrics, evaluate_acceptance
from src.swing.backtest.simulator import run_portfolio_simulation
from src.swing.backtest.walk_forward import generate_walk_forward_folds
from src.swing.config import AppConfig, PortfolioConfig, TargetConfig, load_config
from src.swing.data.earnings import apply_earnings_and_volatility_filter
from src.swing.data.storage import cache_exists, load_dataframe, save_dataframe
from src.swing.data.universe import apply_point_in_time_universe, summarize_universe_coverage
from src.swing.data.yfinance_provider import YFinanceMarketDataProvider
from src.swing.experiments.logger import ExperimentLogger
from src.swing.experiments.runner import generate_oos_walk_forward_signals
from src.swing.features.builder import build_features_and_targets, get_feature_columns
from src.swing.models.ensemble import combine_model_signals
from src.swing.models.lgbm_model import GlobalLGBMModel
from src.swing.models.lstm_model import GlobalLSTMModel

logger = logging.getLogger(__name__)


def _load_cached_base_data(cfg: AppConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    provider = YFinanceMarketDataProvider(cfg.data)
    if not cache_exists(provider.ohlcv_cache_path) or not cache_exists(provider.bench_raw_cache_path):
        raise FileNotFoundError(
            "Cached market data not found. Run `scripts/fetch_data.py` first."
        )

    ohlcv = load_dataframe(provider.ohlcv_cache_path)
    ohlcv["date"] = pd.to_datetime(ohlcv["date"]).dt.tz_localize(None).dt.normalize()
    trading_dates = ohlcv["date"].drop_duplicates().sort_values()

    start_str = trading_dates.min().strftime("%Y-%m-%d")
    end_str = trading_dates.max().strftime("%Y-%m-%d")
    bench = provider.fetch_benchmarks(
        start_date=start_str,
        end_date=end_str,
        trading_dates=trading_dates,
        force_refresh=False,
    )

    if cache_exists(provider.earnings_cache_path):
        earnings = load_dataframe(provider.earnings_cache_path)
    else:
        earnings = pd.DataFrame(columns=["code", "earnings_date", "source"])

    return ohlcv, bench, earnings


def _prepare_panel(
    ohlcv: pd.DataFrame,
    bench: pd.DataFrame,
    earnings: pd.DataFrame,
    cfg: AppConfig,
    target_cfg: TargetConfig,
) -> tuple[pd.DataFrame, list[str]]:
    pit = apply_point_in_time_universe(
        ohlcv,
        min_avg_turnover_jpy=cfg.data.min_avg_turnover_jpy,
        min_price_jpy=cfg.data.min_price_jpy,
        turnover_window_days=cfg.data.turnover_window_days,
        max_universe_size=cfg.data.target_universe_size,
    )
    ev = apply_earnings_and_volatility_filter(pit, earnings, cfg.earnings_filter)
    panel = build_features_and_targets(ev, bench, cfg.features, target_cfg)
    feat_cols = get_feature_columns(panel)
    return panel, feat_cols


def _apply_overheat_filter(
    signals_df: pd.DataFrame,
    panel_df: pd.DataFrame,
    max_sma_dev_20: float = 0.12,
    max_rsi_14: float = 0.78,
    min_nikkei_sma_dev_20: float = -0.05,
) -> pd.DataFrame:
    """Strictly causal post-score filter: avoid chasing overextended stocks or crash regimes."""
    cols = [c for c in ("date", "code", "sma_dev_20", "rsi_14", "nikkei_sma_dev_20") if c in panel_df.columns]
    merged = signals_df.merge(panel_df[cols], on=["date", "code"], how="left")
    keep = pd.Series(True, index=merged.index)
    if "sma_dev_20" in merged.columns:
        keep &= merged["sma_dev_20"].fillna(0.0) <= max_sma_dev_20
    if "rsi_14" in merged.columns:
        keep &= merged["rsi_14"].fillna(0.5) <= max_rsi_14
    if "nikkei_sma_dev_20" in merged.columns:
        keep &= merged["nikkei_sma_dev_20"].fillna(0.0) >= min_nikkei_sma_dev_20

    out = merged[["date", "code", "score"]].copy()
    out.loc[~keep, "score"] = 0.0
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 walk-forward backtests and hypothesis loop.")
    parser.add_argument("--config", default="config/default.yaml", help="Path to YAML config.")
    parser.add_argument("--initial-capital", type=float, default=None, help="Override initial capital JPY.")
    parser.add_argument("--skip-lstm", action="store_true", help="Skip LSTM training for quick dry-run.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    cfg = load_config(args.config)
    if args.initial_capital is not None:
        cfg.portfolio.initial_capital_jpy = float(args.initial_capital)
        cfg.validate()

    ohlcv, bench, earnings = _load_cached_base_data(cfg)
    logger.info(
        "Loaded cached data: %d OHLCV rows (%d codes), %d benchmark days, %d earnings rows",
        len(ohlcv),
        ohlcv["code"].nunique(),
        len(bench),
        len(earnings),
    )

    # ------------------------------------------------------------------
    # Build primary panel (5-day excess return > 0)
    # ------------------------------------------------------------------
    panel_5d, feat_cols = _prepare_panel(ohlcv, bench, earnings, cfg, cfg.target)
    cov = summarize_universe_coverage(panel_5d)
    logger.info("PIT dynamic universe stats: %s | features=%d", cov, len(feat_cols))

    all_dates = np.sort(panel_5d["date"].unique())
    folds = generate_walk_forward_folds(all_dates, cfg.walk_forward)
    if not folds:
        raise RuntimeError(
            f"No walk-forward folds generated for {len(all_dates)} trading days; adjust train_days/test_days."
        )

    oos_start = folds[0].test_start
    oos_end = folds[-1].test_end
    oos_period = f"{oos_start.strftime('%Y-%m-%d')} .. {oos_end.strftime('%Y-%m-%d')} ({len(folds)} folds)"
    logger.info("Walk-Forward OOS period: %s", oos_period)

    processed_dir = Path(cfg.data.processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    exp_logger = ExperimentLogger(cfg.data.experiments_dir)
    exp_logger.reset_logs()

    lgbm_params = dict(cfg.models.get("lgbm", {}))
    lstm_params = dict(cfg.models.get("lstm", {}))
    ens_cfg = dict(cfg.models.get("ensemble", {}))

    best_baseline: BacktestMetrics | None = None
    best_exp_id: str | None = None

    def evaluate_and_log(
        exp_id: str,
        model_name: str,
        hypothesis: str,
        params_summary: str,
        signals_df: pd.DataFrame,
        panel_for_sim: pd.DataFrame,
        port_cfg: PortfolioConfig,
        *,
        is_baseline: bool = False,
    ) -> tuple[BacktestMetrics, bool]:
        nonlocal best_baseline, best_exp_id
        sim = run_portfolio_simulation(
            market_df=panel_for_sim,
            signals_df=signals_df,
            cfg=port_cfg,
            start_date=oos_start,
            end_date=oos_end,
        )
        metrics = compute_backtest_metrics(sim)
        decision = evaluate_acceptance(
            metrics=metrics,
            criteria=cfg.acceptance_criteria,
            baseline=None if is_baseline else best_baseline,
        )
        exp_logger.record(
            exp_id=exp_id,
            model_name=model_name,
            hypothesis=hypothesis,
            params_summary=params_summary,
            metrics=metrics,
            decision=decision,
            is_baseline=is_baseline,
            oos_period=oos_period,
            sim_result=sim,
        )
        logger.info(
            "[%s] %s | Final=%s JPY (%s, CAGR=%+.2f%%) | MaxDD=%.2f%% | Sharpe=%.3f | PF=%.3f | Trades=%d | %s",
            exp_id,
            model_name,
            f"{metrics.final_equity_jpy:,.0f}",
            f"{metrics.net_profit_jpy:+,.0f}",
            metrics.cagr_pct,
            metrics.max_drawdown_pct,
            metrics.sharpe_ratio,
            metrics.profit_factor,
            metrics.total_trades,
            "ADOPT" if decision.accepted else f"REJECT ({'; '.join(decision.reasons)})",
        )
        if is_baseline or decision.accepted:
            # Track best accepted benchmark for subsequent hypothesis comparisons
            if best_baseline is None or decision.accepted:
                best_baseline = metrics
                best_exp_id = exp_id
        return metrics, decision.accepted

    # ------------------------------------------------------------------
    # Exp 01: Baseline Global LightGBM (5d excess return > 0)
    # ------------------------------------------------------------------
    lgbm_5d_cache = processed_dir / "oos_lgbm_5d_alpha.parquet"
    if cache_exists(lgbm_5d_cache):
        logger.info("Reusing cached OOS signals: %s", lgbm_5d_cache)
        lgbm_5d_signals = load_dataframe(lgbm_5d_cache)
    else:
        lgbm_5d_signals = generate_oos_walk_forward_signals(
            panel_df=panel_5d,
            feature_cols=feat_cols,
            folds=folds,
            model_factory=lambda: GlobalLGBMModel(
                params=lgbm_params,
                task_type="classification",
                purge_days=cfg.walk_forward.purge_days,
            ),
            label="Exp01-LGBM-5d",
        )
        save_dataframe(lgbm_5d_signals, lgbm_5d_cache, index=False)

    evaluate_and_log(
        exp_id="exp01_lgbm_baseline",
        model_name="Global LightGBM",
        hypothesis="全銘柄共通LightGBMベースライン (5日対日経超過リターン>0, 固定-8%損切/+12%利確/10日期限)",
        params_summary="target=excess_5d>0, sl=-8%, tp=+12%, hold=10d, th=0.52",
        signals_df=lgbm_5d_signals,
        panel_for_sim=panel_5d,
        port_cfg=cfg.portfolio,
        is_baseline=True,
    )

    # ------------------------------------------------------------------
    # Exp 02-04: Global PyTorch LSTM & LightGBM+LSTM Ensembles (5d)
    # ------------------------------------------------------------------
    lstm_5d_signals = pd.DataFrame()
    if not args.skip_lstm:
        lstm_5d_cache = processed_dir / "oos_lstm_5d_alpha.parquet"
        if cache_exists(lstm_5d_cache):
            logger.info("Reusing cached OOS signals: %s", lstm_5d_cache)
            lstm_5d_signals = load_dataframe(lstm_5d_cache)
        else:
            lstm_5d_signals = generate_oos_walk_forward_signals(
                panel_df=panel_5d,
                feature_cols=feat_cols,
                folds=folds,
                model_factory=lambda: GlobalLSTMModel(
                    params=lstm_params,
                    task_type="classification",
                    purge_days=cfg.walk_forward.purge_days,
                    random_seed=cfg.random_seed,
                ),
                sequence_lookback_days=int(lstm_params.get("seq_length", 20)),
                label="Exp02-LSTM-5d",
            )
            save_dataframe(lstm_5d_signals, lstm_5d_cache, index=False)

        evaluate_and_log(
            exp_id="exp02_lstm_5d",
            model_name="Global PyTorch LSTM",
            hypothesis="既存StockLSTMのリーク修正＆全銘柄共通化 (同一5日超過リターン・同一仮想口座条件)",
            params_summary=f"seq={lstm_params.get('seq_length', 20)}, hidden={lstm_params.get('hidden_size', 48)}, sl=-8%, tp=+12%, hold=10d",
            signals_df=lstm_5d_signals,
            panel_for_sim=panel_5d,
            port_cfg=cfg.portfolio,
        )

        ens_weighted = combine_model_signals(
            lgbm_5d_signals,
            lstm_5d_signals,
            lgbm_weight=float(ens_cfg.get("lgbm_weight", 0.6)),
            lstm_weight=float(ens_cfg.get("lstm_weight", 0.4)),
            agreement_mode="weighted",
        )
        evaluate_and_log(
            exp_id="exp03_ens_weighted",
            model_name="LGBM+LSTM (Weighted)",
            hypothesis="LightGBM(0.6)+LSTM(0.4)の加重平均アンサンブルでノイズ低減・ドローダウン抑制を検証",
            params_summary="w_lgbm=0.6, w_lstm=0.4, mode=weighted, th=0.52",
            signals_df=ens_weighted,
            panel_for_sim=panel_5d,
            port_cfg=cfg.portfolio,
        )

        ens_agree = combine_model_signals(
            lgbm_5d_signals,
            lstm_5d_signals,
            lgbm_weight=0.5,
            lstm_weight=0.5,
            agreement_mode="both_above_threshold",
            lgbm_min_score=float(ens_cfg.get("lgbm_min_score", 0.52)),
            lstm_min_score=float(ens_cfg.get("lstm_min_score", 0.52)),
        )
        evaluate_and_log(
            exp_id="exp04_ens_agreement",
            model_name="LGBM+LSTM (Agreement)",
            hypothesis="LightGBMとLSTMの両方が強気(>=0.52)で一致した銘柄のみ購入し勝率とPF改善を狙う",
            params_summary="mode=both_above_threshold(0.52), sl=-8%, tp=+12%, hold=10d",
            signals_df=ens_agree,
            panel_for_sim=panel_5d,
            port_cfg=cfg.portfolio,
        )

    # ------------------------------------------------------------------
    # Hypothesis Loop: Exit rules, Targets, Filters, and Best Ensemble
    # ------------------------------------------------------------------
    # Hyp 1: ATR Hybrid Stop-Loss + wider take-profit + 15d swing holding
    port_atr = copy.deepcopy(cfg.portfolio)
    port_atr.stop_loss_mode = "hybrid"
    port_atr.stop_loss_pct = 0.08
    port_atr.atr_stop_mult = 2.5
    port_atr.take_profit_pct = 0.15
    port_atr.max_holding_days = 15

    evaluate_and_log(
        exp_id="exp05_hyp_exit_atr_hybrid",
        model_name="Global LightGBM",
        hypothesis="仮説1: 銘柄別ボラ対応のハイブリッド逆指値(max(-8%, -2.5ATR))＋利確15%＋最大保有15日でリスクリワード改善",
        params_summary="target=excess_5d>0, sl=hybrid(-8%/2.5ATR), tp=+15%, hold=15d",
        signals_df=lgbm_5d_signals,
        panel_for_sim=panel_5d,
        port_cfg=port_atr,
    )

    # Hyp 2: Target = +3% return within 10 trading days (swing profit probability)
    target_3pct = TargetConfig(mode="return_threshold", horizon_days=10, threshold_return=0.03)
    panel_10d_3pct, feat_cols_10d = _prepare_panel(ohlcv, bench, earnings, cfg, target_3pct)
    wf_10d = copy.deepcopy(cfg.walk_forward)
    wf_10d.purge_days = max(cfg.walk_forward.purge_days, 10)
    folds_10d = generate_walk_forward_folds(all_dates, wf_10d)

    lgbm_10d_3pct_cache = processed_dir / "oos_lgbm_10d_3pct.parquet"
    if cache_exists(lgbm_10d_3pct_cache):
        logger.info("Reusing cached OOS signals: %s", lgbm_10d_3pct_cache)
        lgbm_10d_3pct_signals = load_dataframe(lgbm_10d_3pct_cache)
    else:
        lgbm_10d_3pct_signals = generate_oos_walk_forward_signals(
            panel_df=panel_10d_3pct,
            feature_cols=feat_cols_10d,
            folds=folds_10d,
            model_factory=lambda: GlobalLGBMModel(
                params=lgbm_params,
                task_type="classification",
                purge_days=wf_10d.purge_days,
            ),
            label="Exp06-LGBM-10d-3pct",
        )
        save_dataframe(lgbm_10d_3pct_signals, lgbm_10d_3pct_cache, index=False)

    port_3pct = copy.deepcopy(port_atr)
    port_3pct.min_score_threshold = 0.45
    evaluate_and_log(
        exp_id="exp06_hyp_target_10d_3pct",
        model_name="Global LightGBM",
        hypothesis="仮説2: 目的変数を『10営業日後+3%到達確率』に変更し、小幅勝ちではなく値幅期待値の高い銘柄を抽出",
        params_summary="target=ret_10d>=+3%, sl=hybrid(-8%/2.5ATR), tp=+15%, hold=15d, th=0.45",
        signals_df=lgbm_10d_3pct_signals,
        panel_for_sim=panel_10d_3pct,
        port_cfg=port_3pct,
    )

    # Hyp 3: Target = 10-day excess return regression (magnitude-aware ranking)
    target_reg = TargetConfig(mode="excess_return_reg", horizon_days=10)
    panel_10d_reg, feat_cols_reg = _prepare_panel(ohlcv, bench, earnings, cfg, target_reg)

    lgbm_10d_reg_cache = processed_dir / "oos_lgbm_10d_alpha_reg.parquet"
    if cache_exists(lgbm_10d_reg_cache):
        logger.info("Reusing cached OOS signals: %s", lgbm_10d_reg_cache)
        lgbm_10d_reg_signals = load_dataframe(lgbm_10d_reg_cache)
    else:
        lgbm_10d_reg_signals = generate_oos_walk_forward_signals(
            panel_df=panel_10d_reg,
            feature_cols=feat_cols_reg,
            folds=folds_10d,
            model_factory=lambda: GlobalLGBMModel(
                params=lgbm_params,
                task_type="regression",
                purge_days=wf_10d.purge_days,
            ),
            label="Exp07-LGBM-10d-AlphaReg",
        )
        save_dataframe(lgbm_10d_reg_signals, lgbm_10d_reg_cache, index=False)

    port_reg = copy.deepcopy(port_atr)
    port_reg.min_score_threshold = 0.55
    evaluate_and_log(
        exp_id="exp07_hyp_target_10d_alpha_reg",
        model_name="Global LightGBM (Reg)",
        hypothesis="仮説3: 目的変数を『10営業日後対日経超過リターン回帰』にし、勝率ではなく期待超過リターン幅で順位付け",
        params_summary="target=excess_10d_reg, sl=hybrid(-8%/2.5ATR), tp=+15%, hold=15d, th=0.55",
        signals_df=lgbm_10d_reg_signals,
        panel_for_sim=panel_10d_reg,
        port_cfg=port_reg,
    )

    # Hyp 4: Causal Overheat & Market Crash Regime Filter on 10d regression / 5d alpha
    filtered_reg_signals = _apply_overheat_filter(
        lgbm_10d_reg_signals,
        panel_10d_reg,
        max_sma_dev_20=0.10,
        max_rsi_14=0.75,
        min_nikkei_sma_dev_20=-0.04,
    )
    port_filt = copy.deepcopy(port_reg)
    port_filt.min_score_threshold = 0.58
    evaluate_and_log(
        exp_id="exp08_hyp_overheat_regime_filter",
        model_name="Global LightGBM (Reg+Filter)",
        hypothesis="仮説4: 急騰過熱株(20日乖離>10% or RSI>75)と日経急落レジーム(乖離<-4%)を回避し高確信度(>=0.58)に厳選",
        params_summary="target=excess_10d_reg, overheat_filter, sl=hybrid, tp=+15%, hold=15d, th=0.58",
        signals_df=filtered_reg_signals,
        panel_for_sim=panel_10d_reg,
        port_cfg=port_filt,
    )

    # Hyp 5: Rank-Average Ensemble of 10d Regression LightGBM + 5d/10d LSTM with overheat filter
    if not args.skip_lstm and not lstm_5d_signals.empty:
        ens_rank = combine_model_signals(
            lgbm_10d_reg_signals,
            lstm_5d_signals,
            lgbm_weight=0.65,
            lstm_weight=0.35,
            agreement_mode="rank_average",
        )
        ens_rank_filt = _apply_overheat_filter(
            ens_rank,
            panel_10d_reg,
            max_sma_dev_20=0.10,
            max_rsi_14=0.75,
            min_nikkei_sma_dev_20=-0.04,
        )
        port_ens = copy.deepcopy(port_atr)
        port_ens.min_score_threshold = 0.88  # Top 12% cross-sectional rank consensus
        evaluate_and_log(
            exp_id="exp09_hyp_rank_ensemble_filtered",
            model_name="LGBM(10dReg)+LSTM (RankEns+Filter)",
            hypothesis="仮説5: 10日超過リターン回帰LGBM(0.65)＋LSTM(0.35)の日次順位アンサンブル上位12%＋過熱・急落回避",
            params_summary="mode=rank_average(0.65/0.35), rank_th=0.88, overheat_filter, sl=hybrid, tp=+15%, hold=15d",
            signals_df=ens_rank_filt,
            panel_for_sim=panel_10d_reg,
            port_cfg=port_ens,
        )

    # ------------------------------------------------------------------
    # Round 2 Hypotheses (addressing MaxDD vs Trade-Count tradeoff cleanly)
    # ------------------------------------------------------------------
    # Hyp 6: Exp08's overheat/crash filter on 10d Alpha Regression at natural threshold 0.55 (>=30 trades)
    port_reg_filt_55 = copy.deepcopy(port_reg)
    port_reg_filt_55.min_score_threshold = 0.55
    evaluate_and_log(
        exp_id="exp10_hyp_10d_reg_filter_th55",
        model_name="Global LightGBM (10dReg+Filter)",
        hypothesis="仮説6: Exp08の過熱・急落回避フィルターを維持しつつ閾値を0.55へ戻し、十分なトレード回数(>=30回)と低DDの両立を検証",
        params_summary="target=excess_10d_reg, overheat_filter(sma<=10%,rsi<=75,nk>=-4%), sl=hybrid, tp=+15%, hold=15d, th=0.55",
        signals_df=filtered_reg_signals,
        panel_for_sim=panel_10d_reg,
        port_cfg=port_reg_filt_55,
    )

    # Hyp 7: 10d +3% probability target + overheat/crash filter at natural threshold 0.40
    filtered_3pct_signals = _apply_overheat_filter(
        lgbm_10d_3pct_signals,
        panel_10d_3pct,
        max_sma_dev_20=0.10,
        max_rsi_14=0.75,
        min_nikkei_sma_dev_20=-0.04,
    )
    port_3pct_filt = copy.deepcopy(port_atr)
    port_3pct_filt.min_score_threshold = 0.40
    evaluate_and_log(
        exp_id="exp11_hyp_10d_3pct_filter_th40",
        model_name="Global LightGBM (10d+3%+Filter)",
        hypothesis="仮説7: 10日後+3%到達確率モデルに過熱・急落回避フィルターと閾値0.40を適用し30回以上での安定収益を検証",
        params_summary="target=ret_10d>=+3%, overheat_filter, sl=hybrid, tp=+15%, hold=15d, th=0.40",
        signals_df=filtered_3pct_signals,
        panel_for_sim=panel_10d_3pct,
        port_cfg=port_3pct_filt,
    )

    # Hyp 8: Agreement Ensemble of LGBM(10dReg) + LSTM(5d) + overheat/crash filter
    if not args.skip_lstm and not lstm_5d_signals.empty:
        ens_agree_reg = combine_model_signals(
            lgbm_10d_reg_signals,
            lstm_5d_signals,
            lgbm_weight=0.65,
            lstm_weight=0.35,
            agreement_mode="both_above_threshold",
            lgbm_min_score=0.54,
            lstm_min_score=0.50,
        )
        ens_agree_reg_filt = _apply_overheat_filter(
            ens_agree_reg,
            panel_10d_reg,
            max_sma_dev_20=0.10,
            max_rsi_14=0.75,
            min_nikkei_sma_dev_20=-0.04,
        )
        port_agree_reg = copy.deepcopy(port_atr)
        port_agree_reg.min_score_threshold = 0.52
        evaluate_and_log(
            exp_id="exp12_hyp_ens_agree_10dreg_lstm",
            model_name="LGBM(10dReg)+LSTM (Agree+Filter)",
            hypothesis="仮説8: 10日超過リターン回帰LGBM(>=0.54)とLSTM(>=0.50)の一致時のみ買い＋過熱・急落回避フィルター",
            params_summary="mode=both_above(lgbm>=0.54,lstm>=0.50), overheat_filter, sl=hybrid, tp=+15%, hold=15d",
            signals_df=ens_agree_reg_filt,
            panel_for_sim=panel_10d_reg,
            port_cfg=port_agree_reg,
        )

    logger.info("=" * 80)
    logger.info("Phase 1 experiment suite completed. Best accepted experiment: %s", best_exp_id)
    logger.info("Logs saved to: %s and %s", exp_logger.csv_path, exp_logger.md_path)


if __name__ == "__main__":
    main()
