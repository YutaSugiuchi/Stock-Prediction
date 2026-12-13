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

from scripts.run_phase1 import _apply_overheat_filter, _prepare_panel
from scripts.verify_train_window import _build_aligned_folds, _fetch_or_load_10y_data, _yearly_str
from src.swing.backtest.metrics import BacktestMetrics, compute_backtest_metrics, evaluate_acceptance
from src.swing.backtest.simulator import SimulationResult, run_portfolio_simulation
from src.swing.backtest.threshold import apply_causal_rolling_quantile_threshold
from src.swing.backtest.walk_forward import generate_walk_forward_folds
from src.swing.config import PortfolioConfig, TargetConfig, load_config
from src.swing.data.storage import cache_exists, load_dataframe, save_dataframe
from src.swing.data.yfinance_provider import YFinanceMarketDataProvider
from src.swing.experiments.runner import generate_oos_walk_forward_signals
from src.swing.models.lgbm_model import GlobalLGBMModel

logger = logging.getLogger(__name__)


def _daily_zscore_blend(
    sig_long: pd.DataFrame,
    sig_mid: pd.DataFrame,
    w_long: float = 0.6,
    w_mid: float = 0.4,
) -> pd.DataFrame:
    """Blend two OOS signal frames using strictly same-day cross-sectional Z-scores,
    then map through sigmoid so downstream rolling-quantile thresholds remain scale-consistent.
    """
    m = pd.merge(
        sig_long[["date", "code", "score"]].rename(columns={"score": "s_long"}),
        sig_mid[["date", "code", "score"]].rename(columns={"score": "s_mid"}),
        on=["date", "code"],
        how="inner",
    )
    if m.empty:
        return pd.DataFrame(columns=["date", "code", "score"])

    def _z(col: pd.Series) -> pd.Series:
        mu = col.mean()
        sd = col.std(ddof=0)
        if not np.isfinite(sd) or sd < 1e-12:
            return pd.Series(0.0, index=col.index)
        return ((col - mu) / sd).clip(-5.0, 5.0)

    z_long = m.groupby("date")["s_long"].transform(_z)
    z_mid = m.groupby("date")["s_mid"].transform(_z)
    z_blend = w_long * z_long + w_mid * z_mid
    m["score"] = 1.0 / (1.0 + np.exp(-z_blend))
    return m[["date", "code", "score"]].reset_index(drop=True)


def _exit_reason_summary(sim: SimulationResult) -> str:
    if sim.trades.empty:
        return "-"
    vc = sim.trades["exit_reason"].value_counts()
    sl = int(vc.get("stop_loss", 0) + vc.get("stop_loss_gap", 0))
    tp = int(vc.get("take_profit", 0) + vc.get("take_profit_gap", 0))
    tr = int(vc.get("trailing_stop", 0) + vc.get("trailing_stop_gap", 0))
    ts = int(vc.get("time_stop", 0))
    return f"SL:{sl}/TP:{tp}/TR:{tr}/TS:{ts}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare Baseline (10y Exp) vs (1) Time-Decay, (2) 10y+5y Ensemble, (3) Trailing Stop, (4) Time-Decay + Trailing Stop."
    )
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--quantile", type=float, default=0.995, help="Dynamic quantile (default: 0.995).")
    parser.add_argument("--window", type=int, default=60, help="Dynamic threshold lookback window (default: 60).")
    parser.add_argument("--half-life-years", type=float, default=2.5, help="Time-decay half-life in years (default: 2.5).")
    parser.add_argument("--trail-act", type=float, default=0.08, help="Trailing stop activation gain (default: 0.08).")
    parser.add_argument("--trail-pct", type=float, default=0.06, help="Trailing stop pullback pct (default: 0.06).")
    parser.add_argument("--trail-max-hold", type=int, default=20, help="Max holding days with trailing stop (default: 20).")
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    cfg = load_config(args.config)

    # Load cached 10y OHLCV & benchmarks (already fetched)
    ohlcv_10y, bench_10y, earnings = _fetch_or_load_10y_data(cfg, force_refresh=False)

    # Build identical 12 OOS folds as Phase 1
    base_provider = YFinanceMarketDataProvider(cfg.data)
    ohlcv_5y = load_dataframe(base_provider.ohlcv_cache_path)
    dates_5y = np.sort(pd.to_datetime(ohlcv_5y["date"]).dt.tz_localize(None).dt.normalize().unique())
    wf_10d = copy.deepcopy(cfg.walk_forward)
    wf_10d.purge_days = max(cfg.walk_forward.purge_days, 10)
    ref_folds = generate_walk_forward_folds(dates_5y, wf_10d)
    oos_start, oos_end = ref_folds[0].test_start, ref_folds[-1].test_end

    target_reg = TargetConfig(mode="excess_return_reg", horizon_days=10)
    panel_10y, feat_cols = _prepare_panel(ohlcv_10y, bench_10y, earnings, cfg, target_reg)
    all_dates_10y = np.sort(panel_10y["date"].unique())
    folds_10y = _build_aligned_folds(all_dates_10y, ref_folds, mode="expanding_10y")
    folds_5y = _build_aligned_folds(all_dates_10y, ref_folds, mode="expanding_5y")

    processed_dir = Path(cfg.data.processed_dir)
    lgbm_params = dict(cfg.models.get("lgbm", {}))

    # Reuse or generate C_10y_expanding & A_5y_expanding signals
    def get_or_train(cache_name: str, folds, half_life_days: float | None, label: str) -> pd.DataFrame:
        p = processed_dir / cache_name
        if not args.retrain and cache_exists(p):
            logger.info("Reusing cached OOS signals: %s", p)
            return load_dataframe(p)
        sig = generate_oos_walk_forward_signals(
            panel_df=panel_10y,
            feature_cols=feat_cols,
            folds=folds,
            model_factory=lambda: GlobalLGBMModel(
                params=lgbm_params,
                task_type="regression",
                purge_days=wf_10d.purge_days,
                time_decay_half_life_days=half_life_days,
            ),
            label=label,
        )
        save_dataframe(sig, p, index=False)
        return sig

    sig_10y_base = get_or_train("oos_lgbm_10d_reg_C_10y_expanding.parquet", folds_10y, None, "Base-10y")
    sig_5y_mid = get_or_train("oos_lgbm_10d_reg_A_5y_expanding.parquet", folds_5y, None, "Mid-5y")

    hl_days = round(args.half_life_years * 365.25)
    sig_10y_decay = get_or_train(
        f"oos_lgbm_10d_reg_C_10y_decay_{hl_days}d.parquet",
        folds_10y,
        float(hl_days),
        f"Decay-10y-HL{args.half_life_years}y",
    )
    # Also test sharper 1.5y decay for comparison if default 2.5y is used
    sig_10y_decay_15 = get_or_train(
        "oos_lgbm_10d_reg_C_10y_decay_548d.parquet",
        folds_10y,
        548.0,
        "Decay-10y-HL1.5y",
    )

    # Blend (2): 10y (defense 0.6) + 5y (offense 0.4)
    sig_ens_10_5 = _daily_zscore_blend(sig_10y_base, sig_5y_mid, w_long=0.6, w_mid=0.4)

    # Portfolio configs
    port_fixed_tp = copy.deepcopy(cfg.portfolio)
    port_fixed_tp.stop_loss_mode = "hybrid"
    port_fixed_tp.stop_loss_pct = 0.08
    port_fixed_tp.atr_stop_mult = 2.5
    port_fixed_tp.take_profit_pct = 0.15
    port_fixed_tp.enable_trailing_stop = False
    port_fixed_tp.max_holding_days = 15
    port_fixed_tp.min_score_threshold = 1e-6

    port_trailing = copy.deepcopy(port_fixed_tp)
    port_trailing.take_profit_pct = None  # Let winners run; exit via trailing stop or time stop
    port_trailing.enable_trailing_stop = True
    port_trailing.trailing_activation_pct = args.trail_act
    port_trailing.trailing_stop_pct = args.trail_pct
    port_trailing.max_holding_days = args.trail_max_hold

    def eval_case(
        case_id: str,
        title: str,
        raw_sig: pd.DataFrame,
        port_cfg: PortfolioConfig,
        baseline_metrics: BacktestMetrics | None,
    ) -> tuple[dict, BacktestMetrics, SimulationResult]:
        filt = _apply_overheat_filter(
            raw_sig,
            panel_10y,
            max_sma_dev_20=0.10,
            max_rsi_14=0.75,
            min_nikkei_sma_dev_20=-0.04,
        )
        dyn = apply_causal_rolling_quantile_threshold(
            filt,
            panel_10y,
            quantile=args.quantile,
            lookback_days=args.window,
            min_floor_score=0.50,
            universe_only=True,
        )
        sim = run_portfolio_simulation(panel_10y, dyn[["date", "code", "score"]], port_cfg, oos_start, oos_end)
        m = compute_backtest_metrics(sim)
        dec_abs = evaluate_acceptance(m, cfg.acceptance_criteria, baseline=None)
        dec_vs = evaluate_acceptance(m, cfg.acceptance_criteria, baseline=baseline_metrics)
        if baseline_metrics is None:
            status = "BASELINE"
            reason = "Baseline reference"
        else:
            status = "ADOPT" if dec_vs.accepted else ("PASS_ABS" if dec_abs.accepted else "REJECT")
            reason = "; ".join(dec_vs.reasons)

        row = {
            "case_id": case_id,
            "title": title,
            "status": status,
            "final_jpy": m.final_equity_jpy,
            "net_profit_jpy": m.net_profit_jpy,
            "cagr_pct": m.cagr_pct,
            "max_dd_pct": m.max_drawdown_pct,
            "sharpe": m.sharpe_ratio,
            "pf": m.profit_factor,
            "trades": m.total_trades,
            "win_rate_pct": m.win_rate_pct,
            "payoff": m.payoff_ratio,
            "avg_hold": m.avg_holding_days,
            "exits": _exit_reason_summary(sim),
            "yearly": _yearly_str(sim),
            "reason": reason,
        }
        logger.info(
            "[%s] %s | %s | Final=%s (%s, CAGR=%+.2f%%) | MaxDD=%.2f%% | Sharpe=%.3f | PF=%.3f | Trades=%d | Win=%.1f%% | Payoff=%.2f | %s | %s",
            case_id,
            status,
            title,
            f"{m.final_equity_jpy:,.0f}",
            f"{m.net_profit_jpy:+,.0f}",
            m.cagr_pct,
            m.max_drawdown_pct,
            m.sharpe_ratio,
            m.profit_factor,
            m.total_trades,
            m.win_rate_pct,
            m.payoff_ratio,
            row["exits"],
            row["yearly"],
        )
        return row, m, sim

    rows: list[dict] = []
    exp_dir = Path(cfg.data.experiments_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)

    # 0) Baseline
    r_base, m_base, sim_base = eval_case(
        "0_baseline",
        "Baseline: 10年Expanding + 固定TP+15%/15日",
        sig_10y_base,
        port_fixed_tp,
        None,
    )
    rows.append(r_base)

    # 1) Time-decay only (2.5y and 1.5y)
    r_d25, _, sim_d25 = eval_case(
        "1a_decay_2.5y",
        f"① 時間減衰単体 (半減期 {args.half_life_years}年) + 固定TP+15%",
        sig_10y_decay,
        port_fixed_tp,
        m_base,
    )
    rows.append(r_d25)

    r_d15, _, sim_d15 = eval_case(
        "1b_decay_1.5y",
        "①' 時間減衰単体 (半減期 1.5年・直近重視強) + 固定TP+15%",
        sig_10y_decay_15,
        port_fixed_tp,
        m_base,
    )
    rows.append(r_d15)

    # 2) 10y (defense 0.6) + 5y (offense 0.4) Ensemble
    r_ens, _, sim_ens = eval_case(
        "2_ens_10y_5y",
        "② 長期×中期アンサンブル (10年0.6 + 5年0.4) + 固定TP+15%",
        sig_ens_10_5,
        port_fixed_tp,
        m_base,
    )
    rows.append(r_ens)

    # 3) Trailing stop only
    r_tr, _, sim_tr = eval_case(
        "3_trailing_only",
        f"③ トレーリング単体 (+{int(args.trail_act*100)}%発動/高値-{int(args.trail_pct*100)}%/最大{args.trail_max_hold}日)",
        sig_10y_base,
        port_trailing,
        m_base,
    )
    rows.append(r_tr)

    # 4) Time-decay + Trailing stop (both 2.5y and 1.5y)
    r_dt25, _, sim_dt25 = eval_case(
        "4a_decay2.5y_trailing",
        f"④ ①＋③同時 (半減期 {args.half_life_years}年 + トレーリング+{int(args.trail_act*100)}%/-{int(args.trail_pct*100)}%)",
        sig_10y_decay,
        port_trailing,
        m_base,
    )
    rows.append(r_dt25)

    r_dt15, _, sim_dt15 = eval_case(
        "4b_decay1.5y_trailing",
        f"④' ①'＋③同時 (半減期 1.5年 + トレーリング+{int(args.trail_act*100)}%/-{int(args.trail_pct*100)}%)",
        sig_10y_decay_15,
        port_trailing,
        m_base,
    )
    rows.append(r_dt15)

    # Save best adopted trades if any
    for r, sim in [
        (r_d25, sim_d25),
        (r_d15, sim_d15),
        (r_ens, sim_ens),
        (r_tr, sim_tr),
        (r_dt25, sim_dt25),
        (r_dt15, sim_dt15),
    ]:
        if r["status"] == "ADOPT" and not sim.trades.empty:
            sim.trades.to_csv(exp_dir / f"trades_{r['case_id']}.csv", index=False)

    # Write Markdown report
    out_md = exp_dir / "offense_defense_comparison.md"
    lines = [
        "# 攻守バランス比較検証（時間減衰ウェイト・長期×中期アンサンブル・トレーリングストップ・①＋③併用）",
        "",
        f"- 共通 OOS テスト期間: `{oos_start.strftime('%Y-%m-%d')} .. {oos_end.strftime('%Y-%m-%d')}` (12 Folds / 全パターン完全同一)",
        f"- 共通条件: 初期資金 `500,000円` / `Dynamic q={args.quantile:.3f}` (60日窓・下限0.50) / ハイブリッドATR逆指値 `max(-8%, -2.5ATR)` / 過熱・急落回避フィルター",
        "- 判定: **ADOPT** = Baseline 比で Sharpe & PF 両方改善かつ純損益>0・MaxDD≦20%・30回以上 / **PASS_ABS** = 絶対3基準はクリアだがBaseline未超え",
        "",
        "| Case | 戦略 | 判定 | 最終資産 | 純損益 | CAGR | MaxDD | Sharpe | PF | 回数 | 勝率 | ペイオフ | 決済内訳 | 年別内訳 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['case_id']}` | {r['title']} | **{r['status']}** | "
            f"{r['final_jpy']:,.0f} | {r['net_profit_jpy']:+,.0f} | {r['cagr_pct']:+.2f}% | "
            f"{r['max_dd_pct']:.2f}% | {r['sharpe']:.3f} | {r['pf']:.3f} | "
            f"{r['trades']} | {r['win_rate_pct']:.1f}% | {r['payoff']:.2f} | "
            f"`{r['exits']}` | {r['yearly']} |"
        )
    lines.extend(["", "## 各案の判定理由", ""])
    for r in rows:
        lines.append(f"- **`{r['case_id']}` ({r['status']})**: {r['reason']}")

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Saved comparison report to %s", out_md)


if __name__ == "__main__":
    main()
