from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_phase1 import _apply_overheat_filter, _load_cached_base_data, _prepare_panel
from src.swing.backtest.metrics import BacktestMetrics, compute_backtest_metrics, evaluate_acceptance
from src.swing.backtest.simulator import SimulationResult, run_portfolio_simulation
from src.swing.backtest.threshold import apply_causal_rolling_quantile_threshold
from src.swing.backtest.walk_forward import generate_walk_forward_folds
from src.swing.config import TargetConfig, load_config
from src.swing.data.storage import cache_exists, load_dataframe


def _yearly_breakdown(sim: SimulationResult) -> str:
    if sim.trades.empty:
        return "no trades"
    tr = sim.trades.copy()
    tr["year"] = pd.to_datetime(tr["entry_date"]).dt.year
    agg = tr.groupby("year")["pnl_jpy"].agg(["count", "sum"])
    parts = [f"{yr}: {int(r['count'])}回 ({r['sum']:+,.0f}円)" for yr, r in agg.iterrows()]
    return " | ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare fixed threshold (Exp10) vs causal rolling-quantile dynamic thresholds."
    )
    parser.add_argument("--config", default="config/default.yaml", help="Path to YAML config.")
    parser.add_argument("--initial-capital", type=float, default=None, help="Initial capital JPY (e.g. 500000 or 300000).")
    parser.add_argument("--window", type=int, default=60, help="Rolling lookback window in trading days (default: 60).")
    parser.add_argument("--floor", type=float, default=0.50, help="Minimum absolute score floor (default: 0.50).")
    parser.add_argument(
        "--quantiles",
        type=float,
        nargs="+",
        default=[0.995, 0.99, 0.985, 0.98],
        help="Quantiles to evaluate (e.g. --quantiles 0.99 0.985 0.98).",
    )
    parser.add_argument("--save-report", action="store_true", help="Save comparison Markdown to data/experiments/.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.initial_capital is not None:
        cfg.portfolio.initial_capital_jpy = float(args.initial_capital)
        cfg.validate()

    processed_dir = Path(cfg.data.processed_dir)
    reg_cache = processed_dir / "oos_lgbm_10d_alpha_reg.parquet"
    if not cache_exists(reg_cache):
        raise FileNotFoundError(
            "Cached 10d regression OOS signals not found. Run `scripts/run_phase1.py` first."
        )

    ohlcv, bench, earnings = _load_cached_base_data(cfg)
    target_reg = TargetConfig(mode="excess_return_reg", horizon_days=10)
    panel, _ = _prepare_panel(ohlcv, bench, earnings, cfg, target_reg)

    all_dates = np.sort(panel["date"].unique())
    wf_10d = copy.deepcopy(cfg.walk_forward)
    wf_10d.purge_days = max(cfg.walk_forward.purge_days, 10)
    folds = generate_walk_forward_folds(all_dates, wf_10d)
    oos_start, oos_end = folds[0].test_start, folds[-1].test_end

    raw_signals = load_dataframe(reg_cache)
    filtered_signals = _apply_overheat_filter(
        raw_signals,
        panel,
        max_sma_dev_20=0.10,
        max_rsi_14=0.75,
        min_nikkei_sma_dev_20=-0.04,
    )

    # Same risk management as adopted Exp10
    port_base = copy.deepcopy(cfg.portfolio)
    port_base.stop_loss_mode = "hybrid"
    port_base.stop_loss_pct = 0.08
    port_base.atr_stop_mult = 2.5
    port_base.take_profit_pct = 0.15
    port_base.max_holding_days = 15

    print("=" * 100)
    print(f"動的閾値 比較検証 | OOS期間: {oos_start.strftime('%Y-%m-%d')} .. {oos_end.strftime('%Y-%m-%d')} | 初期資金: {port_base.initial_capital_jpy:,.0f}円")
    print(f"設定: lookback_window={args.window}営業日, floor_score={args.floor:.2f}, quantiles={args.quantiles}")
    print("=" * 100)

    results: list[dict] = []

    # 1) Baseline reference: Fixed threshold Exp10 (th=0.55)
    port_fixed = copy.deepcopy(port_base)
    port_fixed.min_score_threshold = 0.55
    sim_fixed = run_portfolio_simulation(panel, filtered_signals, port_fixed, oos_start, oos_end)
    m_fixed = compute_backtest_metrics(sim_fixed)
    dec_fixed = evaluate_acceptance(m_fixed, cfg.acceptance_criteria, baseline=None)
    results.append(
        {
            "name": "Fixed (Exp10 th=0.55)",
            "metrics": m_fixed,
            "decision": dec_fixed,
            "yearly": _yearly_breakdown(sim_fixed),
            "th_range": "0.550 (fixed)",
        }
    )

    # 2) Causal rolling-quantile dynamic thresholds
    for q in args.quantiles:
        dyn_df = apply_causal_rolling_quantile_threshold(
            filtered_signals,
            panel,
            quantile=q,
            lookback_days=args.window,
            min_floor_score=args.floor,
            universe_only=True,
        )
        port_dyn = copy.deepcopy(port_base)
        # Dynamic threshold already zeroed out rejected rows; keep tiny >0 gate
        port_dyn.min_score_threshold = 1e-6
        sim_dyn = run_portfolio_simulation(panel, dyn_df[["date", "code", "score"]], port_dyn, oos_start, oos_end)
        m_dyn = compute_backtest_metrics(sim_dyn)
        # Check against absolute 3 rules + Exp10 comparison
        dec_abs = evaluate_acceptance(m_dyn, cfg.acceptance_criteria, baseline=None)
        dec_vs_exp10 = evaluate_acceptance(m_dyn, cfg.acceptance_criteria, baseline=m_fixed)
        th_min = float(dyn_df["dynamic_threshold"].min())
        th_med = float(dyn_df["dynamic_threshold"].median())
        th_max = float(dyn_df["dynamic_threshold"].max())
        results.append(
            {
                "name": f"Dynamic q={q:.3f} (top {(1-q)*100:.1f}%)",
                "metrics": m_dyn,
                "decision": dec_abs,
                "decision_vs_exp10": dec_vs_exp10,
                "yearly": _yearly_breakdown(sim_dyn),
                "th_range": f"{th_min:.3f} / {th_med:.3f} / {th_max:.3f}",
            }
        )

    for r in results:
        m: BacktestMetrics = r["metrics"]
        abs_tag = "PASS" if r["decision"].accepted else "FAIL"
        vs_str = ""
        if "decision_vs_exp10" in r:
            vs_tag = "BEAT_EXP10" if r["decision_vs_exp10"].accepted else "BELOW_EXP10"
            vs_str = f" | vs Exp10: {vs_tag}"
        print(f"\n[{r['name']}]  絶対基準: {abs_tag}{vs_str}")
        print(f"  閾値推移(min/med/max): {r['th_range']}")
        print(
            f"  資産: {m.final_equity_jpy:,.0f}円 ({m.net_profit_jpy:+,.0f}円, CAGR {m.cagr_pct:+.2f}%) | "
            f"MaxDD: {m.max_drawdown_pct:.2f}% | Sharpe: {m.sharpe_ratio:.3f} | PF: {m.profit_factor:.3f}"
        )
        print(
            f"  トレード: {m.total_trades}回 (勝率 {m.win_rate_pct:.1f}%, ペイオフ {m.payoff_ratio:.2f}, "
            f"損切/利確/期限={m.stop_loss_count}/{m.take_profit_count}/{m.time_stop_count})"
        )
        print(f"  年別内訳: {r['yearly']}")

    if args.save_report:
        out_path = Path(cfg.data.experiments_dir) / "dynamic_threshold_comparison.md"
        lines = [
            "# 動的閾値（Causal Rolling Quantile）比較検証レポート",
            "",
            f"- OOS期間: `{oos_start.strftime('%Y-%m-%d')} .. {oos_end.strftime('%Y-%m-%d')}`",
            f"- 初期資金: `{port_base.initial_capital_jpy:,.0f}円` / ローリング窓: `{args.window}営業日` / 下限: `{args.floor:.2f}`",
            "",
            "| 方式 | 閾値(min/med/max) | 最終資産 | 純損益 | CAGR | MaxDD | Sharpe | PF | 回数 | 勝率 | 年別内訳 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for r in results:
            m = r["metrics"]
            lines.append(
                f"| {r['name']} | `{r['th_range']}` | {m.final_equity_jpy:,.0f} | {m.net_profit_jpy:+,.0f} | "
                f"{m.cagr_pct:+.2f}% | {m.max_drawdown_pct:.2f}% | {m.sharpe_ratio:.3f} | {m.profit_factor:.3f} | "
                f"{m.total_trades} | {m.win_rate_pct:.1f}% | {r['yearly']} |"
            )
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\nレポートを保存しました: {out_path}")


if __name__ == "__main__":
    main()
