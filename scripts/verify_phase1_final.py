from __future__ import annotations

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
from scripts.verify_offense_defense import _exit_reason_summary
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


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    cfg = load_config("config/default.yaml")

    ohlcv_10y, bench_10y, earnings = _fetch_or_load_10y_data(cfg, force_refresh=False)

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

    processed_dir = Path(cfg.data.processed_dir)
    lgbm_params = dict(cfg.models.get("lgbm", {}))

    def get_or_train(cache_name: str, half_life_days: float | None, label: str) -> pd.DataFrame:
        p = processed_dir / cache_name
        if cache_exists(p):
            logger.info("Reusing cached OOS signals: %s", p)
            return load_dataframe(p)
        sig = generate_oos_walk_forward_signals(
            panel_df=panel_10y,
            feature_cols=feat_cols,
            folds=folds_10y,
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

    sig_base = get_or_train("oos_lgbm_10d_reg_C_10y_expanding.parquet", None, "Base-10y")
    sig_hl25 = get_or_train("oos_lgbm_10d_reg_C_10y_decay_913d.parquet", 913.0, "Decay-10y-HL2.5y")
    sig_hl30 = get_or_train("oos_lgbm_10d_reg_C_10y_decay_1096d.parquet", 1096.0, "Decay-10y-HL3.0y")

    def prep_dyn_sig(raw_sig: pd.DataFrame) -> pd.DataFrame:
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
            quantile=0.995,
            lookback_days=60,
            min_floor_score=0.50,
            universe_only=True,
        )
        return dyn[["date", "code", "score"]]

    dyn_base = prep_dyn_sig(sig_base)
    dyn_hl25 = prep_dyn_sig(sig_hl25)
    dyn_hl30 = prep_dyn_sig(sig_hl30)

    def make_port(capital: float, pos_pct: float, trailing: bool) -> PortfolioConfig:
        p = copy.deepcopy(cfg.portfolio)
        p.initial_capital_jpy = capital
        p.max_positions = 3
        p.max_position_pct = pos_pct
        p.lot_size = 1
        p.round_trip_cost_pct = 0.003
        p.stop_loss_mode = "hybrid"
        p.stop_loss_pct = 0.08
        p.atr_stop_mult = 2.5
        p.min_score_threshold = 1e-6
        if trailing:
            p.take_profit_pct = None
            p.enable_trailing_stop = True
            p.trailing_activation_pct = 0.08
            p.trailing_stop_pct = 0.06
            p.max_holding_days = 20
        else:
            p.take_profit_pct = 0.15
            p.enable_trailing_stop = False
            p.max_holding_days = 15
        return p

    cases = [
        ("base_500k_p32", "Baseline (10y Exp / 50万 / 上限32% / 固定TP+15%)", dyn_base, make_port(500_000, 0.32, False), None),
        ("base_500k_p30", "Baseline (10y Exp / 50万 / 上限30% / 固定TP+15%)", dyn_base, make_port(500_000, 0.30, False), None),
        ("4a_hl25_500k_p30", "候補A: 半減期2.5年 + トレーリング (50万 / 上限30%)", dyn_hl25, make_port(500_000, 0.30, True), "base_500k_p30"),
        ("4c_hl30_500k_p30", "候補B: 半減期3.0年 + トレーリング (50万 / 上限30%)", dyn_hl30, make_port(500_000, 0.30, True), "base_500k_p30"),
        ("4a_hl25_300k_p30", "再現性確認A: 半減期2.5年 + トレーリング (30万 / 上限30%)", dyn_hl25, make_port(300_000, 0.30, True), "base_500k_p30"),
        ("4c_hl30_300k_p30", "再現性確認B: 半減期3.0年 + トレーリング (30万 / 上限30%)", dyn_hl30, make_port(300_000, 0.30, True), "base_500k_p30"),
    ]

    metrics_map: dict[str, BacktestMetrics] = {}
    sims_map: dict[str, SimulationResult] = {}
    rows: list[dict] = []

    for cid, title, sig_df, pcfg, ref_id in cases:
        sim = run_portfolio_simulation(panel_10y, sig_df, pcfg, oos_start, oos_end)
        m = compute_backtest_metrics(sim)
        metrics_map[cid] = m
        sims_map[cid] = sim
        ref_m = metrics_map[ref_id] if ref_id is not None else None
        dec = evaluate_acceptance(m, cfg.acceptance_criteria, baseline=ref_m)
        status = "BASELINE" if ref_id is None else ("ADOPT" if dec.accepted else "REJECT")
        row = {
            "cid": cid,
            "title": title,
            "status": status,
            "initial_jpy": m.initial_capital_jpy,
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
            "reason": "; ".join(dec.reasons),
        }
        rows.append(row)
        logger.info(
            "[%s] %s | Final=%s (%s, CAGR=%+.2f%%) | MaxDD=%.2f%% | Sharpe=%.3f | PF=%.3f | Trades=%d | Win=%.1f%% | Payoff=%.2f | %s | %s | %s",
            cid,
            status,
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
            row["reason"],
        )

    # Save report & winning trades/equity
    exp_dir = Path(cfg.data.experiments_dir)
    for r in rows:
        if r["status"] == "ADOPT":
            sim = sims_map[r["cid"]]
            sim.trades.to_csv(exp_dir / f"trades_{r['cid']}.csv", index=False)
            sim.equity_curve.to_csv(exp_dir / f"equity_{r['cid']}.csv", index=False)

    out_md = exp_dir / "phase1_final_adoption.md"
    lines = [
        "# Phase 1 最終採用検証レポート（守り調整 30%上限・半減期2.5年/3.0年・初期資金30万円再現性）",
        "",
        f"- 共通 OOS テスト期間: `{oos_start.strftime('%Y-%m-%d')} .. {oos_end.strftime('%Y-%m-%d')}` (12 Folds / 10年Expanding)",
        "- 共通戦略: Global LightGBM (10日対日経超過リターン回帰) + 過熱/急落回避 + 因果的動的閾値 `q=0.995` (60日窓・下限0.50) + ハイブリッドATR逆指値 `max(-8%, -2.5ATR)`",
        "- トレーリング設定: `+8%` 到達で発動（建値保証）→ 高値から `-6%` 逆指値トレール・利確上限なし・最大保有20営業日",
        "",
        "| Case | 設定 | 判定 | 初期資金 | 最終資産 | 純損益 | CAGR | MaxDD | Sharpe | PF | 回数 | 勝率 | ペイオフ | 決済内訳 | 年別内訳 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['cid']}` | {r['title']} | **{r['status']}** | "
            f"{r['initial_jpy']:,.0f} | {r['final_jpy']:,.0f} | {r['net_profit_jpy']:+,.0f} | "
            f"{r['cagr_pct']:+.2f}% | {r['max_dd_pct']:.2f}% | {r['sharpe']:.3f} | {r['pf']:.3f} | "
            f"{r['trades']} | {r['win_rate_pct']:.1f}% | {r['payoff']:.2f} | `{r['exits']}` | {r['yearly']} |"
        )
    lines.extend(["", "## 判定詳細", ""])
    for r in rows:
        lines.append(f"- **`{r['cid']}` ({r['status']})**: {r['reason']}")

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Saved final adoption report to %s", out_md)


if __name__ == "__main__":
    main()
