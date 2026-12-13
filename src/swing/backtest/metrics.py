from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from src.swing.backtest.simulator import SimulationResult
from src.swing.config import AcceptanceCriteriaConfig

TRADING_DAYS_PER_YEAR = 245.0


@dataclass
class BacktestMetrics:
    initial_capital_jpy: float
    final_equity_jpy: float
    net_profit_jpy: float
    total_return_pct: float
    cagr_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    profit_factor: float
    total_trades: int
    win_rate_pct: float
    avg_win_jpy: float
    avg_loss_jpy: float
    payoff_ratio: float
    avg_holding_days: float
    trading_days: int
    stop_loss_count: int
    take_profit_count: int
    time_stop_count: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AcceptanceDecision:
    accepted: bool
    reasons: list[str]


def compute_backtest_metrics(sim: SimulationResult) -> BacktestMetrics:
    eq = sim.equity_curve
    tr = sim.trades
    initial = float(sim.initial_capital_jpy)
    final = float(sim.final_equity_jpy)
    net_profit = final - initial
    total_ret = (final / initial) - 1.0 if initial > 0 else 0.0

    n_days = len(eq)
    if n_days > 1 and initial > 0 and final > 0:
        years = max(n_days / TRADING_DAYS_PER_YEAR, 1e-6)
        cagr = (final / initial) ** (1.0 / years) - 1.0
    else:
        cagr = 0.0

    if n_days > 0:
        max_dd = float((-eq["drawdown"]).max())
        daily_rets = eq["equity"].pct_change().dropna()
        ret_std = float(daily_rets.std(ddof=1)) if len(daily_rets) > 1 else 0.0
        sharpe = (
            float(daily_rets.mean() / ret_std * np.sqrt(TRADING_DAYS_PER_YEAR))
            if ret_std > 1e-12
            else 0.0
        )
    else:
        max_dd = 0.0
        sharpe = 0.0

    total_trades = len(tr)
    if total_trades > 0:
        wins = tr[tr["pnl_jpy"] > 0]["pnl_jpy"]
        losses = tr[tr["pnl_jpy"] <= 0]["pnl_jpy"]
        gross_profit = float(wins.sum())
        gross_loss = float(-losses.sum())
        if gross_loss > 1e-9:
            pf = gross_profit / gross_loss
        elif gross_profit > 0:
            pf = 99.0
        else:
            pf = 0.0
        win_rate = float(len(wins) / total_trades)
        avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
        avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
        payoff = (avg_win / abs(avg_loss)) if avg_loss < -1e-9 else 0.0
        avg_hold = float(tr["holding_days"].mean())
        reasons = tr["exit_reason"].astype(str)
        sl_cnt = int(reasons.str.startswith("stop_loss").sum())
        tp_cnt = int(reasons.str.startswith("take_profit").sum())
        ts_cnt = int((reasons == "time_stop").sum())
    else:
        pf = 0.0
        win_rate = 0.0
        avg_win = 0.0
        avg_loss = 0.0
        payoff = 0.0
        avg_hold = 0.0
        sl_cnt = 0
        tp_cnt = 0
        ts_cnt = 0

    return BacktestMetrics(
        initial_capital_jpy=initial,
        final_equity_jpy=final,
        net_profit_jpy=net_profit,
        total_return_pct=total_ret * 100.0,
        cagr_pct=cagr * 100.0,
        max_drawdown_pct=max_dd * 100.0,
        sharpe_ratio=sharpe,
        profit_factor=pf,
        total_trades=total_trades,
        win_rate_pct=win_rate * 100.0,
        avg_win_jpy=avg_win,
        avg_loss_jpy=avg_loss,
        payoff_ratio=payoff,
        avg_holding_days=avg_hold,
        trading_days=n_days,
        stop_loss_count=sl_cnt,
        take_profit_count=tp_cnt,
        time_stop_count=ts_cnt,
    )


def evaluate_acceptance(
    metrics: BacktestMetrics,
    criteria: AcceptanceCriteriaConfig,
    baseline: BacktestMetrics | None = None,
) -> AcceptanceDecision:
    """Apply the 4 mandatory composite acceptance criteria automatically."""
    reasons: list[str] = []
    ok = True

    if metrics.net_profit_jpy <= criteria.min_net_profit_jpy:
        ok = False
        reasons.append(f"Net profit <= {criteria.min_net_profit_jpy:,.0f} JPY ({metrics.net_profit_jpy:+,.0f})")

    if metrics.max_drawdown_pct > criteria.max_drawdown_pct * 100.0 + 1e-9:
        ok = False
        reasons.append(
            f"Max DD {metrics.max_drawdown_pct:.2f}% > {criteria.max_drawdown_pct * 100.0:.1f}%"
        )

    if metrics.total_trades < criteria.min_trades:
        ok = False
        reasons.append(f"Total trades {metrics.total_trades} < {criteria.min_trades}")

    if baseline is not None:
        if criteria.require_sharpe_improvement and metrics.sharpe_ratio <= baseline.sharpe_ratio + 1e-9:
            ok = False
            reasons.append(
                f"Sharpe {metrics.sharpe_ratio:.3f} did not improve over baseline {baseline.sharpe_ratio:.3f}"
            )
        if criteria.require_pf_improvement and metrics.profit_factor <= baseline.profit_factor + 1e-9:
            ok = False
            reasons.append(
                f"PF {metrics.profit_factor:.3f} did not improve over baseline {baseline.profit_factor:.3f}"
            )

    if ok:
        reasons.append("All acceptance criteria satisfied")

    return AcceptanceDecision(accepted=ok, reasons=reasons)
