from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.swing.backtest.metrics import AcceptanceDecision, BacktestMetrics
from src.swing.backtest.simulator import SimulationResult


class ExperimentLogger:
    """Persist every backtest experiment to CSV and Markdown with acceptance decisions."""

    def __init__(self, experiments_dir: str | Path = "data/experiments") -> None:
        self.dir = Path(experiments_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.dir / "experiments.csv"
        self.md_path = self.dir / "experiments_log.md"
        self.records: list[dict[str, Any]] = []

    def reset_logs(self) -> None:
        self.records = []
        if self.csv_path.exists():
            self.csv_path.unlink()
        if self.md_path.exists():
            self.md_path.unlink()

    def record(
        self,
        *,
        exp_id: str,
        model_name: str,
        hypothesis: str,
        params_summary: str,
        metrics: BacktestMetrics,
        decision: AcceptanceDecision,
        is_baseline: bool = False,
        oos_period: str = "",
        sim_result: SimulationResult | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        status = "BASELINE_PASS" if (is_baseline and decision.accepted) else (
            "BASELINE_FAIL" if is_baseline else ("ADOPT" if decision.accepted else "REJECT")
        )
        row: dict[str, Any] = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "exp_id": exp_id,
            "model": model_name,
            "status": status,
            "oos_period": oos_period,
            "initial_jpy": round(metrics.initial_capital_jpy, 0),
            "final_jpy": round(metrics.final_equity_jpy, 0),
            "net_profit_jpy": round(metrics.net_profit_jpy, 0),
            "total_ret_pct": round(metrics.total_return_pct, 2),
            "cagr_pct": round(metrics.cagr_pct, 2),
            "max_dd_pct": round(metrics.max_drawdown_pct, 2),
            "sharpe": round(metrics.sharpe_ratio, 3),
            "profit_factor": round(metrics.profit_factor, 3),
            "trades": metrics.total_trades,
            "win_rate_pct": round(metrics.win_rate_pct, 2),
            "payoff_ratio": round(metrics.payoff_ratio, 2),
            "avg_hold_days": round(metrics.avg_holding_days, 2),
            "sl_cnt": metrics.stop_loss_count,
            "tp_cnt": metrics.take_profit_count,
            "ts_cnt": metrics.time_stop_count,
            "decision_reason": "; ".join(decision.reasons),
            "hypothesis": hypothesis,
            "params": params_summary,
        }
        if extra:
            row.update(extra)

        self.records.append(row)
        self._flush_csv()
        self._flush_markdown()

        if sim_result is not None and (decision.accepted or is_baseline):
            if not sim_result.trades.empty:
                sim_result.trades.to_csv(self.dir / f"trades_{exp_id}.csv", index=False)
            if not sim_result.equity_curve.empty:
                sim_result.equity_curve.to_csv(self.dir / f"equity_{exp_id}.csv", index=False)

        return row

    def _flush_csv(self) -> None:
        df = pd.DataFrame(self.records)
        df.to_csv(self.csv_path, index=False, encoding="utf-8-sig")

    def _flush_markdown(self) -> None:
        lines: list[str] = [
            "# Phase 1 実験ログ（仮想口座バックテスト検証）",
            "",
            f"- 最終更新: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "- 採否4基準: (1) 純損益 > 0円、(2) 最大DD <= 20%、(3) ベースライン比で Sharpe & PF 改善、(4) 総トレード数 >= 30回",
            "",
            "## 実験一覧サマリー",
            "",
            "| Exp ID | Model | 判定 | 最終資産 (円) | 純損益 (円) | 年率CAGR | 最大DD | Sharpe | PF | トレード数 | 勝率 | 損切/利確/期限 | 仮説・メモ |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
        for r in self.records:
            lines.append(
                f"| `{r['exp_id']}` | {r['model']} | **{r['status']}** | "
                f"{r['final_jpy']:,.0f} | {r['net_profit_jpy']:+,.0f} | "
                f"{r['cagr_pct']:+.2f}% | {r['max_dd_pct']:.2f}% | "
                f"{r['sharpe']:.3f} | {r['profit_factor']:.3f} | "
                f"{r['trades']} | {r['win_rate_pct']:.1f}% | "
                f"{r['sl_cnt']}/{r['tp_cnt']}/{r['ts_cnt']} | {r['hypothesis']} |"
            )

        lines.extend(["", "## 各実験の詳細・採否理由", ""])
        for r in self.records:
            lines.append(f"### {r['exp_id']} ({r['model']}) — {r['status']}")
            lines.append(f"- **検証期間 (OOS)**: {r['oos_period']}")
            lines.append(f"- **仮説**: {r['hypothesis']}")
            lines.append(f"- **設定**: `{r['params']}`")
            lines.append(
                f"- **仮想口座結果**: 初期 {r['initial_jpy']:,.0f}円 -> 最終 {r['final_jpy']:,.0f}円 "
                f"({r['net_profit_jpy']:+,.0f}円, 総リターン {r['total_ret_pct']:+.2f}%, CAGR {r['cagr_pct']:+.2f}%)"
            )
            lines.append(
                f"- **リスク・質**: 最大DD {r['max_dd_pct']:.2f}%, Sharpe {r['sharpe']:.3f}, "
                f"PF {r['profit_factor']:.3f}, 勝率 {r['win_rate_pct']:.1f}%, "
                f"ペイオフレシオ {r['payoff_ratio']:.2f}, 平均保有 {r['avg_hold_days']:.1f}日"
            )
            lines.append(f"- **判定理由**: {r['decision_reason']}")
            lines.append("")

        self.md_path.write_text("\n".join(lines), encoding="utf-8")
