from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.swing.data.storage import load_dataframe


def main() -> None:
    parser = argparse.ArgumentParser(description="Export human-readable trade table (with stock names) and equity chart.")
    parser.add_argument("--case", default="4a_hl25_500k_p30", help="Experiment case ID.")
    args = parser.parse_args()

    exp_dir = Path("data/experiments")
    trades_path = exp_dir / f"trades_{args.case}.csv"
    equity_path = exp_dir / f"equity_{args.case}.csv"

    tr = pd.read_csv(trades_path)
    eq = pd.read_csv(equity_path)
    jpx = load_dataframe(Path("data/raw/jpx_listed.parquet"))[["code", "name", "sector33"]].copy()
    jpx["code"] = jpx["code"].astype(str)
    tr["code"] = tr["code"].astype(str)
    tr = tr.merge(jpx, on="code", how="left")
    tr["name"] = tr["name"].fillna("-")
    tr["sector33"] = tr["sector33"].fillna("-")

    out_csv = exp_dir / f"trades_{args.case}_readable.csv"
    cols = [
        "entry_date", "exit_date", "code", "name", "sector33",
        "shares", "entry_price", "exit_price", "pnl_jpy", "pnl_pct",
        "holding_days", "exit_reason",
    ]
    tr[cols].to_csv(out_csv, index=False, encoding="utf-8-sig")

    init_eq = float(eq["equity"].iloc[0])
    final_eq = float(eq["equity"].iloc[-1])
    max_dd = float((-eq["drawdown"]).max()) * 100.0
    win_rate = float((tr["pnl_jpy"] > 0).mean()) * 100.0

    out_md = exp_dir / f"trades_{args.case}_readable.md"
    lines = [
        f"# 採用モデル（`{args.case}`）全{len(tr)}トレード履歴（銘柄名付き）",
        "",
        f"- 初期資金: `{init_eq:,.0f}円` → 最終資産: `{final_eq:,.0f}円`（`{final_eq - init_eq:+,.0f}円`, 最大DD `{max_dd:.2f}%`, 勝率 `{win_rate:.1f}%`）",
        f"- 資産推移グラフ: `equity_curve_{args.case}.png`",
        "",
        "| # | エントリー日 | 決済日 | コード | 銘柄名 | 業種 | 株数 | 買値 | 売値 | 損益(円) | 損益率 | 保有日 | 決済理由 |",
        "|---:|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for i, r in tr.iterrows():
        lines.append(
            f"| {i + 1} | {r['entry_date']} | {r['exit_date']} | `{r['code']}` | {r['name']} | {r['sector33']} | "
            f"{int(r['shares'])} | {r['entry_price']:,.1f} | {r['exit_price']:,.1f} | "
            f"{r['pnl_jpy']:+,.0f} | {r['pnl_pct'] * 100:+.2f}% | {int(r['holding_days'])}日 | `{r['exit_reason']}` |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    plt.rcParams["font.family"] = "Meiryo"
    eq["date"] = pd.to_datetime(eq["date"])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(eq["date"], eq["equity"] / 10000.0, color="#1f77b4", linewidth=2.0, label="仮想口座資産 (万円)")
    ax1.axhline(init_eq / 10000.0, color="gray", linestyle="--", linewidth=1.0, label=f"初期資金 ({init_eq/10000:.0f}万円)")
    ax1.set_title(f"Phase 1 採用モデル ({args.case}) 仮想口座 資産推移 ＆ ドローダウン", fontsize=13)
    ax1.set_ylabel("総資産 (万円)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left")

    ax2.fill_between(eq["date"], eq["drawdown"] * 100.0, 0, color="#d62728", alpha=0.35, label="ドローダウン (%)")
    ax2.axhline(-20.0, color="red", linestyle="--", linewidth=1.0, label="DD上限 (-20%)")
    ax2.set_ylabel("DD (%)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower left")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.tight_layout()
    out_png = exp_dir / f"equity_curve_{args.case}.png"
    plt.savefig(out_png, dpi=150)
    plt.close()
    print(f"Exported:\n  - {out_md}\n  - {out_csv}\n  - {out_png}")


if __name__ == "__main__":
    main()
