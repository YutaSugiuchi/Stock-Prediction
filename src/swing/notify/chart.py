from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from src.swing.pipeline.daily_candidates import BuyCandidate


def render_3month_candlestick_chart(
    ohlcv_ticker_df: pd.DataFrame,
    candidate: BuyCandidate,
    output_path: str | Path,
    lookback_days: int = 65,
) -> Path:
    """Render a 3-month (~65 trading days) Japanese candlestick chart with SMA5/20/60,
    volume bars, protective stop-loss line, and trailing-stop activation line.
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = ohlcv_ticker_df.sort_values("date").copy()
    if df.empty:
        raise ValueError(f"Empty OHLCV data for chart: {candidate.code}")

    df["sma5"] = df["close"].rolling(5, min_periods=1).mean()
    df["sma20"] = df["close"].rolling(20, min_periods=1).mean()
    df["sma60"] = df["close"].rolling(60, min_periods=1).mean()

    sub = df.tail(lookback_days).reset_index(drop=True)
    n = len(sub)
    x = np.arange(n)

    plt.rcParams["font.family"] = [
        "Meiryo",
        "Yu Gothic",
        "Noto Sans CJK JP",
        "IPAGothic",
        "TakaoGothic",
        "DejaVu Sans",
    ]
    fig, (ax_p, ax_v) = plt.subplots(
        2,
        1,
        figsize=(11, 6.8),
        sharex=True,
        gridspec_kw={"height_ratios": [3.4, 1.0]},
    )

    up_color = "#e74c3c"    # Japanese convention: red for bullish candle
    down_color = "#2980b9"  # Blue for bearish candle
    width = 0.62

    for i, row in sub.iterrows():
        o = float(row["open"])
        h = float(row["high"])
        l = float(row["low"])
        c = float(row["close"])
        color = up_color if c >= o else down_color

        # Wick
        ax_p.vlines(i, l, h, color=color, linewidth=1.1, zorder=2)
        # Body
        body_low = min(o, c)
        body_h = max(abs(c - o), (h - l) * 0.02, 1e-6)
        rect = Rectangle(
            (i - width / 2.0, body_low),
            width,
            body_h,
            facecolor=color,
            edgecolor=color,
            linewidth=0.8,
            zorder=3,
        )
        ax_p.add_patch(rect)

    # Moving averages
    ax_p.plot(x, sub["sma5"], color="#f39c12", linewidth=1.2, label="SMA5", zorder=4)
    ax_p.plot(x, sub["sma20"], color="#27ae60", linewidth=1.4, label="SMA20", zorder=4)
    ax_p.plot(x, sub["sma60"], color="#8e44ad", linewidth=1.4, label="SMA60", zorder=4)

    # Entry reference, Stop-Loss, and Trailing Activation lines
    ax_p.axhline(
        candidate.recommended_entry_price,
        color="#7f8c8d",
        linestyle=":",
        linewidth=1.1,
        label=f"直近終値(エントリー目安) ¥{candidate.recommended_entry_price:,.0f}",
    )
    ax_p.axhline(
        candidate.stop_loss_price,
        color="#c0392b",
        linestyle="--",
        linewidth=1.5,
        label=f"逆指値(損切り) ¥{candidate.stop_loss_price:,.0f} ({candidate.stop_loss_pct_from_entry:+.1f}%)",
    )
    ax_p.axhline(
        candidate.trailing_activation_price,
        color="#16a085",
        linestyle="-.",
        linewidth=1.3,
        label=f"トレーリング発動(+8%) ¥{candidate.trailing_activation_price:,.0f}",
    )

    y_min = min(float(sub["low"].min()), candidate.stop_loss_price) * 0.98
    y_max = max(float(sub["high"].max()), candidate.trailing_activation_price) * 1.02
    ax_p.set_ylim(y_min, y_max)
    ax_p.set_ylabel("株価 (円)")
    ax_p.grid(True, alpha=0.25)
    ax_p.legend(loc="upper left", fontsize=8.5, framealpha=0.85, ncol=2)
    ax_p.set_title(
        f"{candidate.name} ({candidate.code}) [{candidate.sector33}]  |  "
        f"{candidate.signal_date}  |  Score: {candidate.score:.4f} (Th: {candidate.dynamic_threshold:.4f})",
        fontsize=11.5,
        fontweight="bold",
    )

    # Volume bars
    vol_colors = [up_color if float(r["close"]) >= float(r["open"]) else down_color for _, r in sub.iterrows()]
    ax_v.bar(x, sub["volume"] / 1000.0, width=0.65, color=vol_colors, alpha=0.7)
    ax_v.set_ylabel("出来高(千株)")
    ax_v.grid(True, alpha=0.25)

    # Sparse date ticks
    tick_step = max(1, n // 8)
    tick_idx = list(range(0, n, tick_step))
    if (n - 1) not in tick_idx:
        tick_idx.append(n - 1)
    tick_labels = [pd.Timestamp(sub.loc[i, "date"]).strftime("%m/%d") for i in tick_idx]
    ax_v.set_xticks(tick_idx)
    ax_v.set_xticklabels(tick_labels, rotation=0, fontsize=8.5)
    ax_v.set_xlim(-0.8, n - 0.2)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
