from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

from src.swing.paper_trade.account import DayUpdateSummary

logger = logging.getLogger(__name__)

# Color palette (clean financial report aesthetic)
_NAVY = "#0F172A"
_SLATE = "#334155"
_MUTED = "#64748B"
_BORDER = "#CBD5E1"
_CARD_BG = "#F8FAFC"
_WHITE = "#FFFFFF"
_BLUE = "#2563EB"
_GREEN = "#15803D"
_GREEN_BG = "#DCFCE7"
_RED = "#DC2626"
_RED_BG = "#FEE2E2"
_AMBER = "#B45309"
_AMBER_BG = "#FEF3C7"
_ROW_ALT = "#F1F5F9"


def _configure_jp_font() -> None:
    import matplotlib.font_manager as fm

    candidates = [
        "Noto Sans CJK JP",
        "IPAGothic",
        "Meiryo",
        "Yu Gothic",
        "TakaoGothic",
        "DejaVu Sans",
    ]
    installed = {f.name for f in fm.fontManager.ttflist}
    available = [c for c in candidates if c in installed]
    plt.rcParams["font.family"] = available or ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def _trunc(text: Any, max_len: int) -> str:
    s = str(text or "").replace("\n", " ").strip()
    if len(s) <= max_len:
        return s
    return s[: max(1, max_len - 1)] + "…"


def _fmt_pct(val: float | None, *, signed: bool = True, digits: int = 2) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "-"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}%"
    return fmt.format(float(val))


def _fmt_num(val: float | None, *, digits: int = 1, prefix: str = "") -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "-"
    return f"{prefix}{float(val):,.{digits}f}"


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    facecolor: str = _CARD_BG,
    edgecolor: str = _BORDER,
    linewidth: float = 0.8,
    rounding: float = 0.008,
    zorder: int = 1,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        transform=ax.transAxes,
        zorder=zorder,
    )
    ax.add_patch(patch)


def _draw_section_title(ax: plt.Axes, x: float, y: float, title: str) -> None:
    ax.text(
        x,
        y,
        title,
        fontsize=9.5,
        fontweight="bold",
        color=_NAVY,
        va="bottom",
        ha="left",
        transform=ax.transAxes,
    )


def _render_page_1(
    pdf: PdfPages,
    summary: DayUpdateSummary,
    pending_next_day: list[dict[str, Any]],
    *,
    scan_meta: dict[str, Any],
    snapshots_df: pd.DataFrame | None,
    max_holding_days: int,
) -> None:
    fig = plt.figure(figsize=(8.27, 11.69), facecolor=_WHITE)
    canvas = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    canvas.set_xlim(0.0, 1.0)
    canvas.set_ylim(0.0, 1.0)
    canvas.axis("off")

    # 1) Header Banner
    _draw_box(canvas, 0.035, 0.918, 0.93, 0.062, facecolor=_NAVY, edgecolor=_NAVY, rounding=0.01)
    canvas.text(
        0.055,
        0.958,
        f"JP Swing AI  日次運用・市場分析レポート  ({summary.trading_date})",
        fontsize=12.5,
        fontweight="bold",
        color=_WHITE,
        va="center",
        ha="left",
    )
    canvas.text(
        0.055,
        0.933,
        f"仮想口座ペーパートレード（初期資金 ¥{summary.initial_capital_jpy:,.0f} / S株1株単位・往復コスト0.3% / リスク2.0%・1銘柄上限25%）",
        fontsize=7.3,
        color="#CBD5E1",
        va="center",
        ha="left",
    )

    regime_blocked = bool(scan_meta.get("regime_blocked", False))
    badge_bg = _AMBER_BG if regime_blocked else _GREEN_BG
    badge_fg = _AMBER if regime_blocked else _GREEN
    badge_txt = "新規見送り (レジーム停止)" if regime_blocked else "順張りエントリー許可"
    _draw_box(canvas, 0.725, 0.936, 0.222, 0.028, facecolor=badge_bg, edgecolor=badge_fg, linewidth=0.9, rounding=0.006, zorder=3)
    canvas.text(
        0.836,
        0.950,
        badge_txt,
        fontsize=7.8,
        fontweight="bold",
        color=badge_fg,
        va="center",
        ha="center",
        zorder=4,
    )

    # 2) KPI Cards (4 columns)
    pnl_color = _GREEN if summary.total_pnl_jpy >= 0 else _RED
    dd_color = _RED if summary.max_drawdown_pct >= 15.0 else (_AMBER if summary.max_drawdown_pct >= 10.0 else _NAVY)
    kpis = [
        (
            "総資産 (Equity)",
            f"¥{summary.equity_jpy:,.0f}",
            f"初期比 {summary.total_pnl_jpy:+,.0f}円 ({summary.total_pnl_pct:+.2f}%)",
            pnl_color,
        ),
        (
            "現金 / 株式評価額",
            f"¥{summary.cash_jpy:,.0f}",
            f"評価額 ¥{summary.holdings_value_jpy:,.0f} | 保有 {len(summary.open_positions)}/3枠",
            _NAVY,
        ),
        (
            "現在DD / 最大DD",
            f"{summary.drawdown_pct:.2f}%",
            f"最大DD {summary.max_drawdown_pct:.2f}% (許容上限 20.0%)",
            dd_color,
        ),
        (
            "累計確定トレード",
            f"{summary.total_closed_trades} 回",
            f"勝率 {summary.win_rate_pct:.1f}% | 本日約定 {len(summary.opened_today)} / 決済 {len(summary.closed_today)}",
            _NAVY,
        ),
    ]
    card_w = 0.222
    gap_w = 0.014
    for i, (label, big_val, sub_val, val_col) in enumerate(kpis):
        x0 = 0.035 + i * (card_w + gap_w)
        _draw_box(canvas, x0, 0.830, card_w, 0.074, facecolor=_CARD_BG, edgecolor=_BORDER, rounding=0.008)
        canvas.text(x0 + 0.012, 0.888, label, fontsize=7.5, color=_MUTED, va="center", ha="left")
        canvas.text(x0 + 0.012, 0.863, big_val, fontsize=11.5, fontweight="bold", color=val_col, va="center", ha="left")
        canvas.text(x0 + 0.012, 0.841, sub_val, fontsize=6.8, color=_SLATE, va="center", ha="left")

    # 3) Market Environment & Breadth Row
    _draw_section_title(canvas, 0.035, 0.802, "1. 本日の市場環境・マクロ指標")
    _draw_section_title(canvas, 0.520, 0.802, "2. 監視ユニバース騰落・セクター概況")

    mkt = scan_meta.get("market_snapshot") or {}

    # Left card: Benchmark table
    _draw_box(canvas, 0.035, 0.585, 0.465, 0.210, facecolor=_WHITE, edgecolor=_BORDER, rounding=0.008)
    cols_m = [0.048, 0.175, 0.270, 0.345, 0.420]
    headers_m = ["指標", "水準", "5日騰落", "20日騰落", "備考"]
    _draw_box(canvas, 0.036, 0.766, 0.463, 0.028, facecolor=_ROW_ALT, edgecolor=_ROW_ALT, rounding=0.004)
    for cx, h_txt in zip(cols_m, headers_m):
        canvas.text(cx, 0.780, h_txt, fontsize=7.2, fontweight="bold", color=_SLATE, va="center", ha="left")

    nk_1d = _fmt_pct(mkt.get("nikkei_ret_1d_pct"))
    nk_dev = _fmt_pct(mkt.get("nikkei_sma_dev_20_pct"))
    vix_5d = _fmt_pct(mkt.get("vix_ret_5d_pct"))
    u10_d5 = mkt.get("us10y_diff_5d")
    u10_d5_s = f"{float(u10_d5):+.3f}pt" if u10_d5 is not None else "-"
    mkt_rows = [
        ("日経平均", _fmt_num(mkt.get("nikkei_close"), digits=1), _fmt_pct(mkt.get("nikkei_ret_5d_pct")), _fmt_pct(mkt.get("nikkei_ret_20d_pct")), f"前日比 {nk_1d}"),
        ("日経20日乖離", nk_dev, "-", "-", "基準 >= 0.0%"),
        ("TOPIX ETF", _fmt_num(mkt.get("topix_etf_close"), digits=1), _fmt_pct(mkt.get("topix_ret_5d_pct")), _fmt_pct(mkt.get("topix_ret_20d_pct")), "1306.T"),
        ("USD / JPY", _fmt_num(mkt.get("usdjpy_close"), digits=2), _fmt_pct(mkt.get("usdjpy_ret_5d_pct")), _fmt_pct(mkt.get("usdjpy_ret_20d_pct")), "為替"),
        ("VIX 指数", _fmt_num(mkt.get("vix_level"), digits=2), vix_5d, "-", "恐怖指数"),
        ("米10年債利回り", _fmt_num(mkt.get("us10y_level"), digits=3), u10_d5_s, "-", "5日差"),
    ]
    for idx_r, row_vals in enumerate(mkt_rows):
        ry = 0.745 - idx_r * 0.0285
        if idx_r % 2 == 1:
            _draw_box(canvas, 0.037, ry - 0.012, 0.461, 0.025, facecolor="#F8FAFC", edgecolor="#F8FAFC", rounding=0.002)
        for ci, (cx, val_s) in enumerate(zip(cols_m, row_vals)):
            col_c = _NAVY
            if ci in (1, 2, 3) and val_s.startswith("+"):
                col_c = _GREEN
            elif ci in (1, 2, 3) and val_s.startswith("-"):
                col_c = _RED
            if idx_r == 1 and ci == 1 and regime_blocked:
                col_c = _RED
            fw = "bold" if (idx_r in (0, 1) and ci in (0, 1)) else "normal"
            canvas.text(cx, ry, val_s, fontsize=7.2, fontweight=fw, color=col_c, va="center", ha="left")

    # Right card: Market breadth & Sector movers
    _draw_box(canvas, 0.520, 0.585, 0.445, 0.210, facecolor=_WHITE, edgecolor=_BORDER, rounding=0.008)
    adv = int(mkt.get("advancers_count") or 0)
    decl = int(mkt.get("decliners_count") or 0)
    unch = int(mkt.get("unchanged_count") or 0)
    tot_b = max(adv + decl + unch, 1)
    adv_ratio = adv / tot_b
    decl_ratio = decl / tot_b

    canvas.text(0.535, 0.778, f"値上がり {adv}銘柄 ({adv_ratio*100:.0f}%)  /  値下がり {decl}銘柄 ({decl_ratio*100:.0f}%)  /  変わらず {unch}", fontsize=7.3, fontweight="bold", color=_NAVY, va="center")
    # Mini horizontal breadth bar
    bar_x, bar_y, bar_w, bar_h = 0.535, 0.752, 0.415, 0.014
    _draw_box(canvas, bar_x, bar_y, bar_w, bar_h, facecolor="#E2E8F0", edgecolor="#E2E8F0", rounding=0.003)
    if adv > 0:
        _draw_box(canvas, bar_x, bar_y, bar_w * adv_ratio, bar_h, facecolor="#22C55E", edgecolor="#22C55E", rounding=0.003)
    if decl > 0:
        _draw_box(canvas, bar_x + bar_w * (1.0 - decl_ratio), bar_y, bar_w * decl_ratio, bar_h, facecolor="#EF4444", edgecolor="#EF4444", rounding=0.003)

    med1d = _fmt_pct(mkt.get("median_ret_1d_pct"))
    above20 = _fmt_pct(mkt.get("pct_above_sma20"), signed=False, digits=1)
    mean_atr = _fmt_pct(mkt.get("mean_atr_pct_14"), signed=False, digits=2)
    canvas.text(
        0.535,
        0.730,
        f"中央値騰落: {med1d}   |   20日線超え比率: {above20}   |   平均ATR%: {mean_atr}",
        fontsize=7.2,
        color=_SLATE,
        va="center",
    )

    sec_top = mkt.get("sector_top3") or []
    sec_bot = mkt.get("sector_bottom3") or []
    canvas.text(0.535, 0.703, "強い業種 TOP3（1日平均騰落）", fontsize=7.3, fontweight="bold", color=_GREEN, va="center")
    if sec_top:
        for i_s, item in enumerate(sec_top[:3]):
            canvas.text(
                0.542,
                0.684 - i_s * 0.019,
                f"• {_trunc(item['sector'], 12)} ({item['count']}社): {_fmt_pct(item['ret_1d_pct'])}",
                fontsize=7.1,
                color=_SLATE,
                va="center",
            )
    else:
        canvas.text(0.542, 0.684, "• データなし", fontsize=7.1, color=_MUTED, va="center")

    canvas.text(0.755, 0.703, "弱い業種 WORST3", fontsize=7.3, fontweight="bold", color=_RED, va="center")
    if sec_bot:
        for i_s, item in enumerate(sec_bot[:3]):
            canvas.text(
                0.762,
                0.684 - i_s * 0.019,
                f"• {_trunc(item['sector'], 11)} ({item['count']}社): {_fmt_pct(item['ret_1d_pct'])}",
                fontsize=7.1,
                color=_SLATE,
                va="center",
            )
    else:
        canvas.text(0.762, 0.684, "• データなし", fontsize=7.1, color=_MUTED, va="center")

    # Regime status callout at bottom of right card
    reg_msg = scan_meta.get("regime_block_reason") or (
        "順張り環境(日経20日線以上)：閾値通過銘柄を審査対象とします"
        if not regime_blocked
        else "市場レジーム停止中：新規エントリーを見送り、現金を温存"
    )
    _draw_box(canvas, 0.532, 0.594, 0.420, 0.034, facecolor=badge_bg, edgecolor=badge_fg, linewidth=0.6, rounding=0.005)
    canvas.text(0.542, 0.611, _trunc(reg_msg, 34), fontsize=6.9, fontweight="bold", color=badge_fg, va="center")

    # 4) Equity Curve Chart
    _draw_section_title(canvas, 0.035, 0.553, "3. 仮想口座 資産推移 (Equity Curve)")
    ax_eq = fig.add_axes([0.095, 0.378, 0.855, 0.165])
    ax_eq.set_facecolor(_CARD_BG)
    if snapshots_df is not None and not snapshots_df.empty and "equity_jpy" in snapshots_df.columns:
        df_s = snapshots_df.sort_values("date").reset_index(drop=True)
        x_idx = np.arange(len(df_s))
        y_eq = df_s["equity_jpy"].astype(float).values
        init_c = float(summary.initial_capital_jpy)
        ax_eq.axhline(init_c, color=_MUTED, linestyle="--", linewidth=0.9, label=f"初期資金 ¥{init_c:,.0f}")
        ax_eq.plot(x_idx, y_eq, color=_BLUE, linewidth=2.0, marker="o", markersize=4.5, label="総資産 (円)")
        ax_eq.fill_between(x_idx, init_c, y_eq, where=(y_eq >= init_c), color="#BBF7D0", alpha=0.45, interpolate=True)
        ax_eq.fill_between(x_idx, init_c, y_eq, where=(y_eq < init_c), color="#FECACA", alpha=0.45, interpolate=True)
        # Annotate latest point
        ax_eq.annotate(
            f"¥{y_eq[-1]:,.0f}",
            xy=(x_idx[-1], y_eq[-1]),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=7.5,
            fontweight="bold",
            color=_NAVY,
        )
        y_min = min(float(np.min(y_eq)), init_c)
        y_max = max(float(np.max(y_eq)), init_c)
        pad = max((y_max - y_min) * 0.25, init_c * 0.015)
        ax_eq.set_ylim(y_min - pad, y_max + pad)
        n_ticks = min(len(df_s), 8)
        tick_pos = np.unique(np.linspace(0, len(df_s) - 1, n_ticks, dtype=int))
        ax_eq.set_xticks(tick_pos)
        ax_eq.set_xticklabels([str(df_s["date"].iloc[i])[5:] for i in tick_pos], fontsize=7.2)
        ax_eq.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor=_WHITE, edgecolor=_BORDER)
    else:
        ax_eq.text(0.5, 0.5, "スナップショット履歴がありません", ha="center", va="center", fontsize=8.5, color=_MUTED, transform=ax_eq.transAxes)
    ax_eq.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"¥{v:,.0f}"))
    ax_eq.tick_params(axis="y", labelsize=7.2)
    ax_eq.grid(True, linestyle=":", alpha=0.5, color=_BORDER)
    for spine in ("top", "right"):
        ax_eq.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax_eq.spines[spine].set_color(_BORDER)

    # 5) Open Positions Table
    _draw_section_title(canvas, 0.035, 0.328, f"4. 保有中ポジション ({len(summary.open_positions)} / 3 枠)")
    _draw_box(canvas, 0.035, 0.178, 0.930, 0.143, facecolor=_WHITE, edgecolor=_BORDER, rounding=0.008)
    p_cols = [0.048, 0.115, 0.305, 0.375, 0.470, 0.565, 0.715, 0.855]
    p_hdrs = ["コード", "銘柄名", "株数", "買付単価", "現在終値", "含み損益", "逆指値 (状態)", "保有日数"]
    _draw_box(canvas, 0.036, 0.293, 0.928, 0.027, facecolor=_ROW_ALT, edgecolor=_ROW_ALT, rounding=0.004)
    for cx, h_txt in zip(p_cols, p_hdrs):
        canvas.text(cx, 0.306, h_txt, fontsize=7.2, fontweight="bold", color=_SLATE, va="center", ha="left")

    if summary.open_positions:
        for idx_p, p in enumerate(summary.open_positions[:4]):
            ry = 0.271 - idx_p * 0.028
            if idx_p % 2 == 1:
                _draw_box(canvas, 0.037, ry - 0.011, 0.926, 0.025, facecolor="#F8FAFC", edgecolor="#F8FAFC", rounding=0.002)
            tr_txt = "トレール" if p.get("trailing_active") else "固定/ATR"
            pnl_j = float(p.get("unrealized_pnl_jpy", 0.0))
            pnl_p = float(p.get("unrealized_pnl_pct", 0.0))
            row_p = [
                str(p["code"]),
                _trunc(p["name"], 13),
                f"{int(p['shares'])}株",
                f"¥{float(p['entry_price']):,.1f}",
                f"¥{float(p['last_close']):,.1f}",
                f"{pnl_j:+,.0f}円 ({pnl_p:+.1f}%)",
                f"¥{float(p['stop_price']):,.1f} [{tr_txt}]",
                f"{int(p['holding_days'])}/{max_holding_days}日",
            ]
            for ci, (cx, val_s) in enumerate(zip(p_cols, row_p)):
                c_txt = (_GREEN if pnl_j >= 0 else _RED) if ci == 5 else _NAVY
                fw = "bold" if ci in (0, 5) else "normal"
                canvas.text(cx, ry, val_s, fontsize=7.2, fontweight=fw, color=c_txt, va="center", ha="left")
    else:
        canvas.text(0.50, 0.235, "現在保有中のポジションはありません（フルキャッシュ待機中）", fontsize=8.0, color=_MUTED, va="center", ha="center")

    # 6) Today's Activity & Next-Day Pending Orders (2 compact cards)
    _draw_section_title(canvas, 0.035, 0.148, "5. 本日の約定・決済結果")
    _draw_section_title(canvas, 0.515, 0.148, "6. 翌営業日 始値エントリー予定（Veto通過）")

    _draw_box(canvas, 0.035, 0.042, 0.460, 0.100, facecolor=_CARD_BG, edgecolor=_BORDER, rounding=0.008)
    act_lines: list[tuple[str, str]] = []
    for o in summary.opened_today:
        act_lines.append((
            f"[新規買] {_trunc(o['name'], 10)} ({o['code']}) {int(o['shares'])}株 @ ¥{float(o['entry_price']):,.1f} / 逆指値 ¥{float(o['stop_price']):,.1f}",
            _BLUE,
        ))
    for c in summary.closed_today:
        col_c = _GREEN if float(c["pnl_jpy"]) >= 0 else _RED
        act_lines.append((
            f"[決済:{c['exit_reason']}] {_trunc(c['name'], 9)} ({c['code']}) {float(c['pnl_jpy']):+,.0f}円 ({float(c['pnl_pct']):+.1f}%)",
            col_c,
        ))
    if act_lines:
        for i_a, (txt_a, col_a) in enumerate(act_lines[:4]):
            canvas.text(0.048, 0.123 - i_a * 0.022, _trunc(txt_a, 54), fontsize=7.0, color=col_a, va="center")
    else:
        canvas.text(0.048, 0.092, "本日の新規約定・決済はありません。", fontsize=7.5, color=_MUTED, va="center")

    _draw_box(canvas, 0.515, 0.042, 0.450, 0.100, facecolor=_CARD_BG, edgecolor=_BORDER, rounding=0.008)
    if pending_next_day:
        for i_q, q_ord in enumerate(pending_next_day[:4]):
            txt_q = (
                f"• {_trunc(q_ord['name'], 10)} ({q_ord['code']}) "
                f"スコア {float(q_ord['score']):.4f} | 目安 ¥{float(q_ord.get('recommended_entry_price') or 0):,.0f} "
                f"/ 逆指値 ¥{float(q_ord.get('stop_loss_price') or 0):,.0f}"
            )
            canvas.text(0.528, 0.123 - i_q * 0.022, _trunc(txt_q, 54), fontsize=7.0, color=_NAVY, va="center")
    else:
        canvas.text(0.528, 0.092, "翌営業日の新規エントリー予定はありません。", fontsize=7.5, color=_MUTED, va="center")

    # Footer
    canvas.text(0.50, 0.018, f"Page 1 / 2  —  JP Swing AI Paper Trading Daily Report ({summary.trading_date})", fontsize=7.0, color=_MUTED, ha="center", va="center")

    pdf.savefig(fig, dpi=150)
    plt.close(fig)


def _render_page_2(
    pdf: PdfPages,
    summary: DayUpdateSummary,
    *,
    scan_meta: dict[str, Any],
    veto_records: list[dict[str, Any]],
) -> None:
    fig = plt.figure(figsize=(8.27, 11.69), facecolor=_WHITE)
    canvas = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    canvas.set_xlim(0.0, 1.0)
    canvas.set_ylim(0.0, 1.0)
    canvas.axis("off")

    # 1) Compact Header Banner
    _draw_box(canvas, 0.035, 0.932, 0.930, 0.048, facecolor=_NAVY, edgecolor=_NAVY, rounding=0.01)
    canvas.text(
        0.055,
        0.956,
        f"JP Swing AI  定量スコア分布・TOP10ランキング ＆ Phase 2 審査ログ  ({summary.trading_date})",
        fontsize=11.0,
        fontweight="bold",
        color=_WHITE,
        va="center",
        ha="left",
    )

    # 2) Score Distribution Histogram + Summary Stats Card
    _draw_section_title(canvas, 0.035, 0.903, "7. 監視ユニバース スコア分布（生スコア vs 動的合格ライン）")
    dist = scan_meta.get("score_distribution") or {}
    scores = [float(s) for s in (dist.get("scores") or []) if s is not None and not np.isnan(s)]
    dyn_th = float(scan_meta.get("dynamic_threshold", 0.50))
    q_val = float(scan_meta.get("quantile", 0.995))

    ax_h = fig.add_axes([0.085, 0.705, 0.565, 0.185])
    ax_h.set_facecolor(_CARD_BG)
    if scores:
        arr = np.asarray(scores, dtype=float)
        bins = min(30, max(10, int(np.sqrt(len(arr)))))
        ax_h.hist(arr, bins=bins, color="#60A5FA", edgecolor=_WHITE, alpha=0.88)
        ax_h.axvline(dyn_th, color=_RED, linestyle="--", linewidth=1.6, label=f"動的閾値 (q={q_val:.3f}): {dyn_th:.4f}")
        med_s = float(np.median(arr))
        ax_h.axvline(med_s, color=_SLATE, linestyle=":", linewidth=1.2, label=f"中央値: {med_s:.4f}")
        ax_h.legend(loc="upper right", fontsize=7.0, frameon=True, facecolor=_WHITE, edgecolor=_BORDER)
        ax_h.set_xlabel("LightGBM 予測スコア（フィルター適用前・生スコア）", fontsize=7.5, color=_SLATE)
        ax_h.set_ylabel("銘柄数", fontsize=7.5, color=_SLATE)
    else:
        ax_h.text(0.5, 0.5, "スコア分布データがありません", ha="center", va="center", fontsize=8.5, color=_MUTED, transform=ax_h.transAxes)
    ax_h.tick_params(labelsize=7.2)
    ax_h.grid(True, axis="y", linestyle=":", alpha=0.5, color=_BORDER)
    for spine in ("top", "right"):
        ax_h.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax_h.spines[spine].set_color(_BORDER)

    # Stats Card on the right of histogram
    _draw_box(canvas, 0.675, 0.700, 0.290, 0.195, facecolor=_CARD_BG, edgecolor=_BORDER, rounding=0.008)
    canvas.text(0.690, 0.878, "分布・フィルター統計", fontsize=8.0, fontweight="bold", color=_NAVY, va="center")
    u_cnt = int(scan_meta.get("universe_count", dist.get("count", 0)))
    e_cnt = int(scan_meta.get("eligible_count", 0))
    p_cnt = int(scan_meta.get("passed_count", 0))
    sf_cnt = int(dist.get("stock_filter_pass_count", 0))
    abv_cnt = int(dist.get("above_threshold_count", 0))
    def _fmt4(v: Any) -> str:
        return f"{float(v):.4f}" if v is not None and not (isinstance(v, float) and np.isnan(v)) else "-"

    stat_rows = [
        ("監視対象ユニバース", f"{u_cnt} 銘柄"),
        ("個別フィルター通過", f"{sf_cnt} 銘柄"),
        ("レジーム込み有効母数", f"{e_cnt} 銘柄"),
        (f"動的閾値 (q={q_val:.3f})", f"{dyn_th:.4f}"),
        ("生スコア閾値超え", f"{abv_cnt} 銘柄 (最終合格 {p_cnt})"),
        ("最小 / 中央 / 最大", f"{_fmt4(dist.get('min'))}/{_fmt4(dist.get('median'))}/{_fmt4(dist.get('max'))}"),
        ("P95 スコア", _fmt4(dist.get("p95"))),
    ]
    for i_st, (k_s, v_s) in enumerate(stat_rows):
        ry = 0.854 - i_st * 0.0225
        canvas.text(0.690, ry, k_s, fontsize=6.9, color=_MUTED, va="center", ha="left")
        canvas.text(0.952, ry, str(v_s), fontsize=7.0, fontweight="bold", color=_NAVY, va="center", ha="right")

    # 3) TOP10 Quantitative Ranking Table
    _draw_section_title(canvas, 0.035, 0.642, "8. 本日の定量モデルランキング TOP10（生スコア順・フィルター判定付き）")
    _draw_box(canvas, 0.035, 0.315, 0.930, 0.320, facecolor=_WHITE, edgecolor=_BORDER, rounding=0.008)

    t_cols = [0.045, 0.082, 0.135, 0.285, 0.388, 0.460, 0.535, 0.610, 0.675, 0.745, 0.805]
    t_hdrs = ["#", "コード", "銘柄名", "業種", "スコア", "閾値差", "終値", "ATR%", "20日乖離", "RSI", "判定ステータス"]
    _draw_box(canvas, 0.036, 0.606, 0.928, 0.027, facecolor=_ROW_ALT, edgecolor=_ROW_ALT, rounding=0.004)
    for cx, h_txt in zip(t_cols, t_hdrs):
        canvas.text(cx, 0.619, h_txt, fontsize=6.9, fontweight="bold", color=_SLATE, va="center", ha="left")

    top10 = scan_meta.get("top_ranked_top10") or scan_meta.get("top_ranked_preview") or []
    if top10:
        for i_r, item in enumerate(top10[:10]):
            ry = 0.586 - i_r * 0.0275
            if i_r % 2 == 1:
                _draw_box(canvas, 0.037, ry - 0.011, 0.926, 0.0245, facecolor="#F8FAFC", edgecolor="#F8FAFC", rounding=0.002)
            gap = float(item.get("gap_to_threshold", 0.0))
            st_label = str(item.get("filter_status") or ("合格" if item.get("passed") else "閾値未満"))
            row_t = [
                str(i_r + 1),
                str(item.get("code", "")),
                _trunc(item.get("name", ""), 10),
                _trunc(item.get("sector33", "-"), 7),
                f"{float(item.get('score', 0.0)):.4f}",
                f"{gap:+.4f}",
                f"¥{float(item.get('latest_close', 0.0)):,.0f}",
                _fmt_pct(item.get("atr_pct_14"), signed=False, digits=1),
                _fmt_pct(item.get("sma_dev_20_pct"), signed=True, digits=1),
                f"{float(item['rsi_14']):.0f}" if item.get("rsi_14") is not None else "-",
                _trunc(st_label, 11),
            ]
            for ci, (cx, val_s) in enumerate(zip(t_cols, row_t)):
                col_c = _NAVY
                fw = "normal"
                if ci == 4:
                    fw = "bold"
                elif ci == 5:
                    col_c = _GREEN if gap >= 0 else _SLATE
                elif ci == 10:
                    fw = "bold"
                    if "保有中" in st_label or "業種上限" in st_label:
                        col_c = _BLUE
                    elif "合格" in st_label:
                        col_c = _GREEN
                    elif "見送り" in st_label:
                        col_c = _AMBER
                    elif any(k in st_label for k in ("上限", "過熱", "除外", "分割")):
                        col_c = _RED
                    else:
                        col_c = _MUTED
                canvas.text(cx, ry, val_s, fontsize=6.8, fontweight=fw, color=col_c, va="center", ha="left")
    else:
        canvas.text(0.50, 0.460, "ランキングデータがありません", fontsize=8.0, color=_MUTED, va="center", ha="center")

    # Quarantined unadjusted-split / price-anomaly footnote below TOP10
    quarantined = scan_meta.get("quarantined_split_tickers") or []
    if quarantined:
        q_txt = ", ".join(
            f"{_trunc(q.get('name', q['code']), 10)}({q['code']}: {float(q['jump_pct']):+.1f}%)"
            for q in quarantined[:5]
        )
        if len(quarantined) > 5:
            q_txt += f" 他{len(quarantined) - 5}件"
        canvas.text(
            0.038,
            0.303,
            _trunc(f"※ 分割未反映/価格異常により推論・閾値履歴から除外 ({len(quarantined)}銘柄): {q_txt}", 102),
            fontsize=6.7,
            fontweight="bold",
            color=_RED,
            va="center",
            ha="left",
        )

    # 4) Phase 2 News / LLM Hard Veto Log
    _draw_section_title(canvas, 0.035, 0.281, "9. Phase 2 ニュース・適時開示 ＆ LLM Hard Veto 審査ログ")
    _draw_box(canvas, 0.035, 0.042, 0.930, 0.233, facecolor=_CARD_BG, edgecolor=_BORDER, rounding=0.008)

    skipped_pf = scan_meta.get("skipped_portfolio_candidates") or []
    y_start = 0.257
    row_step = 0.042
    if skipped_pf:
        sk_line = "事前スキップ(保有中/業種上限): " + " / ".join(
            f"{_trunc(s.get('name', s['code']), 8)}({s['code']}:{s['skip_reason']})" for s in skipped_pf[:5]
        )
        if len(skipped_pf) > 5:
            sk_line += f" 他{len(skipped_pf) - 5}件"
        _draw_box(canvas, 0.044, 0.246, 0.912, 0.021, facecolor="#EFF6FF", edgecolor="#BFDBFE", linewidth=0.5, rounding=0.004)
        canvas.text(0.052, 0.2565, _trunc(sk_line, 98), fontsize=6.6, fontweight="bold", color=_BLUE, va="center", ha="left")
        y_start = 0.231
        row_step = 0.038

    if veto_records:
        for i_v, rec in enumerate(veto_records[:5]):
            ry_top = y_start - i_v * row_step
            is_veto = bool(rec.get("veto", False))
            status_tag = f"VETO ({rec.get('veto_category', 'risk')})" if is_veto else "通過 (PASS)"
            tag_col = _RED if is_veto else _GREEN
            prov = str(rec.get("provider_used", "unknown"))
            fb = str(rec.get("fallback_reason") or "").strip()
            fb_str = f" [フォールバック: {_trunc(fb, 28)}]" if fb else ""
            header_line = (
                f"{i_v + 1}. {_trunc(rec.get('name', ''), 12)} ({rec.get('code', '')}) "
                f"スコア {float(rec.get('score', 0.0)):.4f}  |  判定: {status_tag}  |  審査: {prov}{fb_str}"
            )
            canvas.text(0.050, ry_top, _trunc(header_line, 92), fontsize=7.0, fontweight="bold", color=tag_col, va="center")

            detail_parts: list[str] = []
            cautions = rec.get("caution_flags") or []
            if cautions:
                detail_parts.append("警戒: " + " / ".join(str(c) for c in cautions[:2]))
            if is_veto and rec.get("veto_reason"):
                detail_parts.append("理由: " + str(rec["veto_reason"]))
            elif rec.get("material_summary"):
                detail_parts.append("要約: " + str(rec["material_summary"]))
            detail_line = "  |  ".join(detail_parts) if detail_parts else "特記材料なし"
            canvas.text(0.062, ry_top - 0.0155, _trunc(detail_line, 96), fontsize=6.5, color=_SLATE, va="center")
    elif not skipped_pf:
        regime_blocked = bool(scan_meta.get("regime_blocked", False))
        if regime_blocked:
            reason_txt = scan_meta.get("regime_block_reason") or "市場レジームフィルター発動"
            msg = f"本日は {reason_txt} により新規エントリー見送りのため、Phase 2 個別銘柄審査は実行されていません。"
        else:
            msg = "本日は動的合格ラインを通過した新規候補がなかったため、Phase 2 個別銘柄審査は実行されていません。"
        canvas.text(0.50, 0.160, msg, fontsize=7.8, color=_MUTED, va="center", ha="center")
    else:
        canvas.text(0.50, 0.145, "本日の定量合格銘柄はすべて保有中または業種上限のため、新規の Phase 2 審査はありませんでした。", fontsize=7.4, color=_MUTED, va="center", ha="center")

    # Footer
    canvas.text(0.50, 0.018, f"Page 2 / 2  —  JP Swing AI Paper Trading Daily Report ({summary.trading_date})", fontsize=7.0, color=_MUTED, ha="center", va="center")

    pdf.savefig(fig, dpi=150)
    plt.close(fig)


def render_daily_pdf_report(
    summary: DayUpdateSummary,
    pending_next_day: list[dict[str, Any]],
    *,
    output_path: str | Path,
    scan_meta: dict[str, Any] | None = None,
    snapshots_df: pd.DataFrame | None = None,
    veto_records: list[dict[str, Any]] | None = None,
    max_holding_days: int = 20,
) -> Path:
    """Render a clean 2-page A4 PDF daily report (market analysis, equity curve,
    open positions, score distribution histogram, TOP10 ranking, and Phase 2 Veto log)
    using matplotlib PdfPages (zero external dependencies, zero LLM tokens).
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _configure_jp_font()

    meta_dict = scan_meta or {}
    veto_list = veto_records or []

    with PdfPages(out_path) as pdf:
        _render_page_1(
            pdf,
            summary,
            pending_next_day,
            scan_meta=meta_dict,
            snapshots_df=snapshots_df,
            max_holding_days=max_holding_days,
        )
        _render_page_2(
            pdf,
            summary,
            scan_meta=meta_dict,
            veto_records=veto_list,
        )

    logger.info("Rendered daily PDF report: %s (%d bytes)", out_path, out_path.stat().st_size)
    return out_path
