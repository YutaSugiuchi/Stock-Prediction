from __future__ import annotations

import logging
import math
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.swing.backtest.simulator import _compute_stop_and_target, compute_position_shares
from src.swing.config import PortfolioConfig

logger = logging.getLogger(__name__)


@dataclass
class DayUpdateSummary:
    trading_date: str
    already_processed: bool
    initial_capital_jpy: float
    cash_jpy: float
    holdings_value_jpy: float
    equity_jpy: float
    total_pnl_jpy: float
    total_pnl_pct: float
    drawdown_pct: float
    max_drawdown_pct: float
    opened_today: list[dict[str, Any]] = field(default_factory=list)
    closed_today: list[dict[str, Any]] = field(default_factory=list)
    open_positions: list[dict[str, Any]] = field(default_factory=list)
    total_closed_trades: int = 0
    win_rate_pct: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PaperAccountLedger:
    """Self-hosted SQLite virtual trading account enforcing identical execution and
    risk-management rules as the Phase 1 backtest simulator.
    """

    def __init__(self, db_path: str | Path = "data/paper_trade/paper_account.sqlite3") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self._create_tables()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> PaperAccountLedger:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _create_tables(self) -> None:
        with self.conn:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS account_meta (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    initial_capital_jpy REAL NOT NULL,
                    cash_jpy REAL NOT NULL,
                    peak_equity_jpy REAL NOT NULL,
                    max_drawdown_pct REAL NOT NULL DEFAULT 0.0,
                    started_at TEXT NOT NULL,
                    last_processed_date TEXT
                );

                CREATE TABLE IF NOT EXISTS pending_orders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    signal_date TEXT NOT NULL,
                    code TEXT NOT NULL,
                    name TEXT NOT NULL,
                    sector33 TEXT,
                    score REAL NOT NULL,
                    atr_14 REAL,
                    recommended_entry_price REAL,
                    stop_loss_price REAL,
                    material_summary TEXT,
                    status TEXT NOT NULL DEFAULT 'pending',
                    status_note TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    UNIQUE(signal_date, code)
                );

                CREATE TABLE IF NOT EXISTS positions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    code TEXT NOT NULL,
                    name TEXT NOT NULL,
                    sector33 TEXT,
                    signal_date TEXT NOT NULL,
                    entry_date TEXT NOT NULL,
                    signal_score REAL NOT NULL,
                    shares INTEGER NOT NULL,
                    raw_entry_open REAL NOT NULL,
                    entry_price REAL NOT NULL,
                    stop_price REAL NOT NULL,
                    take_profit_price REAL,
                    peak_price REAL NOT NULL,
                    trailing_active INTEGER NOT NULL DEFAULT 0,
                    entry_atr REAL,
                    holding_days INTEGER NOT NULL DEFAULT 0,
                    last_close REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'open'
                );

                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    position_id INTEGER,
                    code TEXT NOT NULL,
                    name TEXT NOT NULL,
                    signal_date TEXT NOT NULL,
                    entry_date TEXT NOT NULL,
                    exit_date TEXT NOT NULL,
                    shares INTEGER NOT NULL,
                    entry_price REAL NOT NULL,
                    exit_price REAL NOT NULL,
                    gross_entry_value REAL NOT NULL,
                    net_exit_value REAL NOT NULL,
                    pnl_jpy REAL NOT NULL,
                    pnl_pct REAL NOT NULL,
                    holding_days INTEGER NOT NULL,
                    exit_reason TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS daily_snapshots (
                    date TEXT PRIMARY KEY,
                    cash_jpy REAL NOT NULL,
                    holdings_value_jpy REAL NOT NULL,
                    equity_jpy REAL NOT NULL,
                    initial_capital_jpy REAL NOT NULL,
                    total_pnl_jpy REAL NOT NULL,
                    total_pnl_pct REAL NOT NULL,
                    drawdown_pct REAL NOT NULL,
                    max_drawdown_pct REAL NOT NULL,
                    n_positions INTEGER NOT NULL,
                    opened_today_count INTEGER NOT NULL,
                    closed_today_count INTEGER NOT NULL
                );
                """
            )

    def initialize(self, initial_capital_jpy: float = 500_000.0, reset: bool = False) -> None:
        if initial_capital_jpy <= 0:
            raise ValueError("initial_capital_jpy must be positive")
        with self.conn:
            if reset:
                for tbl in ("daily_snapshots", "trades", "positions", "pending_orders", "account_meta"):
                    self.conn.execute(f"DELETE FROM {tbl}")
            row = self.conn.execute("SELECT id FROM account_meta WHERE id = 1").fetchone()
            if row is None:
                self.conn.execute(
                    """
                    INSERT INTO account_meta (
                        id, initial_capital_jpy, cash_jpy, peak_equity_jpy, max_drawdown_pct, started_at, last_processed_date
                    ) VALUES (1, ?, ?, ?, 0.0, ?, NULL)
                    """,
                    (
                        float(initial_capital_jpy),
                        float(initial_capital_jpy),
                        float(initial_capital_jpy),
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    ),
                )

    def get_account_meta(self) -> dict[str, Any]:
        row = self.conn.execute("SELECT * FROM account_meta WHERE id = 1").fetchone()
        if row is None:
            raise RuntimeError("Paper account not initialized. Call initialize() first.")
        return dict(row)

    def get_current_equity(self) -> float:
        meta = self.get_account_meta()
        open_pos = self.get_open_positions()
        holdings = sum(p["shares"] * p["last_close"] for p in open_pos)
        return float(meta["cash_jpy"]) + float(holdings)

    def get_open_positions(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM positions WHERE status = 'open' ORDER BY entry_date, code"
        ).fetchall()
        return [dict(r) for r in rows]

    def get_pending_orders(self, signal_date: str | None = None) -> list[dict[str, Any]]:
        if signal_date is not None:
            rows = self.conn.execute(
                "SELECT * FROM pending_orders WHERE status = 'pending' AND signal_date = ? ORDER BY score DESC, id ASC",
                (signal_date,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM pending_orders WHERE status = 'pending' ORDER BY signal_date DESC, score DESC, id ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def queue_pending_orders(self, signal_date: str, candidates: list[dict[str, Any]]) -> int:
        """Queue Veto-passed candidates from Phase 2 for next trading day's open execution."""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        inserted = 0
        with self.conn:
            for c in candidates:
                cur = self.conn.execute(
                    """
                    INSERT OR IGNORE INTO pending_orders (
                        signal_date, code, name, sector33, score, atr_14,
                        recommended_entry_price, stop_loss_price, material_summary,
                        status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                    """,
                    (
                        str(signal_date),
                        str(c["code"]),
                        str(c.get("name", c["code"])),
                        str(c.get("sector33", "-")),
                        float(c["score"]),
                        float(c["atr_14"]) if c.get("atr_14") is not None else None,
                        float(c["recommended_entry_price"]) if c.get("recommended_entry_price") is not None else None,
                        float(c["stop_loss_price"]) if c.get("stop_loss_price") is not None else None,
                        str(c.get("material_summary", ""))[:500],
                        now_str,
                    ),
                )
                if cur.rowcount > 0:
                    inserted += 1
        return inserted

    def process_trading_day(
        self,
        trading_date: str,
        daily_bars: dict[str, dict[str, Any]],
        cfg: PortfolioConfig,
    ) -> DayUpdateSummary:
        """Execute one trading day against actual market OHLC bars (idempotent per trading_date).

        Sequence (identical to Phase 1 simulator):
        1. Execute `pending_orders` queued on earlier signal dates at TODAY'S OPEN + half_cost.
        2. Check open positions for intraday stop-loss / gap-down stop-loss / take-profit / time-stop.
        3. Update end-of-day causal trailing stops for surviving positions.
        4. Mark-to-market at close and record `daily_snapshots`.
        """
        meta = self.get_account_meta()
        last_proc = meta["last_processed_date"]
        if last_proc is not None and trading_date <= last_proc:
            logger.info("Trading date %s already processed (last=%s); skipping idempotently.", trading_date, last_proc)
            return self._build_summary_from_state(trading_date, already_processed=True, opened=[], closed=[])

        half_cost = cfg.round_trip_cost_pct / 2.0
        cash = float(meta["cash_jpy"])
        initial_cap = float(meta["initial_capital_jpy"])
        peak_equity = float(meta["peak_equity_jpy"])
        max_dd_pct = float(meta["max_drawdown_pct"])

        opened_today: list[dict[str, Any]] = []
        closed_today: list[dict[str, Any]] = []

        with self.conn:
            # 1) Load currently open positions & eligible pending orders (signal_date < trading_date)
            open_rows = [
                dict(r)
                for r in self.conn.execute(
                    "SELECT * FROM positions WHERE status = 'open' ORDER BY id"
                ).fetchall()
            ]
            open_by_code = {str(p["code"]): p for p in open_rows}

            pending_rows = [
                dict(r)
                for r in self.conn.execute(
                    """
                    SELECT * FROM pending_orders
                    WHERE status = 'pending' AND signal_date < ?
                    ORDER BY signal_date DESC, score DESC, id ASC
                    """,
                    (trading_date,),
                ).fetchall()
            ]

            # Estimate equity at today's open for 30% position cap
            est_holdings_open = 0.0
            for code, pos in open_by_code.items():
                bar = daily_bars.get(code)
                ref_px = float(bar["open"]) if (bar and bar.get("open")) else float(pos["last_close"])
                est_holdings_open += int(pos["shares"]) * ref_px
            total_equity_open = cash + est_holdings_open

            for order in pending_rows:
                oid = int(order["id"])
                code = str(order["code"])
                if len(open_by_code) >= cfg.max_positions:
                    self.conn.execute(
                        "UPDATE pending_orders SET status = 'expired', status_note = 'max_positions_reached' WHERE id = ?",
                        (oid,),
                    )
                    continue
                if code in open_by_code:
                    self.conn.execute(
                        "UPDATE pending_orders SET status = 'skipped', status_note = 'already_holding' WHERE id = ?",
                        (oid,),
                    )
                    continue
                order_sector = str(order.get("sector33") or "").strip()
                if (
                    cfg.max_positions_per_sector is not None
                    and cfg.max_positions_per_sector > 0
                    and order_sector
                    and order_sector != "-"
                ):
                    same_sec_cnt = sum(
                        1
                        for p in open_by_code.values()
                        if str(p.get("sector33") or "").strip() == order_sector
                    )
                    if same_sec_cnt >= int(cfg.max_positions_per_sector):
                        self.conn.execute(
                            "UPDATE pending_orders SET status = 'skipped', status_note = 'sector_limit_reached' WHERE id = ?",
                            (oid,),
                        )
                        continue
                bar = daily_bars.get(code)
                if bar is None or not np.isfinite(float(bar.get("open", np.nan))) or float(bar["open"]) <= 0:
                    self.conn.execute(
                        "UPDATE pending_orders SET status = 'expired', status_note = 'missing_open_bar' WHERE id = ?",
                        (oid,),
                    )
                    continue

                open_px = float(bar["open"])
                exec_buy_px = open_px * (1.0 + half_cost)
                stop_px, tp_px = _compute_stop_and_target(exec_buy_px, order["atr_14"], cfg)
                shares = compute_position_shares(
                    equity_jpy=total_equity_open,
                    cash_jpy=cash,
                    exec_buy_px=exec_buy_px,
                    stop_px=stop_px,
                    cfg=cfg,
                )
                if shares < cfg.lot_size:
                    self.conn.execute(
                        "UPDATE pending_orders SET status = 'skipped', status_note = 'insufficient_budget_for_1_share' WHERE id = ?",
                        (oid,),
                    )
                    continue

                cost_jpy = shares * exec_buy_px
                cash -= cost_jpy
                cur = self.conn.execute(
                    """
                    INSERT INTO positions (
                        code, name, sector33, signal_date, entry_date, signal_score,
                        shares, raw_entry_open, entry_price, stop_price, take_profit_price,
                        peak_price, trailing_active, entry_atr, holding_days, last_close, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, 0, ?, 'open')
                    """,
                    (
                        code,
                        str(order["name"]),
                        str(order["sector33"] or "-"),
                        str(order["signal_date"]),
                        trading_date,
                        float(order["score"]),
                        shares,
                        open_px,
                        exec_buy_px,
                        stop_px,
                        tp_px,
                        open_px,
                        order["atr_14"],
                        open_px,
                    ),
                )
                pos_id = int(cur.lastrowid)
                self.conn.execute(
                    "UPDATE pending_orders SET status = 'filled', status_note = ? WHERE id = ?",
                    (f"filled {shares}sh @ {exec_buy_px:.1f} on {trading_date}", oid),
                )
                new_pos = {
                    "id": pos_id,
                    "code": code,
                    "name": str(order["name"]),
                    "sector33": str(order["sector33"] or "-"),
                    "signal_date": str(order["signal_date"]),
                    "entry_date": trading_date,
                    "signal_score": float(order["score"]),
                    "shares": shares,
                    "raw_entry_open": open_px,
                    "entry_price": exec_buy_px,
                    "stop_price": stop_px,
                    "take_profit_price": tp_px,
                    "peak_price": open_px,
                    "trailing_active": 0,
                    "entry_atr": order["atr_14"],
                    "holding_days": 0,
                    "last_close": open_px,
                    "status": "open",
                }
                open_by_code[code] = new_pos
                opened_today.append(
                    {
                        "code": code,
                        "name": new_pos["name"],
                        "shares": shares,
                        "raw_open": open_px,
                        "entry_price": exec_buy_px,
                        "stop_price": stop_px,
                        "budget_jpy": cost_jpy,
                    }
                )

            # 2) Intraday & close exit checks for all open positions
            for code in list(open_by_code.keys()):
                pos = open_by_code[code]
                bar = daily_bars.get(code)
                holding_days = int(pos["holding_days"]) + 1

                if bar is None:
                    self.conn.execute(
                        "UPDATE positions SET holding_days = ? WHERE id = ?",
                        (holding_days, pos["id"]),
                    )
                    pos["holding_days"] = holding_days
                    continue

                open_px = float(bar["open"])
                high_px = float(bar["high"])
                low_px = float(bar["low"])
                close_px = float(bar["close"])
                is_entry_day = str(pos["entry_date"]) == trading_date
                stop_px = float(pos["stop_price"])
                tp_px = float(pos["take_profit_price"]) if pos["take_profit_price"] is not None else None
                trailing_active = bool(pos["trailing_active"])

                exit_raw_px: float | None = None
                exit_reason: str | None = None

                stop_tag = "trailing_stop" if trailing_active else "stop_loss"
                if (not is_entry_day) and (open_px <= stop_px):
                    exit_raw_px = open_px
                    exit_reason = f"{stop_tag}_gap"
                elif low_px <= stop_px:
                    exit_raw_px = stop_px
                    exit_reason = stop_tag
                elif tp_px is not None:
                    if (not is_entry_day) and (open_px >= tp_px):
                        exit_raw_px = open_px
                        exit_reason = "take_profit_gap"
                    elif high_px >= tp_px:
                        exit_raw_px = tp_px
                        exit_reason = "take_profit"

                if exit_raw_px is None and holding_days >= cfg.max_holding_days:
                    exit_raw_px = close_px
                    exit_reason = "time_stop"

                if exit_raw_px is not None and exit_reason is not None:
                    exec_sell_px = exit_raw_px * (1.0 - half_cost)
                    shares = int(pos["shares"])
                    entry_px = float(pos["entry_price"])
                    gross_entry = shares * entry_px
                    net_exit = shares * exec_sell_px
                    pnl_jpy = net_exit - gross_entry
                    pnl_pct = (exec_sell_px / entry_px) - 1.0
                    cash += net_exit

                    self.conn.execute(
                        "UPDATE positions SET status = 'closed', holding_days = ?, last_close = ? WHERE id = ?",
                        (holding_days, close_px, pos["id"]),
                    )
                    self.conn.execute(
                        """
                        INSERT INTO trades (
                            position_id, code, name, signal_date, entry_date, exit_date,
                            shares, entry_price, exit_price, gross_entry_value, net_exit_value,
                            pnl_jpy, pnl_pct, holding_days, exit_reason
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            pos["id"],
                            code,
                            pos["name"],
                            pos["signal_date"],
                            pos["entry_date"],
                            trading_date,
                            shares,
                            entry_px,
                            exec_sell_px,
                            gross_entry,
                            net_exit,
                            pnl_jpy,
                            pnl_pct,
                            holding_days,
                            exit_reason,
                        ),
                    )
                    open_by_code.pop(code)
                    closed_today.append(
                        {
                            "code": code,
                            "name": pos["name"],
                            "shares": shares,
                            "entry_price": entry_px,
                            "exit_price": exec_sell_px,
                            "pnl_jpy": pnl_jpy,
                            "pnl_pct": pnl_pct * 100.0,
                            "holding_days": holding_days,
                            "exit_reason": exit_reason,
                        }
                    )
                else:
                    # Update causal end-of-day trailing stop for NEXT trading day
                    peak_px = max(float(pos["peak_price"]), high_px)
                    new_stop = stop_px
                    new_trailing = trailing_active
                    if cfg.enable_trailing_stop:
                        gain_from_entry = (peak_px / float(pos["entry_price"])) - 1.0
                        if gain_from_entry >= cfg.trailing_activation_pct:
                            new_trailing = True
                            breakeven_floor = float(pos["entry_price"]) * (1.0 + half_cost)
                            cur_atr = bar.get("atr_14")
                            if (
                                cfg.trailing_atr_mult is not None
                                and cur_atr is not None
                                and np.isfinite(cur_atr)
                                and cur_atr > 0
                            ):
                                trail_cand = peak_px - cfg.trailing_atr_mult * float(cur_atr)
                            else:
                                trail_cand = peak_px * (1.0 - cfg.trailing_stop_pct)
                            new_stop = max(new_stop, breakeven_floor, trail_cand)

                    self.conn.execute(
                        """
                        UPDATE positions
                        SET holding_days = ?, last_close = ?, peak_price = ?, stop_price = ?, trailing_active = ?
                        WHERE id = ?
                        """,
                        (holding_days, close_px, peak_px, new_stop, 1 if new_trailing else 0, pos["id"]),
                    )
                    pos["holding_days"] = holding_days
                    pos["last_close"] = close_px
                    pos["peak_price"] = peak_px
                    pos["stop_price"] = new_stop
                    pos["trailing_active"] = 1 if new_trailing else 0

            # 3) Mark-to-market & persist snapshot
            holdings_val = sum(int(p["shares"]) * float(p["last_close"]) for p in open_by_code.values())
            equity = cash + holdings_val
            peak_equity = max(peak_equity, equity)
            dd_pct = ((equity / peak_equity) - 1.0) * 100.0 if peak_equity > 0 else 0.0
            max_dd_pct = max(max_dd_pct, -dd_pct)
            total_pnl = equity - initial_cap
            total_pnl_pct = (total_pnl / initial_cap) * 100.0 if initial_cap > 0 else 0.0

            self.conn.execute(
                """
                UPDATE account_meta
                SET cash_jpy = ?, peak_equity_jpy = ?, max_drawdown_pct = ?, last_processed_date = ?
                WHERE id = 1
                """,
                (cash, peak_equity, max_dd_pct, trading_date),
            )
            self.conn.execute(
                """
                INSERT OR REPLACE INTO daily_snapshots (
                    date, cash_jpy, holdings_value_jpy, equity_jpy, initial_capital_jpy,
                    total_pnl_jpy, total_pnl_pct, drawdown_pct, max_drawdown_pct,
                    n_positions, opened_today_count, closed_today_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trading_date,
                    cash,
                    holdings_val,
                    equity,
                    initial_cap,
                    total_pnl,
                    total_pnl_pct,
                    dd_pct,
                    max_dd_pct,
                    len(open_by_code),
                    len(opened_today),
                    len(closed_today),
                ),
            )

        return self._build_summary_from_state(
            trading_date=trading_date,
            already_processed=False,
            opened=opened_today,
            closed=closed_today,
        )

    def _build_summary_from_state(
        self,
        trading_date: str,
        *,
        already_processed: bool,
        opened: list[dict[str, Any]],
        closed: list[dict[str, Any]],
    ) -> DayUpdateSummary:
        meta = self.get_account_meta()
        open_pos = self.get_open_positions()
        holdings = sum(int(p["shares"]) * float(p["last_close"]) for p in open_pos)
        cash = float(meta["cash_jpy"])
        equity = cash + holdings
        initial = float(meta["initial_capital_jpy"])
        peak = float(meta["peak_equity_jpy"])
        dd_pct = ((equity / peak) - 1.0) * 100.0 if peak > 0 else 0.0

        tr_row = self.conn.execute(
            "SELECT COUNT(*) AS cnt, SUM(CASE WHEN pnl_jpy > 0 THEN 1 ELSE 0 END) AS wins FROM trades"
        ).fetchone()
        cnt = int(tr_row["cnt"] or 0)
        wins = int(tr_row["wins"] or 0)
        win_rate = (wins / cnt * 100.0) if cnt > 0 else 0.0

        enriched_pos: list[dict[str, Any]] = []
        for p in open_pos:
            u_pnl = (float(p["last_close"]) - float(p["entry_price"])) * int(p["shares"])
            u_pct = ((float(p["last_close"]) / float(p["entry_price"])) - 1.0) * 100.0
            enriched_pos.append(
                {
                    **p,
                    "unrealized_pnl_jpy": u_pnl,
                    "unrealized_pnl_pct": u_pct,
                }
            )

        return DayUpdateSummary(
            trading_date=trading_date,
            already_processed=already_processed,
            initial_capital_jpy=initial,
            cash_jpy=cash,
            holdings_value_jpy=holdings,
            equity_jpy=equity,
            total_pnl_jpy=equity - initial,
            total_pnl_pct=((equity / initial) - 1.0) * 100.0 if initial > 0 else 0.0,
            drawdown_pct=dd_pct,
            max_drawdown_pct=float(meta["max_drawdown_pct"]),
            opened_today=opened,
            closed_today=closed,
            open_positions=enriched_pos,
            total_closed_trades=cnt,
            win_rate_pct=win_rate,
        )

    def export_csv_snapshots(self, export_dir: str | Path = "data/paper_trade") -> dict[str, Path]:
        out_dir = Path(export_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        paths: dict[str, Path] = {}
        for tbl in ("positions", "trades", "daily_snapshots", "pending_orders"):
            df = pd.read_sql_query(f"SELECT * FROM {tbl}", self.conn)
            p = out_dir / f"{tbl}.csv"
            df.to_csv(p, index=False, encoding="utf-8-sig")
            paths[tbl] = p
        return paths
