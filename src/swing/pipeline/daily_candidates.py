from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.swing.backtest.simulator import _compute_stop_and_target
from src.swing.backtest.threshold import apply_causal_rolling_quantile_threshold
from src.swing.config import AppConfig
from src.swing.data.earnings import apply_earnings_and_volatility_filter
from src.swing.data.storage import cache_exists, load_dataframe
from src.swing.data.universe import apply_point_in_time_universe
from src.swing.features.builder import build_features_and_targets, get_feature_columns
from src.swing.models.lgbm_model import GlobalLGBMModel

logger = logging.getLogger(__name__)


@dataclass
class BuyCandidate:
    signal_date: str
    code: str
    name: str
    sector33: str
    score: float
    dynamic_threshold: float
    passed_threshold: bool
    latest_close: float
    recommended_entry_price: float
    stop_loss_price: float
    stop_loss_pct_from_entry: float
    trailing_activation_price: float
    recommended_shares: int
    estimated_budget_jpy: float
    atr_14: float
    atr_pct_14: float
    ret_5d_pct: float
    ret_20d_pct: float
    sma_dev_20_pct: float
    rsi_14: float
    avg_turnover_20d_jpy: float
    nikkei_sma_dev_20_pct: float

    def to_dict(self) -> dict:
        return asdict(self)


def compute_order_plan(
    latest_close: float,
    atr_14: float,
    cfg: AppConfig,
    account_equity_jpy: float | None = None,
) -> dict[str, float | int]:
    """Compute realistic S-kabu (1-share) order sizing and protective stop levels."""
    equity = float(account_equity_jpy if account_equity_jpy is not None else cfg.portfolio.initial_capital_jpy)
    half_cost = cfg.portfolio.round_trip_cost_pct / 2.0
    est_entry = float(latest_close)
    exec_buy_px = est_entry * (1.0 + half_cost)

    stop_px, _ = _compute_stop_and_target(exec_buy_px, atr_14, cfg.portfolio)
    stop_pct = (stop_px / exec_buy_px) - 1.0
    trail_act_px = exec_buy_px * (1.0 + cfg.portfolio.trailing_activation_pct)

    max_budget = equity * cfg.portfolio.max_position_pct
    shares = int(math.floor(max_budget / exec_buy_px)) if exec_buy_px > 0 else 0
    est_budget = shares * exec_buy_px

    return {
        "recommended_entry_price": round(est_entry, 1),
        "stop_loss_price": round(stop_px, 1),
        "stop_loss_pct_from_entry": round(stop_pct * 100.0, 2),
        "trailing_activation_price": round(trail_act_px, 1),
        "recommended_shares": shares,
        "estimated_budget_jpy": round(est_budget, 0),
    }


def extract_daily_candidates(
    ohlcv_df: pd.DataFrame,
    bench_df: pd.DataFrame,
    earnings_df: pd.DataFrame | None,
    jpx_master_df: pd.DataFrame | None,
    cfg: AppConfig,
    *,
    as_of_date: pd.Timestamp | None = None,
    account_equity_jpy: float | None = None,
    preview_top_n: int | None = None,
) -> tuple[list[BuyCandidate], pd.DataFrame, dict]:
    """Train the Phase 1 adopted model up to `as_of_date` (strictly causal) and extract
    top 3-5 buy candidates for the next trading day's open.

    - Uses 10y Expanding + Exponential Time-Decay (half-life 2.5y) + 10d excess return regression.
    - Applies PIT liquidity/price universe, earnings/volatility blackout, overheat/crash filter,
      and causal 60-day rolling quantile threshold (`q=0.995`, floor `0.50`).
    - If `preview_top_n` is set, returns top-N eligible stocks even when none cross `q=0.995`
      (useful for end-to-end verification of Phase 2 on quiet days).
    """
    pit = apply_point_in_time_universe(
        ohlcv_df,
        min_avg_turnover_jpy=cfg.data.min_avg_turnover_jpy,
        min_price_jpy=cfg.data.min_price_jpy,
        turnover_window_days=cfg.data.turnover_window_days,
        max_universe_size=cfg.data.target_universe_size,
    )
    ev = apply_earnings_and_volatility_filter(pit, earnings_df, cfg.earnings_filter)
    panel = build_features_and_targets(ev, bench_df, cfg.features, cfg.target)
    feat_cols = get_feature_columns(panel)

    all_dates = np.sort(panel["date"].unique())
    if len(all_dates) == 0:
        raise RuntimeError("Empty market panel")

    target_date = pd.Timestamp(all_dates[-1]) if as_of_date is None else pd.Timestamp(as_of_date).normalize()
    if target_date not in set(pd.to_datetime(all_dates)):
        valid_prior = [pd.Timestamp(d) for d in all_dates if pd.Timestamp(d) <= target_date]
        if not valid_prior:
            raise ValueError(f"No trading dates <= {target_date}")
        target_date = valid_prior[-1]

    panel_upto = panel[panel["date"] <= target_date].copy()
    dates_upto = np.sort(panel_upto["date"].unique())

    # Strictly causal training cutoff: leave `purge_days` before target_date's scoring window
    # We score the last `lookback_days` days using a model fitted strictly BEFORE the scoring window
    # for causal threshold history, OR fit up to `target_date - horizon_days - 1` for live production.
    # For production live inference as of `target_date`:
    #   - Every label `target` at date <= target_date - horizon_days is ALREADY 100% realized by `target_date`!
    #   - We score the last `lookback_days` days (ending on `target_date`) to compute the rolling quantile threshold.
    h = int(cfg.target.horizon_days)
    if len(dates_upto) <= h + 60:
        raise ValueError("Not enough history to train daily production model")

    # Model for scoring recent lookback window + today: train strictly before the window's labels would leak
    # To keep rolling threshold history strictly out-of-sample, prefer cached OOS history when dates overlap,
    # and train fresh model on all realized labels (date <= dates_upto[-h-1]) for `target_date`.
    realized_cutoff = pd.Timestamp(dates_upto[-(h + 1)])
    train_df = panel_upto[panel_upto["date"] <= realized_cutoff].copy()
    score_window_start = pd.Timestamp(dates_upto[max(0, len(dates_upto) - cfg.dynamic_threshold.lookback_days)])
    recent_panel = panel_upto[panel_upto["date"] >= score_window_start].copy()

    # Use pre-trained OOS history for the past 59 days if available so the threshold distribution is pure OOS
    decay_cache = Path(cfg.data.processed_dir) / "oos_lgbm_10d_reg_C_10y_decay_913d.parquet"
    model = GlobalLGBMModel(
        params=dict(cfg.models.get("lgbm", {})),
        task_type="regression" if cfg.target.mode == "excess_return_reg" else "classification",
        purge_days=cfg.walk_forward.purge_days,
    )
    logger.info(
        "Training live GlobalLGBMModel on realized data up to %s (%d rows, half_life=%s)",
        realized_cutoff.strftime("%Y-%m-%d"),
        len(train_df),
        model.time_decay_half_life_days,
    )
    model.fit(train_df, feat_cols, target_col="target")

    today_panel = panel_upto[panel_upto["date"] == target_date].copy()
    today_scores = model.predict_scores(today_panel, feat_cols)

    # Assemble recent 60-day score history for causal rolling threshold
    if cache_exists(decay_cache):
        hist_oos = load_dataframe(decay_cache)
        hist_oos["date"] = pd.to_datetime(hist_oos["date"]).dt.tz_localize(None).dt.normalize()
        hist_sub = hist_oos[
            (hist_oos["date"] >= score_window_start) & (hist_oos["date"] < target_date)
        ][["date", "code", "score"]].copy()
        if hist_sub["date"].nunique() >= 20:
            recent_scores = pd.concat([hist_sub, today_scores], ignore_index=True)
        else:
            recent_scores = model.predict_scores(recent_panel, feat_cols)
    else:
        recent_scores = model.predict_scores(recent_panel, feat_cols)

    # Apply overheat & Nikkei crash regime filter (causal)
    if cfg.overheat_filter.enabled:
        f_cols = [c for c in ("date", "code", "sma_dev_20", "rsi_14", "nikkei_sma_dev_20") if c in recent_panel.columns]
        merged = recent_scores.merge(recent_panel[f_cols], on=["date", "code"], how="left")
        keep = pd.Series(True, index=merged.index)
        if "sma_dev_20" in merged.columns:
            keep &= merged["sma_dev_20"].fillna(0.0) <= cfg.overheat_filter.max_sma_dev_20
        if "rsi_14" in merged.columns:
            keep &= merged["rsi_14"].fillna(0.5) <= cfg.overheat_filter.max_rsi_14
        if "nikkei_sma_dev_20" in merged.columns:
            keep &= merged["nikkei_sma_dev_20"].fillna(0.0) >= cfg.overheat_filter.min_nikkei_sma_dev_20
        filtered_scores = merged[["date", "code", "score"]].copy()
        filtered_scores.loc[~keep, "score"] = 0.0
    else:
        filtered_scores = recent_scores

    if cfg.dynamic_threshold.enabled:
        dyn = apply_causal_rolling_quantile_threshold(
            filtered_scores,
            recent_panel,
            quantile=cfg.dynamic_threshold.quantile,
            lookback_days=cfg.dynamic_threshold.lookback_days,
            min_floor_score=cfg.dynamic_threshold.min_floor_score,
            universe_only=True,
        )
        today_dyn = dyn[dyn["date"] == target_date].copy()
    else:
        today_dyn = filtered_scores[filtered_scores["date"] == target_date].copy()
        today_dyn["raw_score"] = today_dyn["score"]
        today_dyn["dynamic_threshold"] = cfg.portfolio.min_score_threshold
        today_dyn["passed_dynamic_threshold"] = today_dyn["raw_score"] >= cfg.portfolio.min_score_threshold

    # Join today's bar metrics + JPX master names
    today_full = today_dyn.merge(today_panel, on=["date", "code"], how="inner")
    if jpx_master_df is not None and not jpx_master_df.empty:
        jm = jpx_master_df[["code", "name", "sector33"]].copy()
        jm["code"] = jm["code"].astype(str)
        today_full["code"] = today_full["code"].astype(str)
        today_full = today_full.merge(jm, on="code", how="left")
    else:
        today_full["name"] = today_full["code"]
        today_full["sector33"] = "-"

    eligible = today_full[
        today_full["in_universe"].fillna(False)
        & today_full["entry_allowed_by_event"].fillna(True)
        & (today_full["raw_score"] > 0.0)
    ].sort_values(["raw_score", "code"], ascending=[False, True])

    passed = eligible[eligible["passed_dynamic_threshold"].fillna(False)]
    top_k = int(cfg.portfolio.top_k_candidates_per_day)

    if len(passed) > 0:
        chosen = passed.head(top_k)
        selection_mode = "strict_threshold"
    elif preview_top_n is not None and preview_top_n > 0:
        chosen = eligible.head(int(preview_top_n))
        selection_mode = f"preview_top_{preview_top_n}"
    else:
        chosen = passed
        selection_mode = "no_candidates"

    candidates: list[BuyCandidate] = []
    for row in chosen.itertuples(index=False):
        latest_close = float(row.close)
        atr_14 = float(row.atr_14) if pd.notna(row.atr_14) else latest_close * 0.03
        plan = compute_order_plan(latest_close, atr_14, cfg, account_equity_jpy=account_equity_jpy)
        candidates.append(
            BuyCandidate(
                signal_date=target_date.strftime("%Y-%m-%d"),
                code=str(row.code),
                name=str(getattr(row, "name", row.code) or row.code),
                sector33=str(getattr(row, "sector33", "-") or "-"),
                score=float(row.raw_score),
                dynamic_threshold=float(row.dynamic_threshold),
                passed_threshold=bool(row.passed_dynamic_threshold),
                latest_close=round(latest_close, 1),
                recommended_entry_price=float(plan["recommended_entry_price"]),
                stop_loss_price=float(plan["stop_loss_price"]),
                stop_loss_pct_from_entry=float(plan["stop_loss_pct_from_entry"]),
                trailing_activation_price=float(plan["trailing_activation_price"]),
                recommended_shares=int(plan["recommended_shares"]),
                estimated_budget_jpy=float(plan["estimated_budget_jpy"]),
                atr_14=round(atr_14, 1),
                atr_pct_14=round(float(getattr(row, "atr_pct_14", atr_14 / latest_close)) * 100.0, 2),
                ret_5d_pct=round(float(getattr(row, "ret_5d", 0.0) or 0.0) * 100.0, 2),
                ret_20d_pct=round(float(getattr(row, "ret_20d", 0.0) or 0.0) * 100.0, 2),
                sma_dev_20_pct=round(float(getattr(row, "sma_dev_20", 0.0) or 0.0) * 100.0, 2),
                rsi_14=round(float(getattr(row, "rsi_14", 0.5) or 0.5) * 100.0, 1),
                avg_turnover_20d_jpy=float(getattr(row, "avg_turnover_20d", 0.0) or 0.0),
                nikkei_sma_dev_20_pct=round(float(getattr(row, "nikkei_sma_dev_20", 0.0) or 0.0) * 100.0, 2),
            )
        )

    meta = {
        "signal_date": target_date.strftime("%Y-%m-%d"),
        "universe_count": int(today_full["in_universe"].sum()),
        "eligible_count": int(len(eligible)),
        "passed_count": int(len(passed)),
        "dynamic_threshold": float(today_dyn["dynamic_threshold"].iloc[0]) if not today_dyn.empty else cfg.dynamic_threshold.min_floor_score,
        "selection_mode": selection_mode,
    }
    return candidates, panel_upto, meta
