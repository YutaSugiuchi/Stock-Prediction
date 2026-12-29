from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.swing.backtest.simulator import _compute_stop_and_target, compute_position_shares
from src.swing.backtest.threshold import apply_causal_rolling_quantile_threshold
from src.swing.config import AppConfig
from src.swing.data.earnings import apply_earnings_and_volatility_filter
from src.swing.data.sanitizer import detect_unadjusted_split_anomalies
from src.swing.data.storage import cache_exists, load_dataframe, save_dataframe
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

    shares = compute_position_shares(
        equity_jpy=equity,
        cash_jpy=equity,
        exec_buy_px=exec_buy_px,
        stop_px=stop_px,
        cfg=cfg.portfolio,
    )
    est_budget = shares * exec_buy_px

    return {
        "recommended_entry_price": round(est_entry, 1),
        "stop_loss_price": round(stop_px, 1),
        "stop_loss_pct_from_entry": round(stop_pct * 100.0, 2),
        "trailing_activation_price": round(trail_act_px, 1),
        "recommended_shares": shares,
        "estimated_budget_jpy": round(est_budget, 0),
    }


def filter_candidates_against_portfolio(
    candidates: list[BuyCandidate],
    open_positions: list[dict[str, Any]] | None,
    *,
    max_positions_per_sector: int | None = 1,
    top_k: int = 5,
) -> tuple[list[BuyCandidate], list[dict[str, Any]]]:
    """Filter ranked Phase 1 buy candidates BEFORE Phase 2 (news/LLM Veto) by removing:
    1. Stocks already held in `open_positions` (cannot double-buy),
    2. Stocks whose TSE 33-sector already reached `max_positions_per_sector` in `open_positions`,
    3. Duplicate sectors within the same day's actionable list beyond `max_positions_per_sector`.

    Returns `(actionable_candidates_up_to_top_k, skipped_records)`.
    """
    held_codes: set[str] = set()
    held_sector_counts: dict[str, int] = {}
    for pos in open_positions or []:
        code = str(pos.get("code") or "").strip()
        if code:
            held_codes.add(code)
        sec = str(pos.get("sector33") or "").strip()
        if sec and sec != "-":
            held_sector_counts[sec] = held_sector_counts.get(sec, 0) + 1

    actionable: list[BuyCandidate] = []
    skipped: list[dict[str, Any]] = []
    picked_sector_counts: dict[str, int] = {}
    sec_cap = int(max_positions_per_sector) if max_positions_per_sector and max_positions_per_sector > 0 else None

    for cand in candidates:
        code = str(cand.code).strip()
        sec = str(cand.sector33 or "").strip()

        if code in held_codes:
            skipped.append(
                {
                    "code": code,
                    "name": cand.name,
                    "sector33": sec or "-",
                    "score": float(cand.score),
                    "skip_category": "already_held",
                    "skip_reason": "保有中",
                }
            )
            continue

        if sec_cap is not None and sec and sec != "-":
            if held_sector_counts.get(sec, 0) >= sec_cap:
                skipped.append(
                    {
                        "code": code,
                        "name": cand.name,
                        "sector33": sec,
                        "score": float(cand.score),
                        "skip_category": "sector_cap_held",
                        "skip_reason": f"業種上限({sec}保有中)",
                    }
                )
                continue
            if picked_sector_counts.get(sec, 0) >= sec_cap:
                skipped.append(
                    {
                        "code": code,
                        "name": cand.name,
                        "sector33": sec,
                        "score": float(cand.score),
                        "skip_category": "sector_cap_daily",
                        "skip_reason": f"当日同業種上限({sec})",
                    }
                )
                continue

        if len(actionable) < int(top_k):
            actionable.append(cand)
            if sec and sec != "-":
                picked_sector_counts[sec] = picked_sector_counts.get(sec, 0) + 1

    return actionable, skipped


def annotate_meta_with_portfolio_skips(
    meta: dict[str, Any],
    skipped_portfolio: list[dict[str, Any]],
) -> None:
    """Attach portfolio skip details to `meta` and annotate TOP10 / TOP3 rows for reporting."""
    meta["skipped_portfolio_candidates"] = list(skipped_portfolio)
    skip_map = {str(s["code"]): str(s["skip_reason"]) for s in skipped_portfolio}
    if not skip_map:
        return
    for key in ("top_ranked_preview", "top_ranked_top10"):
        for item in meta.get(key) or []:
            c = str(item.get("code") or "")
            if c in skip_map:
                item["portfolio_skip_reason"] = skip_map[c]
                if item.get("filter_status") == "合格":
                    item["filter_status"] = f"合格({skip_map[c]})"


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
    open_positions: list[dict[str, Any]] | None = None,
    return_all_passed: bool = False,
) -> tuple[list[BuyCandidate], pd.DataFrame, dict]:
    """Train the Phase 1 adopted model up to `as_of_date` (strictly causal) and extract
    top 3-5 buy candidates for the next trading day's open.

    - Uses 10y Expanding + Exponential Time-Decay (half-life 2.5y) + 10d excess return regression.
    - Quarantines unadjusted stock-split / price-jump anomalies (>30% 1-day jump within recent 25d)
      BEFORE feature calculation, inference, and dynamic-threshold OOS history updates.
    - Applies PIT liquidity/price universe, earnings/volatility blackout, overheat/crash filter,
      and causal 60-day rolling quantile threshold (`q=0.995`, floor `0.50`).
    - If `preview_top_n` is set, returns top-N eligible stocks even when none cross `q=0.995`
      (useful for end-to-end verification of Phase 2 on quiet days).
    """
    # Pre-feature causal split/price-anomaly quarantine (before PIT, feature engineering, & inference)
    raw_dates_ser = pd.to_datetime(ohlcv_df["date"], errors="coerce")
    if getattr(raw_dates_ser.dt, "tz", None) is not None:
        raw_dates_ser = raw_dates_ser.dt.tz_localize(None)
    raw_dates = np.sort(raw_dates_ser.dropna().dt.normalize().unique())
    if len(raw_dates) == 0:
        raise RuntimeError("Empty market OHLCV data")
    pre_target_date = pd.Timestamp(raw_dates[-1]) if as_of_date is None else pd.Timestamp(as_of_date).normalize()
    if pre_target_date not in set(pd.to_datetime(raw_dates)):
        valid_prior_raw = [pd.Timestamp(d) for d in raw_dates if pd.Timestamp(d) <= pre_target_date]
        if not valid_prior_raw:
            raise ValueError(f"No trading dates <= {pre_target_date}")
        pre_target_date = valid_prior_raw[-1]

    split_jump_limit = min(0.30, float(cfg.data.max_abs_daily_return))
    split_anomalies = detect_unadjusted_split_anomalies(
        ohlcv_df,
        as_of_date=pre_target_date,
        max_abs_daily_return=split_jump_limit,
        lookback_days=25,
    )
    quarantined_codes = set(split_anomalies.keys())
    if quarantined_codes:
        logger.warning(
            "Quarantining %d ticker(s) before feature/inference due to suspected unadjusted split / >%.0f%% 1d jump: %s",
            len(quarantined_codes),
            split_jump_limit * 100.0,
            ", ".join(
                f"{c} ({split_anomalies[c]['jump_date']}: {split_anomalies[c]['jump_pct']:+.1f}%)"
                for c in sorted(quarantined_codes)[:10]
            ),
        )
        clean_ohlcv_df = ohlcv_df[~ohlcv_df["code"].astype(str).str.strip().isin(quarantined_codes)].copy()
    else:
        clean_ohlcv_df = ohlcv_df

    pit = apply_point_in_time_universe(
        clean_ohlcv_df,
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

    # Assemble strictly Out-Of-Sample recent 60-day score history for causal rolling threshold.
    # Never score the past 59 days in-sample with the live model, as in-sample scores are
    # systematically inflated and would distort the dynamic quantile threshold upward.
    # Version cache by model configuration signature so model updates never mix old/new scales.
    import hashlib
    import json as _json

    lgbm_sig_payload = {
        "target_mode": cfg.target.mode,
        "task_type": model.task_type,
        "half_life": model.time_decay_half_life_days,
        "use_early_stopping": model.use_early_stopping,
        "n_ensemble_seeds": model.n_ensemble_seeds,
        "n_estimators": cfg.models.get("lgbm", {}).get("n_estimators"),
        "colsample_bytree": cfg.models.get("lgbm", {}).get("colsample_bytree"),
    }
    model_sig = hashlib.sha1(
        _json.dumps(lgbm_sig_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:10]
    live_oos_cache = Path(cfg.data.processed_dir) / f"live_oos_score_history_{model_sig}.parquet"
    is_legacy_model = model.use_early_stopping and model.n_ensemble_seeds == 1
    decay_cache = Path(cfg.data.processed_dir) / "oos_lgbm_10d_reg_C_10y_decay_913d.parquet"

    cache_candidates = (live_oos_cache, decay_cache) if is_legacy_model else (live_oos_cache,)
    hist_frames: list[pd.DataFrame] = []
    for cache_p in cache_candidates:
        if cache_exists(cache_p):
            loaded = load_dataframe(cache_p)
            loaded["date"] = pd.to_datetime(loaded["date"]).dt.tz_localize(None).dt.normalize()
            sub = loaded[
                (loaded["date"] >= score_window_start) & (loaded["date"] < target_date)
            ][["date", "code", "score"]].copy()
            if len(sub) > 0:
                hist_frames.append(sub)

    if hist_frames:
        hist_sub = pd.concat(hist_frames, ignore_index=True).drop_duplicates(subset=["date", "code"], keep="first")
        if quarantined_codes:
            hist_sub = hist_sub[~hist_sub["code"].astype(str).str.strip().isin(quarantined_codes)].copy()
    else:
        hist_sub = pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "code": pd.Series(dtype=str), "score": pd.Series(dtype=float)})

    expected_hist_dates = [
        pd.Timestamp(d) for d in dates_upto if score_window_start <= pd.Timestamp(d) < target_date
    ]
    existing_hist_dates = set(pd.to_datetime(hist_sub["date"]).unique()) if len(hist_sub) > 0 else set()
    missing_hist_dates = sorted(set(expected_hist_dates) - existing_hist_dates)

    if missing_hist_dates:
        # Train a strictly causal OOS bootstrap model BEFORE the earliest missing history date
        earliest_missing = missing_hist_dates[0]
        earliest_idx = int(np.searchsorted(dates_upto, np.datetime64(earliest_missing)))
        hist_train_end_idx = earliest_idx - cfg.walk_forward.purge_days - 1
        if hist_train_end_idx >= 120:
            hist_cutoff = pd.Timestamp(dates_upto[hist_train_end_idx])
            hist_train_df = panel_upto[panel_upto["date"] <= hist_cutoff].copy()
            hist_model = GlobalLGBMModel(
                params=dict(cfg.models.get("lgbm", {})),
                task_type="regression" if cfg.target.mode == "excess_return_reg" else "classification",
                purge_days=cfg.walk_forward.purge_days,
            )
            logger.info(
                "Bootstrapping strictly OOS threshold history (%d missing days) with model trained up to %s",
                len(missing_hist_dates),
                hist_cutoff.strftime("%Y-%m-%d"),
            )
            hist_model.fit(hist_train_df, feat_cols, target_col="target")
            missing_panel = recent_panel[recent_panel["date"].isin(set(missing_hist_dates))].copy()
            boot_scores = hist_model.predict_scores(missing_panel, feat_cols)
            parts = [df_p for df_p in (hist_sub, boot_scores) if len(df_p) > 0]
            hist_sub = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["date", "code"], keep="last")
        else:
            logger.warning("Insufficient pre-window history for OOS bootstrap; falling back to live model scores.")
            hist_sub = model.predict_scores(recent_panel[recent_panel["date"] < target_date], feat_cols)

    score_parts = [df_p for df_p in (hist_sub, today_scores) if len(df_p) > 0]
    recent_scores = (
        pd.concat(score_parts, ignore_index=True)
        .drop_duplicates(subset=["date", "code"], keep="last")
        .sort_values(["date", "code"])
        .reset_index(drop=True)
    )
    if quarantined_codes:
        recent_scores = recent_scores[
            ~recent_scores["code"].astype(str).str.strip().isin(quarantined_codes)
        ].reset_index(drop=True)
    recent_scores["date"] = pd.to_datetime(recent_scores["date"]).dt.tz_localize(None).dt.normalize().astype(recent_panel["date"].dtype)

    # Persist growing live OOS score history so future runs (including GitHub Actions cache)
    # reuse exact past OOS scores with zero extra training overhead.
    try:
        if cache_exists(live_oos_cache):
            prev_live = load_dataframe(live_oos_cache)
            prev_live["date"] = pd.to_datetime(prev_live["date"]).dt.tz_localize(None).dt.normalize()
            if quarantined_codes:
                prev_live = prev_live[
                    ~(
                        prev_live["code"].astype(str).str.strip().isin(quarantined_codes)
                        & (prev_live["date"] >= score_window_start)
                    )
                ]
            to_store = (
                pd.concat([prev_live[["date", "code", "score"]], recent_scores], ignore_index=True)
                .drop_duplicates(subset=["date", "code"], keep="last")
            )
        else:
            to_store = recent_scores.copy()
        # Keep recent 120 trading days to keep cache tiny (~1MB)
        keep_dates = sorted(to_store["date"].unique())[-120:]
        to_store = to_store[to_store["date"].isin(set(keep_dates))].reset_index(drop=True)
        save_dataframe(to_store, live_oos_cache, index=False)
    except Exception as exc:
        logger.debug("Could not persist live_oos_score_history cache: %s", exc)

    # Preserve unfiltered scores for today's diagnostics (always-on TOP3, TOP10, histogram)
    today_raw_scores = (
        recent_scores[recent_scores["date"] == target_date][["date", "code", "score"]]
        .rename(columns={"score": "unfiltered_score"})
        .copy()
    )

    # Apply overheat, volatility cap & Nikkei/VIX crash regime filter (causal)
    if cfg.overheat_filter.enabled:
        f_cols = [
            c
            for c in ("date", "code", "sma_dev_20", "rsi_14", "nikkei_sma_dev_20", "atr_pct_14", "vix_level_norm")
            if c in recent_panel.columns
        ]
        merged = recent_scores.merge(recent_panel[f_cols], on=["date", "code"], how="left")
        keep = pd.Series(True, index=merged.index)
        if "sma_dev_20" in merged.columns:
            keep &= merged["sma_dev_20"].fillna(0.0) <= cfg.overheat_filter.max_sma_dev_20
        if "rsi_14" in merged.columns:
            keep &= merged["rsi_14"].fillna(0.5) <= cfg.overheat_filter.max_rsi_14
        if "nikkei_sma_dev_20" in merged.columns:
            keep &= merged["nikkei_sma_dev_20"].fillna(0.0) >= cfg.overheat_filter.min_nikkei_sma_dev_20
        if cfg.overheat_filter.max_atr_pct_14 is not None and "atr_pct_14" in merged.columns:
            keep &= merged["atr_pct_14"].fillna(0.0) <= float(cfg.overheat_filter.max_atr_pct_14)
        if cfg.overheat_filter.max_vix_level is not None and "vix_level_norm" in merged.columns:
            keep &= merged["vix_level_norm"].fillna(0.0) <= (float(cfg.overheat_filter.max_vix_level) / 20.0)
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

    # Join today's bar metrics + unfiltered scores + JPX master names
    today_full = today_dyn.merge(today_panel, on=["date", "code"], how="inner")
    if not today_raw_scores.empty:
        today_full = today_full.merge(today_raw_scores, on=["date", "code"], how="left")
    if "unfiltered_score" not in today_full.columns:
        today_full["unfiltered_score"] = today_full["raw_score"]
    else:
        today_full["unfiltered_score"] = today_full["unfiltered_score"].fillna(today_full["raw_score"])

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
    ].copy()
    if "avg_turnover_20d" in eligible.columns:
        eligible = eligible.sort_values(
            ["raw_score", "avg_turnover_20d", "code"],
            ascending=[False, False, True],
        )
    else:
        eligible = eligible.sort_values(["raw_score", "code"], ascending=[False, True])

    passed = eligible[eligible["passed_dynamic_threshold"].fillna(False)]
    top_k = int(cfg.portfolio.top_k_candidates_per_day)
    sec_cap = cfg.portfolio.max_positions_per_sector

    def _select_diversified(df_in: pd.DataFrame, limit: int) -> pd.DataFrame:
        if df_in.empty or sec_cap is None or sec_cap <= 0:
            return df_in.head(limit)
        picked_idx: list[int] = []
        sec_counts: dict[str, int] = {}
        for idx_i, row_s in df_in.iterrows():
            sec = str(row_s.get("sector33") or "").strip()
            if sec and sec != "-":
                if sec_counts.get(sec, 0) >= int(sec_cap):
                    continue
                sec_counts[sec] = sec_counts.get(sec, 0) + 1
            picked_idx.append(idx_i)
            if len(picked_idx) >= limit:
                break
        return df_in.loc[picked_idx]

    if len(passed) > 0:
        chosen = passed if (return_all_passed or open_positions is not None) else _select_diversified(passed, top_k)
        selection_mode = "strict_threshold"
    elif preview_top_n is not None and preview_top_n > 0:
        chosen = _select_diversified(eligible, int(preview_top_n))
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

    dyn_th_val = (
        float(today_dyn["dynamic_threshold"].iloc[0])
        if not today_dyn.empty
        else cfg.dynamic_threshold.min_floor_score
    )

    nikkei_dev_raw = (
        float(today_panel["nikkei_sma_dev_20"].dropna().iloc[0])
        if "nikkei_sma_dev_20" in today_panel.columns and today_panel["nikkei_sma_dev_20"].notna().any()
        else None
    )
    nikkei_dev = round(nikkei_dev_raw * 100.0, 2) if nikkei_dev_raw is not None else None
    vix_norm_raw = (
        float(today_panel["vix_level_norm"].dropna().iloc[0])
        if "vix_level_norm" in today_panel.columns and today_panel["vix_level_norm"].notna().any()
        else None
    )
    regime_blocked_nk = bool(
        cfg.overheat_filter.enabled
        and nikkei_dev_raw is not None
        and nikkei_dev_raw < float(cfg.overheat_filter.min_nikkei_sma_dev_20)
    )
    regime_blocked_vix = bool(
        cfg.overheat_filter.enabled
        and cfg.overheat_filter.max_vix_level is not None
        and vix_norm_raw is not None
        and vix_norm_raw > (float(cfg.overheat_filter.max_vix_level) / 20.0)
    )
    regime_blocked = bool(regime_blocked_nk or regime_blocked_vix)
    regime_block_reason = ""
    if regime_blocked_nk:
        regime_block_reason = (
            f"日経20日乖離 {nikkei_dev:+.2f}% < 基準 {float(cfg.overheat_filter.min_nikkei_sma_dev_20) * 100.0:+.1f}%"
        )
    elif regime_blocked_vix and vix_norm_raw is not None:
        regime_block_reason = (
            f"VIX {vix_norm_raw * 20.0:.1f} > 上限 {float(cfg.overheat_filter.max_vix_level):.1f}"
        )

    # Diagnostic per-stock filter classification on today's universe (strictly read-only for reporting)
    universe_df = today_full[today_full["in_universe"].fillna(False)].copy()

    def _classify_stock_row(row_obj: Any) -> tuple[bool, str]:
        event_ok = bool(getattr(row_obj, "entry_allowed_by_event", True))
        if pd.isna(event_ok):
            event_ok = True
        atr_val = getattr(row_obj, "atr_pct_14", np.nan)
        sma_val = getattr(row_obj, "sma_dev_20", np.nan)
        rsi_val = getattr(row_obj, "rsi_14", np.nan)

        atr_ok = True
        sma_ok = True
        rsi_ok = True
        if cfg.overheat_filter.enabled:
            if cfg.overheat_filter.max_atr_pct_14 is not None and pd.notna(atr_val):
                atr_ok = float(atr_val) <= float(cfg.overheat_filter.max_atr_pct_14)
            if pd.notna(sma_val):
                sma_ok = float(sma_val) <= float(cfg.overheat_filter.max_sma_dev_20)
            if pd.notna(rsi_val):
                rsi_ok = float(rsi_val) <= float(cfg.overheat_filter.max_rsi_14)

        stock_ok = bool(event_ok and atr_ok and sma_ok and rsi_ok)
        if not event_ok:
            return False, "決算/イベント除外"
        if not atr_ok:
            return False, "ATR上限超"
        if not (sma_ok and rsi_ok):
            return False, "過熱(乖離/RSI)"
        if regime_blocked:
            return True, "日経見送り" if regime_blocked_nk else "VIX見送り"
        if bool(getattr(row_obj, "passed_dynamic_threshold", False)):
            return True, "合格"
        return True, "閾値未満"

    def _to_rank_item(row_obj: Any, *, score_val: float, filter_status: str, reference_only: bool) -> dict:
        atr_raw = getattr(row_obj, "atr_pct_14", np.nan)
        sma_raw = getattr(row_obj, "sma_dev_20", np.nan)
        rsi_raw = getattr(row_obj, "rsi_14", np.nan)
        ret5_raw = getattr(row_obj, "ret_5d", np.nan)
        return {
            "code": str(row_obj.code),
            "name": str(getattr(row_obj, "name", row_obj.code) or row_obj.code),
            "sector33": str(getattr(row_obj, "sector33", "-") or "-"),
            "score": round(score_val, 4),
            "dynamic_threshold": round(dyn_th_val, 4),
            "gap_to_threshold": round(score_val - dyn_th_val, 4),
            "passed": bool(getattr(row_obj, "passed_dynamic_threshold", False)) and not reference_only,
            "reference_only": bool(reference_only),
            "filter_status": filter_status,
            "latest_close": round(float(row_obj.close), 1),
            "atr_pct_14": round(float(atr_raw) * 100.0, 2) if pd.notna(atr_raw) else None,
            "sma_dev_20_pct": round(float(sma_raw) * 100.0, 2) if pd.notna(sma_raw) else None,
            "rsi_14": round(float(rsi_raw) * 100.0, 1) if pd.notna(rsi_raw) else None,
            "ret_5d_pct": round(float(ret5_raw) * 100.0, 2) if pd.notna(ret5_raw) else None,
        }

    # Always-on TOP3 preview: prefer eligible stocks; when regime/filter leaves 0 eligible,
    # fall back to stock-filter-passing raw scores (or all universe raw scores) as reference-only TOP3.
    top_ranked_preview: list[dict] = []
    if not eligible.empty:
        for row in eligible.head(3).itertuples(index=False):
            _, status = _classify_stock_row(row)
            top_ranked_preview.append(
                _to_rank_item(row, score_val=float(row.raw_score), filter_status=status, reference_only=False)
            )
    elif not universe_df.empty:
        sort_cols = ["unfiltered_score", "avg_turnover_20d", "code"] if "avg_turnover_20d" in universe_df.columns else ["unfiltered_score", "code"]
        sort_asc = [False, False, True] if len(sort_cols) == 3 else [False, True]
        uni_sorted = universe_df[universe_df["unfiltered_score"].notna()].sort_values(sort_cols, ascending=sort_asc)
        stock_ok_rows: list[tuple[Any, str]] = []
        fallback_rows: list[tuple[Any, str]] = []
        for row in uni_sorted.itertuples(index=False):
            s_ok, status = _classify_stock_row(row)
            if s_ok:
                stock_ok_rows.append((row, status))
            else:
                fallback_rows.append((row, status))
        picked_preview = stock_ok_rows[:3] if stock_ok_rows else fallback_rows[:3]
        for row, status in picked_preview:
            top_ranked_preview.append(
                _to_rank_item(
                    row,
                    score_val=float(row.unfiltered_score),
                    filter_status=status,
                    reference_only=True,
                )
            )

    # TOP10 universe ranking by unfiltered model score (for daily PDF analysis report)
    top_ranked_top10: list[dict] = []
    stock_filter_pass_count = 0
    if not universe_df.empty:
        sort_cols = ["unfiltered_score", "avg_turnover_20d", "code"] if "avg_turnover_20d" in universe_df.columns else ["unfiltered_score", "code"]
        sort_asc = [False, False, True] if len(sort_cols) == 3 else [False, True]
        uni_sorted_all = universe_df[universe_df["unfiltered_score"].notna()].sort_values(sort_cols, ascending=sort_asc)
        for idx_r, row in enumerate(uni_sorted_all.itertuples(index=False)):
            s_ok, status = _classify_stock_row(row)
            if s_ok:
                stock_filter_pass_count += 1
            if idx_r < 10:
                ref_only = bool(regime_blocked or not s_ok)
                top_ranked_top10.append(
                    _to_rank_item(
                        row,
                        score_val=float(row.unfiltered_score),
                        filter_status=status,
                        reference_only=ref_only,
                    )
                )

    # Universe score distribution summary for daily PDF histogram
    score_series = (
        universe_df["unfiltered_score"].dropna().astype(float)
        if not universe_df.empty and "unfiltered_score" in universe_df.columns
        else pd.Series(dtype=float)
    )
    if not score_series.empty:
        score_distribution = {
            "count": int(len(score_series)),
            "stock_filter_pass_count": int(stock_filter_pass_count),
            "above_threshold_count": int((score_series >= dyn_th_val).sum()),
            "min": round(float(score_series.min()), 4),
            "p25": round(float(score_series.quantile(0.25)), 4),
            "median": round(float(score_series.median()), 4),
            "mean": round(float(score_series.mean()), 4),
            "p75": round(float(score_series.quantile(0.75)), 4),
            "p95": round(float(score_series.quantile(0.95)), 4),
            "max": round(float(score_series.max()), 4),
            "scores": [round(float(x), 5) for x in score_series.tolist()],
        }
    else:
        score_distribution = {
            "count": 0,
            "stock_filter_pass_count": 0,
            "above_threshold_count": 0,
            "scores": [],
        }

    # Market & breadth snapshot for daily PDF market analysis
    def _first_valid(df_in: pd.DataFrame, col: str, scale: float = 1.0, digits: int = 2) -> float | None:
        if col not in df_in.columns or not df_in[col].notna().any():
            return None
        return round(float(df_in[col].dropna().iloc[0]) * scale, digits)

    bench_row = None
    if bench_df is not None and not bench_df.empty:
        bench_upto_target = bench_df.copy()
        bench_upto_target.index = pd.to_datetime(bench_upto_target.index).tz_localize(None).normalize()
        bench_slice = bench_upto_target.sort_index().loc[:target_date]
        if not bench_slice.empty:
            bench_row = bench_slice.iloc[-1]

    adv_cnt = decl_cnt = unch_cnt = 0
    med_ret_1d = None
    mean_atr_pct = None
    pct_above_sma20 = None
    sector_top3: list[dict] = []
    sector_bottom3: list[dict] = []
    if not universe_df.empty:
        if "ret_1d" in universe_df.columns:
            r1 = universe_df["ret_1d"].dropna()
            if not r1.empty:
                adv_cnt = int((r1 > 0.0).sum())
                decl_cnt = int((r1 < 0.0).sum())
                unch_cnt = int((r1 == 0.0).sum())
                med_ret_1d = round(float(r1.median()) * 100.0, 2)
        if "atr_pct_14" in universe_df.columns and universe_df["atr_pct_14"].notna().any():
            mean_atr_pct = round(float(universe_df["atr_pct_14"].dropna().mean()) * 100.0, 2)
        if "sma_dev_20" in universe_df.columns and universe_df["sma_dev_20"].notna().any():
            s20 = universe_df["sma_dev_20"].dropna()
            pct_above_sma20 = round(float((s20 > 0.0).mean()) * 100.0, 1)
        if "sector33" in universe_df.columns and "ret_1d" in universe_df.columns:
            sec_df = universe_df[universe_df["sector33"].notna() & (universe_df["sector33"] != "-")]
            sec_agg = (
                sec_df.groupby("sector33", as_index=False)
                .agg(mean_ret_1d=("ret_1d", "mean"), count=("code", "count"))
            )
            sec_agg = sec_agg[sec_agg["count"] >= 3].sort_values("mean_ret_1d", ascending=False)
            if not sec_agg.empty:
                sector_top3 = [
                    {"sector": str(r.sector33), "ret_1d_pct": round(float(r.mean_ret_1d) * 100.0, 2), "count": int(r.count)}
                    for r in sec_agg.head(3).itertuples(index=False)
                ]
                sector_bottom3 = [
                    {"sector": str(r.sector33), "ret_1d_pct": round(float(r.mean_ret_1d) * 100.0, 2), "count": int(r.count)}
                    for r in sec_agg.tail(3).sort_values("mean_ret_1d", ascending=True).itertuples(index=False)
                ]

    market_snapshot = {
        "nikkei_close": _first_valid(today_panel, "nikkei_close", 1.0, 1),
        "nikkei_ret_1d_pct": _first_valid(today_panel, "nikkei_ret_1d", 100.0, 2),
        "nikkei_ret_5d_pct": _first_valid(today_panel, "nikkei_ret_5d", 100.0, 2),
        "nikkei_ret_20d_pct": _first_valid(today_panel, "nikkei_ret_20d", 100.0, 2),
        "nikkei_sma_dev_20_pct": nikkei_dev,
        "nikkei_vol_20_pct": _first_valid(today_panel, "nikkei_vol_20", 100.0, 2),
        "topix_etf_close": _first_valid(today_panel, "topix_etf_close", 1.0, 1),
        "topix_ret_5d_pct": _first_valid(today_panel, "topix_ret_5d", 100.0, 2),
        "topix_ret_20d_pct": _first_valid(today_panel, "topix_ret_20d", 100.0, 2),
        "usdjpy_close": round(float(bench_row["usdjpy_close"]), 2) if bench_row is not None and "usdjpy_close" in bench_row and pd.notna(bench_row["usdjpy_close"]) else None,
        "usdjpy_ret_5d_pct": _first_valid(today_panel, "usdjpy_ret_5d", 100.0, 2),
        "usdjpy_ret_20d_pct": _first_valid(today_panel, "usdjpy_ret_20d", 100.0, 2),
        "vix_level": round(vix_norm_raw * 20.0, 2) if vix_norm_raw is not None else None,
        "vix_ret_5d_pct": _first_valid(today_panel, "vix_ret_5d", 100.0, 2),
        "us10y_level": round(float(bench_row["us10y_close"]), 3) if bench_row is not None and "us10y_close" in bench_row and pd.notna(bench_row["us10y_close"]) else None,
        "us10y_diff_5d": _first_valid(today_panel, "us10y_diff_5d", 1.0, 3),
        "advancers_count": adv_cnt,
        "decliners_count": decl_cnt,
        "unchanged_count": unch_cnt,
        "median_ret_1d_pct": med_ret_1d,
        "mean_atr_pct_14": mean_atr_pct,
        "pct_above_sma20": pct_above_sma20,
        "sector_top3": sector_top3,
        "sector_bottom3": sector_bottom3,
    }

    # Enrich quarantined split-anomaly tickers with JPX names/sectors for reporting
    quarantined_split_tickers: list[dict[str, Any]] = []
    if split_anomalies:
        jm_lookup: dict[str, tuple[str, str]] = {}
        if jpx_master_df is not None and not jpx_master_df.empty:
            for r_j in jpx_master_df[["code", "name", "sector33"]].itertuples(index=False):
                jm_lookup[str(r_j.code)] = (str(r_j.name or r_j.code), str(r_j.sector33 or "-"))
        for c_q in sorted(split_anomalies.keys()):
            info = dict(split_anomalies[c_q])
            nm, sec = jm_lookup.get(c_q, (c_q, "-"))
            info["name"] = nm
            info["sector33"] = sec
            quarantined_split_tickers.append(info)

    meta = {
        "signal_date": target_date.strftime("%Y-%m-%d"),
        "universe_count": int(today_full["in_universe"].sum()),
        "eligible_count": int(len(eligible)),
        "passed_count": int(len(passed)),
        "dynamic_threshold": dyn_th_val,
        "quantile": float(cfg.dynamic_threshold.quantile),
        "nikkei_sma_dev_20_pct": nikkei_dev,
        "min_nikkei_sma_dev_20_pct": round(float(cfg.overheat_filter.min_nikkei_sma_dev_20) * 100.0, 2),
        "regime_blocked": regime_blocked,
        "regime_block_reason": regime_block_reason,
        "selection_mode": selection_mode,
        "top_ranked_preview": top_ranked_preview,
        "top_ranked_top10": top_ranked_top10,
        "score_distribution": score_distribution,
        "market_snapshot": market_snapshot,
        "quarantined_split_tickers": quarantined_split_tickers,
        "skipped_portfolio_candidates": [],
    }
    if open_positions is not None and not return_all_passed and candidates:
        candidates, skipped_pf = filter_candidates_against_portfolio(
            candidates,
            open_positions,
            max_positions_per_sector=sec_cap,
            top_k=top_k,
        )
        annotate_meta_with_portfolio_skips(meta, skipped_pf)
    return candidates, panel_upto, meta
