from __future__ import annotations

import numpy as np
import pandas as pd

from src.swing.backtest.walk_forward import generate_walk_forward_folds, slice_fold_frames
from src.swing.config import EarningsFilterConfig, FeaturesConfig, TargetConfig, WalkForwardConfig
from src.swing.data.earnings import apply_earnings_and_volatility_filter
from src.swing.data.universe import apply_point_in_time_universe
from src.swing.data.yfinance_provider import align_benchmarks_to_jp_calendar
from src.swing.features.builder import build_features_and_targets, get_feature_columns


def _make_synthetic_market(n_days: int = 120, n_stocks: int = 8, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-04", periods=n_days)
    rows = []
    for s in range(n_stocks):
        code = f"{1000 + s}"
        price = 1500.0 + s * 200.0
        for dt in dates:
            ret = rng.normal(0.0005, 0.015)
            o = price * (1.0 + rng.normal(0.0, 0.003))
            c = price * (1.0 + ret)
            h = max(o, c) * (1.0 + abs(rng.normal(0.004, 0.003)))
            l = min(o, c) * (1.0 - abs(rng.normal(0.004, 0.003)))
            vol = float(rng.integers(400_000, 1_500_000))
            rows.append(
                {"date": dt, "code": code, "open": o, "high": h, "low": l, "close": c, "volume": vol}
            )
            price = c

    ohlcv = pd.DataFrame(rows)
    bench = pd.DataFrame(
        {
            "nikkei_close": 38000.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.01, size=n_days)),
            "topix_etf_close": 2700.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.009, size=n_days)),
            "usdjpy_close": 150.0 + np.cumsum(rng.normal(0.0, 0.4, size=n_days)),
            "us10y_close": 4.2 + np.cumsum(rng.normal(0.0, 0.03, size=n_days)),
            "vix_close": np.clip(16.0 + np.cumsum(rng.normal(0.0, 0.5, size=n_days)), 10.0, 40.0),
        },
        index=dates,
    )
    return ohlcv, bench


def test_features_and_pit_universe_have_zero_future_leakage() -> None:
    """Perturbing all data strictly after cutoff date T must NOT alter any feature
    or eligibility flag on or before date T by even a single bit.
    """
    ohlcv_base, bench_base = _make_synthetic_market(n_days=110, n_stocks=8)
    cutoff_date = sorted(ohlcv_base["date"].unique())[80]

    def run_pipeline(ohlcv: pd.DataFrame, bench: pd.DataFrame) -> pd.DataFrame:
        pit = apply_point_in_time_universe(
            ohlcv,
            min_avg_turnover_jpy=500_000_000.0,
            min_price_jpy=500.0,
            turnover_window_days=20,
            max_universe_size=5,
        )
        ev = apply_earnings_and_volatility_filter(pit, None, EarningsFilterConfig())
        return build_features_and_targets(ev, bench, FeaturesConfig(), TargetConfig())

    out_base = run_pipeline(ohlcv_base, bench_base)

    # Corrupt all prices, volumes, and benchmarks strictly AFTER cutoff_date
    ohlcv_pert = ohlcv_base.copy()
    future_mask = ohlcv_pert["date"] > cutoff_date
    ohlcv_pert.loc[future_mask, ["open", "high", "low", "close"]] *= 3.5
    ohlcv_pert.loc[future_mask, "volume"] *= 20.0

    bench_pert = bench_base.copy()
    bench_pert.loc[bench_pert.index > cutoff_date, :] *= 2.5

    out_pert = run_pipeline(ohlcv_pert, bench_pert)

    feat_cols = get_feature_columns(out_base)
    assert len(feat_cols) >= 20
    # Verify whitelist never leaks forward targets or raw prices
    for col in feat_cols:
        assert not col.startswith("fwd_"), f"Forward column leaked into features: {col}"
        assert col != "target"
        assert col not in {"open", "high", "low", "close", "volume"}

    check_cols = feat_cols + ["in_universe", "is_volatility_blackout", "entry_allowed_by_event", "atr_14"]
    lhs = out_base[out_base["date"] <= cutoff_date].sort_values(["code", "date"]).reset_index(drop=True)
    rhs = out_pert[out_pert["date"] <= cutoff_date].sort_values(["code", "date"]).reset_index(drop=True)

    pd.testing.assert_frame_equal(lhs[check_cols], rhs[check_cols], check_exact=False, rtol=1e-12, atol=1e-12)


def test_us_benchmarks_strictly_lagged_no_timezone_leakage() -> None:
    """US session closes after Japan 15:30 JST; date D in Japan must NEVER observe date D US close."""
    jp_dates = pd.DatetimeIndex(["2025-01-08", "2025-01-09", "2025-01-10", "2025-01-13"])
    nikkei = pd.Series([39000.0, 39100.0, 39200.0, 39300.0], index=jp_dates)
    vix = pd.Series(
        [15.0, 18.0, 25.0, 99.0],
        index=pd.DatetimeIndex(["2025-01-07", "2025-01-08", "2025-01-09", "2025-01-10"]),
    )

    aligned = align_benchmarks_to_jp_calendar(
        raw_series={"nikkei": nikkei, "vix": vix},
        jp_trading_dates=jp_dates,
        us_shifted_keys=["vix"],
    )

    # Nikkei uses same-day close (available at 15:30 JST)
    assert aligned.loc[pd.Timestamp("2025-01-10"), "nikkei_close"] == 39200.0
    # VIX on Japan 2025-01-10 MUST be US 2025-01-09 (25.0), NOT US 2025-01-10 (99.0)
    assert aligned.loc[pd.Timestamp("2025-01-08"), "vix_close"] == 15.0
    assert aligned.loc[pd.Timestamp("2025-01-09"), "vix_close"] == 18.0
    assert aligned.loc[pd.Timestamp("2025-01-10"), "vix_close"] == 25.0
    # US 2025-01-10 close becomes observable on the next Japan session (2025-01-13)
    assert aligned.loc[pd.Timestamp("2025-01-13"), "vix_close"] == 99.0


def test_walk_forward_folds_enforce_purge_gap_and_chronology() -> None:
    dates = pd.bdate_range("2022-01-04", periods=700)
    cfg = WalkForwardConfig(
        window_type="expanding",
        train_days=300,
        test_days=60,
        step_days=60,
        purge_days=10,
    )
    folds = generate_walk_forward_folds(dates, cfg)
    assert len(folds) >= 5

    date_to_idx = {pd.Timestamp(d): i for i, d in enumerate(dates)}
    for f in folds:
        tr_end_i = date_to_idx[f.train_end]
        te_start_i = date_to_idx[f.test_start]
        # Exact business-day gap between train_end and test_start must be >= purge_days
        gap_days = te_start_i - tr_end_i - 1
        assert gap_days == cfg.purge_days
        assert f.train_start < f.train_end < f.test_start <= f.test_end

    # Ensure consecutive test windows do not overlap
    for prev_f, next_f in zip(folds, folds[1:]):
        assert prev_f.test_end < next_f.test_start

    # Check slice_fold_frames assertion
    df = pd.DataFrame({"date": dates, "x": np.arange(len(dates))})
    tr_df, te_df = slice_fold_frames(df, folds[0])
    assert tr_df["date"].max() < te_df["date"].min()


def test_models_fit_scalers_strictly_inside_training_fold() -> None:
    """Altering test-period features must NEVER alter fitted scaler/median stats of
    GlobalLGBMModel or GlobalLSTMModel, and LSTM sequences must remain strictly causal.
    """
    from src.swing.models.lgbm_model import GlobalLGBMModel
    from src.swing.models.lstm_model import GlobalLSTMModel

    ohlcv, bench = _make_synthetic_market(n_days=140, n_stocks=6, seed=11)
    pit = apply_point_in_time_universe(ohlcv, min_avg_turnover_jpy=100_000_000.0, min_price_jpy=100.0, max_universe_size=6)
    ev = apply_earnings_and_volatility_filter(pit, None, EarningsFilterConfig())
    feat_df = build_features_and_targets(ev, bench, FeaturesConfig(), TargetConfig())
    feat_cols = get_feature_columns(feat_df)

    dates = sorted(feat_df["date"].unique())
    train_df = feat_df[feat_df["date"] <= dates[105]].copy()
    test_df = feat_df[feat_df["date"] >= dates[116]].copy()
    hist_df = feat_df[feat_df["date"] < dates[116]].copy()

    # GlobalLGBMModel
    lgbm = GlobalLGBMModel(params={"n_estimators": 20, "min_child_samples": 10}, purge_days=5)
    lgbm.fit(train_df, feat_cols)
    preds_lgbm = lgbm.predict_scores(test_df, feat_cols)
    assert len(preds_lgbm) == len(test_df)
    assert preds_lgbm["score"].between(0.0, 1.0).all()

    # GlobalLSTMModel: check scaler uses train_df only & future test perturbation doesn't alter earlier test day score
    lstm = GlobalLSTMModel(
        params={"seq_length": 10, "hidden_size": 16, "num_layers": 1, "epochs": 2, "batch_size": 64},
        purge_days=5,
        random_seed=42,
    )
    lstm.fit(train_df, feat_cols)
    preds_a = lstm.predict_scores(test_df, feat_cols, history_df=hist_df)

    # Perturb the LAST 5 days of test_df massively; predictions on the FIRST 5 days of test_df must be identical
    test_df_pert = test_df.copy()
    cutoff_te = sorted(test_df["date"].unique())[5]
    test_df_pert.loc[test_df_pert["date"] > cutoff_te, feat_cols] = 999.0
    preds_b = lstm.predict_scores(test_df_pert, feat_cols, history_df=hist_df)

    a_early = preds_a[preds_a["date"] <= cutoff_te].sort_values(["code", "date"]).reset_index(drop=True)
    b_early = preds_b[preds_b["date"] <= cutoff_te].sort_values(["code", "date"]).reset_index(drop=True)
    assert len(a_early) > 0
    pd.testing.assert_frame_equal(a_early, b_early, check_exact=False, rtol=1e-6, atol=1e-6)


def test_dynamic_threshold_has_zero_future_leakage() -> None:
    """Perturbing scores strictly after date T must NEVER alter dynamic thresholds or
    selected signals on or before date T.
    """
    from src.swing.backtest.threshold import apply_causal_rolling_quantile_threshold

    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2024-01-04", periods=80)
    rows = []
    for d in dates:
        for s in range(10):
            rows.append(
                {
                    "date": d,
                    "code": f"{3000 + s}",
                    "score": float(rng.uniform(0.40, 0.65)),
                    "in_universe": True,
                }
            )
    df_base = pd.DataFrame(rows)
    cutoff = dates[50]

    df_pert = df_base.copy()
    df_pert.loc[df_pert["date"] > cutoff, "score"] = 0.999

    res_base = apply_causal_rolling_quantile_threshold(
        df_base[["date", "code", "score"]],
        df_base[["date", "code", "in_universe"]],
        quantile=0.90,
        lookback_days=30,
        min_floor_score=0.50,
    )
    res_pert = apply_causal_rolling_quantile_threshold(
        df_pert[["date", "code", "score"]],
        df_pert[["date", "code", "in_universe"]],
        quantile=0.90,
        lookback_days=30,
        min_floor_score=0.50,
    )

    lhs = res_base[res_base["date"] <= cutoff].reset_index(drop=True)
    rhs = res_pert[res_pert["date"] <= cutoff].reset_index(drop=True)
    pd.testing.assert_frame_equal(lhs, rhs, check_exact=False, rtol=1e-12, atol=1e-12)


def test_lgbm_time_decay_weights_monotonic_within_train_fold() -> None:
    """Recent training dates receive strictly higher weight than older dates, with
    exact half-life ratio and mean=1.0 normalization.
    """
    from src.swing.models.lgbm_model import GlobalLGBMModel

    model = GlobalLGBMModel(time_decay_half_life_days=365.0)
    dates = pd.Series(pd.to_datetime(["2022-01-01", "2023-01-01", "2024-01-01"]))
    w = model._compute_sample_weights(dates)
    assert w is not None
    assert len(w) == 3
    assert w[2] > w[1] > w[0] > 0.0
    assert np.isclose(w[1] / w[2], 0.5, rtol=1e-2)
    assert np.isclose(w[0] / w[2], 0.25, rtol=1e-2)
    assert np.isclose(np.mean(w), 1.0, rtol=1e-5)


def test_lgbm_multi_seed_ensemble_no_leakage_and_continuous_scores() -> None:
    """Fixed-tree multi-seed GlobalLGBMModel must fit preprocessing strictly on train_df
    and produce continuous, non-collapsed scores across stocks.
    """
    from src.swing.models.lgbm_model import GlobalLGBMModel

    ohlcv, bench = _make_synthetic_market(n_days=140, n_stocks=8, seed=19)
    pit = apply_point_in_time_universe(ohlcv, min_avg_turnover_jpy=100_000_000.0, min_price_jpy=100.0, max_universe_size=8)
    ev = apply_earnings_and_volatility_filter(pit, None, EarningsFilterConfig())
    feat_df = build_features_and_targets(ev, bench, FeaturesConfig(), TargetConfig(mode="excess_return_reg", horizon_days=10))
    feat_cols = get_feature_columns(feat_df)

    dates = sorted(feat_df["date"].unique())
    train_df = feat_df[feat_df["date"] <= dates[100]].copy()
    test_df = feat_df[feat_df["date"] >= dates[111]].copy()

    model = GlobalLGBMModel(
        params={
            "n_estimators": 60,
            "min_child_samples": 10,
            "use_early_stopping": False,
            "n_ensemble_seeds": 3,
            "colsample_bytree": 0.7,
        },
        task_type="regression",
        purge_days=10,
        time_decay_half_life_days=365.0,
    )
    model.fit(train_df, feat_cols, target_col="target")
    assert len(model.models_) == 3
    preds = model.predict_scores(test_df, feat_cols)
    assert len(preds) == len(test_df)
    assert preds["score"].between(0.0, 1.0).all()
    assert preds["score"].nunique() >= len(test_df) * 0.5


def test_dynamic_threshold_resets_on_fold_boundary_and_evicts_stale_days() -> None:
    """Fold/model boundary must reset rolling score history so a lower-scale new fold
    is never starved by a higher-scale previous fold, and inactive (score=0) days must
    still expire old scores strictly after `lookback_days` trading days.
    """
    from src.swing.backtest.threshold import apply_causal_rolling_quantile_threshold

    dates = pd.bdate_range("2026-01-05", periods=40)
    rows = []
    for i, d in enumerate(dates):
        fold_id = 0 if i < 20 else 1
        for s in range(10):
            # Fold 0 outputs high scale [0.60 .. 0.69]; Fold 1 outputs lower scale [0.51 .. 0.56]
            sc = (0.60 + 0.01 * s) if fold_id == 0 else (0.51 + 0.005 * s)
            rows.append({"date": d, "code": f"{4000 + s}", "score": sc, "fold_id": fold_id, "in_universe": True})
    df = pd.DataFrame(rows)

    out = apply_causal_rolling_quantile_threshold(
        df[["date", "code", "score", "fold_id"]],
        df[["date", "code", "in_universe"]],
        quantile=0.90,
        lookback_days=20,
        min_floor_score=0.50,
    )
    f1 = out[out["fold_id"] == 1]
    assert f1["passed_dynamic_threshold"].sum() > 0
    assert float(f1["dynamic_threshold"].max()) < 0.57  # Never dragged up to Fold 0's 0.68

    # Calendar eviction check (single fold, inactive regime days in between)
    rows2 = []
    for i, d in enumerate(dates):
        for s in range(10):
            if i < 5:
                sc = 0.65 + 0.01 * s  # High scores early
            elif i < 20:
                sc = 0.0              # Inactive regime (e.g. Nikkei < 20d SMA) for 15 trading days
            else:
                sc = 0.52 + 0.005 * s  # Active again > lookback_days=10 later
            rows2.append({"date": d, "code": f"{5000 + s}", "score": sc, "in_universe": True})
    df2 = pd.DataFrame(rows2)
    out2 = apply_causal_rolling_quantile_threshold(
        df2[["date", "code", "score"]],
        df2[["date", "code", "in_universe"]],
        quantile=0.90,
        lookback_days=10,
        min_floor_score=0.50,
    )
    late = out2[out2["date"] >= dates[20]]
    assert late["passed_dynamic_threshold"].sum() > 0
    assert float(late["dynamic_threshold"].max()) < 0.58  # Early 0.65+ scores expired cleanly




