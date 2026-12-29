from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    lookback_years: int = 5
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    experiments_dir: str = "data/experiments"
    jpx_list_url: str = (
        "https://www.jpx.co.jp/markets/statistics-equities/misc/01.html"
    )
    candidate_pool_size: int = 450
    target_universe_size: int = 350
    min_avg_turnover_jpy: float = 500_000_000.0
    min_price_jpy: float = 500.0
    turnover_window_days: int = 20
    max_abs_daily_return: float = 0.35
    min_valid_history_days: int = 60
    yf_batch_size: int = 35
    yf_sleep_seconds: float = 1.5
    yf_max_retries: int = 3
    cache_max_age_hours: float = 18.0
    benchmarks: dict[str, str] = field(
        default_factory=lambda: {
            "nikkei": "^N225",
            "topix_etf": "1306.T",
            "usdjpy": "JPY=X",
            "us10y": "^TNX",
            "vix": "^VIX",
        }
    )
    us_shifted_benchmarks: list[str] = field(default_factory=lambda: ["us10y", "vix"])


@dataclass
class EarningsFilterConfig:
    exclude_days_before: int = 2
    exclude_days_after: int = 2
    enable_volatility_fallback: bool = True
    fallback_max_abs_gap_pct: float = 0.08
    fallback_max_atr_pct: float = 0.08
    fallback_max_volume_spike: float = 5.0
    fallback_spike_min_abs_ret: float = 0.05


@dataclass
class FeaturesConfig:
    return_windows: list[int] = field(default_factory=lambda: [1, 3, 5, 10, 20, 60])
    sma_windows: list[int] = field(default_factory=lambda: [5, 20, 60])
    atr_window: int = 14
    rsi_window: int = 14
    vol_window: int = 20
    rs_windows: list[int] = field(default_factory=lambda: [5, 20, 60])
    clip_zscore: float = 5.0


@dataclass
class TargetConfig:
    mode: str = "excess_return_positive"
    horizon_days: int = 5
    threshold_return: float = 0.03


@dataclass
class WalkForwardConfig:
    window_type: str = "expanding"
    train_days: int = 480
    test_days: int = 63
    step_days: int = 63
    purge_days: int = 10


@dataclass
class PortfolioConfig:
    initial_capital_jpy: float = 500_000.0
    max_positions: int = 3
    max_position_pct: float = 0.32
    lot_size: int = 1
    round_trip_cost_pct: float = 0.003
    stop_loss_mode: str = "fixed_pct"
    stop_loss_pct: float = 0.08
    stop_loss_max_pct: float = 0.15
    atr_stop_mult: float = 2.5
    max_risk_per_trade_pct: float | None = None
    take_profit_pct: float | None = 0.12
    atr_take_profit_mult: float | None = None
    enable_trailing_stop: bool = False
    trailing_activation_pct: float = 0.08
    trailing_stop_pct: float = 0.06
    trailing_atr_mult: float | None = None
    max_holding_days: int = 10
    top_k_candidates_per_day: int = 5
    min_score_threshold: float = 0.52
    max_positions_per_sector: int | None = None
    exit_execution_mode: str = "intraday"  # "intraday" | "close_to_next_open" (SBI S-kabu delayed exit)


@dataclass
class DynamicThresholdConfig:
    enabled: bool = True
    quantile: float = 0.995
    lookback_days: int = 60
    min_floor_score: float = 0.50


@dataclass
class OverheatFilterConfig:
    enabled: bool = True
    max_sma_dev_20: float = 0.10
    max_rsi_14: float = 0.75
    min_nikkei_sma_dev_20: float = -0.04
    max_atr_pct_14: float | None = None
    max_vix_level: float | None = None


@dataclass
class Phase2Config:
    news_lookback_days: int = 14
    max_disclosures: int = 10
    max_news_items: int = 8
    tdnet_api_base: str = "https://webapi.yanoshin.jp/webapi/tdnet/list"
    jpx_earnings_page_url: str = "https://www.jpx.co.jp/listing/event-schedules/financial-announcement/index.html"
    llm_provider: str = "gemini"
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_fallback_models: list[str] = field(
        default_factory=lambda: ["gemini-3.8-flash", "gemini-4-hydrogen"]
    )
    openai_model: str = "gpt-4o-mini"
    llm_timeout_seconds: int = 30
    analyst_downgrade_lookback_business_days: int = 3
    structural_veto_lookback_business_days: int = 12
    major_holder_reduce_high_sma_dev_pct: float = 5.0
    major_holder_reduce_high_rsi: float = 65.0
    chart_lookback_days: int = 65
    output_dir: str = "data/notifications"
    notify_on_no_candidates: bool = False


@dataclass
class Phase3Config:
    db_path: str = "data/paper_trade/paper_account.sqlite3"
    export_dir: str = "data/paper_trade"
    incremental_fetch_days: int = 10
    send_daily_report: bool = True
    daily_run_time: str = "15:45"


@dataclass
class AcceptanceCriteriaConfig:
    min_net_profit_jpy: float = 0.0
    max_drawdown_pct: float = 0.20
    min_trades: int = 30
    require_sharpe_improvement: bool = True
    require_pf_improvement: bool = True


@dataclass
class AppConfig:
    project_name: str = "jp-swing-ai"
    random_seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    earnings_filter: EarningsFilterConfig = field(default_factory=EarningsFilterConfig)
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    walk_forward: WalkForwardConfig = field(default_factory=WalkForwardConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    dynamic_threshold: DynamicThresholdConfig = field(default_factory=DynamicThresholdConfig)
    overheat_filter: OverheatFilterConfig = field(default_factory=OverheatFilterConfig)
    models: dict[str, Any] = field(default_factory=dict)
    acceptance_criteria: AcceptanceCriteriaConfig = field(
        default_factory=AcceptanceCriteriaConfig
    )
    phase2: Phase2Config = field(default_factory=Phase2Config)
    phase3: Phase3Config = field(default_factory=Phase3Config)

    def validate(self) -> None:
        if self.portfolio.initial_capital_jpy <= 0:
            raise ValueError("initial_capital_jpy must be positive")
        if not (1 <= self.portfolio.max_positions <= 3):
            raise ValueError("max_positions must be between 1 and 3 per project constraints")
        if not (0 < self.portfolio.max_position_pct <= 0.33 + 1e-9):
            raise ValueError("max_position_pct must be <= 0.33 per project constraints")
        if self.portfolio.lot_size != 1:
            raise ValueError("lot_size must be 1 for S-kabu (1-share) simulation")
        if self.portfolio.round_trip_cost_pct < 0.003 - 1e-12:
            raise ValueError("round_trip_cost_pct must be >= 0.003 (0.3%) per project constraints")
        if self.portfolio.stop_loss_mode not in ("fixed_pct", "atr", "hybrid", "atr_wide"):
            raise ValueError(f"Unsupported stop_loss_mode: {self.portfolio.stop_loss_mode}")
        if self.portfolio.max_holding_days < 1:
            raise ValueError("max_holding_days must be >= 1")
        if self.walk_forward.purge_days < self.target.horizon_days:
            raise ValueError(
                f"walk_forward.purge_days ({self.walk_forward.purge_days}) must be >= "
                f"target.horizon_days ({self.target.horizon_days}) to prevent leakage"
            )
        if self.earnings_filter.exclude_days_before < 2 or self.earnings_filter.exclude_days_after < 2:
            raise ValueError("Earnings blackout must exclude at least +-2 business days")


def load_config(path: str | Path = "config/default.yaml") -> AppConfig:
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    project = raw.get("project", {})
    cfg = AppConfig(
        project_name=project.get("name", "jp-swing-ai"),
        random_seed=int(project.get("random_seed", 42)),
        data=DataConfig(**raw.get("data", {})),
        earnings_filter=EarningsFilterConfig(**raw.get("earnings_filter", {})),
        features=FeaturesConfig(**raw.get("features", {})),
        target=TargetConfig(**raw.get("target", {})),
        walk_forward=WalkForwardConfig(**raw.get("walk_forward", {})),
        portfolio=PortfolioConfig(**raw.get("portfolio", {})),
        dynamic_threshold=DynamicThresholdConfig(**raw.get("dynamic_threshold", {})),
        overheat_filter=OverheatFilterConfig(**raw.get("overheat_filter", {})),
        models=raw.get("models", {}),
        acceptance_criteria=AcceptanceCriteriaConfig(**raw.get("acceptance_criteria", {})),
        phase2=Phase2Config(**raw.get("phase2", {})),
        phase3=Phase3Config(**raw.get("phase3", {})),
    )
    cfg.validate()
    return cfg
