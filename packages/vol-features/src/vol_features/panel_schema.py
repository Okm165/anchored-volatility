"""Gold-panel schema, feature taxonomy, and builder configuration validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final, TypedDict

import polars as pl
from vol_core.validation import missing_columns, require_float, require_int

DEFAULT_MAX_HEADLINES: Final[int] = 64
DEFAULT_FAST_HALF_LIFE: Final[float] = 3.0
DEFAULT_SLOW_HALF_LIFE: Final[float] = 22.0
DEFAULT_NEWS_WINDOW_HOURS: Final[float] = 24.0

# The 8 market features consumed by the final cross-attention model and its
# internal convex QLIKE Gamma-GLM skip anchor.
M0_FEATURES: Final[tuple[str, ...]] = (
    "ln_c_f",
    "ln_c_s",
    "ln_j_f",
    "z_f",
    "z_s",
    "ln_vix_var",
    "vix_term_slope",
    "ln_gap_days",
)
M3_FEATURES: Final[tuple[str, ...]] = M0_FEATURES
MODEL_FEATURES: Final[dict[str, tuple[str, ...]]] = {
    "M0": M0_FEATURES,
    "M3": M3_FEATURES,
}

PANEL_SCHEMA: Final[dict[str, Any]] = {
    "session_date": pl.Date,
    "open_utc": pl.Datetime("ns", "UTC"),
    "close_utc": pl.Datetime("ns", "UTC"),
    "tau_utc": pl.Datetime("ns", "UTC"),
    "tau_utc_ns": pl.Int64,
    "is_half_day": pl.Boolean,
    "expected_bars": pl.Int64,
    "gap_days": pl.Int64,
    "n_bars": pl.Int64,
    "session_complete": pl.Boolean,
    "prior_memory_days": pl.Int64,
    "has_prior_state": pl.Boolean,
    "feature_valid": pl.Boolean,
    "target_valid": pl.Boolean,
    "model_eligible": pl.Boolean,
    "y_rv": pl.Float64,
    "rv": pl.Float64,
    "bv": pl.Float64,
    "tq": pl.Float64,
    "bns_z_stat": pl.Float64,
    "c_cont": pl.Float64,
    "j_jump": pl.Float64,
    "daily_return": pl.Float64,
    "c_f_mean": pl.Float64,
    "c_s_mean": pl.Float64,
    "j_f_mean": pl.Float64,
    "ln_c_f": pl.Float64,
    "ln_c_s": pl.Float64,
    "ln_j_f": pl.Float64,
    "z_f": pl.Float64,
    "z_s": pl.Float64,
    "ln_vix_var": pl.Float64,
    "vix_term_slope": pl.Float64,
    "ln_gap_days": pl.Float64,
    "vix_lag1": pl.Float64,
    "vix3m_lag1": pl.Float64,
    "vvix_lag1": pl.Float64,
    "skew_lag1": pl.Float64,
    "ln_vvix_lag1": pl.Float64,
    "has_news": pl.Float64,
    "n_news_bucket": pl.Int64,
    "news_texts": pl.List(pl.String),
    "news_dt_hours": pl.List(pl.Float64),
}

PANEL_OUTCOME_COLUMNS: Final[tuple[str, ...]] = (
    "n_bars",
    "session_complete",
    "target_valid",
    "model_eligible",
    "y_rv",
    "rv",
    "bv",
    "tq",
    "bns_z_stat",
    "c_cont",
    "j_jump",
    "daily_return",
)
PANEL_BNS_COLUMNS: Final[tuple[str, ...]] = (
    "rv",
    "bv",
    "tq",
    "bns_z_stat",
    "c_cont",
    "j_jump",
)
PANEL_DECISION_COLUMNS: Final[tuple[str, ...]] = tuple(
    col for col in PANEL_SCHEMA if col not in set(PANEL_OUTCOME_COLUMNS)
)
PANEL_NON_NULL_COLUMNS: Final[tuple[str, ...]] = (
    "session_date",
    "open_utc",
    "close_utc",
    "tau_utc",
    "tau_utc_ns",
    "is_half_day",
    "expected_bars",
    "gap_days",
    "n_bars",
    "session_complete",
    "prior_memory_days",
    "has_prior_state",
    "feature_valid",
    "target_valid",
    "model_eligible",
    "ln_gap_days",
    "has_news",
    "n_news_bucket",
    "news_texts",
    "news_dt_hours",
)
PANEL_FINITE_FLOAT_COLUMNS: Final[tuple[str, ...]] = ("ln_gap_days",)

_REQUIRED_SESSION_COLUMNS: Final[set[str]] = {
    "session_date",
    "open_utc",
    "close_utc",
    "tau_utc",
    "tau_utc_ns",
    "is_half_day",
    "expected_bars",
    "gap_days",
}
_REQUIRED_BAR_COLUMNS: Final[set[str]] = {
    "session_date",
    "ts_utc",
    "open",
    "close",
    "volume",
}
_REQUIRED_NEWS_COLUMNS: Final[set[str]] = {
    "article_id",
    "created_at_utc",
    "headline",
    "summary",
}


def feature_columns(model_id: str) -> tuple[str, ...]:
    try:
        return MODEL_FEATURES[model_id]
    except KeyError as exc:
        raise ValueError(f"Unknown model id: {model_id!r}") from exc


class NewsFeatures(TypedDict):
    has_news: bool
    n_news_bucket: int
    news_texts: list[str]
    news_dt_hours: list[float]


class MarketFeatures(TypedDict):
    prior_memory_days: int
    has_prior_state: bool
    c_f_mean: float | None
    c_s_mean: float | None
    j_f_mean: float | None
    ln_c_f: float | None
    ln_c_s: float | None
    ln_j_f: float | None
    z_f: float
    z_s: float
    ln_vix_var: float | None
    vix_term_slope: float | None
    ln_gap_days: float
    vix_lag1: float | None
    vix3m_lag1: float | None
    vvix_lag1: float | None
    skew_lag1: float | None
    ln_vvix_lag1: float | None


class TargetOutcome(TypedDict):
    n_bars: int
    session_complete: bool
    target_valid: bool
    rv: float | None
    bv: float | None
    tq: float | None
    bns_z_stat: float | None
    c_cont: float | None
    j_jump: float | None
    daily_return: float | None


@dataclass(frozen=True, slots=True)
class PanelConfig:
    max_headlines: int = DEFAULT_MAX_HEADLINES
    fast_half_life: float = DEFAULT_FAST_HALF_LIFE
    slow_half_life: float = DEFAULT_SLOW_HALF_LIFE
    news_window_hours: float = DEFAULT_NEWS_WINDOW_HOURS

    def validate(self) -> None:
        if not (1 <= require_int("max_headlines", self.max_headlines) <= DEFAULT_MAX_HEADLINES):
            raise ValueError(
                f"max_headlines must be in [1, {DEFAULT_MAX_HEADLINES}], got {self.max_headlines!r}"
            )
        for name in ("fast_half_life", "slow_half_life", "news_window_hours"):
            require_float(name, getattr(self, name), minimum=0.0, strictly_greater=True)


def _require_columns(frame: pl.DataFrame, required: set[str], name: str) -> None:
    missing = missing_columns(frame.columns, required)
    if missing:
        raise ValueError(f"{name} frame missing columns: {missing}")


def validate_core_frames(
    bars: pl.DataFrame,
    news: pl.DataFrame,
    sessions: pl.DataFrame,
) -> None:
    """Validate required columns on source-agnostic bars/news/session frames."""
    _require_columns(sessions, _REQUIRED_SESSION_COLUMNS, "sessions")
    _require_columns(bars, _REQUIRED_BAR_COLUMNS, "bars")
    _require_columns(news, _REQUIRED_NEWS_COLUMNS, "news")
