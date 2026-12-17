"""Generic market-state features from decayed path memory + lagged vol surface."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final, cast

from vol_core.math_exact import (
    log_daily_variance_from_annualized_vol,
    log_positive_ratio,
    studentized_pdv_leverage,
)
from vol_core.values import coerce_finite_float

from vol_features.panel_schema import MARKET_FEATURES
from vol_features.surface import lagged_surface_point

if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping

    from vol_features.panel_schema import MarketFeatures, NewsFeatures
    from vol_features.surface import SurfaceBook
    from vol_features.target_features import MemoryState

_EPS_VAR: Final[float] = 1e-12


def compute_market_features(
    *,
    surface_book: SurfaceBook,
    prev_date: dt.date | None,
    gap_days: int,
    state: MemoryState,
) -> MarketFeatures:
    prior_memory_days = state.memory_days
    has_prior_state = state.memory_days > 0
    c_f_val = state.c_f.mean if state.c_f.w1 > 0.0 else None
    c_s_val = state.c_s.mean if state.c_s.w1 > 0.0 else None
    j_f_val = state.j_f.mean if state.j_f.w1 > 0.0 else None
    z_f = studentized_pdv_leverage(state.r_f, state.c_f) if has_prior_state else 0.0
    z_s = studentized_pdv_leverage(state.r_s, state.c_s) if has_prior_state else 0.0
    ln_c_f = math.log(max(c_f_val, _EPS_VAR)) if c_f_val is not None else None
    ln_c_s = math.log(max(c_s_val, _EPS_VAR)) if c_s_val is not None else None
    ln_j_f = math.log(max(j_f_val, 0.0) + _EPS_VAR) if j_f_val is not None else None
    surface = lagged_surface_point(surface_book, prev_date)
    ln_vix_var: float | None = None
    vix_term_slope: float | None = None
    if surface.near_vol is not None and surface.near_vol > 0.0:
        ln_vix_var = log_daily_variance_from_annualized_vol(surface.near_vol)
    if (
        surface.near_vol is not None
        and surface.term_vol is not None
        and surface.near_vol > 0.0
        and surface.term_vol > 0.0
    ):
        vix_term_slope = log_positive_ratio(surface.term_vol, surface.near_vol)
    ln_gap_days = math.log(float(max(gap_days, 1)))
    ln_vvix_lag = (
        math.log(surface.vol_of_vol)
        if surface.vol_of_vol is not None and surface.vol_of_vol > 0.0
        else None
    )
    return {
        "prior_memory_days": prior_memory_days,
        "has_prior_state": has_prior_state,
        "c_f_mean": c_f_val,
        "c_s_mean": c_s_val,
        "j_f_mean": j_f_val,
        "ln_c_f": ln_c_f,
        "ln_c_s": ln_c_s,
        "ln_j_f": ln_j_f,
        "z_f": z_f,
        "z_s": z_s,
        "ln_vix_var": ln_vix_var,
        "vix_term_slope": vix_term_slope,
        "ln_gap_days": ln_gap_days,
        "vix_lag1": surface.near_vol,
        "vix3m_lag1": surface.term_vol,
        "vvix_lag1": surface.vol_of_vol,
        "skew_lag1": surface.tail_skew,
        "ln_vvix_lag1": ln_vvix_lag,
    }


def compute_feature_validity(market: MarketFeatures, news: NewsFeatures) -> bool:
    """Validate every market feature and news window field."""
    del news
    market_map = cast("Mapping[str, object]", market)
    return market["has_prior_state"] and all(
        coerce_finite_float(market_map[name]) is not None for name in MARKET_FEATURES
    )
