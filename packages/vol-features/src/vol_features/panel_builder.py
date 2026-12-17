"""Pure causal gold-panel builder orchestrating narrow feature/target helpers.

Every output row for session ``t`` uses ONLY information observable at the
09:25:00 America/New_York decision cutoff:

* intraday bars strictly through session ``t-1`` close;
* lagged volatility-surface closes strictly from session ``t-1``;
* news articles with ``created_at_utc < tau_t`` (strict inequality);
* deterministic XNYS calendar metadata.

The output row for session ``t`` uses only information observable at the 09:25 ET
cutoff.  Path-memory kernels advance only on complete sessions whose immediately
preceding session is also complete (so close-to-close returns are one-session
returns and return/variance kernels remain index-aligned); first and post-gap
sessions keep memory state unchanged, and incomplete sessions never update state.

The generic core :func:`build_volatility_panel_from_surface` consumes semantic
:class:`~vol_features.surface.VolatilitySurfacePoint` records; the public
:func:`build_volatility_panel` adapter is the only place aware of vendor CBOE
column names.  No global normalization, quantile, vocabulary or scaling is fitted
here; all fold-level learning lives in Stage 3.
"""

from __future__ import annotations

import datetime as dt
import itertools
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from vol_core.validation import require_bool, require_date, require_int

from vol_features.cboe_surface import cboe_frame_to_surface_book, validate_cboe_frame
from vol_features.market_features import compute_feature_validity, compute_market_features
from vol_features.news_features import (
    build_news_index,
    compute_news_features,
)
from vol_features.panel_schema import (
    DEFAULT_FAST_HALF_LIFE,
    DEFAULT_MAX_HEADLINES,
    DEFAULT_NEWS_WINDOW_HOURS,
    DEFAULT_SLOW_HALF_LIFE,
    PANEL_SCHEMA,
    MarketFeatures,
    NewsFeatures,
    PanelConfig,
    TargetOutcome,
    validate_core_frames,
)
from vol_features.surface import validate_surface_book
from vol_features.target_features import (
    apply_target_and_update_memory,
    assemble_session_bars,
    make_memory_state,
)

if TYPE_CHECKING:
    from vol_features.surface import SurfaceBook


def _build_panel_core(
    bars: pl.DataFrame,
    news: pl.DataFrame,
    surface_book: SurfaceBook,
    sessions: pl.DataFrame,
    cfg: PanelConfig,
) -> pl.DataFrame:
    validate_core_frames(bars, news, sessions)
    sess_rows, session_dates, taus, _close_ns = prepare_sessions(sessions)
    if not sess_rows:
        return pl.DataFrame(schema=PANEL_SCHEMA)
    news_index = build_news_index(news, taus, len(sess_rows))
    bars_by_date = assemble_session_bars(bars)
    memory_state = make_memory_state()
    rows: list[dict[str, Any]] = []
    for i, srow in enumerate(sess_rows):
        tau_ns = require_int("tau_utc_ns", srow["tau_utc_ns"])
        is_half = require_bool("is_half_day", srow["is_half_day"])
        expected_bars = require_int("expected_bars", srow["expected_bars"])
        gap_days = require_int("gap_days", srow["gap_days"])
        prev_date = session_dates[i - 1] if i > 0 else None
        news_feats = compute_news_features(
            session_idx=i,
            tau_ns=tau_ns,
            news_index=news_index,
            cfg=cfg,
        )
        market = compute_market_features(
            surface_book=surface_book,
            prev_date=prev_date,
            gap_days=gap_days,
            state=memory_state,
        )
        feature_valid = compute_feature_validity(market, news_feats)
        target = apply_target_and_update_memory(
            session_idx=i,
            session_row=srow,
            session_date=session_dates[i],
            bars_by_date=bars_by_date,
            expected_bars=expected_bars,
            is_half_day=is_half,
            cfg=cfg,
            state=memory_state,
        )
        rows.append(
            assemble_panel_row(
                session_date=session_dates[i],
                session_row=srow,
                tau_ns=tau_ns,
                is_half_day=is_half,
                expected_bars=expected_bars,
                gap_days=gap_days,
                market=market,
                news=news_feats,
                feature_valid=feature_valid,
                target=target,
            )
        )
    return pl.DataFrame(rows, schema=PANEL_SCHEMA)


def build_volatility_panel_from_surface(
    bars: pl.DataFrame,
    news: pl.DataFrame,
    surface_book: SurfaceBook,
    sessions: pl.DataFrame,
    *,
    max_headlines: int = DEFAULT_MAX_HEADLINES,
    fast_half_life: float = DEFAULT_FAST_HALF_LIFE,
    slow_half_life: float = DEFAULT_SLOW_HALF_LIFE,
    news_window_hours: float = DEFAULT_NEWS_WINDOW_HOURS,
) -> pl.DataFrame:
    """Entity/source-agnostic panel builder over semantic lagged surface points."""
    cfg = PanelConfig(
        max_headlines=max_headlines,
        fast_half_life=fast_half_life,
        slow_half_life=slow_half_life,
        news_window_hours=news_window_hours,
    )
    cfg.validate()
    validate_surface_book(surface_book)
    return _build_panel_core(bars, news, surface_book, sessions, cfg)


def build_volatility_panel(
    bars: pl.DataFrame,
    news: pl.DataFrame,
    cboe: pl.DataFrame,
    sessions: pl.DataFrame,
    *,
    max_headlines: int = DEFAULT_MAX_HEADLINES,
    fast_half_life: float = DEFAULT_FAST_HALF_LIFE,
    slow_half_life: float = DEFAULT_SLOW_HALF_LIFE,
    news_window_hours: float = DEFAULT_NEWS_WINDOW_HOURS,
) -> pl.DataFrame:
    """Build the strict 09:25:00 ET point-in-time gold panel from vendor frames."""
    validate_cboe_frame(cboe)
    return build_volatility_panel_from_surface(
        bars,
        news,
        cboe_frame_to_surface_book(cboe),
        sessions,
        max_headlines=max_headlines,
        fast_half_life=fast_half_life,
        slow_half_life=slow_half_life,
        news_window_hours=news_window_hours,
    )


def _session_close_ns(sessions: pl.DataFrame, sess_rows: list[dict[str, object]]) -> np.ndarray:
    if "close_utc_ns" in sessions.columns:
        return sessions.get_column("close_utc_ns").to_numpy().astype(np.int64)
    values: list[int] = []
    for row in sess_rows:
        close = row.get("close_utc")
        if not isinstance(close, dt.datetime):
            raise ValueError(
                "sessions frame close_utc must be a datetime when close_utc_ns is absent"
            )
        values.append(round(close.timestamp() * 1_000_000_000))
    return np.asarray(values, dtype=np.int64)


def prepare_sessions(
    sessions: pl.DataFrame,
) -> tuple[list[dict[str, object]], list[dt.date], np.ndarray, np.ndarray]:
    sessions_sorted = sessions.sort("session_date")
    sess_rows: list[dict[str, object]] = sessions_sorted.to_dicts()
    if not sess_rows:
        empty = np.asarray([], dtype=np.int64)
        return [], [], empty, empty
    taus = np.asarray(
        [require_int("tau_utc_ns", r["tau_utc_ns"]) for r in sess_rows], dtype=np.int64
    )
    close_ns = _session_close_ns(sessions_sorted, sess_rows)
    session_dates = [require_date("session_date", r["session_date"]) for r in sess_rows]
    for d1, d2 in itertools.pairwise(session_dates):
        if d2 <= d1:
            raise ValueError("sessions frame contains duplicate session_date rows")
    if taus.size > 1 and np.any(np.diff(taus) <= 0):
        raise ValueError("session tau_utc_ns values must be strictly increasing")
    return sess_rows, session_dates, taus, close_ns


def assemble_panel_row(
    *,
    session_date: dt.date,
    session_row: dict[str, object],
    tau_ns: int,
    is_half_day: bool,
    expected_bars: int,
    gap_days: int,
    market: MarketFeatures,
    news: NewsFeatures,
    feature_valid: bool,
    target: TargetOutcome,
) -> dict[str, Any]:
    return {
        "session_date": session_date,
        "open_utc": session_row["open_utc"],
        "close_utc": session_row["close_utc"],
        "tau_utc": session_row["tau_utc"],
        "tau_utc_ns": tau_ns,
        "is_half_day": is_half_day,
        "expected_bars": expected_bars,
        "gap_days": gap_days,
        "feature_valid": feature_valid,
        "target_valid": target["target_valid"],
        "model_eligible": feature_valid and target["target_valid"],
        "y_rv": target["rv"],
        **target,
        **market,
        **news,
        "has_news": 1.0 if news["has_news"] else 0.0,
    }
