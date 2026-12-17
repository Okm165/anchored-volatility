"""Dataframely v3.1 runtime contracts for bronze/silver market frames.

NOTE: Do not add ``from __future__ import annotations`` to this module:
dataframely inspects ``dy.Collection`` annotations at class-definition time and
stringified annotations are rejected by design.
"""

from typing import Any, Final

import dataframely as dy
import polars as pl

BARS_SCHEMA: Final[dict[str, Any]] = {
    "entity_id": pl.String,
    "ts_utc": pl.Datetime("ns", "UTC"),
    "session_date": pl.Date,
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "volume": pl.Int64,
}

NEWS_SCHEMA: Final[dict[str, Any]] = {
    "article_id": pl.String,
    "created_at_utc": pl.Datetime("ns", "UTC"),
    "source": pl.String,
    "headline": pl.String,
    "summary": pl.String,
}

CBOE_SCHEMA: Final[dict[str, Any]] = {
    "session_date": pl.Date,
    "vix_close": pl.Float64,
    "vix3m_close": pl.Float64,
    "vvix_close": pl.Float64,
    "skew_close": pl.Float64,
}


class AdjustedIntradayBarSchema(dy.Schema):
    """Multiplicatively split- & dividend-adjusted 5m OHLCV bars.

    ``session_date`` is the ET trading session date derived from ``ts_utc`` and is
    included as part of the composite primary key so that :class:`MarketDataCollection`
    has an explicit shared key with the EOD CBOE surface contract (Dataframely v3.1
    requires collection members to overlap on a primary key).
    """

    entity_id = dy.String(nullable=False, primary_key=True)
    ts_utc = dy.Datetime(time_unit="ns", time_zone="UTC", nullable=False, primary_key=True)
    session_date = dy.Date(nullable=False, primary_key=True)
    open = dy.Float64(nullable=False, min_exclusive=0.0)
    high = dy.Float64(nullable=False, min_exclusive=0.0)
    low = dy.Float64(nullable=False, min_exclusive=0.0)
    close = dy.Float64(nullable=False, min_exclusive=0.0)
    volume = dy.Int64(nullable=False, min=0)

    @dy.rule()
    def valid_ohlc_envelope(cls) -> pl.Expr:
        return (
            (cls.high.col >= cls.open.col)
            & (cls.high.col >= cls.close.col)
            & (cls.low.col <= cls.open.col)
            & (cls.low.col <= cls.close.col)
            & (cls.high.col >= cls.low.col)
        )


class PointInTimeNewsSchema(dy.Schema):
    """UTC news keyed on ``created_at_utc`` only; rejects 00:00:00 UTC corruption."""

    article_id = dy.String(nullable=False, primary_key=True)
    created_at_utc = dy.Datetime(time_unit="ns", time_zone="UTC", nullable=False)
    source = dy.String(nullable=False)
    headline = dy.String(nullable=False, min_length=3)
    summary = dy.String(nullable=True)

    @dy.rule()
    def reject_midnight_truncated_stamps(cls) -> pl.Expr:
        return ~(
            (cls.created_at_utc.col.dt.hour() == 0)
            & (cls.created_at_utc.col.dt.minute() == 0)
            & (cls.created_at_utc.col.dt.second() == 0)
            & (cls.created_at_utc.col.dt.nanosecond() == 0)
        )


class CboeVolSurfaceSchema(dy.Schema):
    """Daily CBOE volatility indices (lagged strictly by t-1 before 09:25 ET)."""

    session_date = dy.Date(nullable=False, primary_key=True)
    vix_close = dy.Float64(nullable=False, min_exclusive=0.0)
    vix3m_close = dy.Float64(nullable=False, min_exclusive=0.0)
    vvix_close = dy.Float64(nullable=True, min_exclusive=0.0)
    skew_close = dy.Float64(nullable=True, min_exclusive=0.0)


class MarketDataCollection(dy.Collection):
    """Multi-table validation contract across intraday bars and EOD vol surface."""

    bars: dy.LazyFrame[AdjustedIntradayBarSchema]
    cboe: dy.LazyFrame[CboeVolSurfaceSchema]

    @dy.filter()
    def bars_cover_cboe_dates(cls) -> pl.LazyFrame:
        bar_dates = cls.bars.select(
            pl.col("ts_utc")
            .dt.convert_time_zone("America/New_York")
            .dt.date()
            .alias("session_date")
        ).unique()
        return cls.cboe.join(bar_dates, on="session_date", how="semi")
