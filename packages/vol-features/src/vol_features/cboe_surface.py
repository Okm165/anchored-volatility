"""CBOE-specific adapter mapping vendor columns to generic surface points.

This is the only feature-layer module aware of CBOE column names.  Core feature
computation consumes :class:`~vol_features.surface.VolatilitySurfacePoint`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vol_core.validation import missing_columns, require_date, require_optional_float

from vol_features.surface import VolatilitySurfacePoint

if TYPE_CHECKING:
    import datetime as dt

    import polars as pl

REQUIRED_CBOE_COLUMNS: frozenset[str] = frozenset(
    {"session_date", "vix_close", "vix3m_close", "vvix_close", "skew_close"}
)


def cboe_frame_to_surface_book(cboe: pl.DataFrame) -> dict[dt.date, VolatilitySurfacePoint]:
    """Convert a validated CBOE-shaped daily frame into semantic surface points."""
    validate_cboe_frame(cboe)
    book: dict[dt.date, VolatilitySurfacePoint] = {}
    if cboe.height == 0:
        return book
    for row in cboe.iter_rows(named=True):
        session_date = require_date("session_date", row["session_date"])
        if session_date in book:
            raise ValueError(f"cboe frame contains duplicate session_date: {session_date}")
        book[session_date] = VolatilitySurfacePoint(
            near_vol=require_optional_float("vix_close", row.get("vix_close")),
            term_vol=require_optional_float("vix3m_close", row.get("vix3m_close")),
            vol_of_vol=require_optional_float("vvix_close", row.get("vvix_close")),
            tail_skew=require_optional_float("skew_close", row.get("skew_close")),
        )
    return book


def validate_cboe_frame(cboe: pl.DataFrame) -> None:
    missing = missing_columns(cboe.columns, REQUIRED_CBOE_COLUMNS)
    if missing:
        raise ValueError(f"cboe frame missing columns: {missing}")
