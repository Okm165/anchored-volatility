"""Generic point-in-time volatility-surface abstraction consumed by feature code.

Source adapters (e.g. the CBOE CSV frame adapter) map vendor columns into this
small semantic record; the causal feature builder never inspects vendor column
names directly.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, cast

from vol_core.validation import require_optional_float

if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(frozen=True, slots=True)
class VolatilitySurfacePoint:
    """Semantic lagged option-market state for one session."""

    near_vol: float | None
    term_vol: float | None
    vol_of_vol: float | None
    tail_skew: float | None

    def __post_init__(self) -> None:
        for name in ("near_vol", "term_vol", "vol_of_vol", "tail_skew"):
            object.__setattr__(
                self,
                name,
                require_optional_float(f"VolatilitySurfacePoint.{name}", getattr(self, name)),
            )


EMPTY_SURFACE_POINT: Final[VolatilitySurfacePoint] = VolatilitySurfacePoint(
    near_vol=None, term_vol=None, vol_of_vol=None, tail_skew=None
)

type SurfaceBook = Mapping[dt.date, VolatilitySurfacePoint]


def validate_surface_book(book: SurfaceBook) -> None:
    """Validate dates and semantic point records before causal feature computation."""
    raw_book = cast("Mapping[object, object]", book)
    for session_date, point in raw_book.items():
        if not isinstance(session_date, dt.date) or isinstance(session_date, dt.datetime):
            raise ValueError(
                "surface_book keys must be calendar dates, got "
                f"{type(session_date).__name__}: {session_date!r}"
            )
        if not isinstance(point, VolatilitySurfacePoint):
            raise ValueError(
                f"surface_book[{session_date!r}] must be VolatilitySurfacePoint, "
                f"got {type(point).__name__}"
            )
        # Revalidate in case a caller mutated the slots via object.__setattr__.
        for field_name in ("near_vol", "term_vol", "vol_of_vol", "tail_skew"):
            require_optional_float(
                f"VolatilitySurfacePoint.{field_name}", getattr(point, field_name)
            )


def lagged_surface_point(book: SurfaceBook, prev_date: dt.date | None) -> VolatilitySurfacePoint:
    """Return the strictly lagged surface point for the prior XNYS session."""
    if prev_date is None:
        return EMPTY_SURFACE_POINT
    return book.get(prev_date, EMPTY_SURFACE_POINT)
