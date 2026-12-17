"""XNYS exchange calendar, DST-safe 09:25:00 ET decision clock and session metadata.

The decision clock is 09:25:00 America/New_York on every NYSE session.  Every
timestamp is converted explicitly via ``zoneinfo`` / ``exchange_calendars``;
UTC offsets are never hardcoded so EST (-05:00) and EDT (-04:00) both work.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any, Final, cast
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import pandas as pd
import polars as pl
from vol_core.values import coerce_date, to_utc_ns

NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")
UTC: Final[dt.timezone] = dt.UTC
DECISION_HOUR: Final[int] = 9
DECISION_MINUTE: Final[int] = 25
BAR_SECONDS: Final[int] = 300


@dataclass(frozen=True, slots=True)
class SessionInfo:
    session_date: dt.date
    open_utc: dt.datetime
    close_utc: dt.datetime
    tau_utc: dt.datetime
    is_half_day: bool
    expected_bars: int
    gap_days: int
    prev_session_date: dt.date | None

    @property
    def tau_utc_ns(self) -> int:
        return to_utc_ns(self.tau_utc)

    @property
    def open_utc_ns(self) -> int:
        return to_utc_ns(self.open_utc)

    @property
    def close_utc_ns(self) -> int:
        return to_utc_ns(self.close_utc)


def decision_cutoff_utc(session_date: dt.date) -> dt.datetime:
    """Return 09:25:00 America/New_York on ``session_date`` converted to UTC."""
    local = dt.datetime(
        session_date.year,
        session_date.month,
        session_date.day,
        DECISION_HOUR,
        DECISION_MINUTE,
        0,
        tzinfo=NY_TZ,
    )
    return local.astimezone(UTC)


def _as_date(value: dt.date | dt.datetime | str | pd.Timestamp) -> dt.date:
    coerced = coerce_date(value)
    if coerced is not None:
        return coerced
    return dt.date.fromisoformat(str(value)[:10])


def _normalized_session_timestamp(value: dt.date | dt.datetime | str) -> pd.Timestamp:
    """Normalize a calendar session timestamp to a tz-naive midnight Timestamp."""
    ts: Any = pd.Timestamp(value)
    if ts.tz is not None:
        ts = ts.tz_localize(None)
    return cast("pd.Timestamp", ts.normalize())


def _pandas_timestamp(value: str) -> pd.Timestamp:
    ts: Any = pd.Timestamp(value)
    if bool(pd.isna(ts)):
        raise ValueError(f"Invalid session timestamp: {value!r}")
    return cast("pd.Timestamp", ts)


def _calendar_sessions(
    cal: xcals.ExchangeCalendar, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DatetimeIndex:
    return cal.sessions_in_range(start, end)


def _calendar_early_closes(cal: xcals.ExchangeCalendar) -> pd.DatetimeIndex:
    return cal.early_closes


def _session_from_calendar(
    cal: xcals.ExchangeCalendar,
    sess_norm: pd.Timestamp,
    *,
    is_half: bool,
    prev_date: dt.date | None,
) -> SessionInfo:
    d = sess_norm.date()
    open_ts = cal.session_open(sess_norm)
    close_ts = cal.session_close(sess_norm)
    open_utc = (
        open_ts.tz_convert("UTC").to_pydatetime()
        if open_ts.tz is not None
        else open_ts.tz_localize("UTC").to_pydatetime()
    )
    close_utc = (
        close_ts.tz_convert("UTC").to_pydatetime()
        if close_ts.tz is not None
        else close_ts.tz_localize("UTC").to_pydatetime()
    )
    tau_utc = decision_cutoff_utc(d)
    duration_seconds = (close_utc - open_utc).total_seconds()
    expected_bars = round(duration_seconds / BAR_SECONDS)
    if duration_seconds % BAR_SECONDS != 0:
        raise RuntimeError(f"Non-5m-aligned session close for {d}: {open_utc} -> {close_utc}")
    if not (1 <= expected_bars <= 78):
        raise RuntimeError(f"Unexpected session length for {d}: {expected_bars} bars")
    local_tau = tau_utc.astimezone(NY_TZ)
    local_open = open_utc.astimezone(NY_TZ)
    if local_tau.date() != d or local_open.date() != d:
        raise RuntimeError(f"Calendar/local-date mismatch on {d}")
    if tau_utc >= open_utc:
        raise RuntimeError(f"Decision clock {tau_utc} is not before open {open_utc} on {d}")
    gap_days = (d - prev_date).days if prev_date is not None else 1
    return SessionInfo(
        session_date=d,
        open_utc=open_utc,
        close_utc=close_utc,
        tau_utc=tau_utc,
        is_half_day=is_half,
        expected_bars=expected_bars,
        gap_days=gap_days,
        prev_session_date=prev_date,
    )


def session_schedule(
    start: dt.date | dt.datetime | str | pd.Timestamp,
    end: dt.date | dt.datetime | str | pd.Timestamp,
) -> list[SessionInfo]:
    """Build deterministic XNYS session metadata over ``[start, end]`` inclusive.

    Raises ``ValueError`` for an inverted range; returns an empty list when the
    range contains no XNYS session.
    """
    start_d = _as_date(start)
    end_d = _as_date(end)
    if end_d < start_d:
        raise ValueError(f"Inverted date range: {start_d} > {end_d}")
    cal = xcals.get_calendar("XNYS")
    sessions_idx = _calendar_sessions(
        cal,
        _pandas_timestamp(start_d.isoformat()),
        _pandas_timestamp(end_d.isoformat()),
    )
    sessions = list(sessions_idx)
    if not sessions:
        return []
    first = sessions[0].date()
    last = sessions[-1].date()
    early = {_normalized_session_timestamp(ts.date()) for ts in _calendar_early_closes(cal)}
    prior_idx = _calendar_sessions(
        cal,
        _pandas_timestamp((first - dt.timedelta(days=30)).isoformat()),
        _pandas_timestamp((first - dt.timedelta(days=1)).isoformat()),
    )
    prior = list(prior_idx)
    prev_date: dt.date | None = prior[-1].date() if prior else None
    result: list[SessionInfo] = []
    for session_ts in sessions:
        sess_norm = _normalized_session_timestamp(session_ts.date())
        d = sess_norm.date()
        if d < first or d > last:
            continue
        result.append(
            _session_from_calendar(cal, sess_norm, is_half=sess_norm in early, prev_date=prev_date)
        )
        prev_date = d
    return result


def session_frame(sessions: list[SessionInfo]) -> pl.DataFrame:
    """Convert session metadata into a pure Polars frame consumed by vol-features."""
    return pl.DataFrame(
        {
            "session_date": [s.session_date for s in sessions],
            "open_utc": [s.open_utc for s in sessions],
            "close_utc": [s.close_utc for s in sessions],
            "tau_utc": [s.tau_utc for s in sessions],
            "tau_utc_ns": pl.Series([s.tau_utc_ns for s in sessions], dtype=pl.Int64),
            "open_utc_ns": pl.Series([s.open_utc_ns for s in sessions], dtype=pl.Int64),
            "close_utc_ns": pl.Series([s.close_utc_ns for s in sessions], dtype=pl.Int64),
            "is_half_day": [s.is_half_day for s in sessions],
            "expected_bars": pl.Series([s.expected_bars for s in sessions], dtype=pl.Int64),
            "gap_days": pl.Series([s.gap_days for s in sessions], dtype=pl.Int64),
        },
        schema_overrides={
            "open_utc": pl.Datetime("ns", "UTC"),
            "close_utc": pl.Datetime("ns", "UTC"),
            "tau_utc": pl.Datetime("ns", "UTC"),
        },
    )
