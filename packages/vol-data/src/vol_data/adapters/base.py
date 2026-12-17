"""Shared provider-boundary primitives: credentials, clocks, retries and rate limiting."""

from __future__ import annotations

import datetime as dt
import os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Protocol, cast

import httpx
from vol_core.algebra import Err, Ok, Result
from vol_core.validation import require_int

from vol_data.calendar import UTC
from vol_data.contracts import DataSourceError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping


RETRYABLE_HTTP_STATUSES: Final[frozenset[int]] = frozenset({429, 500, 502, 503, 504})
_TRANSIENT_MESSAGE_TOKENS: Final[tuple[str, ...]] = (
    "timeout",
    "temporarily",
    "connection",
    "429",
    "rate limit",
)


def is_transient_exception(exc: BaseException) -> bool:
    """Classify network/HTTP errors that are safe to retry across adapters."""
    if getattr(exc, "status_code", None) in RETRYABLE_HTTP_STATUSES:
        return True
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in _TRANSIENT_MESSAGE_TOKENS)


class SystemClock(Protocol):
    def now_utc(self) -> dt.datetime: ...


class UtcNow:
    def now_utc(self) -> dt.datetime:
        return dt.datetime.now(UTC)


class MonotonicRateLimiter:
    """Token-spacing limiter enforcing <= ``max_requests_per_minute`` calls."""

    def __init__(
        self,
        max_requests_per_minute: int = 180,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        max_requests_per_minute = require_int(
            "max_requests_per_minute", max_requests_per_minute, minimum=1
        )
        self._min_interval = 60.0 / float(max_requests_per_minute)
        self._clock = clock
        self._sleep = sleep
        self._last: float | None = None
        self.count = 0

    def acquire(self) -> None:
        now = self._clock()
        if self._last is not None:
            wait = self._min_interval - (now - self._last)
            if wait > 0:
                self._sleep(wait)
                now = self._clock()
        self._last = now
        self.count += 1


def aware_utc(value: dt.datetime, name: str) -> Result[dt.datetime, DataSourceError]:
    if value.tzinfo is None:
        return Err(DataSourceError("clock", f"{name} must be timezone-aware"))
    return Ok(value.astimezone(UTC))


def clock_now_utc(clock: SystemClock) -> Result[dt.datetime, DataSourceError]:
    now_obj = cast("object", clock.now_utc())
    if not isinstance(now_obj, dt.datetime):
        return Err(DataSourceError("clock", "clock returned a non-datetime value"))
    if now_obj.tzinfo is None:
        return Err(DataSourceError("clock", "clock returned a naive datetime"))
    return Ok(now_obj.astimezone(UTC))


def resolve_utc_window(
    start: dt.datetime,
    end: dt.datetime,
    clock: SystemClock,
    *,
    source: str,
    lag_minutes: int | float | None = None,
) -> Result[tuple[dt.datetime, dt.datetime], DataSourceError]:
    """Validate an aware datetime window and clamp its end to latest available data."""
    s_res = aware_utc(start, "start")
    if isinstance(s_res, Err):
        return s_res
    e_res = aware_utc(end, "end")
    if isinstance(e_res, Err):
        return e_res
    s, e = s_res.value, e_res.value
    if e <= s:
        return Err(DataSourceError(source, "end must be strictly after start"))
    now_res = clock_now_utc(clock)
    if isinstance(now_res, Err):
        return now_res
    now = now_res.value
    if lag_minutes is None:
        if s > now:
            return Err(DataSourceError(source, "start is in the future"))
        return Ok((s, min(e, now)))
    cutoff = now - dt.timedelta(minutes=lag_minutes)
    if s > cutoff:
        return Err(
            DataSourceError(
                source,
                f"start {s.isoformat()} is newer than data availability cutoff "
                f"{cutoff.isoformat()} (now - {lag_minutes}m)",
            )
        )
    return Ok((s, min(e, cutoff)))


def iter_time_chunks(
    start: dt.datetime, end: dt.datetime, step: dt.timedelta
) -> Iterator[tuple[dt.datetime, dt.datetime]]:
    """Yield consecutive ``[cursor, min(cursor + step, end))`` windows."""
    step_obj = cast("object", step)
    if not isinstance(step_obj, dt.timedelta) or step_obj <= dt.timedelta(0):
        raise ValueError(f"step must be a positive timedelta, got {step!r}")
    cursor = start
    while cursor < end:
        chunk_end = min(cursor + step, end)
        yield (cursor, chunk_end)
        cursor = chunk_end


def rate_limited_call[T](
    rate_limiter: MonotonicRateLimiter,
    fn: Callable[[], T],
    *,
    source: str,
    retries: int,
    sleep: Callable[[float], None],
) -> Result[T, DataSourceError]:
    """Acquire one rate-limit slot and execute ``fn`` through the retry policy."""
    rate_limiter.acquire()
    return with_retries(fn, source=source, retries=retries, sleep=sleep)


def with_retries[T](
    fn: Callable[[], T],
    *,
    source: str,
    retries: int = 4,
    base_sleep: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
    retryable_exceptions: tuple[type[Exception], ...] = (Exception,),
) -> Result[T, DataSourceError]:
    """Retry ``fn`` on transient failures and preserve retryability metadata.

    Only ``Exception`` subclasses matching ``retryable_exceptions`` are caught;
    ``KeyboardInterrupt``/``SystemExit`` and other BaseException control-flow
    signals propagate immediately.  The returned error's ``retryable`` flag
    reflects whether the final failure was classified as transient rather than
    being hard-coded to True.
    """
    attempts = max(1, retries)
    last_err: Exception | None = None
    last_retryable = False
    for attempt in range(attempts):
        try:
            return Ok(fn())
        except retryable_exceptions as exc:
            last_err = exc
            explicit = getattr(exc, "retryable", None)
            retryable = explicit if isinstance(explicit, bool) else is_transient_exception(exc)
            last_retryable = retryable
            if attempt == attempts - 1 or not retryable:
                break
            sleep(base_sleep * 2**attempt)
    if last_err is None:
        return Err(DataSourceError(source, "request failed without an exception"))
    return Err(
        DataSourceError(
            source,
            f"request failed after retries: {type(last_err).__name__}: {last_err}",
            retryable=last_retryable,
        )
    )


@dataclass(frozen=True, slots=True)
class AlpacaCredentials:
    api_key: str
    secret_key: str

    @classmethod
    def from_env(
        cls, env: Mapping[str, str] | None = None
    ) -> Result[AlpacaCredentials, DataSourceError]:
        e = os.environ if env is None else env
        key = e.get("APCA_API_KEY_ID") or e.get("ALPACA_API_KEY") or ""
        secret = e.get("APCA_API_SECRET_KEY") or e.get("ALPACA_SECRET_KEY") or ""
        if not key or not secret:
            return Err(
                DataSourceError(
                    "alpaca_credentials",
                    (
                        "Missing Alpaca API credentials. Set "
                        "APCA_API_KEY_ID and APCA_API_SECRET_KEY "
                        "(or ALPACA_API_KEY / ALPACA_SECRET_KEY). "
                        "Free Basic standard accounts provide "
                        "historical SIP 5m bars; paper-only "
                        "accounts are IEX-restricted and are "
                        "rejected by the volume parity gate."
                    ),
                )
            )
        return Ok(cls(api_key=key, secret_key=secret))
