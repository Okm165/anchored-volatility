"""Alpaca SIP 5-minute bars adapter and row parsing."""

from __future__ import annotations

import datetime as dt
import math
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import polars as pl
from vol_core.algebra import Err, Ok, Result
from vol_core.validation import require_float, require_int

from vol_data.adapters.base import (
    MonotonicRateLimiter,
    SystemClock,
    UtcNow,
    iter_time_chunks,
    rate_limited_call,
    resolve_utc_window,
)
from vol_data.calendar import NY_TZ, UTC
from vol_data.contracts import DataSourceError
from vol_data.schemas import BARS_SCHEMA

if TYPE_CHECKING:
    from vol_data.adapters.base import AlpacaCredentials


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def extract_bar_rows(bar_set: Any, symbol: str) -> list[dict[str, Any]]:
    """Extract raw bar rows from an alpaca-py BarSet-like object."""
    rows: list[dict[str, Any]] = []
    if bar_set is None:
        return rows
    data: object = getattr(bar_set, "data", None)
    raw_bars_obj: object
    if isinstance(data, Mapping):
        raw_bars_obj = cast("Mapping[object, object]", data).get(symbol, [])
    elif hasattr(bar_set, "dict"):
        d_obj: object = bar_set.dict()
        if isinstance(d_obj, Mapping):
            d_map = cast("Mapping[object, object]", d_obj)
            raw_bars_obj = d_map.get(symbol, d_map)
        else:
            raw_bars_obj = []
    else:
        raw_bars_obj = []
    raw_bars = cast("Iterable[object]", raw_bars_obj)
    for b in raw_bars:
        if isinstance(b, Mapping):
            rows.append(dict(cast("Mapping[Any, Any]", b)))
            continue
        ts = getattr(b, "timestamp", None)
        rows.append(
            {
                "symbol": getattr(b, "symbol", symbol),
                "timestamp": ts,
                "open": getattr(b, "open", None),
                "high": getattr(b, "high", None),
                "low": getattr(b, "low", None),
                "close": getattr(b, "close", None),
                "volume": getattr(b, "volume", None),
            }
        )
    return rows


def _deduplicate_parsed_bars(df: pl.DataFrame) -> Result[pl.DataFrame, DataSourceError]:
    if df.height == 0:
        return Ok(df)
    dup_mask = df.select(["entity_id", "ts_utc"]).is_duplicated()
    if dup_mask.any():
        dup_rows = df.filter(dup_mask)
        conflicting = (
            dup_rows.group_by(["entity_id", "ts_utc"])
            .agg(
                [
                    (pl.col(c).n_unique() > 1).alias(f"n_{c}")
                    for c in ("open", "high", "low", "close", "volume")
                ]
            )
            .filter(
                pl.any_horizontal(
                    [pl.col(f"n_{c}") for c in ("open", "high", "low", "close", "volume")]
                )
            )
        )
        if conflicting.height > 0:
            example = conflicting.head(1).to_dicts()[0]
            return Err(
                DataSourceError(
                    "alpaca_bars",
                    "provider returned conflicting duplicate bars for the same "
                    f"(entity_id, ts_utc): {example}",
                )
            )
    out = df.sort(["entity_id", "ts_utc"]).unique(
        subset=["entity_id", "ts_utc"], keep="first", maintain_order=True
    )
    return Ok(out)


_INT64_MIN: int = -(2**63)
_INT64_MAX: int = 2**63 - 1


def _parse_bar_volume(raw: object) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"invalid boolean bar volume {raw!r}")
    try:
        value = float(cast("Any", raw))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid bar volume {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"non-finite bar volume {raw!r}")
    rounded = round(value)
    if rounded < 0:
        raise ValueError(f"negative bar volume {raw!r}")
    if not (_INT64_MIN <= rounded <= _INT64_MAX):
        raise ValueError(f"bar volume overflows Int64: {raw!r}")
    return rounded


def parse_bar_rows(
    rows: list[dict[str, Any]], symbol: str
) -> Result[pl.DataFrame, DataSourceError]:
    if not _is_nonempty_str(symbol):
        return Err(DataSourceError("alpaca_bars", f"invalid requested symbol: {symbol!r}"))
    if not rows:
        return Ok(pl.DataFrame(schema=BARS_SCHEMA))
    parsed: list[dict[str, Any]] = []
    try:
        for r in rows:
            ts = r.get("timestamp")
            if isinstance(ts, str):
                ts = dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))
            if not isinstance(ts, dt.datetime):
                return Err(
                    DataSourceError("alpaca_bars", f"bar has non-datetime timestamp: {ts!r}")
                )
            if ts.tzinfo is None:
                return Err(
                    DataSourceError("alpaca_bars", f"naive bar timestamp from provider: {ts!r}")
                )
            ts_utc = ts.astimezone(UTC)
            raw_symbol = r.get("symbol")
            if raw_symbol is None:
                raw_symbol = symbol
            if not isinstance(raw_symbol, str) or not raw_symbol.strip():
                return Err(
                    DataSourceError(
                        "alpaca_bars",
                        f"bar has invalid symbol {raw_symbol!r}; expected {symbol!r}",
                    )
                )
            if raw_symbol != symbol:
                return Err(
                    DataSourceError(
                        "alpaca_bars",
                        "bar symbol mismatch: provider returned "
                        f"{raw_symbol!r}, requested {symbol!r}",
                    )
                )
            parsed.append(
                {
                    "entity_id": raw_symbol,
                    "ts_utc": ts_utc,
                    "session_date": ts_utc.astimezone(NY_TZ).date(),
                    "open": float(r["open"]),
                    "high": float(r["high"]),
                    "low": float(r["low"]),
                    "close": float(r["close"]),
                    "volume": _parse_bar_volume(r["volume"]),
                }
            )
        df = pl.DataFrame(parsed, schema=BARS_SCHEMA)
        return _deduplicate_parsed_bars(df)
    except Exception as exc:
        return Err(
            DataSourceError("alpaca_bars", f"failed parsing bars: {type(exc).__name__}: {exc}")
        )


@dataclass
class AlpacaBarsAdapter:
    credentials: AlpacaCredentials
    client: Any | None = None
    clock: SystemClock = field(default_factory=UtcNow)
    rate_limiter: MonotonicRateLimiter | None = None
    retries: int = 4
    chunk_days: int = 30
    safety_lag_minutes: int = 20
    sleep: Callable[[float], None] = time.sleep

    def __post_init__(self) -> None:
        require_int("AlpacaBarsAdapter.retries", self.retries, minimum=1)
        require_float(
            "AlpacaBarsAdapter.chunk_days", self.chunk_days, minimum=0.0, strictly_greater=True
        )
        require_float("AlpacaBarsAdapter.safety_lag_minutes", self.safety_lag_minutes, minimum=0.0)
        if self.rate_limiter is None:
            self.rate_limiter = MonotonicRateLimiter(180, sleep=self.sleep)
        if self.client is None:
            from alpaca.data.historical.stock import StockHistoricalDataClient

            self.client = StockHistoricalDataClient(
                api_key=self.credentials.api_key,
                secret_key=self.credentials.secret_key,
            )

    def _fetch_chunk(
        self, symbol: str, start: dt.datetime, end: dt.datetime
    ) -> Result[pl.DataFrame, DataSourceError]:
        from alpaca.data.enums import Adjustment, DataFeed
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

        request = StockBarsRequest(
            symbol_or_symbols=symbol,
            start=start,
            end=end,
            timeframe=TimeFrame(5, cast("Any", TimeFrameUnit.Minute)),
            adjustment=Adjustment.ALL,
            feed=DataFeed.SIP,
        )
        rate_limiter = self.rate_limiter
        client = self.client
        if rate_limiter is None or client is None:
            return Err(
                DataSourceError("alpaca_bars", "adapter is missing an HTTP client or rate limiter")
            )
        res = rate_limited_call(
            rate_limiter,
            lambda: client.get_stock_bars(request),
            source="alpaca_bars",
            retries=self.retries,
            sleep=self.sleep,
        )
        if isinstance(res, Err):
            return res
        rows = extract_bar_rows(res.value, symbol)
        return parse_bar_rows(rows, symbol)

    def fetch_bars(
        self,
        start: dt.datetime,
        end: dt.datetime,
        symbol: str = "VTI",
    ) -> Result[pl.DataFrame, DataSourceError]:
        """Fetch SIP 5-minute bars with multiplicative adjustment, enforcing ``end <= now-20m``."""
        window = resolve_utc_window(
            start,
            end,
            self.clock,
            source="alpaca_bars",
            lag_minutes=self.safety_lag_minutes,
        )
        if isinstance(window, Err):
            return window
        s, safe_end = window.value
        frames: list[pl.DataFrame] = []
        for cursor, chunk_end in iter_time_chunks(s, safe_end, dt.timedelta(days=self.chunk_days)):
            res = self._fetch_chunk(symbol, cursor, chunk_end)
            if isinstance(res, Err):
                msg = res.error.message.lower()
                if "subscription" in msg or "403" in msg or "forbidden" in msg or "iex" in msg:
                    return Err(
                        DataSourceError(
                            "alpaca_bars",
                            "SIP historical bars unavailable (paper-only IEX restriction "
                            "or plan limit). Open a no-minimum standard Alpaca Basic account. "
                            f"Underlying error: {res.error.message}",
                            retryable=False,
                        )
                    )
                return res
            if res.value.height > 0:
                frames.append(res.value)
        if not frames:
            return Ok(pl.DataFrame(schema=BARS_SCHEMA))
        combined = pl.concat(frames, how="vertical")
        dedup_res = _deduplicate_parsed_bars(combined)
        if isinstance(dedup_res, Err):
            return dedup_res
        return Ok(dedup_res.value)
