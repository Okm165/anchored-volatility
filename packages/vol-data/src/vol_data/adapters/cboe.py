"""CBOE CDN daily volatility index CSVs (public, no key)."""

from __future__ import annotations

import datetime as dt
import io
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import httpx
import polars as pl
from vol_core.algebra import Err, Ok, Result
from vol_core.validation import require_float, require_int

from vol_data.adapters.base import RETRYABLE_HTTP_STATUSES, is_transient_exception
from vol_data.contracts import DataSourceError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

CBOE_URLS: dict[str, str] = {
    "VIX": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv",
    "VIX3M": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX3M_History.csv",
    "VVIX": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VVIX_History.csv",
    "SKEW": "https://cdn.cboe.com/api/global/us_indices/daily_prices/SKEW_History.csv",
}


def _parse_cboe_series(
    key: str, payload: bytes, out_col: str
) -> Result[pl.DataFrame, DataSourceError]:
    txt = payload.decode("utf-8-sig", errors="strict")
    df = pl.read_csv(io.StringIO(txt), infer_schema_length=0, truncate_ragged_lines=True)
    cols_upper = {c.strip().upper(): c for c in df.columns}
    if "DATE" not in cols_upper:
        return Err(DataSourceError("cboe", f"{key} CSV has no DATE column: {df.columns}"))
    value_key = None
    for cand in ("CLOSE", key.upper()):
        if cand in cols_upper:
            value_key = cols_upper[cand]
            break
    if value_key is None:
        value_key = df.columns[-1]
    date_col = cols_upper["DATE"]
    cleaned = df.select(
        pl.col(date_col).cast(pl.String).str.strip_chars().alias("_dt"),
        pl.col(value_key).cast(pl.String).str.strip_chars().alias("_val"),
    ).with_columns(
        pl.col("_dt").str.strptime(pl.Date, format="%m/%d/%Y", strict=False).alias("session_date"),
        pl.col("_val").cast(pl.Float64, strict=False).alias(out_col),
    )
    cleaned = (
        cleaned.with_row_index("_row")
        .filter(pl.col("session_date").is_not_null())
        .select(["session_date", out_col, "_row"])
    )
    dup_dates = cleaned.filter(pl.col("session_date").is_duplicated())
    if dup_dates.height > 0:
        conflicts = (
            dup_dates.group_by("session_date")
            .agg(pl.col(out_col).fill_null(float("nan")).n_unique().alias("_n_unique"))
            .filter(pl.col("_n_unique") > 1)
        )
        if conflicts.height > 0:
            examples = [str(d) for d in conflicts.get_column("session_date").head(5).to_list()]
            return Err(
                DataSourceError(
                    "cboe",
                    f"{key} CSV has conflicting duplicate dates for {out_col}: {examples}",
                )
            )
    return Ok(
        cleaned.sort(["session_date", "_row"])
        .unique(subset=["session_date"], keep="last", maintain_order=True)
        .drop("_row")
    )


def parse_cboe_csvs(
    raw: Mapping[str, bytes], key_map: Mapping[str, str] | None = None
) -> Result[pl.DataFrame, DataSourceError]:
    """Parse downloaded CBOE CSVs into one aligned daily frame.

    VIX/VIX3M files expose ``DATE,OPEN,HIGH,LOW,CLOSE`` while VVIX/SKEW expose
    ``DATE,VVIX`` / ``DATE,SKEW``.  Dates are ``MM/DD/YYYY`` in US/Eastern session
    terms and are converted to naive ``Date`` (never to a UTC instant).
    """
    key_map = key_map or {
        "VIX": "vix_close",
        "VIX3M": "vix3m_close",
        "VVIX": "vvix_close",
        "SKEW": "skew_close",
    }
    series: list[pl.DataFrame] = []
    try:
        for key, out_col in key_map.items():
            if key not in raw:
                return Err(DataSourceError("cboe", f"missing CBOE CSV payload for {key}"))
            parsed = _parse_cboe_series(key, raw[key], out_col)
            if isinstance(parsed, Err):
                return parsed
            series.append(parsed.value)
        if not series:
            return Err(DataSourceError("cboe", "no CBOE series parsed"))
        out = series[0]
        for s in series[1:]:
            out = out.join(s, on="session_date", how="full", coalesce=True).sort("session_date")
        for required_col in ("vix_close", "vix3m_close"):
            if required_col not in out.columns or (
                out.filter(pl.col(required_col).is_not_null()).height == 0
            ):
                return Err(
                    DataSourceError(
                        "cboe",
                        f"CBOE parse produced no valid {required_col} observations",
                    )
                )
        return Ok(out)
    except Exception as exc:
        return Err(
            DataSourceError("cboe", f"failed parsing CBOE CSVs: {type(exc).__name__}: {exc}")
        )


@dataclass
class CboeAdapter:
    client: httpx.Client | None = None
    timeout_seconds: float = 30.0
    urls: Mapping[str, str] | None = None
    retries: int = 3
    backoff_seconds: float = 0.2
    sleep: Callable[[float], None] = field(default=time.sleep)

    def __post_init__(self) -> None:
        require_int("CboeAdapter.retries", self.retries, minimum=1)
        require_float("CboeAdapter.backoff_seconds", self.backoff_seconds, minimum=0.0)
        require_float(
            "CboeAdapter.timeout_seconds",
            self.timeout_seconds,
            minimum=0.0,
            strictly_greater=True,
        )

    def _fetch_one(
        self, client: httpx.Client, key: str, url: str
    ) -> Result[bytes, DataSourceError]:
        last_error: DataSourceError | None = None
        for attempt in range(self.retries):
            try:
                resp = client.get(url)
            except Exception as exc:
                transient = is_transient_exception(exc)
                last_error = DataSourceError(
                    "cboe",
                    f"network error fetching CBOE {key} from {url}: {type(exc).__name__}: {exc}",
                    retryable=transient,
                )
                if not transient or attempt == self.retries - 1:
                    return Err(last_error)
            else:
                if resp.status_code == 200:
                    return Ok(resp.content)
                transient = resp.status_code in RETRYABLE_HTTP_STATUSES
                last_error = DataSourceError(
                    "cboe",
                    f"GET {url} returned HTTP {resp.status_code}",
                    retryable=transient,
                )
                if not transient or attempt == self.retries - 1:
                    return Err(last_error)
            self.sleep(self.backoff_seconds * (2**attempt))
        if last_error is None:
            return Err(DataSourceError("cboe", f"GET {url} failed without an error response"))
        return Err(last_error)

    def fetch_raw(self) -> Result[dict[str, bytes], DataSourceError]:
        owned = self.client is None
        client = self.client or httpx.Client(timeout=self.timeout_seconds, follow_redirects=True)
        urls = CBOE_URLS if self.urls is None else self.urls
        out: dict[str, bytes] = {}
        try:
            for key, url in urls.items():
                fetched = self._fetch_one(client, key, url)
                if isinstance(fetched, Err):
                    return fetched
                out[key] = fetched.value
            return Ok(out)
        finally:
            if owned:
                client.close()

    def fetch(
        self,
        start_date: object = None,
        end_date: object = None,
    ) -> Result[pl.DataFrame, DataSourceError]:
        if start_date is not None and (
            isinstance(start_date, dt.datetime) or not isinstance(start_date, dt.date)
        ):
            return Err(DataSourceError("cboe", f"start_date must be a date, got {start_date!r}"))
        if end_date is not None and (
            isinstance(end_date, dt.datetime) or not isinstance(end_date, dt.date)
        ):
            return Err(DataSourceError("cboe", f"end_date must be a date, got {end_date!r}"))
        start = start_date
        end = end_date
        if start is not None and end is not None and end < start:
            return Err(DataSourceError("cboe", f"end_date {end} precedes start_date {start}"))
        raw_res = self.fetch_raw()
        if isinstance(raw_res, Err):
            return raw_res
        parsed = parse_cboe_csvs(raw_res.value)
        if isinstance(parsed, Err):
            return parsed
        df = parsed.value
        if start is not None:
            df = df.filter(pl.col("session_date") >= start)
        if end is not None:
            df = df.filter(pl.col("session_date") <= end)
        return Ok(df)
