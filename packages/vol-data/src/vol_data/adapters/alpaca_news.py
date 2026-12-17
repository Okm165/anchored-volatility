"""Alpaca market-wide news adapter (strict ``created_at`` UTC semantics)."""

from __future__ import annotations

import datetime as dt
import time
from collections.abc import Callable, Mapping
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
from vol_data.calendar import UTC
from vol_data.contracts import DataSourceError
from vol_data.schemas import NEWS_SCHEMA

if TYPE_CHECKING:
    from vol_data.adapters.base import AlpacaCredentials


def parse_news_item(raw: Mapping[str, Any]) -> Result[dict[str, Any], DataSourceError]:
    try:
        aid = raw.get("id")
        if aid is None:
            return Err(DataSourceError("alpaca_news", "news item missing id", retryable=False))
        created = raw.get("created_at")
        if isinstance(created, str):
            created_dt = dt.datetime.fromisoformat(created.replace("Z", "+00:00"))
        elif isinstance(created, dt.datetime):
            created_dt = created
        else:
            return Err(
                DataSourceError("alpaca_news", f"news item has invalid created_at={created!r}")
            )
        if created_dt.tzinfo is None:
            return Err(
                DataSourceError("alpaca_news", f"naive created_at from provider: {created!r}")
            )
        created_utc = created_dt.astimezone(UTC)
        headline = raw.get("headline")
        if headline is None:
            headline = ""
        summary = raw.get("summary")
        if summary is not None:
            s = str(summary).strip()
            summary = s if s else None
        return Ok(
            {
                "article_id": str(aid),
                "created_at_utc": created_utc,
                "source": str(raw.get("source") or "unknown").strip() or "unknown",
                "headline": str(headline).strip(),
                "summary": summary,
            }
        )
    except Exception as exc:
        return Err(
            DataSourceError("alpaca_news", f"failed parsing news item: {type(exc).__name__}: {exc}")
        )


@dataclass
class AlpacaNewsAdapter:
    credentials: AlpacaCredentials
    client: Any | None = None
    clock: SystemClock = field(default_factory=UtcNow)
    rate_limiter: MonotonicRateLimiter | None = None
    retries: int = 4
    chunk_hours: int = 24
    page_limit: int = 50
    sleep: Callable[[float], None] = time.sleep

    def __post_init__(self) -> None:
        require_int("AlpacaNewsAdapter.retries", self.retries, minimum=1)
        require_float(
            "AlpacaNewsAdapter.chunk_hours", self.chunk_hours, minimum=0.0, strictly_greater=True
        )
        require_int("AlpacaNewsAdapter.page_limit", self.page_limit, minimum=1, maximum=50)
        if self.rate_limiter is None:
            self.rate_limiter = MonotonicRateLimiter(180, sleep=self.sleep)
        if self.client is None:
            from alpaca.data.historical.news import NewsClient

            self.client = NewsClient(
                api_key=self.credentials.api_key,
                secret_key=self.credentials.secret_key,
                raw_data=True,
            )

    def _fetch_page(self, params: dict[str, Any]) -> Result[dict[str, Any], DataSourceError]:
        rate_limiter = self.rate_limiter
        client = self.client
        if rate_limiter is None or client is None:
            return Err(
                DataSourceError("alpaca_news", "adapter is missing an HTTP client or rate limiter")
            )
        res = rate_limited_call(
            rate_limiter,
            lambda: client.get(path="/news", data=params),
            source="alpaca_news",
            retries=self.retries,
            sleep=self.sleep,
        )
        if isinstance(res, Err):
            return res
        if not isinstance(res.value, Mapping):
            return Err(
                DataSourceError("alpaca_news", "unexpected non-mapping response from news endpoint")
            )
        return Ok(dict(cast("Mapping[str, Any]", res.value)))

    def earliest_available(
        self, start: dt.datetime, end: dt.datetime
    ) -> Result[dt.datetime | None, DataSourceError]:
        """Return the earliest article creation time available in ``[start, end]``."""
        window = resolve_utc_window(start, end, self.clock, source="alpaca_news")
        if isinstance(window, Err):
            return window
        s, safe_end = window.value
        page_res = self._fetch_page(
            {
                "start": s.isoformat(),
                "end": safe_end.isoformat(),
                "sort": "asc",
                "limit": 1,
                "include_content": False,
            }
        )
        if isinstance(page_res, Err):
            return page_res
        items_obj: object = page_res.value.get("news") or []
        if not isinstance(items_obj, list):
            return Err(DataSourceError("alpaca_news", "response field 'news' is not a list"))
        items = cast("list[object]", items_obj)
        if not items:
            return Ok(None)
        first = items[0]
        if not isinstance(first, Mapping):
            return Err(DataSourceError("alpaca_news", "news item is not a JSON object"))
        parsed = parse_news_item(cast("Mapping[str, Any]", first))
        if isinstance(parsed, Err):
            return parsed
        earliest = parsed.value["created_at_utc"]
        return Ok(earliest.astimezone(UTC))

    def _fetch_chunk(
        self, cursor: dt.datetime, chunk_end: dt.datetime, out: list[dict[str, Any]]
    ) -> Result[int, DataSourceError]:
        requests = 0
        token: str | None = None
        seen_tokens: set[str] = set()
        while True:
            params: dict[str, Any] = {
                "start": cursor.isoformat(),
                "end": chunk_end.isoformat(),
                "sort": "asc",
                "limit": self.page_limit,
                "include_content": False,
            }
            if token is not None:
                params["page_token"] = token
            page_res = self._fetch_page(params)
            if isinstance(page_res, Err):
                return page_res
            requests += 1
            page = page_res.value
            items_obj: object = page.get("news") or []
            if not isinstance(items_obj, list):
                return Err(DataSourceError("alpaca_news", "response field 'news' is not a list"))
            for item in cast("list[object]", items_obj):
                parsed = parse_news_item(cast("Mapping[str, Any]", item))
                if isinstance(parsed, Err):
                    return parsed
                out.append(parsed.value)
            next_token = page.get("next_page_token")
            if not next_token:
                return Ok(requests)
            next_token_str = str(next_token)
            if next_token_str in seen_tokens:
                return Err(
                    DataSourceError(
                        "alpaca_news",
                        "pagination loop: next_page_token repeated or did not advance",
                    )
                )
            seen_tokens.add(next_token_str)
            token = next_token_str

    def fetch_news(
        self, start: dt.datetime, end: dt.datetime
    ) -> Result[pl.DataFrame, DataSourceError]:
        """Market-wide news (no symbol filter) keyed strictly on ``created_at`` UTC."""
        window = resolve_utc_window(start, end, self.clock, source="alpaca_news")
        if isinstance(window, Err):
            return window
        start_cursor, safe_end = window.value
        out: list[dict[str, Any]] = []
        for chunk_start, chunk_end in iter_time_chunks(
            start_cursor, safe_end, dt.timedelta(hours=self.chunk_hours)
        ):
            chunk_res = self._fetch_chunk(chunk_start, chunk_end, out)
            if isinstance(chunk_res, Err):
                return chunk_res
        if not out:
            return Ok(pl.DataFrame(schema=NEWS_SCHEMA))
        df = (
            pl.DataFrame(out, schema=NEWS_SCHEMA)
            .sort(["created_at_utc", "article_id"])
            .unique(subset=["article_id"], keep="first", maintain_order=True)
        )
        return Ok(df)
