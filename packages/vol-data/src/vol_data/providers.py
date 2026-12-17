"""Concrete ingestion providers (specialization lives only at this edge).

``SyntheticDataProvider`` wraps the deterministic offline generator; the live
provider composes injected last-mile adapters (Alpaca SIP bars/news, CBOE CSVs)
into the canonical :class:`DatasetSnapshot` contract.  Core orchestration never
imports this module except through the source-selection boundary.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import polars as pl
from vol_core.algebra import Err, Ok, Result
from vol_core.values import coerce_finite_float, coerce_utc_datetime

from vol_data.adapters import (
    AlpacaBarsAdapter,
    AlpacaCredentials,
    AlpacaNewsAdapter,
    CboeAdapter,
    parse_cboe_csvs,
)
from vol_data.adapters.base import iter_time_chunks
from vol_data.calendar import UTC
from vol_data.contracts import (
    DatasetSnapshot,
    DataSourceError,
    IngestRequest,
    SourceMetadata,
)
from vol_data.schemas import NEWS_SCHEMA
from vol_data.synthetic import generate_synthetic_dataset

if TYPE_CHECKING:
    from collections.abc import Callable


def _utc_now() -> dt.datetime:
    return dt.datetime.now(UTC)


def _combine_news_frames(frames: list[pl.DataFrame]) -> pl.DataFrame:
    if not frames:
        return pl.DataFrame(schema=NEWS_SCHEMA)
    return (
        pl.concat(frames, how="vertical")
        .sort(["created_at_utc", "article_id"])
        .unique(subset=["article_id"], keep="first", maintain_order=True)
    )


@dataclass(frozen=True)
class SyntheticDataProvider:
    """Deterministic offline provider for pipeline/CI verification."""

    name: str = "synthetic"

    def fetch(self, request: IngestRequest) -> Result[DatasetSnapshot, DataSourceError]:
        try:
            request.validate()
            ds = generate_synthetic_dataset(
                request.start_date.isoformat(),
                request.end_date.isoformat(),
                seed=request.synthetic_seed,
                max_articles_per_day=request.max_articles_per_day,
                entity_id=request.entity_id,
            )
        except ValueError as exc:
            return Err(DataSourceError("synthetic", str(exc)))
        source_meta: SourceMetadata = {
            "source": "synthetic",
            "entity_id": request.entity_id,
            "synthetic_seed": request.synthetic_seed,
            "start": request.start_date.isoformat(),
            "end": request.end_date.isoformat(),
            "n_bars": ds.bars.height,
            "n_news": ds.news.height,
            "n_sessions": len(ds.sessions),
            "note": (
                "SYNTHETIC DATA — never a scientific market result; for pipeline/CI "
                "verification only."
            ),
        }
        return Ok(
            DatasetSnapshot(
                entity_id=request.entity_id,
                bars=ds.bars,
                news=ds.news,
                volatility=ds.cboe,
                source_meta=source_meta,
            )
        )


@dataclass(frozen=True)
class AlpacaCboeDataProvider:
    """Live market-data provider: Alpaca SIP bars/news + CBOE volatility surface."""

    credentials: AlpacaCredentials
    bars_adapter: AlpacaBarsAdapter
    news_adapter: AlpacaNewsAdapter
    volatility_adapter: CboeAdapter
    clock: Callable[[], dt.datetime] = field(default_factory=lambda: _utc_now)
    name: str = "live"

    def _fetch_window(
        self, request: IngestRequest
    ) -> Result[tuple[dt.datetime, dt.datetime, dt.datetime], DataSourceError]:
        try:
            request.validate()
        except ValueError as exc:
            return Err(DataSourceError("live", str(exc)))
        now_clock = coerce_utc_datetime(self.clock())
        if now_clock is None:
            return Err(DataSourceError("live", "clock must return timezone-aware UTC"))
        now = now_clock
        start = dt.datetime.combine(request.start_date, dt.time.min, tzinfo=UTC)
        end_req = dt.datetime.combine(request.end_date, dt.time(23, 59, 59), tzinfo=UTC)
        end = min(end_req, now)
        lag_minutes = coerce_finite_float(getattr(self.bars_adapter, "safety_lag_minutes", 0.0))
        if lag_minutes is None or lag_minutes < 0.0:
            return Err(DataSourceError("live", "bars adapter has invalid safety_lag_minutes"))
        bars_effective_end = min(end, now - dt.timedelta(minutes=lag_minutes))
        return Ok((start, end, bars_effective_end))

    def _fetch_bars(
        self, request: IngestRequest, start: dt.datetime, end: dt.datetime
    ) -> Result[pl.DataFrame, DataSourceError]:
        bars_res = self.bars_adapter.fetch_bars(start, end, symbol=request.entity_id)
        if isinstance(bars_res, Err):
            return Err(DataSourceError("live", f"Alpaca bars ingestion failed: {bars_res.error}"))
        bars = bars_res.value
        if bars.height == 0:
            return Err(DataSourceError("live", "Alpaca bars ingestion returned zero rows"))
        return Ok(bars)

    def fetch(self, request: IngestRequest) -> Result[DatasetSnapshot, DataSourceError]:
        window = self._fetch_window(request)
        if isinstance(window, Err):
            return window
        start, end, bars_effective_end = window.value
        bars_res = self._fetch_bars(request, start, end)
        if isinstance(bars_res, Err):
            return bars_res
        bars = bars_res.value

        news_frames, news_meta_res = self._fetch_news(start, end)
        if isinstance(news_meta_res, Err):
            return news_meta_res
        news_effective_start = news_meta_res.value
        news = _combine_news_frames(news_frames)
        surface_res = self._fetch_volatility(request)
        if isinstance(surface_res, Err):
            return surface_res
        volatility, raw_files = surface_res.value
        source_meta: SourceMetadata = {
            "source": "live",
            "entity_id": request.entity_id,
            "start": request.start_date.isoformat(),
            "end": request.end_date.isoformat(),
            "effective_end_utc": bars_effective_end.isoformat(),
            "news_requested_start_utc": start.isoformat(),
            "news_effective_start_utc": (
                news_effective_start.isoformat() if news_effective_start is not None else None
            ),
            "news_effective_end_utc": end.isoformat(),
            "news_history_gap": news_effective_start is None or news_effective_start > start,
            "n_bars": bars.height,
            "n_news": news.height,
            "n_cboe": volatility.height,
            "note": (
                "Live primary pillars: Alpaca SIP 5m (adjustment=all), Alpaca market-wide "
                "News (created_at only), CBOE CDN CSVs."
            ),
        }
        return Ok(
            DatasetSnapshot(
                entity_id=request.entity_id,
                bars=bars,
                news=news,
                volatility=volatility,
                raw_files=raw_files,
                source_meta=source_meta,
            )
        )

    def _fetch_news(
        self, start: dt.datetime, end: dt.datetime
    ) -> tuple[list[pl.DataFrame], Result[dt.datetime | None, DataSourceError]]:
        probe_res = self.news_adapter.earliest_available(start, end)
        if isinstance(probe_res, Err):
            return [], Err(
                DataSourceError("live", f"Alpaca news availability probe failed: {probe_res.error}")
            )
        news_effective_start = probe_res.value
        if news_effective_start is not None and news_effective_start < start:
            news_effective_start = start
        frames: list[pl.DataFrame] = []
        cursor = news_effective_start if news_effective_start is not None else end
        for chunk_start, chunk_end in iter_time_chunks(cursor, end, dt.timedelta(days=366)):
            nres = self.news_adapter.fetch_news(chunk_start, chunk_end)
            if isinstance(nres, Err):
                return [], Err(
                    DataSourceError("live", f"Alpaca news ingestion failed: {nres.error}")
                )
            if nres.value.height > 0:
                frames.append(nres.value)
        return frames, Ok(news_effective_start)

    def _fetch_volatility(
        self, request: IngestRequest
    ) -> Result[tuple[pl.DataFrame, dict[str, bytes]], DataSourceError]:
        raw_res = self.volatility_adapter.fetch_raw()
        if isinstance(raw_res, Err):
            return Err(DataSourceError("live", f"CBOE ingestion failed: {raw_res.error}"))
        parsed_res = parse_cboe_csvs(raw_res.value)
        if isinstance(parsed_res, Err):
            return Err(DataSourceError("live", f"CBOE parse failed: {parsed_res.error}"))
        volatility = parsed_res.value.filter(
            (pl.col("session_date") >= request.start_date)
            & (pl.col("session_date") <= request.end_date)
        )
        raw_files = {f"cboe/{key}_History.csv": payload for key, payload in raw_res.value.items()}
        return Ok((volatility, raw_files))
