"""Preparation-edge IO: bronze verification, metadata/frame loading and session normalization."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, cast

import polars as pl
from vol_core.values import coerce_date
from vol_data.calendar import session_schedule
from vol_data.io import verify_sha256_manifest_exact
from vol_data.lake import bronze_manifest_paths, bronze_paths, default_bronze_layout
from vol_data.quality.report import is_utc_ns_datetime

from vol_eval.config import PipelineError, RunConfig

if TYPE_CHECKING:
    import datetime as dt
    from pathlib import Path


def normalize_bar_session_dates(bars: pl.DataFrame) -> pl.DataFrame:
    if "ts_utc" not in bars.columns:
        return bars
    return bars.with_columns(
        pl.col("ts_utc").dt.convert_time_zone("America/New_York").dt.date().alias("session_date")
    )


def verify_bronze_files(root: Path, cfg: RunConfig) -> tuple[dict[str, str], Path, Path, Path]:
    b = bronze_paths(root, cfg.entity_id)
    for key in ("bars", "news", "volatility"):
        if not b[key].exists():
            raise PipelineError(f"Missing bronze input {b[key]}; run ingest first.")
    required_bronze = bronze_manifest_paths(default_bronze_layout(cfg.entity_id))
    try:
        bronze_hashes = verify_sha256_manifest_exact(root, b["sha"], required_bronze)
    except ValueError as exc:
        raise PipelineError(str(exc)) from exc
    return (bronze_hashes, b["bars"], b["news"], b["volatility"])


def read_source_metadata(source_path: Path) -> dict[str, object] | None:
    """Read optional bronze source metadata, raising PipelineError on corrupt JSON."""
    if not source_path.exists():
        return None
    try:
        loaded: object = json.loads(source_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise PipelineError(f"Cannot read bronze source metadata: {exc}") from exc
    if not isinstance(loaded, dict):
        raise PipelineError("Bronze source metadata is not a JSON object")
    return {str(k): v for k, v in cast("dict[object, object]", loaded).items()}


def load_source_metadata(source_path: Path, entity_id: str) -> dict[str, object]:
    source_meta = read_source_metadata(source_path) or {}
    meta_entity = source_meta.get("entity_id")
    if meta_entity is not None and str(meta_entity) != entity_id:
        raise PipelineError(
            f"Bronze source entity_id {meta_entity!r} does not match requested {entity_id!r}"
        )
    return source_meta


def read_bronze_frames(
    bars_path: Path, news_path: Path, cboe_path: Path
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    try:
        return (pl.read_parquet(bars_path), pl.read_parquet(news_path), pl.read_parquet(cboe_path))
    except Exception as exc:
        raise PipelineError(f"Cannot read bronze Parquet inputs: {exc}") from exc


def validate_bronze_bars(bars_bronze: pl.DataFrame) -> tuple[pl.DataFrame, dt.date, dt.date]:
    if bars_bronze.height == 0:
        raise PipelineError("Bronze bars frame is empty")
    if "ts_utc" not in bars_bronze.columns:
        raise PipelineError("Bronze bars frame missing ts_utc column")
    bar_ts_dtype = bars_bronze.schema["ts_utc"]
    if not is_utc_ns_datetime(bar_ts_dtype):
        raise PipelineError(f"Bronze bars ts_utc must be Datetime('ns','UTC'), got {bar_ts_dtype}")
    bars_bronze = normalize_bar_session_dates(bars_bronze)
    if "session_date" not in bars_bronze.columns:
        raise PipelineError("Bronze bars frame missing ts_utc/session_date columns")
    raw_min = coerce_date(bars_bronze.get_column("session_date").min())
    raw_max = coerce_date(bars_bronze.get_column("session_date").max())
    if raw_min is None or raw_max is None:
        raise PipelineError("Bronze bars frame has no valid session dates")
    # Bronze may carry extended-hours tails from a prior ET session when the
    # ingest window starts at UTC midnight. Derive the session range from bars
    # that actually fall inside regular XNYS sessions so phantom zero-bar
    # sessions cannot enter the calendar or gold panel.
    candidate_sessions = session_schedule(raw_min, raw_max)
    if not candidate_sessions:
        raise PipelineError("No XNYS sessions in bronze bar date range")
    schedule = pl.DataFrame(
        {
            "session_date": [s.session_date for s in candidate_sessions],
            "open_ns": [s.open_utc_ns for s in candidate_sessions],
            "close_ns": [s.close_utc_ns for s in candidate_sessions],
        },
        schema={"session_date": pl.Date, "open_ns": pl.Int64, "close_ns": pl.Int64},
    )
    regular = (
        bars_bronze.select("session_date", "ts_utc")
        .with_columns(pl.col("ts_utc").dt.timestamp("ns").alias("_ts_ns"))
        .join(schedule, on="session_date", how="inner")
        .filter((pl.col("_ts_ns") >= pl.col("open_ns")) & (pl.col("_ts_ns") < pl.col("close_ns")))
    )
    bar_min_date = coerce_date(regular.get_column("session_date").min())
    bar_max_date = coerce_date(regular.get_column("session_date").max())
    if bar_min_date is None or bar_max_date is None:
        raise PipelineError("Bronze bars contain no regular-session rows")
    return (bars_bronze, bar_min_date, bar_max_date)


def trim_bronze_cboe(
    cboe_bronze: pl.DataFrame, bar_min_date: dt.date, bar_max_date: dt.date
) -> pl.DataFrame:
    if cboe_bronze.height == 0:
        return cboe_bronze
    if "session_date" not in cboe_bronze.columns:
        raise PipelineError("Bronze CBOE frame missing session_date")
    cboe_date_dtype = cboe_bronze.schema["session_date"]
    if cboe_date_dtype != pl.Date:
        raise PipelineError(f"Bronze CBOE session_date must be Date, got {cboe_date_dtype}")
    cmin = coerce_date(cboe_bronze.get_column("session_date").min())
    cmax = coerce_date(cboe_bronze.get_column("session_date").max())
    if cmin is not None and cmin < bar_min_date:
        cboe_bronze = cboe_bronze.filter(pl.col("session_date") >= bar_min_date)
    if cmax is not None and cmax > bar_max_date:
        cboe_bronze = cboe_bronze.filter(pl.col("session_date") <= bar_max_date)
    return cboe_bronze
