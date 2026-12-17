"""5-minute bar header/schema cleaning, deduplication and regular-session alignment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl
from vol_core.values import to_utc_ns

from vol_data.calendar import BAR_SECONDS
from vol_data.quality.report import (
    DataQualityReport,
    dtype_problem,
    filter_schema_frame,
    is_utc_ns_datetime,
    validate_input_frame,
)
from vol_data.schemas import AdjustedIntradayBarSchema

if TYPE_CHECKING:
    import datetime as dt

    from vol_data.calendar import SessionInfo

_BARS_REQUIRED = {"entity_id", "ts_utc", "open", "high", "low", "close", "volume"}


def empty_bars_frame(*, with_meta: bool = True) -> pl.DataFrame:
    empty = AdjustedIntradayBarSchema.create_empty()
    if not with_meta:
        return empty
    return empty.with_columns(
        [
            pl.lit(None, dtype=pl.Boolean).alias("is_half_day"),
            pl.lit(None, dtype=pl.Int64).alias("bar_index"),
        ]
    )


@dataclass(frozen=True, slots=True)
class BarsHeaderResult:
    frame: pl.DataFrame | None
    early_clean: pl.DataFrame | None = None


def _coerce_bars_dtypes(bars_raw: pl.DataFrame, report: DataQualityReport) -> pl.DataFrame | None:
    ts_dtype = bars_raw.schema.get("ts_utc")
    if not is_utc_ns_datetime(ts_dtype):
        report.add(
            "ts_not_utc_ns",
            "error",
            bars_raw.height,
            f"ts_utc must be Datetime('ns','UTC'), got {ts_dtype}",
        )
        return None
    if bars_raw.schema.get("entity_id") != pl.String:
        report.add(
            "bars_invalid_dtypes",
            "error",
            1,
            f"entity_id must be String, got {bars_raw.schema.get('entity_id')}",
        )
        return None
    dtype_problems: list[str] = []
    for col in ("open", "high", "low", "close", "volume"):
        problem = dtype_problem(bars_raw.schema, col, numeric=True)
        if problem is not None:
            dtype_problems.append(problem)
    if dtype_problems:
        report.add(
            "bars_invalid_dtypes",
            "error",
            len(dtype_problems),
            "bars numeric columns must have numeric dtypes: " + ", ".join(dtype_problems),
        )
        return None
    casts: list[pl.Expr] = [
        pl.col(c).cast(pl.Float64)
        for c in ("open", "high", "low", "close")
        if bars_raw.schema[c] != pl.Float64
    ]
    if casts:
        bars_raw = bars_raw.with_columns(casts)
    return bars_raw


def validate_bars_header(
    bars_raw: pl.DataFrame,
    *,
    entity_id: str,
    now_utc: dt.datetime | None,
    report: DataQualityReport,
) -> BarsHeaderResult:
    if not validate_input_frame(
        report,
        bars_raw,
        _BARS_REQUIRED,
        "bars",
        empty_code="empty_bars",
        empty_detail="bars frame is empty",
    ):
        return BarsHeaderResult(None, empty_bars_frame())
    coerced = _coerce_bars_dtypes(bars_raw, report)
    if coerced is None:
        return BarsHeaderResult(None, empty_bars_frame(with_meta=False))
    bars_raw = coerced
    entities = bars_raw.get_column("entity_id").unique().to_list()
    if any(e != entity_id for e in entities):
        report.add(
            "unexpected_entity",
            "error",
            len(entities),
            f"expected only entity_id={entity_id!r}, got {entities[:5]}",
            [str(e) for e in entities[:5]],
        )
    if now_utc is not None:
        now_ns = to_utc_ns(now_utc)
        future_mask = pl.col("ts_utc").dt.timestamp("ns") > now_ns
        filtered = bars_raw.filter(future_mask)
        n_future = filtered.height
        if n_future:
            report.add(
                "future_bar_timestamps",
                "error",
                n_future,
                "bar ts_utc is in the future relative to ingest time",
                [str(t) for t in filtered.get_column("ts_utc").head(5).to_list()],
            )
            bars_raw = bars_raw.filter(~future_mask)
            if bars_raw.height == 0:
                return BarsHeaderResult(None, empty_bars_frame())
            report.stats["rows_future_dropped"] = n_future
    return BarsHeaderResult(bars_raw)


def deduplicate_bars(bars_raw: pl.DataFrame, report: DataQualityReport) -> pl.DataFrame:
    n_before = bars_raw.height
    dup_mask = bars_raw.select(["entity_id", "ts_utc"]).is_duplicated()
    n_dup = n_before - bars_raw.select(["entity_id", "ts_utc"]).unique().height
    if n_dup > 0:
        dup_rows = bars_raw.filter(dup_mask)
        conflicting = (
            dup_rows.group_by(["entity_id", "ts_utc"])
            .agg(
                [
                    pl.col("open").n_unique().alias("n_open"),
                    pl.col("high").n_unique().alias("n_high"),
                    pl.col("low").n_unique().alias("n_low"),
                    pl.col("close").n_unique().alias("n_close"),
                    pl.col("volume").n_unique().alias("n_volume"),
                ]
            )
            .filter(
                (pl.col("n_open") > 1)
                | (pl.col("n_high") > 1)
                | (pl.col("n_low") > 1)
                | (pl.col("n_close") > 1)
                | (pl.col("n_volume") > 1)
            )
        )
        if conflicting.height > 0:
            report.add(
                "conflicting_duplicate_bars",
                "error",
                conflicting.height,
                "same (entity_id, ts_utc) has conflicting OHLCV values",
                [str(r["ts_utc"]) for r in conflicting.head(5).to_dicts()],
            )
        report.add("duplicate_bars_dropped", "warning", n_dup, "duplicate bar timestamps dropped")
    bars = bars_raw.sort(["entity_id", "ts_utc"]).unique(
        subset=["entity_id", "ts_utc"], keep="first", maintain_order=True
    )
    if bars.height != n_before - n_dup and n_dup > 0:
        report.add(
            "dedup_count_mismatch",
            "warning",
            abs(bars.height - (n_before - n_dup)),
            "unexpected dedup row count",
        )
    return bars


def schema_filter_bars(
    bars: pl.DataFrame, report: DataQualityReport
) -> tuple[pl.DataFrame, pl.DataFrame, bool]:
    """Validate OHLCV schema/envelope, volume dtype, and 5-minute grid alignment."""
    bars = bars.with_columns(
        pl.col("ts_utc").dt.convert_time_zone("America/New_York").dt.date().alias("session_date")
    )
    vol_dtype = bars.schema["volume"]
    if vol_dtype != pl.Int64:
        report.add(
            "volume_float_cast",
            "warning",
            bars.height,
            "volume coerced to int64 (non-finite/out-of-range values become null and are dropped)",
        )
        vol_expr = pl.col("volume")
        if vol_dtype.is_float():
            vol_expr = vol_expr.round(0)
        bars = bars.with_columns(vol_expr.cast(pl.Int64, strict=False).alias("volume"))
    clean = filter_schema_frame(
        bars,
        AdjustedIntradayBarSchema,
        report,
        threshold=0.05,
        warning_code="schema_invalid_bars_dropped",
        warning_prefix="bar rows violating schema/OHLC envelope dropped: ",
        error_code="excessive_schema_invalid_bars",
        error_detail="bar rows violated schema/OHLC invariants (>5% threshold)",
    )
    if clean.height == 0:
        report.add("no_valid_bars", "error", 1, "all bar rows failed validation")
        clean_keys = clean.select(["entity_id", "ts_utc"])
        quarantined = bars.join(clean_keys, on=["entity_id", "ts_utc"], how="anti")
        return (clean, quarantined, False)
    grid_ns = BAR_SECONDS * 1000000000
    misaligned = clean.filter(pl.col("ts_utc").dt.timestamp("ns") % grid_ns != 0)
    if misaligned.height > 0:
        report.add(
            "misaligned_bar_timestamps",
            "warning",
            misaligned.height,
            "bars not aligned to 5-minute boundaries dropped",
            [str(t) for t in misaligned.get_column("ts_utc").head(5).to_list()],
        )
    clean = clean.join(
        misaligned.select(["entity_id", "ts_utc"]).with_columns(pl.lit(True).alias("_misaligned")),
        on=["entity_id", "ts_utc"],
        how="anti",
    )
    return (clean, bars, True)


def restrict_to_regular_sessions(
    clean: pl.DataFrame, sessions: list[SessionInfo], report: DataQualityReport
) -> tuple[pl.DataFrame, bool]:
    session_map: dict[dt.date, SessionInfo] = {s.session_date: s for s in sessions}
    dates = clean.get_column("session_date").unique().to_list()
    non_session_dates = [d for d in dates if d not in session_map]
    if non_session_dates:
        n_rows = clean.filter(pl.col("session_date").is_in(non_session_dates)).height
        report.add(
            "non_session_bars_dropped",
            "warning",
            n_rows,
            "bars on dates that are not XNYS sessions dropped",
            [str(d) for d in sorted(non_session_dates)[:5]],
        )
        clean = clean.filter(pl.col("session_date").is_in(list(session_map.keys())))
    open_expr = pl.col("session_date").replace_strict(
        {s.session_date: s.open_utc_ns for s in sessions}, return_dtype=pl.Int64
    )
    close_expr = pl.col("session_date").replace_strict(
        {s.session_date: s.close_utc_ns for s in sessions}, return_dtype=pl.Int64
    )
    ts_ns = pl.col("ts_utc").dt.timestamp("ns")
    in_window = (ts_ns >= open_expr) & (ts_ns < close_expr)
    outside_count = clean.filter(~in_window).height
    if outside_count > 0:
        outside_dates = (
            clean.filter(~in_window).get_column("session_date").unique().sort().to_list()
        )
        report.add(
            "extended_hours_bars_dropped",
            "warning",
            outside_count,
            "bars outside regular XNYS session window (pre/post-market) dropped",
            [str(d) for d in outside_dates[:5]],
        )
    clean = clean.filter(in_window)
    if clean.height == 0:
        report.add("no_regular_session_bars", "error", 1, "no bars remain in regular sessions")
        return (clean, False)
    half_map = {s.session_date: s.is_half_day for s in sessions}
    clean = clean.with_columns(
        pl.col("session_date")
        .replace_strict(half_map, return_dtype=pl.Boolean)
        .alias("is_half_day")
    )
    clean = clean.with_columns(
        ((pl.col("ts_utc").dt.timestamp("ns") - open_expr) // (BAR_SECONDS * 1000000000))
        .cast(pl.Int64)
        .alias("bar_index")
    )
    return (clean.sort(["entity_id", "ts_utc"]), True)
