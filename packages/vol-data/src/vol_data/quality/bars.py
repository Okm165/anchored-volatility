"""5-minute bar validation, session alignment and anomaly gates."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from vol_core.values import coerce_date

from vol_data.quality.bars_clean import (
    deduplicate_bars,
    empty_bars_frame,
    restrict_to_regular_sessions,
    schema_filter_bars,
    validate_bars_header,
)
from vol_data.quality.report import DataQualityReport

if TYPE_CHECKING:
    import datetime as dt

    from vol_data.calendar import SessionInfo


def session_counts(clean: pl.DataFrame, sessions: list[SessionInfo]) -> pl.DataFrame:
    counts = clean.group_by("session_date").agg(
        [
            pl.len().alias("n_bars"),
            pl.col("bar_index").n_unique().alias("n_unique_idx"),
            pl.col("bar_index").min().alias("min_idx"),
            pl.col("bar_index").max().alias("max_idx"),
            pl.col("volume").sum().alias("daily_volume"),
        ]
    )
    expected_map = {s.session_date: s.expected_bars for s in sessions}
    return counts.with_columns(
        pl.col("session_date")
        .replace_strict(expected_map, return_dtype=pl.Int64)
        .alias("expected_bars")
    )


def audit_session_completeness(
    clean: pl.DataFrame, sessions: list[SessionInfo], report: DataQualityReport
) -> tuple[pl.DataFrame, pl.DataFrame]:
    counts = session_counts(clean, sessions)
    incomplete = counts.filter(
        (pl.col("n_bars") != pl.col("expected_bars"))
        | (pl.col("n_unique_idx") != pl.col("expected_bars"))
        | (pl.col("min_idx") != 0)
        | (pl.col("max_idx") != pl.col("expected_bars") - 1)
    )
    if incomplete.height > 0:
        report.add(
            "incomplete_sessions",
            "warning",
            incomplete.height,
            (
                "sessions with missing/extra/off-grid bars "
                "(excluded from targets & memory updates "
                "by panel builder)"
            ),
            [
                f"{r['session_date']}: {r['n_bars']}/{r['expected_bars']}"
                for r in incomplete.sort("session_date").head(5).to_dicts()
            ],
        )
    report.stats["n_sessions_with_bars"] = counts.height
    report.stats["n_complete_sessions"] = counts.height - incomplete.height
    report.stats["n_incomplete_sessions"] = incomplete.height
    half_dates = {s.session_date for s in sessions if s.is_half_day}
    report.stats["n_half_days"] = counts.filter(
        pl.col("session_date").is_in(list(half_dates))
    ).height
    _audit_missing_and_incomplete(counts, incomplete, sessions, report)
    return (counts, incomplete)


def _audit_missing_and_incomplete(
    counts: pl.DataFrame,
    incomplete: pl.DataFrame,
    sessions: list[SessionInfo],
    report: DataQualityReport,
) -> None:
    if counts.height > 0:
        bar_min_date = coerce_date(counts.get_column("session_date").min())
        bar_max_date = coerce_date(counts.get_column("session_date").max())
        cal_dates = (
            [s.session_date for s in sessions if bar_min_date <= s.session_date <= bar_max_date]
            if bar_min_date is not None and bar_max_date is not None
            else []
        )
        present = set(counts.get_column("session_date").to_list())
        missing_dates = [d for d in cal_dates if d not in present]
        if missing_dates:
            report.add(
                "missing_session_bars",
                "warning",
                len(missing_dates),
                "XNYS sessions inside the data range have zero bars",
                [str(d) for d in missing_dates[:5]],
            )
            report.stats["n_sessions_zero_bars"] = len(missing_dates)
            if cal_dates and len(missing_dates) / len(cal_dates) > 0.2:
                report.add(
                    "excessive_missing_sessions",
                    "error",
                    len(missing_dates),
                    (
                        f"{len(missing_dates)}/{len(cal_dates)} "
                        f"({len(missing_dates) / len(cal_dates):.1%}) "
                        f"XNYS sessions have zero bars"
                    ),
                )
    if counts.height > 0 and incomplete.height == counts.height:
        report.add(
            "no_complete_sessions",
            "error",
            counts.height,
            "all sessions with bars are incomplete or off-grid; no valid target/memory day exists",
        )
    elif counts.height > 0 and incomplete.height / counts.height > 0.2:
        report.add(
            "excessive_incomplete_sessions",
            "error",
            incomplete.height,
            (
                f"{incomplete.height}/{counts.height} ({incomplete.height / counts.height:.1%}) "
                f"sessions with bars are incomplete or off-grid "
                f"(>20% threshold)"
            ),
        )


def audit_volume_parity(
    counts: pl.DataFrame,
    incomplete: pl.DataFrame,
    *,
    min_median_daily_volume: float,
    report: DataQualityReport,
) -> pl.DataFrame:
    complete = counts.join(
        incomplete.select("session_date").with_columns(pl.lit(True).alias("_inc")),
        on="session_date",
        how="anti",
    )
    vol_series = complete.get_column("daily_volume").to_numpy().astype(float)
    if vol_series.size > 0:
        median_vol = float(np.median(vol_series))
        report.stats["median_complete_session_volume"] = median_vol
        report.stats["min_complete_session_volume"] = float(np.min(vol_series))
        if median_vol < min_median_daily_volume:
            report.add(
                "volume_parity_suspected_iex",
                "error",
                int(np.sum(vol_series < min_median_daily_volume)),
                (
                    f"median complete-session volume {median_vol:,.0f} "
                    f"< {min_median_daily_volume:,.0f}; likely "
                    f"accidental IEX feed fallback instead "
                    f"of consolidated SIP"
                ),
            )
    return complete


def audit_overnight_gaps(
    clean: pl.DataFrame,
    complete: pl.DataFrame,
    *,
    warning_threshold: float,
    error_threshold: float,
    report: DataQualityReport,
) -> None:
    if complete.height == 0:
        return
    session_prices = (
        clean.sort(["session_date", "bar_index"])
        .group_by("session_date", maintain_order=True)
        .agg(
            [pl.col("open").first().alias("first_open"), pl.col("close").last().alias("last_close")]
        )
        .join(complete.select("session_date"), on="session_date", how="semi")
        .sort("session_date")
    )
    if session_prices.height <= 1:
        return
    first_open = session_prices.get_column("first_open").to_numpy().astype(float)
    last_close = session_prices.get_column("last_close").to_numpy().astype(float)
    dates_p = session_prices.get_column("session_date").to_list()
    gaps = np.abs(np.log(first_open[1:] / last_close[:-1]))
    report.stats["max_abs_overnight_log_gap"] = float(np.max(gaps))
    report.stats["p99_abs_overnight_log_gap"] = float(np.quantile(gaps, 0.99))
    warn_hits = np.flatnonzero(gaps > warning_threshold)
    fatal_hits = np.flatnonzero(gaps > error_threshold)
    if warn_hits.size:
        examples = [f"{dates_p[i + 1]}: {gaps[i]:.3f}" for i in warn_hits[:5].tolist()]
        report.add(
            "suspected_unadjusted_split",
            "error" if fatal_hits.size else "warning",
            warn_hits.size,
            (
                f"large overnight price gap between complete "
                f"sessions (max {float(np.max(gaps)):.3f}) "
                f"— check multiplicative adjustment or split-adjusted "
                f"data"
            ),
            examples,
        )


def audit_extreme_returns(
    clean: pl.DataFrame, *, threshold: float, report: DataQualityReport
) -> None:
    extreme_count = 0
    extreme_examples: list[str] = []
    for (_, _), grp in clean.sort(["session_date", "bar_index"]).group_by(
        ["entity_id", "session_date"], maintain_order=True
    ):
        opens = grp.get_column("open").to_numpy()
        closes = grp.get_column("close").to_numpy()
        if len(closes) == 0:
            continue
        prices = np.concatenate([[opens[0]], closes])
        if np.any(prices <= 0):
            continue
        rets = np.abs(np.diff(np.log(prices)))
        hit = rets > threshold
        if np.any(hit):
            extreme_count += int(np.sum(hit))
            if len(extreme_examples) < 5:
                d = grp.get_column("session_date")[0]
                idx = int(np.argmax(rets))
                extreme_examples.append(f"{d}: max 5m |logret|={rets[idx]:.4f}")
    if extreme_count > 0:
        report.add(
            "extreme_5m_returns",
            "warning",
            extreme_count,
            f"5m |log return| > {threshold:.0%} detected (verify data integrity, not dropped)",
            extreme_examples,
        )


def audit_bars(
    bars_raw: pl.DataFrame,
    sessions: list[SessionInfo],
    *,
    entity_id: str = "VTI",
    min_median_daily_volume: float = 5000000.0,
    extreme_5m_return_threshold: float = 0.2,
    now_utc: dt.datetime | None = None,
    overnight_gap_warning_threshold: float = 0.25,
    overnight_gap_error_threshold: float = 0.5,
) -> tuple[pl.DataFrame, DataQualityReport, pl.DataFrame]:
    """Validate raw 5m bars and return silver-aligned regular-session bars.

    Returns ``(clean_bars, report, quarantined_rows)``.  ``clean_bars`` contains
    only rows inside XNYS regular sessions (09:30 to 16:00 ET or 13:00 ET half-day
    close), aligned on 5-minute boundaries, with a valid OHLC envelope, sorted by
    ``(entity_id, ts_utc)``.  Incomplete sessions are retained for inspection but
    marked in the report and detected by the gold panel builder (which refuses to
    compute a target or update memory from an incomplete session).
    """
    report = DataQualityReport("bars")
    raw_original = bars_raw
    header = validate_bars_header(bars_raw, entity_id=entity_id, now_utc=now_utc, report=report)
    if header.frame is None:
        return (
            header.early_clean if header.early_clean is not None else empty_bars_frame(),
            report,
            raw_original,
        )
    bars = deduplicate_bars(header.frame, report)
    clean, bars_after_schema, schema_ok = schema_filter_bars(bars, report)
    if not schema_ok:
        return (clean, report, bars_after_schema)
    clean, window_ok = restrict_to_regular_sessions(clean, sessions, report)
    if not window_ok:
        return (clean, report, raw_original)
    counts, incomplete = audit_session_completeness(clean, sessions, report)
    complete = audit_volume_parity(
        counts, incomplete, min_median_daily_volume=min_median_daily_volume, report=report
    )
    audit_overnight_gaps(
        clean,
        complete,
        warning_threshold=overnight_gap_warning_threshold,
        error_threshold=overnight_gap_error_threshold,
        report=report,
    )
    n_zero_range = clean.filter(pl.col("high") == pl.col("low")).height
    if n_zero_range:
        report.add("zero_range_bars", "warning", n_zero_range, "bars with high == low")
    n_zero_vol = clean.filter(pl.col("volume") == 0).height
    if n_zero_vol > 0:
        report.add("zero_volume_bars", "warning", n_zero_vol, "bars with zero volume")
    audit_extreme_returns(clean, threshold=extreme_5m_return_threshold, report=report)
    report.stats["rows_out"] = clean.height
    report.stats["date_min"] = str(clean.get_column("session_date").min())
    report.stats["date_max"] = str(clean.get_column("session_date").max())
    clean_keys = clean.select(["entity_id", "ts_utc"])
    quarantined = raw_original.join(clean_keys, on=["entity_id", "ts_utc"], how="anti")
    return (clean, report, quarantined)
