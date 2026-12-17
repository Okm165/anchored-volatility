"""CBOE volatility-surface validation, calendar alignment and anomaly checks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from vol_data.quality.report import (
    DataQualityReport,
    dtype_problem,
    filter_schema_frame,
    validate_input_frame,
)
from vol_data.schemas import CboeVolSurfaceSchema

if TYPE_CHECKING:
    import datetime as dt

    from vol_data.calendar import SessionInfo

_CBOE_COLUMNS = ("session_date", "vix_close", "vix3m_close", "vvix_close", "skew_close")
_CBOE_NUMERIC = _CBOE_COLUMNS[1:]


def validate_cboe_input(cboe_raw: pl.DataFrame, report: DataQualityReport) -> pl.DataFrame | None:
    if not validate_input_frame(
        report,
        cboe_raw,
        set(_CBOE_COLUMNS),
        "cboe",
        empty_code="empty_cboe",
        empty_detail="cboe frame is empty",
    ):
        return None
    dtype_problems: list[str] = []
    if cboe_raw.schema.get("session_date") != pl.Date:
        dtype_problems.append(f"session_date={cboe_raw.schema.get('session_date')}")
    for col in _CBOE_NUMERIC:
        problem = dtype_problem(cboe_raw.schema, col, numeric=True, allow_null=True)
        if problem is not None:
            dtype_problems.append(problem)
    if dtype_problems:
        report.add(
            "cboe_invalid_dtypes",
            "error",
            len(dtype_problems),
            "CBOE columns have invalid dtypes: " + ", ".join(dtype_problems),
        )
        return None
    df = cboe_raw.select(_CBOE_COLUMNS)
    casts = [pl.col(c).cast(pl.Float64) for c in _CBOE_NUMERIC if cboe_raw.schema[c] != pl.Float64]
    if casts:
        df = df.with_columns(casts)
    n_dup = int(df.select("session_date").is_duplicated().sum())
    if n_dup:
        dup_rows = df.filter(pl.col("session_date").is_duplicated())
        conflicting = (
            dup_rows.group_by("session_date")
            .agg([(pl.col(c).n_unique() > 1).alias(f"n_{c}") for c in _CBOE_NUMERIC])
            .filter(pl.any_horizontal([pl.col(f"n_{c}") for c in _CBOE_NUMERIC]))
        )
        if conflicting.height:
            report.add(
                "conflicting_duplicate_cboe_dates",
                "error",
                conflicting.height,
                "duplicate CBOE session_date rows have conflicting index values",
                [str(r["session_date"]) for r in conflicting.head(5).to_dicts()],
            )
        report.add("duplicate_cboe_dates_dropped", "warning", n_dup, "duplicate CBOE dates dropped")
    return df.sort("session_date").unique(
        subset=["session_date"], keep="first", maintain_order=True
    )


def align_cboe_to_calendar(
    df: pl.DataFrame, cal_dates: list[dt.date], report: DataQualityReport
) -> pl.DataFrame | None:
    if not cal_dates:
        report.add("empty_calendar", "error", 1, "no XNYS sessions for CBOE alignment")
        return None
    cal_min, cal_max = (min(cal_dates), max(cal_dates))
    before = df.filter(pl.col("session_date") < cal_min).height
    after = df.filter(pl.col("session_date") > cal_max).height
    if before or after:
        report.add(
            "cboe_outside_calendar_range_dropped",
            "info",
            before + after,
            f"dropped {before} rows before {cal_min} and {after} rows after {cal_max}",
        )
    df = df.filter((pl.col("session_date") >= cal_min) & (pl.col("session_date") <= cal_max))
    cal_set = set(cal_dates)
    non_sessions = sorted(set(df.get_column("session_date").to_list()) - cal_set)
    if non_sessions:
        n_rows = df.filter(pl.col("session_date").is_in(non_sessions)).height
        report.add(
            "cboe_non_session_dates_dropped",
            "warning",
            n_rows,
            "CBOE rows on non-XNYS dates dropped",
            [str(d) for d in non_sessions[:5]],
        )
        df = df.filter(~pl.col("session_date").is_in(non_sessions))
    return df


def audit_cboe_missing_sessions(
    clean: pl.DataFrame, cal_dates: list[dt.date], report: DataQualityReport
) -> None:
    if clean.height == 0:
        return
    present = set(clean.get_column("session_date").to_list())
    # Panel row t consumes CBOE at t-1, so every session except the final panel
    # row's own date requires a surface row.  Missing head/tail coverage must be
    # flagged just like interior gaps (never silently hidden by min/max bounds).
    required = cal_dates[:-1] if len(cal_dates) > 1 else []
    missing = [d for d in required if d not in present]
    report.stats["required_session_count"] = len(required)
    report.stats["missing_session_count"] = len(missing)
    report.stats["n_sessions_covered"] = len(present)
    if missing:
        report.add(
            "cboe_missing_sessions",
            "warning",
            len(missing),
            (
                "XNYS sessions missing from CBOE surface "
                "(not forward-filled; rows using t-1 will "
                "be invalid)"
            ),
            [str(d) for d in missing[:5]],
        )
        if required and len(missing) / len(required) > 0.2:
            report.add(
                "excessive_missing_cboe_sessions",
                "error",
                len(missing),
                (
                    f"{len(missing)}/{len(required)} ({len(missing) / len(required):.1%}) "
                    f"XNYS sessions have no CBOE surface row "
                    f"(>20% threshold)"
                ),
            )


def longest_flat_run(values: np.ndarray) -> int:
    if values.size == 0:
        return 0
    longest = 1
    run = 1
    for k in range(1, values.size):
        if values[k] == values[k - 1]:
            run += 1
            longest = max(longest, run)
        else:
            run = 1
    return longest


def audit_cboe_outliers(clean: pl.DataFrame, report: DataQualityReport) -> None:
    if clean.height == 0:
        return
    hi = clean.filter((pl.col("vix_close") > 100.0) | (pl.col("vix3m_close") > 100.0))
    if hi.height:
        report.add(
            "cboe_extreme_levels",
            "warning",
            hi.height,
            "VIX/VIX3M > 100 detected",
            [str(d) for d in hi.get_column("session_date").head(5).to_list()],
        )
    bad_ratio = clean.filter(
        (pl.col("vix_close") / pl.col("vix3m_close") < 0.4)
        | (pl.col("vix_close") / pl.col("vix3m_close") > 2.5)
    )
    if bad_ratio.height:
        report.add(
            "cboe_extreme_term_slope",
            "warning",
            bad_ratio.height,
            "VIX/VIX3M ratio outside [0.4, 2.5]",
            [str(d) for d in bad_ratio.get_column("session_date").head(5).to_list()],
        )
    n_null_vvix = clean.filter(pl.col("vvix_close").is_null()).height
    n_null_skew = clean.filter(pl.col("skew_close").is_null()).height
    if n_null_vvix or n_null_skew:
        report.add(
            "cboe_optional_nulls",
            "info",
            n_null_vvix + n_null_skew,
            f"null optional fields: vvix={n_null_vvix}, skew={n_null_skew}",
        )
    vix_sorted = clean.sort("session_date").get_column("vix_close").to_numpy().astype(float)
    if vix_sorted.size > 1:
        longest = longest_flat_run(vix_sorted)
        report.stats["max_consecutive_flat_vix"] = longest
        if longest >= 5 or float(np.std(vix_sorted)) < 1e-12:
            report.add(
                "cboe_flat_series",
                "warning",
                1,
                (
                    "VIX closes repeat for >=5 consecutive "
                    "sessions or are constant (possible stale/forward-filled "
                    "data)"
                ),
            )


def audit_cboe(
    cboe_raw: pl.DataFrame, sessions: list[SessionInfo]
) -> tuple[pl.DataFrame, DataQualityReport]:
    """Validate CBOE daily volatility indices and align them to XNYS sessions."""
    report = DataQualityReport("cboe")
    df = validate_cboe_input(cboe_raw, report)
    if df is None:
        return (CboeVolSurfaceSchema.create_empty(), report)
    clean = filter_schema_frame(
        df,
        CboeVolSurfaceSchema,
        report,
        threshold=0.2,
        warning_code="schema_invalid_cboe_dropped",
        warning_prefix="CBOE rows violating schema dropped: ",
        error_code="excessive_schema_invalid_cboe",
        error_detail="CBOE rows violated schema invariants (>20% threshold)",
    )
    if clean.height == 0:
        report.add(
            "no_valid_cboe_rows",
            "error",
            1,
            "all CBOE rows failed schema validation; VIX/VIX3M lag features cannot be built",
        )
        return (clean, report)
    cal_dates = [s.session_date for s in sessions]
    aligned = align_cboe_to_calendar(clean, cal_dates, report)
    if aligned is None:
        return (clean, report)
    clean = aligned
    if clean.height == 0:
        report.add(
            "no_valid_cboe_after_alignment",
            "error",
            1,
            "no CBOE rows remain after alignment to the XNYS session calendar",
        )
        return (clean, report)
    audit_cboe_missing_sessions(clean, cal_dates, report)
    audit_cboe_outliers(clean, report)
    report.stats["null_vix_close"] = clean.filter(pl.col("vix_close").is_null()).height
    report.stats["null_vix3m_close"] = clean.filter(pl.col("vix3m_close").is_null()).height
    report.stats["rows_out"] = clean.height
    return (clean, report)
