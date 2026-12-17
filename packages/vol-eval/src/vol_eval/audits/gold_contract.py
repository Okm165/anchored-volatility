"""Gold-panel structural contract checks: schema, nulls, index and quiet-day flags."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from vol_core.audit import add_issue, emit, issue
from vol_core.validation import missing_columns
from vol_features.panel_schema import PANEL_FINITE_FLOAT_COLUMNS as REQUIRED_FINITE_FLOAT_COLUMNS
from vol_features.panel_schema import PANEL_NON_NULL_COLUMNS as REQUIRED_NON_NULL_COLUMNS
from vol_features.panel_schema import PANEL_SCHEMA

if TYPE_CHECKING:
    from vol_core.audit import AuditIssue


def audit_panel_header(panel: pl.DataFrame) -> list[AuditIssue] | None:
    """Return blocking structural issues (empty/missing/dtype), or None when valid."""
    if panel.height == 0:
        return [issue("empty_panel", "error", 1, "gold panel is empty")]
    missing_cols = missing_columns(panel.columns, PANEL_SCHEMA)
    if missing_cols:
        return [
            issue(
                "missing_panel_columns",
                "error",
                len(missing_cols),
                f"gold panel is missing required columns: {missing_cols}",
            )
        ]
    bad_dtypes = [
        f"{col}: {panel.schema.get(col)} != {expected}"
        for col, expected in PANEL_SCHEMA.items()
        if panel.schema.get(col) != expected
    ]
    if bad_dtypes:
        return [
            issue(
                "panel_schema_dtype_mismatch",
                "error",
                len(bad_dtypes),
                "gold panel columns have unexpected dtypes: " + "; ".join(bad_dtypes[:5]),
            )
        ]
    return None


def _audit_required_nulls(panel: pl.DataFrame) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    null_counts = panel.select(
        [pl.col(c).null_count().alias(c) for c in REQUIRED_NON_NULL_COLUMNS if c in panel.columns]
    ).to_dicts()[0]
    for col, count in sorted(null_counts.items()):
        if int(count) > 0:
            add_issue(
                issues,
                f"panel_required_null_{col}",
                f"required gold panel column {col!r} contains {int(count)} null value(s)",
                count=int(count),
            )
    return issues


def _nonfinite_columns(panel: pl.DataFrame, columns: tuple[str, ...]) -> list[str]:
    out: list[str] = []
    for col in columns:
        if col in panel.columns:
            cnt = panel.filter(pl.col(col).is_not_null() & ~pl.col(col).is_finite()).height
            if cnt:
                out.append(f"{col}={cnt}")
    return out


def _audit_nonfinite_values(panel: pl.DataFrame) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    required_nonfinite = _nonfinite_columns(panel, REQUIRED_FINITE_FLOAT_COLUMNS)
    if required_nonfinite:
        add_issue(
            issues,
            "panel_nonfinite_required_values",
            "required numeric gold panel columns contain non-finite values: "
            + ", ".join(required_nonfinite),
            count=len(required_nonfinite),
        )
    float_columns = tuple(col for col, dtype in PANEL_SCHEMA.items() if dtype == pl.Float64)
    any_nonfinite = _nonfinite_columns(panel, float_columns)
    if any_nonfinite:
        add_issue(
            issues,
            "panel_nonfinite_values",
            "gold panel float columns contain non-null non-finite values: "
            + ", ".join(any_nonfinite),
            count=len(any_nonfinite),
        )
    return issues


def audit_panel_nulls_and_finites(panel: pl.DataFrame) -> list[AuditIssue]:
    return [*_audit_required_nulls(panel), *_audit_nonfinite_values(panel)]


def audit_panel_index(panel: pl.DataFrame) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    dup = int(panel.select("session_date").is_duplicated().sum())
    emit(issues, "duplicate_sessions", dup, "duplicate session_date rows in panel")
    if not panel.get_column("session_date").is_sorted():
        add_issue(
            issues, "sessions_not_sorted", "gold panel session_date is not sorted chronologically"
        )
    return issues


def audit_quiet_day_and_has_news(panel: pl.DataFrame) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    emit(
        issues,
        "quiet_day_feature_inconsistency",
        panel.filter(
            (pl.col("has_news") == 0.0)
            & (
                (pl.col("n_news_bucket") != 0)
                | (pl.col("news_texts").list.len() != 0)
            )
        ).height,
        "has_news=0 row has nonzero session article bucket or non-empty text sample",
    )
    n_null = panel.filter(pl.col("has_news").is_null()).height
    emit(issues, "has_news_null", n_null, "has_news contains null values")
    has_news_all = panel.get_column("has_news").drop_nulls().to_numpy().astype(float)
    bad_binary = int(np.sum(~np.isin(has_news_all, [0.0, 1.0]))) if has_news_all.size else 0
    emit(issues, "has_news_not_binary", bad_binary, "has_news not in {0,1}")
    if "n_news_bucket" in panel.columns and panel.height > 0:
        emit(
            issues,
            "has_news_bucket_mismatch",
            panel.filter(
                pl.col("n_news_bucket").is_null()
                | pl.col("has_news").is_null()
                | ((pl.col("n_news_bucket") > 0).cast(pl.Float64) != pl.col("has_news"))
            ).height,
            "has_news does not equal (n_news_bucket > 0)",
        )
    return issues
