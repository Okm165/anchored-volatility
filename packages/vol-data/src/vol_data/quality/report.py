"""Typed pre-model data quality reports and schema validation helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeGuard

import polars as pl
from vol_core.audit import AuditReport, Severity
from vol_core.validation import missing_columns

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping


class DataQualityError(RuntimeError):
    """Raised when a blocking pre-model-data anomaly is detected."""


def schema_fail_counts(result: Any) -> dict[str, int]:
    """Best-effort extraction of Dataframely failure counts for report details."""
    try:
        counts = result.failure.counts()
        return {str(k): int(v) for k, v in dict(counts).items()}
    except Exception:
        return {}


class DataQualityReport(AuditReport):
    """Pre-model stage report: omits zero-count findings unless informational."""

    def _keep_issue(self, severity: Severity, count: int) -> bool:
        return count > 0 or severity == "info"

    def assert_ok(self) -> None:
        if self.has_errors:
            details = "; ".join(f"{i.code}: {i.detail}" for i in self.errors)
            raise DataQualityError(f"{self.stage} quality gate failed: {details}")


def is_utc_ns_datetime(dtype: object) -> TypeGuard[pl.Datetime]:
    return isinstance(dtype, pl.Datetime) and dtype.time_zone == "UTC" and (dtype.time_unit == "ns")


def dtype_problem(
    schema: Mapping[str, pl.DataType],
    column: str,
    *,
    allowed: tuple[object, ...] | None = None,
    numeric: bool = False,
    allow_null: bool = False,
) -> str | None:
    """Return a descriptive dtype mismatch string for one column, or None."""
    dtype = schema.get(column)
    if dtype is None:
        return f"{column}=<missing>"
    if allow_null and dtype == pl.Null:
        return None
    if allowed is not None:
        return None if dtype in allowed else f"{column}={dtype}"
    if numeric and not dtype.is_numeric():
        return f"{column}={dtype}"
    return None


def report_missing_columns(
    report: DataQualityReport,
    columns: Iterable[str],
    required: set[str],
    label: str,
) -> bool:
    """Record missing required columns and return True when the frame is incomplete."""
    missing = missing_columns(columns, required)
    if not missing:
        return False
    report.add("missing_columns", "error", len(missing), f"{label} missing columns: {missing}")
    return True


def validate_input_frame(
    report: DataQualityReport,
    frame: pl.DataFrame,
    required: set[str],
    label: str,
    *,
    empty_code: str,
    empty_detail: str,
    empty_severity: Severity = "error",
) -> bool:
    """Validate required columns and non-emptiness, recording ``rows_in``."""
    if report_missing_columns(report, frame.columns, required, label):
        return False
    report.stats["rows_in"] = frame.height
    if frame.height == 0:
        report.add(empty_code, empty_severity, 1, empty_detail)
        return False
    return True


def filter_schema_frame(
    frame: pl.DataFrame,
    schema: Any,
    report: DataQualityReport,
    *,
    threshold: float,
    warning_code: str,
    warning_prefix: str,
    error_code: str,
    error_detail: str,
) -> pl.DataFrame:
    """Apply a Dataframely schema, reporting dropped rows and blocking above threshold."""
    result = schema.filter(frame)
    clean = result.result
    n_invalid = frame.height - clean.height
    if n_invalid > 0:
        report.add(
            warning_code, "warning", n_invalid, f"{warning_prefix}{schema_fail_counts(result)}"
        )
        if frame.height > 0 and n_invalid / frame.height > threshold:
            report.add(
                error_code,
                "error",
                n_invalid,
                f"{n_invalid}/{frame.height} ({n_invalid / frame.height:.1%}) {error_detail}",
            )
    return clean
