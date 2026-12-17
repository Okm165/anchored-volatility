"""Independent silver-CBOE cross-check for strictly lagged volatility features."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import polars as pl
from vol_core.audit import emit, issue
from vol_core.validation import missing_columns
from vol_core.values import coerce_date, coerce_finite_float

from vol_eval.audits.common import approx_equal

if TYPE_CHECKING:
    import datetime as dt

    from vol_core.audit import AuditIssue

_REQUIRED_CBOE_COLUMNS = {"session_date", "vix_close", "vix3m_close", "vvix_close", "skew_close"}
_NUMERIC_CBOE = ("vix_close", "vix3m_close", "vvix_close", "skew_close")

type _CboeExpectation = tuple[float, float, float | None, float | None]


def _validate_cboe_frame(cboe: pl.DataFrame) -> list[AuditIssue]:
    missing = missing_columns(cboe.columns, _REQUIRED_CBOE_COLUMNS)
    if missing:
        return [
            issue(
                "raw_cboe_missing_columns",
                "error",
                len(missing),
                f"raw CBOE frame passed to panel audit is missing columns: {missing}",
            )
        ]
    bad: list[str] = []
    if cboe.schema.get("session_date") != pl.Date:
        bad.append(f"session_date={cboe.schema.get('session_date')}")
    for col in _NUMERIC_CBOE:
        dtype = cboe.schema.get(col)
        if not (isinstance(dtype, pl.DataType) and dtype.is_numeric()):
            bad.append(f"{col}={dtype}")
    if bad:
        return [
            issue(
                "raw_cboe_schema_mismatch",
                "error",
                len(bad),
                "raw CBOE frame passed to panel audit has unexpected dtypes: " + ", ".join(bad),
            )
        ]
    return []


def _expectation_map(cboe: pl.DataFrame) -> tuple[dict[dt.date, _CboeExpectation], int]:
    cboe_map: dict[dt.date, _CboeExpectation] = {}
    invalid_rows = 0
    for row in cboe.iter_rows(named=True):
        cd = coerce_date(row.get("session_date"))
        vix = coerce_finite_float(row.get("vix_close"))
        vix3m = coerce_finite_float(row.get("vix3m_close"))
        if cd is None or vix is None or vix3m is None:
            invalid_rows += 1
            continue
        cboe_map[cd] = (
            vix,
            vix3m,
            coerce_finite_float(row.get("vvix_close")),
            coerce_finite_float(row.get("skew_close")),
        )
    return cboe_map, invalid_rows


def _lag_matches(
    expected: _CboeExpectation | None,
    got: tuple[object, object, object, object, object],
) -> tuple[bool, bool]:
    got_vix, got_vix3m, got_vvix, got_skew, got_ln_vvix = got
    if expected is None:
        return (
            got_vix is None and got_vix3m is None,
            got_vvix is None and got_skew is None and got_ln_vvix is None,
        )
    expected_vix, expected_vix3m, expected_vvix, expected_skew = expected
    ok_core = (
        got_vix is not None
        and got_vix3m is not None
        and approx_equal(got_vix, expected_vix, rel_tol=1e-12, abs_tol=1e-12)
        and approx_equal(got_vix3m, expected_vix3m, rel_tol=1e-12, abs_tol=1e-12)
    )
    exp_ln_vvix = (
        math.log(expected_vvix) if expected_vvix is not None and expected_vvix > 0.0 else None
    )
    ok_detail = (
        approx_equal(got_vvix, expected_vvix, rel_tol=1e-12, abs_tol=1e-12)
        and approx_equal(got_skew, expected_skew, rel_tol=1e-12, abs_tol=1e-12)
        and approx_equal(got_ln_vvix, exp_ln_vvix, rel_tol=1e-12, abs_tol=1e-12)
    )
    return ok_core, ok_detail


def audit_cboe_lag_alignment(
    panel: pl.DataFrame, dates_list: list[dt.date | None], cboe: pl.DataFrame | None
) -> list[AuditIssue]:
    if cboe is None or cboe.height == 0:
        return []
    frame_issues = _validate_cboe_frame(cboe)
    if frame_issues:
        return frame_issues
    issues: list[AuditIssue] = []
    cboe_map, invalid_rows = _expectation_map(cboe)
    emit(
        issues,
        "raw_cboe_invalid_values",
        invalid_rows,
        "raw CBOE rows contain invalid date/null/non-finite required values",
    )
    cols = [
        panel.get_column(name).to_list()
        for name in ("vix_lag1", "vix3m_lag1", "vvix_lag1", "skew_lag1", "ln_vvix_lag1")
    ]
    lag_mismatch = 0
    detail_mismatch = 0
    lag_examples: list[str] = []
    detail_examples: list[str] = []
    for i, d in enumerate(dates_list):
        if d is None:
            continue
        prev_date = dates_list[i - 1] if i > 0 else None
        expected = cboe_map.get(prev_date) if prev_date is not None else None
        got_vix, got_vix3m, got_vvix, got_skew, got_ln_vvix = (col[i] for col in cols)
        ok_core, ok_detail = _lag_matches(
            expected, (got_vix, got_vix3m, got_vvix, got_skew, got_ln_vvix)
        )
        if not ok_core:
            lag_mismatch += 1
            if len(lag_examples) < 5:
                lag_examples.append(
                    f"{d}: got ({got_vix}, {got_vix3m}) expected "
                    f"{(None if expected is None else expected[:2])}"
                )
        if not ok_detail:
            detail_mismatch += 1
            if len(detail_examples) < 5:
                detail_examples.append(
                    f"{d}: got (vvix={got_vvix}, skew={got_skew}, ln_vvix={got_ln_vvix})"
                )
    emit(
        issues,
        "cboe_lag_not_t_minus_one",
        lag_mismatch,
        "panel CBOE lag features do not equal previous XNYS session close",
        examples=lag_examples,
    )
    emit(
        issues,
        "cboe_detail_lag_mismatch",
        detail_mismatch,
        "panel vvix/skew/ln_vvix lag features do not equal previous XNYS close",
        examples=detail_examples,
    )
    return issues
