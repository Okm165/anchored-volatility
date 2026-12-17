"""Gold-panel session audits: decision clock, XNYS calendar alignment and outcome geometry."""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any, cast

import polars as pl
from vol_core.audit import emit, issue
from vol_core.values import coerce_int, coerce_utc_datetime, to_utc_ns
from vol_data.calendar import decision_cutoff_utc, session_schedule
from vol_features.panel_schema import MARKET_FEATURES, PANEL_BNS_COLUMNS

if TYPE_CHECKING:
    from vol_core.audit import AuditIssue


def audit_clock_and_targets(
    panel: pl.DataFrame, dates_list: list[dt.date | None]
) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    n = panel.height
    taus = panel.get_column("tau_utc").to_list()
    tau_ns = panel.get_column("tau_utc_ns").to_list()
    gaps = panel.get_column("gap_days").to_list()
    rv_vals = panel.get_column("rv").to_list() if "rv" in panel.columns else [None] * n
    y_vals = panel.get_column("y_rv").to_list()
    tau_bad = tau_ns_bad = gap_bad = rv_mismatch = 0
    tau_examples: list[str] = []
    gap_examples: list[str] = []
    prev_d: dt.date | None = None
    for i in range(n):
        d = dates_list[i]
        if d is None:
            continue
        tau = coerce_utc_datetime(taus[i])
        expected_tau = decision_cutoff_utc(d)
        if tau is None or tau != expected_tau:
            tau_bad += 1
            if len(tau_examples) < 5:
                tau_examples.append(f"{d}: {taus[i]!r} != {expected_tau.isoformat()}")
        elif coerce_int(tau_ns[i]) != to_utc_ns(tau):
            tau_ns_bad += 1
        gap_reference = prev_d
        if gap_reference is None:
            prior = session_schedule(d - dt.timedelta(days=30), d - dt.timedelta(days=1))
            gap_reference = prior[-1].session_date if prior else None
        if gap_reference is not None:
            expected_gap = (d - gap_reference).days
            if coerce_int(gaps[i]) != expected_gap:
                gap_bad += 1
                if len(gap_examples) < 5:
                    gap_examples.append(f"{d}: gap_days={gaps[i]!r} expected={expected_gap}")
        rv_i, y_i = rv_vals[i], y_vals[i]
        both_present = rv_i is not None and y_i is not None
        if (rv_i is None) != (y_i is None) or (
            both_present and float(cast("Any", rv_i)) != float(cast("Any", y_i))
        ):
            rv_mismatch += 1
        prev_d = d
    emit(
        issues,
        "tau_clock_mismatch",
        tau_bad,
        "tau_utc is not exactly 09:25:00 America/New_York on session_date",
        examples=tau_examples,
    )
    emit(
        issues,
        "tau_utc_ns_mismatch",
        tau_ns_bad,
        "tau_utc_ns disagrees with exact UTC ns of tau_utc",
    )
    emit(
        issues,
        "gap_days_mismatch",
        gap_bad,
        "gap_days does not equal calendar days since previous XNYS session",
        examples=gap_examples,
    )
    emit(issues, "rv_target_mismatch", rv_mismatch, "rv and y_rv target columns differ")
    return issues


def audit_calendar_alignment(
    panel: pl.DataFrame, dates_list: list[dt.date | None]
) -> list[AuditIssue]:
    """Compare panel session clock/shape metadata against a fresh XNYS calendar."""
    valid_dates = [d for d in dates_list if d is not None]
    if not valid_dates or panel.height == 0:
        return []
    expected = {s.session_date: s for s in session_schedule(min(valid_dates), max(valid_dates))}
    issues: list[AuditIssue] = []
    missing = sorted(set(expected) - set(valid_dates))
    extra = sorted(set(valid_dates) - set(expected))
    emit(
        issues,
        "missing_xnys_sessions",
        len(missing),
        "gold panel is missing XNYS trading sessions inside its date range",
        examples=[str(d) for d in missing[:5]],
    )
    emit(
        issues,
        "non_xnys_panel_sessions",
        len(extra),
        "gold panel contains dates that are not XNYS sessions",
        examples=[str(d) for d in extra[:5]],
    )
    counts = {"open": 0, "close": 0, "half": 0, "bars": 0}
    examples: dict[str, list[str]] = {key: [] for key in counts}
    rows = panel.to_dicts()
    for i, d in enumerate(dates_list):
        if d is None or d not in expected:
            continue
        exp, row = expected[d], rows[i]
        got = (
            ("open", coerce_utc_datetime(row.get("open_utc")), exp.open_utc),
            ("close", coerce_utc_datetime(row.get("close_utc")), exp.close_utc),
            ("half", bool(row.get("is_half_day")), exp.is_half_day),
            ("bars", coerce_int(row.get("expected_bars")), exp.expected_bars),
        )
        for key, actual, wanted in got:
            if actual != wanted:
                counts[key] += 1
                if len(examples[key]) < 5:
                    examples[key].append(f"{d}: got={actual!r} expected={wanted!r}")
    for key, code, detail in (
        ("open", "session_open_utc_mismatch", "panel open_utc differs from XNYS calendar"),
        ("close", "session_close_utc_mismatch", "panel close_utc differs from XNYS calendar"),
        (
            "half",
            "session_half_day_calendar_mismatch",
            "panel is_half_day differs from XNYS early_closes calendar",
        ),
        (
            "bars",
            "session_expected_bars_calendar_mismatch",
            "panel expected_bars differs from XNYS calendar session length",
        ),
    ):
        emit(issues, code, counts[key], detail, examples=examples[key])
    return issues


def audit_session_shape(panel: pl.DataFrame) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    emit(
        issues,
        "expected_bars_half_day_mismatch",
        panel.filter(
            ~pl.col("expected_bars").is_in([42, 78])
            | (pl.col("is_half_day") != (pl.col("expected_bars") == 42))
        ).height,
        "expected_bars must be 78 regular / 42 half-day and match is_half_day",
    )
    emit(
        issues,
        "session_duration_mismatch",
        panel.filter(
            pl.col("close_utc").dt.epoch("s")
            - pl.col("open_utc").dt.epoch("s")
            - pl.col("expected_bars") * 300
            != 0
        ).height,
        "session close-open duration != expected_bars * 300 seconds",
    )
    emit(
        issues,
        "prior_state_flag_mismatch",
        panel.filter(pl.col("has_prior_state") != (pl.col("prior_memory_days") > 0)).height,
        "has_prior_state does not equal (prior_memory_days > 0)",
    )
    return issues


def audit_session_outcomes(panel: pl.DataFrame) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    prev_complete = pl.col("session_complete").shift(1, fill_value=False)
    outcome_cols = ("rv", "y_rv", *PANEL_BNS_COLUMNS[1:])
    complete_missing = pl.any_horizontal(
        [pl.col(c).is_null() | ~pl.col(c).is_finite() for c in outcome_cols]
    )
    emit(
        issues,
        "complete_session_missing_outcomes",
        panel.filter(
            pl.col("session_complete")
            & ((pl.col("n_bars") != pl.col("expected_bars")) | complete_missing)
        ).height,
        "session_complete row lacks full bar count or BNS/RV outcomes",
    )
    populated = [
        pl.col("target_valid"),
        pl.col("daily_return").is_not_null(),
        *[pl.col(c).is_not_null() for c in outcome_cols],
    ]
    emit(
        issues,
        "incomplete_session_has_outcomes",
        panel.filter(~pl.col("session_complete") & pl.any_horizontal(populated)).height,
        "incomplete session has target/BNS/return values populated",
    )
    emit(
        issues,
        "n_bars_out_of_bounds",
        panel.filter((pl.col("n_bars") < 0) | (pl.col("n_bars") > pl.col("expected_bars"))).height,
        "n_bars negative or exceeds expected_bars",
    )
    ret_null = pl.col("daily_return").is_null()
    ret_present = ~ret_null
    emit(
        issues,
        "daily_return_memory_alignment_error",
        panel.filter(
            (ret_present & (~pl.col("session_complete") | ~prev_complete))
            | (ret_present & ~pl.col("daily_return").is_finite())
            | (pl.col("session_complete") & prev_complete & ret_null)
        ).height,
        "daily_return must exist iff this session and the previous session are complete",
    )
    emit(
        issues,
        "nonpositive_or_nonfinite_rv",
        panel.filter(
            pl.col("rv").is_not_null() & (~pl.col("rv").is_finite() | (pl.col("rv") <= 0.0))
        ).height,
        "rv is non-finite or non-positive on a non-null row",
    )
    return issues


def audit_memory_count_recurrence(panel: pl.DataFrame) -> list[AuditIssue]:
    """Verify prior_memory_days increments iff the prior session updated memory."""
    rows = panel.to_dicts()
    bad = 0
    examples: list[str] = []
    expected = 0
    for i, row in enumerate(rows):
        if i > 0:
            prev = rows[i - 1]
            if bool(prev.get("session_complete", False)) and prev.get("daily_return") is not None:
                expected += 1
        raw_got = row.get("prior_memory_days")
        if coerce_int(raw_got) != expected:
            bad += 1
            if len(examples) < 5:
                examples.append(
                    f"{row['session_date']}: prior_memory_days={raw_got!r} expected={expected}"
                )
    if bad:
        return [
            issue(
                "prior_memory_days_recurrence_mismatch",
                "error",
                bad,
                "prior_memory_days does not follow complete+daily_return memory updates",
                examples,
            )
        ]
    return []


def audit_session_geometry(panel: pl.DataFrame) -> list[AuditIssue]:
    """Compose session shape and outcome-flag invariant checks."""
    issues = audit_session_shape(panel)
    issues.extend(audit_session_outcomes(panel))
    issues.extend(audit_memory_count_recurrence(panel))
    return issues


def audit_eligibility_flags(panel: pl.DataFrame) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    emit(
        issues,
        "half_day_used_as_target",
        panel.filter(
            pl.col("is_half_day") & (pl.col("target_valid") | pl.col("model_eligible"))
        ).height,
        "half-day rows marked target_valid/model_eligible",
    )
    emit(
        issues,
        "inconsistent_target_flags",
        panel.filter(
            pl.col("target_valid")
            & (
                ~pl.col("session_complete")
                | pl.col("is_half_day")
                | (pl.col("expected_bars") != 78)
                | pl.col("rv").is_null()
                | (pl.col("rv") <= 0.0)
                | pl.col("y_rv").is_null()
                | ~pl.col("y_rv").is_finite()
                | (pl.col("y_rv") <= 0.0)
            )
        ).height,
        "target_valid violates complete/regular/positive-RV requirements",
    )
    rv_ok = (
        pl.col("rv").is_not_null() & pl.col("rv").is_finite() & (pl.col("rv") > 0.0)
    ).fill_null(False)
    expected_target_valid = (
        pl.col("session_complete")
        & ~pl.col("is_half_day")
        & (pl.col("expected_bars") == 78)
        & rv_ok
    ).fill_null(False)
    emit(
        issues,
        "target_valid_flag_equivalence_mismatch",
        panel.filter((pl.col("target_valid") != expected_target_valid).fill_null(True)).height,
        "target_valid is not exactly complete & regular & positive-RV",
    )
    emit(
        issues,
        "inconsistent_model_eligible_flag",
        panel.filter(
            (
                pl.col("model_eligible") != pl.col("feature_valid") & pl.col("target_valid")
            ).fill_null(True)
        ).height,
        "model_eligible is not exactly feature_valid AND target_valid",
    )
    emit(
        issues,
        "feature_valid_without_prior_state",
        panel.filter(pl.col("feature_valid") & ~pl.col("has_prior_state")).height,
        "feature_valid rows exist without prior complete memory state",
    )
    bad_feat_nonfinite = 0
    fv = panel.filter(pl.col("feature_valid"))
    if fv.height > 0:
        for c in MARKET_FEATURES:
            bad_feat_nonfinite += fv.filter(pl.col(c).is_null() | ~pl.col(c).is_finite()).height
    emit(
        issues,
        "feature_valid_nonfinite_anchor",
        bad_feat_nonfinite,
        "feature_valid rows have null/non-finite market features",
    )
    return issues
