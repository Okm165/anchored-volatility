"""Gold-panel audit orchestrator: composes structural, formula and raw-input cross-checks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from vol_core.audit import add_issue
from vol_core.values import coerce_date
from vol_features.panel_schema import (
    DEFAULT_FAST_HALF_LIFE,
    DEFAULT_MAX_HEADLINES,
    DEFAULT_NEWS_WINDOW_HOURS,
    DEFAULT_SLOW_HALF_LIFE,
)

from vol_eval.audits.gold_contract import (
    audit_panel_header,
    audit_panel_index,
    audit_panel_nulls_and_finites,
    audit_quiet_day_and_has_news,
)
from vol_eval.audits.gold_features import (
    audit_eligible_feature_quality,
    audit_missing_cboe_lag,
    audit_news_coverage_and_tier1,
)
from vol_eval.audits.gold_formulas import (
    audit_bns_identity,
    audit_gap_formula,
    audit_state_and_news_formulas,
    audit_vix_formulas,
)
from vol_eval.audits.gold_raw_bars import audit_panel_against_bars
from vol_eval.audits.gold_raw_cboe import audit_cboe_lag_alignment
from vol_eval.audits.gold_raw_news import audit_panel_against_news
from vol_eval.audits.gold_sessions import (
    audit_calendar_alignment,
    audit_clock_and_targets,
    audit_eligibility_flags,
    audit_session_geometry,
)

if TYPE_CHECKING:
    import datetime as dt

    from vol_core.audit import AuditIssue

    from vol_eval.audits.common import PanelAuditResult


def target_distribution_stats(eligible: pl.DataFrame) -> dict[str, Any]:
    y = eligible.get_column("y_rv").to_numpy().astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_y = np.log(y)
    y_median = float(np.median(y))
    annualized_vol_median_pct = (
        100.0 * math.sqrt(252.0 * y_median)
        if math.isfinite(y_median) and y_median > 0.0
        else float("nan")
    )
    return {
        "mean": float(np.mean(y)),
        "median": y_median,
        "min": float(np.min(y)),
        "max": float(np.max(y)),
        "p99": float(np.quantile(y, 0.99)),
        "log_mean": float(np.mean(log_y)),
        "log_std": float(np.std(log_y)),
        "annualized_vol_median_pct": float(annualized_vol_median_pct),
        "jump_fraction": float(
            np.mean(eligible.get_column("j_jump").to_numpy().astype(float) > 0.0)
        ),
    }


def _stats(
    panel: pl.DataFrame,
    *,
    n_elig: int,
    zero_news_frac: float,
    max_dt: float,
    min_dt: float,
    max_corr: float,
    corr_rows: list[dict[str, Any]],
    y_stats: dict[str, Any],
    issues: list[AuditIssue],
) -> dict[str, Any]:
    return {
        "rows": panel.height,
        "eligible_rows": n_elig,
        "feature_valid_rows": panel.filter(pl.col("feature_valid")).height,
        "target_valid_rows": panel.filter(pl.col("target_valid")).height,
        "complete_sessions": panel.filter(pl.col("session_complete")).height,
        "half_days": panel.filter(pl.col("is_half_day")).height,
        "date_min": str(panel.get_column("session_date").min()),
        "date_max": str(panel.get_column("session_date").max()),
        "zero_news_fraction": zero_news_frac,
        "max_tier1_dt_hours": max_dt,
        "min_tier1_dt_hours": min_dt,
        "max_abs_market_feature_corr": max_corr,
        "feature_correlations": corr_rows,
        "target_stats": y_stats,
        "n_errors": sum(1 for i in issues if i.severity == "error"),
        "n_warnings": sum(1 for i in issues if i.severity == "warning"),
    }


@dataclass(frozen=True, slots=True)
class _EligibilityAudit:
    n_elig: int
    zero_news_frac: float
    max_dt: float
    min_dt: float
    max_corr: float
    corr_rows: list[dict[str, Any]]
    y_stats: dict[str, Any]


def _panel_contract_issues(
    panel: pl.DataFrame, dates_list: list[dt.date | None]
) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    issues.extend(audit_panel_nulls_and_finites(panel))
    issues.extend(audit_panel_index(panel))
    issues.extend(audit_clock_and_targets(panel, dates_list))
    issues.extend(audit_calendar_alignment(panel, dates_list))
    issues.extend(audit_session_geometry(panel))
    issues.extend(audit_gap_formula(panel))
    issues.extend(audit_vix_formulas(panel))
    issues.extend(audit_state_and_news_formulas(panel))
    return issues


def _raw_cross_check_issues(
    panel: pl.DataFrame,
    dates_list: list[dt.date | None],
    *,
    bars: pl.DataFrame | None,
    news: pl.DataFrame | None,
    max_headlines: int,
    fast_half_life: float,
    slow_half_life: float,
    news_window_hours: float,
) -> list[AuditIssue]:
    issues = audit_panel_against_bars(
        panel, dates_list, bars, fast_half_life=fast_half_life, slow_half_life=slow_half_life
    )
    issues.extend(
        audit_panel_against_news(
            panel,
            news,
            max_headlines=max_headlines,
            news_window_hours=news_window_hours,
        )
    )
    return issues


def _eligibility_issues(
    panel: pl.DataFrame,
    dates_list: list[dt.date | None],
    cboe: pl.DataFrame | None,
    *,
    max_headlines: int,
) -> tuple[list[AuditIssue], _EligibilityAudit]:
    issues: list[AuditIssue] = []
    eligible = panel.filter(pl.col("model_eligible"))
    n_elig = eligible.height
    if n_elig < 30:
        add_issue(
            issues, "too_few_eligible_rows", "fewer than 30 eligible model rows", count=n_elig
        )
    issues.extend(audit_bns_identity(panel))
    issues.extend(audit_eligibility_flags(panel))
    issues.extend(audit_quiet_day_and_has_news(panel))
    issues.extend(audit_cboe_lag_alignment(panel, dates_list, cboe))
    corr_rows: list[dict[str, Any]] = []
    max_corr = 0.0
    if n_elig > 0:
        feature_issues, corr_rows, max_corr = audit_eligible_feature_quality(eligible)
        issues.extend(feature_issues)
    issues.extend(audit_missing_cboe_lag(panel))
    if n_elig > 0:
        news_issues, zero_news_frac, max_dt, min_dt = audit_news_coverage_and_tier1(
            eligible, all_panel=panel, max_headlines=max_headlines
        )
        issues.extend(news_issues)
        y_stats = target_distribution_stats(eligible)
    else:
        zero_news_frac = max_dt = min_dt = float("nan")
        y_stats = {}
    audit = _EligibilityAudit(
        n_elig=n_elig,
        zero_news_frac=zero_news_frac,
        max_dt=max_dt,
        min_dt=min_dt,
        max_corr=max_corr,
        corr_rows=corr_rows,
        y_stats=y_stats,
    )
    return issues, audit


def audit_gold_panel(
    panel: pl.DataFrame,
    *,
    bars: pl.DataFrame | None = None,
    news: pl.DataFrame | None = None,
    cboe: pl.DataFrame | None = None,
    max_headlines: int = DEFAULT_MAX_HEADLINES,
    fast_half_life: float = DEFAULT_FAST_HALF_LIFE,
    slow_half_life: float = DEFAULT_SLOW_HALF_LIFE,
    news_window_hours: float = DEFAULT_NEWS_WINDOW_HOURS,
) -> PanelAuditResult:
    """Audit the causal gold panel, optionally cross-checking raw silver frames."""
    header_issues = audit_panel_header(panel)
    if header_issues is not None:
        return {"passed": False, "issues": [i.to_dict() for i in header_issues], "stats": {}}
    dates_list = [coerce_date(x) for x in panel.get_column("session_date").to_list()]
    issues = _panel_contract_issues(panel, dates_list)
    issues.extend(
        _raw_cross_check_issues(
            panel,
            dates_list,
            bars=bars,
            news=news,
            max_headlines=max_headlines,
            fast_half_life=fast_half_life,
            slow_half_life=slow_half_life,
            news_window_hours=news_window_hours,
        )
    )
    eligible_issues, elig = _eligibility_issues(
        panel, dates_list, cboe, max_headlines=max_headlines
    )
    issues.extend(eligible_issues)
    stats = _stats(
        panel,
        n_elig=elig.n_elig,
        zero_news_frac=elig.zero_news_frac,
        max_dt=elig.max_dt,
        min_dt=elig.min_dt,
        max_corr=elig.max_corr,
        corr_rows=elig.corr_rows,
        y_stats=elig.y_stats,
        issues=issues,
    )
    stats["raw_bars_cross_checked"] = bars is not None
    stats["raw_news_cross_checked"] = news is not None
    stats["raw_cboe_cross_checked"] = cboe is not None
    return {
        "passed": not any(i.severity == "error" for i in issues),
        "issues": [i.to_dict() for i in issues],
        "stats": stats,
    }
