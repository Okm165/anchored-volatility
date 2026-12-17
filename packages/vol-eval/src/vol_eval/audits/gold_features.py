"""Gold-panel feature-quality audits: finiteness, constancy, correlations, coverage and Tier-1."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
import polars as pl
from vol_core.audit import add_issue, emit, issue
from vol_core.values import coerce_finite_float
from vol_features.panel_schema import MARKET_FEATURES

if TYPE_CHECKING:
    from vol_core.audit import AuditIssue


def audit_eligible_feature_quality(
    eligible: pl.DataFrame,
) -> tuple[list[AuditIssue], list[dict[str, Any]], float]:
    """Finite-value, outlier, constancy and collinearity checks on eligible rows."""
    issues: list[AuditIssue] = []
    for cols_name, cols in (("anchor", MARKET_FEATURES), ("net", MARKET_FEATURES)):
        bad = sum(
            eligible.filter(pl.col(c).is_null() | ~pl.col(c).is_finite()).height for c in cols
        )
        emit(
            issues,
            f"eligible_nonfinite_{cols_name}",
            bad,
            f"model_eligible rows have null/non-finite {cols_name} features",
        )
    emit(
        issues,
        "invalid_eligible_target",
        eligible.filter(
            pl.col("y_rv").is_null() | ~pl.col("y_rv").is_finite() | (pl.col("y_rv") <= 0)
        ).height,
        "model_eligible rows have non-positive/non-finite y_rv",
    )
    rets = eligible.get_column("daily_return").drop_nulls().to_numpy()
    if rets.size:
        emit(
            issues,
            "extreme_daily_return",
            int(np.sum(np.abs(rets) > 0.25)),
            "eligible session daily_return > 25%",
            severity="warning",
        )
        if float(np.std(rets)) < 1e-12:
            add_issue(
                issues,
                "degenerate_daily_returns",
                "daily_return variance is zero",
                severity="warning",
            )
    for zc in ("z_f", "z_s"):
        za = eligible.get_column(zc).to_numpy()
        emit(
            issues,
            f"extreme_{zc}",
            int(np.sum(np.abs(za) > 15.0)),
            f"|{zc}| > 15 on eligible days (winsorized fold-locally before GLM)",
            severity="warning",
        )
        if float(np.std(za)) < 1e-12:
            add_issue(issues, f"constant_{zc}", f"{zc} is constant", severity="warning")
    y_arr = eligible.get_column("y_rv").to_numpy().astype(np.float64)
    y_mean = float(np.mean(y_arr))
    if y_mean > 0.02:
        add_issue(
            issues,
            "target_extreme_high",
            f"eligible target daily variance mean {y_mean:.4g} > 0.02 "
            "(possible unit/scale error or unadjusted price jump)",
            severity="warning",
            count=int(np.sum(y_arr > 0.02)),
        )
    corr_issues, corr_rows = _audit_feature_correlations(eligible)
    issues.extend(corr_issues)
    max_corr = _audit_market_multicollinearity(eligible, issues)
    return issues, corr_rows, max_corr


def _audit_feature_correlations(
    eligible: pl.DataFrame,
) -> tuple[list[AuditIssue], list[dict[str, Any]]]:
    issues: list[AuditIssue] = []
    with np.errstate(divide="ignore", invalid="ignore"):
        logy = np.log(eligible.get_column("y_rv").to_numpy().astype(np.float64))
    logy_std = float(np.std(logy))
    corr_rows: list[dict[str, Any]] = []
    for c in MARKET_FEATURES:
        arr = eligible.get_column(c).to_numpy().astype(np.float64)
        std = float(np.std(arr))
        if std < 1e-12:
            add_issue(
                issues,
                f"constant_feature_{c}",
                f"feature {c} is constant on eligible days",
                severity="warning",
            )
            corr = float("nan")
        else:
            corr = float(np.corrcoef(arr, logy)[0, 1]) if logy_std > 1e-12 else float("nan")
            if math.isfinite(corr) and abs(corr) > 0.995:
                add_issue(
                    issues,
                    f"near_perfect_target_corr_{c}",
                    f"feature {c} correlation with log y is {corr:.5f} — possible leakage/proxy",
                    severity="warning",
                )
        corr_rows.append({"feature": c, "std": std, "corr_with_log_y": corr})
    return issues, corr_rows


def _audit_market_multicollinearity(eligible: pl.DataFrame, issues: list[AuditIssue]) -> float:
    market_mat = eligible.select(list(MARKET_FEATURES)).to_numpy().astype(np.float64)
    if market_mat.shape[0] <= 10:
        return 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        cm = np.corrcoef(market_mat, rowvar=False)
    cm = np.asarray(np.nan_to_num(cm, nan=0.0), dtype=np.float64)
    np.fill_diagonal(cm, 0.0)
    max_corr = float(np.max(np.abs(cm))) if cm.size else 0.0
    if max_corr > 0.98:
        i, j = np.unravel_index(int(np.argmax(np.abs(cm))), cm.shape)
        add_issue(
            issues,
            "market_feature_multicollinearity",
            f"market features {MARKET_FEATURES[i]} and {MARKET_FEATURES[j]} "
            f"correlation {max_corr:.4f}",
            severity="warning",
        )
    return max_corr


def audit_missing_cboe_lag(panel: pl.DataFrame) -> list[AuditIssue]:
    missing_vix = panel.filter(
        pl.col("has_prior_state") & (pl.col("vix_lag1").is_null() | pl.col("vix3m_lag1").is_null())
    ).height
    if not missing_vix:
        return []
    return [
        issue(
            "missing_cboe_lag",
            "warning",
            missing_vix,
            "prior-memory rows missing t-1 CBOE values (excluded from eligibility)",
        )
    ]


def _audit_tier1_lists(
    frame: pl.DataFrame, *, max_headlines: int = 64
) -> tuple[list[AuditIssue], float, float]:
    issues: list[AuditIssue] = []
    max_dt = 0.0
    min_dt = float("inf")
    bad_len = too_old = empty_text = exceed = 0
    texts_col = cast("list[object]", frame.get_column("news_texts").to_list())
    dt_col = cast("list[object]", frame.get_column("news_dt_hours").to_list())
    for texts, dts in zip(texts_col, dt_col, strict=True):
        if not isinstance(texts, (list, tuple)) or not isinstance(dts, (list, tuple)):
            bad_len += 1
            continue
        texts_seq = cast("list[object] | tuple[object, ...]", texts)
        dts_seq = cast("list[object] | tuple[object, ...]", dts)
        if len(texts_seq) != len(dts_seq):
            bad_len += 1
        if len(texts_seq) > max_headlines:
            exceed += 1
        for t, dtv in zip(texts_seq, dts_seq, strict=False):
            if t is None or len(str(t).strip()) < 3:
                empty_text += 1
            dt_hours = coerce_finite_float(dtv)
            if dt_hours is None or dt_hours <= 0.0 or dt_hours > 24.0 + 1e-09:
                too_old += 1
                continue
            max_dt = max(max_dt, dt_hours)
            min_dt = min(min_dt, dt_hours)
    emit(
        issues,
        "tier1_exceeds_cap",
        exceed,
        f"more than {max_headlines} Tier-1 headlines stored for one day",
    )
    emit(issues, "news_list_length_mismatch", bad_len, "news_texts/news_dt_hours length mismatch")
    emit(issues, "tier1_outside_24h_window", too_old, "Tier-1 headline dt_hours outside (0, 24]")
    emit(
        issues,
        "empty_news_text",
        empty_text,
        "empty/short Tier-1 headline text",
        severity="warning",
    )
    if min_dt == float("inf"):
        min_dt = float("nan")
    return issues, max_dt, min_dt


def audit_news_coverage_and_tier1(
    eligible: pl.DataFrame, *, all_panel: pl.DataFrame | None = None, max_headlines: int = 64
) -> tuple[list[AuditIssue], float, float, float]:
    """News coverage warning and most-recent-64 Tier-1 window bounds."""
    issues: list[AuditIssue] = []
    has: npt.NDArray[np.float64] = cast(
        "npt.NDArray[np.float64]",
        eligible.get_column("has_news").to_numpy().astype(np.float64),
    )
    zero_news_frac = float(cast("float", np.mean(has == 0.0)))
    if zero_news_frac > 0.9:
        add_issue(
            issues,
            "news_almost_absent",
            f"{zero_news_frac:.1%} of eligible sessions have no bucket news",
            severity="warning",
        )
    tier_frame = all_panel if all_panel is not None else eligible
    tier_issues, max_dt, min_dt = _audit_tier1_lists(tier_frame, max_headlines=max_headlines)
    issues.extend(tier_issues)
    return issues, zero_news_frac, max_dt, min_dt
