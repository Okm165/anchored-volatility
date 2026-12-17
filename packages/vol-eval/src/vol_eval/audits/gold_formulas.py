"""Gold-panel algebraic formula audits: BNS identity, market state and news-derived formulas."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from vol_core.audit import add_issue, emit
from vol_core.math_exact import (
    BNS_DEFAULT_Z_THRESHOLD,
    log_daily_variance_from_annualized_vol,
    log_positive_ratio,
)
from vol_core.values import coerce_finite_float
from vol_features.panel_schema import PANEL_BNS_COLUMNS

from vol_eval.audits.common import approx_equal

if TYPE_CHECKING:
    from vol_core.audit import AuditIssue


def audit_bns_identity(panel: pl.DataFrame) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    cols = PANEL_BNS_COLUMNS
    bns_rows = panel.filter(pl.all_horizontal([pl.col(c).is_not_null() for c in cols]))
    if bns_rows.height == 0:
        return issues
    finite_required = pl.all_horizontal([pl.col(c).is_finite() for c in cols])
    n_nonfinite = bns_rows.filter(~finite_required).height
    emit(
        issues,
        "nonfinite_bns_components",
        n_nonfinite,
        "BNS components contain NaN or infinite values",
    )
    if n_nonfinite:
        bns_rows = bns_rows.filter(finite_required)
        if bns_rows.height == 0:
            return issues
    arrs = {c: bns_rows.get_column(c).to_numpy().astype(float) for c in cols}
    diff = arrs["c_cont"] + arrs["j_jump"] - arrs["rv"]
    max_abs = float(np.max(np.abs(diff)))
    rel = max_abs / max(float(np.median(arrs["rv"])), 1e-12)
    if max_abs > 1e-15 and rel > 1e-12:
        add_issue(
            issues,
            "bns_identity_violation",
            f"max |C+J-RV|={max_abs:.3e}",
            count=int(np.sum(np.abs(diff) > 1e-15)),
        )
    neg = int(sum(np.sum(arrs[c] < 0) for c in ("c_cont", "j_jump", "bv", "tq")))
    emit(issues, "negative_bns_components", neg, "negative C, J, BV or TQ values")
    expected_j = np.where(
        (arrs["bns_z_stat"] > BNS_DEFAULT_Z_THRESHOLD) & (arrs["rv"] - arrs["bv"] > 0.0),
        arrs["rv"] - arrs["bv"],
        0.0,
    )
    jump_tol = 1e-10 * np.maximum(arrs["rv"], 1.0)
    bad_jump = int(np.sum(np.abs(arrs["j_jump"] - expected_j) > jump_tol))
    bad_c = int(np.sum(np.abs(arrs["c_cont"] - (arrs["rv"] - arrs["j_jump"])) > jump_tol))
    emit(
        issues,
        "bns_jump_rule_violation",
        bad_jump + bad_c,
        "BNS jump/continuous values violate J=1{Z>z_alpha}max(RV-BV,0), C=RV-J",
    )
    emit(
        issues,
        "negative_rv",
        int(np.sum(arrs["rv"] < 0.0)),
        "realized variance is negative",
    )
    return issues


def audit_gap_formula(panel: pl.DataFrame) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    gap = panel.get_column("gap_days").to_numpy().astype(np.float64)
    ln_gap = panel.get_column("ln_gap_days").to_numpy().astype(np.float64)
    bad_gap = int(np.sum(~np.isclose(ln_gap, np.log(np.maximum(gap, 1.0)), rtol=1e-12, atol=1e-12)))
    emit(issues, "ln_gap_days_formula_mismatch", bad_gap, "ln_gap_days != log(max(gap_days, 1))")
    return issues


def audit_vix_formulas(panel: pl.DataFrame) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    bad_cboe = 0
    for col in ("vix_lag1", "vix3m_lag1", "vvix_lag1", "skew_lag1"):
        dtype = panel.schema.get(col)
        if not (isinstance(dtype, pl.DataType) and dtype.is_numeric()):
            continue
        non_null = pl.col(col).is_not_null()
        bad_cboe += panel.filter(non_null & ~pl.col(col).is_finite()).height
        bad_cboe += panel.filter(non_null & (pl.col(col) <= 0.0)).height
    emit(
        issues,
        "nonpositive_or_nonfinite_cboe_feature",
        bad_cboe,
        "lagged CBOE features must be finite and strictly positive when present",
    )
    cols = [
        panel.get_column(name).to_list()
        for name in ("vix_lag1", "vix3m_lag1", "ln_vix_var", "vix_term_slope")
    ]
    bad_ln_vix = 0
    bad_slope = 0
    for v_raw, v3_raw, ln_raw, slope_raw in zip(*cols, strict=True):
        v = coerce_finite_float(v_raw)
        v3 = coerce_finite_float(v3_raw)
        exp_ln = log_daily_variance_from_annualized_vol(v) if v is not None and v > 0.0 else None
        if not approx_equal(ln_raw, exp_ln, rel_tol=1e-12, abs_tol=1e-12):
            bad_ln_vix += 1
        exp_slope = (
            log_positive_ratio(v3, v)
            if v is not None and v3 is not None and v > 0.0 and v3 > 0.0
            else None
        )
        if not approx_equal(slope_raw, exp_slope, rel_tol=1e-12, abs_tol=1e-12):
            bad_slope += 1
    emit(
        issues,
        "ln_vix_var_formula_mismatch",
        bad_ln_vix,
        "ln_vix_var != log(vix_lag1^2 / 252)",
    )
    emit(
        issues,
        "vix_term_slope_formula_mismatch",
        bad_slope,
        "vix_term_slope != log(vix3m_lag1 / vix_lag1)",
    )
    return issues


@dataclass(frozen=True, slots=True)
class _StateNewsCounts:
    bad_neg_state: int = 0
    bad_cf: int = 0
    bad_cs: int = 0
    bad_jf: int = 0
    bad_vvix: int = 0


def _state_news_row_counts(panel: pl.DataFrame) -> _StateNewsCounts:
    bad_neg_state = bad_cf = bad_cs = bad_jf = bad_vvix = 0
    for row in panel.to_dicts():
        cf = coerce_finite_float(row.get("c_f_mean"))
        cs = coerce_finite_float(row.get("c_s_mean"))
        jf = coerce_finite_float(row.get("j_f_mean"))
        if any(v is not None and v < 0.0 for v in (cf, cs, jf)):
            bad_neg_state += 1
        exp_cf = None if cf is None else math.log(max(cf, 1e-12))
        exp_cs = None if cs is None else math.log(max(cs, 1e-12))
        exp_jf = None if jf is None else math.log(max(jf, 0.0) + 1e-12)
        bad_cf += not approx_equal(row.get("ln_c_f"), exp_cf, rel_tol=1e-12, abs_tol=1e-12)
        bad_cs += not approx_equal(row.get("ln_c_s"), exp_cs, rel_tol=1e-12, abs_tol=1e-12)
        bad_jf += not approx_equal(row.get("ln_j_f"), exp_jf, rel_tol=1e-12, abs_tol=1e-12)
        vvix = coerce_finite_float(row.get("vvix_lag1"))
        exp_ln_vvix = math.log(vvix) if vvix is not None and vvix > 0.0 else None
        bad_vvix += not approx_equal(
            row.get("ln_vvix_lag1"), exp_ln_vvix, rel_tol=1e-12, abs_tol=1e-12
        )
    return _StateNewsCounts(
        bad_neg_state=bad_neg_state,
        bad_cf=bad_cf,
        bad_cs=bad_cs,
        bad_jf=bad_jf,
        bad_vvix=bad_vvix,
    )


def audit_state_and_news_formulas(panel: pl.DataFrame) -> list[AuditIssue]:
    """Check derived market-state/news count formulas on every panel row."""
    counts = _state_news_row_counts(panel)
    issues: list[AuditIssue] = []
    emit(
        issues,
        "negative_memory_state",
        counts.bad_neg_state,
        "c_f_mean/c_s_mean/j_f_mean contains a negative value",
    )
    emit(
        issues,
        "ln_c_f_formula_mismatch",
        counts.bad_cf,
        "ln_c_f != log(max(c_f_mean, 1e-12))",
    )
    emit(
        issues,
        "ln_c_s_formula_mismatch",
        counts.bad_cs,
        "ln_c_s != log(max(c_s_mean, 1e-12))",
    )
    emit(
        issues,
        "ln_j_f_formula_mismatch",
        counts.bad_jf,
        "ln_j_f != log(j_f_mean + 1e-12)",
    )
    emit(
        issues,
        "ln_vvix_formula_mismatch",
        counts.bad_vvix,
        "ln_vvix_lag1 != log(vvix_lag1) when vvix_lag1 is positive/non-null",
    )
    return issues
