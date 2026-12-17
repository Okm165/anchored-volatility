"""Post-model anomaly audit coordinator across OOF, seed ensembles and verdicts."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vol_eval.audits.post_model_eval import audit_split_eval, audit_verdict_coherence
from vol_eval.audits.post_model_folds import (
    audit_dev_lockbox_overlap,
    audit_oof_fold_reconciliation,
    audit_split_date_range,
)
from vol_eval.audits.post_model_oof import (
    audit_fold_news_support,
    audit_net_collapse,
    audit_net_seed_columns,
    audit_oof_input_features,
    audit_prediction_columns,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import polars as pl
    from vol_core.audit import AuditIssue

    from vol_eval.audits.common import PostModelAuditResult


def audit_oof_post_model(
    oof: pl.DataFrame,
    dev_eval: Mapping[str, Any],
    lockbox_eval: Mapping[str, Any],
    verdict: Mapping[str, Any],
    *,
    eta_half_width: float = 8.0,
    expected_seeds: Sequence[int] | None = None,
    dev_period: tuple[str, str] | None = None,
    lockbox_period: tuple[str, str] | None = None,
    fold_records: Sequence[Mapping[str, Any]] | None = None,
    calm_degradation_max: float = 0.01,
) -> PostModelAuditResult:
    """Aggregate model-land anomaly checks (calibration, collapse, guardrails, tails).

    Runs in-process after ``evaluate_oof_split`` (which rejects missing columns,
    duplicate dates and non-finite/non-positive targets or predictions) and after
    the training audit, which solely owns per-seed training diagnostics.
    """
    issues: list[AuditIssue] = []
    issues.extend(audit_dev_lockbox_overlap(oof))
    issues.extend(audit_oof_input_features(oof))
    if fold_records is not None:
        issues.extend(audit_oof_fold_reconciliation(oof, fold_records))
        issues.extend(audit_fold_news_support(fold_records))
    for split_name, period in (("dev", dev_period), ("lockbox", lockbox_period)):
        issues.extend(audit_split_date_range(oof, split_name, period))
    issues.extend(audit_prediction_columns(oof, eta_half_width))
    issues.extend(audit_net_seed_columns(oof, expected_seeds))
    for split_name, payload in (("dev", dev_eval), ("lockbox", lockbox_eval)):
        issues.extend(
            audit_split_eval(split_name, payload, calm_degradation_max=calm_degradation_max)
        )
    issues.extend(audit_net_collapse(oof))
    issues.extend(audit_verdict_coherence(verdict, issues))
    errors = [i for i in issues if i.severity == "error"]
    return {
        "passed": len(errors) == 0,
        "issues": [i.to_dict() for i in issues],
        "n_issues": len(issues),
        "n_errors": len(errors),
        "n_warnings": sum(1 for i in issues if i.severity == "warning"),
    }
