"""Post-model anomaly audit coordinator across OOF, seed ensembles and verdicts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from vol_core.audit import add_issue

from vol_eval.audits.post_model_eval import (
    audit_oof_eval_consistency,
    audit_split_eval,
    audit_training_summary,
    audit_verdict_coherence,
)
from vol_eval.audits.post_model_folds import (
    audit_oof_base,
    audit_oof_dates,
    audit_oof_fold_reconciliation,
    audit_split_date_range,
)
from vol_eval.audits.post_model_oof import (
    audit_fold_news_support,
    audit_net_collapse,
    audit_net_seed_columns,
    audit_oof_input_features,
    audit_prediction_columns,
    audit_y_targets,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    import polars as pl
    from vol_core.audit import AuditIssue

    from vol_eval.audits.common import PostModelAuditResult


def _eval_payload(value: object, split_name: str, issues: list[AuditIssue]) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return cast("Mapping[str, Any]", value)
    add_issue(
        issues,
        f"invalid_{split_name}_eval_payload",
        f"{split_name} evaluation payload is not an object",
    )
    return {}


def audit_oof_post_model(
    oof: pl.DataFrame,
    dev_eval: Mapping[str, Any],
    lockbox_eval: Mapping[str, Any],
    training_audit: Mapping[str, Any],
    verdict: Mapping[str, Any],
    *,
    eta_half_width: float = 8.0,
    expected_seeds: Sequence[int] | None = None,
    dev_period: tuple[str, str] | None = None,
    lockbox_period: tuple[str, str] | None = None,
    fold_records: Sequence[Mapping[str, Any]] | None = None,
    calm_degradation_max: float = 0.01,
    mcs_config: Mapping[str, Any] | None = None,
    dm_alpha: float | None = None,
    dm_horizon: int | None = None,
) -> PostModelAuditResult:
    """Aggregate model-land anomaly checks (calibration, collapse, guardrails, tails)."""
    issues: list[AuditIssue] = []
    issues.extend(audit_oof_base(oof))
    issues.extend(audit_oof_dates(oof))
    issues.extend(audit_oof_input_features(oof))
    if fold_records is not None:
        issues.extend(audit_oof_fold_reconciliation(oof, fold_records))
        issues.extend(audit_fold_news_support(fold_records))
    for split_name, period in (("dev", dev_period), ("lockbox", lockbox_period)):
        issues.extend(audit_split_date_range(oof, split_name, period))
    issues.extend(audit_y_targets(oof))
    issues.extend(audit_prediction_columns(oof, eta_half_width))
    issues.extend(audit_net_seed_columns(oof, expected_seeds))

    dev_payload = _eval_payload(dev_eval, "dev", issues)
    lock_payload = _eval_payload(lockbox_eval, "lockbox", issues)
    for split_name, payload in (("dev", dev_payload), ("lockbox", lock_payload)):
        issues.extend(
            audit_split_eval(
                split_name,
                payload,
                calm_degradation_max=calm_degradation_max,
                expected_mcs=mcs_config,
                expected_dm_alpha=dm_alpha,
                expected_dm_horizon=dm_horizon,
            )
        )
        issues.extend(audit_oof_eval_consistency(oof, split_name, payload))
    issues.extend(audit_training_summary(oof, training_audit, fold_records=fold_records))
    issues.extend(audit_net_collapse(oof))
    issues.extend(audit_verdict_coherence(verdict, dev_payload, lock_payload, issues))
    errors = [i for i in issues if i.severity == "error"]
    return {
        "passed": len(errors) == 0,
        "issues": [i.to_dict() for i in issues],
        "n_issues": len(issues),
        "n_errors": len(errors),
        "n_warnings": sum(1 for i in issues if i.severity == "warning"),
    }
