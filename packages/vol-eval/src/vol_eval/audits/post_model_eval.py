"""Post-model evaluation consistency: OOF cross-checks, training summary and verdict coherence."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import polars as pl
from vol_core.audit import Severity, add_issue, issue
from vol_core.validation import is_strict_int
from vol_core.values import coerce_finite_float

from vol_eval.audits.common import numeric_float_array, safe_int, string_list
from vol_eval.audits.post_model_payload import audit_split_structure
from vol_eval.audits.post_model_stats import audit_split_statistics
from vol_eval.losses import patton_qlike
from vol_eval.promotion import KEEP_VERDICT, PROMOTE_VERDICT, verdict_from_conditions

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vol_core.audit import AuditIssue


def _audit_eval_counts(
    split_name: str, ev: Mapping[str, Any], sub: pl.DataFrame, issues: list[AuditIssue]
) -> None:
    if "n" in ev:
        raw_n = ev.get("n")
        if not is_strict_int(raw_n) or raw_n != sub.height:
            add_issue(
                issues,
                f"{split_name}_eval_n_mismatch",
                f"{split_name} evaluation n={raw_n!r} != OOF rows {sub.height}",
            )
    for key, agg in (("date_min", "min"), ("date_max", "max")):
        if key in ev and ev.get(key) is not None and "session_date" in sub.columns:
            try:
                raw_dates = sub.get_column("session_date")
                actual = str(raw_dates.min() if agg == "min" else raw_dates.max())
            except Exception as exc:
                actual = f"<unreadable: {type(exc).__name__}>"
            if str(ev.get(key)) != actual:
                add_issue(
                    issues,
                    f"{split_name}_eval_date_range_mismatch",
                    f"{split_name} evaluation {key}={ev.get(key)!r} != OOF {actual}",
                )


def _audit_qlike_model(
    split_name: str,
    model: str,
    reported: object,
    y: np.ndarray | None,
    sub: pl.DataFrame,
    issues: list[AuditIssue],
) -> None:
    col = f"pred_{model}"
    if col not in sub.columns:
        add_issue(
            issues,
            f"{split_name}_eval_qlike_model_missing_in_oof",
            f"{split_name} evaluation reports QLIKE for {model} but OOF has no {col}",
        )
        return
    pred = numeric_float_array(sub, col)
    if y is None or pred is None or y.shape != pred.shape:
        add_issue(
            issues,
            f"{split_name}_eval_qlike_oof_predictions_invalid",
            f"{split_name} cannot recompute evaluation QLIKE for {model} from malformed OOF",
        )
        return
    valid = np.isfinite(y) & np.isfinite(pred) & (y > 0.0) & (pred > 0.0)
    if not np.all(valid):
        add_issue(
            issues,
            f"{split_name}_eval_qlike_oof_predictions_invalid",
            f"{split_name} OOF predictions/targets for {model} are non-finite or non-positive",
            count=int(np.sum(~valid)),
        )
        return
    actual_qlike = float(np.mean(patton_qlike(y, pred)))
    rep_val = coerce_finite_float(reported)
    if rep_val is None:
        add_issue(
            issues,
            f"{split_name}_eval_qlike_invalid",
            f"{split_name} evaluation QLIKE for {model} is invalid: {reported!r}",
        )
    elif not math.isclose(actual_qlike, rep_val, rel_tol=1e-09, abs_tol=1e-12):
        add_issue(
            issues,
            f"{split_name}_eval_qlike_mismatch",
            f"{split_name} evaluation QLIKE for {model}={rep_val:.10g} != "
            f"recomputed OOF QLIKE {actual_qlike:.10g}",
        )


def _audit_eval_qlike(
    split_name: str, ev: Mapping[str, Any], sub: pl.DataFrame, issues: list[AuditIssue]
) -> None:
    if "qlike" not in ev or not isinstance(ev.get("qlike"), Mapping):
        detail = (
            f"{split_name} evaluation payload is missing qlike"
            if "qlike" not in ev
            else f"{split_name} evaluation qlike payload is not an object"
        )
        add_issue(issues, f"{split_name}_eval_qlike_invalid", detail)
        return
    qlike = cast("Mapping[str, Any]", ev["qlike"])
    raw_models: object = ev.get("models", [])
    eval_models = (
        [str(m) for m in cast("list[object] | tuple[object, ...]", raw_models)]
        if isinstance(raw_models, (list, tuple))
        else []
    )
    for model in eval_models:
        if model not in qlike:
            add_issue(
                issues,
                f"{split_name}_eval_qlike_model_missing",
                f"{split_name} evaluation qlike is missing model {model}",
            )
    if "y_rv" not in sub.columns or "session_date" not in sub.columns:
        add_issue(
            issues,
            f"{split_name}_eval_qlike_oof_predictions_invalid",
            f"{split_name} OOF is missing y_rv/session_date needed to recompute QLIKE",
        )
        return
    y = numeric_float_array(sub, "y_rv")
    for model, reported in qlike.items():
        _audit_qlike_model(split_name, model, reported, y, sub, issues)


def audit_oof_eval_consistency(oof: pl.DataFrame, split_name: str, ev: object) -> list[AuditIssue]:
    """Cross-check evaluation payload counts/ranges/QLIKE against OOF rows."""
    out: list[AuditIssue] = []
    if not isinstance(ev, Mapping):
        add_issue(
            out,
            f"{split_name}_invalid_eval_payload",
            f"{split_name} evaluation payload is not an object",
        )
        return out
    payload = cast("Mapping[str, Any]", ev)
    if payload.get("ok") is not True or oof.height == 0:
        return out
    if "split" not in oof.columns or oof.schema.get("split") != pl.String:
        return out
    sub = oof.filter(pl.col("split") == split_name)
    if sub.height == 0:
        return out
    _audit_eval_counts(split_name, payload, sub, out)
    _audit_eval_qlike(split_name, payload, sub, out)
    return out


def _audit_fold_seed_coverage(
    fold_records: Sequence[object],
    summary: Mapping[str, Any],
    issues: list[AuditIssue],
) -> None:
    expected_ids = {
        str(rec_map.get("fold_id"))
        for rec in fold_records
        if isinstance(rec, Mapping)
        and (rec_map := cast("Mapping[str, Any]", rec)).get("fold_id") is not None
    }
    fold_counts: object = summary.get("fold_seed_counts")
    if not isinstance(fold_counts, Mapping) or not fold_counts:
        add_issue(
            issues,
            "training_fold_seed_counts_missing",
            "final cross-attention model training audit summary lacks fold_seed_counts",
        )
        return
    got_ids = set(cast("Mapping[str, Any]", fold_counts))
    if got_ids != expected_ids:
        missing_f = sorted(expected_ids - got_ids)[:5]
        extra_f = sorted(got_ids - expected_ids)[:5]
        add_issue(
            issues,
            "training_fold_coverage_mismatch",
            "training seed diagnostics fold_ids do not match fold_records "
            f"(missing={missing_f}, extra={extra_f})",
            count=len(expected_ids ^ got_ids),
        )


def _replay_training_audit_issues(
    training_audit: Mapping[str, Any], issues: list[AuditIssue]
) -> None:
    raw_issues: object = training_audit.get("issues", [])
    if not isinstance(raw_issues, (list, tuple)):
        add_issue(
            issues,
            "invalid_training_audit_payload",
            "Training diagnostics audit issues payload is not a list",
        )
        issue_items: list[object] = []
    else:
        issue_items = list(cast("list[object] | tuple[object, ...]", raw_issues))
    for item in issue_items:
        if not isinstance(item, Mapping):
            add_issue(
                issues,
                "invalid_training_audit_issue",
                "Training diagnostics audit contains a non-object issue entry",
                severity="warning",
            )
            continue
        item_map = cast("Mapping[str, Any]", item)
        severity_raw: object = item_map.get("severity", "warning")
        if severity_raw not in ("error", "warning", "info"):
            severity_raw = "warning"
        severity: Severity = severity_raw
        add_issue(
            issues,
            str(item_map.get("code", "training_issue")),
            str(item_map.get("detail", "")),
            severity=severity,
            count=max(0, safe_int(item_map.get("count", 1), default=1)),
            examples=string_list(item_map.get("examples")) or None,
        )
    if training_audit.get("passed") is False:
        add_issue(
            issues, "training_audit_failed", "Training diagnostics audit reported passed=False"
        )


def _audit_training_presence(
    oof: pl.DataFrame,
    training_audit: Mapping[str, Any],
    fold_records: Sequence[object] | None,
    issues: list[AuditIssue],
) -> None:
    summary: object = training_audit.get("summary", {})
    summary_map: Mapping[str, Any] = (
        cast("Mapping[str, Any]", summary)
        if isinstance(summary, Mapping)
        else cast("Mapping[str, Any]", {})
    )
    if safe_int(summary_map.get("n_seed_runs", 0), default=0) == 0:
        add_issue(
            issues,
            "final_model_no_training_diagnostics",
            "final cross-attention model has no seed training diagnostics recorded",
        )
    if oof.height > 0 and "pred_net" not in oof.columns:
        add_issue(
            issues,
            "final_model_oof_missing",
            "final cross-attention model is missing pred_net in OOF",
        )
    if fold_records is not None:
        _audit_fold_seed_coverage(fold_records, summary_map, issues)


def audit_training_summary(
    oof: pl.DataFrame,
    training_audit: object,
    *,
    fold_records: Sequence[object] | None = None,
) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    if not isinstance(training_audit, Mapping):
        return [
            issue(
                "invalid_training_audit_payload",
                "error",
                1,
                "Training diagnostics audit payload is not an object",
            )
        ]
    audit_map = cast("Mapping[str, Any]", training_audit)
    _replay_training_audit_issues(audit_map, issues)
    _audit_training_presence(oof, audit_map, fold_records, issues)
    return issues


def _conditions(ev: Mapping[str, Any]) -> Mapping[str, Any]:
    cond = ev.get("conditions", {})
    if isinstance(cond, Mapping):
        return cast("Mapping[str, Any]", cond)
    return cast("Mapping[str, Any]", {})


def _audit_promoted_verdict(
    verdict_value: str,
    dev_payload: Mapping[str, Any],
    lock_payload: Mapping[str, Any],
    issues: list[AuditIssue],
) -> None:
    if not (dev_payload.get("ok") is True and lock_payload.get("ok") is True):
        add_issue(
            issues,
            "verdict_without_both_splits",
            f"verdict {verdict_value} emitted while dev or lockbox evaluation is unavailable",
        )
    for split_name, ev in (("dev", dev_payload), ("lockbox", lock_payload)):
        if _conditions(ev).get("net") is not True:
            add_issue(
                issues,
                f"verdict_inconsistent_{split_name}",
                f"verdict {verdict_value} but {split_name} net promotion condition is false",
            )


def audit_verdict_coherence(
    verdict: object,
    dev_eval: object,
    lockbox_eval: object,
    issues: list[AuditIssue],
) -> list[AuditIssue]:
    """Return verdict-consistency issues without mutating ``issues``.

    ``issues`` is read-only context used to detect an already-flagged
    net-to-anchor collapse.  Returned ordering matches the historic aggregation
    order (direct consistency checks first, then promoted-verdict checks) so
    deterministic audit payloads remain stable.
    """
    if not isinstance(verdict, Mapping):
        return [issue("invalid_verdict_payload", "error", 1, "verdict payload is not an object")]
    verdict_map = cast("Mapping[str, Any]", verdict)
    verdict_value = cast("object", verdict_map.get("verdict", ""))
    allowed = {PROMOTE_VERDICT, KEEP_VERDICT}
    if not isinstance(verdict_value, str) or verdict_value not in allowed:
        return [
            issue("invalid_verdict_value", "error", 1, f"Unknown verdict value: {verdict_value!r}")
        ]
    dev_payload: Mapping[str, Any] = (
        cast("Mapping[str, Any]", dev_eval)
        if isinstance(dev_eval, Mapping)
        else cast("Mapping[str, Any]", {})
    )
    lock_payload: Mapping[str, Any] = (
        cast("Mapping[str, Any]", lockbox_eval)
        if isinstance(lockbox_eval, Mapping)
        else cast("Mapping[str, Any]", {})
    )
    direct: list[AuditIssue] = []
    expected_verdict = verdict_from_conditions(
        dev_ok=dev_payload.get("ok") is True,
        lockbox_ok=lock_payload.get("ok") is True,
        dev_conditions=_conditions(dev_payload),
        lockbox_conditions=_conditions(lock_payload),
    )
    for key, expected in (
        ("dev_conditions", dict(_conditions(dev_payload))),
        ("lockbox_conditions", dict(_conditions(lock_payload))),
        ("dev_checks", dev_payload.get("checks", {})),
        ("lockbox_checks", lock_payload.get("checks", {})),
    ):
        if key in verdict_map and verdict_map.get(key) != expected:
            add_issue(
                direct,
                f"verdict_{key}_mismatch",
                f"verdict {key} disagrees with evaluation payload",
            )
    if verdict_value == PROMOTE_VERDICT:
        for key in ("dev_conditions", "lockbox_conditions", "dev_checks", "lockbox_checks"):
            if key not in verdict_map:
                add_issue(
                    direct, f"verdict_{key}_missing", f"promoted verdict payload is missing {key}"
                )
    if verdict_value != expected_verdict:
        add_issue(
            direct,
            "verdict_inconsistent_with_conditions",
            f"verdict {verdict_value} disagrees with deterministic condition "
            f"outcome {expected_verdict}",
        )
    if verdict_value == PROMOTE_VERDICT and any(
        "net_collapsed_to_" in item.code for item in issues
    ):
        add_issue(
            direct,
            "promoted_net_collapsed_to_anchor",
            "PROMOTE_NET emitted while net OOF is identical to the anchor",
        )
    promoted: list[AuditIssue] = []
    if verdict_value == PROMOTE_VERDICT:
        _audit_promoted_verdict(verdict_value, dev_payload, lock_payload, promoted)
    return [*direct, *promoted]


def audit_split_eval(
    split_name: str,
    ev: Mapping[str, Any],
    *,
    calm_degradation_max: float = 0.01,
    expected_mcs: Mapping[str, Any] | None = None,
    expected_dm_alpha: float | None = None,
    expected_dm_horizon: int | None = None,
) -> list[AuditIssue]:
    """Run structural and statistical audits for one OOF split evaluation payload."""
    ev_obj = cast("object", ev)
    if not isinstance(ev_obj, Mapping) or cast("Mapping[str, Any]", ev_obj).get("ok") is not True:
        return [issue(f"{split_name}_missing_oof", "error", 1, "OOF split unavailable")]
    structure_issues, view = audit_split_structure(
        split_name, ev, calm_degradation_max=calm_degradation_max
    )
    stats_issues = audit_split_statistics(
        split_name,
        ev,
        view,
        expected_mcs=expected_mcs,
        expected_dm_alpha=expected_dm_alpha,
        expected_dm_horizon=expected_dm_horizon,
    )
    return [*structure_issues, *stats_issues]
