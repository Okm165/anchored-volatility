"""Structural validation of one split evaluation payload (models, checks, conditions)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from vol_core.audit import add_issue, emit
from vol_core.values import coerce_finite_float

from vol_eval.audits.common import missing_keys, non_bool_keys, strict_string_list, string_list
from vol_eval.config import MODEL_NAMES
from vol_eval.promotion import CHECK_KEYS, CONDITION_KEYS, conditions_from_checks

if TYPE_CHECKING:
    from vol_core.audit import AuditIssue


@dataclass(frozen=True, slots=True)
class SplitEvalView:
    """Validated structural view consumed by the statistical/consistency audits."""

    models: list[str]
    checks_valid: bool
    checks: Mapping[str, Any]


_REQUIRED_EVAL_KEYS: tuple[str, ...] = (
    "models",
    "qlike",
    "calibration",
    "dm_hln",
    "mcs",
    "checks",
    "conditions",
    "n",
    "date_min",
    "date_max",
    "dm_alpha",
    "dm_horizon",
    "news_zero_fraction",
    "calm_net_over_anchor_ratio",
)


def audit_calibration(split_name: str, model: str, cal: Mapping[str, Any]) -> list[AuditIssue]:
    issues: list[AuditIssue] = []
    for msg in string_list(cal.get("anomalies", [])):
        emit(issues, f"{split_name}_{model}_calibration", 1, msg, severity="warning")
    mean_ratio = cal.get("mean_ratio_y_over_h", 1.0)
    ratio_val = coerce_finite_float(mean_ratio)
    if ratio_val is None or not 0.05 <= ratio_val <= 2.0:
        emit(
            issues,
            f"{split_name}_{model}_bias",
            1,
            f"mean y/h ratio {mean_ratio} outside [0.05,2.0]",
            severity="warning",
        )
    return issues


def _audit_models(split_name: str, ev: Mapping[str, Any], issues: list[AuditIssue]) -> list[str]:
    parsed_models = strict_string_list(ev.get("models", []))
    models: list[str] = []
    if parsed_models is None:
        add_issue(
            issues,
            f"{split_name}_invalid_models_list",
            f"{split_name} evaluation models field must be a list of model names",
        )
    else:
        models = parsed_models
        if len(set(models)) != len(models):
            add_issue(
                issues,
                f"{split_name}_invalid_models_list",
                f"{split_name} evaluation models list contains duplicates: {models}",
            )
        unknown = sorted(set(models) - set(MODEL_NAMES))
        if unknown:
            add_issue(
                issues,
                f"{split_name}_invalid_models_list",
                f"{split_name} evaluation models list contains unknown models: {unknown}",
                count=len(unknown),
            )
    for required_model in MODEL_NAMES:
        if required_model not in models:
            add_issue(
                issues,
                f"{split_name}_required_model_missing",
                f"{split_name} evaluation models list is missing {required_model}",
            )
    return models


def _audit_calibration_payload(
    split_name: str, ev: Mapping[str, Any], models: list[str], issues: list[AuditIssue]
) -> None:
    if "calibration" not in ev or not isinstance(ev.get("calibration"), Mapping):
        detail = (
            f"{split_name} evaluation payload is missing calibration"
            if "calibration" not in ev
            else f"{split_name} evaluation calibration payload is not an object"
        )
        add_issue(issues, f"{split_name}_calibration_missing_or_invalid", detail)
        return
    calibration = ev["calibration"]
    for model in models:
        if model not in calibration:
            add_issue(
                issues,
                f"{split_name}_{model}_calibration_missing_or_invalid",
                f"{split_name} evaluation calibration is missing model {model}",
            )
    calibration = cast("Mapping[str, object]", ev["calibration"])
    for model, cal_obj in calibration.items():
        if not isinstance(cal_obj, Mapping):
            add_issue(
                issues,
                f"{split_name}_{model}_calibration_missing_or_invalid",
                f"{split_name} calibration entry for {model} is not an object",
            )
            continue
        cal = cast("Mapping[str, Any]", cal_obj)
        if strict_string_list(cal.get("anomalies"), allow_tuple=False) is None:
            add_issue(
                issues,
                f"{split_name}_{model}_calibration_missing_or_invalid",
                f"{split_name} calibration entry for {model} has malformed anomalies",
            )
        if coerce_finite_float(cal.get("mean_ratio_y_over_h")) is None:
            add_issue(
                issues,
                f"{split_name}_{model}_calibration_missing_or_invalid",
                f"{split_name} calibration entry for {model} has invalid mean_ratio_y_over_h",
            )
        issues.extend(audit_calibration(split_name, model, cal))


def _bool_mapping_payload(
    split_name: str,
    ev: Mapping[str, Any],
    key: str,
    required_keys: tuple[str, ...],
    issues: list[AuditIssue],
) -> tuple[Mapping[str, Any] | None, bool]:
    """Validate an optional mapping of booleans, emitting the standard code on failure."""
    raw = ev.get(key, {})
    if not isinstance(raw, Mapping):
        add_issue(
            issues,
            f"{split_name}_{key}_missing_or_invalid",
            f"{split_name} evaluation {key} payload is not an object",
        )
        return None, False
    raw_map = cast("Mapping[str, Any]", raw)
    missing = missing_keys(raw_map, required_keys)
    nonbool = non_bool_keys(raw_map, required_keys)
    if missing or nonbool:
        add_issue(
            issues,
            f"{split_name}_{key}_missing_or_invalid",
            f"{split_name} evaluation {key} payload is malformed "
            f"(missing={missing}, non_bool={nonbool})",
            count=len(missing) + len(nonbool),
        )
        return raw_map, False
    return raw_map, True


def _audit_checks(
    split_name: str,
    ev: Mapping[str, Any],
    models: list[str],
    issues: list[AuditIssue],
    *,
    calm_degradation_max: float,
) -> tuple[bool, Mapping[str, Any]]:
    checks, valid = _bool_mapping_payload(split_name, ev, "checks", CHECK_KEYS, issues)
    if checks is None:
        return False, {}
    if not valid:
        return False, checks
    nz = coerce_finite_float(ev.get("news_zero_fraction"))
    if nz is None or not 0.0 <= nz <= 1.0:
        add_issue(
            issues,
            f"{split_name}_news_zero_fraction_invalid",
            f"{split_name} evaluation news_zero_fraction is missing/invalid: "
            f"{ev.get('news_zero_fraction')!r}",
        )
    elif checks["news_coverage_sufficient"] is not (nz <= 0.5):
        add_issue(
            issues,
            f"{split_name}_checks_news_coverage_mismatch",
            f"{split_name} checks.news_coverage_sufficient="
            f"{checks['news_coverage_sufficient']} disagrees with news_zero_fraction={nz}",
        )
    calm_ratio = coerce_finite_float(ev.get("calm_net_over_anchor_ratio"))
    if calm_ratio is None or calm_ratio <= 0.0:
        add_issue(
            issues,
            f"{split_name}_calm_ratio_invalid",
            f"{split_name} evaluation calm_net_over_anchor_ratio is missing/invalid: "
            f"{ev.get('calm_net_over_anchor_ratio')!r}",
        )
    elif checks["net_calm_guardrail"] is not (calm_ratio <= 1.0 + calm_degradation_max):
        add_issue(
            issues,
            f"{split_name}_checks_calm_guardrail_mismatch",
            f"{split_name} checks.net_calm_guardrail={checks['net_calm_guardrail']} "
            f"disagrees with calm ratio {calm_ratio}",
        )
    if not checks["net_calm_guardrail"]:
        emit(
            issues,
            f"{split_name}_calm_guardrail_failed",
            1,
            f"net calm-regime QLIKE ratio vs anchor = {ev.get('calm_net_over_anchor_ratio')} "
            f"(> {1.0 + calm_degradation_max})",
            severity="warning",
        )
    return True, checks


def _audit_conditions(
    split_name: str,
    ev: Mapping[str, Any],
    checks: Mapping[str, Any],
    issues: list[AuditIssue],
    *,
    checks_valid: bool,
    models: list[str],
) -> None:
    raw, valid = _bool_mapping_payload(split_name, ev, "conditions", CONDITION_KEYS, issues)
    if raw is None or not valid:
        return
    c_net, c_keep = (raw[k] for k in ("net", "keep_anchor"))
    if c_keep != (not c_net):
        add_issue(
            issues,
            f"{split_name}_conditions_keep_anchor_inconsistent",
            f"{split_name} keep_anchor is not the boolean negation of net promotion",
        )
    if checks_valid:
        expected = conditions_from_checks(checks)
        mismatched = [k for k in CONDITION_KEYS if raw.get(k) is not expected[k]]
        emit(
            issues,
            f"{split_name}_conditions_checks_mismatch",
            len(mismatched),
            f"{split_name} evaluation conditions disagree with checks for {mismatched}",
        )


def audit_split_structure(
    split_name: str,
    ev: Mapping[str, Any],
    *,
    calm_degradation_max: float = 0.01,
) -> tuple[list[AuditIssue], SplitEvalView]:
    """Validate models/calibration/checks/conditions payload structure."""
    issues: list[AuditIssue] = []
    missing = missing_keys(ev, _REQUIRED_EVAL_KEYS)
    emit(
        issues,
        f"{split_name}_eval_missing_required_keys",
        len(missing),
        f"{split_name} evaluation payload missing required keys: {missing}",
        examples=missing[:10],
    )
    models = _audit_models(split_name, ev, issues)
    _audit_calibration_payload(split_name, ev, models, issues)
    checks_valid, checks = _audit_checks(
        split_name, ev, models, issues, calm_degradation_max=calm_degradation_max
    )
    _audit_conditions(split_name, ev, checks, issues, checks_valid=checks_valid, models=models)
    return issues, SplitEvalView(
        models=models, checks_valid=checks_valid, checks=checks if checks_valid else {}
    )
