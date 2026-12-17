"""Statistical consistency audits of split evaluation payloads (MCS, DM-HLN, warnings)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from vol_core.audit import add_issue, emit
from vol_core.validation import is_strict_int
from vol_core.values import coerce_finite_float

from vol_eval.audits.common import strict_string_list, string_list
from vol_eval.promotion import DM_CHECK_KEYS

if TYPE_CHECKING:
    from vol_core.audit import AuditIssue

    from vol_eval.audits.post_model_payload import SplitEvalView


def _mcs_problem(mcs: Mapping[str, Any], models: list[str]) -> tuple[str | None, list[str] | None]:
    inc = strict_string_list(mcs.get("included"))
    if inc is None:
        return "included model list is malformed", None
    exc = strict_string_list(mcs.get("excluded"))
    if exc is None:
        return "excluded model list is malformed", None
    pvalues = mcs.get("pvalues")
    if not isinstance(pvalues, Mapping):
        return "pvalues mapping is missing or malformed", None
    pvalues_map = cast("Mapping[str, Any]", pvalues)
    if (
        len(inc) != len(set(inc))
        or len(exc) != len(set(exc))
        or set(inc) & set(exc)
        or set(inc) | set(exc) != set(models)
    ):
        return "included/excluded lists are not a disjoint partition of models", None
    bad_models = [
        model
        for model in models
        if (pv := coerce_finite_float(pvalues_map.get(model))) is None or not 0.0 <= pv <= 1.0
    ]
    if bad_models:
        return f"pvalues missing/invalid for models {bad_models}", None
    if set(pvalues_map.keys()) != set(models):
        return "pvalues keys do not match evaluation models", None
    return None, inc


def _mcs_config_problem(mcs: Mapping[str, Any]) -> str | None:
    size = coerce_finite_float(mcs.get("size"))
    if size is None or not 0.0 < size < 1.0:
        return "size outside (0,1) or missing"
    for key in ("reps", "block_size"):
        value = mcs.get(key)
        if not is_strict_int(value) or value < 1:
            return f"{key} is missing or not a positive integer"
    if mcs.get("method") not in {"r", "max"}:
        return "method is missing or invalid"
    if mcs.get("bootstrap") != "cbb":
        return "bootstrap is missing or not 'cbb'"
    seed = mcs.get("seed")
    if not is_strict_int(seed) or seed < 0:
        return "seed is missing or invalid"
    return None


def _audit_mcs_payload(
    split_name: str,
    ev: Mapping[str, Any],
    view: SplitEvalView,
    issues: list[AuditIssue],
    expected_mcs: Mapping[str, Any] | None = None,
) -> None:
    mcs = ev.get("mcs")
    if not isinstance(mcs, Mapping):
        add_issue(
            issues,
            f"{split_name}_mcs_failed",
            f"{split_name} MCS evaluation payload is missing or not an object",
        )
        return
    mcs_map = cast("Mapping[str, Any]", mcs)
    if mcs_map.get("ok") is not True:
        add_issue(
            issues,
            f"{split_name}_mcs_failed",
            f"{split_name} MCS evaluation did not complete: "
            f"{mcs_map.get('error', 'unknown error')}",
        )
        return
    problem, included = _mcs_problem(mcs_map, view.models)
    if problem is not None:
        add_issue(
            issues,
            f"{split_name}_mcs_payload_invalid",
            f"{split_name} MCS payload is malformed: {problem}",
        )
        return
    config_problem = _mcs_config_problem(mcs_map)
    if config_problem is None and expected_mcs is not None:
        for key, expected in expected_mcs.items():
            if mcs_map.get(key) != expected:
                config_problem = (
                    f"config mismatch for {key}: payload={mcs_map.get(key)!r} expected={expected!r}"
                )
                break
    if config_problem is not None:
        add_issue(
            issues,
            f"{split_name}_mcs_payload_invalid",
            f"{split_name} MCS configuration invalid: {config_problem}",
        )
    if not view.checks_valid or included is None:
        return
    included_set = set(included)
    expected_membership = {
        "mcs_ok": True,
        "anchor_excluded_mcs": "anchor" not in included_set,
        "net_in_mcs": "net" in included_set,
    }
    mismatched = [
        key for key, expected in expected_membership.items() if view.checks.get(key) is not expected
    ]
    emit(
        issues,
        f"{split_name}_checks_mcs_mismatch",
        len(mismatched),
        f"{split_name} evaluation checks disagree with MCS included set for {mismatched}",
    )


def _audit_dm_header(
    split_name: str,
    ev: Mapping[str, Any],
    issues: list[AuditIssue],
    *,
    expected_dm_alpha: float | None,
    expected_dm_horizon: int | None,
) -> tuple[Mapping[str, Any], float, int] | None:
    dm_raw = ev.get("dm_hln")
    if not isinstance(dm_raw, Mapping):
        add_issue(
            issues,
            f"{split_name}_dm_hln_missing_or_invalid",
            f"{split_name} evaluation dm_hln payload is missing or not an object",
        )
        return None
    dm_map = cast("Mapping[str, Any]", dm_raw)
    alpha = coerce_finite_float(ev.get("dm_alpha"))
    if alpha is None or not 0.0 < alpha < 1.0:
        add_issue(
            issues,
            f"{split_name}_dm_alpha_invalid",
            f"{split_name} evaluation dm_alpha is missing or invalid: {ev.get('dm_alpha')!r}",
        )
        return None
    if expected_dm_alpha is not None and not math.isclose(alpha, expected_dm_alpha):
        emit(
            issues,
            f"{split_name}_dm_alpha_mismatch",
            1,
            f"{split_name} evaluation dm_alpha={alpha} != expected {expected_dm_alpha}",
        )
    horizon_raw = ev.get("dm_horizon")
    if not is_strict_int(horizon_raw) or horizon_raw < 1:
        emit(
            issues,
            f"{split_name}_dm_horizon_invalid",
            1,
            f"{split_name} evaluation dm_horizon is missing or invalid: {horizon_raw!r}",
        )
        return (dm_map, alpha, 1)
    if expected_dm_horizon is not None and horizon_raw != expected_dm_horizon:
        emit(
            issues,
            f"{split_name}_dm_horizon_mismatch",
            1,
            f"{split_name} evaluation dm_horizon={horizon_raw} != expected {expected_dm_horizon}",
        )
    return (dm_map, alpha, horizon_raw)


def _audit_dm_pairs(
    split_name: str,
    dm_raw: Mapping[str, Any],
    alpha: float,
    horizon: int,
    view: SplitEvalView,
    issues: list[AuditIssue],
) -> None:
    missing_pairs: list[str] = []
    failed_pairs: list[str] = []
    dm_mismatch: list[str] = []
    for pair, check_key in DM_CHECK_KEYS:
        left, right = pair.split("_vs_", 1)
        in_view = left in view.models and right in view.models
        entry = dm_raw.get(pair) if in_view else None
        if not isinstance(entry, Mapping):
            if in_view:
                missing_pairs.append(pair)
            if view.checks_valid and view.checks.get(check_key) is True:
                dm_mismatch.append(check_key)
            continue
        entry_map = cast("Mapping[str, Any]", entry)
        ok = entry_map.get("ok") is True
        mean_diff = coerce_finite_float(entry_map.get("mean_loss_diff"))
        pval = coerce_finite_float(entry_map.get("p_value"))
        if not ok:
            failed_pairs.append(pair)
        entry_horizon = entry_map.get("horizon")
        if ok and (
            mean_diff is None
            or pval is None
            or not 0.0 <= pval <= 1.0
            or not is_strict_int(entry_horizon)
            or entry_horizon != horizon
        ):
            failed_pairs.append(pair)
        expected_sig = (
            ok
            and mean_diff is not None
            and mean_diff < 0.0
            and pval is not None
            and 0.0 <= pval <= 1.0
            and pval < alpha
        )
        if view.checks_valid and view.checks.get(check_key) is not expected_sig:
            dm_mismatch.append(check_key)
    emit(
        issues,
        f"{split_name}_dm_pairs_missing",
        len(missing_pairs),
        f"{split_name} evaluation dm_hln payload is missing pairs: {missing_pairs}",
        examples=missing_pairs,
    )
    emit(
        issues,
        f"{split_name}_dm_pairs_failed",
        len(failed_pairs),
        f"{split_name} evaluation DM-HLN pairs failed or malformed: {failed_pairs}",
        examples=sorted(set(failed_pairs)),
    )
    if dm_mismatch and view.checks_valid:
        add_issue(
            issues,
            f"{split_name}_checks_dm_mismatch",
            f"{split_name} evaluation DM-HLN checks disagree with dm_hln payload for {dm_mismatch}",
            count=len(dm_mismatch),
        )


def _audit_dm_consistency(
    split_name: str,
    ev: Mapping[str, Any],
    view: SplitEvalView,
    issues: list[AuditIssue],
    *,
    expected_dm_alpha: float | None = None,
    expected_dm_horizon: int | None = None,
) -> None:
    parsed = _audit_dm_header(
        split_name,
        ev,
        issues,
        expected_dm_alpha=expected_dm_alpha,
        expected_dm_horizon=expected_dm_horizon,
    )
    if parsed is None:
        return
    dm_raw, alpha, horizon = parsed
    _audit_dm_pairs(split_name, dm_raw, alpha, horizon, view, issues)


def _audit_warnings(split_name: str, ev: Mapping[str, Any], issues: list[AuditIssue]) -> None:
    sv = ev.get("seed_variance")
    if isinstance(sv, Mapping):
        sv_map = cast("Mapping[str, Any]", sv)
        for msg in string_list(sv_map.get("anomalies", [])):
            emit(issues, f"{split_name}_seed_variance", 1, msg, severity="warning")
    qlike = ev.get("qlike", {})
    if not isinstance(qlike, Mapping):
        add_issue(
            issues,
            f"{split_name}_qlike_missing_or_invalid",
            f"{split_name} evaluation qlike payload is not an object",
        )
    else:
        qlike_map = cast("Mapping[str, Any]", qlike)
        if all(k in qlike_map for k in ("net", "anchor")):
            q3 = coerce_finite_float(qlike_map["net"])
            q0 = coerce_finite_float(qlike_map["anchor"])
            if q3 is not None and q0 is not None and q3 > q0 * 1.05 and q3 - q0 > 0.0001:
                emit(
                    issues,
                    f"{split_name}_net_worse_than_anchor",
                    1,
                    f"net QLIKE {q3:.5f} is >5% worse than the anchor {q0:.5f}",
                    severity="warning",
                )
    nz = coerce_finite_float(ev.get("news_zero_fraction"))
    if nz is not None and nz > 0.5:
        emit(
            issues,
            f"{split_name}_news_coverage_insufficient",
            1,
            f"{nz:.1%} of {split_name} OOF sessions have has_news=0; net-vs-anchor comparisons may "
            "be statistically underpowered because historical news coverage does not "
            "span the split",
            severity="warning",
        )


def audit_split_statistics(
    split_name: str,
    ev: Mapping[str, Any],
    view: SplitEvalView,
    *,
    expected_mcs: Mapping[str, Any] | None = None,
    expected_dm_alpha: float | None = None,
    expected_dm_horizon: int | None = None,
) -> list[AuditIssue]:
    """Cross-check MCS/DM payloads against checks and flag QLIKE/coverage anomalies."""
    issues: list[AuditIssue] = []
    _audit_mcs_payload(split_name, ev, view, issues, expected_mcs=expected_mcs)
    _audit_dm_consistency(
        split_name,
        ev,
        view,
        issues,
        expected_dm_alpha=expected_dm_alpha,
        expected_dm_horizon=expected_dm_horizon,
    )
    _audit_warnings(split_name, ev, issues)
    return issues
