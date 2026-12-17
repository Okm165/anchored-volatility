"""Statistical consistency audits of split evaluation payloads (MCS, DM-HLN, warnings)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from vol_core.audit import add_issue, emit
from vol_core.validation import is_strict_int
from vol_core.values import coerce_finite_float

from vol_eval.audits.common import strict_string_list, string_list
from vol_eval.promotion import DM_PAIR_KEY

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


def _audit_mcs_payload(
    split_name: str,
    ev: Mapping[str, Any],
    view: SplitEvalView,
    issues: list[AuditIssue],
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


def _audit_dm_consistency(
    split_name: str,
    ev: Mapping[str, Any],
    view: SplitEvalView,
    issues: list[AuditIssue],
) -> None:
    """Re-derive ``checks.net_beats_anchor`` from the raw ``dm_hln`` payload."""
    dm_raw = ev.get("dm_hln")
    alpha = coerce_finite_float(ev.get("dm_alpha"))
    horizon = ev.get("dm_horizon")
    if not isinstance(dm_raw, Mapping) or alpha is None or not is_strict_int(horizon):
        add_issue(
            issues,
            f"{split_name}_dm_hln_missing_or_invalid",
            f"{split_name} evaluation dm_hln/dm_alpha/dm_horizon payload is missing or malformed",
        )
        return
    claimed = view.checks.get("net_beats_anchor") if view.checks_valid else None
    entry = cast("Mapping[str, Any]", dm_raw).get(DM_PAIR_KEY)
    if not isinstance(entry, Mapping):
        add_issue(
            issues,
            f"{split_name}_dm_pairs_missing",
            f"{split_name} evaluation dm_hln payload is missing {DM_PAIR_KEY}",
            examples=[DM_PAIR_KEY],
        )
        expected_sig = False
    else:
        entry_map = cast("Mapping[str, Any]", entry)
        ok = entry_map.get("ok") is True
        mean_diff = coerce_finite_float(entry_map.get("mean_loss_diff"))
        pval = coerce_finite_float(entry_map.get("p_value"))
        pval_valid = pval is not None and 0.0 <= pval <= 1.0
        entry_horizon = entry_map.get("horizon")
        if not (
            ok
            and mean_diff is not None
            and pval_valid
            and is_strict_int(entry_horizon)
            and entry_horizon == horizon
        ):
            add_issue(
                issues,
                f"{split_name}_dm_pairs_failed",
                f"{split_name} evaluation DM-HLN {DM_PAIR_KEY} failed or is malformed",
                examples=[DM_PAIR_KEY],
            )
        expected_sig = (
            ok
            and mean_diff is not None
            and mean_diff < 0.0
            and pval is not None
            and pval_valid
            and pval < alpha
        )
    if view.checks_valid and claimed is not expected_sig:
        add_issue(
            issues,
            f"{split_name}_checks_dm_mismatch",
            f"{split_name} evaluation checks.net_beats_anchor={claimed!r} disagrees with "
            f"dm_hln {DM_PAIR_KEY} payload",
        )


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
    split_name: str, ev: Mapping[str, Any], view: SplitEvalView
) -> list[AuditIssue]:
    """Cross-check MCS/DM payloads against checks and flag QLIKE/coverage anomalies."""
    issues: list[AuditIssue] = []
    _audit_mcs_payload(split_name, ev, view, issues)
    _audit_dm_consistency(split_name, ev, view, issues)
    _audit_warnings(split_name, ev, issues)
    return issues
