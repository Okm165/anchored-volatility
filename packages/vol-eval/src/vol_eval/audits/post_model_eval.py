"""Post-model evaluation payload audits and verdict coherence."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from vol_core.audit import add_issue, issue

from vol_eval.audits.post_model_payload import audit_split_structure
from vol_eval.audits.post_model_stats import audit_split_statistics
from vol_eval.promotion import KEEP_VERDICT, PROMOTE_VERDICT

if TYPE_CHECKING:
    from vol_core.audit import AuditIssue


def audit_verdict_coherence(
    verdict: Mapping[str, Any], issues: list[AuditIssue]
) -> list[AuditIssue]:
    """Return verdict issues without mutating ``issues``.

    ``issues`` is read-only context used to detect an already-flagged
    net-to-anchor collapse, which must never ship as a promotion.
    """
    verdict_value = cast("object", verdict.get("verdict", ""))
    if not isinstance(verdict_value, str) or verdict_value not in {PROMOTE_VERDICT, KEEP_VERDICT}:
        return [
            issue("invalid_verdict_value", "error", 1, f"Unknown verdict value: {verdict_value!r}")
        ]
    out: list[AuditIssue] = []
    if verdict_value == PROMOTE_VERDICT and any(
        "net_collapsed_to_" in item.code for item in issues
    ):
        add_issue(
            out,
            "promoted_net_collapsed_to_anchor",
            "PROMOTE_NET emitted while net OOF is identical to the anchor",
        )
    return out


def audit_split_eval(
    split_name: str,
    ev: Mapping[str, Any],
    *,
    calm_degradation_max: float = 0.01,
) -> list[AuditIssue]:
    """Run structural and statistical audits for one OOF split evaluation payload."""
    ev_obj = cast("object", ev)
    if not isinstance(ev_obj, Mapping) or cast("Mapping[str, Any]", ev_obj).get("ok") is not True:
        return [issue(f"{split_name}_missing_oof", "error", 1, "OOF split unavailable")]
    structure_issues, view = audit_split_structure(
        split_name, ev, calm_degradation_max=calm_degradation_max
    )
    stats_issues = audit_split_statistics(split_name, ev, view)
    return [*structure_issues, *stats_issues]
