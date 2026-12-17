"""Promotion rule for the final cross-attention model over its internal anchor."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final, cast

from vol_core.values import coerce_finite_float

if TYPE_CHECKING:
    from vol_eval.config import Verdict

CHECK_KEYS: Final[tuple[str, ...]] = (
    "mcs_ok",
    "news_coverage_sufficient",
    "anchor_excluded_mcs",
    "net_in_mcs",
    "net_beats_anchor",
    "net_calm_guardrail",
)

CONDITION_KEYS: Final[tuple[str, ...]] = ("net", "keep_anchor")

DM_CHECK_KEYS: Final[tuple[tuple[str, str], ...]] = (("net_vs_anchor", "net_beats_anchor"),)

PROMOTE_VERDICT: Final[Verdict] = "PROMOTE_NET"
KEEP_VERDICT: Final[Verdict] = "KEEP_ANCHOR"


def sig_beats(dm: object, alpha: float) -> bool:
    if not isinstance(dm, Mapping) or cast("Mapping[str, Any]", dm).get("ok") is not True:
        return False
    dm_map = cast("Mapping[str, Any]", dm)
    mean_diff = coerce_finite_float(dm_map.get("mean_loss_diff"))
    p_value = coerce_finite_float(dm_map.get("p_value"))
    alpha_val = coerce_finite_float(alpha)
    if (
        mean_diff is None
        or p_value is None
        or alpha_val is None
        or not 0.0 <= p_value <= 1.0
        or not 0.0 < alpha_val < 1.0
    ):
        return False
    return mean_diff < 0.0 and p_value < alpha_val


def conditions_from_checks(checks: Mapping[str, Any]) -> dict[str, bool]:
    """Derive final-model promotion conditions from split check flags.

    Promotion requires the anchor to be excluded from and the net included in the
    MCS, a significant DM-HLN win over the anchor, and the calm-regime guardrail.
    ``mcs_ok`` is implied by the two MCS flags; ``news_coverage_sufficient`` is a
    reported diagnostic and deliberately does not gate promotion.
    """

    def flag(name: str) -> bool:
        return checks.get(name) is True

    cond_net = (
        flag("anchor_excluded_mcs")
        and flag("net_in_mcs")
        and flag("net_beats_anchor")
        and flag("net_calm_guardrail")
    )
    return {"net": cond_net, "keep_anchor": not cond_net}


def verdict_from_conditions(
    *,
    dev_ok: bool,
    lockbox_ok: bool,
    dev_conditions: Mapping[str, Any],
    lockbox_conditions: Mapping[str, Any],
) -> Verdict:
    """Promote the final model only when both splits satisfy every condition."""
    if (
        dev_ok
        and lockbox_ok
        and dev_conditions.get("net") is True
        and lockbox_conditions.get("net") is True
    ):
        return PROMOTE_VERDICT
    return KEEP_VERDICT
