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
    "m0_excluded_mcs",
    "m3_in_mcs",
    "m3_beats_m0",
    "m3_calm_guardrail",
)

CONDITION_KEYS: Final[tuple[str, ...]] = ("M3", "keep_m0")

DM_CHECK_KEYS: Final[tuple[tuple[str, str], ...]] = (("M3_vs_M0", "m3_beats_m0"),)

RUNG_VERDICTS: Final[tuple[tuple[str, Verdict], ...]] = (("M3", "SHIP_M3_NEURAL"),)

VERDICT_TO_RUNG: Final[dict[str, str]] = {verdict: rung for rung, verdict in RUNG_VERDICTS}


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
    """Derive final-model promotion conditions from split check flags."""

    def flag(name: str) -> bool:
        return checks.get(name) is True

    cond_m3 = (
        flag("m0_excluded_mcs")
        and flag("m3_in_mcs")
        and flag("m3_beats_m0")
        and flag("m3_calm_guardrail")
    )
    return {"M3": cond_m3, "keep_m0": not cond_m3}


def verdict_from_conditions(
    *,
    dev_ok: bool,
    lockbox_ok: bool,
    dev_conditions: Mapping[str, Any],
    lockbox_conditions: Mapping[str, Any],
) -> Verdict:
    """Promote the final model only when both splits satisfy every condition."""
    if not (dev_ok and lockbox_ok):
        return "KEEP_M0_PRICE_ONLY"
    if dev_conditions.get("M3") is True and lockbox_conditions.get("M3") is True:
        return "SHIP_M3_NEURAL"
    return "KEEP_M0_PRICE_ONLY"
