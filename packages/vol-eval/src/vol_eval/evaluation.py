"""Out-of-sample evaluation tables, final-model promotion checks, verdict and split scoring."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import polars as pl
from vol_core.values import coerce_finite_float, json_safe

from vol_eval.audits.training import seed_variance_diagnostics
from vol_eval.config import DM_PAIRS, MODEL_NAMES, RunConfig
from vol_eval.diagnostics import calibration_diagnostics, per_year_metrics, regime_slice_metrics
from vol_eval.inference import dm_hln_test, model_confidence_set, rolling_dm_hln
from vol_eval.losses import patton_qlike
from vol_eval.promotion import (
    DM_CHECK_KEYS,
    conditions_from_checks,
    sig_beats,
    verdict_from_conditions,
)

if TYPE_CHECKING:
    from vol_eval.audits.common import SeedVarianceResult


def _mcs_inclusion(mcs_dict: object) -> tuple[bool, set[str]]:
    if not isinstance(mcs_dict, Mapping):
        return (False, set())
    mcs_map = cast("Mapping[str, Any]", mcs_dict)
    if mcs_map.get("ok") is not True:
        return (False, set())
    expected_models = set(MODEL_NAMES)
    raw_included = mcs_map.get("included")
    if not isinstance(raw_included, (list, tuple)):
        return (False, set())
    included_items = cast("list[object] | tuple[object, ...]", raw_included)
    if any(not isinstance(item, str) for item in included_items):
        return (False, set())
    included_list = [cast("str", item) for item in included_items]
    included = set(included_list)
    if len(included) != len(included_list) or not included <= expected_models:
        return (False, set())
    if "excluded" in mcs_map:
        raw_excluded = mcs_map.get("excluded")
        if not isinstance(raw_excluded, (list, tuple)):
            return (False, set())
        excluded_items = cast("list[object] | tuple[object, ...]", raw_excluded)
        if any(not isinstance(item, str) for item in excluded_items):
            return (False, set())
        excluded_list = [cast("str", item) for item in excluded_items]
        excluded = set(excluded_list)
        if (
            len(excluded) != len(excluded_list)
            or (included & excluded)
            or (included | excluded) != expected_models
        ):
            return (False, set())
    return (True, included)


def _news_zero_fraction(df: pl.DataFrame) -> float:
    if "has_news" not in df.columns or df.height == 0:
        return float("nan")
    try:
        has_news_arr: np.ndarray = cast(
            "np.ndarray", df.get_column("has_news").to_numpy().astype(float)
        )
    except (TypeError, ValueError):
        return float("nan")
    if (
        has_news_arr.size == df.height
        and np.all(np.isfinite(has_news_arr))
        and np.all((has_news_arr == 0.0) | (has_news_arr == 1.0))
    ):
        return float((has_news_arr == 0.0).mean())
    return float("nan")


def _calm_guardrail(slices: object, cfg: RunConfig) -> tuple[bool, float]:
    if not isinstance(slices, Mapping):
        return (False, float("nan"))
    raw_slice_models = cast("Mapping[str, Any]", slices).get("models")
    slice_models: Mapping[str, Any] = (
        cast("Mapping[str, Any]", raw_slice_models)
        if isinstance(raw_slice_models, Mapping)
        else cast("Mapping[str, Any]", {})
    )
    raw_anchor = slice_models.get("anchor")
    raw_net = slice_models.get("net")
    anchor_slice: Mapping[str, Any] = (
        cast("Mapping[str, Any]", raw_anchor)
        if isinstance(raw_anchor, Mapping)
        else cast("Mapping[str, Any]", {})
    )
    net_slice: Mapping[str, Any] = (
        cast("Mapping[str, Any]", raw_net)
        if isinstance(raw_net, Mapping)
        else cast("Mapping[str, Any]", {})
    )
    calm_anchor = coerce_finite_float(anchor_slice.get("calm_qlike"))
    calm_net = coerce_finite_float(net_slice.get("calm_qlike"))
    if calm_anchor is not None and calm_net is not None and calm_anchor > 0.0:
        calm_ratio = calm_net / calm_anchor
        return (calm_ratio <= 1.0 + cfg.calm_degradation_max, calm_ratio)
    return (False, float("nan"))


def split_conditions(
    df: pl.DataFrame,
    *,
    cfg: RunConfig,
    mcs_dict: object,
    dm: object,
    slices: object,
) -> tuple[dict[str, bool], dict[str, bool], float, float]:
    mcs_ok, included = _mcs_inclusion(mcs_dict)
    news_zero_fraction = _news_zero_fraction(df)
    news_coverage_sufficient = math.isfinite(news_zero_fraction) and news_zero_fraction <= 0.5
    checks: dict[str, bool] = {
        "mcs_ok": mcs_ok,
        "news_coverage_sufficient": news_coverage_sufficient,
        "anchor_excluded_mcs": mcs_ok and "anchor" not in included,
        "net_in_mcs": mcs_ok and "net" in included,
    }
    dm_map = (
        cast("Mapping[str, Any]", dm) if isinstance(dm, Mapping) else cast("Mapping[str, Any]", {})
    )
    for pair, check_key in DM_CHECK_KEYS:
        entry = dm_map.get(pair)
        checks[check_key] = sig_beats(entry, cfg.dm_alpha)
    calm_guardrail, calm_ratio = _calm_guardrail(slices, cfg)
    checks["net_calm_guardrail"] = calm_guardrail
    conditions = conditions_from_checks(checks)
    return checks, conditions, news_zero_fraction, calm_ratio


_PROMOTION_REASONS: dict[str, str] = {
    "PROMOTE_NET": (
        "net satisfies all MCS, DM-HLN and calm-regime guardrail conditions on both dev and lockbox"
    ),
}


def _payload_map(value: object) -> Mapping[str, Any]:
    return cast("Mapping[str, Any]", value) if isinstance(value, Mapping) else {}


def _conditions_map(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    raw = payload.get("conditions", {})
    return cast("Mapping[str, Any]", raw) if isinstance(raw, Mapping) else {}


def _verdict_reasons(
    verdict: str,
    *,
    dev_ok: bool,
    lock_ok: bool,
    dev_conditions: Mapping[str, Any],
    lockbox_conditions: Mapping[str, Any],
) -> list[str]:
    reasons: list[str] = []
    if not dev_ok:
        reasons.append("dev OOF unavailable/empty")
    if not lock_ok:
        reasons.append("lockbox OOF unavailable/empty")
    promotion_reason = _PROMOTION_REASONS.get(verdict)
    if promotion_reason is not None:
        reasons.append(promotion_reason)
        return reasons
    if not (dev_ok and lock_ok):
        reasons.append(
            "conservative fallback: both dev and post-cutoff lockbox are required to promote"
        )
        return reasons
    for split_name, conditions in (("dev", dev_conditions), ("lockbox", lockbox_conditions)):
        if not conditions.get("net", False):
            reasons.append(f"{split_name}: net promotion conditions not met")
    reasons.append(
        "fallback: deploy 8-parameter convex QLIKE-PDV-CJ-VIX anchor at near-zero serving cost"
    )
    return reasons


def compute_verdict(dev_eval: object, lockbox_eval: object) -> dict[str, Any]:
    """Deterministic verdict requiring final-model conditions on dev and lockbox."""
    dev_payload = _payload_map(dev_eval)
    lock_payload = _payload_map(lockbox_eval)
    dev_ok = dev_payload.get("ok") is True
    lock_ok = lock_payload.get("ok") is True
    both_ok = dev_ok and lock_ok
    d_cond = _conditions_map(dev_payload)
    l_cond = _conditions_map(lock_payload)
    verdict = verdict_from_conditions(
        dev_ok=dev_ok,
        lockbox_ok=lock_ok,
        dev_conditions=d_cond,
        lockbox_conditions=l_cond,
    )
    reasons = _verdict_reasons(
        verdict,
        dev_ok=dev_ok,
        lock_ok=lock_ok,
        dev_conditions=d_cond,
        lockbox_conditions=l_cond,
    )
    return {
        "verdict": verdict,
        "both_splits_required": True,
        "both_splits_available": both_ok,
        "dev_conditions": dict(d_cond),
        "lockbox_conditions": dict(l_cond),
        "reasons": reasons,
        "dev_checks": dev_payload.get("checks", {}),
        "lockbox_checks": lock_payload.get("checks", {}),
    }


def _safe_dm(losses: dict[str, np.ndarray], a: str, b: str, horizon: int) -> dict[str, Any]:
    try:
        res = dm_hln_test(losses[a], losses[b], horizon=horizon)
        return {"ok": True, **res.to_dict()}
    except Exception as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "mean_loss_diff": None,
            "p_value": None,
            "stat": None,
            "n": losses[a].size,
            "horizon": horizon,
        }


def _column_float_array(df: pl.DataFrame, col: str) -> np.ndarray:
    dtype = df.schema.get(col)
    if not (isinstance(dtype, pl.DataType) and dtype.is_numeric()):
        raise ValueError(f"OOF column {col!r} must be numeric, got {dtype}")
    try:
        return df.get_column(col).to_numpy().astype(np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"OOF column {col!r} cannot be converted to float: {exc}") from exc


def _validate_and_predict(
    df: pl.DataFrame, models: list[str]
) -> tuple[np.ndarray, list[str], dict[str, np.ndarray]]:
    y = _column_float_array(df, "y_rv")
    if not np.all(np.isfinite(y)) or np.any(y <= 0.0):
        raise ValueError("OOF y_rv must be finite and strictly positive")
    dates = [str(d) for d in df.get_column("session_date").to_list()]
    preds: dict[str, np.ndarray] = {}
    for m in models:
        arr = _column_float_array(df, f"pred_{m}")
        if not (np.all(np.isfinite(arr)) and np.all(arr > 0.0)):
            raise ValueError(f"Non-finite or non-positive OOF predictions for {m}")
        preds[m] = arr
    return (y, dates, preds)


def _dm_tables(
    losses: dict[str, np.ndarray], cfg: RunConfig
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    dm: dict[str, dict[str, Any]] = {}
    for a, b in DM_PAIRS:
        if a in losses and b in losses:
            dm[f"{a}_vs_{b}"] = _safe_dm(losses, a, b, cfg.dm_horizon)
    rolling_dm: dict[str, Any] = {}
    for a, b in DM_PAIRS:
        if a in losses and b in losses and (losses[a].size >= 60):
            rw = rolling_dm_hln(
                losses[a],
                losses[b],
                window=min(252, losses[a].size // 2),
                step=cfg.refit_step,
                horizon=cfg.dm_horizon,
            )
            sig_frac = (
                float(
                    np.mean([r["p_value"] < cfg.dm_alpha and r["mean_loss_diff"] < 0 for r in rw])
                )
                if rw
                else float("nan")
            )
            rolling_dm[f"{a}_vs_{b}"] = {
                "n_windows": len(rw),
                "fraction_significant_a_better": sig_frac,
                "mean_stat": float(np.mean([r["stat"] for r in rw])) if rw else float("nan"),
            }
    return (dm, rolling_dm)


def _mcs_table(losses: dict[str, np.ndarray], models: list[str], cfg: RunConfig) -> dict[str, Any]:
    loss_matrix = np.column_stack([losses[m] for m in models])
    try:
        mcs_res = model_confidence_set(
            loss_matrix,
            models,
            size=cfg.mcs_size,
            reps=cfg.mcs_reps,
            block_size=cfg.mcs_block_size,
            method=cfg.mcs_method,
            bootstrap=cfg.mcs_bootstrap,
            seed=cfg.mcs_seed,
        )
        return {"ok": True, **mcs_res.to_dict()}
    except Exception as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "included": [],
            "excluded": [],
            "pvalues": {},
        }


def _seed_variance_from_frame(df: pl.DataFrame) -> SeedVarianceResult | None:
    seed_cols = [c for c in df.columns if c.startswith("net_seed_")]
    if not seed_cols:
        return None
    seed_arrays: list[np.ndarray] = []
    for col in seed_cols:
        arr = _column_float_array(df, col)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"OOF column {col!r} contains non-finite values")
        seed_arrays.append(arr)
    return seed_variance_diagnostics(np.stack(seed_arrays, axis=0))


def evaluate_oof_split(oof_split: pl.DataFrame, cfg: RunConfig) -> dict[str, Any]:
    """Compute QLIKE, DM-HLN, MCS, slices, calibration and guard checks on one OOF split."""
    if oof_split.height == 0:
        return {
            "ok": False,
            "reason": "empty OOF split",
            "n": 0,
            "checks": {},
            "conditions": {"net": False, "keep_anchor": True},
        }
    df = oof_split.sort("session_date")
    required = ["session_date", "y_rv", "pred_anchor", "pred_net", "vix_lag1"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"OOF missing required column {c}")
    if df.select("session_date").is_duplicated().any():
        raise ValueError("OOF split contains duplicate session_date rows; refusing to score")
    models: list[str] = list(MODEL_NAMES)
    y, dates, preds = _validate_and_predict(df, models)
    losses: dict[str, np.ndarray] = {m: patton_qlike(y, preds[m]) for m in models}
    qlike = {m: float(np.mean(losses[m])) for m in models}
    dm, rolling_dm = _dm_tables(losses, cfg)
    mcs_dict = _mcs_table(losses, models, cfg)
    vix = _column_float_array(df, "vix_lag1")
    slices = regime_slice_metrics(losses, vix)
    calibs = {m: calibration_diagnostics(y, preds[m], dates, model_name=m) for m in models}
    yearly = per_year_metrics(dates, y, preds)
    seed_diag = _seed_variance_from_frame(df)
    checks, conditions, news_zero_fraction, calm_ratio = split_conditions(
        df, cfg=cfg, mcs_dict=mcs_dict, dm=dm, slices=slices
    )
    return {
        "ok": True,
        "n": df.height,
        "date_min": dates[0],
        "date_max": dates[-1],
        "models": models,
        "qlike": qlike,
        "losses_by_model": {m: losses[m] for m in models},
        "dm_hln": dm,
        "dm_alpha": cfg.dm_alpha,
        "dm_horizon": cfg.dm_horizon,
        "rolling_dm_hln": rolling_dm,
        "mcs": mcs_dict,
        "regime_slices": slices,
        "calibration": calibs,
        "per_year": yearly,
        "seed_variance": seed_diag,
        "news_zero_fraction": news_zero_fraction,
        "calm_net_over_anchor_ratio": calm_ratio,
        "checks": checks,
        "conditions": conditions,
    }


def strip_split_eval_for_json(ev: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(ev)
    out.pop("losses_by_model", None)
    return json_safe(out)
