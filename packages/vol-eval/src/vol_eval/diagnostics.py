"""Post-model calibration, regime-slice and per-year diagnostics."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from vol_eval.losses import patton_qlike

if TYPE_CHECKING:
    from collections.abc import Sequence


def regime_slice_metrics(
    losses_by_model: dict[str, np.ndarray], vix_lag1: np.ndarray
) -> dict[str, Any]:
    """Calm (bottom-25%) vs high-VIX (top-25%) QLIKE slices (diagnostic only)."""
    vix = np.asarray(vix_lag1, dtype=np.float64)
    if vix.ndim != 1 or vix.size == 0:
        raise ValueError("vix_lag1 must be non-empty 1-D")
    if not np.all(np.isfinite(vix)):
        raise ValueError("vix_lag1 contains non-finite values")
    q75 = float(np.quantile(vix, 0.75))
    q25 = float(np.quantile(vix, 0.25))
    high = vix >= q75
    calm = vix <= q25
    out: dict[str, Any] = {
        "vix_lag1_q25": q25,
        "vix_lag1_q75": q75,
        "n_total": vix.size,
        "n_high_vix": int(high.sum()),
        "n_calm": int(calm.sum()),
        "n_low_vix": int(calm.sum()),
        "models": {},
    }
    for name, losses in losses_by_model.items():
        arr = np.asarray(losses, dtype=np.float64)
        if arr.shape != vix.shape:
            raise ValueError(f"Loss array for {name} shape mismatch")
        out["models"][name] = {
            "overall_qlike": float(np.mean(arr)),
            "high_vix_qlike": float(np.mean(arr[high])) if high.any() else float("nan"),
            "calm_qlike": float(np.mean(arr[calm])) if calm.any() else float("nan"),
            "low_vix_qlike": float(np.mean(arr[calm])) if calm.any() else float("nan"),
            "high_vix_mean_loss_share": float(arr[high].sum() / arr.sum())
            if arr.sum() > 0 and high.any()
            else float("nan"),
        }
    return out


def _worst_loss_days(
    losses: np.ndarray,
    ratio: np.ndarray,
    yv: np.ndarray,
    hv: np.ndarray,
    valid: np.ndarray,
    dates: Sequence[str] | None,
) -> list[dict[str, Any]]:
    worst_idx = np.argsort(losses)[-5:][::-1]
    valid_original_idx = np.flatnonzero(valid)
    worst: list[dict[str, Any]] = []
    for k in worst_idx:
        original_idx = int(valid_original_idx[k])
        rec: dict[str, Any] = {
            "index": original_idx,
            "qlike": float(losses[k]),
            "ratio_y_over_h": float(ratio[k]),
            "y": float(yv[k]),
            "h": float(hv[k]),
        }
        if dates is not None and original_idx < len(dates):
            rec["date"] = dates[original_idx]
        worst.append(rec)
    return worst


def _calibration_anomalies(ratio: np.ndarray, mean_ratio: float, top5_share: float) -> list[str]:
    anomalies: list[str] = []
    if float(np.mean(ratio > 50.0)) > 0.02:
        anomalies.append("frequent severe underprediction (y/h > 50 in >2% of days)")
    if float(np.mean(ratio < 0.1)) > 0.05:
        anomalies.append("frequent severe overprediction (y/h < 0.1 in >5% of days)")
    if top5_share > 0.5:
        anomalies.append(f"loss concentration: top-5 days explain {top5_share:.1%} of total QLIKE")
    if not 0.7 <= mean_ratio <= 1.4:
        anomalies.append(f"mean y/h ratio {mean_ratio:.3f} outside [0.7, 1.4] (calibration drift)")
    return anomalies


def calibration_diagnostics(
    y_true: np.ndarray,
    h_pred: np.ndarray,
    dates: Sequence[str] | None = None,
    *,
    model_name: str = "",
) -> dict[str, Any]:
    """Post-model calibration, tail and loss-concentration diagnostics."""
    y = np.asarray(y_true, dtype=np.float64)
    h = np.asarray(h_pred, dtype=np.float64)
    if y.shape != h.shape or y.ndim != 1:
        raise ValueError("y_true and h_pred must be equal-length 1-D arrays")
    if dates is not None and len(dates) != y.size:
        raise ValueError("dates length must match y_true length")
    if y.size == 0:
        return {"model": model_name, "n": 0, "anomalies": ["empty OOF sample"]}
    anomalies: list[str] = []
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(h))):
        anomalies.append("non-finite y or h")
    if np.any(h <= 0):
        anomalies.append("non-positive variance forecast")
    valid = np.isfinite(y) & np.isfinite(h) & (y > 0) & (h > 0)
    yv, hv = (y[valid], h[valid])
    if yv.size == 0:
        return {"model": model_name, "n": 0, "anomalies": [*anomalies, "no valid observations"]}
    ratio = yv / hv
    losses = patton_qlike(yv, hv)
    if losses.size >= 5 and float(losses.sum()) > 0.0:
        top5 = np.sort(losses)[-5:]
        top5_share = float(top5.sum() / losses.sum())
    else:
        top5_share = float("nan")
    mean_ratio = float(np.mean(ratio))
    anomalies.extend(_calibration_anomalies(ratio, mean_ratio, top5_share))
    return {
        "model": model_name,
        "n": yv.size,
        "mean_qlike": float(np.mean(losses)),
        "median_qlike": float(np.median(losses)),
        "mean_ratio_y_over_h": mean_ratio,
        "median_ratio_y_over_h": float(np.median(ratio)),
        "q90_ratio_y_over_h": float(np.quantile(ratio, 0.9)),
        "q99_ratio_y_over_h": float(np.quantile(ratio, 0.99)),
        "q01_ratio_y_over_h": float(np.quantile(ratio, 0.01)),
        "fraction_ratio_gt_10": float(np.mean(ratio > 10.0)),
        "fraction_ratio_lt_0_1": float(np.mean(ratio < 0.1)),
        "min_h": float(np.min(hv)),
        "max_h": float(np.max(hv)),
        "mean_h": float(np.mean(hv)),
        "median_h": float(np.median(hv)),
        "top5_loss_share": top5_share,
        "worst_days": _worst_loss_days(losses, ratio, yv, hv, valid, dates),
        "anomalies": anomalies,
    }


def per_year_metrics(
    dates: Sequence[Any], y_true: np.ndarray, predictions: dict[str, np.ndarray]
) -> dict[str, dict[str, float]]:
    y = np.asarray(y_true, dtype=np.float64)
    if len(dates) != y.size:
        raise ValueError("dates/y_true length mismatch")
    years = np.array([int(str(d)[:4]) if not hasattr(d, "year") else int(d.year) for d in dates])
    out: dict[str, dict[str, float]] = {}
    for yr in sorted(set(years.tolist())):
        mask = years == yr
        row: dict[str, float] = {"n": int(mask.sum())}
        for name, pred in predictions.items():
            p = np.asarray(pred, dtype=np.float64)
            if p.shape != y.shape:
                raise ValueError(f"prediction shape mismatch for {name}")
            row[name] = float(np.mean(patton_qlike(y[mask], p[mask])))
        out[str(yr)] = row
    return out
