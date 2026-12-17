"""Canonical Patton QLIKE loss shared by model fitting and evaluation.

QLIKE is the degree-0 homogeneous robust volatility loss

    L(y, h) = y/h - log(y/h) - 1,

pointwise minimized at ``h = y`` and minimized in expectation at the true
conditional variance ``E[y | F]``.  It is scale-invariant in ``(y, h)`` and is
the canonical robust loss used for comparing realized-variance forecasts
(Patton 2011).
"""

from __future__ import annotations

import numpy as np


def patton_qlike(y_true: np.ndarray, h_pred: np.ndarray) -> np.ndarray:
    """Return the per-observation Patton QLIKE loss.

    A Taylor series is used for ``|y/h - 1| < 1e-4`` to avoid catastrophic
    cancellation near a perfect forecast, and the result is clamped at zero to
    remove floating-point round-off noise.  If the ratio underflows to zero,
    the exact log-ratio limit preserves a finite loss and scale invariance.
    """
    y = np.asarray(y_true, dtype=np.float64)
    h = np.asarray(h_pred, dtype=np.float64)
    if y.shape != h.shape:
        raise ValueError(f"Shape mismatch: y={y.shape}, h={h.shape}")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(h))):
        raise ValueError("QLIKE inputs must be finite")
    if np.any(y <= 0.0) or np.any(h <= 0.0):
        raise ValueError("QLIKE requires strictly positive y and h")
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        ratio = y / h
        if not np.all(np.isfinite(ratio)):
            raise ValueError("QLIKE ratio y/h overflowed to non-finite values")
        delta = ratio - 1.0
        near = np.abs(delta) < 0.0001
        near_delta = np.where(near, delta, 0.0)
        series = 0.5 * near_delta**2 - near_delta**3 / 3.0 + near_delta**4 / 4.0
        positive_ratio = np.where(ratio > 0.0, ratio, 1.0)
        direct_pos = ratio - np.log(positive_ratio) - 1.0
        direct_zero = np.log(h) - np.log(y) - 1.0
        direct = np.where(ratio > 0.0, direct_pos, direct_zero)
        out = np.where(near, series, direct)
    if not np.all(np.isfinite(out)):
        raise ValueError("QLIKE computation produced non-finite values")
    return np.maximum(out, 0.0)
