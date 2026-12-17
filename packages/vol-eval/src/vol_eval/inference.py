"""Falsification inference: DM-HLN tests, rolling diagnostics and MCS."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd
from scipy import stats
from vol_core.validation import require_float, require_int

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True, slots=True)
class DmHlnResult:
    """Pairwise Diebold-Mariano result with Harvey-Leybourne-Newbold correction.

    ``d_t = L_{A,t} - L_{B,t}``; negative mean difference favors model A.
    ``p_value`` respects the requested one- or two-sided ``alternative`` while
    ``favors_a`` is a fixed two-sided 5% convenience flag for the standard
    ``alternative='two-sided'`` test.
    """

    n: int
    horizon: int
    mean_loss_diff: float
    lrv: float
    stat: float
    p_value: float
    hln_factor: float
    alternative: str

    @property
    def favors_a(self) -> bool:
        return self.mean_loss_diff < 0.0 and self.p_value < 0.05

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "horizon": self.horizon,
            "mean_loss_diff": self.mean_loss_diff,
            "lrv": self.lrv,
            "stat": self.stat,
            "p_value": self.p_value,
            "hln_factor": self.hln_factor,
            "alternative": self.alternative,
        }


def _as_loss_pair(loss_a: np.ndarray, loss_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(loss_a, dtype=np.float64)
    b = np.asarray(loss_b, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("Losses must be finite")
    return (a, b)


def dm_hln_test(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    *,
    horizon: int = 1,
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
) -> DmHlnResult:
    """Pairwise DM test with HLN finite-sample correction and Bartlett HAC LRV.

    ``d_t = L_{A,t} - L_{B,t}``; negative mean difference means A beats B.
    The Bartlett kernel with lag window ``h - 1`` (Newey-West 1987;
    Giacomini-White 2006) is positive semidefinite and matches the MA(h-1)
    overlap induced by h-step-ahead forecasts.  The statistic is scaled by the
    Harvey-Leybourne-Newbold (1997) factor
    ``sqrt((n + 1 - 2h + h(h-1)/n)/n)`` and referred to ``t_{n-1}``.

    Degenerate samples with numerically zero dispersion (constant or
    near-constant loss differences) have an undefined t-statistic; they return
    ``stat=0`` and ``p=1`` rather than manufacturing rejection from ``0/0``.
    A slightly negative finite Bartlett LRV can only be floating-point
    cancellation of a positive-semidefinite quadratic form; it falls back to
    the zero-lag sample variance ``gamma0`` instead of being clamped to zero.
    """
    a, b = _as_loss_pair(loss_a, loss_b)
    n = int(a.shape[0])
    horizon = require_int("horizon", horizon, minimum=1)
    if alternative not in {"two-sided", "less", "greater"}:
        raise ValueError(f"Unknown alternative={alternative!r}")
    if n <= 2 * horizon:
        raise ValueError(f"Need n > 2*horizon for DM-HLN, got n={n}, h={horizon}")
    d = a - b
    dbar = float(np.mean(d))
    centered = d - dbar
    gamma0 = float(np.dot(centered, centered) / n)
    lrv = gamma0
    for k in range(1, horizon):
        if k >= n:
            break
        gamma_k = float(np.dot(centered[k:], centered[:-k]) / n)
        weight = 1.0 - k / float(horizon)
        lrv += 2.0 * weight * gamma_k
    if not math.isfinite(lrv):
        raise ValueError("DM-HLN long-run variance is non-finite (loss scale overflow)")
    if lrv < 0.0:
        lrv = gamma0
    scale_ref = float(np.max(np.abs(d))) if n > 0 else 0.0
    loss_scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))), scale_ref)
    noise_var_floor = (64.0 * float(np.finfo(np.float64).eps) * loss_scale) ** 2
    hln_factor = math.sqrt((n + 1.0 - 2.0 * horizon + horizon * (horizon - 1.0) / n) / n)
    if hln_factor <= 0.0:
        raise ValueError(f"Non-positive HLN correction factor for n={n}, h={horizon}")
    if lrv <= 0.0 or lrv <= noise_var_floor:
        return DmHlnResult(n, horizon, dbar, 0.0, 0.0, 1.0, hln_factor, alternative)
    se = math.sqrt(lrv / n)
    stat = dbar / se * hln_factor
    df = n - 1
    if alternative == "two-sided":
        p = float(2.0 * stats.t.sf(abs(stat), df))
    elif alternative == "less":
        p = float(stats.t.cdf(stat, df))
    else:
        p = float(stats.t.sf(stat, df))
    return DmHlnResult(n, horizon, dbar, float(lrv), float(stat), float(p), hln_factor, alternative)


def rolling_dm_hln(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    *,
    window: int = 252,
    step: int = 21,
    horizon: int = 1,
    start_index: int | None = None,
) -> list[dict[str, Any]]:
    """Rolling-window DM-HLN diagnostics (supplementary to full-OOF DM-HLN)."""
    a, b = _as_loss_pair(loss_a, loss_b)
    window = require_int("window", window, minimum=10)
    step = require_int("step", step, minimum=1)
    horizon = require_int("horizon", horizon, minimum=1)
    if start_index is not None:
        start_index = require_int("start_index", start_index, minimum=0)
    n = int(a.shape[0])
    if window > n:
        return []
    first = window if start_index is None else max(window, start_index)
    out: list[dict[str, Any]] = []
    for end in range(first, n + 1, step):
        start = end - window
        try:
            res = dm_hln_test(a[start:end], b[start:end], horizon=horizon)
        except ValueError:
            continue
        out.append({"start_index": start, "end_index": end, **res.to_dict()})
    return out


@dataclass(frozen=True, slots=True)
class McsResult:
    included: tuple[str, ...]
    excluded: tuple[str, ...]
    pvalues: dict[str, float]
    size: float
    reps: int
    block_size: int
    method: str
    bootstrap: str
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "included": list(self.included),
            "excluded": list(self.excluded),
            "pvalues": self.pvalues,
            "size": self.size,
            "reps": self.reps,
            "block_size": self.block_size,
            "method": self.method,
            "bootstrap": self.bootstrap,
            "seed": self.seed,
        }


def _mcs_pvalues(pvals_obj: Any, names: list[str]) -> dict[str, float]:
    p_values: dict[str, float] = {}
    try:
        for name in names:
            p_values[name] = float(pvals_obj.loc[name].iloc[0])
    except Exception:
        for idx, name in enumerate(names):
            try:
                p_values[name] = float(pvals_obj.iloc[idx, 0])
            except Exception:
                p_values[name] = float("nan")
    bad_p = {
        name: val
        for name, val in p_values.items()
        if not math.isfinite(val) or not 0.0 <= val <= 1.0
    }
    if bad_p:
        raise RuntimeError(f"MCS returned invalid p-values: {bad_p}")
    return p_values


def _validate_mcs_request(
    loss_matrix: np.ndarray,
    model_names: Sequence[str],
    *,
    size: float,
    reps: int,
    block_size: int,
    method: str,
    bootstrap: str,
    seed: int,
) -> tuple[np.ndarray, list[str], float, int, int, int]:
    losses = np.asarray(loss_matrix, dtype=np.float64)
    raw_names = cast("Sequence[object]", model_names)
    if losses.ndim != 2 or losses.shape[1] != len(raw_names):
        raise ValueError("loss_matrix must be (T,K) matching model_names")
    if losses.shape[0] == 0 or losses.shape[1] == 0:
        raise ValueError("loss_matrix must be non-empty")
    if len(raw_names) == 0 or any(not isinstance(n, str) or not n.strip() for n in raw_names):
        raise ValueError("model_names must be non-empty strings")
    names = [cast("str", n) for n in raw_names]
    if len(set(names)) != len(names):
        raise ValueError("model_names must be unique")
    if not np.all(np.isfinite(losses)):
        raise ValueError("loss_matrix contains NaN or infinite losses")
    size_val = require_float(
        "size", size, minimum=0.0, maximum=1.0, strictly_greater=True, strictly_less=True
    )
    reps_val = require_int("reps", reps, minimum=1)
    block_val = require_int("block_size", block_size, minimum=1)
    seed_val = require_int("seed", seed, minimum=0)
    if method not in {"r", "max"}:
        raise ValueError(f"Unknown MCS method={method!r}")
    if bootstrap != "cbb":
        raise ValueError(f"Unknown MCS bootstrap={bootstrap!r}")
    return losses, names, size_val, reps_val, block_val, seed_val


def model_confidence_set(
    loss_matrix: np.ndarray,
    model_names: Sequence[str],
    *,
    size: float = 0.1,
    reps: int = 5000,
    block_size: int = 10,
    method: Literal["r", "max"] = "max",
    bootstrap: Literal["cbb"] = "cbb",
    seed: int = 42,
) -> McsResult:
    """Hansen-Lunde-Nason MCS with circular block bootstrap via arch.bootstrap.MCS.

    ``loss_matrix`` has shape ``(T, K)`` with columns in ``model_names`` order;
    ``method`` selects the range or maximum t-statistic and ``cbb`` the circular
    block bootstrap for dependent daily loss series.  P-values and the
    included/excluded partition are validated before returning.
    """
    from arch.bootstrap import MCS

    losses, names, size_val, reps, block_size, seed = _validate_mcs_request(
        loss_matrix,
        model_names,
        size=size,
        reps=reps,
        block_size=block_size,
        method=method,
        bootstrap=bootstrap,
        seed=seed,
    )
    df = pd.DataFrame(losses, columns=names)
    mcs = MCS(
        df,
        size=size_val,
        reps=reps,
        block_size=block_size,
        method=method,
        bootstrap=bootstrap,
        seed=seed,
    )
    mcs.compute()
    included = [str(x) for x in mcs.included]
    excluded = [str(x) for x in mcs.excluded]
    if (
        len(included) + len(excluded) != len(names)
        or set(included) & set(excluded)
        or set(included) | set(excluded) != set(names)
    ):
        raise RuntimeError(
            f"MCS returned an invalid included/excluded "
            f"partition: included={included}, excluded={excluded},"
            f" models={names}"
        )
    p_values = _mcs_pvalues(mcs.pvalues, names)
    return McsResult(
        included=tuple(included),
        excluded=tuple(excluded),
        pvalues=p_values,
        size=size_val,
        reps=reps,
        block_size=block_size,
        method=method,
        bootstrap=bootstrap,
        seed=seed,
    )
