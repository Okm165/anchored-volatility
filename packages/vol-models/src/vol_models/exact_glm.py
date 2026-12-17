"""Fold-isolated Winsor/Z-score standardizer and strictly convex QLIKE Gamma-GLM.

Patton (2011) shows that, among homogeneous loss functions, MSE and QLIKE are the
two canonical losses robust to noise in the volatility proxy; QLIKE is the
degree-0 ratio loss, pointwise minimized at ``h = y`` and uniquely minimized *in
expectation* at the true conditional mean ``E[y | F]``.  Parameterizing
``h = exp(eta)`` with ``eta = beta_0 + x_std^T beta_-0`` gives the strictly
convex L2-penalized log-link Gamma quasi-likelihood objective

    J(beta) = (1/n) sum_i [ y_i exp(-eta_i) + eta_i ] + (lambda/2)||beta_-0||^2

The Hessian ``(1/n) X' diag(y * exp(-X beta)) X + lambda * diag(0, I)`` is
positive definite for strictly positive ``y``, full-rank active columns and
``lambda > 0``; at the optimum the score condition is
``(1/n) X' (1 - y/h) = lambda [0, beta_-0]``, i.e. the unpenalized intercept
enforces mean calibration ``mean(y/h) = 1``.

Note that the convex objective is optimized on the *unclipped* linear predictor;
clipping the linear predictor inside the objective would flatten the tails and
break convexity whenever the interval boundary lies below ``log(y_i)``.  Instead
relative clipping to ``[eta_ref - 8, eta_ref + 8]`` (where
``eta_ref = log(mean(y_train))``) is applied to the prediction map
``eta -> exp(eta)``.  Because scaling ``y -> c*y`` shifts ``eta_ref`` and
``beta_0`` by ``log(c)`` and leaves ``beta_-0`` unchanged, the fitted predictions
are exactly scale-equivariant: ``h_hat(c*y) = c * h_hat(y)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, cast

import numpy as np
from beartype import beartype
from jaxtyping import Float, jaxtyped  # pyright: ignore[reportUnknownVariableType]
from scipy import optimize as optimize
from vol_core.validation import is_quantile_pair
from vol_core.values import coerce_finite_float

if TYPE_CHECKING:
    from collections.abc import Callable

Array1D = Float[np.ndarray, " n"]
Array2D = Float[np.ndarray, "n p"]
Array1DP = Float[np.ndarray, "p_plus_1"]


@dataclass(frozen=True, slots=True)
class FoldStandardizer:
    """Fold-isolated Winsorizer (0.5%/99.5%) + Z-scaler shared 1:1 by GLM and neural net."""

    clip_lo: Array1D
    clip_hi: Array1D
    mean: Array1D
    scale: Array1D

    @classmethod
    @jaxtyped(typechecker=beartype)
    def fit(
        cls,
        x_train: Array2D,
        winsor_q: tuple[float, float] = (0.005, 0.995),
    ) -> FoldStandardizer:
        if x_train.ndim != 2 or x_train.shape[0] == 0 or x_train.shape[1] == 0:
            raise ValueError(f"x_train must be non-empty 2-D, got shape {x_train.shape}")
        if not np.all(np.isfinite(x_train)):
            raise ValueError("x_train contains NaN or infinite values")
        if not is_quantile_pair(winsor_q):
            raise ValueError(f"Invalid winsor_q={winsor_q}")
        x = np.asarray(x_train, dtype=np.float64)
        clip_lo = np.quantile(x, winsor_q[0], axis=0).astype(np.float64)
        clip_hi = np.quantile(x, winsor_q[1], axis=0).astype(np.float64)
        if not (np.all(np.isfinite(clip_lo)) and np.all(np.isfinite(clip_hi))):
            raise ValueError("Derived winsorization bounds are non-finite")
        if np.any(clip_lo > clip_hi):
            raise ValueError("Derived winsorization bounds are inverted")
        xc = np.clip(x, clip_lo, clip_hi)
        with np.errstate(over="ignore", invalid="ignore"):
            mean = np.mean(xc, axis=0).astype(np.float64)
            std = np.std(xc, axis=0).astype(np.float64)
        if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(std))):
            raise ValueError("Derived standardizer mean/std are non-finite")
        scale = np.where(std > 1e-12, std, 1.0).astype(np.float64)
        if not (np.all(np.isfinite(scale)) and np.all(scale > 0.0)):
            raise ValueError("Derived standardizer scale must be finite and positive")
        return cls(clip_lo=clip_lo, clip_hi=clip_hi, mean=mean, scale=scale)

    @jaxtyped(typechecker=beartype)
    def transform(self, x: Array2D) -> Array2D:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.mean.shape[0]:
            raise ValueError(
                f"Expected 2-D array with {self.mean.shape[0]} features, got shape {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("x contains NaN or infinite values")
        if (
            self.clip_lo.shape != self.mean.shape
            or self.clip_hi.shape != self.mean.shape
            or self.scale.shape != self.mean.shape
        ):
            raise ValueError("Fitted standardizer arrays have inconsistent shapes")
        if not (
            np.all(np.isfinite(self.clip_lo))
            and np.all(np.isfinite(self.clip_hi))
            and np.all(np.isfinite(self.mean))
            and np.all(np.isfinite(self.scale))
        ):
            raise ValueError("Fitted standardizer parameters must be finite")
        if np.any(self.scale <= 0.0) or np.any(self.clip_lo > self.clip_hi):
            raise ValueError("Fitted standardizer parameters are invalid")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            out = (np.clip(arr, self.clip_lo, self.clip_hi) - self.mean) / self.scale
        if not np.all(np.isfinite(out)):
            raise ValueError("Standardized features contain non-finite values")
        return out

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "clip_lo": self.clip_lo.tolist(),
            "clip_hi": self.clip_hi.tolist(),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
        }


@dataclass(frozen=True, slots=True)
class FittedConvexQlike:
    standardizer: FoldStandardizer
    beta: Array1DP
    eta_ref: float
    eta_half_width: float = 8.0

    def __post_init__(self) -> None:
        beta = np.asarray(self.beta, dtype=np.float64)
        if beta.ndim != 1 or beta.size < 2:
            raise ValueError(f"FittedConvexQlike beta shape invalid: {beta.shape}")
        if not np.all(np.isfinite(beta)):
            raise ValueError("FittedConvexQlike beta contains non-finite values")
        if coerce_finite_float(self.eta_ref) is None:
            raise ValueError("FittedConvexQlike eta_ref must be finite")
        if coerce_finite_float(self.eta_half_width) is None or float(self.eta_half_width) <= 0.0:
            raise ValueError("FittedConvexQlike eta_half_width must be finite and positive")

    @jaxtyped(typechecker=beartype)
    def predict_eta(self, x: Array2D) -> Array1D:
        xs = self.standardizer.transform(x)
        design = np.column_stack([np.ones(xs.shape[0], dtype=np.float64), xs])
        with np.errstate(over="ignore", invalid="ignore"):
            eta = design @ self.beta
        if not np.all(np.isfinite(eta)):
            raise ValueError("Linear predictor produced non-finite eta values")
        return np.clip(eta, self.eta_ref - self.eta_half_width, self.eta_ref + self.eta_half_width)

    @jaxtyped(typechecker=beartype)
    def predict(self, x: Array2D) -> Array1D:
        eta = self.predict_eta(x)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            h = np.exp(eta)
        if not np.all(np.isfinite(h) & (h > 0.0)):
            raise ValueError("GLM prediction produced non-finite or non-positive variance")
        return h

    @property
    def n_features(self) -> int:
        return int(self.beta.shape[0] - 1)

    def to_dict(self) -> dict[str, object]:
        return {
            "beta": self.beta.tolist(),
            "eta_ref": float(self.eta_ref),
            "eta_half_width": float(self.eta_half_width),
            "standardizer": self.standardizer.to_dict(),
        }


def _grad_inf_norm(grad: Callable[[np.ndarray], np.ndarray], beta: np.ndarray) -> float:
    if not np.all(np.isfinite(beta)):
        return math.nan
    g = np.asarray(grad(beta), dtype=np.float64)
    if g.size == 0:
        return 0.0
    if not np.all(np.isfinite(g)):
        return math.nan
    return float(np.max(np.abs(g)))


def gamma_qlike_objective_and_gradient(
    beta: Array1DP,
    design: Array2D,
    y: Array1D,
    *,
    l2_penalty: float,
) -> tuple[float, Array1DP]:
    """Evaluate the unclipped L2-penalized Gamma-QLIKE objective and gradient.

    For validated ``design`` (``(n, p+1)`` with a leading intercept column) and
    strictly positive ``y``, this is

        J(beta) = (1/n) sum_i [y_i exp(-x_i' beta) + x_i' beta]
                  + (lambda/2) sum_{j>=1} beta_j^2
        grad J  = (1/n) X' (1 - y * exp(-X beta)) + lambda [0, beta_1, ..., beta_p]'.

    The objective is convex on the unclipped linear predictor; relative clipping
    is applied only to the prediction map in :class:`FittedConvexQlike`, so the
    optimizer always sees an exact convex QMLE objective.  On floating-point
    overflow/non-finite evaluations, returns ``(inf, NaN vector)`` so line-search
    callers can reject the step safely.
    """
    beta_arr = np.asarray(beta, dtype=np.float64)
    design_arr = np.asarray(design, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    n = int(design_arr.shape[0])
    lam = float(l2_penalty)
    raw_eta = design_arr @ beta_arr
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        exp_neg = np.exp(-raw_eta)
        val = float(np.mean(y_arr * exp_neg + raw_eta)) + 0.5 * lam * float(
            np.dot(beta_arr[1:], beta_arr[1:])
        )
        grad = design_arr.T @ (1.0 - y_arr * exp_neg) / n
        grad[1:] += lam * beta_arr[1:]
    if not (math.isfinite(val) and np.all(np.isfinite(grad))):
        return (math.inf, np.full_like(beta_arr, np.nan, dtype=np.float64))
    return val, grad


def convex_qlike_objective_and_gradient(
    params: np.ndarray,
    design: np.ndarray,
    y: np.ndarray,
    *,
    offset: np.ndarray | None = None,
    l2_penalty: float,
    penalty_mask: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Evaluate the unclipped QLIKE objective and gradient for a linear predictor.

    ``eta = offset + design @ params`` when ``offset`` is supplied.  The penalty
    is ``0.5 * l2_penalty * sum_j penalty_mask_j * params_j^2``; the default mask
    penalizes every coefficient, while the GLM anchor passes a mask with a zero
    entry for its unpenalized intercept.
    """
    params_arr = np.asarray(params, dtype=np.float64)
    design_arr = np.asarray(design, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    n = int(design_arr.shape[0])
    lam = float(l2_penalty)
    linear = design_arr @ params_arr
    raw_eta = linear if offset is None else offset + linear
    mask = (
        np.ones_like(params_arr)
        if penalty_mask is None
        else np.asarray(penalty_mask, dtype=np.float64)
    )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        exp_neg = np.exp(-raw_eta)
        val = float(np.mean(y_arr * exp_neg + raw_eta)) + 0.5 * lam * float(
            np.dot(mask * params_arr, params_arr)
        )
        grad = design_arr.T @ (1.0 - y_arr * exp_neg) / n + lam * mask * params_arr
    if not (math.isfinite(val) and np.all(np.isfinite(grad))):
        return (math.inf, np.full_like(params_arr, np.nan, dtype=np.float64))
    return val, grad


def solve_convex_qlike_linear(
    design: np.ndarray,
    y: np.ndarray,
    *,
    offset: np.ndarray | None,
    l2_penalty: float,
    initial: np.ndarray | None = None,
    max_iter: int = 400,
    grad_tol: float = 1e-4,
) -> tuple[np.ndarray, float]:
    """Minimize a convex L2-penalized QLIKE linear-residual objective.

    Uses L-BFGS-B with the exact analytic gradient and verifies the projected
    gradient norm before returning.  Callers may use this to compare a
    regularization path without silently accepting unconverged fits.
    """
    design_arr = np.asarray(design, dtype=np.float64)
    params0 = (
        np.zeros(design_arr.shape[1], dtype=np.float64)
        if initial is None
        else np.asarray(initial, dtype=np.float64)
    )
    if params0.shape != (design_arr.shape[1],):
        raise ValueError("initial weights shape mismatch with design columns")
    lam = float(l2_penalty)

    def obj_grad(weights: np.ndarray) -> tuple[float, np.ndarray]:
        return convex_qlike_objective_and_gradient(
            weights, design_arr, y, offset=offset, l2_penalty=lam
        )

    res = optimize.minimize(
        lambda w: obj_grad(w)[0],
        params0,
        jac=lambda w: obj_grad(w)[1],
        method="L-BFGS-B",
        options={"maxiter": max_iter, "ftol": 1e-14, "gtol": 1e-9},
    )
    weights = np.asarray(res.x, dtype=np.float64)
    if weights.shape != params0.shape or not np.all(np.isfinite(weights)):
        raise RuntimeError("convex QLIKE residual optimizer returned non-finite weights")
    _, grad = obj_grad(weights)
    gnorm = float(np.max(np.abs(grad))) if grad.size else 0.0
    if not math.isfinite(gnorm) or gnorm > grad_tol:
        raise RuntimeError(
            f"convex QLIKE residual optimizer did not converge (grad_inf={gnorm:.3e})"
        )
    return weights, gnorm


def _solve_convex_qlike(
    design: Array2D,
    y: Array1D,
    *,
    eta_ref: float,
    l2_penalty: float,
    model_name: str,
) -> Array1DP:
    b0 = np.zeros(design.shape[1], dtype=np.float64)
    b0[0] = eta_ref
    lam = float(l2_penalty)

    def obj_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
        return gamma_qlike_objective_and_gradient(beta, design, y, l2_penalty=lam)

    def obj(beta: np.ndarray) -> float:
        return obj_grad(beta)[0]

    def grad(beta: np.ndarray) -> np.ndarray:
        return obj_grad(beta)[1]

    res = optimize.minimize(
        obj, b0, jac=grad, method="BFGS", options={"gtol": 1e-10, "maxiter": 2000}
    )
    beta = np.asarray(res.x, dtype=np.float64)
    gnorm = _grad_inf_norm(grad, beta)
    if not res.success or not math.isfinite(gnorm) or gnorm > 1e-6:
        res2 = optimize.minimize(
            obj,
            beta if (np.all(np.isfinite(beta)) and math.isfinite(gnorm)) else b0,
            jac=grad,
            method="L-BFGS-B",
            options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 5000},
        )
        beta2 = np.asarray(res2.x, dtype=np.float64)
        gnorm2 = _grad_inf_norm(grad, beta2)
        if np.all(np.isfinite(beta2)) and (
            (not np.all(np.isfinite(beta)))
            or (not math.isfinite(gnorm))
            or (math.isfinite(gnorm2) and gnorm2 < gnorm)
            or (res2.success and math.isfinite(gnorm2) and gnorm2 <= max(gnorm, 1e-10))
        ):
            beta = beta2
            res = res2
            gnorm = gnorm2
    if not np.all(np.isfinite(beta)):
        raise RuntimeError(f"{model_name} produced non-finite beta")
    if not math.isfinite(gnorm) or gnorm > 1e-5:
        raise RuntimeError(
            f"{model_name} optimization failed: {res.message} (grad_inf={gnorm:.3e})"
        )
    return beta


@dataclass(frozen=True, slots=True)
class ConvexQlikeSpec:
    """Strictly convex L2 QLIKE Gamma-GLM with relative clipping.

    The convex Gamma quasi-likelihood is optimized on the unclipped linear
    predictor; relative clipping ``[eta_ref - 8, eta_ref + 8]`` is applied to
    predictions (and therefore preserves the convex optimization objective and
    exact scale equivariance). Scale-equivariant under positive multiplicative
    rescaling R_{>0}.
    """

    model_name: str = "m0-qlike-pdv-cj-vix"
    l2_penalty: float = 1e-2
    winsor_q: tuple[float, float] = (0.005, 0.995)
    eta_half_width: float = 8.0

    def __post_init__(self) -> None:
        name_obj = cast("object", self.model_name)
        if not isinstance(name_obj, str) or not name_obj.strip():
            raise ValueError("model_name must be a non-empty string")
        if coerce_finite_float(self.l2_penalty) is None or float(self.l2_penalty) < 0.0:
            raise ValueError("l2_penalty must be finite and non-negative")
        if coerce_finite_float(self.eta_half_width) is None or float(self.eta_half_width) <= 0.0:
            raise ValueError("eta_half_width must be finite and positive")
        if not is_quantile_pair(self.winsor_q):
            raise ValueError(f"Invalid winsor_q={self.winsor_q!r}")

    @jaxtyped(typechecker=beartype)
    def fit(self, x_train: Array2D, y_train: Array1D) -> FittedConvexQlike:
        x = np.asarray(x_train, dtype=np.float64)
        y = np.asarray(y_train, dtype=np.float64)
        if x.ndim != 2 or y.ndim != 1 or x.shape[0] != y.shape[0]:
            raise ValueError(f"Shape mismatch: x={x.shape}, y={y.shape}")
        if x.shape[0] < 2:
            raise ValueError("Need at least two training observations to fit the QLIKE GLM.")
        if not np.all(np.isfinite(x)):
            raise ValueError("x_train contains non-finite values")
        if not np.all(np.isfinite(y)) or np.any(y <= 0.0):
            raise ValueError(
                "Target realized variance y_train must be finite and strictly positive."
            )

        std = FoldStandardizer.fit(x, self.winsor_q)
        xs = std.transform(x)
        n: Final[int] = int(xs.shape[0])
        # Zero-variance standardized columns are collinear with the intercept; the L2
        # optimum sets their coefficients exactly to 0. Solve the identified subset so
        # nested models with currently-unobserved features reduce exactly to their parent.
        active = np.ptp(xs, axis=0) > 1e-12
        design = np.column_stack([np.ones(n, dtype=np.float64), xs[:, active]])
        with np.errstate(over="ignore", invalid="ignore"):
            mean_y = float(np.mean(y))
        if not math.isfinite(mean_y) or mean_y <= 0.0:
            raise ValueError("y_train mean must be finite and strictly positive.")
        eta_ref = float(np.log(mean_y))
        if not math.isfinite(eta_ref):
            raise ValueError("y_train log-mean eta_ref must be finite.")
        beta_active = _solve_convex_qlike(
            design,
            y,
            eta_ref=eta_ref,
            l2_penalty=float(self.l2_penalty),
            model_name=self.model_name,
        )
        beta = np.zeros(xs.shape[1] + 1, dtype=np.float64)
        beta[0] = beta_active[0]
        beta[1:][active] = beta_active[1:]
        return FittedConvexQlike(std, beta, eta_ref, float(self.eta_half_width))
