"""Exact mathematical primitives: normalized decay monoid and BNS split.

All functions here are pure and dependency-light (NumPy/SciPy).  The key
invariants are:

* price scaling ``P -> c*P, c > 0`` leaves log-return, RV, BV, TQ and BNS
  jump statistics exactly scale-covariant (``RV -> c^2 RV``, ``Z`` invariant);
* the 4-tuple normalized exponential-decay monoid is associative and
  non-commutative in exact arithmetic and normalized from the first
  observation (no warmup bias);
* Studentized PDV leverage divides by the exact L2 weight-concentration scale
  ``sqrt(sum_j alpha_j^2)`` so it is invariant to price level and common return
  /volatility rescaling (up to the numerical ``eps`` floor); under ideal
  zero-mean, serially uncorrelated, homoscedastic returns with a known variance
  proxy it is standardized to approximately unit variance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
from scipy import stats

from vol_core.algebra import MIN_DECAY_FACTOR, AffineDecay
from vol_core.validation import is_finite_number, require_float

MU_4_3: float = (2.0 ** (2.0 / 3.0)) * math.gamma(7.0 / 6.0) / math.gamma(0.5)
THETA_BNS: float = (math.pi / 2.0) ** 2 + math.pi - 5.0
BNS_DEFAULT_ALPHA: Final[float] = 0.01
BNS_DEFAULT_Z_THRESHOLD: Final[float] = float(stats.norm.ppf(1.0 - BNS_DEFAULT_ALPHA))
_LOG_252: Final[float] = math.log(252.0)


def log_daily_variance_from_annualized_vol(vol: float) -> float:
    """Return ``log(vol^2 / 252)`` for a positive finite annualized volatility.

    Uses the direct formula on the ordinary range so existing outputs are
    bit-identical, and falls back to ``2*log(vol) - log(252)`` only when
    ``vol^2 / 252`` underflows to zero or overflows to infinity.
    """
    v = require_float("vol", vol, minimum=0.0, strictly_greater=True)
    variance = (v * v) / 252.0
    if variance > 0.0 and math.isfinite(variance):
        return math.log(variance)
    return 2.0 * math.log(v) - _LOG_252


def log_positive_ratio(numerator: float, denominator: float) -> float:
    """Return ``log(numerator / denominator)`` stably for positive finite inputs.

    Preserves the direct quotient path for ordinary values and falls back to the
    difference of logs only when the quotient underflows to zero or overflows.
    """
    num = require_float("numerator", numerator, minimum=0.0, strictly_greater=True)
    den = require_float("denominator", denominator, minimum=0.0, strictly_greater=True)
    ratio = num / den
    if ratio > 0.0 and math.isfinite(ratio):
        return math.log(ratio)
    return math.log(num) - math.log(den)


# ---------------------------------------------------------------------------
# Normalized exponential-decay monoid (4F-PDV + irregular news arrivals)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NormDecayElem:
    """One element ``(a, num, w1, w2)`` of the normalized decay monoid.

    ``w1``/``w2`` are non-negative cumulative weight mass moments, so an
    element with ``w1 = 0`` carries no observations (the monoid identity is
    ``(1, 0, 0, 0)``).  The scalar accessors on a zero-mass element are
    explicitly totalized sentinels for defensive callers, not statistical
    estimates; use :attr:`has_mass` before consuming them.
    """

    a: float
    num: float
    w1: float
    w2: float

    @property
    def has_mass(self) -> bool:
        """Return True iff the element contains at least one weighted observation."""
        return self.w1 > 0.0

    @property
    def mean(self) -> float:
        """Exact weighted average ``num / w1``; ``0.0`` sentinel when ``w1 == 0``."""
        return self.num / self.w1 if self.w1 > 0.0 else 0.0

    @property
    def effective_std_scale(self) -> float:
        """L2 concentration ``sqrt(w2) / w1``; ``1.0`` sentinel when ``w1 == 0``."""
        return math.sqrt(self.w2) / self.w1 if self.w1 > 0.0 else 1.0


class NormalizedDecayMonoid:
    """Chronological weighted-kernel monoid ``(a, num, w1, w2)``.

    The four components encode a finite weighted measure over past observations
    expressed at the latest observation time in the sequence: ``a`` is the
    decay factor accumulated from the first to the last element, ``num`` the
    decayed numerator ``sum_j alpha_raw_j * x_j``, and ``(w1, w2)`` the first and
    squared-weight totals ``sum_j alpha_raw_j`` and ``sum_j alpha_raw_j^2``.
    Composing chronological blocks ``first`` then ``second`` applies the
    second block's contraction ``a2`` to all first-block entries::

        (a2*a1, a2*num1 + num2, a2*w1_1 + w1_2, a2^2*w2_1 + w2_2)

    with identity ``(1, 0, 0, 0)``.  This is the semidirect-product monoid
    ``(R_{>0}, *) |x (R x R_{>=0} x R_{>=0})`` with action
    ``a . (num, w1, w2) = (a*num, a*w1, a^2*w2)``; the affine composition law
    ``(a2*a1, a2*b1 + b2)`` is recovered on the ``w1 = w2 = 0`` slice via
    :meth:`project_affine`.  That slice is exactly the group of units of this
    monoid (isomorphic to ``Aff^+(R)``), while any element with positive weight
    mass is non-invertible because ``w1``/``w2`` can only accumulate under
    composition.  The 4-tuple is therefore *not* isomorphic to the 2-tuple
    affine group: the extra cumulative moments break invertibility, and the
    operation is associative and non-commutative in exact arithmetic.

    The normalized weights ``alpha_j = alpha_raw_j / w1`` sum to one from the
    first observation onward (zero warmup bias), so ``mean = num / w1`` is the
    exact exponentially weighted average and
    ``effective_std_scale = sqrt(w2) / w1 = sqrt(sum_j alpha_j^2)`` is the exact
    L2 concentration factor entering Studentized leverage.

    For a regular observation ``x_t`` with decay factor
    ``a_t = exp(-lambda * dt_t)``, the standard lift uses ``w_t = 1 - a_t``.  By
    convention a zero time gap (``dt_t = 0``) is treated as a unit-weight
    impulse (``w_t = 1``), matching the irregular-arrival impulse convention and
    avoiding a singular ``0/0`` normalization for collocated observations.
    Underflow of the contraction product is clamped at ``MIN_DECAY_FACTOR`` to
    preserve positivity/closure in IEEE-754 arithmetic; the clamp is inactive on
    the ordinary path and can break exact associativity only in that extreme
    underflow regime.
    """

    @property
    def empty(self) -> NormDecayElem:
        return NormDecayElem(1.0, 0.0, 0.0, 0.0)

    @staticmethod
    def project_affine(elem: NormDecayElem) -> AffineDecay:
        """Monoid homomorphism to ``Aff^+(R)``: ``(a, num, w1, w2) -> (a, num)``.

        The projection is onto because any ``(a, b)`` lifts to
        ``NormDecayElem(a, b, 0.0, 0.0)``, and it restricts to an isomorphism on
        the unit-group slice ``w1 = w2 = 0`` (a retraction onto the units).
        """
        return AffineDecay(a=elem.a, b=elem.num)

    def combine(self, first: NormDecayElem, second: NormDecayElem) -> NormDecayElem:
        if not all(
            is_finite_number(v)
            for v in (
                first.a,
                first.num,
                first.w1,
                first.w2,
                second.a,
                second.num,
                second.w1,
                second.w2,
            )
        ):
            raise ValueError("NormalizedDecayMonoid elements must be finite.")
        if first.a <= 0.0 or second.a <= 0.0:
            raise ValueError("NormalizedDecayMonoid contraction factors must be positive.")
        if first.w1 < 0.0 or first.w2 < 0.0 or second.w1 < 0.0 or second.w2 < 0.0:
            raise ValueError("NormalizedDecayMonoid weights must be non-negative.")
        raw_a = second.a * first.a
        num = second.a * first.num + second.num
        w1 = second.a * first.w1 + second.w1
        a2_sq = second.a * second.a
        w2_term = 0.0 if not math.isfinite(a2_sq) and first.w2 == 0.0 else a2_sq * first.w2
        w2 = max(w2_term + second.w2, 0.0)
        if not all(math.isfinite(float(v)) for v in (raw_a, num, w1, w2)):
            raise ValueError("NormalizedDecayMonoid composition overflowed.")
        return NormDecayElem(
            a=max(raw_a, MIN_DECAY_FACTOR),
            num=num,
            w1=w1,
            w2=w2,
        )

    @staticmethod
    def from_regular_obs(
        value: float, half_life_days: float, dt_days: float = 1.0
    ) -> NormDecayElem:
        """Lift one regular-grid observation into the 4-tuple monoid.

        ``dt_days > 0`` uses the exact continuous-time weight ``1 - exp(-lambda*dt)``
        (with an ``expm1`` fallback when the gap is so small that ``exp`` rounds to
        one).  ``dt_days == 0`` is an impulse at the current instant and receives
        unit weight, matching :meth:`from_impulse`.
        """
        value = require_float("value", value)
        half_life_days = require_float(
            "half_life_days", half_life_days, minimum=0.0, strictly_greater=True
        )
        dt_days = require_float("dt_days", dt_days, minimum=0.0)
        if dt_days == 0.0:
            # A zero time gap is a unit-weight impulse at the current instant;
            # handle it before forming the exponent so extreme half-lives cannot
            # produce ``inf * 0 = NaN``.
            return NormDecayElem(a=1.0, num=value, w1=1.0, w2=1.0)
        # Form the dimensionless ratio first: dt/half_life is scale-free, so
        # subnormal inputs of similar magnitude cannot overflow an intermediate
        # reciprocal before multiplying by dt.
        exponent = -math.log(2.0) * (dt_days / half_life_days)
        if math.isnan(exponent):
            raise ValueError("NormalizedDecayMonoid observation exponent is non-finite.")
        a = math.exp(exponent)
        if not math.isfinite(a):
            raise ValueError("NormalizedDecayMonoid observation decay factor is non-finite.")
        if a <= 0.0:
            a = MIN_DECAY_FACTOR
        w = 1.0 - a
        if w == 0.0:
            # For ultra-small dt, exp(-x) rounds to 1.0 and ``1 - a`` loses the
            # positive weight entirely.  Recover it with expm1 without changing
            # the ordinary floating-point path above.
            w = -math.expm1(exponent)
        num = w * value
        w2 = w * w
        if not (math.isfinite(num) and math.isfinite(w2)):
            raise ValueError("NormalizedDecayMonoid observation overflowed.")
        return NormDecayElem(a=a, num=num, w1=w, w2=w2)

    @staticmethod
    def from_impulse(value: float, decay_factor: float, weight: float = 1.0) -> NormDecayElem:
        value = require_float("value", value)
        decay_factor = require_float(
            "decay_factor", decay_factor, minimum=0.0, strictly_greater=True
        )
        weight = require_float("weight", weight, minimum=0.0)
        num = weight * value
        w2 = weight * weight
        if not (math.isfinite(num) and math.isfinite(w2)):
            raise ValueError("Impulse element overflowed.")
        return NormDecayElem(a=decay_factor, num=num, w1=weight, w2=w2)


def studentized_pdv_leverage(
    ret_state: NormDecayElem, cont_var_state: NormDecayElem, eps: float = 1e-12
) -> float:
    """Return dimensionless ``z_k = R1 / (s_eff * sqrt(max(R2, 0) + eps))``.

    Here ``R1`` is a normalized weighted mean of returns with weights
    ``alpha_j`` (``sum_j alpha_j = 1``), ``s_eff = sqrt(sum_j alpha_j^2)`` is
    the exact L2 weight-concentration factor, and ``R2`` is a weighted mean of
    continuous variance.  Under ideal zero-mean, serially uncorrelated,
    conditionally homoscedastic returns with variance ``sigma^2`` one has
    ``Var(R1) = s_eff^2 * sigma^2``; if ``R2`` were the known constant
    ``sigma^2``, then ``z_k ~ N(0, 1)``.  In finite samples ``R2`` is itself an
    estimated weighted average, so the ratio is approximately standardized
    rather than exactly unit variance.  With ``eps = 0`` it is exactly invariant
    to price level and common return/volatility rescaling; ``eps > 0`` is a
    numerical stabilizer near zero variance and weakly breaks exact scale
    invariance when ``R2`` is tiny.  If either kernel carries zero weight mass,
    the statistic is undefined and the conservative sentinel ``0.0`` is returned
    (in particular an empty variance kernel is never treated as a tiny known
    variance through ``eps``).
    """
    eps = require_float("eps", eps, minimum=0.0)
    if ret_state.w1 <= 0.0 or cont_var_state.w1 <= 0.0:
        return 0.0
    r2 = max(cont_var_state.mean, 0.0)
    scale = ret_state.effective_std_scale * math.sqrt(r2 + eps)
    if scale <= 0.0 or not math.isfinite(scale):
        return 0.0
    z = ret_state.mean / scale
    return z if math.isfinite(z) else 0.0


# ---------------------------------------------------------------------------
# BNS continuous/jump decomposition
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BnsDecomposition:
    rv: float
    bv: float
    tq: float
    z_stat: float
    continuous: float
    jump: float


def bns_decompose(
    intraday_log_returns: np.ndarray, alpha: float = BNS_DEFAULT_ALPHA
) -> BnsDecomposition:
    """Andersen-Bollerslev-Diebold / BNS bipower jump split with ``RV = C + J``.

    Uses the finite-sample corrected bipower variation ``BV`` and realized
    tripower quarticity ``TQ`` (Barndorff-Nielsen & Shephard, 2004), the
    self-normalized jump statistic ``Z`` with denominator
    ``sqrt((theta/M) * max(1, TQ/BV^2))``, and one-sided Gaussian threshold
    ``Phi^{-1}(1-alpha)`` (default ``alpha=0.01``).  The decomposition is
    exactly additive by construction, with ``C >= 0`` and ``J >= 0``.
    """
    alpha = require_float(
        "alpha", alpha, minimum=0.0, maximum=1.0, strictly_greater=True, strictly_less=True
    )
    r = np.asarray(intraday_log_returns, dtype=np.float64)
    if r.ndim != 1:
        raise ValueError(f"intraday_log_returns must be 1-D, got shape {r.shape}.")
    if not np.all(np.isfinite(r)):
        raise ValueError("intraday_log_returns contains NaN or infinite values.")
    m = int(r.shape[0])
    if m < 3:
        raise ValueError(f"BNS requires M >= 3 intraday returns, got {m}.")

    abs_r = np.abs(r)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        rv = float(np.dot(r, r))
        bv = float((math.pi / 2.0) * (m / (m - 1.0)) * np.dot(abs_r[1:], abs_r[:-1]))
        fourth_thirds = abs_r ** (4.0 / 3.0)
        tq = float(
            m
            * (MU_4_3**-3)
            * (m / (m - 2.0))
            * np.sum(fourth_thirds[2:] * fourth_thirds[1:-1] * fourth_thirds[:-2])
        )
    if not (math.isfinite(rv) and math.isfinite(bv) and math.isfinite(tq)):
        raise ValueError("intraday_log_returns produce non-finite RV/BV/TQ.")
    if rv <= 0.0 or bv <= 0.0:
        # Degenerate sample (zero variation or zero bipower variation): no
        # statistically testable jump component is separated; preserve C+J=RV.
        return BnsDecomposition(rv, bv, tq, 0.0, rv, 0.0)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        denom = math.sqrt((THETA_BNS / m) * max(1.0, tq / (bv * bv)))
        z_stat = ((rv - bv) / rv) / denom
    if not (math.isfinite(float(z_stat)) and denom > 0.0):
        raise ValueError("BNS z-statistic is non-finite.")
    threshold = (
        BNS_DEFAULT_Z_THRESHOLD
        if alpha == BNS_DEFAULT_ALPHA
        else float(stats.norm.ppf(1.0 - alpha))
    )
    jump = max(rv - bv, 0.0) if z_stat > threshold else 0.0
    continuous = rv - jump
    return BnsDecomposition(
        rv=rv, bv=bv, tq=tq, z_stat=float(z_stat), continuous=float(continuous), jump=float(jump)
    )
