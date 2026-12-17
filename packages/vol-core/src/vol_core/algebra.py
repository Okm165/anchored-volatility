r"""Algebraic primitives: Result ADT, monoids/groups and SWAG queue.

The algebraic structures here are shared across the project:

* orientation-preserving affine maps ``x -> a*x + b`` (``a > 0``), which form the
  affine group ``Aff^+(R) = R_{>0} \ltimes R`` under chronological composition;
  decay streams use the forward-composition monoid interface, while ``inverse``
  exposes the exact group inverse for algebraic completeness and testing;
* the Chan-Golub-LeVeque variance monoid for numerically stable single-pass
  variance; and
* the Okasaki/Tangwongsan two-stack SWAG queue, which folds any associative
  monoid over a sliding window without subtraction drift.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final, Protocol

from vol_core.validation import is_finite_number, is_strict_int

# IEEE-754 smallest positive normal binary64.  Used only to saturate exact
# underflow of strictly positive decay factors while preserving closure of the
# numerical monoid operations.
MIN_DECAY_FACTOR: Final[float] = 2.2250738585072014e-308


def _strictly_positive_decay(value: float) -> float:
    return MIN_DECAY_FACTOR if value <= 0.0 else value


def _all_finite_scalars(values: tuple[object, ...]) -> bool:
    """Return True iff every field is a non-bool real number with finite float value."""
    return all(is_finite_number(value) for value in values)


@dataclass(frozen=True, slots=True)
class Ok[T]:
    value: T


@dataclass(frozen=True, slots=True)
class Err[E]:
    error: E


type Result[T, E] = Ok[T] | Err[E]


class Monoid[M](Protocol):
    @property
    def empty(self) -> M: ...

    def combine(self, first: M, second: M) -> M: ...


@dataclass(frozen=True, slots=True)
class AffineDecay:
    """Element ``(a, b)`` of the affine group ``Aff^+(R) = (R_{>0}, *) |x (R, +)``.

    Represents the map ``x -> a*x + b`` for irregular news decay.  In exact real
    arithmetic ``a > 0`` makes every element invertible
    (``(a, b)^{-1} = (1/a, -b/a)``), a group law exposed through
    :meth:`AffineDecayMonoid.inverse`; decay streams themselves only use causal
    forward composition.
    """

    a: float
    b: float


def _validate_affine_decay(elem: AffineDecay) -> None:
    if not _all_finite_scalars((elem.a, elem.b)):
        raise ValueError("AffineDecay values must be finite.")
    if elem.a <= 0.0:
        raise ValueError("AffineDecay contraction factors must be strictly positive.")


class AffineDecayMonoid:
    """Chronological composition of affine steps ``x -> a*x + b``.

    In exact arithmetic this is the orientation-preserving affine group
    ``Aff^+(R) = (R_{>0}, *) |x (R, +)``: ``a`` is a positive scale
    (a contraction ``a in (0, 1]`` for forward time decay) and ``b`` carries the
    accumulated news intensity.  ``combine(first, second)`` applies ``first``
    and then ``second``::

        x -> a2 * (a1*x + b1) + b2 = (a2*a1) * x + (a2*b1 + b2)

    Composition is associative, non-commutative, and has identity ``(1, 0)``.
    The class implements the forward-composition monoid interface plus the
    group inverse ``(a, b)^{-1} = (1/a, -b/a)`` for callers that need the full
    ``Aff^+(R)`` group structure.  Strictly positive ``a`` is preserved under
    IEEE-754 underflow by saturating to ``MIN_DECAY_FACTOR``; saturation is
    inactive on ordinary paths and only guarantees numerical closure in the
    extreme-underflow regime, where floating-point composition is no longer
    exactly associative or invertible.
    """

    @property
    def empty(self) -> AffineDecay:
        return AffineDecay(1.0, 0.0)

    def combine(self, first: AffineDecay, second: AffineDecay) -> AffineDecay:
        _validate_affine_decay(first)
        _validate_affine_decay(second)
        b = second.a * first.b + second.b
        a_product = second.a * first.a
        if not (math.isfinite(a_product) and math.isfinite(b)):
            raise ValueError("AffineDecay composition overflowed.")
        return AffineDecay(
            a=_strictly_positive_decay(a_product),
            b=b,
        )

    def inverse(self, elem: AffineDecay) -> AffineDecay:
        """Group inverse ``elem^{-1} = (1/a, -b/a)`` for ``a > 0``.

        Exact in real arithmetic; in IEEE-754 arithmetic it raises if the
        reciprocal or scaled translation overflows.  Saturated underflow
        elements are numerically invertible but only approximate the exact
        group inverse at the ordinary precision level.
        """
        _validate_affine_decay(elem)
        inv_a = 1.0 / elem.a
        inv_b = -elem.b / elem.a
        if not (math.isfinite(inv_a) and math.isfinite(inv_b)) or inv_a <= 0.0:
            raise ValueError("AffineDecay inverse overflowed.")
        return AffineDecay(a=inv_a, b=inv_b)

    @staticmethod
    def from_event(dt_seconds: float, weight: float, decay_rate_per_sec: float) -> AffineDecay:
        if not _all_finite_scalars((dt_seconds, weight, decay_rate_per_sec)):
            raise ValueError("AffineDecay event parameters must be finite")
        if dt_seconds < 0.0:
            raise ValueError(f"Non-causal negative dt_seconds={dt_seconds}")
        if decay_rate_per_sec < 0.0:
            raise ValueError(f"Negative decay_rate_per_sec={decay_rate_per_sec}")
        a = math.exp(-decay_rate_per_sec * dt_seconds)
        return AffineDecay(a=_strictly_positive_decay(a), b=weight)


@dataclass(frozen=True, slots=True)
class ChanMoments:
    count: int
    mean: float
    m2: float

    @property
    def variance(self) -> float:
        if self.count <= 0:
            return 0.0
        v = self.m2 / self.count
        return v if v > 0.0 else 0.0


class ChanVarianceMonoid:
    """Commutative single-pass variance monoid of Chan, Golub & LeVeque (1979).

    Elements are sufficient statistics ``(n, mean, M2)`` with ``M2 >= 0``;
    ``variance`` reports the population variance ``M2 / n`` (not the ``n-1``
    sample variance).  The parallel-combination update is numerically stable
    under large means and avoids catastrophic cancellation from subtracting
    sums of squares.
    """

    @property
    def empty(self) -> ChanMoments:
        return ChanMoments(0, 0.0, 0.0)

    def combine(self, first: ChanMoments, second: ChanMoments) -> ChanMoments:
        if not (
            is_strict_int(first.count)
            and is_strict_int(second.count)
            and first.count >= 0
            and second.count >= 0
        ):
            raise ValueError("ChanMoments counts must be non-negative integers.")
        if not _all_finite_scalars((first.mean, first.m2, second.mean, second.m2)):
            raise ValueError("ChanMoments numeric fields must be finite.")
        if first.m2 < 0.0 or second.m2 < 0.0:
            raise ValueError("ChanMoments m2 must be non-negative.")
        if first.count == 0:
            return second
        if second.count == 0:
            return first
        n = first.count + second.count
        delta = second.mean - first.mean
        mean = first.mean + delta * (second.count / n)
        m2 = first.m2 + second.m2 + (delta * delta) * (first.count * second.count / n)
        if not (math.isfinite(mean) and math.isfinite(m2)):
            raise ValueError("ChanMoments composition overflowed.")
        return ChanMoments(n, mean, m2)

    @staticmethod
    def from_observation(value: float) -> ChanMoments:
        if not is_finite_number(value):
            raise ValueError("ChanVarianceMonoid requires finite observations.")
        return ChanMoments(1, float(value), 0.0)


class SlidingMonoidQueue[M]:
    """Okasaki / Tangwongsan two-stack queue (SWAG) folding any associative monoid in O(1).

    Uses only ``combine`` (never a group inverse or expired-element subtraction),
    eliminating floating-point cancellation drift of sliding-window subtraction.
    The two stacks preserve chronological order for non-commutative monoids:
    the front aggregate precedes the back aggregate in ``query``.
    """

    def __init__(self, monoid: Monoid[M]) -> None:
        self._m: Final[Monoid[M]] = monoid
        self._front: list[tuple[M, M]] = []
        self._back: list[tuple[M, M]] = []

    def __len__(self) -> int:
        return len(self._front) + len(self._back)

    def push(self, elem: M) -> None:
        agg = elem if not self._back else self._m.combine(self._back[-1][1], elem)
        self._back.append((elem, agg))

    def pop(self) -> M:
        if not self._front:
            if not self._back:
                raise IndexError("pop from empty SlidingMonoidQueue")
            while self._back:
                elem, _ = self._back.pop()
                agg = elem if not self._front else self._m.combine(elem, self._front[-1][1])
                self._front.append((elem, agg))
        elem, _ = self._front.pop()
        return elem

    def query(self) -> M:
        if not self._front and not self._back:
            return self._m.empty
        if not self._front:
            return self._back[-1][1]
        if not self._back:
            return self._front[-1][1]
        return self._m.combine(self._front[-1][1], self._back[-1][1])


class CausalRollingZ:
    """Strictly causal rolling z-score using a SWAG queue over Chan moments.

    At each call ``score_and_push(x_t)`` the statistic uses only observations
    strictly before ``t``: the last ``window`` values stored in the queue
    (initially fewer during warmup).  The queue is a
    :class:`SlidingMonoidQueue` folding the commutative
    :class:`ChanVarianceMonoid`; no subtraction of expired moments is used, so
    the rolling population mean/variance are computed without cancellation
    drift.  A z-score of ``0.0`` is returned during warmup (fewer than
    ``min_history`` prior observations) or when the trailing standard deviation
    is numerically zero.
    """

    def __init__(self, window: int = 252, min_history: int = 20) -> None:
        if not is_strict_int(window) or window < 1:
            raise ValueError(f"window must be a positive integer, got {window!r}")
        self._window = window
        if not is_strict_int(min_history) or min_history < 1:
            raise ValueError(f"min_history must be a positive integer, got {min_history!r}")
        self._min_history = min_history
        if self._min_history > self._window:
            raise ValueError("min_history must be <= window")
        self._monoid = ChanVarianceMonoid()
        self._queue: SlidingMonoidQueue[ChanMoments] = SlidingMonoidQueue(self._monoid)

    @property
    def window(self) -> int:
        return self._window

    @property
    def history_length(self) -> int:
        return len(self._queue)

    def score_and_push(self, value: float) -> float:
        if not is_finite_number(value):
            raise ValueError("CausalRollingZ requires a finite observation")
        x = float(value)
        if len(self._queue) >= self._min_history:
            moments = self._queue.query()
            std = math.sqrt(max(moments.variance, 0.0))
            z = (x - moments.mean) / std if std > 1e-8 else 0.0
        else:
            z = 0.0
        self._queue.push(ChanVarianceMonoid.from_observation(x))
        if len(self._queue) > self._window:
            self._queue.pop()
        return float(z)
