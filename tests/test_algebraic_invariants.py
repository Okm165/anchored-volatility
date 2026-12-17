"""Hypothesis property-based tests for monoids, SWAG, QLIKE, purged CV and DM-HLN."""

from __future__ import annotations

import math
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from scipy import stats
from vol_core.algebra import (
    MIN_DECAY_FACTOR,
    AffineDecay,
    AffineDecayMonoid,
    ChanMoments,
    ChanVarianceMonoid,
    SlidingMonoidQueue,
)
from vol_core.math_exact import (
    BNS_DEFAULT_ALPHA,
    BNS_DEFAULT_Z_THRESHOLD,
    NormalizedDecayMonoid,
    NormDecayElem,
    bns_decompose,
    log_daily_variance_from_annualized_vol,
    log_positive_ratio,
    studentized_pdv_leverage,
)
from vol_eval.folds import embargoed_inner_split, purged_embargoed_kfold
from vol_eval.inference import dm_hln_test
from vol_eval.losses import patton_qlike

FINITE_FLOAT = st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False)
POS_FLOAT = st.floats(min_value=1e-8, max_value=1e4, allow_nan=False, allow_infinity=False)
UNIT_FLOAT = st.floats(min_value=1e-6, max_value=1.0, allow_nan=False, allow_infinity=False)


# ---------------------------------------------------------------------------
# AffineDecayMonoid
# ---------------------------------------------------------------------------


@settings(max_examples=200, deadline=None)
@given(
    a1=UNIT_FLOAT,
    b1=FINITE_FLOAT,
    a2=UNIT_FLOAT,
    b2=FINITE_FLOAT,
    a3=UNIT_FLOAT,
    b3=FINITE_FLOAT,
)
def test_affine_decay_monoid_associative_identity(
    a1: float, b1: float, a2: float, b2: float, a3: float, b3: float
) -> None:
    m = AffineDecayMonoid()
    x = AffineDecay(a1, b1)
    y = AffineDecay(a2, b2)
    z = AffineDecay(a3, b3)
    left = m.combine(m.combine(x, y), z)
    right = m.combine(x, m.combine(y, z))
    assert math.isclose(left.a, right.a, rel_tol=1e-14, abs_tol=1e-15)
    assert math.isclose(left.b, right.b, rel_tol=1e-12, abs_tol=1e-12)
    assert m.combine(m.empty, x) == x
    assert m.combine(x, m.empty) == x


def test_affine_decay_monoid_non_commutative_and_event() -> None:
    m = AffineDecayMonoid()
    x = AffineDecay(0.7, 1.0)
    y = AffineDecay(0.4, -0.5)
    assert m.combine(x, y) != m.combine(y, x)
    # The orientation-preserving affine maps a > 0 form a non-abelian group.
    inv = AffineDecay(a=1.0 / x.a, b=-x.b / x.a)
    left = m.combine(x, inv)
    right = m.combine(inv, x)
    assert math.isclose(left.a, 1.0, rel_tol=1e-15)
    assert math.isclose(left.b, 0.0, abs_tol=1e-15)
    assert math.isclose(right.a, 1.0, rel_tol=1e-15)
    assert math.isclose(right.b, 0.0, abs_tol=1e-15)
    m = AffineDecayMonoid()
    old_shock = AffineDecay(1.0, 1.0)
    today_step = AffineDecayMonoid.from_event(
        dt_seconds=3600.0, weight=1.0, decay_rate_per_sec=math.log(2) / 3600.0
    )
    forward = m.combine(old_shock, today_step)
    backward = m.combine(today_step, old_shock)
    assert not math.isclose(forward.b, backward.b, rel_tol=1e-6)
    assert math.isclose(forward.b, 1.5, rel_tol=1e-12)
    assert math.isclose(forward.a, 0.5, rel_tol=1e-12)
    with pytest.raises(ValueError):
        AffineDecayMonoid.from_event(-1.0, 1.0, 0.1)
    with pytest.raises(ValueError):
        m.combine(AffineDecay(0.0, 1.0), today_step)
    # Extreme elapsed time underflows exp(-rate*dt) in IEEE-754; the monoid must
    # remain closed with a strictly positive contraction factor.
    tiny = AffineDecayMonoid.from_event(1e12, 2.0, 1.0)
    assert tiny.a == MIN_DECAY_FACTOR and tiny.b == 2.0
    assert m.combine(m.empty, tiny) == tiny
    assert m.combine(tiny, m.empty) == tiny
    with pytest.raises(ValueError, match="overflowed"):
        m.combine(AffineDecay(1e200, 0.0), AffineDecay(1e200, 0.0))


@settings(max_examples=200, deadline=None)
@given(
    a1=UNIT_FLOAT,
    b1=FINITE_FLOAT,
    a2=UNIT_FLOAT,
    b2=FINITE_FLOAT,
)
def test_affine_decay_group_inverse_and_anti_homomorphism(
    a1: float, b1: float, a2: float, b2: float
) -> None:
    m = AffineDecayMonoid()
    x = AffineDecay(a1, b1)
    y = AffineDecay(a2, b2)
    # Cancellation in a*0 + ... scales with the intermediate magnitude |b|/a.
    scale = max(1.0, abs(b1), abs(b2), abs(b1) / a1, abs(b2) / a2)
    for product in (m.combine(x, m.inverse(x)), m.combine(m.inverse(x), x)):
        assert math.isclose(product.a, 1.0, rel_tol=1e-13, abs_tol=1e-15)
        assert abs(product.b) <= 1e-12 * scale
    # Group inversion reverses the composition order: (x*y)^{-1} = y^{-1} * x^{-1}.
    inv_product = m.inverse(m.combine(x, y))
    reversed_inv = m.combine(m.inverse(y), m.inverse(x))
    assert math.isclose(inv_product.a, reversed_inv.a, rel_tol=1e-13, abs_tol=1e-15)
    assert math.isclose(inv_product.b, reversed_inv.b, rel_tol=1e-12, abs_tol=1e-12 * scale)
    # Inverse of the identity is identity; overflow/non-finite elements are rejected.
    assert m.inverse(m.empty) == m.empty
    with pytest.raises(ValueError, match="overflowed"):
        m.inverse(AffineDecay(5e-324, 1.0))


@settings(max_examples=60, deadline=None)
@given(
    b1=FINITE_FLOAT,
    b2=FINITE_FLOAT,
    b3=FINITE_FLOAT,
    r1=st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    r2=st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
)
def test_swag_affine_monoid_preserves_noncommutative_order(
    b1: float, b2: float, b3: float, r1: float, r2: float
) -> None:
    m = AffineDecayMonoid()
    elems = [
        AffineDecay(math.exp(-r1), b1),
        AffineDecay(math.exp(-r2), b2),
        AffineDecay(0.75, b3),
    ]
    q = SlidingMonoidQueue(m)
    for e in elems:
        q.push(e)
    expected = m.empty
    for e in elems:
        expected = m.combine(expected, e)
    got = q.query()
    assert math.isclose(got.a, expected.a, rel_tol=1e-13, abs_tol=1e-15)
    assert math.isclose(got.b, expected.b, rel_tol=1e-12, abs_tol=1e-12)
    while elems:
        assert q.pop() == elems[0]
        elems = elems[1:]
        expected = m.empty
        for e in elems:
            expected = m.combine(expected, e)
        got = q.query()
        assert math.isclose(got.a, expected.a, rel_tol=1e-13, abs_tol=1e-15)
        assert math.isclose(got.b, expected.b, rel_tol=1e-12, abs_tol=1e-12)


def test_affine_decay_one_parameter_subgroup_and_matrix_representation() -> None:
    """Verify Aff^+(R) as upper-triangular matrices and the decay one-parameter subgroup."""
    m = AffineDecayMonoid()
    lam = math.log(2.0) / (6.0 * 3600.0)
    dt1, dt2 = 1800.0, 5400.0
    step1 = AffineDecayMonoid.from_event(dt1, 0.0, lam)
    step2 = AffineDecayMonoid.from_event(dt2, 0.0, lam)
    combined = m.combine(step1, step2)
    direct = AffineDecayMonoid.from_event(dt1 + dt2, 0.0, lam)
    # Decay maps form a one-parameter subgroup: D(t1) then D(t2) = D(t1+t2).
    assert math.isclose(combined.a, direct.a, rel_tol=1e-14, abs_tol=1e-15)
    assert math.isclose(combined.b, direct.b, rel_tol=1e-14, abs_tol=1e-15)

    # Matrix representation: (a, b) <-> [[a, b], [0, 1]], composition is matrix product.
    def mat(elem: AffineDecay) -> np.ndarray:
        return np.array([[elem.a, elem.b], [0.0, 1.0]], dtype=np.float64)

    x = AffineDecay(0.7, 1.25)
    y = AffineDecay(0.4, -0.75)
    assert np.allclose(mat(m.combine(x, y)), mat(y) @ mat(x), rtol=1e-14, atol=1e-15)
    assert np.allclose(mat(m.inverse(x)), np.linalg.inv(mat(x)), rtol=1e-14, atol=1e-15)
    # The subgroup is abelian on pure contractions, while full Aff^+(R) is non-abelian.
    assert np.allclose(
        mat(m.combine(step1, step2)), mat(m.combine(step2, step1)), rtol=1e-14, atol=1e-15
    )
    assert not np.allclose(mat(m.combine(x, y)), mat(m.combine(y, x)), rtol=1e-3, atol=1e-3)


# ---------------------------------------------------------------------------
# NormalizedDecayMonoid
# ---------------------------------------------------------------------------


@settings(max_examples=200, deadline=None)
@given(
    x1=FINITE_FLOAT,
    x2=FINITE_FLOAT,
    x3=FINITE_FLOAT,
    hl=st.floats(min_value=0.2, max_value=100.0, allow_nan=False, allow_infinity=False),
    dt1=st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    dt2=st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    dt3=st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
)
def test_normalized_decay_monoid_associative_identity(
    x1: float, x2: float, x3: float, hl: float, dt1: float, dt2: float, dt3: float
) -> None:
    m = NormalizedDecayMonoid()
    e1 = NormalizedDecayMonoid.from_regular_obs(x1, hl, dt1)
    e2 = NormalizedDecayMonoid.from_regular_obs(x2, hl, dt2)
    e3 = NormalizedDecayMonoid.from_regular_obs(x3, hl, dt3)
    left = m.combine(m.combine(e1, e2), e3)
    right = m.combine(e1, m.combine(e2, e3))
    assert math.isclose(left.a, right.a, rel_tol=1e-13, abs_tol=1e-15)
    assert math.isclose(left.num, right.num, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(left.w1, right.w1, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(left.w2, right.w2, rel_tol=1e-12, abs_tol=1e-12)
    assert m.combine(m.empty, e1) == e1
    assert m.combine(e1, m.empty) == e1


def test_normalized_decay_three_day_worked_trace() -> None:
    m = NormalizedDecayMonoid()
    a_expected = math.exp(-math.log(2.0) / 3.0)
    w_expected = 1.0 - a_expected
    d1 = NormalizedDecayMonoid.from_regular_obs(-0.02, 3.0, 1.0)
    d2 = NormalizedDecayMonoid.from_regular_obs(0.005, 3.0, 1.0)
    d3 = NormalizedDecayMonoid.from_regular_obs(-0.015, 3.0, 1.0)
    assert math.isclose(d1.a, 0.793701, rel_tol=1e-6)
    assert math.isclose(d1.w1, w_expected, rel_tol=1e-12)
    assert math.isclose(d1.num, w_expected * -0.02, rel_tol=1e-12)
    assert math.isclose(d1.w2, w_expected * w_expected, rel_tol=1e-12)
    assert math.isclose(d1.mean, -0.02, rel_tol=1e-12)
    assert math.isclose(d1.effective_std_scale, 1.0, rel_tol=1e-12)

    s12 = m.combine(d1, d2)
    alpha12 = np.array([a_expected, 1.0]) / (1.0 + a_expected)
    expected_mean12 = float(np.dot(alpha12, [-0.02, 0.005]))
    assert math.isclose(s12.mean, expected_mean12, rel_tol=1e-12)
    assert math.isclose(
        s12.effective_std_scale, math.sqrt(float(np.sum(alpha12**2))), rel_tol=1e-12
    )
    assert math.isclose(s12.a, a_expected**2, rel_tol=1e-12)

    s123 = m.combine(s12, d3)
    raw: npt.NDArray[np.float64] = np.array([a_expected**2, a_expected, 1.0], dtype=np.float64)
    alpha = raw / raw.sum()
    assert np.allclose(alpha, [0.2599, 0.3275, 0.4126], atol=6e-5)
    assert math.isclose(float(alpha.sum()), 1.0, abs_tol=1e-15)
    expected_mean = float(np.dot(alpha, [-0.02, 0.005, -0.015]))
    assert math.isclose(s123.mean, expected_mean, rel_tol=1e-12)
    assert math.isclose(s123.effective_std_scale, math.sqrt(float(np.sum(alpha**2))), rel_tol=1e-12)
    assert math.isclose(s123.effective_std_scale, 0.5874, abs_tol=5e-5)
    left = m.combine(m.combine(d1, d2), d3)
    right = m.combine(d1, m.combine(d2, d3))
    assert abs(left.num - right.num) < 1e-18
    assert abs(left.w1 - right.w1) < 1e-18
    assert abs(left.w2 - right.w2) < 1e-18


def test_normalized_decay_monoid_units_and_affine_projection() -> None:
    m = NormalizedDecayMonoid()
    aff = AffineDecayMonoid()
    # The unit group of the 4-tuple monoid is exactly the w1=w2=0 slice and is
    # isomorphic to Aff^+(R): (a, num, 0, 0) <-> (a, num).
    for a, num in ((0.5, 2.0), (1.25, -3.0)):
        unit = NormDecayElem(a, num, 0.0, 0.0)
        inverse = NormDecayElem(1.0 / a, -num / a, 0.0, 0.0)
        for product in (m.combine(unit, inverse), m.combine(inverse, unit)):
            assert math.isclose(product.a, 1.0, rel_tol=1e-15)
            assert math.isclose(product.num, 0.0, abs_tol=1e-14)
            assert product.w1 == 0.0 and product.w2 == 0.0
    # Positive weight mass can never be cancelled because combine only adds
    # non-negative weight terms, so such elements are not invertible.
    positive_mass = NormDecayElem(0.5, 0.0, 0.1, 0.01)
    assert m.combine(positive_mass, m.empty).w1 > 0.0
    assert m.combine(m.empty, positive_mass).w1 > 0.0
    # Projection (a, num, w1, w2) -> (a, num) is a monoid homomorphism to the
    # affine group law (the weights form the semidirect-product fibre), and the
    # unit-group slice is the image of a section.
    x = NormDecayElem(0.7, 1.5, 0.4, 0.16)
    y = NormDecayElem(0.6, -0.2, 0.3, 0.09)
    z = m.combine(x, y)
    proj_z = aff.combine(m.project_affine(x), m.project_affine(y))
    assert m.project_affine(z) == proj_z
    unit = NormDecayElem(0.8, -1.25, 0.0, 0.0)
    assert m.project_affine(unit) == AffineDecay(0.8, -1.25)
    # Zero-mass accessors are explicit sentinels; has_mass distinguishes them.
    assert not m.empty.has_mass
    assert m.empty.mean == 0.0
    assert m.empty.effective_std_scale == 1.0
    assert m.from_regular_obs(2.5, half_life_days=3.0, dt_days=1.0).has_mass


def test_normalized_decay_monoid_weighted_measure_equivalence_and_order() -> None:
    m = NormalizedDecayMonoid()
    hl = 5.5
    lam = math.log(2.0) / hl
    values = [-0.018, 0.004, 0.011, -0.007]
    gaps = [1.0, 3.0, 0.25, 2.0]
    elems = [
        NormalizedDecayMonoid.from_regular_obs(v, hl, dt)
        for v, dt in zip(values, gaps, strict=True)
    ]
    agg = m.empty
    for e in elems:
        agg = m.combine(agg, e)
    # Direct chronological weighted-measure calculation: observation k is decayed
    # by every later gap, then normalized by the total raw weight.
    raw_weights = np.array(
        [
            elems[k].w1 * math.prod(math.exp(-lam * gaps[j]) for j in range(k + 1, len(elems)))
            for k in range(len(elems))
        ],
        dtype=np.float64,
    )
    alpha = raw_weights / float(raw_weights.sum())
    assert math.isclose(agg.w1, float(raw_weights.sum()), rel_tol=1e-12)
    assert math.isclose(agg.mean, float(np.dot(alpha, values)), rel_tol=1e-12, abs_tol=1e-14)
    assert math.isclose(agg.effective_std_scale, math.sqrt(float(np.sum(alpha**2))), rel_tol=1e-12)
    assert math.isclose(agg.a, math.prod(e.a for e in elems), rel_tol=1e-12)
    # Non-commutative: time order changes the decayed weighted average.
    assert m.combine(elems[0], elems[1]).mean != pytest.approx(
        m.combine(elems[1], elems[0]).mean, rel=1e-9, abs=1e-9
    )


def test_bns_positive_scale_homogeneity_and_z_invariance() -> None:
    r = np.array([0.004, -0.003, 0.002, -0.005, 0.011, -0.002, 0.003, -0.001, 0.002, -0.004])
    base = bns_decompose(r)
    c = 7.5
    scaled = bns_decompose(c * r)
    assert math.isclose(scaled.rv, c * c * base.rv, rel_tol=1e-13)
    assert math.isclose(scaled.bv, c * c * base.bv, rel_tol=1e-13)
    assert math.isclose(scaled.tq, c**4 * base.tq, rel_tol=1e-12)
    assert math.isclose(scaled.z_stat, base.z_stat, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(scaled.continuous, c * c * base.continuous, rel_tol=1e-13)
    assert math.isclose(scaled.jump, c * c * base.jump, rel_tol=1e-13)
    assert scaled.continuous + scaled.jump == pytest.approx(scaled.rv, rel=1e-15, abs=1e-18)


def test_monoid_scalar_validation_and_extreme_log_helpers() -> None:
    aff = AffineDecayMonoid()
    step = AffineDecay(0.5, 1.0)
    for bad in (
        AffineDecay(cast("Any", True), 0.0),
        AffineDecay(cast("Any", "0.5"), 0.0),
        AffineDecay(0.5, cast("Any", "1.0")),
        AffineDecay(cast("Any", None), 0.0),
    ):
        with pytest.raises(ValueError, match="finite"):
            aff.combine(step, bad)
    for args in (
        (cast("Any", "1.0"), 1.0, 0.1),
        (1.0, cast("Any", False), 0.1),
        (1.0, 1.0, cast("Any", None)),
    ):
        with pytest.raises(ValueError, match="finite"):
            AffineDecayMonoid.from_event(*args)

    chan = ChanVarianceMonoid()
    obs = chan.from_observation(1.0)
    for bad_obs in (
        ChanMoments(1, cast("Any", True), 0.0),
        ChanMoments(1, cast("Any", "1.0"), 0.0),
        ChanMoments(1, 1.0, cast("Any", None)),
    ):
        with pytest.raises(ValueError, match="finite"):
            chan.combine(obs, bad_obs)

    ndm = NormalizedDecayMonoid()
    for bad_elem in (
        NormDecayElem(cast("Any", True), 0.0, 1.0, 1.0),
        NormDecayElem(cast("Any", "1.0"), 0.0, 1.0, 1.0),
        NormDecayElem(1.0, cast("Any", None), 1.0, 1.0),
    ):
        with pytest.raises(ValueError, match="finite"):
            ndm.combine(ndm.empty, bad_elem)

    # Ordinary path is bit-identical to the direct formula; extreme finite values
    # underflowing/overflowing vol^2 or vol ratios remain finite via log identities.
    vix = 20.0
    assert log_daily_variance_from_annualized_vol(vix) == math.log((vix * vix) / 252.0)
    assert log_positive_ratio(22.0, vix) == math.log(22.0 / vix)
    for vol in (1e-200, 1e200):
        got = log_daily_variance_from_annualized_vol(vol)
        assert math.isfinite(got)
        assert math.isclose(got, 2.0 * math.log(vol) - math.log(252.0), rel_tol=1e-14)
    for num, den in ((1e-300, 1e300), (1e300, 1e-300)):
        got = log_positive_ratio(num, den)
        assert math.isfinite(got)
        assert math.isclose(got, math.log(num) - math.log(den), rel_tol=1e-14)


def test_normalized_decay_tiny_positive_dt_preserves_weight() -> None:
    m = NormalizedDecayMonoid()
    elem = m.from_regular_obs(3.25, half_life_days=3.0, dt_days=1e-20)
    assert elem.a == 1.0
    assert elem.w1 > 0.0
    assert math.isclose(elem.num, elem.w1 * 3.25, rel_tol=1e-15)
    assert math.isclose(elem.mean, 3.25, rel_tol=1e-12)
    assert math.isclose(elem.effective_std_scale, 1.0, rel_tol=1e-12)
    assert math.isclose(elem.w2, elem.w1 * elem.w1, rel_tol=1e-15)
    zero_dt = m.from_regular_obs(3.25, half_life_days=3.0, dt_days=0.0)
    assert zero_dt.a == 1.0 and zero_dt.w1 == 1.0 and zero_dt.w2 == 1.0
    assert zero_dt.mean == 3.25
    # Extreme half-lives must not produce NaN through inf * 0 at dt_days == 0.
    extreme_zero_dt = m.from_regular_obs(2.0, half_life_days=5e-324, dt_days=0.0)
    assert extreme_zero_dt == NormDecayElem(1.0, 2.0, 1.0, 1.0)
    assert all(
        math.isfinite(v) for v in (extreme_zero_dt.a, extreme_zero_dt.num, extreme_zero_dt.w1)
    )
    # Scale-free dt/half_life ratio keeps subnormal equal-scale inputs exact.
    subnormal = m.from_regular_obs(3.0, half_life_days=5e-324, dt_days=5e-324)
    assert math.isclose(subnormal.a, 0.5, rel_tol=1e-15)
    assert math.isclose(subnormal.w1, 0.5, rel_tol=1e-15)
    assert math.isclose(subnormal.mean, 3.0, rel_tol=1e-15)


def test_normalized_decay_monoid_rejects_overflow() -> None:
    m = NormalizedDecayMonoid()
    huge = NormDecayElem(1.0, 1e308, 1.0, 1.0)
    with pytest.raises(ValueError, match="overflowed"):
        m.combine(huge, huge)
    # Scaling by zero must not overflow when composed with a large contraction.
    scaled_zero = m.combine(m.empty, NormDecayElem(1e308, 0.0, 0.0, 0.0))
    assert scaled_zero.a == 1e308 and scaled_zero.w2 == 0.0
    with pytest.raises(ValueError, match="overflowed"):
        m.combine(NormDecayElem(1.0, 0.0, 0.0, 1e308), NormDecayElem(1e200, 0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="overflowed"):
        NormalizedDecayMonoid.from_impulse(1e308, decay_factor=1.0, weight=2.0)


def test_normalized_decay_mean_and_leverage_equivariance() -> None:
    m = NormalizedDecayMonoid()
    values = [-0.02, 0.005, -0.015, 0.03]
    hl = 3.0

    def fold(vals: list[float]) -> NormDecayElem:
        acc = m.empty
        for v in vals:
            acc = m.combine(acc, NormalizedDecayMonoid.from_regular_obs(v, hl, 1.0))
        return acc

    base = fold(values)
    shift = 7.3
    shifted = fold([v + shift for v in values])
    assert math.isclose(shifted.mean, base.mean + shift, rel_tol=1e-12, abs_tol=1e-14)
    assert math.isclose(shifted.w1, base.w1, rel_tol=1e-14)
    assert math.isclose(shifted.w2, base.w2, rel_tol=1e-14)
    assert math.isclose(shifted.effective_std_scale, base.effective_std_scale, rel_tol=1e-14)
    scale = 2.5
    scaled = fold([v * scale for v in values])
    assert math.isclose(scaled.mean, base.mean * scale, rel_tol=1e-12, abs_tol=1e-15)
    assert math.isclose(scaled.w1, base.w1, rel_tol=1e-14)
    assert math.isclose(scaled.w2, base.w2, rel_tol=1e-14)
    # Studentized leverage is exactly invariant to common return/volatility
    # rescaling when not regularized (eps=0); the epsilon floor is a numerical
    # stabilizer near zero variance.
    vol = NormalizedDecayMonoid.from_regular_obs(1e-4, hl, 1.0)
    vol_scaled = NormalizedDecayMonoid.from_regular_obs(1e-4 * scale * scale, hl, 1.0)
    z_base = studentized_pdv_leverage(base, vol, eps=0.0)
    z_scaled = studentized_pdv_leverage(scaled, vol_scaled, eps=0.0)
    assert math.isclose(z_base, z_scaled, rel_tol=1e-12, abs_tol=1e-14)


def test_studentized_leverage_worked_numbers() -> None:
    m = NormalizedDecayMonoid()
    r = m.empty
    for x in (-0.02, 0.005, -0.015):
        r = m.combine(r, NormalizedDecayMonoid.from_regular_obs(x, 3.0, 1.0))
    v = NormalizedDecayMonoid.from_regular_obs(1e-4, 3.0, 1.0)
    # Constant 1% daily variance with decay removed by using fresh equal-weight variance
    z = studentized_pdv_leverage(r, v)
    expected = r.mean / (r.effective_std_scale * math.sqrt(1e-4 + 1e-12))
    assert math.isclose(z, expected, rel_tol=1e-12)
    assert math.isclose(r.mean, -0.00975, abs_tol=2e-5)
    assert math.isclose(z, -1.6599, abs_tol=2e-3)
    # Empty state is finite zero, never NaN.  An empty volatility kernel is
    # undefined leverage, not a tiny variance regularized by eps.
    assert studentized_pdv_leverage(m.empty, m.empty) == 0.0
    assert studentized_pdv_leverage(r, m.empty, eps=1e-12) == 0.0
    assert studentized_pdv_leverage(m.empty, v, eps=1e-12) == 0.0


def test_studentized_leverage_unit_variance_simulation() -> None:
    rng = np.random.default_rng(0)
    n = 20000
    m = NormalizedDecayMonoid()
    ret = m.empty
    vol = m.empty
    zs: list[float] = []
    for _ in range(n):
        r = float(rng.normal(0.0, 0.01))
        if ret.w1 > 0 and vol.w1 > 0:
            zs.append(studentized_pdv_leverage(ret, vol, eps=1e-12))
        ret = m.combine(ret, NormalizedDecayMonoid.from_regular_obs(r, 3.0, 1.0))
        vol = m.combine(vol, NormalizedDecayMonoid.from_regular_obs(1e-4, 3.0, 1.0))
    # Under fixed 1% vol and zero-mean returns, z has approximately unit variance.
    arr = np.asarray(zs[50:], dtype=np.float64)
    assert 0.75 <= float(np.var(arr)) <= 1.35


def test_bns_default_threshold_matches_gaussian_one_sided_alpha() -> None:
    assert BNS_DEFAULT_ALPHA == 0.01
    assert math.isclose(
        BNS_DEFAULT_Z_THRESHOLD, float(stats.norm.ppf(0.99)), rel_tol=0.0, abs_tol=1e-15
    )
    r = np.array([0.0, 0.0, 0.01, 0.0, 0.0])
    default = bns_decompose(r)
    explicit = bns_decompose(r, alpha=BNS_DEFAULT_ALPHA)
    assert default == explicit
    assert default.continuous + default.jump == default.rv
    assert default.z_stat == 0.0 and default.jump == 0.0
    rng = np.random.default_rng(2)
    jump_returns = rng.normal(0.0, 0.001, 78)
    jump_returns[20] = 0.03
    detected = bns_decompose(jump_returns)
    assert detected.z_stat > BNS_DEFAULT_Z_THRESHOLD


# ---------------------------------------------------------------------------
# ChanVarianceMonoid and SWAG
# ---------------------------------------------------------------------------


@settings(max_examples=150, deadline=None)
@given(
    values=st.lists(
        st.floats(min_value=-1e5, max_value=1e5, allow_nan=False, allow_infinity=False),
        min_size=0,
        max_size=30,
    )
)
def test_chan_variance_monoid_exact_vs_numpy(values: list[float]) -> None:
    m = ChanVarianceMonoid()
    acc: ChanMoments = m.empty
    for v in values:
        acc = m.combine(acc, ChanVarianceMonoid.from_observation(v))
    if not values:
        assert acc == m.empty
        return
    arr = np.asarray(values, dtype=np.float64)
    assert acc.count == len(values)
    assert math.isclose(acc.mean, float(np.mean(arr)), rel_tol=1e-9, abs_tol=1e-8)
    assert math.isclose(acc.variance, float(np.var(arr)), rel_tol=1e-9, abs_tol=1e-7)


@settings(max_examples=100, deadline=None)
@given(
    values=st.lists(
        st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=20,
    ),
    shift=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
    scale=st.floats(min_value=0.01, max_value=100.0, allow_nan=False, allow_infinity=False),
)
def test_chan_variance_monoid_translation_and_scale_equivariance(
    values: list[float], shift: float, scale: float
) -> None:
    m = ChanVarianceMonoid()

    def fold(xs: list[float]) -> ChanMoments:
        acc = m.empty
        for x in xs:
            acc = m.combine(acc, ChanVarianceMonoid.from_observation(x))
        return acc

    base = fold(values)
    shifted = fold([x + shift for x in values])
    scaled = fold([scale * x for x in values])
    assert math.isclose(shifted.mean, base.mean + shift, rel_tol=1e-10, abs_tol=1e-9)
    assert math.isclose(shifted.m2, base.m2, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(scaled.mean, base.mean * scale, rel_tol=1e-10, abs_tol=1e-9)
    assert math.isclose(scaled.m2, base.m2 * scale * scale, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(scaled.variance, base.variance * scale * scale, rel_tol=1e-9, abs_tol=1e-9)


def test_chan_variance_monoid_rejects_nonfinite_composition() -> None:
    m = ChanVarianceMonoid()
    max_f = float(np.finfo(np.float64).max)
    a = ChanMoments(1, max_f, 0.0)
    b = ChanMoments(1, -max_f, 0.0)
    with pytest.raises(ValueError, match="overflowed"):
        m.combine(a, b)
    with pytest.raises(ValueError, match="overflowed"):
        m.combine(b, a)


def test_chan_variance_monoid_commutative_associative() -> None:
    m = ChanVarianceMonoid()
    vals = [1e6 + 1.0, 1e6 + 2.0, 1e6 - 3.0, 1e6 + 4.5]
    a = ChanVarianceMonoid.from_observation(vals[0])
    b = ChanVarianceMonoid.from_observation(vals[1])
    c = ChanVarianceMonoid.from_observation(vals[2])
    d = ChanVarianceMonoid.from_observation(vals[3])
    assert m.combine(a, b) == m.combine(b, a)
    left = m.combine(m.combine(a, b), m.combine(c, d))
    right = m.combine(a, m.combine(m.combine(b, c), d))
    assert math.isclose(left.mean, right.mean, rel_tol=1e-12)
    assert math.isclose(left.m2, right.m2, rel_tol=1e-10)
    # Catastrophic cancellation stress: variance of 1e6+small values must be small (~8.25).
    total = m.empty
    for v in vals:
        total = m.combine(total, ChanVarianceMonoid.from_observation(v))
    assert math.isclose(total.variance, float(np.var(vals)), rel_tol=1e-12)
    assert m.combine(m.empty, a) == a
    assert m.combine(a, m.empty) == a
    with pytest.raises(ValueError, match="non-negative"):
        m.combine(a, ChanMoments(1, 1.0, -1e-3))


@settings(max_examples=120, deadline=None)
@given(
    values=st.lists(FINITE_FLOAT, min_size=0, max_size=14),
    hl=st.floats(min_value=0.5, max_value=50.0, allow_nan=False, allow_infinity=False),
)
def test_swag_normalized_decay_equals_brute_force(values: list[float], hl: float) -> None:
    m = NormalizedDecayMonoid()
    q: SlidingMonoidQueue[NormDecayElem] = SlidingMonoidQueue(m)
    elems = [NormalizedDecayMonoid.from_regular_obs(v, hl, 1.0) for v in values]
    for e in elems:
        q.push(e)
    assert len(q) == len(elems)
    if not elems:
        assert q.query() == m.empty
    else:
        agg0 = q.query()
        brute0 = _fold(m, elems)
        assert math.isclose(agg0.num, brute0.num, rel_tol=1e-13, abs_tol=1e-14)
        assert math.isclose(agg0.w1, brute0.w1, rel_tol=1e-13, abs_tol=1e-14)
        assert math.isclose(agg0.w2, brute0.w2, rel_tol=1e-13, abs_tol=1e-14)
    remaining = list(elems)
    while remaining:
        agg = q.query()
        brute = _fold(m, remaining)
        assert math.isclose(agg.num, brute.num, rel_tol=1e-13, abs_tol=1e-14)
        assert math.isclose(agg.w1, brute.w1, rel_tol=1e-13, abs_tol=1e-14)
        assert math.isclose(agg.w2, brute.w2, rel_tol=1e-13, abs_tol=1e-14)
        popped = q.pop()
        assert popped == remaining.pop(0)
        assert len(q) == len(remaining)
    assert q.query() == m.empty
    with pytest.raises(IndexError):
        q.pop()


def _fold(m: NormalizedDecayMonoid, elems: list[NormDecayElem]) -> NormDecayElem:
    acc = m.empty
    for e in elems:
        acc = m.combine(acc, e)
    return acc


def test_swag_float_drift_vs_subtraction_window_style() -> None:
    # SWAG aggregates combine without subtraction; associative fold matches direct sum.
    m = NormalizedDecayMonoid()
    elems = [
        NormalizedDecayMonoid.from_regular_obs(float(i) * 0.001 - 0.5, 3.0, 1.0) for i in range(200)
    ]
    q: SlidingMonoidQueue[NormDecayElem] = SlidingMonoidQueue(m)
    for i, e in enumerate(elems):
        q.push(e)
        if i >= 22:
            q.pop()
        window = elems[max(0, i - 21) : i + 1]
        agg = q.query()
        brute = _fold(m, window)
        assert abs(agg.num - brute.num) <= 1e-14 * max(1.0, abs(brute.num))
        assert abs(agg.w1 - brute.w1) <= 1e-14 * max(1.0, abs(brute.w1))
        assert abs(agg.w2 - brute.w2) <= 1e-14 * max(1.0, abs(brute.w2))


# ---------------------------------------------------------------------------
# QLIKE
# ---------------------------------------------------------------------------


@settings(max_examples=100, deadline=None)
@given(
    ys=st.lists(POS_FLOAT, min_size=1, max_size=20),
    hs=st.lists(POS_FLOAT, min_size=1, max_size=20),
    c=st.sampled_from([0.37, 2.0, 252.0, 10000.0]),
)
def test_qlike_degree_zero_and_nonnegative(ys: list[float], hs: list[float], c: float) -> None:
    n = min(len(ys), len(hs))
    y = np.asarray(ys[:n]) * 1e-3
    h = np.asarray(hs[:n]) * 1e-3
    base = patton_qlike(y, h)
    scaled = patton_qlike(c * y, c * h)
    assert np.all(base >= 0.0)
    assert np.allclose(base, scaled, rtol=1e-10, atol=1e-14)
    assert np.array_equal(np.argsort(base, kind="stable"), np.argsort(scaled, kind="stable"))


def test_qlike_extreme_underflow_ratio_stays_finite_and_scale_invariant() -> None:
    y = np.array([1e-300], dtype=np.float64)
    h = np.array([1e100], dtype=np.float64)
    # y/h underflows binary64 to zero, but the limiting QLIKE is finite:
    # r - log(r) - 1 -> log(h) - log(y) - 1 > 0.
    out = patton_qlike(y, h)
    expected = math.log(h[0]) - math.log(y[0]) - 1.0
    assert np.all(np.isfinite(out))
    assert math.isclose(float(out[0]), expected, rel_tol=1e-12)
    scaled = patton_qlike(y * 1e100, h * 1e100)
    assert np.isfinite(scaled).all()
    assert math.isclose(float(scaled[0]), float(out[0]), rel_tol=1e-12, abs_tol=1e-9)


def test_qlike_zero_at_truth_and_strict_minimum() -> None:
    y: npt.NDArray[np.float64] = np.array([1.0, 2.5, 10.0, 0.01], dtype=np.float64)
    assert np.allclose(patton_qlike(y, y), 0.0, atol=1e-15)
    for yi in y:
        grid_values = [yi * 0.2 * (25.0 ** (k / 399.0)) for k in range(400)]
        grid: npt.NDArray[np.float64] = np.asarray(grid_values, dtype=np.float64)
        losses = patton_qlike(np.full_like(grid, yi), grid)
        idx = int(np.argmin(losses))
        assert abs(grid[idx] - yi) / yi < 0.03
        assert losses[idx] < 1e-4
    # Asymmetry: under-predicting a crash is far worse than modest over-prediction.
    assert (
        patton_qlike(np.array([1.0]), np.array([0.1]))[0]
        > patton_qlike(np.array([1.0]), np.array([2.0]))[0] * 30
    )


# ---------------------------------------------------------------------------
# Purged / embargoed CV
# ---------------------------------------------------------------------------


@settings(max_examples=80, deadline=None)
@given(
    n=st.integers(min_value=40, max_value=100),
    n_splits=st.integers(min_value=2, max_value=4),
    horizon=st.integers(min_value=1, max_value=3),
    lookback=st.integers(min_value=0, max_value=5),
)
def test_purged_embargoed_kfold_zero_overlap(
    n: int, n_splits: int, horizon: int, lookback: int
) -> None:
    assume(n >= 40)
    folds = purged_embargoed_kfold(n, n_splits, horizon=horizon, lookback=lookback)
    all_test: list[int] = []
    ours = np.arange(n)
    for train_idx, test_idx in folds:
        assert test_idx.size > 0 and train_idx.size > 0
        assert len(set(train_idx.tolist()) & set(test_idx.tolist())) == 0
        t0, t1 = int(test_idx.min()), int(test_idx.max()) + 1
        # Contiguous test block
        assert np.array_equal(test_idx, np.arange(t0, t1))
        all_test.extend(test_idx.tolist())
        purge_lo = max(0, t0 - (horizon - 1))
        embargo_hi = min(n, t1 + (horizon + lookback - 1))
        forbidden = np.arange(purge_lo, embargo_hi)
        assert len(set(train_idx.tolist()) & set(forbidden.tolist())) == 0
        assert np.all((train_idx < purge_lo) | (train_idx >= embargo_hi))
        assert train_idx.size <= n - test_idx.size
    assert sorted(all_test) == ours.tolist()


def test_embargoed_inner_split_exact() -> None:
    tr, emb, va = embargoed_inner_split(1000, val_days=200, embargo_days=22, min_train_days=252)
    assert (tr[0], tr[-1], tr.size) == (0, 777, 778)
    assert (emb[0], emb[-1], emb.size) == (778, 799, 22)
    assert (va[0], va[-1], va.size) == (800, 999, 200)
    assert len(set(tr) & set(emb)) == 0 and len(set(emb) & set(va)) == 0
    with pytest.raises(ValueError):
        embargoed_inner_split(300, val_days=100, embargo_days=22, min_train_days=252)


# ---------------------------------------------------------------------------
# DM-HLN
# ---------------------------------------------------------------------------


def test_dm_hln_manual_formula() -> None:
    a = np.array([1.0, 2.0, 1.5, 2.5, 1.2, 1.8, 2.1, 1.4, 1.9, 2.2, 1.3, 1.7])
    b = a + np.array([0.1, -0.05, 0.2, 0.0, 0.15, -0.02, 0.05, 0.1, -0.03, 0.04, 0.2, 0.01])
    for h in (1, 2, 3):
        res = dm_hln_test(a, b, horizon=h)
        d = a - b
        n = len(d)
        dbar = d.mean()
        centered = d - dbar
        lrv = np.dot(centered, centered) / n
        for k in range(1, h):
            gamma = np.dot(centered[k:], centered[:-k]) / n
            lrv += 2.0 * (1.0 - k / h) * gamma
        factor = math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
        stat = (dbar / math.sqrt(lrv / n)) * factor
        p = 2.0 * stats.t.sf(abs(stat), df=n - 1)
        assert math.isclose(res.lrv, lrv, rel_tol=1e-12)
        assert math.isclose(res.hln_factor, factor, rel_tol=1e-12)
        assert math.isclose(res.stat, stat, rel_tol=1e-12)
        assert math.isclose(res.p_value, p, rel_tol=1e-12)
        assert res.favors_a is (res.mean_loss_diff < 0 and res.p_value < 0.05)


def test_dm_hln_scale_invariant_and_degenerate() -> None:
    rng = np.random.default_rng(33)
    a = rng.gamma(2.0, 0.3, size=200)
    b = a + rng.normal(0.02, 0.15, size=200)
    res = dm_hln_test(a, b, horizon=4)
    scaled = dm_hln_test(10.0 * a, 10.0 * b, horizon=4)
    assert math.isclose(res.stat, scaled.stat, rel_tol=1e-12)
    assert math.isclose(res.p_value, scaled.p_value, rel_tol=1e-12)
    tiny = dm_hln_test(1e-12 * a, 1e-12 * b, horizon=4)
    assert math.isclose(res.stat, tiny.stat, rel_tol=1e-12)
    assert math.isclose(res.p_value, tiny.p_value, rel_tol=1e-12)
    # Constant positive loss difference has zero dispersion: the t-statistic is
    # undefined (0/0), so the conservative degenerate fallback reports no rejection.
    cpos = dm_hln_test(np.ones(30), np.zeros(30))
    assert cpos.lrv == 0.0 and cpos.stat == 0.0 and cpos.p_value == 1.0
    czero = dm_hln_test(np.ones(30), np.ones(30))
    assert czero.stat == 0.0 and czero.p_value == 1.0
    # Negative mean difference (A better) has negative stat and favors_a when significant.
    rng = np.random.default_rng(5)
    better = rng.normal(0.0, 0.1, size=150)
    worse = better + 0.1 + rng.normal(0.0, 0.02, size=150)
    res2 = dm_hln_test(better, worse)
    assert res2.mean_loss_diff < 0 and res2.stat < 0 and res2.favors_a


def test_dm_hln_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        dm_hln_test(np.ones(3), np.ones(3), horizon=2)
    with pytest.raises(ValueError):
        dm_hln_test(np.array([1.0, np.nan]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        dm_hln_test(np.ones(4), np.ones(5))
