"""Second-wave anomaly regression tests: statistics, audits, adapters, folds, preparation."""

from __future__ import annotations

import datetime as dt
import json
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import polars as pl
import pytest
from vol_core.algebra import (
    AffineDecay,
    AffineDecayMonoid,
    ChanMoments,
    ChanVarianceMonoid,
    Err,
)
from vol_core.math_exact import (
    NormalizedDecayMonoid,
    bns_decompose,
    studentized_pdv_leverage,
)
from vol_data.adapters import (
    AlpacaBarsAdapter,
    AlpacaCredentials,
    AlpacaNewsAdapter,
    CboeAdapter,
    parse_bar_rows,
)
from vol_data.calendar import session_frame, session_schedule
from vol_data.io import write_parquet_atomic
from vol_data.lake import default_bronze_layout, gold_paths
from vol_data.quality.cboe import longest_flat_run
from vol_eval.causality_gate import assert_causal_prefix_invariance
from vol_eval.config import PipelineError, RunConfig
from vol_eval.diagnostics import calibration_diagnostics
from vol_eval.evaluation import compute_verdict, evaluate_oof_split
from vol_eval.fold_audit import audit_fold_isolation
from vol_eval.folds import build_rolling_folds
from vol_eval.inference import dm_hln_test, model_confidence_set, rolling_dm_hln
from vol_eval.losses import patton_qlike
from vol_eval.pipeline import audit_oof_post_model
from vol_eval.preparation import load_verified_panel
from vol_features.panel_schema import PANEL_SCHEMA
from vol_models.exact_glm import (
    ConvexQlikeSpec,
)
from vol_models.text_cache import TextEmbeddingCache

from tests.helpers import clean_synthetic

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


class _Clock:
    def __init__(self, value: dt.datetime) -> None:
        self.value = value

    def now_utc(self) -> dt.datetime:
        return self.value


class _NoCallClient:
    def get_stock_bars(self, request: Any) -> Any:
        raise AssertionError(f"provider should not be called: {request!r}")

    def get(self, path: str, data: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError(f"provider should not be called: {path} {data!r}")


class _EncoderStub:
    def __init__(self, dim: object, signature: object = None) -> None:
        self._dim = dim
        self._signature = signature

    @property
    def model_id(self) -> str:
        return "stub-model"

    @property
    def embedding_dim(self) -> int:
        return cast("int", self._dim)

    @property
    def cache_signature(self) -> object:
        return self._signature

    def encode_numpy(self, texts: list[str]) -> np.ndarray:
        del texts
        return np.zeros((0, 4), dtype=np.float32)

    def encode(self, texts: list[str]) -> Any:
        del texts
        raise AssertionError("not used")


# ---------------------------------------------------------------------------
# Statistics / verdict / audit structure
# ---------------------------------------------------------------------------


def test_dm_hln_degenerate_one_sided_pvalues_and_validation() -> None:
    base = np.full(20, 0.5)
    alternatives: tuple[Literal["two-sided", "less", "greater"], ...] = (
        "two-sided",
        "less",
        "greater",
    )
    # Constant nonzero/zero loss differences have zero dispersion; all
    # alternatives conservatively return stat=0, p=1 instead of 0/0 rejection.
    for alternative in alternatives:
        res_pos = dm_hln_test(base, base - 1e-4, alternative=alternative)
        res_neg = dm_hln_test(base, base + 1e-4, alternative=alternative)
        assert res_pos.stat == 0.0 and res_pos.p_value == 1.0, alternative
        assert res_neg.stat == 0.0 and res_neg.p_value == 1.0, alternative
        res_zero = dm_hln_test(base, base, alternative=alternative)
        assert res_zero.stat == 0.0 and res_zero.p_value == 1.0, alternative
    with pytest.raises(ValueError, match="alternative"):
        dm_hln_test(base, base - 1e-4, alternative=cast("Any", "bogus"))
    for bad_h in (True, 1.5, 0, -1):
        with pytest.raises(ValueError):
            dm_hln_test(base, base, horizon=cast("Any", bad_h))
    with pytest.raises(ValueError, match="Shape mismatch"):
        rolling_dm_hln(np.ones(30), np.ones(31))
    bad = np.ones(30)
    bad[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        rolling_dm_hln(bad, np.ones(30))
    for kwargs in (
        {"window": 5},
        {"window": 10.5},
        {"step": 0},
        {"step": True},
        {"horizon": 0},
        {"start_index": -1},
    ):
        with pytest.raises(ValueError):
            rolling_dm_hln(np.ones(40), np.ones(40), **cast("Any", kwargs))


def test_mcs_strict_argument_validation() -> None:
    losses = np.array([[1.0, 2.0], [1.1, 2.1], [1.2, 2.2]])
    names = ["A", "B"]
    bad_calls: list[dict[str, Any]] = [
        {"size": 0.0},
        {"size": 1.0},
        {"size": float("nan")},
        {"size": True},
        {"reps": 0},
        {"reps": True},
        {"block_size": 0},
        {"block_size": False},
        {"seed": -1},
        {"seed": True},
        {"method": "bogus"},
        {"bootstrap": "iid"},
    ]
    for kwargs in bad_calls:
        with pytest.raises(ValueError):
            model_confidence_set(losses, names, **cast("Any", kwargs))
    for bad_names in ([], ["A"], ["A", "A"], ["A", ""], ["A", 1]):
        with pytest.raises(ValueError):
            model_confidence_set(losses, cast("Any", bad_names))
    with pytest.raises(ValueError, match="non-empty"):
        model_confidence_set(np.empty((0, 2)), names)
    with pytest.raises(ValueError, match="non-empty"):
        model_confidence_set(np.empty((3, 0)), [])
    bad_losses = losses.copy()
    bad_losses[0, 1] = float("inf")
    with pytest.raises(ValueError, match="NaN or infinite"):
        model_confidence_set(bad_losses, names)


def _audit_oof() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "split": ["dev", "dev", "lockbox", "lockbox"],
            "fold_id": [0, 0, 1, 1],
            "session_date": [
                dt.date(2024, 1, 2),
                dt.date(2024, 1, 3),
                dt.date(2025, 1, 2),
                dt.date(2025, 1, 3),
            ],
            "test_year": [2024, 2024, 2025, 2025],
            "ckpt_year": [2023, 2023, 2024, 2024],
            "y_rv": [1.0e-4, 2.0e-4, 1.5e-4, 2.5e-4],
            "pred_M0": [1.1e-4, 2.1e-4, 1.6e-4, 2.6e-4],
            "pred_M3": [1.15e-4, 2.15e-4, 1.65e-4, 2.65e-4],
            "m3_seed_11": [1.1e-4, 2.1e-4, 1.6e-4, 2.6e-4],
            "m3_seed_22": [1.2e-4, 2.2e-4, 1.7e-4, 2.7e-4],
            "has_news": [1.0, 0.0, 1.0, 0.0],
            "vix_lag1": [15.0, 17.0, 20.0, 22.0],
            "n_news_bucket": [2, 0, 1, 0],
            "z_f": [0.1, -0.2, 0.3, -0.4],
        }
    )


def _split_eval(oof: pl.DataFrame, split_name: str) -> dict[str, Any]:
    sub = oof.filter(pl.col("split") == split_name).sort("session_date")
    dates = [str(d) for d in sub.get_column("session_date").to_list()]
    y = sub.get_column("y_rv").to_numpy().astype(float)
    qlike: dict[str, float] = {}
    for model in ("M0", "M3"):
        p = sub.get_column(f"pred_{model}").to_numpy().astype(float)
        qlike[model] = float(np.mean(patton_qlike(y, p)))
    models = ["M0", "M3"]
    cal: dict[str, Any] = {"anomalies": [], "mean_ratio_y_over_h": 1.0}
    dm_hln = {
        pair: {
            "ok": True,
            "mean_loss_diff": 0.0,
            "p_value": 1.0,
            "stat": 0.0,
            "horizon": 1,
            "n": sub.height,
        }
        for pair in ("M3_vs_M0",)
    }
    return {
        "ok": True,
        "n": sub.height,
        "date_min": dates[0],
        "date_max": dates[-1],
        "models": models,
        "qlike": qlike,
        "calibration": {m: dict(cal) for m in models},
        "dm_hln": dm_hln,
        "dm_alpha": 0.05,
        "dm_horizon": 1,
        "news_zero_fraction": 0.0,
        "calm_m3_over_m0_ratio": 1.0,
        "checks": {
            "mcs_ok": True,
            "news_coverage_sufficient": True,
            "m0_excluded_mcs": False,
            "m3_in_mcs": True,
            "m3_beats_m0": False,
            "m3_calm_guardrail": True,
        },
        "conditions": {"M3": False, "keep_m0": True},
        "mcs": {
            "ok": True,
            "included": models,
            "excluded": [],
            "pvalues": {m: 1.0 for m in models},
            "size": 0.1,
            "reps": 100,
            "block_size": 10,
            "method": "max",
            "bootstrap": "cbb",
            "seed": 42,
        },
    }


def test_verdict_strictness_and_split_eval_structural_tamper_audits() -> None:
    for dev in (
        {"ok": True, "conditions": None},
        {"ok": True, "conditions": {"M3": "false"}},
        {"ok": "yes", "conditions": {"M3": True}},
        cast("Any", None),
    ):
        out = compute_verdict(cast("Any", dev), _split_eval(_audit_oof(), "lockbox"))
        assert out["verdict"] == "KEEP_M0_PRICE_ONLY"

    oof = _audit_oof()
    ev_dev = _split_eval(oof, "dev")
    ev_lock = _split_eval(oof, "lockbox")
    training: dict[str, Any] = {"passed": True, "issues": [], "summary": {"n_seed_runs": 4}}
    verdict = {"verdict": "KEEP_M0_PRICE_ONLY"}
    clean = audit_oof_post_model(oof, ev_dev, ev_lock, training, verdict, expected_seeds=(11, 22))
    assert clean["passed"] is True, clean["issues"]

    cases: list[tuple[str, dict[str, Any], str]] = []

    missing_checks = {
        **ev_dev,
        "checks": {k: v for k, v in ev_dev["checks"].items() if k != "mcs_ok"},
    }
    cases.append(("missing_checks", missing_checks, "dev_checks_missing_or_invalid"))

    nonbool_checks = {
        **ev_dev,
        "checks": {**ev_dev["checks"], "m3_in_mcs": "yes"},
    }
    cases.append(("nonbool_checks", nonbool_checks, "dev_checks_missing_or_invalid"))

    bad_conditions = {
        **ev_dev,
        "conditions": {"M3": "false", "keep_m0": True},
    }
    cases.append(("bad_conditions", bad_conditions, "dev_conditions_missing_or_invalid"))

    keep_mismatch = {
        **ev_dev,
        "conditions": {"M3": False, "keep_m0": False},
    }
    cases.append(("keep_mismatch", keep_mismatch, "dev_conditions_keep_m0_inconsistent"))

    promoted_without_checks = {
        **ev_dev,
        "conditions": {"M3": True, "keep_m0": False},
    }
    cases.append(
        (
            "promoted_without_checks",
            promoted_without_checks,
            "dev_conditions_checks_mismatch",
        )
    )

    missing_mcs = {k: v for k, v in ev_dev.items() if k != "mcs"}
    cases.append(("missing_mcs", missing_mcs, "dev_mcs_failed"))

    bad_mcs_p = {
        **ev_dev,
        "mcs": {**ev_dev["mcs"], "pvalues": {"M0": 1.0, "M3": 1.5}},
    }
    cases.append(("bad_mcs_p", bad_mcs_p, "dev_mcs_payload_invalid"))

    bad_mcs_inc = {**ev_dev, "mcs": {**ev_dev["mcs"], "included": "M0"}}
    cases.append(("bad_mcs_inc", bad_mcs_inc, "dev_mcs_payload_invalid"))

    mcs_membership_mismatch = {
        **ev_dev,
        "mcs": {**ev_dev["mcs"], "included": ["M0"], "excluded": ["M3"]},
    }
    cases.append(
        (
            "mcs_membership_mismatch",
            mcs_membership_mismatch,
            "dev_checks_mcs_mismatch",
        )
    )

    dm_all_sig = {
        **ev_dev,
        "dm_hln": {
            "M3_vs_M0": {"ok": True, "mean_loss_diff": -0.1, "p_value": 0.01},
        },
    }
    cases.append(("dm_mismatch", dm_all_sig, "dev_checks_dm_mismatch"))

    bad_cal: dict[str, Any] = {**ev_dev, "calibration": []}
    cases.append(("bad_cal", bad_cal, "dev_calibration_missing_or_invalid"))

    bad_qlike_type: dict[str, Any] = {**ev_dev, "qlike": []}
    cases.append(("bad_qlike_type", bad_qlike_type, "dev_eval_qlike_invalid"))

    qlike_missing_model = {**ev_dev, "qlike": {**ev_dev["qlike"], "M9": 0.1}}
    cases.append(
        ("qlike_missing_model", qlike_missing_model, "dev_eval_qlike_model_missing_in_oof")
    )

    missing_required = {k: v for k, v in ev_dev.items() if k != "dm_alpha"}
    cases.append(("missing_required_key", missing_required, "dev_eval_missing_required_keys"))

    dm_failed = {
        **ev_dev,
        "dm_hln": {
            **ev_dev["dm_hln"],
            "M3_vs_M0": {**ev_dev["dm_hln"]["M3_vs_M0"], "ok": False},
        },
    }
    cases.append(("dm_pair_failed", dm_failed, "dev_dm_pairs_failed"))

    dm_bad_horizon = {
        **ev_dev,
        "dm_hln": {
            **ev_dev["dm_hln"],
            "M3_vs_M0": {**ev_dev["dm_hln"]["M3_vs_M0"], "horizon": 2},
        },
    }
    cases.append(("dm_pair_bad_horizon", dm_bad_horizon, "dev_dm_pairs_failed"))

    bad_mcs_config = {
        **ev_dev,
        "mcs": {**ev_dev["mcs"], "bootstrap": "iid"},
    }
    cases.append(("bad_mcs_config", bad_mcs_config, "dev_mcs_payload_invalid"))

    calm_mismatch = {
        **ev_dev,
        "checks": {**ev_dev["checks"], "m3_calm_guardrail": False},
    }
    cases.append(("calm_guardrail_mismatch", calm_mismatch, "dev_checks_calm_guardrail_mismatch"))

    news_mismatch = {
        **ev_dev,
        "checks": {**ev_dev["checks"], "news_coverage_sufficient": False},
    }
    cases.append(("news_coverage_mismatch", news_mismatch, "dev_checks_news_coverage_mismatch"))

    for label, tampered, expected_code in cases:
        res = audit_oof_post_model(oof, tampered, ev_lock, training, verdict)
        codes = {i["code"] for i in res["issues"]}
        assert expected_code in codes, (label, codes)
        assert res["passed"] is False, label

    bad_pred_oof = oof.with_columns(
        pl.when(pl.col("split") == "dev")
        .then(pl.lit(None, dtype=pl.Float64))
        .otherwise(pl.col("pred_M0"))
        .alias("pred_M0")
    )
    res_q = audit_oof_post_model(bad_pred_oof, ev_dev, ev_lock, training, verdict)
    assert "dev_eval_qlike_oof_predictions_invalid" in {i["code"] for i in res_q["issues"]}

    res_nonmapping = audit_oof_post_model(
        oof,
        cast("Any", None),
        ev_lock,
        training,
        verdict,
    )
    codes_nm = {i["code"] for i in res_nonmapping["issues"]}
    assert "invalid_dev_eval_payload" in codes_nm
    assert "dev_missing_oof" in codes_nm
    assert res_nonmapping["passed"] is False

    res_verdict = audit_oof_post_model(
        oof,
        ev_dev,
        ev_lock,
        training,
        cast("Any", None),
    )
    codes_v = {i["code"] for i in res_verdict["issues"]}
    assert "invalid_verdict_payload" in codes_v
    assert res_verdict["passed"] is False


# ---------------------------------------------------------------------------
# Model cache / trainer / seeds / adapters
# ---------------------------------------------------------------------------


def test_text_cache_encoder_dim_and_signature_strict_validation(tmp_path: Path) -> None:
    for bad_dim in (4.5, True, "4", 0, -1, None):
        with pytest.raises(ValueError, match="embedding_dim"):
            TextEmbeddingCache(tmp_path, cast("Any", _EncoderStub(bad_dim)))
    with pytest.raises(ValueError, match="cache_signature"):
        TextEmbeddingCache(tmp_path, cast("Any", _EncoderStub(4, signature=["bad"])))
    ok_cache = TextEmbeddingCache(tmp_path, cast("Any", _EncoderStub(4, signature={"k": "v"})))
    assert ok_cache.dim == 4 and ok_cache.cache_signature == {"k": "v"}


def test_dm_hln_ignores_roundoff_dispersion_relative_to_loss_scale() -> None:
    loss_a = np.linspace(0.1, 1.0, 80)
    noise = np.finfo(np.float64).eps * loss_a
    loss_b = loss_a + np.where(np.arange(loss_a.size) % 2 == 0, noise, -noise)
    res = dm_hln_test(loss_a, loss_b)
    assert res.stat == 0.0 and res.p_value == 1.0 and res.lrv == 0.0


def test_glm_zero_variance_columns_reduce_exactly_to_parent_model() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 4))
    y = np.exp(-9.0 + 0.2 * x[:, 0] - 0.1 * x[:, 2] + rng.normal(0.0, 0.3, size=80))
    base = ConvexQlikeSpec("base").fit(x, y)
    x_with_unobserved = np.column_stack([x, np.zeros(80), np.full(80, 3.0), np.zeros(80)])
    nested = ConvexQlikeSpec("nested").fit(x_with_unobserved, y)
    assert np.array_equal(nested.beta, np.concatenate([base.beta, np.zeros(3)]))
    base_pred = base.predict(x)
    nested_pred = nested.predict(x_with_unobserved)
    assert np.allclose(nested_pred, base_pred, rtol=0.0, atol=1e-15)
    dm = dm_hln_test(patton_qlike(y, base_pred), patton_qlike(y, nested_pred), horizon=1)
    assert dm.p_value == 1.0 and abs(dm.mean_loss_diff) < 1e-15
    # Constant non-zero training features standardize to zero and stay exactly uninformative.
    assert np.all(nested.standardizer.transform(x_with_unobserved)[:, 4:] == 0.0)


def test_evaluate_oof_split_rejects_malformed_seed_columns() -> None:
    n = 20
    base = pl.DataFrame(
        {
            "session_date": [dt.date(2024, 1, 2) + dt.timedelta(days=i) for i in range(n)],
            "y_rv": [1e-4 * (1.0 + 0.05 * i) for i in range(n)],
            "pred_M0": [1.5e-4] * n,
            "pred_M3": [1.13e-4] * n,
            "vix_lag1": [15.0 + i for i in range(n)],
            "has_news": [1.0] * n,
        }
    )
    cfg = RunConfig(mcs_reps=10)
    bad_str = base.with_columns(pl.lit("bad").alias("m3_seed_11"))
    with pytest.raises(ValueError, match="m3_seed_11"):
        evaluate_oof_split(bad_str, cfg)
    bad_nan = base.with_columns(pl.lit(float("nan")).alias("m3_seed_11"))
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_oof_split(bad_nan, cfg)


def test_adapters_configuration_validation_and_naive_clock_errors() -> None:
    now = dt.datetime(2026, 12, 15, 18, 0, tzinfo=dt.UTC)
    creds = AlpacaCredentials("k", "s")
    bad_bars_args: list[dict[str, Any]] = [
        {"retries": 0},
        {"retries": True},
        {"chunk_days": 0},
        {"chunk_days": -1},
        {"chunk_days": float("nan")},
        {"chunk_days": True},
        {"safety_lag_minutes": -1},
        {"safety_lag_minutes": float("inf")},
        {"safety_lag_minutes": False},
    ]
    for kwargs in bad_bars_args:
        with pytest.raises(ValueError):
            AlpacaBarsAdapter(credentials=creds, client=_NoCallClient(), **kwargs)

    bad_news_args: list[dict[str, Any]] = [
        {"retries": 0},
        {"retries": True},
        {"chunk_hours": 0},
        {"chunk_hours": -1},
        {"chunk_hours": float("nan")},
        {"chunk_hours": True},
        {"page_limit": 0},
        {"page_limit": 51},
        {"page_limit": True},
    ]
    for kwargs in bad_news_args:
        with pytest.raises(ValueError):
            AlpacaNewsAdapter(credentials=creds, client=_NoCallClient(), **kwargs)

    bad_cboe_args: list[dict[str, Any]] = [
        {"retries": 0},
        {"retries": True},
        {"backoff_seconds": -1.0},
        {"backoff_seconds": float("nan")},
        {"timeout_seconds": 0.0},
        {"timeout_seconds": float("inf")},
        {"timeout_seconds": False},
    ]
    for kwargs in bad_cboe_args:
        with pytest.raises(ValueError):
            CboeAdapter(**_cast_any(kwargs))

    naive = dt.datetime(2026, 12, 15, 18, 0)
    bars_adapter = AlpacaBarsAdapter(
        credentials=creds,
        client=_NoCallClient(),
        clock=_Clock(naive),
        retries=1,
    )
    start = dt.datetime(2024, 1, 2, tzinfo=dt.UTC)
    end = dt.datetime(2024, 1, 3, tzinfo=dt.UTC)
    res_bars = bars_adapter.fetch_bars(start, end)
    assert isinstance(res_bars, Err) and "naive" in res_bars.error.message.lower()

    news_adapter = AlpacaNewsAdapter(
        credentials=creds,
        client=_NoCallClient(),
        clock=_Clock(naive),
        retries=1,
    )
    res_news = news_adapter.fetch_news(start, end)
    assert isinstance(res_news, Err) and "naive" in res_news.error.message.lower()
    res_probe = news_adapter.earliest_available(start, end)
    assert isinstance(res_probe, Err)

    cboe = CboeAdapter()
    res_dt = cboe.fetch(cast("Any", dt.datetime(2024, 1, 2, 12, 0)), dt.date(2024, 1, 3))
    assert isinstance(res_dt, Err) and "date" in res_dt.error.message
    res_end_dt = cboe.fetch(dt.date(2024, 1, 2), cast("Any", dt.datetime(2024, 1, 3, 12, 0)))
    assert isinstance(res_end_dt, Err) and "date" in res_end_dt.error.message

    row = {
        "symbol": "VTI",
        "timestamp": start,
        "open": 100.0,
        "high": 101.0,
        "low": 99.0,
        "close": 100.5,
        "volume": 100.0,
    }
    for bad_vol in (float("nan"), float("inf"), float("-inf")):
        res_row = parse_bar_rows([{**row, "volume": bad_vol}], "VTI")
        assert isinstance(res_row, Err)
    assert bars_adapter is not None and now.tzinfo is not None


def _cast_any(value: dict[str, Any]) -> Any:
    return cast("Any", value)


# ---------------------------------------------------------------------------
# Core algebra / causality / folds / preparation
# ---------------------------------------------------------------------------


def test_core_algebra_bns_entropy_and_diagnostic_edge_guards() -> None:
    aff = AffineDecayMonoid()
    step = AffineDecay(0.5, 1.0)
    for bad in (
        AffineDecay(float("nan"), 1.0),
        AffineDecay(0.5, float("inf")),
    ):
        with pytest.raises(ValueError):
            aff.combine(step, bad)
    for args in (
        (float("nan"), 1.0, 0.1),
        (1.0, float("inf"), 0.1),
        (1.0, 1.0, float("nan")),
    ):
        with pytest.raises(ValueError):
            AffineDecayMonoid.from_event(*args)

    chan = ChanVarianceMonoid()
    obs = chan.from_observation(1.0)
    with pytest.raises(ValueError):
        chan.combine(obs, ChanMoments(1, float("nan"), 0.0))
    with pytest.raises(ValueError):
        chan.combine(obs, ChanMoments(1, 1.0, float("inf")))

    ndm = NormalizedDecayMonoid()
    # Replacing a valid field with NaN must be rejected.
    from vol_core.math_exact import NormDecayElem

    for bad_count in (cast("Any", True), cast("Any", 1.5), -1):
        with pytest.raises(ValueError, match="non-negative integers"):
            chan.combine(obs, ChanMoments(bad_count, 1.0, 0.0))
    for bad_obs in (cast("Any", True), float("nan"), float("inf")):
        with pytest.raises(ValueError):
            ChanVarianceMonoid.from_observation(bad_obs)
    for bad_eps in (-1e-9, float("nan"), float("inf"), cast("Any", False)):
        with pytest.raises(ValueError):
            studentized_pdv_leverage(
                ndm.from_regular_obs(0.01, 3.0),
                ndm.from_regular_obs(1e-4, 3.0),
                eps=cast("Any", bad_eps),
            )
    with pytest.raises(ValueError):
        ndm.combine(ndm.empty, NormDecayElem(float("nan"), 0.0, 1.0, 1.0))
    for args in (
        (1.0, 0.0, 1.0),
        (1.0, float("nan"), 1.0),
        (float("inf"), 0.5, 1.0),
        (1.0, 0.5, -0.1),
    ):
        with pytest.raises(ValueError):
            NormalizedDecayMonoid.from_impulse(*args)

    with pytest.raises(ValueError, match="non-finite RV/BV/TQ"):
        bns_decompose(np.full(5, 1e200))
    with pytest.raises(ValueError):
        bns_decompose(np.ones(5), alpha=cast("Any", "bad"))

    assert longest_flat_run(np.asarray([], dtype=np.float64)) == 0
    with pytest.raises(ValueError, match="dates length"):
        calibration_diagnostics(
            np.array([1.0, 2.0]),
            np.array([1.0, 2.0]),
            dates=["2024-01-02"],
        )


def test_prefix_invariance_rejects_empty_columns_bad_pivots_and_missing_schema() -> None:
    _ds, bars, news, cboe, _sessions, sf = clean_synthetic("2024-01-02", "2024-01-17", seed=7)
    with pytest.raises(ValueError, match="columns"):
        assert_causal_prefix_invariance(bars, news, cboe, sf, columns=[])
    with pytest.raises(ValueError, match="columns"):
        assert_causal_prefix_invariance(bars, news, cboe, sf, columns=[""])
    with pytest.raises(ValueError, match="n_random_pivots"):
        assert_causal_prefix_invariance(bars, news, cboe, sf, n_random_pivots=-1)
    with pytest.raises(ValueError, match="n_random_pivots"):
        assert_causal_prefix_invariance(bars, news, cboe, sf, n_random_pivots=cast("Any", True))
    with pytest.raises(ValueError, match="seed"):
        assert_causal_prefix_invariance(bars, news, cboe, sf, seed=cast("Any", True))
    with pytest.raises(ValueError, match="seed"):
        assert_causal_prefix_invariance(bars, news, cboe, sf, seed=-1)
    missing_tau = sf.drop("tau_utc_ns")
    with pytest.raises(ValueError, match="tau_utc_ns"):
        assert_causal_prefix_invariance(bars, news, cboe, missing_tau)
    with pytest.raises(ValueError, match="DataFrame"):
        assert_causal_prefix_invariance(bars, news, cboe, cast("Any", None))


def test_folds_strict_order_dates_and_fold_isolation_test_year() -> None:
    sessions = session_schedule("2024-01-02", "2024-12-31")
    dates = [s.session_date for s in sessions]
    cfg = RunConfig(
        window_days=30,
        embargo_days=3,
        val_days=5,
        min_train_days=10,
        refit_step=10,
        dev_start="2024-02-01",
        dev_end="2024-12-31",
        lockbox_start="2025-01-01",
        lockbox_end="2025-12-31",
    )
    valid, _ = build_rolling_folds(
        dates, cfg, split="dev", start_date=cfg.dev_start, end_date=cfg.dev_end
    )
    assert valid
    with pytest.raises(ValueError, match="Inverted"):
        build_rolling_folds(dates, cfg, split="dev", start_date="2024-12-31", end_date="2024-01-01")
    dup = [dates[0], dates[0]]
    with pytest.raises(ValueError, match="strictly increasing"):
        build_rolling_folds(dup, cfg, split="dev", start_date=cfg.dev_start, end_date=cfg.dev_end)
    rev = [dates[1], dates[0]]
    with pytest.raises(ValueError, match="strictly increasing"):
        build_rolling_folds(rev, cfg, split="dev", start_date=cfg.dev_start, end_date=cfg.dev_end)
    with pytest.raises(ValueError, match=r"datetime\.date"):
        build_rolling_folds(
            cast("Any", ["2024-01-02"]),
            cfg,
            split="dev",
            start_date=cfg.dev_start,
            end_date=cfg.dev_end,
        )
    for bad_start in (-1, True):
        with pytest.raises(ValueError, match="starting_fold_id"):
            build_rolling_folds(
                dates,
                cfg,
                split="dev",
                start_date=cfg.dev_start,
                end_date=cfg.dev_end,
                starting_fold_id=cast("Any", bad_start),
            )
    for bad_min in (True, 1, 10.5):
        with pytest.raises(ValueError, match="min_train_days"):
            build_rolling_folds(
                dates,
                cfg,
                split="dev",
                start_date=cfg.dev_start,
                end_date=cfg.dev_end,
                min_train_days=cast("Any", bad_min),
            )

    base: dict[str, Any] = {
        "fold_id": 0,
        "test_year": 2024,
        "train_idx": list(range(0, 270)),
        "embargo_idx": [],
        "val_idx": list(range(270, 300)),
        "test_idx": list(range(300, 321)),
        "test_checkpoint_year": 2023,
        "test_years": ["2024-01-02"],
    }
    assert (
        audit_fold_isolation([base], window_days=300, embargo_days=0, val_days=30, refit_step=21)[
            "passed"
        ]
        is True
    )
    bad = {**base, "test_year": 2025}
    rep = audit_fold_isolation([bad], window_days=300, embargo_days=0, val_days=30, refit_step=21)
    assert rep["passed"] is False
    assert any("disagrees" in issue for issue in rep["issues"])


def _minimal_verified_report(cfg: RunConfig, panel_hash: str) -> dict[str, Any]:
    layout = default_bronze_layout(cfg.entity_id)
    dummy = "a" * 64
    return {
        "entity_id": cfg.entity_id,
        "panel_config": {"entity_id": cfg.entity_id, "max_headlines": cfg.max_headlines},
        "quality_reports": {"silver_hashes": {"gold_panel": panel_hash}},
        "panel_qa": {"passed": True, "issues": []},
        "causal_prefix_invariance": {"passed": True, "pivots": []},
        "bronze_hashes": {
            f"data/bronze/{layout.bars}": dummy,
            f"data/bronze/{layout.news}": dummy,
            f"data/bronze/{layout.volatility}": dummy,
        },
    }


def test_verified_panel_report_structure_and_hash_guards(tmp_path: Path) -> None:
    cfg = RunConfig(synthetic_start="2024-01-02", synthetic_end="2024-03-28")
    root = tmp_path / "prep-strict"
    paths = gold_paths(root, cfg.entity_id)
    paths["panel"].parent.mkdir(parents=True, exist_ok=True)
    # Empty schema-valid frame is enough for load_verified_panel (content audits happen earlier).
    write_parquet_atomic(pl.DataFrame(schema=PANEL_SCHEMA), paths["panel"])
    from vol_data.io import sha256_file

    panel_hash = sha256_file(paths["panel"])
    report = _minimal_verified_report(cfg, panel_hash)
    paths["pre_model_report"].write_text(json.dumps(report), encoding="utf-8")
    loaded, _rep = load_verified_panel(root, cfg)
    assert loaded.columns == list(PANEL_SCHEMA)

    # Hash tampering rejected before parse (panel file changed)
    paths["panel"].write_bytes(paths["panel"].read_bytes() + b"x")
    with pytest.raises(PipelineError, match="hash does not match"):
        load_verified_panel(root, cfg)
    write_parquet_atomic(pl.DataFrame(schema=PANEL_SCHEMA), paths["panel"])
    panel_hash = sha256_file(paths["panel"])

    def _set_quality_reports(report: dict[str, Any]) -> None:
        report["quality_reports"] = []

    def _set_bool_headlines(report: dict[str, Any]) -> None:
        report["panel_config"] = {"entity_id": cfg.entity_id, "max_headlines": True}

    def _set_float_headlines(report: dict[str, Any]) -> None:
        report["panel_config"] = {"entity_id": cfg.entity_id, "max_headlines": 2.5}

    def _set_bad_bronze_hash(report: dict[str, Any]) -> None:
        bronze_hashes = cast("dict[str, str]", report["bronze_hashes"])
        first_key = next(iter(bronze_hashes))
        bronze_hashes[first_key] = "not-a-sha256"

    tamper_cases: list[tuple[Callable[[dict[str, Any]], None], str]] = [
        (_set_quality_reports, "silver_hashes.gold_panel"),
        (_set_bool_headlines, "max_headlines is invalid"),
        (_set_float_headlines, "max_headlines is invalid"),
        (_set_bad_bronze_hash, "malformed SHA-256"),
    ]
    for mutate, match in tamper_cases:
        report = _minimal_verified_report(cfg, panel_hash)
        mutate(report)
        paths["pre_model_report"].write_text(json.dumps(report), encoding="utf-8")
        with pytest.raises(PipelineError, match=match):
            load_verified_panel(root, cfg)


def test_session_frame_round_trip_used_by_deep_tests() -> None:
    # Keep session_frame import exercised and verify schedule metadata consistency.
    sessions = session_schedule("2024-07-01", "2024-07-10")
    frame = session_frame(sessions)
    assert frame.height == len(sessions)
    assert all(s.tau_utc < s.open_utc < s.close_utc for s in sessions)


def test_preparation_drops_prior_session_after_hours_tail_from_session_range(
    tmp_path: Path,
) -> None:
    from vol_data.io import update_sha256_manifest
    from vol_eval.pipeline import bronze_paths, prepare_from_bronze, write_synthetic_bronze

    cfg = RunConfig(
        entity_id="VTI",
        synthetic_start="2023-06-01",
        synthetic_end="2024-03-28",
        synthetic_seed=11,
        max_articles_per_day_synthetic=4,
        text_encoder="hash",
        causal_pivots=1,
    )
    root = tmp_path / "boundary"
    write_synthetic_bronze(root, cfg)
    b = bronze_paths(root)
    bars = pl.read_parquet(b["bars"])
    # Extended-hours tail from 2023-05-31 19:00 ET carries UTC date 2023-06-01.
    tail = bars.slice(0, 1).with_columns(
        pl.lit(dt.datetime(2023, 6, 1, 0, 0, tzinfo=dt.UTC))
        .cast(pl.Datetime("ns", "UTC"))
        .alias("ts_utc"),
        pl.lit(dt.date(2023, 5, 31)).cast(pl.Date).alias("session_date"),
    )
    injected = pl.concat([tail, bars])
    h = write_parquet_atomic(injected, b["bars"], sort_by=["entity_id", "ts_utc"])
    update_sha256_manifest(b["sha"], {"data/bronze/bars_vti_5m.parquet": h})

    prepare_from_bronze(root, cfg, source="synthetic")
    panel = pl.read_parquet(gold_paths(root, cfg.entity_id)["panel"])
    session_dates = panel.get_column("session_date").to_list()
    assert dt.date(2023, 5, 31) not in session_dates
    assert min(session_dates) >= dt.date(2023, 6, 1)
    assert panel.filter(pl.col("n_bars") == 0).height == 0
