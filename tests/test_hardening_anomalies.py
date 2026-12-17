"""Hardening regression tests: pre-model data anomalies and post-model audit gaps."""

from __future__ import annotations

import datetime as dt
import json
import math
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import polars as pl
import pytest
import torch
from vol_core.qlike import patton_qlike
from vol_core.result import Err, Ok
from vol_data.adapters import (
    AlpacaBarsAdapter,
    AlpacaCredentials,
    CboeAdapter,
    parse_bar_rows,
)
from vol_data.contracts import IngestRequest
from vol_data.quality import DataQualityError, audit_bars, audit_cboe, audit_news
from vol_data.schemas import AdjustedIntradayBarSchema
from vol_data.synthetic import generate_synthetic_dataset
from vol_eval.audits import audit_gold_panel, audit_training_diagnostics
from vol_eval.audits.post_model import audit_oof_post_model
from vol_eval.causality_gate import assert_causal_prefix_invariance
from vol_eval.evaluation import evaluate_oof_split
from vol_eval.fold_audit import audit_fold_isolation
from vol_eval.pipeline import RunConfig
from vol_features.panel_builder import build_volatility_panel
from vol_models.neural.text_backbone import HashingTextEncoder
from vol_models.neural.text_config import PitTextBackboneConfig
from vol_models.news_tensors import build_news_tensors
from vol_models.text_cache import TextEmbeddingCache

from tests.helpers import clean_synthetic

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


class _FixedClock:
    def __init__(self, value: dt.datetime) -> None:
        self.value = value

    def now_utc(self) -> dt.datetime:
        return self.value


class _FakeBarClient:
    def __init__(self, rows: list[Any]) -> None:
        self.rows = rows

    def get_stock_bars(self, request: Any) -> Any:
        del request
        return type("Resp", (), {"data": {"VTI": self.rows}})()


class _FakeEncoder:
    def __init__(self, model_id: str = "fake-model", dim: int = 4) -> None:
        self._model_id = model_id
        self._dim = dim

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def embedding_dim(self) -> int:
        return self._dim

    def encode_numpy(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, t in enumerate(texts):
            out[i] = float((sum(ord(c) for c in t) % 97) + 1)
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        return out.astype(np.float32)

    def encode(self, texts: Sequence[str]) -> torch.Tensor:
        return torch.as_tensor(self.encode_numpy(texts))


# ---------------------------------------------------------------------------
# Pre-model data-processing anomalies
# ---------------------------------------------------------------------------


def test_audit_bars_nonfinite_and_overflow_volume_quarantined_without_crash() -> None:
    ds = generate_synthetic_dataset("2024-01-02", "2024-01-10", seed=7)
    now = dt.datetime(2026, 12, 15, tzinfo=dt.UTC)
    base_cols = ["entity_id", "ts_utc", "session_date", "open", "high", "low", "close", "volume"]
    for bad_volume in (float("nan"), float("inf"), 1e30, -5.0):
        raw = ds.bars.with_columns(
            pl.when(pl.int_range(pl.len()) == 5)
            .then(pl.lit(bad_volume, dtype=pl.Float64))
            .otherwise(pl.col("volume").cast(pl.Float64))
            .alias("volume")
        )
        clean, rep, quarantined = audit_bars(raw, ds.sessions, now_utc=now)
        assert clean.height == ds.bars.height - 1
        assert quarantined.height == 1
        assert not rep.has_errors
        assert any(i.code == "schema_invalid_bars_dropped" and i.count == 1 for i in rep.issues)
        assert AdjustedIntradayBarSchema.is_valid(clean.select(base_cols))


def test_audit_cboe_conflicting_duplicate_dates_is_blocking_error() -> None:
    ds = generate_synthetic_dataset("2024-01-02", "2024-01-31", seed=7)
    exact_dup = pl.concat([ds.cboe, ds.cboe.slice(2, 1)])
    clean_exact, rep_exact = audit_cboe(exact_dup, ds.sessions)
    assert not rep_exact.has_errors
    assert clean_exact.height == ds.cboe.height
    assert any(i.code == "duplicate_cboe_dates_dropped" for i in rep_exact.issues)

    row = ds.cboe.slice(2, 1)
    conflict_row = row.with_columns((pl.col("vix_close") + 5.0).alias("vix_close"))
    conflict = pl.concat([ds.cboe, conflict_row])
    clean_conflict, rep_conflict = audit_cboe(conflict, ds.sessions)
    assert clean_conflict.height == ds.cboe.height
    assert rep_conflict.has_errors
    assert any(
        i.code == "conflicting_duplicate_cboe_dates" and i.severity == "error"
        for i in rep_conflict.issues
    )
    with pytest.raises(DataQualityError):
        rep_conflict.assert_ok()


def test_audit_news_whitespace_ids_trimmed_and_conflict_tiebreak_deterministic() -> None:
    ds = generate_synthetic_dataset("2024-01-02", "2024-01-10", seed=7)
    now = dt.datetime(2026, 12, 15, tzinfo=dt.UTC)
    base = ds.news.slice(0, 6)
    raw = base.with_columns(pl.lit("  trimmed-id  ").alias("article_id"))
    raw = raw.with_columns(
        pl.when(pl.int_range(pl.len()) == 1)
        .then(pl.lit("   "))
        .otherwise(pl.col("article_id"))
        .alias("article_id")
    )
    clean, rep = audit_news(raw, ds.sessions, now_utc=now)
    assert clean.height == 1
    assert clean.get_column("article_id").to_list() == ["trimmed-id"]
    codes = {i.code: i for i in rep.issues}
    assert "missing_article_id" in codes and codes["missing_article_id"].count == 1
    assert "duplicate_article_ids_dropped" in codes
    assert "conflicting_duplicate_article_ids" in codes

    one = ds.news.slice(0, 1)
    alpha = one.with_columns(
        pl.lit("same-id").alias("article_id"),
        pl.lit("Alpha deterministic headline").alias("headline"),
    )
    zeta = one.with_columns(
        pl.lit("same-id").alias("article_id"),
        pl.lit("Zeta deterministic headline").alias("headline"),
    )
    c1, r1 = audit_news(pl.concat([zeta, alpha]), ds.sessions, now_utc=now)
    c2, r2 = audit_news(pl.concat([alpha, zeta]), ds.sessions, now_utc=now)
    assert c1.equals(c2)
    assert c1.get_column("headline").to_list() == ["Alpha deterministic headline"]
    assert any(i.code == "conflicting_duplicate_article_ids" for i in r1.issues)
    assert any(i.code == "conflicting_duplicate_article_ids" for i in r2.issues)

    # Ties on (article_id, created_at, headline) must still be order-independent
    # when source/summary differ between duplicate rows.
    source_a = one.with_columns(
        pl.lit("same-id").alias("article_id"),
        pl.lit("Same headline").alias("headline"),
        pl.lit("aaa").alias("source"),
        pl.lit("summary-a").alias("summary"),
    )
    source_z = one.with_columns(
        pl.lit("same-id").alias("article_id"),
        pl.lit("Same headline").alias("headline"),
        pl.lit("zzz").alias("source"),
        pl.lit("summary-z").alias("summary"),
    )
    c3, r3 = audit_news(pl.concat([source_z, source_a]), ds.sessions, now_utc=now)
    c4, r4 = audit_news(pl.concat([source_a, source_z]), ds.sessions, now_utc=now)
    assert c3.equals(c4)
    assert c3.get_column("source").to_list() == ["aaa"]
    assert c3.get_column("summary").to_list() == ["summary-a"]
    assert any(i.code == "conflicting_duplicate_article_ids" for i in r3.issues)
    assert any(i.code == "conflicting_duplicate_article_ids" for i in r4.issues)


def test_parse_and_fetch_bars_reject_conflicting_provider_duplicates() -> None:
    t0 = dt.datetime(2024, 1, 2, 14, 30, tzinfo=dt.UTC)
    row = {
        "symbol": "VTI",
        "timestamp": t0,
        "open": 100.0,
        "high": 101.0,
        "low": 99.5,
        "close": 100.5,
        "volume": 1000,
    }
    exact = parse_bar_rows([row, dict(row)], "VTI")
    assert isinstance(exact, Ok) and exact.value.height == 1
    conflict = parse_bar_rows([row, {**row, "close": 100.75}], "VTI")
    assert isinstance(conflict, Err)
    assert "conflicting duplicate bars" in conflict.error.message

    now = dt.datetime(2026, 12, 15, 18, 0, tzinfo=dt.UTC)
    conflict_rows = [
        type("Bar", (), row)(),
        type("Bar", (), {**row, "close": 100.75})(),
    ]
    adapter = AlpacaBarsAdapter(
        credentials=AlpacaCredentials("k", "s"),
        client=_FakeBarClient(conflict_rows),
        clock=_FixedClock(now),
        retries=1,
    )
    res = adapter.fetch_bars(
        dt.datetime(2024, 1, 2, tzinfo=dt.UTC),
        dt.datetime(2024, 1, 3, tzinfo=dt.UTC),
        "VTI",
    )
    assert isinstance(res, Err) and "conflicting duplicate bars" in res.error.message
    inverted = CboeAdapter().fetch(dt.date(2024, 1, 3), dt.date(2024, 1, 2))
    assert isinstance(inverted, Err) and "precedes" in inverted.error.message


def test_synthetic_generator_and_ingest_request_strict_argument_validation() -> None:
    bad_cases: list[dict[str, Any]] = [
        {"start_price": float("nan")},
        {"start_price": 0.0},
        {"start_price": True},
        {"base_daily_variance": -1e-4},
        {"base_daily_variance": float("inf")},
        {"jump_probability": 1.5},
        {"jump_probability": -0.1},
        {"jump_probability": float("nan")},
        {"seed": True},
        {"seed": -1},
        {"max_articles_per_day": True},
        {"entity_id": "  "},
        {"entity_id": "../escape"},
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            generate_synthetic_dataset("2024-01-02", "2024-01-05", **kwargs)

    valid = IngestRequest(
        entity_id="VTI", start_date=dt.date(2024, 1, 2), end_date=dt.date(2024, 1, 5)
    )
    valid.validate()
    malformed: list[IngestRequest] = [
        IngestRequest(
            entity_id="VTI",
            start_date=cast("Any", "2024-01-02"),
            end_date=dt.date(2024, 1, 5),
        ),
        IngestRequest(
            entity_id="VTI",
            start_date=dt.datetime(2024, 1, 2, 12, 0),
            end_date=dt.date(2024, 1, 5),
        ),
        IngestRequest(
            entity_id="VTI",
            start_date=dt.date(2024, 1, 2),
            end_date=dt.date(2024, 1, 5),
            synthetic_seed=cast("Any", True),
        ),
        IngestRequest(
            entity_id="VTI",
            start_date=dt.date(2024, 1, 2),
            end_date=dt.date(2024, 1, 5),
            max_articles_per_day=cast("Any", 2.5),
        ),
    ]
    for req in malformed:
        with pytest.raises(ValueError):
            req.validate()


def test_gold_panel_memory_kernel_raw_crosscheck_and_nonfinite_bns_components() -> None:
    _ds, bars, news, cboe, _sessions, sf = clean_synthetic("2024-01-02", "2024-02-29", seed=7)
    panel = build_volatility_panel(bars, news, cboe, sf)
    clean = audit_gold_panel(panel, bars=bars, news=news, cboe=cboe)
    assert clean["passed"] is True, clean["issues"]
    target = panel.filter(
        pl.col("model_eligible")
        & pl.col("daily_return").is_not_null()
        & (pl.col("z_f").abs() > 0.05)
        & (pl.col("z_s").abs() > 0.05)
        & (pl.col("j_f_mean") > 1e-8)
    ).get_column("session_date")[0]
    for col in ("c_f_mean", "c_s_mean", "j_f_mean", "z_f", "z_s"):
        mutated = panel.with_columns(
            pl.when(pl.col("session_date") == target)
            .then(pl.col(col) * 1.05)
            .otherwise(pl.col(col))
            .alias(col)
        )
        res = audit_gold_panel(mutated, bars=bars, news=news, cboe=cboe)
        assert res["passed"] is False
        assert any(i["code"] == "raw_bars_memory_kernel_mismatch" for i in res["issues"]), col

    for col in ("bv", "tq", "bns_z_stat", "c_cont", "j_jump"):
        mutated = panel.with_columns(
            pl.when(pl.col("session_date") == target)
            .then(pl.lit(float("nan")))
            .otherwise(pl.col(col))
            .alias(col)
        )
        res = audit_gold_panel(mutated)
        assert res["passed"] is False
        codes = {i["code"] for i in res["issues"]}
        assert "panel_nonfinite_values" in codes, col
        assert "complete_session_missing_outcomes" in codes, col
        assert "nonfinite_bns_components" in codes, col

    bad_return = panel.with_columns(
        pl.when(pl.col("session_date") == target)
        .then(pl.lit(float("nan")))
        .otherwise(pl.col("daily_return"))
        .alias("daily_return")
    )
    res_ret = audit_gold_panel(bad_return)
    assert res_ret["passed"] is False
    ret_codes = {i["code"] for i in res_ret["issues"]}
    assert "panel_nonfinite_values" in ret_codes
    assert "daily_return_memory_alignment_error" in ret_codes

    bad_skew = panel.with_columns(
        pl.when(pl.col("session_date") == target)
        .then(pl.lit(float("nan")))
        .otherwise(pl.col("skew_lag1"))
        .alias("skew_lag1")
    )
    res_skew = audit_gold_panel(bad_skew)
    assert res_skew["passed"] is False
    assert any(i["code"] == "panel_nonfinite_values" for i in res_skew["issues"])
    null_skew = panel.with_columns(
        pl.when(pl.col("session_date") == target)
        .then(pl.lit(None, dtype=pl.Float64))
        .otherwise(pl.col("skew_lag1"))
        .alias("skew_lag1")
    )
    assert audit_gold_panel(null_skew)["passed"] is True

    # A complete session must never silently lose its BNS risk statistic.
    null_bv = panel.with_columns(
        pl.when(pl.col("session_date") == target)
        .then(pl.lit(None, dtype=pl.Float64))
        .otherwise(pl.col("bv"))
        .alias("bv")
    )
    res_null = audit_gold_panel(null_bv)
    assert res_null["passed"] is False
    assert any(i["code"] == "complete_session_missing_outcomes" for i in res_null["issues"])


def test_causal_prefix_invariance_rejects_empty_pivot_list() -> None:
    _ds, bars, news, cboe, _sessions, sf = clean_synthetic("2024-01-02", "2024-01-17", seed=7)
    with pytest.raises(ValueError, match="pivot"):
        assert_causal_prefix_invariance(bars, news, cboe, sf, pivots=[])
    with pytest.raises(ValueError, match="pivot"):
        assert_causal_prefix_invariance(bars, news, cboe, sf, n_random_pivots=0)


# ---------------------------------------------------------------------------
# Model-land configuration, cache, tensor and trainer hardening
# ---------------------------------------------------------------------------


def test_text_backbone_config_hash_encoder_and_cache_meta_strict_validation(
    tmp_path: Path,
) -> None:
    bad_backbone: list[dict[str, Any]] = [
        {"test_year": True},
        {"test_year": 2025, "max_length": True},
        {"test_year": 2025, "max_length": 0},
        {"test_year": 2025, "batch_size": "4"},
        {"test_year": 2025, "batch_size": False},
        {"test_year": 2025, "attn_implementation": "flash_attention_2"},
        {"test_year": 2025, "attn_implementation": ["sdpa"]},
        {"test_year": 2025, "dtype": "bfloat16"},
    ]
    for kwargs in bad_backbone:
        with pytest.raises(ValueError):
            PitTextBackboneConfig(**kwargs)
    with pytest.raises(ValueError, match="embedding_dim"):
        HashingTextEncoder(embedding_dim=0)
    with pytest.raises(ValueError, match="embedding_dim"):
        HashingTextEncoder(embedding_dim=cast("Any", True))
    with pytest.raises(ValueError, match="test_year"):
        HashingTextEncoder(embedding_dim=8, test_year=cast("Any", True))
    assert HashingTextEncoder(8, 2026).model_id.endswith("ckpt2024")

    cache = TextEmbeddingCache(tmp_path, _FakeEncoder("meta-v1", dim=4))
    cache.encode_texts_cached(["alpha headline"])
    meta_path = tmp_path / "meta-v1" / "meta.json"
    original_meta = json.loads(meta_path.read_text())
    corruptions: list[tuple[str, Any, str]] = [
        ("embedding_dim", 4.9, "dimension mismatch"),
        ("embedding_dim", True, "dimension mismatch"),
        ("count", "1", "count mismatch"),
        ("count", True, "count mismatch"),
        ("dtype", "float64", "dtype mismatch"),
        ("cache_signature", {"kind": "other"}, "cache_signature mismatch"),
    ]
    for key, value, expected in corruptions:
        corrupted = dict(original_meta)
        corrupted[key] = value
        meta_path.write_text(json.dumps(corrupted))
        with pytest.raises(ValueError, match=expected):
            TextEmbeddingCache(tmp_path, _FakeEncoder("meta-v1", dim=4))
    meta_path.write_text(json.dumps(original_meta))
    restored = TextEmbeddingCache(tmp_path, _FakeEncoder("meta-v1", dim=4))
    with pytest.raises(ValueError, match="only strings"):
        restored.encode_texts_cached(["ok", cast("Any", 123)])


def test_build_news_tensors_schema_validation_and_null_row_handling(tmp_path: Path) -> None:
    cache = TextEmbeddingCache(tmp_path, _FakeEncoder("tensor-v1", dim=4))
    with pytest.raises(ValueError, match="missing required news columns"):
        build_news_tensors(pl.DataFrame(), cache)
    with pytest.raises(ValueError, match="news_texts must be List"):
        build_news_tensors(
            pl.DataFrame({"news_texts": ["not-a-list"], "news_dt_hours": [[1.0]]}), cache
        )
    with pytest.raises(ValueError, match="news_dt_hours must be List"):
        build_news_tensors(pl.DataFrame({"news_texts": [["ok"]], "news_dt_hours": [[1]]}), cache)
    null_rows = pl.DataFrame(
        {
            "news_texts": pl.Series([None], dtype=pl.List(pl.String)),
            "news_dt_hours": pl.Series([None], dtype=pl.List(pl.Float64)),
        }
    )
    emb, dts, valid = build_news_tensors(null_rows, cache)
    assert emb.shape == (1, 1, 4) and not bool(valid.any())
    assert np.allclose(dts, 0.0)


# ---------------------------------------------------------------------------
# Post-model audit hardening
# ---------------------------------------------------------------------------


def _base_oof() -> pl.DataFrame:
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
            "pred_anchor": [1.1e-4, 2.1e-4, 1.6e-4, 2.6e-4],
            "pred_net": [1.15e-4, 2.15e-4, 1.65e-4, 2.65e-4],
            "net_seed_11": [1.1e-4, 2.1e-4, 1.6e-4, 2.6e-4],
            "net_seed_22": [1.2e-4, 2.2e-4, 1.7e-4, 2.7e-4],
            "has_news": [1.0, 0.0, 1.0, 0.0],
            "vix_lag1": [15.0, 17.0, 20.0, 22.0],
            "n_news_bucket": [2, 0, 1, 0],
            "z_f": [0.1, -0.2, 0.3, -0.4],
        }
    )


def _eval_payload(oof: pl.DataFrame, split_name: str) -> dict[str, Any]:
    sub = oof.filter(pl.col("split") == split_name).sort("session_date")
    dates = [str(d) for d in sub.get_column("session_date").to_list()]
    y = sub.get_column("y_rv").to_numpy().astype(float)
    qlike: dict[str, float] = {}
    for model in ("anchor", "net"):
        p = sub.get_column(f"pred_{model}").to_numpy().astype(float)
        qlike[model] = float(np.mean(patton_qlike(y, p)))
    models = ["anchor", "net"]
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
        for pair in ("net_vs_anchor",)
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
        "calm_net_over_anchor_ratio": 1.0,
        "checks": {
            "mcs_ok": True,
            "news_coverage_sufficient": True,
            "anchor_excluded_mcs": False,
            "net_in_mcs": True,
            "net_beats_anchor": False,
            "net_calm_guardrail": True,
        },
        "conditions": {"net": False, "keep_anchor": True},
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


def _base_training_audit() -> dict[str, Any]:
    return {
        "passed": True,
        "issues": [],
        "summary": {"n_seed_runs": 4, "fold_seed_counts": {"0": 2, "1": 2}},
    }


def test_post_model_audit_eval_consistency_mcs_failure_and_verdict_coherence() -> None:
    oof = _base_oof()
    ev_dev = _eval_payload(oof, "dev")
    ev_lock = _eval_payload(oof, "lockbox")
    training = _base_training_audit()
    verdict = {"verdict": "KEEP_ANCHOR"}
    clean = audit_oof_post_model(
        oof,
        ev_dev,
        ev_lock,
        training,
        verdict,
        expected_seeds=(11, 22),
        dev_period=("2024-01-01", "2024-12-31"),
        lockbox_period=("2025-01-01", "2026-12-31"),
    )
    assert clean["passed"] is True, clean["issues"]

    bad_n = {**ev_dev, "n": 99}
    res_n = audit_oof_post_model(oof, bad_n, ev_lock, training, verdict)
    assert any(i["code"] == "dev_eval_n_mismatch" for i in res_n["issues"])

    bad_q = {**ev_dev, "qlike": {**ev_dev["qlike"], "anchor": ev_dev["qlike"]["anchor"] + 0.2}}
    res_q = audit_oof_post_model(oof, bad_q, ev_lock, training, verdict)
    assert any(i["code"] == "dev_eval_qlike_mismatch" for i in res_q["issues"])

    bad_date = {**ev_dev, "date_min": "2020-01-01"}
    res_date = audit_oof_post_model(oof, bad_date, ev_lock, training, verdict)
    assert any(i["code"] == "dev_eval_date_range_mismatch" for i in res_date["issues"])

    bad_mcs = {**ev_dev, "mcs": {"ok": False, "error": "synthetic failure"}}
    res_mcs = audit_oof_post_model(oof, bad_mcs, ev_lock, training, verdict)
    assert any(
        i["code"] == "dev_mcs_failed" and i["severity"] == "error" for i in res_mcs["issues"]
    )

    bad_val = audit_oof_post_model(oof, ev_dev, ev_lock, training, {"verdict": "BOGUS"})
    assert any(i["code"] == "invalid_verdict_value" for i in bad_val["issues"])
    assert bad_val["passed"] is False

    promoted_conditions = {"net": True, "keep_anchor": False}
    ev_promoted_dev = {**ev_dev, "conditions": promoted_conditions}
    ev_promoted_lock = {**ev_lock, "conditions": promoted_conditions}
    res_keep = audit_oof_post_model(oof, ev_promoted_dev, ev_promoted_lock, training, verdict)
    assert any(i["code"] == "verdict_inconsistent_with_conditions" for i in res_keep["issues"])
    assert res_keep["passed"] is False

    res_missing_split_verdict = audit_oof_post_model(
        oof,
        ev_promoted_dev,
        {"ok": False},
        training,
        {"verdict": "PROMOTE_NET"},
    )
    assert any(
        i["code"] == "verdict_without_both_splits" for i in res_missing_split_verdict["issues"]
    )
    assert any(
        i["code"] == "verdict_inconsistent_lockbox" for i in res_missing_split_verdict["issues"]
    )


def test_audit_verdict_coherence_is_pure_and_preserves_issue_order() -> None:
    from vol_core.audit import issue
    from vol_eval.audits.post_model_eval import audit_verdict_coherence

    prior = [issue("net_collapsed_to_anchor", "info", 1, "collapse")]
    snapshot = list(prior)
    dev: dict[str, Any] = {
        "ok": True,
        "conditions": {"net": False, "keep_anchor": True},
        "checks": {},
    }
    lock: dict[str, Any] = {"ok": False, "conditions": {}, "checks": {}}
    out = audit_verdict_coherence({"verdict": "PROMOTE_NET"}, dev, lock, prior)
    assert prior == snapshot
    codes = [i.code for i in out]
    assert codes.index("verdict_inconsistent_with_conditions") < codes.index(
        "verdict_inconsistent_dev"
    )
    assert "promoted_net_collapsed_to_anchor" in codes
    assert "verdict_without_both_splits" in codes
    assert "verdict_inconsistent_lockbox" in codes
    assert audit_verdict_coherence(cast("Any", None), dev, lock, prior) == [
        issue("invalid_verdict_payload", "error", 1, "verdict payload is not an object")
    ]
    assert prior == snapshot


def test_post_model_audit_oof_inputs_net_disabled_and_malformed_payloads() -> None:
    oof = _base_oof()
    ev_dev = _eval_payload(oof, "dev")
    ev_lock = _eval_payload(oof, "lockbox")
    training = _base_training_audit()
    verdict = {"verdict": "KEEP_ANCHOR"}

    mut_cases: list[tuple[str, Any, str]] = [
        ("has_news", float("nan"), "dev_oof_has_news_invalid"),
        ("has_news", 2.0, "dev_oof_has_news_invalid"),
        ("vix_lag1", -1.0, "dev_oof_vix_lag1_invalid"),
        ("vix_lag1", float("nan"), "dev_oof_vix_lag1_invalid"),
        ("n_news_bucket", 1.5, "dev_oof_n_news_bucket_invalid"),
        ("n_news_bucket", -1, "dev_oof_n_news_bucket_invalid"),
        ("z_f", float("inf"), "dev_oof_z_f_invalid"),
    ]
    for col, bad_value, expected in mut_cases:
        frame = oof.with_columns(
            pl.when(pl.col("split") == "dev")
            .then(pl.lit(float(bad_value)))
            .otherwise(pl.col(col).cast(pl.Float64))
            .alias(col)
        )
        res = audit_oof_post_model(
            frame, ev_dev, ev_lock, training, verdict, expected_seeds=(11, 22)
        )
        assert any(i["code"] == expected and i["severity"] == "error" for i in res["issues"]), col

    str_news = oof.with_columns(pl.lit("bad").cast(pl.String).alias("has_news"))
    res_str = audit_oof_post_model(str_news, ev_dev, ev_lock, training, verdict)
    assert any(i["code"] == "dev_oof_has_news_non_numeric" for i in res_str["issues"])

    records: list[Any] = [
        {"fold_id": 0, "split": "dev", "test_years": ["2024-01-02", "2024-01-03"]},
        "not-an-object",
        {"split": "dev", "test_years": ["2024-01-02", "2024-01-03"]},
    ]
    res_fold = audit_oof_post_model(
        oof,
        ev_dev,
        ev_lock,
        training,
        verdict,
        fold_records=records,
    )
    assert any(i["code"] == "dev_invalid_fold_record_entries" for i in res_fold["issues"])

    res_none_training = audit_oof_post_model(
        oof,
        ev_dev,
        ev_lock,
        cast("Any", None),
        verdict,
    )
    assert any(i["code"] == "invalid_training_audit_payload" for i in res_none_training["issues"])
    assert res_none_training["passed"] is False


def test_training_audit_expected_seed_set_and_identity_validation() -> None:
    from tests.helpers import cross_attention_diag

    diag = cross_attention_diag(fold_id=1, seed=11)
    exact = audit_training_diagnostics(
        [diag, cross_attention_diag(fold_id=1, seed=22)],
        expected_seeds_per_fold=2,
        expected_seeds=(11, 22),
    )
    assert exact["passed"] is True
    wrong_set = audit_training_diagnostics(
        [diag, cross_attention_diag(fold_id=1, seed=33)],
        expected_seeds_per_fold=2,
        expected_seeds=(11, 22),
    )
    assert wrong_set["passed"] is False
    assert any(i["code"] == "seed_grid_mismatch" for i in wrong_set["issues"])
    assert not any(i["code"] == "incomplete_seed_grid" for i in wrong_set["issues"])

    missing_fold = cross_attention_diag(seed=11)
    missing_fold.pop("fold_id")
    rep_missing = audit_training_diagnostics(
        [missing_fold, cross_attention_diag(fold_id=1, seed=22)],
        expected_seeds_per_fold=2,
        expected_seeds=(11, 22),
    )
    assert rep_missing["passed"] is False
    assert any(i["code"] == "training_diagnostics_missing_identity" for i in rep_missing["issues"])
    missing_field = cross_attention_diag(fold_id=1, seed=11)
    missing_field.pop("nan_detected")
    rep_field = audit_training_diagnostics([missing_field])
    assert rep_field["passed"] is False
    assert any(i["code"] == "training_diagnostics_missing_fields" for i in rep_field["issues"])


def test_fold_isolation_rejects_empty_test_years_and_duplicate_fold_ids() -> None:
    base: dict[str, Any] = {
        "fold_id": 0,
        "train_idx": list(range(0, 270)),
        "embargo_idx": [],
        "val_idx": list(range(270, 300)),
        "test_idx": list(range(300, 321)),
        "test_checkpoint_year": 2023,
        "test_years": ["2024-01-02"],
    }
    ok = audit_fold_isolation([base], window_days=300, embargo_days=0, val_days=30, refit_step=21)
    assert ok["passed"] is True
    empty_years: dict[str, Any] = {**base, "test_years": []}
    bad_empty = audit_fold_isolation(
        [empty_years], window_days=300, embargo_days=0, val_days=30, refit_step=21
    )
    assert bad_empty["passed"] is False
    assert any("test_years is empty" in issue for issue in bad_empty["issues"])
    second = {
        **base,
        "test_idx": list(range(321, 342)),
        "test_years": ["2024-02-01"],
        "test_checkpoint_year": 2023,
    }
    dup = audit_fold_isolation(
        [base, second], window_days=300, embargo_days=0, val_days=30, refit_step=21
    )
    assert dup["passed"] is False
    assert any("duplicate fold_id" in issue for issue in dup["issues"])


def test_evaluate_oof_split_guards_malformed_net_and_has_news() -> None:
    n = 20
    base = pl.DataFrame(
        {
            "session_date": [dt.date(2024, 1, 2) + dt.timedelta(days=i) for i in range(n)],
            "y_rv": [1e-4 * (1.0 + 0.05 * i) for i in range(n)],
            "pred_anchor": [1.5e-4] * n,
            "pred_net": [1.13e-4] * n,
            "vix_lag1": [15.0 + i for i in range(n)],
            "has_news": [1.0] * n,
        }
    )
    cfg = RunConfig(mcs_reps=10)
    net_str = base.with_columns(pl.lit("bad").alias("pred_net"))
    with pytest.raises(ValueError, match="pred_net"):
        evaluate_oof_split(net_str, cfg)

    has_nan = base.with_columns(pl.lit(float("nan")).alias("has_news"))
    ev_nan = evaluate_oof_split(has_nan, cfg)
    assert ev_nan["ok"] is True
    assert math.isnan(ev_nan["news_zero_fraction"])
    assert ev_nan["checks"]["news_coverage_sufficient"] is False
    assert ev_nan["conditions"]["keep_anchor"] is True

    with pytest.raises(ValueError, match="y_rv"):
        evaluate_oof_split(base.with_columns(pl.lit("bad").alias("y_rv")), cfg)
    with pytest.raises(ValueError, match="pred_anchor"):
        evaluate_oof_split(base.with_columns(pl.lit("bad").alias("pred_anchor")), cfg)


def test_cross_attention_diagnostics_gate_and_nested_consistency() -> None:
    from tests.helpers import cross_attention_diag

    base = cross_attention_diag()
    bad_gate = audit_training_diagnostics([cross_attention_diag(step0_gate_grad=0.0)])
    assert any(i["code"] == "gate_grad_zero_step0" for i in bad_gate["issues"])
    closed = audit_training_diagnostics([cross_attention_diag(final_gate=0.0, best_epoch=0)])
    assert any(i["code"] == "gate_mostly_closed" for i in closed["issues"])
    nonfinite = audit_training_diagnostics([cross_attention_diag(final_gate_tanh=float("nan"))])
    assert nonfinite["passed"] is False
    assert any(i["code"] == "nonfinite_training_diagnostics" for i in nonfinite["issues"])
    mixed = audit_training_diagnostics([base, "not-an-object"])  # type: ignore[list-item]
    assert mixed["passed"] is False
    assert any(i["code"] == "invalid_training_diagnostics_rows" for i in mixed["issues"])


def test_audit_gold_panel_flags_quiet_day_bucket_mismatch() -> None:
    _ds, bars, news, cboe, _sessions, sf = clean_synthetic("2024-01-02", "2024-02-29", seed=7)
    panel = build_volatility_panel(bars, news, cboe, sf)
    quiet_date = panel.filter(pl.col("has_news") == 0.0).get_column("session_date")[0]
    mutated = panel.with_columns(
        pl.when(pl.col("session_date") == quiet_date)
        .then(pl.lit(1, dtype=pl.Int64))
        .otherwise(pl.col("n_news_bucket"))
        .alias("n_news_bucket")
    )
    res = audit_gold_panel(mutated, cboe=cboe)
    assert any(i["code"] == "quiet_day_feature_inconsistency" for i in res["issues"])


def test_post_model_audit_fold_news_support() -> None:
    oof = _base_oof()
    records = [
        {
            "split": "dev",
            "fold_id": 0,
            "test_years": ["2024-01-02", "2024-01-03"],
            "train_news_fraction": 0.0,
            "val_news_fraction": 0.0,
            "test_news_fraction": 0.5,
        },
        {
            "split": "lockbox",
            "fold_id": 1,
            "test_years": ["2025-01-02", "2025-01-03"],
            "train_news_fraction": 0.0,
            "val_news_fraction": 0.0,
            "test_news_fraction": 0.5,
        },
    ]
    audit = audit_oof_post_model(
        oof,
        _eval_payload(oof, "dev"),
        _eval_payload(oof, "lockbox"),
        _base_training_audit(),
        {"verdict": "KEEP_ANCHOR"},
        fold_records=records,
    )
    codes = {i["code"] for i in audit["issues"]}
    assert "dev_news_absent_in_inner_training" in codes
    assert "lockbox_news_absent_in_inner_training" in codes
    assert audit["passed"] is True

    bad_records = [dict(records[0], train_news_fraction=1.5), records[1]]
    bad = audit_oof_post_model(
        oof,
        _eval_payload(oof, "dev"),
        _eval_payload(oof, "lockbox"),
        _base_training_audit(),
        {"verdict": "KEEP_ANCHOR"},
        fold_records=bad_records,
    )
    assert "dev_invalid_fold_news_fraction" in {i["code"] for i in bad["issues"]}
    assert bad["passed"] is False
