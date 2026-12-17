"""Model-land tests: text cache isolation, text-tensor assembly, post-model anomaly flags."""

from __future__ import annotations

import datetime as dt
import json
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import polars as pl
import pytest
import torch
from vol_core.qlike import patton_qlike
from vol_eval.audits import PostModelAuditResult, audit_training_diagnostics
from vol_eval.audits.post_model import audit_oof_post_model
from vol_eval.diagnostics import calibration_diagnostics
from vol_models.neural.rocm_runtime import configure_accelerator, safe_sdpa_context
from vol_models.neural.text_backbone import (
    FrozenChronoBertEncoder,
    HashingTextEncoder,
)
from vol_models.neural.text_config import PitTextBackboneConfig
from vol_models.news_tensors import build_news_tensors
from vol_models.text_cache import TextEmbeddingCache

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


class FakeEncoder:
    def __init__(self, model_id: str, dim: int = 8, offset: float = 0.0) -> None:
        self._model_id = model_id
        self._dim = dim
        self.offset = offset
        self.calls = 0
        self.encoded_batches: list[list[str]] = []

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def embedding_dim(self) -> int:
        return self._dim

    def encode_numpy(self, texts: Sequence[str]) -> np.ndarray:
        self.calls += 1
        self.encoded_batches.append(list(texts))
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, t in enumerate(texts):
            h = (sum(ord(c) for c in t) % 997) / 997.0
            out[i] = h + 0.05
            out[i, 0] += self.offset
            out[i, 1:] += 0.02 * self.offset
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (out / norms).astype(np.float32)

    def encode(self, texts: Sequence[str]) -> torch.Tensor:
        return torch.as_tensor(self.encode_numpy(texts))


def test_text_embedding_cache_persists_and_isolates_checkpoints(tmp_path: Path) -> None:
    enc_a = FakeEncoder("chrono-v1-20231231", dim=8, offset=0.1)
    cache_a = TextEmbeddingCache(tmp_path, enc_a)
    texts = ["alpha headline", "beta headline", "alpha headline"]
    v1 = cache_a.encode_texts_cached(texts)
    assert enc_a.calls == 1 and len(cache_a) == 2
    assert v1.shape == (3, 8)
    assert np.array_equal(v1[0], v1[2])
    assert (tmp_path / "chrono-v1-20231231" / "embeddings.parquet").exists()
    # New cache object for the same model_id loads from disk, calls encoder zero times
    enc_a2 = FakeEncoder("chrono-v1-20231231", dim=8, offset=0.1)
    cache_a2 = TextEmbeddingCache(tmp_path, enc_a2)
    v2 = cache_a2.encode_texts_cached(texts)
    assert enc_a2.calls == 0
    assert np.array_equal(v1, v2)
    # New text causes exactly one encode of only the missing text
    v3 = cache_a2.encode_texts_cached(["alpha headline", "gamma new headline"])
    assert enc_a2.calls == 1 and enc_a2.encoded_batches == [["gamma new headline"]]
    assert v3.shape == (2, 8)
    # Different checkpoint model_id gets its own directory and never reuses vectors
    enc_b = FakeEncoder("chrono-v1-20221231", dim=8, offset=0.9)
    cache_b = TextEmbeddingCache(tmp_path, enc_b)
    vb = cache_b.encode_texts_cached(["alpha headline"])
    assert enc_b.calls == 1
    assert not np.array_equal(vb[0], v1[0])
    assert (tmp_path / "chrono-v1-20221231" / "embeddings.parquet").exists()
    # Corrupt meta model_id mismatch must raise rather than silently mix checkpoints
    meta_path = tmp_path / "chrono-v1-20231231" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["model_id"] = "chrono-v1-19991231"
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="model_id mismatch"):
        TextEmbeddingCache(tmp_path, FakeEncoder("chrono-v1-20231231", dim=8))
    # Dimension mismatch also refused
    meta["model_id"] = "chrono-v1-20231231"
    meta["embedding_dim"] = 99
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="dimension mismatch"):
        TextEmbeddingCache(tmp_path, FakeEncoder("chrono-v1-20231231", dim=8))
    # Corrupt embedding bytes refused
    (tmp_path / "bad" / "x").mkdir(parents=True, exist_ok=True)
    bad_dir = tmp_path / "corrupt-model"
    bad_dir.mkdir(parents=True, exist_ok=True)
    (bad_dir / "meta.json").write_text(
        json.dumps({"model_id": "corrupt-model", "embedding_dim": 8})
    )
    pl.DataFrame({"text_sha256": ["abc"], "embedding_bytes": [b"\x00\x00\x00\x00"]}).write_parquet(
        bad_dir / "embeddings.parquet"
    )
    with pytest.raises(ValueError, match="Corrupt cached embedding shape"):
        TextEmbeddingCache(tmp_path, FakeEncoder("corrupt-model", dim=8))


def test_build_news_tensors_padding_cap_and_validation(tmp_path: Path) -> None:
    enc = FakeEncoder("hash-test-v1", dim=4)
    cache = TextEmbeddingCache(tmp_path, enc)
    panel = pl.DataFrame(
        {
            "news_texts": [
                ["a one", "b two", "c three"],
                [],
                ["d four", "e five", "f six", "g seven"],
            ],
            "news_dt_hours": [[5.0, 2.0, 0.5], [], [8.0, 4.0, 1.0, 0.1]],
        }
    )
    emb, dt, valid = build_news_tensors(panel, cache, max_headlines=4)
    assert emb.shape == (3, 4, 4)
    assert valid.tolist() == [
        [True, True, True, False],
        [False, False, False, False],
        [True, True, True, True],
    ]
    # Chronological window is preserved 1:1 (no silent newest-only retruncation).
    assert dt[2].tolist() == pytest.approx([8.0, 4.0, 1.0, 0.1], abs=1e-6)
    assert np.allclose(emb[1], 0.0)
    assert np.array_equal(dt[1], np.zeros(4, dtype=np.float32))
    expected = cache.encode_texts_cached(
        ["a one", "b two", "c three", "d four", "e five", "f six", "g seven"]
    )
    assert np.allclose(emb[0, :3], expected[:3])
    assert np.allclose(emb[2], expected[3:])
    # A panel row wider than the tensor cap keeps only the most recent entries.
    emb_cap, dt_cap, valid_cap = build_news_tensors(panel, cache, max_headlines=3)
    assert emb_cap.shape == (3, 3, 4)
    assert dt_cap[2].tolist() == pytest.approx([4.0, 1.0, 0.1], abs=1e-6)
    assert valid_cap[2].tolist() == [True, True, True]
    # Empty panel
    e0, d0, v0 = build_news_tensors(panel.head(0), cache, max_headlines=3)
    assert e0.shape == (0, 1, 4) and d0.shape == (0, 1) and v0.shape == (0, 1)
    # Validation failures
    with pytest.raises(ValueError):
        build_news_tensors(pl.DataFrame({"news_texts": [["a"]], "news_dt_hours": [[-1.0]]}), cache)
    with pytest.raises(ValueError):
        build_news_tensors(
            pl.DataFrame({"news_texts": [["a", "b"]], "news_dt_hours": [[1.0]]}), cache
        )
    with pytest.raises(ValueError):
        build_news_tensors(
            pl.DataFrame({"news_texts": [["a"]], "news_dt_hours": [[float("nan")]]}), cache
        )
    with pytest.raises(ValueError):
        build_news_tensors(panel, cache, max_headlines=0)


def test_hashing_encoder_and_checkpoint_year_logic() -> None:
    enc = HashingTextEncoder(embedding_dim=768, test_year=2025)
    v = enc.encode_numpy(
        ["Emergency warning: liquidity crisis", "Markets steady as investors await data"]
    )
    assert v.shape == (2, 768) and v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    assert not np.array_equal(v[0], v[1])
    v2 = HashingTextEncoder(embedding_dim=768, test_year=2026).encode_numpy(
        ["Emergency warning: liquidity crisis"]
    )
    # Both 2025 and 2026 test years map to checkpoint 2024 => identical model_id and vector
    assert enc.model_id == HashingTextEncoder(768, 2026).model_id
    assert np.allclose(v[0], v2[0])
    assert HashingTextEncoder(768, 2024).model_id != enc.model_id
    assert PitTextBackboneConfig(test_year=2018).model_id == "manelalab/chrono-bert-v1-20171231"
    assert PitTextBackboneConfig(test_year=2025).model_id == "manelalab/chrono-bert-v1-20241231"
    assert PitTextBackboneConfig(test_year=2026).model_id == "manelalab/chrono-bert-v1-20241231"
    assert PitTextBackboneConfig(test_year=2025).ckpt_year == 2024
    with pytest.raises(ValueError):
        _ = PitTextBackboneConfig(test_year=1999).model_id
    from vol_models.neural.text_config import chrono_model_id, hash_encoder_model_id

    assert chrono_model_id(2024) == "manelalab/chrono-bert-v1-20241231"
    for bad_year in (cast("Any", True), 1998, 2025):
        with pytest.raises(ValueError):
            chrono_model_id(bad_year)
    assert hash_encoder_model_id(768) == "hash-ngram-768-v1"
    assert hash_encoder_model_id(768, 2024) == "hash-ngram-768-v1-ckpt2024"
    with pytest.raises(ValueError):
        hash_encoder_model_id(0)
    with pytest.raises(ValueError):
        hash_encoder_model_id(768, 2025)


def test_accelerator_cpu_and_safe_context() -> None:
    ctx = configure_accelerator(prefer_cpu=True)
    assert ctx.backend == "cpu" and ctx.device.type == "cpu"
    with safe_sdpa_context(torch.device("cpu")):
        x = torch.ones(2, 2)
        assert torch.equal(x, x)
    assert isinstance(FrozenChronoBertEncoder, type)


# ---------------------------------------------------------------------------
# Gate wake-up / model-land learning on a controlled synthetic signal
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Post-model anomaly audit aggregation
# ---------------------------------------------------------------------------


def _fake_eval(
    cal_anomalies: list[str] | None = None, guardrail: bool = True, ratio: float = 1.0
) -> dict[str, Any]:
    cal = calibration_diagnostics(np.array([1e-4]), np.array([1e-4]))
    cal["anomalies"] = cal_anomalies or []
    cal["mean_ratio_y_over_h"] = ratio
    models = ["anchor", "net"]
    dm_hln = {
        "net_vs_anchor": {
            "ok": True,
            "mean_loss_diff": 0.0,
            "p_value": 1.0,
            "stat": 0.0,
            "horizon": 1,
            "n": 4,
        }
    }
    return {
        "ok": True,
        "n": 4,
        "date_min": "2024-01-02",
        "date_max": "2024-01-03",
        "models": models,
        "qlike": {m: 0.4 for m in models},
        "calibration": {m: dict(cal) for m in models},
        "dm_hln": dm_hln,
        "dm_alpha": 0.05,
        "dm_horizon": 1,
        "news_zero_fraction": 0.0,
        "checks": {
            "mcs_ok": True,
            "news_coverage_sufficient": True,
            "anchor_excluded_mcs": False,
            "net_in_mcs": True,
            "net_beats_anchor": False,
            "net_calm_guardrail": guardrail,
        },
        "conditions": {"net": False, "keep_anchor": True},
        "mcs": {
            "ok": True,
            "included": ["anchor", "net"],
            "excluded": [],
            "pvalues": {"anchor": 1.0, "net": 1.0},
            "size": 0.10,
            "reps": 100,
            "block_size": 10,
            "method": "max",
            "bootstrap": "cbb",
            "seed": 42,
        },
        "calm_net_over_anchor_ratio": ratio,
        "seed_variance": {
            "anomalies": ["seed instability: p99 coefficient of variation across seeds > 50%"]
            if ratio > 1.5
            else []
        },
    }


def _complete_oof(frame: pl.DataFrame) -> pl.DataFrame:
    out = frame
    if "fold_id" not in out.columns:
        out = out.with_columns(
            pl.when(pl.col("split") == "dev").then(0).otherwise(1).cast(pl.Int64).alias("fold_id")
        )
    if "test_year" not in out.columns:
        out = out.with_columns(pl.col("session_date").dt.year().cast(pl.Int64).alias("test_year"))
    if "ckpt_year" not in out.columns:
        out = out.with_columns(
            pl.min_horizontal(pl.col("test_year") - 1, pl.lit(2024))
            .cast(pl.Int64)
            .alias("ckpt_year")
        )
    if "y_rv" not in out.columns:
        if "pred_anchor" in out.columns:
            out = out.with_columns(pl.col("pred_anchor").cast(pl.Float64).alias("y_rv"))
        else:
            out = out.with_columns(pl.lit(1e-4).alias("y_rv"))
    if "vix_lag1" not in out.columns:
        out = out.with_columns(pl.lit(15.0).alias("vix_lag1"))
    if "has_news" not in out.columns:
        out = out.with_columns(pl.lit(1.0).alias("has_news"))
    if "n_news_bucket" not in out.columns:
        out = out.with_columns(pl.lit(1).cast(pl.Int64).alias("n_news_bucket"))
    if "z_f" not in out.columns:
        out = out.with_columns(pl.lit(0.0).alias("z_f"))
    return out


def _eval_from_oof(
    oof: pl.DataFrame, split_name: str, cal_anomalies: list[str] | None = None, **kwargs: Any
) -> dict[str, Any]:
    ev = _fake_eval(cal_anomalies, **kwargs)
    sub = oof.filter(pl.col("split") == split_name).sort("session_date")
    if sub.height == 0:
        return ev
    y = sub.get_column("y_rv").to_numpy().astype(float)
    models: list[str] = []
    qlike: dict[str, float] = {}
    for model in ("anchor", "net"):
        col = f"pred_{model}"
        if col not in sub.columns:
            continue
        arr = sub.get_column(col).to_numpy().astype(float)
        if not (np.all(np.isfinite(arr)) and np.all(arr > 0.0)):
            continue
        models.append(model)
        qlike[model] = float(np.mean(patton_qlike(y, arr)))
    dates = [str(d) for d in sub.get_column("session_date").to_list()]
    ev["models"] = models
    ev["n"] = sub.height
    ev["date_min"] = dates[0]
    ev["date_max"] = dates[-1]
    ev["qlike"] = qlike
    ev["calibration"] = {m: dict(ev["calibration"][m]) for m in models}
    ev["mcs"] = {
        **ev["mcs"],
        "included": list(models),
        "excluded": [],
        "pvalues": {m: 1.0 for m in models},
    }
    ev["checks"] = {
        **ev["checks"],
        "net_in_mcs": "net" in models,
        "net_calm_guardrail": ev["checks"]["net_calm_guardrail"] if "net" in models else False,
    }
    return ev


def test_post_model_audit_flags_anomalies_and_collapse() -> None:
    oof = _complete_oof(
        pl.DataFrame(
            {
                "split": ["dev"] * 4,
                "session_date": [dt.date(2024, 1, 2) + dt.timedelta(days=i) for i in range(4)],
                "pred_anchor": [1e-4, 2e-4, 3e-4, 4e-4],
                "pred_net": [1e-4, 2e-4, 3e-4, 4e-4],
                "net_seed_11": [1e-4, 2e-4, 3e-4, 4e-4],
                "net_seed_22": [1e-4, 2e-4, 3e-4, 4e-4],
            }
        )
    )
    training_audit = {
        "passed": True,
        "issues": [
            {"code": "gate_mostly_closed", "severity": "info", "count": 1, "detail": "gate closed"}
        ],
        "summary": {"n_seed_runs": 4},
    }
    verdict = {"verdict": "KEEP_ANCHOR"}
    audit = audit_oof_post_model(
        oof,
        _eval_from_oof(oof, "dev", ["calibration warning"]),
        _eval_from_oof(oof, "lockbox"),
        training_audit,
        verdict,
    )
    codes = {i["code"] for i in audit["issues"]}
    assert "dev_anchor_calibration" in codes
    assert "net_collapsed_to_anchor" in codes
    assert "gate_mostly_closed" in codes
    assert audit["passed"] is True, audit["issues"]  # all info/warning
    audit_bad = audit_oof_post_model(
        oof,
        _eval_from_oof(oof, "dev", ["severe anomaly"], guardrail=False, ratio=1.5),
        _fake_eval(["bad"], guardrail=False, ratio=2.5),
        training_audit,
        verdict,
    )
    codes_bad = {i["code"] for i in audit_bad["issues"]}
    assert "dev_calm_guardrail_failed" in codes_bad
    assert "lockbox_calm_guardrail_failed" in codes_bad
    assert "lockbox_anchor_bias" in codes_bad
    assert "lockbox_seed_variance" in codes_bad
    # Missing split is an error and fails post-model audit
    missing = audit_oof_post_model(
        oof, _eval_from_oof(oof, "dev"), {"ok": False}, training_audit, verdict
    )
    assert missing["passed"] is False
    assert any(
        i["code"] == "lockbox_missing_oof" and i["severity"] == "error" for i in missing["issues"]
    )
    # Out-of-range DM p-values are rejected as malformed pairs.
    ev_valid = _eval_from_oof(oof, "dev")
    bad_dm = {
        **ev_valid,
        "dm_hln": {
            **ev_valid["dm_hln"],
            "net_vs_anchor": {**ev_valid["dm_hln"]["net_vs_anchor"], "p_value": -0.1},
        },
    }
    bad_p = audit_oof_post_model(
        oof,
        bad_dm,
        _eval_from_oof(oof, "lockbox"),
        training_audit,
        verdict,
    )
    assert bad_p["passed"] is False
    assert any(i["code"] == "dev_dm_pairs_failed" for i in bad_p["issues"])


# ---------------------------------------------------------------------------
# Deep model-land validation additions
# ---------------------------------------------------------------------------


def test_text_cache_signature_and_count_validation(tmp_path: Path) -> None:
    class SigEncoder(FakeEncoder):
        def __init__(self, model_id: str, signature: dict[str, Any]) -> None:
            super().__init__(model_id, dim=8)
            self._signature = signature

        @property
        def cache_signature(self) -> dict[str, Any]:
            return dict(self._signature)

    sig = {"kind": "chrono-bert", "model_id": "sig-v1", "max_length": 32}
    enc = SigEncoder("sig-v1", sig)
    cache = TextEmbeddingCache(tmp_path, enc)
    v1 = cache.encode_texts_cached(["alpha headline"])
    assert enc.calls == 1 and v1.shape == (1, 8)
    # Same signature loads disk cache without re-encoding
    enc_same = SigEncoder("sig-v1", sig)
    cache_same = TextEmbeddingCache(tmp_path, enc_same)
    assert enc_same.calls == 0
    assert np.array_equal(cache_same.encode_texts_cached(["alpha headline"]), v1)
    # Different encoder truncation/config signature must refuse to reuse the cache
    with pytest.raises(ValueError, match="cache_signature mismatch"):
        TextEmbeddingCache(tmp_path, SigEncoder("sig-v1", {**sig, "max_length": 64}))
    # Count mismatch between meta and parquet refused
    meta_path = tmp_path / "sig-v1" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["count"] = 99
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="count mismatch"):
        TextEmbeddingCache(tmp_path, SigEncoder("sig-v1", sig))


def test_training_audit_seed_grid_and_numeric_bounds() -> None:
    from tests.helpers import cross_attention_diag

    diag = cross_attention_diag(fold_id=1, seed=11)
    rep = audit_training_diagnostics([diag], expected_seeds_per_fold=2)
    codes = {i["code"]: i for i in rep["issues"]}
    assert (
        "incomplete_seed_grid" in codes and codes["incomplete_seed_grid"]["severity"] == "warning"
    )
    assert rep["passed"] is True and rep["summary"]["fold_seed_counts"] == {"1": 1}
    dup = audit_training_diagnostics(
        [diag, cross_attention_diag(fold_id=1, seed=11)], expected_seeds_per_fold=2
    )
    assert any(i["code"] == "duplicate_seed_runs" for i in dup["issues"])
    missing_fold = audit_training_diagnostics(
        [diag, cross_attention_diag(fold_id=1, seed=22)],
        expected_seeds_per_fold=2,
        expected_seeds=(11, 22),
        expected_fold_ids=(1, 2),
    )
    assert missing_fold["passed"] is False
    assert any(i["code"] == "seed_grid_fold_set_mismatch" for i in missing_fold["issues"])
    bad_hist = audit_training_diagnostics([cross_attention_diag(val_history=[0.2])])
    assert any(i["code"] == "val_history_length_mismatch" for i in bad_hist["issues"])
    bad_bounds = audit_training_diagnostics([cross_attention_diag(best_epoch=9)])
    assert bad_bounds["passed"] is False
    assert any(i["code"] == "invalid_best_epoch_bounds" for i in bad_bounds["issues"])
    bad_val = audit_training_diagnostics([cross_attention_diag(best_val_qlike=float("nan"))])
    assert bad_val["passed"] is False
    assert any(i["code"] == "nonfinite_training_diagnostics" for i in bad_val["issues"])
    parity = audit_training_diagnostics([cross_attention_diag(step0_anchor_max_rel_diff=1e-2)])
    assert parity["passed"] is False
    assert any(i["code"] == "step0_anchor_parity_drift" for i in parity["issues"])


def test_post_model_audit_new_integrity_collapse_and_verdict_checks() -> None:
    # Duplicate dates + dev/lockbox overlap + constant/huge-range forecasts
    oof = pl.DataFrame(
        {
            "split": ["dev", "dev", "dev", "lockbox", "lockbox"],
            "session_date": [
                dt.date(2024, 1, 2),
                dt.date(2024, 1, 2),
                dt.date(2024, 1, 3),
                dt.date(2024, 1, 2),
                dt.date(2025, 1, 3),
            ],
            "pred_anchor": [1e-4, 1e-4, 1e-4, 1e-4, 1e-4],
            "pred_net": [1e-4, 1e-4, 1e-4, 1e-10, 1e-1],
        }
    )
    ev_ok = _fake_eval()
    audit = audit_oof_post_model(
        oof, ev_ok, ev_ok, {"passed": True, "issues": [], "summary": {"n_seed_runs": 1}}, {}
    )
    codes = {i["code"] for i in audit["issues"]}
    assert "dev_duplicate_oof_dates" in codes
    assert "dev_lockbox_oof_overlap" in codes
    assert "dev_anchor_degenerate_forecast" in codes
    assert "lockbox_anchor_degenerate_forecast" in codes
    assert "lockbox_net_range_exceeds_eta_clip" in codes
    assert audit["passed"] is False  # duplicate/overlap are errors

    # PROMOTE_NET verdict with false conditions and net==anchor collapse -> errors
    oof_collapse = pl.DataFrame(
        {
            "split": ["dev", "dev", "lockbox", "lockbox"],
            "session_date": [
                dt.date(2024, 1, 2),
                dt.date(2024, 1, 3),
                dt.date(2025, 1, 2),
                dt.date(2025, 1, 3),
            ],
            "pred_anchor": [1e-4, 2e-4, 1e-4, 2e-4],
            "pred_net": [1e-4, 2e-4, 1e-4, 2e-4],
        }
    )

    def ev_with(cond_net: bool) -> dict[str, Any]:
        ev = _fake_eval()
        ev["conditions"] = {"net": cond_net, "keep_anchor": not cond_net}
        ev["checks"] = {
            "mcs_ok": True,
            "news_coverage_sufficient": True,
            "anchor_excluded_mcs": False,
            "net_in_mcs": True,
            "net_beats_anchor": False,
            "net_calm_guardrail": True,
        }
        ev["qlike"] = {"anchor": 0.4, "net": 0.6}
        return ev

    verdict = {"verdict": "PROMOTE_NET"}
    bad_verdict = audit_oof_post_model(
        oof_collapse,
        ev_with(False),
        ev_with(False),
        {"passed": True, "issues": [], "summary": {"n_seed_runs": 2}},
        verdict,
    )
    bad_codes = {i["code"] for i in bad_verdict["issues"]}
    assert "verdict_inconsistent_dev" in bad_codes
    assert "verdict_inconsistent_lockbox" in bad_codes
    assert "net_collapsed_to_anchor" in bad_codes
    assert bad_verdict["passed"] is False
    # net worse than anchor warning
    assert "dev_net_worse_than_anchor" in bad_codes
    shipped_collapse = audit_oof_post_model(
        oof_collapse,
        ev_with(True),
        ev_with(True),
        {"passed": True, "issues": [], "summary": {"n_seed_runs": 2}},
        verdict,
    )
    assert any(
        i["code"] == "promoted_net_collapsed_to_anchor" and i["severity"] == "error"
        for i in shipped_collapse["issues"]
    )
    # net enabled but no training diagnostics recorded -> error
    no_diag = audit_oof_post_model(
        oof_collapse,
        ev_with(True),
        ev_with(True),
        {"passed": True, "issues": [], "summary": {}},
        verdict,
    )
    assert any(i["code"] == "final_model_no_training_diagnostics" for i in no_diag["issues"])


def test_text_cache_meta_without_parquet_is_rejected(tmp_path: Path) -> None:
    cache_dir = tmp_path / "foo-model"
    cache_dir.mkdir()
    (cache_dir / "meta.json").write_text(
        json.dumps({"model_id": "foo-model", "embedding_dim": 8, "count": 0})
    )
    enc = FakeEncoder("foo-model", dim=8)
    with pytest.raises(ValueError, match=r"without embeddings\.parquet"):
        TextEmbeddingCache(tmp_path, enc)


def test_training_audit_nonfinite_and_summary_fields() -> None:
    from tests.helpers import cross_attention_diag

    bad_finite = audit_training_diagnostics([cross_attention_diag(member_log_eta_std=float("inf"))])
    assert bad_finite["passed"] is False
    assert any(i["code"] == "nonfinite_training_diagnostics" for i in bad_finite["issues"])
    clean = audit_training_diagnostics(
        [cross_attention_diag(fold_id=1, seed=11), cross_attention_diag(fold_id=1, seed=22)]
    )
    summary = clean["summary"]
    assert clean["passed"] is True
    assert summary["n_seed_runs"] == 2 and summary["n_folds"] == 1
    assert summary["median_epochs_run"] == 4.0
    assert summary["median_best_epoch"] == 2.0
    assert summary["fraction_best_epoch_zero"] == 0.0
    assert summary["max_step0_anchor_rel_diff"] == pytest.approx(3.0e-15)
    assert summary["max_abs_step0_gate_grad"] == pytest.approx(1.0e-4)
    assert summary["median_abs_final_gate_tanh"] == pytest.approx(0.019997)


def test_post_model_audit_checks_net_seed_ensemble_integrity() -> None:
    oof = _complete_oof(
        pl.DataFrame(
            {
                "split": ["dev", "dev", "lockbox", "lockbox"],
                "session_date": [
                    dt.date(2024, 1, 2),
                    dt.date(2024, 1, 3),
                    dt.date(2025, 1, 2),
                    dt.date(2025, 1, 3),
                ],
                "pred_anchor": [1.0e-4, 2.0e-4, 1.0e-4, 2.5e-4],
                "pred_net": [1.1e-4, 2.1e-4, 1.05e-4, 2.55e-4],
                "net_seed_11": [1.0e-4, 2.0e-4, 1.0e-4, 2.5e-4],
                "net_seed_22": [1.2e-4, 2.2e-4, 1.1e-4, 2.6e-4],
            }
        )
    )
    # pred_net must equal the seed mean for the clean fixture
    seed_mean = (pl.col("net_seed_11") + pl.col("net_seed_22")) / 2.0
    oof = oof.with_columns(seed_mean.alias("pred_net"))
    ev_dev = _eval_from_oof(oof, "dev")
    ev_lock = _eval_from_oof(oof, "lockbox")
    training: dict[str, Any] = {"passed": True, "issues": [], "summary": {"n_seed_runs": 8}}
    ok = audit_oof_post_model(oof, ev_dev, ev_lock, training, {"verdict": "KEEP_ANCHOR"})
    assert ok["passed"] is True, ok["issues"]
    tampered = oof.with_columns(
        pl.when(pl.col("split") == "dev")
        .then(pl.col("pred_net") * 1.05)
        .otherwise(pl.col("pred_net"))
        .alias("pred_net")
    )
    bad = audit_oof_post_model(tampered, ev_dev, ev_lock, training, {"verdict": "KEEP_ANCHOR"})
    assert any(i["code"] == "dev_net_seed_ensemble_mismatch" for i in bad["issues"])
    missing = audit_oof_post_model(
        oof.drop("net_seed_11", "net_seed_22"),
        ev_dev,
        ev_lock,
        training,
        {"verdict": "KEEP_ANCHOR"},
    )
    assert any(i["code"] == "net_seed_columns_missing" for i in missing["issues"])
    nonfinite = audit_oof_post_model(
        oof.with_columns(
            pl.when(pl.col("split") == "dev")
            .then(float("nan"))
            .otherwise(pl.col("net_seed_11"))
            .alias("net_seed_11")
        ),
        ev_dev,
        ev_lock,
        training,
        {"verdict": "KEEP_ANCHOR"},
    )
    assert any(i["code"] == "dev_net_seed_nonfinite" for i in nonfinite["issues"])


def test_seed_variance_nan_anomalies() -> None:
    from vol_eval.audits import seed_variance_diagnostics

    res = seed_variance_diagnostics(np.array([[1e-4, np.nan], [2e-4, 2e-4]]))
    assert any("non-finite" in a for a in res["anomalies"])
    unstable = seed_variance_diagnostics(np.array([[1e-4, 1e-4], [5e-4, 1.1e-4]]))
    assert any("instability" in a for a in unstable["anomalies"])


def test_text_cache_duplicate_hash_rows_rejected(tmp_path: Path) -> None:
    cache_dir = tmp_path / "dup-model"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "meta.json").write_text(
        json.dumps({"model_id": "dup-model", "embedding_dim": 4, "count": 1})
    )
    blob = np.ones(4, dtype="<f4").tobytes()
    pl.DataFrame(
        {"text_sha256": ["deadbeef", "deadbeef"], "embedding_bytes": [blob, blob]}
    ).write_parquet(cache_dir / "embeddings.parquet")
    with pytest.raises(ValueError, match="Duplicate text_sha256"):
        TextEmbeddingCache(tmp_path, FakeEncoder("dup-model", dim=4))


def test_post_model_audit_fold_reconciliation_periods_targets_and_seeds() -> None:
    oof = _complete_oof(
        pl.DataFrame(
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
            }
        )
    )
    ev_dev = _eval_from_oof(oof, "dev")
    ev_lock = _eval_from_oof(oof, "lockbox")
    training: dict[str, Any] = {
        "passed": True,
        "issues": [],
        "summary": {"n_seed_runs": 4, "fold_seed_counts": {"0": 2, "1": 2}},
    }
    fold_records = [
        {
            "fold_id": 0,
            "split": "dev",
            "test_years": ["2024-01-02", "2024-01-03"],
        },
        {
            "fold_id": 1,
            "split": "lockbox",
            "test_years": ["2025-01-02", "2025-01-03"],
        },
    ]

    def _audit(
        frame: pl.DataFrame, *, expected_seeds: tuple[int, ...] = (11, 22)
    ) -> PostModelAuditResult:
        return audit_oof_post_model(
            frame,
            ev_dev,
            ev_lock,
            training,
            {"verdict": "KEEP_ANCHOR"},
            expected_seeds=expected_seeds,
            dev_period=("2024-01-01", "2024-12-31"),
            lockbox_period=("2025-01-01", "2026-12-31"),
            fold_records=fold_records,
        )

    ok = _audit(oof)
    assert ok["passed"] is True, ok["issues"]

    missing_row = oof.filter(pl.col("session_date") != dt.date(2024, 1, 3))
    res = _audit(missing_row)
    assert any(i["code"] == "dev_oof_fold_mismatch" for i in res["issues"])

    bad_ckpt = oof.with_columns(
        pl.when(pl.col("split") == "dev")
        .then(pl.lit(2024))
        .otherwise(pl.col("ckpt_year"))
        .alias("ckpt_year")
    )
    res = _audit(bad_ckpt)
    assert any(i["code"] == "dev_oof_checkpoint_year_mismatch" for i in res["issues"])

    outside = oof.with_columns(
        pl.when(pl.col("session_date") == dt.date(2024, 1, 3))
        .then(pl.lit(dt.date(2025, 6, 1)))
        .otherwise(pl.col("session_date"))
        .alias("session_date")
    )
    res = _audit(outside)
    assert any(i["code"] == "dev_oof_outside_requested_period" for i in res["issues"])

    bad_seeds = _audit(oof, expected_seeds=(11, 22, 33))
    assert any(i["code"] == "net_seed_columns_mismatch" for i in bad_seeds["issues"])

    bad_y = oof.with_columns(
        pl.when(pl.col("split") == "dev")
        .then(pl.lit(None, dtype=pl.Float64))
        .otherwise(pl.col("y_rv"))
        .alias("y_rv")
    )
    res = _audit(bad_y)
    assert any(i["code"] == "oof_invalid_targets" for i in res["issues"])

    zero_pred = oof.with_columns(
        pl.when(pl.col("split") == "lockbox")
        .then(pl.lit(0.0))
        .otherwise(pl.col("pred_net"))
        .alias("pred_net")
    )
    res = _audit(zero_pred)
    assert any(
        i["code"] == "lockbox_net_nonpositive_predictions" and i["severity"] == "error"
        for i in res["issues"]
    )


def test_text_cache_rejects_unsafe_model_ids(tmp_path: Path) -> None:
    for model_id in ("", "   ", "..", "../escape"):
        with pytest.raises(ValueError, match="model_id"):
            TextEmbeddingCache(tmp_path, FakeEncoder(model_id, dim=4))
    with pytest.raises(ValueError, match="embedding_dim"):
        TextEmbeddingCache(tmp_path, FakeEncoder("ok", dim=0))


def test_text_cache_enforces_unit_norm_contract(tmp_path: Path) -> None:
    class UnnormalizedEncoder(FakeEncoder):
        def encode_numpy(self, texts: Sequence[str]) -> np.ndarray:
            out = super().encode_numpy(texts)
            return (out * 2.5).astype(np.float32)

    with pytest.raises(ValueError, match="non-L2-normalized"):
        TextEmbeddingCache(tmp_path, UnnormalizedEncoder("bad-norm", dim=4)).encode_texts_cached(
            ["headline"]
        )
    # Corrupt a persisted cache with a non-unit vector -> refuse to load.
    cache_dir = tmp_path / "stale-norm"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "meta.json").write_text(
        json.dumps({"model_id": "stale-norm", "embedding_dim": 4, "count": 1})
    )
    blob = np.full(4, 0.25, dtype="<f4").tobytes()
    pl.DataFrame({"text_sha256": ["deadbeef"], "embedding_bytes": [blob]}).write_parquet(
        cache_dir / "embeddings.parquet"
    )
    with pytest.raises(ValueError, match="non-unit-norm cached embedding"):
        TextEmbeddingCache(tmp_path, FakeEncoder("stale-norm", dim=4))


def test_post_model_audit_rejects_missing_preds_duplicate_folds_and_failed_training() -> None:
    oof = _complete_oof(
        pl.DataFrame(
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
            }
        )
    )
    ev_dev_clean = _eval_from_oof(oof, "dev")
    ev_lock_clean = _eval_from_oof(oof, "lockbox")
    training: dict[str, Any] = {
        "passed": True,
        "issues": [],
        "summary": {"n_seed_runs": 4, "fold_seed_counts": {"0": 2, "1": 2}},
    }
    records = [
        {"fold_id": 0, "split": "dev", "test_years": ["2024-01-02", "2024-01-03"]},
        {"fold_id": 1, "split": "lockbox", "test_years": ["2025-01-02", "2025-01-03"]},
    ]

    def _audit(
        frame: pl.DataFrame,
        *,
        ev_dev: dict[str, Any] | None = None,
        ev_lock: dict[str, Any] | None = None,
        train: dict[str, Any] | None = None,
        fold_records: list[dict[str, Any]] | None = None,
    ) -> PostModelAuditResult:
        return audit_oof_post_model(
            frame,
            ev_dev or ev_dev_clean,
            ev_lock or ev_lock_clean,
            train or training,
            {"verdict": "KEEP_ANCHOR"},
            expected_seeds=(11, 22),
            dev_period=("2024-01-01", "2024-12-31"),
            lockbox_period=("2025-01-01", "2026-12-31"),
            fold_records=records if fold_records is None else fold_records,
        )

    ok = _audit(oof)
    assert ok["passed"] is True, ok["issues"]

    missing_pred = _audit(oof.drop("pred_net"))
    assert any(i["code"] == "missing_prediction_columns" for i in missing_pred["issues"])
    assert missing_pred["passed"] is False

    dup_records = [*records, dict(records[0])]
    res_dup = _audit(oof, fold_records=dup_records)
    assert any(i["code"] == "dev_duplicate_fold_records" for i in res_dup["issues"])
    assert res_dup["passed"] is False

    failed_training = {**training, "passed": False}
    res_tr = _audit(oof, train=failed_training)
    assert any(i["code"] == "training_audit_failed" for i in res_tr["issues"])
    assert res_tr["passed"] is False

    ev_no_net = _fake_eval()
    ev_no_net["models"] = ["anchor"]
    res_net = _audit(oof, ev_dev=ev_no_net, ev_lock=ev_no_net)
    assert any(i["code"] == "dev_required_model_missing" for i in res_net["issues"])
    assert res_net["passed"] is False


def test_post_model_audit_empty_and_invalid_split_oof() -> None:
    empty = pl.DataFrame()
    ev = _fake_eval()
    res_empty = audit_oof_post_model(
        empty, ev, ev, {"passed": True, "issues": []}, {"verdict": "KEEP_ANCHOR"}
    )
    assert res_empty["passed"] is False
    assert any(i["code"] == "empty_oof" for i in res_empty["issues"])

    bad_split = pl.DataFrame(
        {
            "split": ["dev", "bogus"],
            "session_date": [dt.date(2024, 1, 2), dt.date(2024, 1, 3)],
            "pred_anchor": [1e-4, 1e-4],
            "pred_net": [1e-4, 1e-4],
        }
    )
    res_split = audit_oof_post_model(
        bad_split, ev, ev, {"passed": True, "issues": []}, {"verdict": "KEEP_ANCHOR"}
    )
    assert res_split["passed"] is False
    assert any(i["code"] == "invalid_oof_split_labels" for i in res_split["issues"])


def test_training_audit_malformed_diagnostics_produce_controlled_errors() -> None:
    from tests.helpers import cross_attention_diag

    base = cross_attention_diag()
    malformed_cases: list[tuple[str, object, str]] = [
        ("best_val_qlike", "bad", "nonfinite_training_diagnostics"),
        ("best_val_qlike", float("nan"), "nonfinite_training_diagnostics"),
        ("epochs_run", "bad", "invalid_training_diagnostics_types"),
        ("best_epoch", 9, "invalid_best_epoch_bounds"),
        ("nan_detected", "yes", "invalid_training_diagnostics_types"),
        ("nan_detected", True, "training_nan"),
    ]
    for key, value, expected_code in malformed_cases:
        rep = audit_training_diagnostics([{**base, key: value}])
        assert rep["passed"] is False, key
        assert expected_code in {i["code"] for i in rep["issues"]}, key
    rep_rows = audit_training_diagnostics([base, "not-an-object"])  # type: ignore[list-item]
    assert rep_rows["passed"] is False
    assert "invalid_training_diagnostics_rows" in {i["code"] for i in rep_rows["issues"]}
    only_bad = audit_training_diagnostics(["not-an-object"])  # type: ignore[list-item]
    assert only_bad["passed"] is False and only_bad["n_seed_runs"] == 0


def test_post_model_audit_handles_malformed_training_audit_without_crashing() -> None:
    oof = pl.DataFrame(
        {
            "split": ["dev", "dev", "lockbox", "lockbox"],
            "session_date": [
                dt.date(2024, 1, 2),
                dt.date(2024, 1, 3),
                dt.date(2025, 1, 2),
                dt.date(2025, 1, 3),
            ],
            "pred_anchor": [1.1e-4, 2.1e-4, 1.6e-4, 2.6e-4],
            "pred_net": [1.15e-4, 2.15e-4, 1.65e-4, 2.65e-4],
        }
    )
    ev = _fake_eval()
    ev["conditions"] = {"net": False, "keep_anchor": True}
    bad_training = {
        "passed": False,
        "issues": ["junk", {"code": "x", "severity": "bogus", "count": "oops", "detail": 1}],
        "summary": {"n_seed_runs": "bad"},
    }
    audit = audit_oof_post_model(oof, ev, ev, bad_training, {"verdict": "KEEP_ANCHOR"})
    codes = {i["code"] for i in audit["issues"]}
    assert "invalid_training_audit_issue" in codes
    assert "training_audit_failed" in codes
    assert "final_model_no_training_diagnostics" in codes
    assert audit["passed"] is False


def test_post_model_audit_malformed_fold_test_years_and_oof_years_do_not_crash() -> None:
    oof = pl.DataFrame(
        {
            "split": ["dev", "dev"],
            "fold_id": [0, 0],
            "session_date": [dt.date(2024, 1, 2), dt.date(2024, 1, 3)],
            "test_year": ["bad", "bad"],
            "ckpt_year": ["bad", "bad"],
            "pred_anchor": [1.1e-4, 2.1e-4],
            "pred_net": [1.15e-4, 2.15e-4],
        }
    )
    ev = _fake_eval()
    ev["conditions"] = {"net": False, "keep_anchor": True}
    training: dict[str, Any] = {"passed": True, "issues": [], "summary": {"n_seed_runs": 2}}
    records = [{"fold_id": 0, "split": "dev", "test_years": "2024-01-02"}]
    audit = audit_oof_post_model(
        oof,
        ev,
        ev,
        training,
        {"verdict": "KEEP_ANCHOR"},
        expected_seeds=(11, 22),
        fold_records=records,
    )
    codes = {i["code"] for i in audit["issues"]}
    assert "dev_invalid_fold_record_test_years" in codes
    assert "dev_oof_test_year_mismatch" in codes
    assert "dev_oof_checkpoint_year_mismatch" in codes
    assert audit["passed"] is False


def test_post_model_audit_malformed_oof_dtypes_and_values_do_not_crash() -> None:
    base = pl.DataFrame(
        {
            "split": ["dev", "dev", "lockbox", "lockbox"],
            "session_date": [
                dt.date(2024, 1, 2),
                dt.date(2024, 1, 3),
                dt.date(2025, 1, 2),
                dt.date(2025, 1, 3),
            ],
            "pred_anchor": [1.1e-4, 2.1e-4, 1.6e-4, 2.6e-4],
            "pred_net": [1.15e-4, 2.15e-4, 1.65e-4, 2.65e-4],
        }
    )
    ev = _fake_eval()
    ev["conditions"] = {"net": False, "keep_anchor": True}
    training: dict[str, Any] = {"passed": True, "issues": [], "summary": {"n_seed_runs": 4}}

    def _audit(frame: pl.DataFrame) -> PostModelAuditResult:
        return audit_oof_post_model(frame, ev, ev, training, {"verdict": "KEEP_ANCHOR"})

    date_str = _audit(base.with_columns(pl.col("session_date").cast(pl.String)))
    assert "invalid_oof_session_date_dtype" in {i["code"] for i in date_str["issues"]}
    assert date_str["passed"] is False
    split_int = _audit(base.with_columns(pl.lit(1).alias("split")))
    assert "invalid_oof_split_labels" in {i["code"] for i in split_int["issues"]}
    assert split_int["passed"] is False
    y_str = _audit(base.with_columns(pl.lit("bad").alias("y_rv")))
    assert "oof_non_numeric_targets" in {i["code"] for i in y_str["issues"]}
    pred_str = _audit(base.with_columns(pl.lit("bad").alias("pred_net")))
    assert "dev_net_non_numeric_predictions" in {i["code"] for i in pred_str["issues"]}
    pred_null = _audit(base.with_columns(pl.lit(None, dtype=pl.Float64).alias("pred_anchor")))
    assert "dev_anchor_nonfinite_predictions" in {i["code"] for i in pred_null["issues"]}
    null_date = _audit(
        base.with_columns(
            pl.when(pl.int_range(pl.len()) == 0)
            .then(None)
            .otherwise(pl.col("session_date"))
            .alias("session_date")
        )
    )
    assert "null_oof_session_dates" in {i["code"] for i in null_date["issues"]}
    year_str = _audit(base.with_columns(pl.lit("bad").alias("test_year")))
    assert "dev_oof_test_year_mismatch" in {i["code"] for i in year_str["issues"]}
    seed_str = _audit(
        base.with_columns(pl.lit("bad").alias("net_seed_11"), pl.lit("bad").alias("net_seed_22"))
    )
    assert "dev_net_seed_non_numeric" in {i["code"] for i in seed_str["issues"]}
