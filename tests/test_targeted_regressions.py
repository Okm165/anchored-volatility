"""Targeted regression tests for hardening fixes across data, models and audits."""

from __future__ import annotations

import datetime as dt
import json
import math
import types
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import polars as pl
import pytest
import torch
from vol_core.math_exact import (
    BnsDecomposition,
    NormalizedDecayMonoid,
    NormDecayElem,
    bns_decompose,
)
from vol_core.qlike import patton_qlike
from vol_core.result import Err, Ok
from vol_data.adapters.alpaca_bars import parse_bar_rows
from vol_data.calendar import UTC, session_schedule
from vol_data.contracts import IngestRequest
from vol_data.ingestion import ingest_dataset
from vol_data.io import update_sha256_manifest
from vol_data.quality import audit_bars, audit_cboe, audit_news
from vol_eval.audits import audit_oof_post_model
from vol_eval.causality_gate import assert_causal_prefix_invariance
from vol_eval.config import RunConfig
from vol_eval.folds import FoldSpec
from vol_eval.walk_forward import fit_net_fold, load_encoder_for_year
from vol_features.panel_builder import build_volatility_panel
from vol_features.panel_schema import PanelConfig
from vol_features.target_features import intraday_bns, make_memory_state, update_memory_kernels
from vol_models.exact_glm import ConvexQlikeSpec, FittedConvexQlike, FoldStandardizer
from vol_models.news_tensors import build_news_tensors
from vol_models.text_cache import TextEmbeddingCache

from tests.helpers import clean_synthetic

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from vol_models.neural.text_config import TextEncoder


class _UnitEncoder:
    def __init__(self, model_id: str, dim: int = 4, signature: Any = None) -> None:
        self._model_id = model_id
        self._dim = dim
        self._signature = signature
        self.calls = 0
        self.encoded: list[list[str]] = []

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def embedding_dim(self) -> int:
        return self._dim

    @property
    def cache_signature(self) -> Any:
        return self._signature

    def encode_numpy(self, texts: Sequence[str]) -> np.ndarray:
        self.calls += 1
        batch = list(texts)
        self.encoded.append(batch)
        out = np.zeros((len(batch), self._dim), dtype=np.float32)
        if out.shape[1] > 0:
            out[:, 0] = 1.0
        return out

    def encode(self, texts: Sequence[str]) -> torch.Tensor:
        return torch.as_tensor(self.encode_numpy(texts))


# ---------------------------------------------------------------------------
# GLM convex optimization / clipping / fallback
# ---------------------------------------------------------------------------


def test_numeric_validators_handle_huge_integers_without_overflow() -> None:
    from vol_core.validation import (
        is_finite_number,
        require_float,
        require_optional_float,
        require_quantile_pair,
    )
    from vol_core.values import coerce_finite_float

    huge = 10**400
    assert not is_finite_number(huge)
    with pytest.raises(ValueError, match="finite"):
        require_float("value", huge)
    with pytest.raises(ValueError, match="finite or None"):
        require_optional_float("value", huge)
    with pytest.raises(ValueError, match="finite numbers"):
        require_quantile_pair("q", (huge, 1.0))
    assert coerce_finite_float(huge) is None
    assert coerce_finite_float(float("inf")) is None
    assert coerce_finite_float(3) == 3.0


def test_glm_prediction_relative_clip_and_constructor_validation() -> None:
    std = FoldStandardizer(
        clip_lo=np.array([-1.0]),
        clip_hi=np.array([1.0]),
        mean=np.array([0.0]),
        scale=np.array([1.0]),
    )
    fitted = FittedConvexQlike(
        standardizer=std,
        beta=np.array([0.0, 100.0]),
        eta_ref=0.0,
        eta_half_width=1.5,
    )
    eta = fitted.predict_eta(np.array([[2.0], [-2.0]]))
    assert np.allclose(eta, [1.5, -1.5], atol=1e-12)
    assert np.allclose(fitted.predict(np.array([[2.0], [-2.0]])), np.exp([1.5, -1.5]))
    with pytest.raises(ValueError):
        ConvexQlikeSpec("")
    with pytest.raises(ValueError):
        ConvexQlikeSpec("m", l2_penalty=-0.1)
    with pytest.raises(ValueError):
        ConvexQlikeSpec("m", l2_penalty=float("nan"))
    with pytest.raises(ValueError):
        ConvexQlikeSpec("m", eta_half_width=0.0)
    with pytest.raises(ValueError):
        ConvexQlikeSpec("m", winsor_q=(0.9, 0.1))
    with pytest.raises(ValueError):
        ConvexQlikeSpec("m", winsor_q=cast("Any", (0.0, 1.0, 0.5)))


def test_glm_optimizes_unclipped_convex_objective_with_extreme_targets() -> None:
    rng = np.random.default_rng(3)
    x0 = np.concatenate([np.full(15, -1.0), np.full(15, 1.0)])
    x = np.column_stack([x0, rng.normal(size=30)])
    y = np.where(x0 < 0.0, 1e-12, 1e-2)
    spec = ConvexQlikeSpec("extreme", l2_penalty=0.05, eta_half_width=2.0)
    fitted = spec.fit(x, y)
    xs = fitted.standardizer.transform(x)
    design = np.column_stack([np.ones(x.shape[0]), xs])
    eta = design @ fitted.beta
    grad = design.T @ (1.0 - y * np.exp(-eta)) / x.shape[0]
    grad[1:] += 0.05 * fitted.beta[1:]
    assert float(np.max(np.abs(grad))) < 1e-5
    preds = fitted.predict(x)
    assert np.all(np.isfinite(preds)) and np.all(preds > 0)
    clipped_eta = fitted.predict_eta(x)
    assert float(np.max(np.abs(clipped_eta - fitted.eta_ref))) <= 2.0 + 1e-12
    assert float(np.max(np.abs(eta - fitted.eta_ref))) > 2.0
    assert float(np.mean(patton_qlike(y, preds))) > 0.0


def test_glm_bfgs_fallback_handles_failed_and_nonfinite_gradient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vol_models.exact_glm as glm_mod

    rng = np.random.default_rng(4)
    x = rng.normal(size=(40, 2))
    y = np.exp(-9.0 + 0.2 * x[:, 0] + 0.1 * rng.normal(size=40))
    real_minimize = glm_mod.optimize.minimize
    calls: list[tuple[str, np.ndarray]] = []

    for mode in ("failed", "nonfinite_grad"):
        calls.clear()

        def fake_minimize(
            fun: Any,
            x0: Any,
            *,
            jac: Any = None,
            method: str,
            options: Any,
            _mode: str = mode,
        ) -> Any:
            x0_arr = np.asarray(x0, dtype=np.float64).copy()
            calls.append((method, x0_arr))
            if method == "BFGS":
                if _mode == "failed":
                    fake_beta = x0_arr.copy()
                    fake_beta[0] += 2.0
                else:
                    fake_beta = x0_arr.copy()
                    fake_beta[0] = -1.0e4
                return types.SimpleNamespace(
                    x=fake_beta, success=True, message="simulated BFGS issue"
                )
            return real_minimize(fun, x0, jac=jac, method="L-BFGS-B", options=options)

        monkeypatch.setattr(glm_mod.optimize, "minimize", fake_minimize)
        fitted = ConvexQlikeSpec("fallback", l2_penalty=0.01).fit(x, y)
        assert len(calls) == 2
        assert calls[0][0] == "BFGS" and calls[1][0] == "L-BFGS-B"
        assert np.all(np.isfinite(fitted.beta))
        assert np.all(fitted.predict(x) > 0.0)
        if mode == "failed":
            assert calls[1][1][0] == pytest.approx(calls[0][1][0] + 2.0)
            assert np.allclose(calls[1][1][1:], calls[0][1][1:])
        else:
            # Non-finite BFGS gradient restarts from the safe anchor intercept.
            assert np.allclose(calls[1][1], calls[0][1])
            assert calls[1][1][0] == pytest.approx(math.log(float(np.mean(y))))


# ---------------------------------------------------------------------------
# Anchored model / trainer / layer invariants
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Embedding cache / news tensors / walk-forward cache isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("crash_at_replace", "committed"), [(2, False), (3, True)])
def test_text_cache_recovers_from_crash_between_commit_swaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, crash_at_replace: int, committed: bool
) -> None:
    import os

    TextEmbeddingCache(tmp_path, _UnitEncoder("cache-v1")).encode_texts_cached(["alpha headline"])
    real_replace = os.replace
    calls = 0

    def crashing_replace(src: Any, dst: Any) -> None:
        nonlocal calls
        calls += 1
        if calls == crash_at_replace:
            raise RuntimeError("simulated crash")
        real_replace(src, dst)

    cache = TextEmbeddingCache(tmp_path, _UnitEncoder("cache-v1"))
    monkeypatch.setattr(os, "replace", crashing_replace)
    with pytest.raises(RuntimeError, match="simulated crash"):
        cache.encode_texts_cached(["beta headline"])
    monkeypatch.undo()
    # Crash after staging meta (2) rolls back; crash after the parquet swap (3) rolls forward.
    reopened = TextEmbeddingCache(tmp_path, _UnitEncoder("cache-v1"))
    assert len(reopened) == (2 if committed else 1)
    assert not (tmp_path / "cache-v1" / "meta.json.pending").exists()


def test_text_cache_checksums_atomic_rollback_and_concurrent_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enc = _UnitEncoder("cache-v1", dim=4)
    cache = TextEmbeddingCache(tmp_path, enc)
    v0 = cache.encode_texts_cached(["alpha headline"])
    assert len(cache) == 1 and v0.shape == (1, 4)
    meta_path = tmp_path / "cache-v1" / "meta.json"

    # Rollback on failed flush keeps in-memory and on-disk caches unchanged.
    original_flush = cache._flush  # pyright: ignore[reportPrivateUsage]

    def boom() -> None:
        raise RuntimeError("simulated flush failure")

    monkeypatch.setattr(cache, "_flush", boom)
    with pytest.raises(RuntimeError, match="simulated flush failure"):
        cache.encode_texts_cached(["beta headline"])
    assert len(cache) == 1
    monkeypatch.setattr(cache, "_flush", original_flush)
    cache.encode_texts_cached(["beta headline"])
    assert len(cache) == 2
    assert json.loads(meta_path.read_text())["count"] == 2
    meta = json.loads(meta_path.read_text())

    # Concurrent writers merge disk entries under lock and preserve both.
    e1 = _UnitEncoder("merge-v1", dim=4)
    e2 = _UnitEncoder("merge-v1", dim=4)
    m1 = TextEmbeddingCache(tmp_path / "merge", e1)
    m2 = TextEmbeddingCache(tmp_path / "merge", e2)
    m1.encode_texts_cached(["first article headline"])
    m2.encode_texts_cached(["second article headline"])
    e3 = _UnitEncoder("merge-v1", dim=4)
    m3 = TextEmbeddingCache(tmp_path / "merge", e3)
    out = m3.encode_texts_cached(["first article headline", "second article headline"])
    assert out.shape == (2, 4) and e3.calls == 0
    assert len(m3) == 2

    # Missing meta fields / checksum tampering fail load and refuse flush overwrite.
    meta_path.write_text(json.dumps(meta))
    for key, expected in (
        ("dtype", "required field 'dtype'"),
        ("count", "required field 'count'"),
        ("embeddings_sha256", "embeddings_sha256"),
    ):
        bad = dict(meta)
        bad.pop(key)
        meta_path.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match=expected):
            TextEmbeddingCache(tmp_path, _UnitEncoder("cache-v1", dim=4))
    bad_meta = dict(meta)
    bad_meta["embeddings_sha256"] = "0" * 64
    meta_path.write_text(json.dumps(bad_meta))
    with pytest.raises(ValueError, match="checksum mismatch"):
        TextEmbeddingCache(tmp_path, _UnitEncoder("cache-v1", dim=4))
    # Live instance whose flush discovers corrupt disk state refuses overwrite and rolls back.
    meta_path.write_text(json.dumps(meta))
    stale = TextEmbeddingCache(tmp_path, _UnitEncoder("cache-v1", dim=4))
    bad_meta = dict(meta)
    bad_meta["embeddings_sha256"] = "f" * 64
    meta_path.write_text(json.dumps(bad_meta))
    with pytest.raises(ValueError, match="Refusing to overwrite corrupt embedding cache"):
        stale.encode_texts_cached(["gamma headline"])
    assert len(stale) == 2

    # Parquet without meta is rejected.
    only_pq = tmp_path / "orphan-model"
    only_pq.mkdir()
    pl.DataFrame({"text_sha256": ["0" * 64], "embedding_bytes": [b"\x00" * 16]}).write_parquet(
        only_pq / "embeddings.parquet"
    )
    with pytest.raises(ValueError, match=r"without meta\.json"):
        TextEmbeddingCache(tmp_path, _UnitEncoder("orphan-model", dim=4))


def test_text_cache_signature_canonicalization_and_key_collision(tmp_path: Path) -> None:
    enc_a = _UnitEncoder("sig-tuple", dim=4, signature={"a": (1, 2), "nested": {"b": [True, None]}})
    cache_a = TextEmbeddingCache(tmp_path, enc_a)
    cache_a.encode_texts_cached(["alpha headline"])
    enc_b = _UnitEncoder("sig-tuple", dim=4, signature={"nested": {"b": [True, None]}, "a": [1, 2]})
    cache_b = TextEmbeddingCache(tmp_path, enc_b)
    cache_b.encode_texts_cached(["alpha headline"])
    assert enc_b.calls == 0
    with pytest.raises(ValueError, match="JSON-serializable"):
        TextEmbeddingCache(tmp_path, _UnitEncoder("bad-sig", dim=4, signature={"x": float("nan")}))

    unsafe = _UnitEncoder("a/b", dim=4)
    safe_cache = TextEmbeddingCache(tmp_path, unsafe)
    safe_cache.encode_texts_cached(["alpha headline"])
    collision_id = safe_cache.cache_dir.name
    assert collision_id != "a/b"
    collider = _UnitEncoder(collision_id, dim=4)
    collider_cache = TextEmbeddingCache(tmp_path, collider)
    assert collider_cache.cache_dir != safe_cache.cache_dir
    collider_cache.encode_texts_cached(["beta headline"])
    e1 = _UnitEncoder("a/b", dim=4)
    e2 = _UnitEncoder(collision_id, dim=4)
    assert len(TextEmbeddingCache(tmp_path, e1)) == 1 and e1.calls == 0
    assert len(TextEmbeddingCache(tmp_path, e2)) == 1 and e2.calls == 0


def test_build_news_tensors_order_and_cap_validation(tmp_path: Path) -> None:
    cache = TextEmbeddingCache(tmp_path, _UnitEncoder("news-order", dim=4))
    panel = pl.DataFrame(
        {
            "news_texts": [["alpha one", "beta two"]],
            "news_dt_hours": [[1.0, 2.0]],
        }
    )
    with pytest.raises(ValueError, match="oldest->newest"):
        build_news_tensors(panel, cache)
    with pytest.raises(ValueError, match="\\[1, 64\\]"):
        build_news_tensors(
            pl.DataFrame({"news_texts": [["a"]], "news_dt_hours": [[1.0]]}),
            cache,
            max_headlines=65,
        )
    ok = pl.DataFrame(
        {
            "news_texts": [["alpha one", "beta two"]],
            "news_dt_hours": [[2.0, 1.0]],
        }
    )
    emb, dt_arr, valid = build_news_tensors(ok, cache, max_headlines=2)
    assert emb.shape == (1, 2, 4) and valid.tolist() == [[True, True]]
    assert dt_arr[0].tolist() == pytest.approx([2.0, 1.0])
    truncated, dt_trunc, valid_trunc = build_news_tensors(ok, cache, max_headlines=1)
    assert truncated.shape == (1, 1, 4) and valid_trunc.tolist() == [[True]]
    assert dt_trunc[0, 0] == pytest.approx(1.0)


def test_fit_net_fold_materializes_window_before_test_headlines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vol_eval.walk_forward as wf

    enc = _UnitEncoder("hash-ngram-4-v1-ckpt2024", dim=4)
    cache_root = tmp_path / "cache"
    cache = TextEmbeddingCache(cache_root, enc)
    encoder_cache: dict[int, tuple[TextEncoder, TextEmbeddingCache]] = {2024: (enc, cache)}
    encoder_info: dict[str, Any] = {"kind": "hash", "loaded": {}}
    panel = pl.DataFrame(
        {
            "news_texts": [
                ["window only headline"],
                [],
                ["another window headline"],
                ["third window headline"],
                ["test headline alpha", "test headline beta", "test headline gamma"],
                ["test headline delta"],
            ],
            "news_dt_hours": [
                [1.0],
                [],
                [2.0],
                [3.0],
                [2.0, 1.0, 0.5],
                [1.0],
            ],
        }
    )
    fold = FoldSpec(
        fold_id=0,
        split="dev",
        test_year=2024,
        ckpt_year=2024,
        train_idx=tuple(range(0, 2)),
        embargo_idx=(2,),
        val_idx=(3,),
        test_idx=(4, 5),
        test_dates=(dt.date(2024, 1, 4), dt.date(2024, 1, 5)),
        window_start=0,
        window_end=4,
        test_end=6,
    )
    cfg = RunConfig(
        seeds=(11,),
        max_epochs=1,
        patience=1,
        val_days=1,
        embargo_days=1,
        window_days=4,
        refit_step=2,
        min_train_days=2,
        max_headlines=2,
        text_encoder="hash",
        d_model=8,
        n_heads=2,
        n_plr_freqs=2,
        d_plr_embed=2,
        k_ensemble=2,
        dropout=0.0,
        causal_pivots=1,
    )
    state: dict[str, Any] = {}

    class FakeModel:
        def eval(self) -> None:
            return None

        def predict_variance(
            self, xs: torch.Tensor, ne: torch.Tensor, dt_t: torch.Tensor, vm: torch.Tensor
        ) -> torch.Tensor:
            del ne, dt_t, vm
            return torch.full((xs.shape[0],), 1e-4, dtype=torch.float64)

    class FakeFitted:
        def __init__(self, glm: Any) -> None:
            self.device = torch.device("cpu")
            self.glm_anchor = glm
            self.models = (FakeModel(),)
            self.diagnostics = ()

        def predict(self, x_raw: np.ndarray, ne: Any, dt_t: Any, vm: Any) -> np.ndarray:
            del ne, dt_t, vm
            return np.full((x_raw.shape[0],), 1e-4, dtype=np.float64)

    def fake_fit(x: np.ndarray, emb: np.ndarray, *_args: Any, **kwargs: Any) -> FakeFitted:
        del kwargs
        from vol_models.exact_glm import ConvexQlikeSpec

        state["cache_len_at_fit"] = len(cache)
        state["encoded_at_fit"] = [list(batch) for batch in enc.encoded]
        state["window_L"] = emb.shape[1]
        return FakeFitted(ConvexQlikeSpec("inner").fit(x, np.full(x.shape[0], 1e-4)))

    monkeypatch.setattr(wf, "fit_embargoed_multiseed_fold", fake_fit)
    x_mkt = np.random.default_rng(0).normal(size=(6, 4))
    y_all = np.full(6, 1e-4)
    result = fit_net_fold(
        fold=fold,
        eligible=panel,
        y_all=y_all,
        x_mkt=x_mkt,
        cfg=cfg,
        device=torch.device("cpu"),
        cache_root=cache_root,
        encoder_cache=encoder_cache,
        encoder_info=encoder_info,
    )
    assert result.pred.shape == (2,) and np.allclose(result.pred, 1e-4)
    assert state["window_L"] == 1  # test row's 3 headlines did not change training L
    at_fit_texts = [t for batch in state["encoded_at_fit"] for t in batch]
    assert "window only headline" in at_fit_texts
    assert not any(t.startswith("test headline") for t in at_fit_texts)
    assert "test headline beta" in enc.encoded[-1]
    # Only window rows (0..3) were needed for window cache; row 4/5 texts arrive later.
    assert state["cache_len_at_fit"] == len(at_fit_texts)
    # Resolve load_encoder path check with preloaded cache (no-op).
    enc2, cache2 = load_encoder_for_year(
        ckpt_year=2024,
        test_year=2024,
        cfg=cfg,
        device=torch.device("cpu"),
        cache_root=cache_root,
        encoder_cache=encoder_cache,
        encoder_info=encoder_info,
    )
    assert enc2 is enc and cache2 is cache


# ---------------------------------------------------------------------------
# Data QA / adapters / provider / causal gate / memory
# ---------------------------------------------------------------------------


def test_load_encoder_retains_cache_provenance_for_evicted_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vol_eval.walk_forward as wf

    class _CkptEncoder(_UnitEncoder):
        def __init__(self, ckpt_year: int) -> None:
            super().__init__(f"hash-ngram-4-v1-ckpt{ckpt_year}", dim=4)
            self.ckpt_year = ckpt_year

    def fake_make(
        kind: str, *, test_year: int, device: torch.device, **kwargs: Any
    ) -> _CkptEncoder:
        del kind, device, kwargs
        return _CkptEncoder(min(test_year - 1, 2024))

    monkeypatch.setattr(wf, "make_text_encoder", fake_make)
    cfg = RunConfig(text_encoder="hash")
    encoder_info: dict[str, Any] = {"kind": "hash", "loaded": {}}
    encoder_cache: dict[int, tuple[TextEncoder, TextEmbeddingCache]] = {}
    _e1, c1 = wf.load_encoder_for_year(
        ckpt_year=2023,
        test_year=2024,
        cfg=cfg,
        device=torch.device("cpu"),
        cache_root=tmp_path,
        encoder_cache=encoder_cache,
        encoder_info=encoder_info,
    )
    e2, c2 = wf.load_encoder_for_year(
        ckpt_year=2024,
        test_year=2025,
        cfg=cfg,
        device=torch.device("cpu"),
        cache_root=tmp_path,
        encoder_cache=encoder_cache,
        encoder_info=encoder_info,
    )
    assert list(encoder_cache) == [2024]
    assert e2.model_id == "hash-ngram-4-v1-ckpt2024"
    wf._attach_cache_relative_dirs(  # pyright: ignore[reportPrivateUsage]
        tmp_path, encoder_cache, encoder_info
    )
    assert "_cache_dirs" not in encoder_info
    loaded = encoder_info["loaded"]
    assert loaded[c1.cache_dir.name]["cache_relative_dir"] == c1.cache_dir.name
    assert loaded[c2.cache_dir.name]["cache_relative_dir"] == c2.cache_dir.name


def test_calendar_first_session_gap_uses_prior_xnys_session() -> None:
    # 2024-01-16 is the Tuesday after MLK Monday 2024-01-15; prior session is Jan 12.
    sessions = session_schedule(dt.date(2024, 1, 16), dt.date(2024, 1, 17))
    assert sessions[0].session_date == dt.date(2024, 1, 16)
    assert sessions[0].prev_session_date == dt.date(2024, 1, 12)
    assert sessions[0].gap_days == 4


def test_adapter_bar_symbol_volume_edges_and_provider_metadata() -> None:
    t0 = dt.datetime(2024, 1, 2, 14, 30, tzinfo=dt.UTC)
    row: dict[str, Any] = {
        "symbol": "VTI",
        "timestamp": t0,
        "open": 100.0,
        "high": 101.0,
        "low": 99.5,
        "close": 100.5,
        "volume": 100.6,
    }
    ok = parse_bar_rows([row], "VTI")
    assert isinstance(ok, Ok) and ok.value["volume"][0] == 101
    no_sym = {k: v for k, v in row.items() if k != "symbol"}
    ok_none = parse_bar_rows([{**no_sym, "symbol": None}], "VTI")
    assert isinstance(ok_none, Ok) and ok_none.value["entity_id"][0] == "VTI"
    mism = parse_bar_rows([{**row, "symbol": "QQQ"}], "VTI")
    assert isinstance(mism, Err) and "mismatch" in mism.error.message
    bad_arg = parse_bar_rows([row], cast("Any", None))
    assert isinstance(bad_arg, Err)
    for bad_symbol in ("", "   ", 123):
        err = parse_bar_rows([{**row, "symbol": bad_symbol}], "VTI")
        assert isinstance(err, Err)
    for bad_vol in (-1.0, 1e30, -1e30, True, "nan"):
        err_vol = parse_bar_rows([{**row, "volume": bad_vol}], "VTI")
        assert isinstance(err_vol, Err), bad_vol


def test_provider_effective_end_clamp_and_news_sorting(tmp_path: Path) -> None:
    from vol_data.providers import AlpacaCboeDataProvider

    now = dt.datetime(2024, 2, 1, 12, 0, tzinfo=dt.UTC)

    class FakeBars:
        safety_lag_minutes = 20.0

        def fetch_bars(self, start: dt.datetime, end: dt.datetime, symbol: str = "VTI") -> Any:
            del start, end
            ts = dt.datetime(2024, 1, 2, 14, 30, tzinfo=dt.UTC)
            return Ok(
                pl.DataFrame(
                    {
                        "entity_id": [symbol],
                        "ts_utc": [ts],
                        "session_date": [dt.date(2024, 1, 2)],
                        "open": [100.0],
                        "high": [101.0],
                        "low": [99.0],
                        "close": [100.5],
                        "volume": [1000],
                    }
                )
            )

    class FakeNews:
        def earliest_available(self, start: dt.datetime, end: dt.datetime) -> Any:
            del end
            return Ok(start)

        def fetch_news(self, start: dt.datetime, end: dt.datetime) -> Any:
            del start, end
            early = dt.datetime(2024, 1, 2, 12, 0, tzinfo=dt.UTC)
            late = dt.datetime(2024, 1, 2, 13, 0, tzinfo=dt.UTC)
            frame_late = pl.DataFrame(
                {
                    "article_id": ["a", "dup"],
                    "created_at_utc": [late, late],
                    "source": ["s", "late"],
                    "headline": ["late headline", "late dup headline"],
                    "summary": [None, None],
                },
                schema={
                    "article_id": pl.String,
                    "created_at_utc": pl.Datetime("ns", "UTC"),
                    "source": pl.String,
                    "headline": pl.String,
                    "summary": pl.String,
                },
            )
            frame_early = pl.DataFrame(
                {
                    "article_id": ["dup", "b"],
                    "created_at_utc": [early, early],
                    "source": ["early", "s"],
                    "headline": ["early dup headline", "early headline"],
                    "summary": [None, None],
                },
                schema=frame_late.schema,
            )
            return Ok(pl.concat([frame_late, frame_early], how="vertical"))

    class FakeCboe:
        def fetch_raw(self) -> Any:
            raw = {
                key: (
                    b"DATE,CLOSE\n01/02/2024,15.0\n"
                    if key in ("VIX", "VIX3M")
                    else f"DATE,{key}\n01/02/2024,120.0\n".encode()
                )
                for key in ("VIX", "VIX3M", "VVIX", "SKEW")
            }
            return Ok(raw)

    provider = AlpacaCboeDataProvider(
        credentials=cast("Any", object()),
        bars_adapter=cast("Any", FakeBars()),
        news_adapter=cast("Any", FakeNews()),
        volatility_adapter=cast("Any", FakeCboe()),
        clock=lambda: now,
    )
    res = provider.fetch(IngestRequest("VTI", dt.date(2024, 1, 2), dt.date(2024, 2, 10)))
    assert isinstance(res, Ok)
    snap = res.value
    assert snap.source_meta["effective_end_utc"] == "2024-02-01T11:40:00+00:00"
    news = snap.news
    assert news.get_column("created_at_utc").is_sorted()
    dup = news.filter(pl.col("article_id") == "dup")
    assert dup.height == 1 and dup["headline"][0] == "early dup headline"


def test_news_midnight_subsecond_retained_and_cboe_invalid_fraction() -> None:
    _ds, _bars, _news, cboe, sessions, _sf = clean_synthetic("2024-01-02", "2024-01-17", seed=7)
    ts = pl.Series(
        [
            dt.datetime(2024, 1, 2, 0, 0, 0, 123456, tzinfo=UTC),
            dt.datetime(2024, 1, 3, 0, 0, 0, tzinfo=UTC),
        ],
        dtype=pl.Datetime("ns", "UTC"),
    )
    news_raw = pl.DataFrame(
        {
            "article_id": ["keep-subsecond", "drop-exact-midnight"],
            "created_at_utc": ts,
            "source": ["s", "s"],
            "headline": ["Subsecond midnight headline", "Exact midnight headline"],
            "summary": [None, None],
        },
        schema={
            "article_id": pl.String,
            "created_at_utc": pl.Datetime("ns", "UTC"),
            "source": pl.String,
            "headline": pl.String,
            "summary": pl.String,
        },
    )
    clean, rep = audit_news(news_raw, sessions)
    assert clean.height == 1 and clean["article_id"][0] == "keep-subsecond"
    codes = {i.code: i for i in rep.issues}
    assert "midnight_truncated_timestamps_dropped" in codes
    assert codes["midnight_truncated_timestamps_dropped"].count == 1

    # >20% schema-invalid CBOE rows is blocking, matching bars/news QA.
    bad_cboe = cboe.head(10).with_columns(
        pl.when(pl.int_range(pl.len()) < 4)
        .then(-1.0)
        .otherwise(pl.col("vix_close"))
        .alias("vix_close")
    )
    clean_c, rep_c = audit_cboe(bad_cboe, sessions)
    assert clean_c.height == 6 and rep_c.has_errors
    assert any(
        i.code == "excessive_schema_invalid_cboe" and i.severity == "error" for i in rep_c.issues
    )


def test_bns_bv_zero_ndm_edge_semantics_and_short_entropy() -> None:
    with pytest.raises(ValueError, match="equal-length 1-D"):
        intraday_bns(np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0]))
    isolated = np.array([0.0, 0.0, 0.01, 0.0, 0.0])
    dec = bns_decompose(isolated)
    assert dec.bv == 0.0 and dec.continuous == dec.rv and dec.jump == 0.0 and dec.z_stat == 0.0
    zero = bns_decompose(np.zeros(5))
    assert zero.rv == 0.0 and zero.continuous == 0.0 and zero.jump == 0.0

    ndm = NormalizedDecayMonoid()
    zero_dt = ndm.from_regular_obs(1.0, half_life_days=5.0, dt_days=0.0)
    assert zero_dt.a == 1.0 and zero_dt.w1 == 1.0 and zero_dt.w2 == 1.0 and zero_dt.mean == 1.0
    huge_dt = ndm.from_regular_obs(2.0, half_life_days=1.0, dt_days=1e9)
    assert huge_dt.a > 0.0 and huge_dt.w1 == pytest.approx(1.0)
    combined = ndm.combine(ndm.empty, huge_dt)
    assert combined.a > 0.0 and math.isfinite(combined.mean)
    with pytest.raises(ValueError, match="non-negative"):
        ndm.combine(
            NormDecayElem(a=1.0, num=0.0, w1=-1.0, w2=0.0),
            huge_dt,
        )
    with pytest.raises(ValueError):
        ndm.from_regular_obs(1.0, half_life_days=5.0, dt_days=-1.0)


def test_update_memory_kernels_is_atomic_on_invalid_state() -> None:
    state = make_memory_state()
    state.c_f = NormDecayElem(1.0, 1.0, 1.0, 1.0)
    state.c_s = NormDecayElem(0.0, 0.0, 0.0, 0.0)
    before_c_f = state.c_f
    bns = BnsDecomposition(rv=1.0, bv=1.0, tq=1.0, z_stat=0.0, continuous=1.0, jump=0.0)
    with pytest.raises(ValueError, match="positive"):
        update_memory_kernels(state, bns, 0.01, PanelConfig())
    assert state.c_f == before_c_f
    assert state.memory_days == 0


def test_ingest_provider_exception_corrupt_manifest_and_causal_gate(
    tmp_path: Path,
) -> None:
    class BoomProvider:
        name = "boom"

        def fetch(self, request: IngestRequest) -> Any:
            del request
            raise RuntimeError("provider exploded")

    res = ingest_dataset(
        tmp_path / "lake",
        BoomProvider(),
        IngestRequest("VTI", dt.date(2024, 1, 2), dt.date(2024, 1, 10)),
    )
    assert isinstance(res, Err) and "provider exploded" in res.error.message

    manifest = tmp_path / "sha.json"
    manifest.write_text("{corrupt json")
    with pytest.raises(ValueError, match="Cannot read SHA-256 manifest"):
        update_sha256_manifest(manifest, {"x": "0" * 64})

    _ds, bars, news, cboe, sessions, sf = clean_synthetic("2024-01-02", "2024-03-28", seed=7)
    clean_bars, _, _ = audit_bars(bars, sessions)
    clean_news, _ = audit_news(news, sessions)
    clean_cboe, _ = audit_cboe(cboe, sessions)
    pivots = [dt.date(2024, 2, 1)]
    report = assert_causal_prefix_invariance(
        clean_bars,
        clean_news,
        clean_cboe,
        sf,
        pivots=pivots,
        builder_kwargs={"max_headlines": 2},
        raise_on_fail=False,
    )
    assert report["passed"] is True
    assert report["builder_kwargs"]["max_headlines"] == 2
    with pytest.raises(ValueError, match="max_headlines"):
        assert_causal_prefix_invariance(
            clean_bars,
            clean_news,
            clean_cboe,
            sf,
            pivots=pivots,
            builder_kwargs={"max_headlines": 0},
        )

    def extra_builder(*args: Any, **kwargs: Any) -> pl.DataFrame:
        return build_volatility_panel(*args, **kwargs).with_columns(
            pl.lit(1.0).alias("unclassified_extra")
        )

    extra_report = assert_causal_prefix_invariance(
        clean_bars,
        clean_news,
        clean_cboe,
        sf,
        pivots=pivots,
        builder=extra_builder,
        raise_on_fail=False,
    )
    assert extra_report["passed"] is False
    assert "unclassified_extra" in extra_report["unclassified_columns"]

    fixed = build_volatility_panel(clean_bars, clean_news, clean_cboe, sf)
    vacuous_report = assert_causal_prefix_invariance(
        clean_bars,
        clean_news,
        clean_cboe,
        sf,
        pivots=pivots,
        builder=lambda *_args, **_kwargs: fixed,
        raise_on_fail=False,
    )
    assert vacuous_report["passed"] is False
    mismatches = vacuous_report["pivots"][0]["mismatches"]
    assert any(m.get("column") == "__future_perturbation__" for m in mismatches)


def test_audit_fold_seed_counts_and_missing_structure_are_errors() -> None:
    # Minimal complete OOF/eval fixture reused to probe strict fold_seed_counts audit.
    oof = pl.DataFrame(
        {
            "split": ["dev", "dev"],
            "fold_id": [0, 0],
            "session_date": [dt.date(2024, 1, 2), dt.date(2024, 1, 3)],
            "test_year": [2024, 2024],
            "ckpt_year": [2023, 2023],
            "y_rv": [1e-4, 2e-4],
            "vix_lag1": [15.0, 17.0],
            "vix3m_lag1": [16.0, 18.0],
            "z_f": [0.1, -0.2],
            "has_news": [1.0, 0.0],
            "n_news_bucket": [1, 0],
            "pred_anchor": [1.1e-4, 2.1e-4],
            "pred_net": [1.15e-4, 2.15e-4],
            "net_seed_11": [1.1e-4, 2.1e-4],
            "net_seed_22": [1.2e-4, 2.2e-4],
        }
    )
    models = ["anchor", "net"]
    cal: dict[str, Any] = {"anomalies": [], "mean_ratio_y_over_h": 1.0}
    dm = {
        "net_vs_anchor": {
            "ok": True,
            "mean_loss_diff": 0.0,
            "p_value": 1.0,
            "stat": 0.0,
            "horizon": 1,
            "n": 2,
        }
    }

    def _eval() -> dict[str, Any]:
        return {
            "ok": True,
            "n": 2,
            "date_min": "2024-01-02",
            "date_max": "2024-01-03",
            "models": list(models),
            "qlike": {
                m: float(
                    np.mean(
                        patton_qlike(
                            oof["y_rv"].to_numpy(),
                            oof[f"pred_{m}"].to_numpy(),
                        )
                    )
                )
                for m in models
            },
            "calibration": {m: dict(cal) for m in models},
            "dm_hln": dm,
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
                "included": list(models),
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

    records = [
        {
            "fold_id": 0,
            "split": "dev",
            "test_years": ["2024-01-02", "2024-01-03"],
            "train_news_fraction": 0.5,
            "val_news_fraction": 0.5,
            "test_news_fraction": 0.5,
        }
    ]
    verdict = {"verdict": "KEEP_ANCHOR"}
    training_missing: dict[str, Any] = {
        "passed": True,
        "issues": [],
        "summary": {"n_seed_runs": 2},
    }
    res = audit_oof_post_model(
        oof,
        _eval(),
        cast("Any", {"ok": False}),
        training_missing,
        verdict,
        expected_seeds=(11, 22),
        fold_records=records,
    )
    assert any(
        i["code"] == "training_fold_seed_counts_missing" and i["severity"] == "error"
        for i in res["issues"]
    )
    # Verdict payload inconsistent with promoted condition produces an error.
    promoted_dev = _eval()
    promoted_dev["conditions"] = {"net": True, "keep_anchor": False}
    promoted_lock = _eval()
    promoted_lock["conditions"] = {"net": True, "keep_anchor": False}
    res_v = audit_oof_post_model(
        oof,
        promoted_dev,
        promoted_lock,
        {
            "passed": True,
            "issues": [],
            "summary": {"n_seed_runs": 2, "fold_seed_counts": {"0": 2}},
        },
        {"verdict": "KEEP_ANCHOR"},
        expected_seeds=(11, 22),
        fold_records=records,
    )
    assert any(
        i["code"] == "verdict_inconsistent_with_conditions" and i["severity"] == "error"
        for i in res_v["issues"]
    )
