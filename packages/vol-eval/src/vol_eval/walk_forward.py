"""Rolling walk-forward training: final cross-attention model, internal GLM anchor and OOF."""

from __future__ import annotations

import gc
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import polars as pl
import torch
from vol_data.lake import default_gold_layout
from vol_models.neural.anchored import NeuralVolConfig
from vol_models.neural.text_backbone import make_text_encoder
from vol_models.neural.text_config import (
    TextEncoder,
    chrono_model_id,
    hash_encoder_model_id,
)
from vol_models.neural.training import FittedAnchoredEnsembleFold, fit_embargoed_multiseed_fold
from vol_models.news_tensors import build_news_tensors
from vol_models.text_cache import TextEmbeddingCache

from vol_eval.config import PipelineError, RunConfig
from vol_eval.folds import analysis_eligible_panel, build_rolling_folds
from vol_eval.walk_forward_oof import (
    feature_matrix,
    fold_record,
    oof_rows_for_fold,
    oof_schema,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from vol_models.neural.rocm_runtime import AcceleratorContext

    from vol_eval.folds import FoldSpec


@dataclass
class WalkForwardResult:
    oof: pl.DataFrame
    fold_records: list[dict[str, Any]]
    seed_diagnostics: list[dict[str, Any]]
    fold_reports: dict[str, Any]
    encoder_info: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class M3FoldResult:
    anchor_pred: np.ndarray
    pred: np.ndarray
    seed_pred_cols: dict[int, np.ndarray]
    seed_diags: list[dict[str, Any]]


def load_encoder_for_year(
    *,
    ckpt_year: int,
    test_year: int,
    cfg: RunConfig,
    device: torch.device,
    cache_root: Path,
    encoder_cache: dict[int, tuple[TextEncoder, TextEmbeddingCache]],
    encoder_info: dict[str, Any],
) -> tuple[TextEncoder, TextEmbeddingCache]:
    cache_enc = encoder_cache.get(ckpt_year)
    if cache_enc is not None:
        return cache_enc
    if encoder_cache:
        encoder_cache.clear()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    enc = make_text_encoder(
        cfg.text_encoder,
        test_year=test_year,
        device=device,
        max_length=cfg.encoder_max_length,
        batch_size=cfg.encoder_batch_size,
        verify_rocm_parity=cfg.verify_rocm_parity,
    )
    if cfg.text_encoder == "chrono":
        loaded_ckpt = getattr(enc, "ckpt_year", None)
        expected_id = chrono_model_id(ckpt_year)
        if loaded_ckpt != ckpt_year:
            raise AssertionError(
                f"ChronoBERT checkpoint year mismatch: {loaded_ckpt} != {ckpt_year}"
            )
        if enc.model_id != expected_id:
            raise AssertionError(
                f"ChronoBERT model_id mismatch: {enc.model_id!r} != {expected_id!r}"
            )
    else:
        expected_hash_id = hash_encoder_model_id(enc.embedding_dim, ckpt_year)
        if enc.model_id != expected_hash_id:
            raise AssertionError(
                f"Hash encoder checkpoint mismatch: {enc.model_id!r} != {expected_hash_id!r}"
            )
    cache = TextEmbeddingCache(cache_root, enc)
    cache_dirs = encoder_info.get("_cache_dirs")
    if not isinstance(cache_dirs, dict):
        cache_dirs = {}
        encoder_info["_cache_dirs"] = cache_dirs
    cache_dirs[enc.model_id] = cache.cache_dir
    encoder_cache[ckpt_year] = (enc, cache)
    encoder_info["loaded"][enc.model_id] = {
        "embedding_dim": enc.embedding_dim,
        "ckpt_year": ckpt_year,
        "attn_implementation_used": getattr(enc, "attn_implementation_used", None),
        "dtype_used": str(getattr(enc, "dtype_used", None)),
        "parity_cosine": getattr(enc, "parity_cosine", None),
        "cache_signature": getattr(enc, "cache_signature", None),
        "cache_dir_name": cache.cache_dir.name,
    }
    return (enc, cache)


def neural_config(cfg: RunConfig, d_text_in: int) -> NeuralVolConfig:
    return NeuralVolConfig(
        n_market_features=len(feature_matrix_columns("M0")),
        d_text_in=d_text_in,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_plr_freqs=cfg.n_plr_freqs,
        d_plr_embed=cfg.d_plr_embed,
        k_ensemble=cfg.k_ensemble,
        dropout=cfg.dropout,
        eta_half_width=cfg.eta_half_width,
    )


def feature_matrix_columns(model_id: str) -> tuple[str, ...]:
    from vol_features.panel_schema import feature_columns

    return feature_columns(model_id)


def per_seed_predictions(
    fitted_net: FittedAnchoredEnsembleFold,
    cfg: RunConfig,
    *,
    xs_te: np.ndarray,
    emb_te: np.ndarray,
    dt_te: np.ndarray,
    valid_te: np.ndarray,
) -> dict[int, np.ndarray]:
    device = fitted_net.device
    xs = torch.as_tensor(xs_te, dtype=torch.float32, device=device)
    ne = torch.as_tensor(emb_te, dtype=torch.float32, device=device)
    dt = torch.as_tensor(dt_te, dtype=torch.float32, device=device)
    vm = torch.as_tensor(valid_te, dtype=torch.bool, device=device)
    out: dict[int, np.ndarray] = {}
    with torch.inference_mode():
        for seed, model_obj in zip(cfg.seeds, fitted_net.models, strict=True):
            model_obj.eval()
            ps = model_obj.predict_variance(xs, ne, dt, vm).cpu().numpy().astype(np.float64)
            out[seed] = ps
    return out


def _fit_m3_window(
    *,
    fold: FoldSpec,
    eligible: pl.DataFrame,
    y_all: np.ndarray,
    x_mkt: np.ndarray,
    cfg: RunConfig,
    enc: TextEncoder,
    cache: TextEmbeddingCache,
    device: torch.device,
) -> FittedAnchoredEnsembleFold:
    window_size = fold.window_end - fold.window_start
    window_panel = eligible.slice(fold.window_start, window_size)
    if window_panel.height != window_size:
        raise AssertionError("News tensor slice length mismatch with rolling window")
    emb_win, dt_win, valid_win = build_news_tensors(
        window_panel, cache, max_headlines=cfg.max_headlines
    )
    ncfg = neural_config(cfg, enc.embedding_dim)
    fitted_net: FittedAnchoredEnsembleFold = fit_embargoed_multiseed_fold(
        x_mkt[fold.window_start : fold.window_end],
        emb_win,
        dt_win,
        valid_win,
        y_all[fold.window_start : fold.window_end],
        ncfg,
        seeds=cfg.seeds,
        embargo_days=cfg.embargo_days,
        val_days=cfg.val_days,
        max_epochs=cfg.max_epochs,
        patience=cfg.patience,
        device=device,
        min_train_days=cfg.min_train_days,
        lr_neural=cfg.lr_neural,
        lr_anchor=cfg.lr_anchor,
        weight_decay=cfg.weight_decay,
        anchor_weight_decay=cfg.anchor_weight_decay,
        grad_clip=cfg.grad_clip,
        glm_l2_penalty=cfg.glm_l2,
        winsor_q=cfg.winsor_q,
    )
    del emb_win, dt_win, valid_win
    return fitted_net


def _predict_m3_test(
    *,
    fold: FoldSpec,
    eligible: pl.DataFrame,
    x_mkt: np.ndarray,
    fitted_net: FittedAnchoredEnsembleFold,
    cfg: RunConfig,
    cache: TextEmbeddingCache,
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    test_slice = np.asarray(fold.test_idx, dtype=np.int64)
    if not np.array_equal(
        test_slice, np.arange(int(test_slice[0]), int(test_slice[0]) + test_slice.size)
    ):
        raise AssertionError("fold test_idx must be contiguous for M3 slice materialization")
    test_panel = eligible.slice(int(test_slice[0]), test_slice.size)
    emb_te, dt_te, valid_te = build_news_tensors(test_panel, cache, max_headlines=cfg.max_headlines)
    if emb_te.shape[0] != test_slice.size:
        raise AssertionError("Test news tensor slice length mismatch")
    p3 = fitted_net.predict(x_mkt[test_slice], emb_te, dt_te, valid_te)
    if not (np.all(np.isfinite(p3)) and np.all(p3 > 0)):
        raise RuntimeError(f"Non-finite/non-positive M3 prediction in fold {fold.fold_id}")
    anchor_pred = fitted_net.glm_anchor.predict(x_mkt[test_slice])
    if not (np.all(np.isfinite(anchor_pred)) and np.all(anchor_pred > 0)):
        raise RuntimeError(f"Non-finite/non-positive anchor prediction in fold {fold.fold_id}")
    xs_te = fitted_net.glm_anchor.standardizer.transform(x_mkt[test_slice])
    seed_pred_cols = per_seed_predictions(
        fitted_net,
        cfg,
        xs_te=xs_te,
        emb_te=emb_te,
        dt_te=dt_te,
        valid_te=valid_te,
    )
    del emb_te, dt_te, valid_te
    return (anchor_pred, p3, seed_pred_cols)


def _m3_seed_diagnostics(
    fitted_net: FittedAnchoredEnsembleFold, fold: FoldSpec
) -> list[dict[str, Any]]:
    seed_diags: list[dict[str, Any]] = []
    for d in fitted_net.diagnostics:
        rec = d.to_dict()
        rec.update(
            {
                "fold_id": fold.fold_id,
                "split": fold.split,
                "test_year": fold.test_year,
                "ckpt_year": fold.ckpt_year,
                "window_start": fold.window_start,
            }
        )
        seed_diags.append(rec)
    return seed_diags


def fit_m3_fold(
    *,
    fold: FoldSpec,
    eligible: pl.DataFrame,
    y_all: np.ndarray,
    x_mkt: np.ndarray,
    cfg: RunConfig,
    device: torch.device,
    cache_root: Path,
    encoder_cache: dict[int, tuple[TextEncoder, TextEmbeddingCache]],
    encoder_info: dict[str, Any],
) -> M3FoldResult:
    enc, cache = load_encoder_for_year(
        ckpt_year=fold.ckpt_year,
        test_year=fold.test_year,
        cfg=cfg,
        device=device,
        cache_root=cache_root,
        encoder_cache=encoder_cache,
        encoder_info=encoder_info,
    )
    fitted_net = _fit_m3_window(
        fold=fold,
        eligible=eligible,
        y_all=y_all,
        x_mkt=x_mkt,
        cfg=cfg,
        enc=enc,
        cache=cache,
        device=device,
    )
    anchor_pred, p3, seed_pred_cols = _predict_m3_test(
        fold=fold,
        eligible=eligible,
        x_mkt=x_mkt,
        fitted_net=fitted_net,
        cfg=cfg,
        cache=cache,
    )
    seed_diags = _m3_seed_diagnostics(fitted_net, fold)
    del fitted_net
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return M3FoldResult(
        anchor_pred=anchor_pred, pred=p3, seed_pred_cols=seed_pred_cols, seed_diags=seed_diags
    )


def _predict_fold(
    *,
    fold: FoldSpec,
    eligible: pl.DataFrame,
    y_all: np.ndarray,
    x_mkt: np.ndarray,
    cfg: RunConfig,
    device: torch.device,
    cache_root: Path,
    encoder_cache: dict[int, tuple[TextEncoder, TextEmbeddingCache]],
    encoder_info: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[int, np.ndarray], list[dict[str, Any]]]:
    m3_res = fit_m3_fold(
        fold=fold,
        eligible=eligible,
        y_all=y_all,
        x_mkt=x_mkt,
        cfg=cfg,
        device=device,
        cache_root=cache_root,
        encoder_cache=encoder_cache,
        encoder_info=encoder_info,
    )
    return (
        {"M0": m3_res.anchor_pred, "M3": m3_res.pred},
        m3_res.seed_pred_cols,
        m3_res.seed_diags,
    )


def _rolling_fold_plan(
    dates: list[Any], cfg: RunConfig
) -> tuple[list[FoldSpec], dict[str, Any], dict[str, Any]]:
    dev_folds, dev_meta = build_rolling_folds(
        dates, cfg, split="dev", start_date=cfg.dev_start, end_date=cfg.dev_end, starting_fold_id=0
    )
    lock_folds, lock_meta = build_rolling_folds(
        dates,
        cfg,
        split="lockbox",
        start_date=cfg.lockbox_start,
        end_date=cfg.lockbox_end,
        starting_fold_id=len(dev_folds),
    )
    all_folds = dev_folds + lock_folds
    if not all_folds:
        raise PipelineError(
            f"No rolling folds could be formed (eligible={len(dates)},"
            f" window={cfg.window_days}, dev={cfg.dev_start}..{cfg.dev_end},"
            f" lockbox={cfg.lockbox_start}..{cfg.lockbox_end}). "
            f"Data coverage is insufficient for W-day "
            f"rolling windows; extend history or reduce "
            f"window."
        )
    return (all_folds, dev_meta, lock_meta)


def _attach_cache_relative_dirs(
    root: Path,
    encoder_cache: Mapping[int, tuple[TextEncoder, TextEmbeddingCache]],
    encoder_info: dict[str, Any],
) -> None:
    loaded_obj: object = encoder_info.get("loaded")
    if not isinstance(loaded_obj, dict):
        encoder_info.pop("_cache_dirs", None)
        return
    loaded = cast("dict[str, Any]", loaded_obj)
    raw_cache_dirs: object = encoder_info.pop("_cache_dirs", None)
    cache_dirs: dict[str, Path] = {}
    if isinstance(raw_cache_dirs, dict):
        for k, v in cast("dict[object, object]", raw_cache_dirs).items():
            if isinstance(v, Path):
                cache_dirs[str(k)] = v
    for enc, cache in encoder_cache.values():
        cache_dirs.setdefault(enc.model_id, cache.cache_dir)
    for model_id, entry_obj in loaded.items():
        cache_dir = cache_dirs.get(model_id)
        if not isinstance(entry_obj, dict) or cache_dir is None:
            continue
        entry = cast("dict[str, Any]", entry_obj)
        try:
            entry["cache_relative_dir"] = str(cache_dir.relative_to(root))
        except ValueError:
            entry["cache_relative_dir"] = cache_dir.name


def run_rolling_walk_forward(
    panel: pl.DataFrame, cfg: RunConfig, *, accel: AcceleratorContext, root: Path
) -> WalkForwardResult:
    cfg.validate()
    eligible = analysis_eligible_panel(panel, data_start=cfg.data_start)
    if eligible.height == 0:
        raise PipelineError(
            f"No model_eligible rows on/after data_start={cfg.data_start} in gold panel"
        )
    dates = eligible.get_column("session_date").to_list()
    all_folds, dev_meta, lock_meta = _rolling_fold_plan(dates, cfg)
    y_all = eligible.get_column("y_rv").to_numpy().astype(np.float64)
    x_mkt = feature_matrix(eligible, "M0")
    cache_root = default_gold_layout(cfg.entity_id).paths(root)["cache_dir"]
    encoder_cache: dict[int, tuple[TextEncoder, TextEmbeddingCache]] = {}
    encoder_info: dict[str, Any] = {"kind": cfg.text_encoder, "loaded": {}}
    oof_rows: list[dict[str, Any]] = []
    fold_records: list[dict[str, Any]] = []
    seed_diags: list[dict[str, Any]] = []
    device = accel.device
    for fold in all_folds:
        te = np.asarray(fold.test_idx, dtype=np.int64)
        y_te = y_all[te]
        preds, seed_pred_cols, fold_seed_diags = _predict_fold(
            fold=fold,
            eligible=eligible,
            y_all=y_all,
            x_mkt=x_mkt,
            cfg=cfg,
            device=device,
            cache_root=cache_root,
            encoder_cache=encoder_cache,
            encoder_info=encoder_info,
        )
        seed_diags.extend(fold_seed_diags)
        oof_rows.extend(
            oof_rows_for_fold(
                fold=fold,
                eligible=eligible,
                y_te=y_te,
                preds=preds,
                seed_pred_cols=seed_pred_cols,
            )
        )
        fold_records.append(fold_record(fold, cfg=cfg, eligible=eligible))
    oof = pl.DataFrame(oof_rows, schema=oof_schema(tuple(cfg.seeds))).sort(
        ["split", "session_date"]
    )
    _attach_cache_relative_dirs(root, encoder_cache, encoder_info)
    fold_reports = {
        "dev": dev_meta,
        "lockbox": lock_meta,
        "total_folds": len(all_folds),
        "total_test_rows": oof.height,
    }
    return WalkForwardResult(
        oof=oof,
        fold_records=fold_records,
        seed_diagnostics=seed_diags,
        fold_reports=fold_reports,
        encoder_info=encoder_info,
    )
