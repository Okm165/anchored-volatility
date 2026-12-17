"""Walk-forward prediction and OOF row/schema assembly helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from vol_features.panel_schema import MARKET_FEATURES

if TYPE_CHECKING:
    from collections.abc import Mapping

    from vol_eval.config import RunConfig
    from vol_eval.folds import FoldSpec


def feature_matrix(panel: pl.DataFrame) -> np.ndarray:
    """Return the float64 ``MARKET_FEATURES`` design matrix, rejecting non-finite values."""
    arr = panel.select(list(MARKET_FEATURES)).to_numpy().astype(np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite market features in design matrix")
    return arr


def oof_rows_for_fold(
    *,
    fold: FoldSpec,
    eligible: pl.DataFrame,
    y_te: np.ndarray,
    preds: Mapping[str, np.ndarray],
    seed_pred_cols: Mapping[int, np.ndarray],
) -> list[dict[str, Any]]:
    test_dates = fold.test_dates
    te_len = len(fold.test_idx)
    vix_cols = (
        eligible.slice(fold.window_end, te_len)
        .select(["vix_lag1", "vix3m_lag1", "z_f", "has_news", "n_news_bucket"])
        .to_dicts()
    )
    rows: list[dict[str, Any]] = []
    for local_i, _gi in enumerate(fold.test_idx):
        row: dict[str, Any] = {
            "split": fold.split,
            "fold_id": fold.fold_id,
            "session_date": test_dates[local_i],
            "test_year": fold.test_year,
            "ckpt_year": fold.ckpt_year,
            "y_rv": float(y_te[local_i]),
            "vix_lag1": float(vix_cols[local_i]["vix_lag1"]),
            "vix3m_lag1": float(vix_cols[local_i]["vix3m_lag1"]),
            "z_f": float(vix_cols[local_i]["z_f"]),
            "has_news": float(vix_cols[local_i]["has_news"]),
            "n_news_bucket": int(vix_cols[local_i]["n_news_bucket"]),
            "pred_anchor": float(preds["anchor"][local_i]),
            "pred_net": float(preds["net"][local_i]),
        }
        for seed, ps in seed_pred_cols.items():
            row[f"net_seed_{seed}"] = float(ps[local_i])
        rows.append(row)
    return rows


def fold_record(
    fold: FoldSpec, *, cfg: RunConfig, eligible: pl.DataFrame | None = None
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "fold_id": fold.fold_id,
        "split": fold.split,
        "test_year": fold.test_year,
        "test_checkpoint_year": fold.ckpt_year,
        "train_idx": list(fold.train_idx),
        "embargo_idx": list(fold.embargo_idx),
        "val_idx": list(fold.val_idx),
        "test_idx": list(fold.test_idx),
        "test_years": [str(d) for d in fold.test_dates],
        "window_start": fold.window_start,
        "window_end": fold.window_end,
        "test_start": fold.test_idx[0],
        "test_end": fold.test_idx[-1] + 1,
    }
    if eligible is not None and eligible.height > 0 and "has_news" in eligible.columns:
        has_news = eligible.get_column("has_news").to_numpy().astype(np.float64)

        def _news_fraction(indices: tuple[int, ...]) -> float:
            if not indices:
                return 0.0
            arr = has_news[np.asarray(indices, dtype=np.int64)]
            return float(np.mean(arr))

        record["train_news_fraction"] = _news_fraction(fold.train_idx)
        record["val_news_fraction"] = _news_fraction(fold.val_idx)
        record["test_news_fraction"] = _news_fraction(fold.test_idx)
    return record


def oof_schema(seeds: tuple[int, ...]) -> dict[str, Any]:
    schema: dict[str, Any] = {
        "split": pl.String,
        "fold_id": pl.Int64,
        "session_date": pl.Date,
        "test_year": pl.Int64,
        "ckpt_year": pl.Int64,
        "y_rv": pl.Float64,
        "vix_lag1": pl.Float64,
        "vix3m_lag1": pl.Float64,
        "z_f": pl.Float64,
        "has_news": pl.Float64,
        "n_news_bucket": pl.Int64,
        "pred_anchor": pl.Float64,
        "pred_net": pl.Float64,
    }
    for seed in seeds:
        schema[f"net_seed_{seed}"] = pl.Float64
    return schema
