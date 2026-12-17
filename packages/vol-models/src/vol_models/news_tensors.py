"""Panel-to-news tensor materialization with padded chronological text windows."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import polars as pl
from vol_core.validation import is_strict_int, missing_columns

if TYPE_CHECKING:
    from vol_models.text_cache import TextEmbeddingCache


def _validate_news_panel_schema(panel: object) -> None:
    if not isinstance(panel, pl.DataFrame):
        raise ValueError("panel must be a Polars DataFrame")
    missing = missing_columns(panel.columns, {"news_texts", "news_dt_hours"})
    if missing:
        raise ValueError(f"panel is missing required news columns: {missing}")
    text_dtype = panel.schema.get("news_texts")
    dt_dtype = panel.schema.get("news_dt_hours")
    if text_dtype not in (pl.List(pl.String), pl.Null):
        raise ValueError(f"news_texts must be List(String), got {text_dtype}")
    if dt_dtype not in (pl.List(pl.Float64), pl.Null):
        raise ValueError(f"news_dt_hours must be List(Float64), got {dt_dtype}")


def _row_list(value: object, name: str, idx: int) -> list[object]:
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} on row {idx} must be a list or null, got {type(value).__name__}")
    return list(cast("list[object] | tuple[object, ...]", value))


def _validate_max_headlines(max_headlines: int) -> None:
    if not is_strict_int(max_headlines) or not (1 <= max_headlines <= 64):
        raise ValueError("max_headlines must be an integer in [1, 64]")


def build_news_tensors(
    panel: pl.DataFrame,
    cache: TextEmbeddingCache,
    *,
    max_headlines: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Materialize padded ``(emb[B,L,D], dt_hours[B,L], valid[B,L])`` arrays."""
    _validate_max_headlines(max_headlines)
    _validate_news_panel_schema(panel)
    if panel.height == 0:
        return (
            np.zeros((0, 1, cache.dim), dtype=np.float32),
            np.zeros((0, 1), dtype=np.float32),
            np.zeros((0, 1), dtype=bool),
        )
    texts_col = cast("list[object]", panel.get_column("news_texts").to_list())
    dt_col = cast("list[object]", panel.get_column("news_dt_hours").to_list())
    kept_texts_col: list[list[str]] = []
    kept_dts_col: list[np.ndarray] = []
    max_len = 0
    for i, (row_texts, row_dt) in enumerate(zip(texts_col, dt_col, strict=True)):
        full_texts = _row_list(row_texts, "news_texts", i)
        full_dts = _row_list(row_dt, "news_dt_hours", i)
        if len(full_texts) != len(full_dts):
            raise ValueError(f"news_texts/news_dt_hours length mismatch on row {i}")
        if any(not isinstance(t, str) for t in full_texts):
            raise ValueError("news_texts must contain strings")
        try:
            dt_full = np.asarray(full_dts, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid news_dt_hours on row {i}") from exc
        if dt_full.shape != (len(full_texts),):
            raise ValueError(f"Invalid news_dt_hours on row {i}")
        if not np.all(np.isfinite(dt_full)) or np.any(dt_full < 0.0):
            raise ValueError(f"Invalid news_dt_hours on row {i}")
        if dt_full.size > 1 and np.any(np.diff(dt_full) > 1e-9):
            raise ValueError(
                f"news_dt_hours on row {i} must be ordered oldest->newest (non-increasing dt_hours)"
            )
        dt32 = dt_full.astype(np.float32)
        if not np.all(np.isfinite(dt32)) or np.any(dt32 < 0.0):
            raise ValueError(f"news_dt_hours on row {i} overflows float32")
        if dt32.size > max_headlines:
            full_texts = full_texts[-max_headlines:]
            dt32 = dt32[-max_headlines:]
        kept_texts_col.append([str(t) for t in full_texts])
        kept_dts_col.append(dt32)
        max_len = max(max_len, len(full_texts))
    unique_texts: dict[str, None] = {}
    for row_texts in kept_texts_col:
        for t in row_texts:
            unique_texts.setdefault(t, None)
    ordered_unique = list(unique_texts.keys())
    encoded = (
        cache.encode_texts_cached(ordered_unique)
        if ordered_unique
        else np.empty((0, cache.dim), dtype=np.float32)
    )
    text_to_emb: dict[str, np.ndarray] = {
        t: cast("np.ndarray", encoded[i]) for i, t in enumerate(ordered_unique)
    }
    seq_len = max(1, max_len)
    n = panel.height
    emb = np.zeros((n, seq_len, cache.dim), dtype=np.float32)
    dt = np.zeros((n, seq_len), dtype=np.float32)
    valid = np.zeros((n, seq_len), dtype=bool)
    for i, (rt, rd32) in enumerate(zip(kept_texts_col, kept_dts_col, strict=True)):
        k = len(rt)
        if k == 0:
            continue
        emb[i, :k] = np.stack([text_to_emb[t] for t in rt], axis=0)
        dt[i, :k] = rd32
        valid[i, :k] = True
    return (emb, dt, valid)
