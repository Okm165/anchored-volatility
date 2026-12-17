"""Causal strict-cutoff news indexing and most-recent-64 text windows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

if TYPE_CHECKING:
    from vol_features.panel_schema import NewsFeatures, PanelConfig


def article_text(headline: str, summary: str | None) -> str:
    """Join headline and summary with a guaranteed sentence boundary."""
    h = headline.strip()
    s = summary.strip() if isinstance(summary, str) else ""
    if s:
        return f"{h}. {s}" if not h.endswith((".", "!", "?")) else f"{h} {s}"
    return h


@dataclass(frozen=True, slots=True)
class NewsIndex:
    """Chronologically sorted news texts with strict cutoff session buckets."""

    texts: list[str]
    created_ns: np.ndarray
    buckets: list[list[int]]


def _bucket_news_causal(
    created_ns: np.ndarray, taus: np.ndarray, n_sessions: int
) -> list[list[int]]:
    """Bucket news so session ``t`` contains articles with ``created < tau_t``."""
    if n_sessions <= 0:
        return []
    if created_ns.size == 0:
        return [[] for _ in range(n_sessions)]
    taus_arr = np.asarray(taus, dtype=np.int64)
    if taus_arr.ndim != 1 or taus_arr.size != n_sessions:
        raise ValueError(
            f"taus must be 1-D with length n_sessions={n_sessions}, got shape {taus_arr.shape}"
        )
    if n_sessions > 1 and np.any(np.diff(taus_arr) <= 0):
        raise ValueError("session tau values must be strictly increasing for causal news binding")
    sessions = pl.DataFrame(
        {"_session_order": np.arange(n_sessions, dtype=np.int64), "tau_ns": taus_arr}
    ).sort("tau_ns")
    unique_news = (
        pl.DataFrame(
            {
                "_news_order": np.arange(created_ns.size, dtype=np.int64),
                "_created_ns": np.asarray(created_ns, dtype=np.int64),
            }
        )
        .sort("_created_ns", "_news_order")
        .group_by("_created_ns")
        .agg(pl.col("_news_order").max().alias("_last_idx"))
        .sort("_created_ns")
    )
    matched = sessions.join_asof(
        unique_news,
        left_on="tau_ns",
        right_on="_created_ns",
        strategy="backward",
        allow_exact_matches=False,
    ).sort("_session_order")
    last_idx = matched.get_column("_last_idx").fill_null(-1).to_numpy().astype(np.int64)
    ends = last_idx + 1
    starts = np.concatenate((np.zeros(1, dtype=np.int64), ends[:-1]))
    buckets: list[list[int]] = []
    for start_raw, end_raw in zip(starts, ends, strict=True):
        start = max(0, int(start_raw))
        end = min(created_ns.size, int(end_raw))
        buckets.append(list(range(start, end)) if end > start else [])
    return buckets


def build_news_index(
    news: pl.DataFrame,
    taus: np.ndarray,
    n_sessions: int,
) -> NewsIndex:
    """Build sorted causal article texts and strict-cutoff session buckets."""
    if news.height == 0:
        return NewsIndex(
            texts=[],
            created_ns=np.asarray([], dtype=np.int64),
            buckets=[[] for _ in range(n_sessions)],
        )
    news_sorted = news.sort(["created_at_utc", "article_id"])
    created_ns = (
        news_sorted.get_column("created_at_utc").dt.timestamp("ns").to_numpy().astype(np.int64)
    )
    headlines = news_sorted.get_column("headline").to_list()
    summaries = news_sorted.get_column("summary").to_list()
    texts = [
        article_text(str(h), str(s) if s is not None else None)
        for h, s in zip(headlines, summaries, strict=True)
    ]
    buckets = _bucket_news_causal(created_ns, taus, n_sessions)
    return NewsIndex(texts=texts, created_ns=created_ns, buckets=buckets)


def _tier1_window(
    news_index: NewsIndex,
    *,
    tau_ns: int,
    news_24h_ns: int,
    max_headlines: int,
) -> tuple[list[str], list[float], list[int]]:
    """Up to ``max_headlines`` most recent strictly pre-cutoff headlines in 24h."""
    created_ns = news_index.created_ns
    if created_ns.size == 0:
        return [], [], []
    left = int(np.searchsorted(created_ns, tau_ns - news_24h_ns, side="left"))
    right = int(np.searchsorted(created_ns, tau_ns, side="left"))
    if right <= left:
        return [], [], []
    take = min(max_headlines, right - left)
    idxs = list(range(right - take, right))
    texts = [news_index.texts[j] for j in idxs]
    dt_hours = [float(tau_ns - int(created_ns[j])) / 3_600_000_000_000.0 for j in idxs]
    return texts, dt_hours, idxs


def compute_news_features(
    *,
    session_idx: int,
    tau_ns: int,
    news_index: NewsIndex,
    cfg: PanelConfig,
) -> NewsFeatures:
    """Return strict-cutoff news diagnostics and the most-recent-64 text window."""
    bucket_idx = news_index.buckets[session_idx]
    news_texts, news_dt_hours, _text_idxs = _tier1_window(
        news_index,
        tau_ns=tau_ns,
        news_24h_ns=round(cfg.news_window_hours * 3600.0 * 1_000_000_000),
        max_headlines=cfg.max_headlines,
    )
    return {
        "has_news": len(bucket_idx) > 0,
        "n_news_bucket": len(bucket_idx),
        "news_texts": news_texts,
        "news_dt_hours": news_dt_hours,
    }
