"""Independent silver-news cross-check for causal counts and most-recent-64 windows."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import polars as pl
from vol_core.audit import emit

from vol_eval.audits.common import approx_equal

if TYPE_CHECKING:
    from vol_core.audit import AuditIssue


_NEWS_REQUIRED = {"created_at_utc", "headline", "summary", "article_id"}


def _reference_article_text(headline: str, summary: str | None) -> str:
    h = headline.strip()
    s = summary.strip() if isinstance(summary, str) else ""
    if not s:
        return h
    return f"{h} {s}" if h.endswith((".", "!", "?")) else f"{h}. {s}"


def _reference_offsets(n_available: int, max_headlines: int) -> list[int]:
    """Most recent ``max_headlines`` indices in chronological oldest->newest order."""
    n_avail = max(0, n_available)
    cap = max(0, max_headlines)
    if cap == 0 or n_avail == 0:
        return []
    take = min(cap, n_avail)
    return list(range(n_avail - take, n_avail))


def audit_panel_against_news(
    panel: pl.DataFrame,
    news: pl.DataFrame | None,
    *,
    max_headlines: int,
    news_window_hours: float,
) -> list[AuditIssue]:
    """Independently cross-check raw strict-cutoff buckets and recent-64 text windows."""
    issues: list[AuditIssue] = []
    if news is None:
        return issues
    missing_news = _NEWS_REQUIRED - set(news.columns)
    summary_dtype: object = news.schema.get("summary")
    bad_news_schema = (
        bool(missing_news)
        or news.schema.get("created_at_utc") != pl.Datetime("ns", "UTC")
        or news.schema.get("headline") != pl.String
        or (summary_dtype != pl.String and summary_dtype != pl.Null)
        or news.schema.get("article_id") != pl.String
    )
    if bad_news_schema:
        emit(
            issues,
            "raw_news_schema_mismatch",
            1,
            "raw silver news frame does not match required schema"
            + (f" (missing={sorted(missing_news)})" if missing_news else ""),
        )
        return issues
    null_ts = news.get_column("created_at_utc").null_count()
    if null_ts:
        emit(
            issues,
            "raw_news_invalid_timestamps",
            null_ts,
            "raw silver news created_at_utc contains null timestamps",
        )
        return issues
    news_sorted = news.sort(["created_at_utc", "article_id"])
    n_news = news_sorted.height
    if n_news:
        created_ns = (
            news_sorted.get_column("created_at_utc").dt.timestamp("ns").to_numpy().astype(np.int64)
        )
        texts = [
            _reference_article_text(str(h), str(s) if s is not None else None)
            for h, s in zip(
                news_sorted.get_column("headline").to_list(),
                news_sorted.get_column("summary").to_list(),
                strict=True,
            )
        ]
    else:
        created_ns = np.asarray([], dtype=np.int64)
        texts = []

    panel_sorted = panel.sort("session_date")
    tau_col = panel_sorted.get_column("tau_utc_ns")
    tau_nulls = tau_col.null_count()
    if tau_nulls > 0:
        emit(
            issues,
            "panel_invalid_tau_utc_ns_for_news_audit",
            tau_nulls,
            "panel tau_utc_ns contains null values; cannot cross-check news cutoffs",
        )
        return issues
    taus = tau_col.to_numpy().astype(np.int64)
    n_sessions = panel_sorted.height
    if n_sessions == 0:
        return issues
    # Article -> first session index with tau > created (strict cutoff).
    article_session = np.searchsorted(taus, created_ns, side="right")
    in_range = article_session < n_sessions
    bucket_counts = np.bincount(article_session[in_range], minlength=n_sessions)

    rows = panel_sorted.to_dicts()
    bad_counts = bad_has = 0
    bad_texts = bad_dt = 0
    news_24h_ns = round(news_window_hours * 3600.0 * 1_000_000_000)
    for i, row in enumerate(rows):
        expected_n = int(bucket_counts[i])
        actual_n = row.get("n_news_bucket")
        if actual_n is None or int(actual_n) != expected_n:
            bad_counts += 1
        expected_has = 1.0 if expected_n > 0 else 0.0
        if not approx_equal(row.get("has_news"), expected_has, rel_tol=0.0, abs_tol=1e-12):
            bad_has += 1
        tau = int(taus[i])
        left = int(np.searchsorted(created_ns, tau - news_24h_ns, side="left"))
        right = int(np.searchsorted(created_ns, tau, side="left"))
        offsets = _reference_offsets(right - left, max_headlines)
        idxs = [left + off for off in offsets]
        exp_texts = [texts[j] for j in idxs]
        exp_dts = [float(tau - int(created_ns[j])) / 3_600_000_000_000.0 for j in idxs]
        act_texts = row.get("news_texts")
        act_dts = row.get("news_dt_hours")
        if act_texts != exp_texts:
            bad_texts += 1
        if not isinstance(act_dts, list) or len(cast("list[object]", act_dts)) != len(exp_dts):
            bad_dt += 1
        else:
            for a, b in zip(cast("list[object]", act_dts), exp_dts, strict=True):
                if not approx_equal(a, b, rel_tol=1e-9, abs_tol=1e-12):
                    bad_dt += 1
                    break
    emit(
        issues,
        "n_news_bucket_mismatch",
        bad_counts,
        "panel n_news_bucket differs from raw pre-cutoff article count",
    )
    emit(
        issues,
        "has_news_mismatch",
        bad_has,
        "panel has_news differs from raw pre-cutoff bucket presence",
    )
    emit(
        issues,
        "tier1_texts_mismatch",
        bad_texts,
        "panel news_texts differ from strict <tau 24h most-recent-64 raw window",
    )
    emit(
        issues,
        "tier1_dt_mismatch",
        bad_dt,
        "panel news_dt_hours differ from raw (tau - created_at)",
    )
    return issues
