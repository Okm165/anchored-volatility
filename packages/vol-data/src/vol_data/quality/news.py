"""Point-in-time news validation, cutoff boundaries and coverage diagnostics."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt
import polars as pl
from vol_core.values import to_utc_ns

from vol_data.quality.report import (
    DataQualityReport,
    dtype_problem,
    filter_schema_frame,
    is_utc_ns_datetime,
    validate_input_frame,
)
from vol_data.schemas import PointInTimeNewsSchema

if TYPE_CHECKING:
    import datetime as dt

    from vol_data.calendar import SessionInfo

_NEWS_COLUMNS = ["article_id", "created_at_utc", "source", "headline", "summary"]
_NEWS_REQUIRED = set(_NEWS_COLUMNS)


def validate_news_header(news_raw: pl.DataFrame, report: DataQualityReport) -> pl.DataFrame | None:
    if not validate_input_frame(
        report,
        news_raw,
        _NEWS_REQUIRED,
        "news",
        empty_code="empty_news",
        empty_detail="news frame is empty",
        empty_severity="warning",
    ):
        return None
    ts_dtype = news_raw.schema.get("created_at_utc")
    if not is_utc_ns_datetime(ts_dtype):
        report.add(
            "created_at_not_utc_ns",
            "error",
            news_raw.height,
            f"created_at_utc must be Datetime('ns','UTC'), got {ts_dtype}",
        )
        return None
    dtype_problems: list[str] = []
    if news_raw.schema.get("article_id") != pl.String:
        dtype_problems.append(f"article_id={news_raw.schema.get('article_id')}")
    for col in ("source", "headline", "summary"):
        problem = dtype_problem(news_raw.schema, col, allowed=(pl.String, pl.Null), allow_null=True)
        if problem is not None:
            dtype_problems.append(problem)
    if dtype_problems:
        report.add(
            "news_invalid_dtypes",
            "error",
            len(dtype_problems),
            "news columns must have String dtypes: " + ", ".join(dtype_problems),
        )
        return None
    return news_raw.select(_NEWS_COLUMNS)


def drop_null_news_keys(news: pl.DataFrame, report: DataQualityReport) -> pl.DataFrame:
    null_ts = news.filter(pl.col("created_at_utc").is_null()).height
    if null_ts:
        report.add(
            "null_news_timestamps", "warning", null_ts, "rows with null created_at_utc dropped"
        )
        news = news.filter(pl.col("created_at_utc").is_not_null())
    id_trimmed = pl.col("article_id").cast(pl.String, strict=False).str.strip_chars()
    news = news.with_columns(id_trimmed.alias("article_id"))
    null_id = news.filter(
        pl.col("article_id").is_null() | (pl.col("article_id").str.len_chars() == 0)
    ).height
    if null_id:
        report.add(
            "missing_article_id",
            "warning",
            null_id,
            "rows with null/empty/whitespace-only article_id dropped",
        )
        news = news.filter(
            pl.col("article_id").is_not_null() & (pl.col("article_id").str.len_chars() > 0)
        )
    return news


def deduplicate_news(news: pl.DataFrame, report: DataQualityReport) -> pl.DataFrame:
    n_dup = news.height - news.get_column("article_id").n_unique()
    if n_dup:
        report.add(
            "duplicate_article_ids_dropped", "warning", n_dup, "duplicate article_id rows dropped"
        )
        report.stats["duplicate_article_ids_dropped"] = (
            report.stats.get("duplicate_article_ids_dropped", 0) + n_dup
        )
        dup_ids = (
            news.filter(pl.col("article_id").is_duplicated()).get_column("article_id").unique()
        )
        dup_rows = news.filter(pl.col("article_id").is_in(dup_ids.to_list()))
        conflicting = (
            dup_rows.group_by("article_id")
            .agg(
                [
                    (pl.col("headline").n_unique() > 1).alias("headline_conflict"),
                    (pl.col("created_at_utc").n_unique() > 1).alias("timestamp_conflict"),
                    (pl.col("source").n_unique() > 1).alias("source_conflict"),
                    (pl.col("summary").n_unique() > 1).alias("summary_conflict"),
                ]
            )
            .filter(
                pl.col("headline_conflict")
                | pl.col("timestamp_conflict")
                | pl.col("source_conflict")
                | pl.col("summary_conflict")
            )
        )
        if conflicting.height:
            report.add(
                "conflicting_duplicate_article_ids",
                "warning",
                conflicting.height,
                (
                    "same article_id reappears with a different "
                    "headline/timestamp/source/summary (earliest "
                    "created_at kept to avoid edit lookahead)"
                ),
                [str(x) for x in conflicting.get_column("article_id").head(5).to_list()],
            )
    return news.sort(
        ["article_id", "created_at_utc", "headline", "source", "summary"], nulls_last=True
    ).unique(subset=["article_id"], keep="first", maintain_order=True)


def drop_midnight_and_future_news(
    news: pl.DataFrame, *, now_utc: dt.datetime | None, report: DataQualityReport
) -> pl.DataFrame:
    midnight_mask = (
        (pl.col("created_at_utc").dt.hour() == 0)
        & (pl.col("created_at_utc").dt.minute() == 0)
        & (pl.col("created_at_utc").dt.second() == 0)
        & (pl.col("created_at_utc").dt.nanosecond() == 0)
    )
    n_mid = news.filter(midnight_mask).height
    if n_mid:
        examples = [
            f"{r['article_id']} @ {r['created_at_utc']}"
            for r in news.filter(midnight_mask).head(5).to_dicts()
        ]
        report.add(
            "midnight_truncated_timestamps_dropped",
            "warning",
            n_mid,
            "00:00:00 UTC truncated news timestamps rejected",
            examples,
        )
        report.stats["midnight_truncated_timestamps_dropped"] = (
            report.stats.get("midnight_truncated_timestamps_dropped", 0) + n_mid
        )
        news = news.filter(~midnight_mask)
    if now_utc is not None:
        now_ns = to_utc_ns(now_utc)
        future_mask = pl.col("created_at_utc").dt.timestamp("ns") > now_ns
        n_fut = news.filter(future_mask).height
        if n_fut:
            report.add(
                "future_news_timestamps",
                "error",
                n_fut,
                "news created_at_utc is in the future relative to ingest time",
                [
                    str(t)
                    for t in news.filter(future_mask).get_column("created_at_utc").head(5).to_list()
                ],
            )
            report.stats["future_news_timestamps_dropped"] = (
                report.stats.get("future_news_timestamps_dropped", 0) + n_fut
            )
            news = news.filter(~future_mask)
    return news


def normalize_news_strings(news: pl.DataFrame) -> pl.DataFrame:
    summary_str = pl.col("summary").cast(pl.String, strict=False)
    stripped_summary = summary_str.str.strip_chars()
    source_str = pl.col("source").cast(pl.String, strict=False).str.strip_chars()
    return news.with_columns(
        [
            pl.col("headline").cast(pl.String, strict=False).str.strip_chars().alias("headline"),
            pl.when(stripped_summary.str.len_chars() > 0)
            .then(stripped_summary)
            .otherwise(pl.lit(None, dtype=pl.String))
            .cast(pl.String)
            .alias("summary"),
            pl.when(source_str.is_null() | (source_str.str.len_chars() == 0))
            .then(pl.lit("unknown"))
            .otherwise(source_str)
            .cast(pl.String)
            .alias("source"),
        ]
    ).select(_NEWS_COLUMNS)


def audit_news_boundaries(
    clean: pl.DataFrame, sessions: list[SessionInfo], report: DataQualityReport
) -> None:
    taus: npt.NDArray[np.int64] = np.array([s.tau_utc_ns for s in sessions], dtype=np.int64)
    report.stats["rows_out"] = clean.height
    report.stats["n_unique_sources"] = clean.get_column("source").n_unique() if clean.height else 0
    if clean.height == 0 or taus.size == 0:
        return
    created_ns: npt.NDArray[np.int64] = cast(
        "npt.NDArray[np.int64]",
        clean.get_column("created_at_utc").dt.timestamp("ns").to_numpy().astype(np.int64),
    )
    report.stats["created_at_min"] = str(clean.get_column("created_at_utc").min())
    report.stats["created_at_max"] = str(clean.get_column("created_at_utc").max())
    report.stats["n_before_first_cutoff"] = int(np.count_nonzero(created_ns < taus[0]))
    report.stats["n_after_last_cutoff"] = int(np.count_nonzero(created_ns >= taus[-1]))
    n_boundary = int(np.count_nonzero(np.isin(created_ns, taus)))
    report.stats["n_on_exact_cutoff_boundary"] = n_boundary
    if n_boundary:
        tau_set = {int(x) for x in taus.tolist()}
        boundary_examples = [
            str(t)
            for t, ns_val in zip(
                clean.get_column("created_at_utc").to_list(), created_ns.tolist(), strict=True
            )
            if int(ns_val) in tau_set
        ][:5]
        report.add(
            "news_on_exact_cutoff_boundary",
            "warning",
            n_boundary,
            (
                "articles at exactly 09:25:00 ET are excluded "
                "by strict < cutoff rule; verify timestamps "
                "are not second-truncated to the cutoff"
            ),
            boundary_examples,
        )
    idx: npt.NDArray[np.int64] = cast(
        "npt.NDArray[np.int64]", np.searchsorted(taus, created_ns, side="right")
    )
    within = idx < len(sessions)
    counts: npt.NDArray[np.int64] = (
        cast("npt.NDArray[np.int64]", np.bincount(idx[within], minlength=len(sessions)))
        if np.any(within)
        else np.zeros(len(sessions), dtype=np.int64)
    )
    report.stats["n_decision_sessions"] = len(sessions)
    report.stats["n_decision_sessions_zero_new_news"] = int(np.count_nonzero(counts == 0))
    report.stats["max_new_articles_in_one_session"] = int(counts.max()) if counts.size else 0
    report.stats["mean_new_articles_per_session"] = float(np.mean(counts)) if counts.size else 0.0
    if len(sessions) > 0 and np.mean(counts == 0) > 0.5:
        report.add(
            "sparse_news_coverage",
            "warning",
            int(np.count_nonzero(counts == 0)),
            "more than half of decision sessions have zero new pre-cutoff articles",
        )


def audit_news(
    news_raw: pl.DataFrame, sessions: list[SessionInfo], *, now_utc: dt.datetime | None = None
) -> tuple[pl.DataFrame, DataQualityReport]:
    """Validate minute-level point-in-time news by ``created_at_utc`` only.

    Explicitly counts and drops midnight-truncated ``00:00:00 UTC`` stamps,
    duplicate article IDs, future timestamps, malformed headlines and missing
    sources.  ``updated_at`` is never used for feature construction.
    """
    report = DataQualityReport("news")
    news = validate_news_header(news_raw, report)
    if news is None:
        return (PointInTimeNewsSchema.create_empty(), report)
    news = drop_null_news_keys(news, report)
    # Reject corrupt timestamps before deduplicating article_id so a truncated
    # midnight/future duplicate row cannot shadow a valid copy of the same
    # article and cause the only valid timestamp to be discarded.
    news = drop_midnight_and_future_news(news, now_utc=now_utc, report=report)
    news = deduplicate_news(news, report)
    news = normalize_news_strings(news)
    clean = filter_schema_frame(
        news,
        PointInTimeNewsSchema,
        report,
        threshold=0.2,
        warning_code="schema_invalid_news_dropped",
        warning_prefix="news rows violating schema dropped: ",
        error_code="excessive_schema_invalid_news",
        error_detail="news rows violated schema invariants (>20% threshold)",
    )
    if clean.height == 0 and news_raw.height > 0:
        report.add(
            "no_valid_news_rows",
            "error",
            news_raw.height,
            "all news rows were dropped or failed schema validation; no valid news remains",
        )
    clean = clean.sort("created_at_utc")
    audit_news_boundaries(clean, sessions, report)
    return (clean, report)
